"""Multi-camera anomaly detector on OpenVINO – the structured signal for the policy.

    from detection.detector import MultiCamDetector
    det = MultiCamDetector(load_config())          # one OpenVINO model per camera
    result = det.detect({"ext_left": bgr, "ext_right": bgr, "wrist": bgr})
    result.label        # "good" | "defect"
    result.to_dict()    # JSON-serializable: scores, thresholds, regions, latencies
    result.features()   # fixed-length float vector [is_defect, fused, score_cam1, ...]
    result.heatmaps     # {cam: HxW float32 in 0..1, in ROI-crop coordinates}

Exported Anomalib models contain pre-processing (resize + ImageNet normalization)
and post-processing (score normalization: 0.5 == learned threshold), so we only
feed RGB float32 in [0,1], NCHW, at the static export size.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from detection.cameras import crop_roi
from detection.config import camera_names, model_path, repo_path

log = logging.getLogger(__name__)


def resolve_device(core, requested: str) -> str:
    """Return a device OpenVINO can use; fall back to CPU with a warning."""
    requested = (requested or "CPU").upper()
    if requested.startswith(("AUTO", "MULTI", "HETERO")):
        return requested
    available = core.available_devices
    if any(d == requested or d.startswith(requested + ".") for d in available):
        return requested
    log.warning("Device %s not available (have %s) – falling back to CPU", requested, available)
    return "CPU"


class OVAnomalyModel:
    """One exported Anomalib model (model.xml) compiled on one OpenVINO device."""

    def __init__(self, xml: str | Path, device: str = "CPU", core=None, cache_dir: Path | None = None):
        import openvino as ov

        self.core = core or ov.Core()
        if cache_dir is not None:  # speeds up NPU/GPU compile on later runs
            cache_dir.mkdir(parents=True, exist_ok=True)
            self.core.set_property({"CACHE_DIR": str(cache_dir)})
        self.device = resolve_device(self.core, device)
        model = self.core.read_model(str(xml))
        # Force a static [1,3,H,W] input: NPU needs static shapes, and some exports
        # (e.g. PatchCore) come out with batch != 1 or dynamic dims.
        shape = model.input(0).get_partial_shape()
        dims = [d.get_length() if d.is_static else -1 for d in shape]
        self.h = dims[2] if len(dims) == 4 and dims[2] > 0 else 256
        self.w = dims[3] if len(dims) == 4 and dims[3] > 0 else 256
        if dims != [1, 3, self.h, self.w]:
            model.reshape({model.input(0): ov.PartialShape([1, 3, self.h, self.w])})
        t0 = time.perf_counter()
        self.compiled = self.core.compile_model(model, self.device)
        self.compile_ms = (time.perf_counter() - t0) * 1000
        self.request = self.compiled.create_infer_request()
        # map by tensor *names* (any_name differs between fresh compile and cache load)
        known = ("pred_score", "pred_label", "anomaly_map", "pred_mask")
        self.output_names = {}
        for o in self.compiled.outputs:
            key = next((k for k in known if k in o.names), o.any_name)
            self.output_names[key] = o

    def preprocess(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0)

    def infer_tensor(self, x: np.ndarray) -> dict[str, np.ndarray]:
        self.request.infer({0: x})
        return {name: self.request.get_tensor(out).data.copy() for name, out in self.output_names.items()}

    def __call__(self, bgr: np.ndarray) -> dict[str, Any]:
        t0 = time.perf_counter()
        x = self.preprocess(bgr)
        t1 = time.perf_counter()
        out = self.infer_tensor(x)
        t2 = time.perf_counter()
        score = float(np.ravel(out["pred_score"])[0]) if "pred_score" in out else float("nan")
        amap = out.get("anomaly_map")
        if amap is not None:
            amap = np.squeeze(amap).astype(np.float32)
            amap = cv2.resize(amap, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
        t3 = time.perf_counter()
        return {"score": score, "anomaly_map": amap,
                "latency_ms": {"pre": (t1 - t0) * 1e3, "infer": (t2 - t1) * 1e3, "post": (t3 - t2) * 1e3}}


class MockAnomalyModel:
    """No-model stand-in: score = share of very dark pixels (matches mock camera defects)."""

    device = "MOCK"
    compile_ms = 0.0

    def __call__(self, bgr: np.ndarray) -> dict[str, Any]:
        t0 = time.perf_counter()
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        dark = (gray < 50).astype(np.float32)
        amap = cv2.GaussianBlur(dark, (0, 0), 5)
        amap = amap / (amap.max() + 1e-6) if dark.sum() > 0 else amap
        score = float(min(1.0, 0.2 + dark.mean() * 60))
        return {"score": score, "anomaly_map": amap,
                "latency_ms": {"pre": 0.0, "infer": (time.perf_counter() - t0) * 1e3, "post": 0.0}}


def defect_region(amap: np.ndarray | None, thr: float, roi: list[int] | None) -> dict[str, Any] | None:
    """Largest blob above `thr` as bbox/peak in FULL-frame pixel coordinates."""
    if amap is None:
        return None
    ox, oy = (int(roi[0]), int(roi[1])) if roi else (0, 0)
    py, px = np.unravel_index(int(np.argmax(amap)), amap.shape)
    region: dict[str, Any] = {"peak": [int(px) + ox, int(py) + oy], "peak_value": float(amap[py, px]),
                              "bbox": None, "area_frac": 0.0}
    mask = (amap >= thr).astype(np.uint8)
    if mask.any():
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
        region["bbox"] = [x + ox, y + oy, w, h]
        region["area_frac"] = float(mask.mean())
    return region


@dataclass
class DetectionResult:
    is_defect: bool
    label: str
    fused_score: float
    cameras: dict[str, dict[str, Any]]
    total_latency_ms: float
    timestamp: float = field(default_factory=time.time)
    heatmaps: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "is_defect": self.is_defect, "fused_score": self.fused_score,
                "cameras": self.cameras, "total_latency_ms": self.total_latency_ms,
                "timestamp": self.timestamp}

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    def features(self) -> np.ndarray:
        """Fixed-order vector for a policy: [is_defect, fused_score, score_<cam>... (config order)]."""
        return np.array([float(self.is_defect), self.fused_score] +
                        [c["score"] for c in self.cameras.values()], dtype=np.float32)


class MultiCamDetector:
    def __init__(self, cfg: dict[str, Any], cameras: list[str] | None = None,
                 device: str | None = None, mock: bool = False):
        self.cfg = cfg
        icfg = cfg.get("inference", {})
        self.names = camera_names(cfg, cameras)
        self.fusion = icfg.get("fusion", "any")
        self.thresholds = {c: float((icfg.get("thresholds") or {}).get(c, 0.5)) for c in self.names}
        self.heatmap_thr = float(icfg.get("heatmap_threshold", 0.5))
        self.rois = {c: cfg["cameras"][c].get("roi") for c in self.names}
        self.models: dict[str, Any] = {}
        if mock:
            self.models = {c: MockAnomalyModel() for c in self.names}
            return
        import openvino as ov

        core = ov.Core()
        cache = repo_path(cfg.get("weights_root", "weights/anomaly")) / "ov_cache"
        per_cam = icfg.get("devices") or {}
        for c in self.names:
            xml = model_path(cfg, c)
            if not xml.exists():
                raise FileNotFoundError(f"[{c}] no model at {xml} – run `python -m detection.train` first "
                                        f"(or use --mock)")
            dev = device or per_cam.get(c) or icfg.get("device", "CPU")
            self.models[c] = OVAnomalyModel(xml, dev, core=core, cache_dir=cache)
            log.info("[%s] %s on %s (compile %.0f ms)", c, xml.name, self.models[c].device,
                     self.models[c].compile_ms)

    def detect(self, frames: dict[str, np.ndarray]) -> DetectionResult:
        t0 = time.perf_counter()
        cams, heatmaps = {}, {}
        for c in self.names:
            crop = crop_roi(frames[c], self.rois[c])
            out = self.models[c](crop)
            thr = self.thresholds[c]
            cams[c] = {
                "score": round(out["score"], 4), "threshold": thr, "is_defect": out["score"] > thr,
                "region": defect_region(out["anomaly_map"], self.heatmap_thr, self.rois[c]),
                "latency_ms": {k: round(v, 2) for k, v in out["latency_ms"].items()},
                "device": self.models[c].device,
            }
            if out["anomaly_map"] is not None:
                heatmaps[c] = out["anomaly_map"]
        scores = [cams[c]["score"] for c in self.names]
        if self.fusion == "mean":
            fused = float(np.mean(scores))
            is_defect = fused > float(np.mean(list(self.thresholds.values())))
        else:  # "any": a defect seen by a single camera is enough
            fused = float(max(scores))
            is_defect = any(cams[c]["is_defect"] for c in self.names)
        return DetectionResult(is_defect=is_defect, label="defect" if is_defect else "good",
                               fused_score=round(fused, 4), cameras=cams,
                               total_latency_ms=round((time.perf_counter() - t0) * 1e3, 2),
                               heatmaps=heatmaps)


def overlay_heatmap(bgr: np.ndarray, amap: np.ndarray | None, alpha: float = 0.45) -> np.ndarray:
    if amap is None:
        return bgr
    heat = cv2.applyColorMap((np.clip(amap, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.resize(heat, (bgr.shape[1], bgr.shape[0]))
    return cv2.addWeighted(bgr, 1 - alpha, heat, alpha, 0)
