"""OpenVINO inspector: frame -> ROI crop -> presence check -> PatchCore score.

Needs only openvino, opencv and numpy (it runs in the runtime env).

A model directory contains:
    model.xml / model.bin    Anomalib PatchCore export (pre-processing inside, no post-processor:
                             outputs are the raw `pred_score` and `anomaly_map`)
    metadata.json            written by `secondlook inspect calibrate`: threshold and unsure margin
                             in raw score units, presence reference, validation metrics
    presence_ref.png         mean empty-scene crop (optional)

Scores handed to the decision rules are mapped so that this model's calibrated
threshold lands on the global decision threshold and its calibrated margin on
the global margin:  s = T + (raw - t_view) * (M / m_view).
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from .base import InspectionResult
from .frames import FrameError
from .frames import crop as roi_crop

log = logging.getLogger(__name__)
INPUT_SIZE = 256


def preprocess(crop_bgr: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """BGR uint8 crop -> 1x3xHxW float32 RGB in [0, 1] (Anomalib's exported graph normalises itself)."""
    x = cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA)
    x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


PRESENCE_PIXEL_DELTA = 25          # grey levels: a pixel counts as changed above this difference


def presence_stat(crop_bgr: np.ndarray, ref: np.ndarray, size: int = 128) -> float:
    """Fraction of pixels (0..1) that differ from the median empty-scene image by more than
    PRESENCE_PIXEL_DELTA grey levels, after a light blur against sensor noise."""
    # Largest difference over the colour channels: a white or yellow brick on the light table has almost the same
    # grey level as the table (grey stat 0.000 on the real cell, 2026-12-06) but differs in blue / shading.
    # Never smaller than the grey difference. Needs a fresh empty reference (tape edges are strong in colour).
    a = cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA)
    b = cv2.resize(ref, (size, size), interpolation=cv2.INTER_AREA)
    d = np.abs(cv2.GaussianBlur(a, (5, 5), 0).astype(np.int16) - cv2.GaussianBlur(b, (5, 5), 0).astype(np.int16))
    if d.ndim == 3:
        d = d.max(axis=2)
    return float((d > PRESENCE_PIXEL_DELTA).mean())


@dataclass
class ModelMeta:
    threshold: float
    margin: float
    presence_threshold: Optional[float] = None
    presence_ref: Optional[str] = None
    heat_lo: float = 0.0                 # anomaly-map value shown as 0 in the heatmap
    heat_hi: float = 1.0                 # anomaly-map value shown as 1
    raw: dict[str, Any] | None = None

    @staticmethod
    def load(model_dir: Path) -> "ModelMeta":
        p = model_dir / "metadata.json"
        if not p.is_file():
            raise FileNotFoundError(f"{p} missing: run `secondlook inspect calibrate --view <view>` first")
        d = json.loads(p.read_text())
        c = d["calibration"]
        pres = d.get("presence") or {}
        return ModelMeta(c["threshold"], c["margin"], pres.get("threshold"), pres.get("reference"),
                         c.get("heat_lo", 0.0), c.get("heat_hi", 1.0), d)


class OVModel:
    """Compiled PatchCore IR with a static input shape and a compiled-model cache."""

    def __init__(self, xml: str | Path, device: str = "CPU", cache_dir: str | Path = ".ov_cache",
                 size: int = INPUT_SIZE, core: Any = None) -> None:
        import openvino as ov
        self.core = core or ov.Core()
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            self.core.set_property({"CACHE_DIR": str(Path(cache_dir).resolve())})
        model = self.core.read_model(str(xml))
        model.reshape({model.inputs[0]: [1, 3, size, size]})     # static shape: required for the NPU
        t = time.perf_counter()
        self.compiled = self.core.compile_model(model, device)
        self.compile_s = time.perf_counter() - t
        self.request = self.compiled.create_infer_request()
        self.device, self.size = device, size
        names = {n for o in self.compiled.outputs for n in o.get_names()}
        if "pred_score" not in names:
            raise ValueError(f"{xml}: no output named pred_score (outputs: {sorted(names)})")
        self.has_map = "anomaly_map" in names

    def __call__(self, x: np.ndarray) -> tuple[float, Optional[np.ndarray], float]:
        t = time.perf_counter()
        self.request.infer({0: x})
        ms = (time.perf_counter() - t) * 1000
        score = float(np.asarray(self.request.get_tensor("pred_score").data).ravel()[0])
        amap = None
        if self.has_map:
            amap = np.asarray(self.request.get_tensor("anomaly_map").data).reshape(self.size, self.size).copy()
        return score, amap, ms

    def warm(self, n: int = 3) -> float:
        x = np.zeros((1, 3, self.size, self.size), np.float32)
        t = time.perf_counter()
        self(x)
        first = (time.perf_counter() - t) * 1000
        for _ in range(n - 1):
            self(x)
        return first


class OpenVINOInspector:
    def __init__(self, view: str, model_dir: str | Path, source: Any, roi: Optional[list[int]] = None,
                 device: str = "CPU", decision_threshold: float = 0.5, decision_margin: float = 0.08,
                 presence_threshold: Optional[float] = None, precision: str = "FP16",
                 cache_dir: Optional[str | Path] = None, roi_mode: str = "fixed") -> None:
        # compiled-model cache; SECONDLOOK_OV_CACHE points it elsewhere (startup-bench: an empty one = cold)
        cache_dir = cache_dir or os.environ.get("SECONDLOOK_OV_CACHE") or ".ov_cache"
        self.view, self.source, self.roi = view, source, roi
        self.model_dir = Path(model_dir)
        xml = self.model_dir / ("model_int8.xml" if precision == "INT8" else "model.xml")
        if not xml.is_file():
            raise FileNotFoundError(f"{xml} missing: run `secondlook inspect all --view {view}`")
        self.meta = ModelMeta.load(self.model_dir)
        trained = (self.meta.raw or {}).get("roi_mode") or "fixed"
        if trained != roi_mode:                       # the crop must be made the same way as in training
            raise ValueError(f"{view}: views[{view}].roi_mode is {roi_mode!r} but {self.model_dir} was trained "
                             f"with {trained!r}; retrain (`secondlook inspect all --view {view}`) or set it back")
        self.roi_mode = roi_mode
        self.backdrop = None
        if roi_mode == "brick" and (self.model_dir / "backdrop.png").is_file():
            self.backdrop = cv2.imread(str(self.model_dir / "backdrop.png"))
        if precision == "INT8":
            q = (self.meta.raw or {}).get("int8") or {}
            if not q.get("calibration"):
                raise ValueError(f"{xml}: INT8 model has no calibration in metadata.json")
            c = q["calibration"]
            self.meta.threshold, self.meta.margin = c["threshold"], c["margin"]
        self.model = OVModel(xml, device, cache_dir)
        self.first_ms = self.model.warm()
        first = self.source.read() if self.source is not None else None
        if first is not None:
            self.check_resolution(first)                  # refuse to start on a resolution mismatch
        self.T, self.M = decision_threshold, decision_margin
        self.presence_threshold = presence_threshold if presence_threshold is not None else self.meta.presence_threshold
        self.ref = None
        if self.meta.presence_ref and self.presence_threshold is not None:
            ref = cv2.imread(str(self.model_dir / self.meta.presence_ref))
            if ref is None:
                raise FileNotFoundError(self.model_dir / self.meta.presence_ref)
            self.ref = ref
        log.info("%s inspector: %s on %s, compile %.2fs, first inference %.1f ms", view, xml.name, device,
                 self.model.compile_s, self.first_ms)

    def to_decision_scale(self, raw: float) -> float:
        # Clipped to [0, 1] for display; the unsure band lies well inside, so no verdict changes.
        s = self.T + (raw - self.meta.threshold) * (self.M / max(self.meta.margin, 1e-9))
        return min(max(s, 0.0), 1.0)

    def score_crop(self, c: np.ndarray) -> InspectionResult:
        """Presence on the ROI crop `c`; the model scores `c` (fixed) or the brick crop of it (brick)."""
        t0 = time.perf_counter()
        stat = presence_stat(c, self.ref) if self.ref is not None else None
        if stat is not None and stat < self.presence_threshold:
            return InspectionResult(False, None, 0.0, (time.perf_counter() - t0) * 1000, stat, crop=c,
                                    threshold=self.T)
        self.brick_box = None
        if self.roi_mode == "brick":
            from .brickroi import brick_crop
            b = brick_crop(c, self.backdrop)
            c, self.brick_box = b.crop, b.box
        raw, amap, ms = self.model(preprocess(c, self.model.size))
        heat = None
        if amap is not None:
            lo, hi = self.meta.heat_lo, self.meta.heat_hi
            heat = np.clip((amap - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)
        return InspectionResult(True, self.to_decision_scale(raw), ms, (time.perf_counter() - t0) * 1000, stat,
                                crop=c, heatmap=heat, threshold=self.T, raw_score=raw)

    def check_resolution(self, frame: np.ndarray) -> None:
        """The ROI is in pixels: refuse frames whose size differs from the trained frames."""
        want = (self.meta.raw or {}).get("frame_size")
        if want and [frame.shape[1], frame.shape[0]] != list(want):
            raise FrameError(f"{self.view}: camera delivers {frame.shape[1]}x{frame.shape[0]}, the model was "
                             f"trained on {want[0]}x{want[1]} frames; fix cameras.*.width/height (the ROI is in pixels)")

    def inspect(self) -> InspectionResult:
        t0 = time.perf_counter()
        frame = self.source.read_new() if hasattr(self.source, "read_new") else self.source.read()
        self.check_resolution(frame)
        res = self.score_crop(roi_crop(frame, self.roi))
        res.frame, res.roi = frame, self.roi
        box = getattr(self, "brick_box", None)
        if box and self.roi:                          # heatmap overlay: the brick square in frame pixels
            res.roi = [self.roi[0] + box[0], self.roi[1] + box[1], box[2], box[3]]
        res.total_ms = (time.perf_counter() - t0) * 1000
        return res

    def close(self) -> None:
        self.source.close()
