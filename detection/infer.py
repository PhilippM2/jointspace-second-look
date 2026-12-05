"""Live / one-shot multi-camera anomaly detection.

    python -m detection.infer                          # live view, all cameras, config device
    python -m detection.infer --device NPU             # all models on NPU
    python -m detection.infer --once                   # grab one set, print JSON, exit
    python -m detection.infer --mock                   # mock cameras + mock models (no hardware)
    python -m detection.infer --images data/anomaly    # offline: <dir>/<cam>/... sets by file stem

Live keys: SPACE = run detection on current set (or --continuous), s = save
visualization to outputs/anomaly/, q = quit.
Every result is printed as one JSON line (the structured signal for the policy) and
latencies are appended to --log-csv if given.
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from detection.cameras import crop_roi, grab_set, open_cameras
from detection.config import camera_names, load_config, repo_path
from detection.detector import DetectionResult, MultiCamDetector, overlay_heatmap

log = logging.getLogger("infer")


def render(frames: dict[str, np.ndarray], res: DetectionResult | None, cfg, height: int = 300) -> np.ndarray:
    tiles = []
    for cam, f in frames.items():
        roi = cfg["cameras"][cam].get("roi")
        crop = crop_roi(f, roi)
        if res is not None:
            crop = overlay_heatmap(crop, res.heatmaps.get(cam))
            c = res.cameras[cam]
            reg = c.get("region") or {}
            if reg.get("bbox"):
                x, y, w, h = reg["bbox"]
                ox, oy = (roi[0], roi[1]) if roi else (0, 0)
                cv2.rectangle(crop, (x - ox, y - oy), (x - ox + w, y - oy + h), (255, 255, 255), 2)
            txt = f"{cam} {c['score']:.2f}/{c['threshold']:.2f} {c['latency_ms']['infer']:.1f}ms {c['device']}"
            color = (0, 0, 255) if c["is_defect"] else (0, 200, 0)
        else:
            txt, color = cam, (255, 255, 255)
        s = height / crop.shape[0]
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), height))
        cv2.putText(crop, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(crop, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        tiles.append(crop)
    canvas = np.hstack(tiles)
    bar = np.zeros((40, canvas.shape[1], 3), np.uint8)
    if res is not None:
        bar[:] = (0, 0, 180) if res.is_defect else (0, 140, 0)
        cv2.putText(bar, f"{res.label.upper()}  fused={res.fused_score:.2f}  total={res.total_latency_ms:.1f} ms",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return np.vstack([canvas, bar])


class LatencyLog:
    FIELDS = ["timestamp", "camera", "device", "pre_ms", "infer_ms", "post_ms", "score", "label"]

    def __init__(self, path: str | None):
        self.f = None
        if path:
            p = repo_path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            new = not p.exists()
            self.f = open(p, "a", newline="", encoding="utf-8")
            self.w = csv.DictWriter(self.f, fieldnames=self.FIELDS)
            if new:
                self.w.writeheader()

    def write(self, res: DetectionResult) -> None:
        if not self.f:
            return
        for cam, c in res.cameras.items():
            lat = c["latency_ms"]
            self.w.writerow({"timestamp": f"{res.timestamp:.3f}", "camera": cam, "device": c["device"],
                             "pre_ms": lat["pre"], "infer_ms": lat["infer"], "post_ms": lat["post"],
                             "score": c["score"], "label": res.label})
        self.f.flush()


def iter_image_sets(root: Path, cams: list[str]):
    """Yield (stem, {cam: frame}) for stems present for every camera (any subfolder)."""
    per_cam = {c: {p.stem: p for p in (root / c).rglob("*.png") if "raw" not in p.parts} for c in cams}
    common = sorted(set.intersection(*(set(d) for d in per_cam.values())))
    for stem in common:
        yield stem, {c: cv2.imread(str(per_cam[c][stem])) for c in cams}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--device", help="override inference.device for all cameras (CPU/GPU/NPU/AUTO)")
    ap.add_argument("--mock", action="store_true", help="mock cameras AND mock models")
    ap.add_argument("--mock-cameras", action="store_true", help="mock cameras, real models")
    ap.add_argument("--images", help="offline mode: folder with <cam>/ subfolders (e.g. data/anomaly)")
    ap.add_argument("--once", action="store_true", help="grab one set, print JSON, exit")
    ap.add_argument("--continuous", action="store_true", help="detect on every frame instead of on SPACE")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--log-csv", default=None, help="append per-camera latencies to this CSV")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    names = camera_names(cfg, args.cameras)
    if args.mock:  # make some mock frames defective so the demo shows both labels
        for n in names:
            cfg["cameras"][n].setdefault("mock_defect_prob", 0.3)
    det = MultiCamDetector(cfg, names, device=args.device, mock=args.mock)
    lat_log = LatencyLog(args.log_csv)

    # ---- offline mode ------------------------------------------------------
    if args.images:
        n = n_def = 0
        det.rois = {c: None for c in names}  # images on disk are already ROI-cropped
        for stem, frames in iter_image_sets(repo_path(args.images), names):
            res = det.detect(frames)
            lat_log.write(res)
            n += 1
            n_def += res.is_defect
            print(stem, res.to_json(), flush=True)
        log.info("%d sets, %d defect", n, n_def)
        return

    # ---- live / mock cameras -----------------------------------------------
    force = "mock" if (args.mock or args.mock_cameras) else None
    cams = open_cameras(cfg, names, force_backend=force)
    out_dir = repo_path("outputs/anomaly")
    try:
        if args.once:
            frames, _ = grab_set(cams)
            res = det.detect(frames)
            lat_log.write(res)
            print(res.to_json(), flush=True)
            return
        res = None
        if not args.no_window:
            cv2.namedWindow("anomaly detection", cv2.WINDOW_NORMAL)
            cv2.setWindowProperty("anomaly detection", cv2.WND_PROP_TOPMOST, 1)
        while True:
            frames, skew = grab_set(cams)
            if args.continuous:
                res = det.detect(frames)
                lat_log.write(res)
                print(res.to_json(), flush=True)
            if args.no_window:
                if not args.continuous:
                    res = det.detect(frames)
                    lat_log.write(res)
                    print(res.to_json(), flush=True)
                time.sleep(0.5)
                continue
            vis = render(frames, res, cfg)
            cv2.imshow("anomaly detection", vis)
            key = cv2.waitKey(10) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                res = det.detect(frames)
                lat_log.write(res)
                print(res.to_json(), flush=True)
            elif key == ord("s"):
                out_dir.mkdir(parents=True, exist_ok=True)
                p = out_dir / f"vis_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(p), vis)
                log.info("saved %s", p)
    finally:
        for c in cams.values():
            c.stop()
        if not (args.once or args.no_window):
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
