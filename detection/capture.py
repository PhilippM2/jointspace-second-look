"""Live preview of all cameras + capture of synchronized image sets.

    python -m detection.capture --config configs/anomaly_detection.yaml
    python -m detection.capture --mock            # no hardware needed

Keys (in the preview window):
    g        save current set as GOOD    -> <data_root>/<cam>/good/<stem>.png
    d        save current set as DEFECT  -> <data_root>/<cam>/defect/<stem>.png
    1..9     select camera for ROI picking (order as in the config)
    r        draw ROI on the selected camera; prints a YAML line to paste into the config
    q / ESC  quit

The ROI crop (from the config) is what gets saved into good/defect and used for
training. The full frame is additionally saved to <cam>/raw/<label>/ so you can
re-crop later. All cameras of one set share the same file stem.
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime

import cv2
import numpy as np

from detection.cameras import crop_roi, grab_set, open_cameras
from detection.config import camera_names, data_dir, load_config

log = logging.getLogger("capture")
LABEL_KEYS = {ord("g"): "good", ord("d"): "defect"}


def count_images(cfg, cams: list[str]) -> dict[str, dict[str, int]]:
    out = {}
    for c in cams:
        out[c] = {lab: len(list((data_dir(cfg, c) / lab).glob("*.png"))) for lab in ("good", "defect")}
    return out


def tile(frames: dict[str, np.ndarray], rois: dict[str, list | None], selected: str,
         counts: dict[str, dict[str, int]], height: int = 360) -> np.ndarray:
    tiles = []
    for name, f in frames.items():
        vis = f.copy()
        roi = rois.get(name)
        if roi:
            x, y, w, h = (int(v) for v in roi)
            cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
        s = height / vis.shape[0]
        vis = cv2.resize(vis, (int(vis.shape[1] * s), height))
        c = counts[name]
        color = (0, 255, 255) if name == selected else (255, 255, 255)
        cv2.putText(vis, f"{name}  good:{c['good']}  defect:{c['defect']}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(vis, f"{name}  good:{c['good']}  defect:{c['defect']}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        tiles.append(vis)
    canvas = np.hstack(tiles)
    cv2.putText(canvas, "g=good  d=defect  1-9=select cam  r=ROI  q=quit",
                (8, canvas.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    return canvas


def save_set(cfg, frames: dict[str, np.ndarray], label: str) -> str:
    stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    for cam, frame in frames.items():
        roi = cfg["cameras"][cam].get("roi")
        out = data_dir(cfg, cam) / label
        raw = data_dir(cfg, cam) / "raw" / label
        out.mkdir(parents=True, exist_ok=True)
        raw.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / f"{stem}.png"), crop_roi(frame, roi))
        cv2.imwrite(str(raw / f"{stem}.png"), frame)
    return stem


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cameras", nargs="*", help="subset of camera names (default: all)")
    ap.add_argument("--mock", action="store_true", help="synthetic frames instead of hardware")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    names = camera_names(cfg, args.cameras)
    rois = {n: cfg["cameras"][n].get("roi") for n in names}
    selected = names[0]
    cams = open_cameras(cfg, names, force_backend="mock" if args.mock else None)
    log.info("Opened cameras: %s", names)
    if "wrist" in names:
        log.info("Reminder: move the SO-101 to the fixed inspection pose before saving sets.")

    counts = count_images(cfg, names)
    win = "capture"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)  # don't hide behind the IDE
    try:
        while True:
            frames, skew = grab_set(cams)
            cv2.imshow(win, tile(frames, rois, selected, counts))
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in LABEL_KEYS:
                label = LABEL_KEYS[key]
                stem = save_set(cfg, frames, label)
                counts = count_images(cfg, names)
                log.info("saved %-6s set %s (skew %.0f ms)  %s", label, stem, skew * 1000,
                         {c: counts[c][label] for c in names})
            elif ord("1") <= key <= ord("9") and key - ord("1") < len(names):
                selected = names[key - ord("1")]
                log.info("selected camera: %s", selected)
            elif key == ord("r"):
                f, _ = cams[selected].latest()
                x, y, w, h = cv2.selectROI(f"ROI {selected} (ENTER=ok, c=cancel)", f, showCrosshair=True)
                cv2.destroyWindow(f"ROI {selected} (ENTER=ok, c=cancel)")
                if w and h:
                    rois[selected] = [int(x), int(y), int(w), int(h)]
                    print(f"\n# paste into configs/anomaly_detection.yaml -> cameras.{selected}:\n"
                          f"    roi: [{x}, {y}, {w}, {h}]\n", flush=True)
                    cfg["cameras"][selected]["roi"] = rois[selected]  # used for this session
            time.sleep(0.001)
    finally:
        for c in cams.values():
            c.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
