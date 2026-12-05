"""DEV ONLY: capture inspection images from the MuJoCo sim (single_pick_place, http port in cell.sim.yaml).

top view : cube on the marked spot (small random offsets and yaw), arm at home; empty = cube moved away
side view: cube held at the inspect pose, both roll faces; empty = inspect pose without a cube
Each split is its own capture session. Defects are added afterwards as SYNTHETIC drawings.

    python scripts/dev/sim_capture.py --data data_sim
    python scripts/dev/sim_capture.py --staged --data data_sim_staged   # flow staged: top view at the mark only
"""
import argparse
import json
import math
import time
import urllib.request

import numpy as np

from secondlook.arm.factory import build_arm
from secondlook.core.config import load_config
from secondlook.inspect_train.dataset import synth_defects
from secondlook.vision.capture import capture
from secondlook.vision.frames import HttpSnapshotSource


def pose(base, joint, pos, yaw=0.0):
    body = json.dumps({"position": list(pos), "wxyz": [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]}).encode()
    urllib.request.urlopen(urllib.request.Request(f"{base}/objects/{joint}/pose", data=body, method="POST",
                                                  headers={"Content-Type": "application/json"}), timeout=2).read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/cell.sim.yaml")
    ap.add_argument("--data", default="data_sim")
    ap.add_argument("--staged", action="store_true", help="top view only, cube on the staging mark (staged_roi)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    spot = (0.28, 0.05)
    if a.staged:                                   # the staging mark and its ROI (flow: staged)
        cfg.flow = "staged"
        from secondlook.core.config import apply_flow
        apply_flow(cfg)
        spot = (0.28, -0.10)
    base = cfg.arm.sim_http
    src = HttpSnapshotSource(f"{base}/cameras/overview/frame.jpg")
    rng = np.random.default_rng(0)
    closers = []
    if a.staged:
        cfg.views = [v for v in cfg.views if v.when == "before_pick"]   # no held-view waypoint checks needed
    arm = build_arm(cfg, "sim", "scripted", None, closers, place_sim_brick=False)
    roi = {v.name: v.roi for v in cfg.views}
    plan = {"train": (12, 6), "val": (8, 4), "test": (8, 4)}        # (good frames per view, empty frames)
    try:
        for split, (n_good, n_empty) in plan.items():
            # top view: cube on the spot with small variations
            arm.home()
            for i in range(n_good):
                if a.staged:                      # as in the run: cube on the pick spot, the arm sets it down at the mark
                    pose(base, "block1:joint", (0.28 + rng.normal(0, 0.004), 0.05 + rng.normal(0, 0.004), 0.02),
                         rng.normal(0, 0.15))
                    time.sleep(0.4)
                    arm.stage()
                else:
                    pose(base, "block1:joint", (spot[0] + rng.normal(0, 0.004), spot[1] + rng.normal(0, 0.004), 0.02),
                         rng.normal(0, 0.15))
                time.sleep(0.4)
                capture(src.read, a.data, "top", split, "good", 1, 0, session=f"sim-top-{split}", roi=roi["top"],
                        source="sim overview")
            pose(base, "block1:joint", (0.05, 0.35, 0.02))            # cube away: empty spot
            time.sleep(0.4)
            capture(src.read, a.data, "top", split, "empty", n_empty, 0.1, session=f"sim-top-{split}",
                    roi=roi["top"], source="sim overview")
            if a.staged:
                continue
            # side view: cube held at the inspect pose, both faces
            arm.go("inspect")
            arm.gripper(cfg.arm.gripper.open, "open")
            time.sleep(0.4)
            capture(src.read, a.data, "side", split, "empty", n_empty, 0.1, session=f"sim-side-{split}",
                    roi=roi["side"], source="sim overview")
            for i in range(n_good // 2):
                pose(base, "block1:joint", (0.28, 0.05, 0.02), rng.normal(0, 0.1))
                time.sleep(0.3)
                arm.home()
                arm.present()
                for _ in range(2):
                    time.sleep(0.3)
                    capture(src.read, a.data, "side", split, "good", 1, 0, session=f"sim-side-{split}",
                            roi=roi["side"], source="sim overview")
                    arm.rotate_wrist(180)
                arm.place(defective=False)
            arm.home()
        for view in (("top",) if a.staged else ("top", "side")):
            for split in ("val", "test"):
                synth_defects(a.data, view, split, roi[view], 8, seed={"val": 1, "test": 2}[split] + (10 if view == "side" else 0))
        print("done")
    finally:
        for c in closers:
            c()


if __name__ == "__main__":
    main()
