"""DEV / M8: write runtime.yaml next to an ACT OpenVINO export so the policy drives the MuJoCo sim.

    python scripts/dev/act_sim_runtime.py work_sim/act_export --device CPU

Same shape as Studio's export: physicalai.runtime.RobotRuntime with a SharedRobot (the sim owner),
IPCamera streams from the sim's HTTP server (as Studio does for simulated cameras) and a PolicySource.
"""
import argparse
from pathlib import Path

import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export_root")
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--sim", default="http://127.0.0.1:18080")
    ap.add_argument("--robot", default="mujoco-so101-follow")
    a = ap.parse_args()
    root = Path(a.export_root)
    cams = {c: {"class_path": "physicalai.capture.IPCamera",
                "init_args": {"url": f"{a.sim}/cameras/{c}/mjpeg", "fps": 30}} for c in ("wrist", "overview")}
    doc = {"class_path": "physicalai.runtime.RobotRuntime", "init_args": {
        "robot": {"class_path": "physicalai.robot.SharedRobot", "init_args": {"name": a.robot}},
        "cameras": cams,
        "fps": a.fps,
        "action_source": {"class_path": "physicalai.runtime.PolicySource", "init_args": {
            "model": {"class_path": "physicalai.inference.InferenceModel",
                      "init_args": {"export_dir": "./exports/openvino", "backend": "openvino", "device": a.device}},
            "execution": {"class_path": "physicalai.runtime.SyncExecution", "init_args": {}},
            "action_queue": {"class_path": "physicalai.runtime.ChunkedActionQueue",
                             "init_args": {"smoother": {"class_path": "physicalai.runtime.LerpSmoother", "init_args": {}}}},
        }},
    }}
    (root / "runtime.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    print(f"wrote {root / 'runtime.yaml'}")


if __name__ == "__main__":
    main()
