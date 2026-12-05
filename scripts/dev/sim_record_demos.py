"""DEV / M8: record scripted "pick the brick and present it" demos from the MuJoCo sim as a LeRobot dataset.

Runs in Physical AI Studio's Python (it has LeRobot 0.7), with this repo's src on the path:
    PYTHONPATH=src ~/physical-ai-hackathon/physical-ai-studio/application/backend/.venv/bin/python \
        scripts/dev/sim_record_demos.py --out work_sim/demos --episodes 20

The sim must run: physicalai-mujoco start --profile so101 --scene single_pick_place --no-gui --http-port 18080.
Each episode: put the cube at a random spot near the marked one, then a min-jerk trajectory (IK targets)
home -> above -> grasp -> close -> lift -> inspect, played at --fps on the simulated arm while recording
state (measured joints), action (commanded joints) and the wrist + overview camera images.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from secondlook.arm.motion import plan
from secondlook.twin.kinematics import SO101Model

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TASK = "pick the brick and present it"
SPEED = [60, 60, 60, 80, 120, 150]


def http_json(url: str, body: dict | None = None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 method="GET" if body is None else "POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3) as r:
        return json.loads(r.read() or b"null")


def snapshot(base: str, cam: str, size: tuple[int, int]) -> np.ndarray:
    with urllib.request.urlopen(f"{base}/cameras/{cam}/frame.jpg", timeout=3) as r:
        bgr = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(cv2.resize(bgr, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)


def episode_targets(k: SO101Model, cube_xy: tuple[float, float], fps: float, home: np.ndarray) -> list[np.ndarray]:
    seed = k.to_rad([0, -20, 20, 60, 0, 60])
    x, y = cube_xy
    def ik(xyz, dw):
        q, err = k.ik(xyz, seed, down_weight=dw)
        if err > 0.02:
            raise RuntimeError(f"IK residual {err * 1000:.0f} mm at {xyz}")
        return k.to_units(q)
    above, grasp = ik((x - 0.02, y, 0.08), 0.3), ik((x - 0.02, y, 0.018), 0.3)
    inspect = ik((0.20, 0.0, 0.22), 0.0)
    for q in (above, grasp):
        q[4], q[5] = 0.0, 60.0
    inspect[4], inspect[5] = -56.0, 0.0
    closed = grasp.copy(); closed[5] = 0.0
    lifted = above.copy(); lifted[5] = 0.0
    seq, cur = [], home.copy()
    for tgt, hold in ((above, 0.2), (grasp, 0.3), (closed, 0.6), (lifted, 0.2), (inspect, 1.5)):
        traj = plan(cur, tgt, SPEED, fps, speed_scale=0.8)
        seq += list(traj) + [tgt] * int(hold * fps)
        cur = tgt
    return seq


def main() -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from physicalai.robot.transport import SharedRobot
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="work_sim/demos")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--sim", default="http://127.0.0.1:18080")
    ap.add_argument("--robot", default="mujoco-so101-follow")
    ap.add_argument("--size", default="128x96", help="stored image size WxH")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    W, H = (int(v) for v in a.size.split("x"))
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    feats = {"observation.state": {"dtype": "float32", "shape": (6,), "names": JOINTS},
             "action": {"dtype": "float32", "shape": (6,), "names": JOINTS}}
    for cam in ("wrist", "overview"):
        feats[f"observation.images.{cam}"] = {"dtype": "image", "shape": (H, W, 3), "names": ["height", "width", "channels"]}
    ds = LeRobotDataset.create(repo_id="local/sim-present", fps=a.fps, features=feats, root=out, robot_type="so101",
                               use_videos=False)
    robot = SharedRobot.attach(a.robot, connect_timeout=10)
    robot.connect()
    rng = np.random.default_rng(a.seed)
    k = SO101Model(mapping="range")
    home = np.array([0.0, -95.0, 90.0, 60.0, 0.0, 10.0])
    period = 1.0 / a.fps
    kept = 0
    for ep in range(a.episodes):
        # reset: arm home, cube at a random spot near the marked one, random yaw
        cur = np.asarray(robot.get_observation().joint_positions, float)
        for q in plan(cur, home, SPEED, a.fps):
            robot.send_action(np.float32(q)); time.sleep(period)
        cube = (0.28 + rng.uniform(-0.02, 0.02), 0.05 + rng.uniform(-0.03, 0.03))
        yaw = rng.uniform(-0.3, 0.3)
        http_json(f"{a.sim}/objects/block1:joint/pose", {"position": [cube[0], cube[1], 0.02],
                                                         "wxyz": [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]})
        time.sleep(0.5)
        seq = episode_targets(k, cube, a.fps, home)
        t0 = time.monotonic()
        for i, tgt in enumerate(seq):
            obs = robot.get_observation()
            frame = {"observation.state": np.asarray(obs.joint_positions, np.float32),
                     "action": np.asarray(tgt, np.float32),
                     "observation.images.wrist": snapshot(a.sim, "wrist", (W, H)),
                     "observation.images.overview": snapshot(a.sim, "overview", (W, H)),
                     "task": TASK}
            robot.send_action(np.float32(tgt))
            ds.add_frame(frame)
            d = t0 + (i + 1) * period - time.monotonic()
            if d > 0:
                time.sleep(d)
        cube_z = http_json(f"{a.sim}/objects")[0]["position"][2]
        ok = cube_z > 0.1                                   # the cube is up at the inspect pose
        if ok:
            ds.save_episode()
            kept += 1
        else:
            ds.clear_episode_buffer()
        print(f"episode {ep + 1}: {len(seq)} frames, cube z {cube_z:.3f} -> {'kept' if ok else 'DISCARDED (dropped cube)'}",
              flush=True)
    ds.finalize()
    robot.disconnect()
    print(f"saved {kept} episodes to {out}")


if __name__ == "__main__":
    main()
