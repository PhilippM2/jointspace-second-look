"""DEV / M8: run an ACT OpenVINO export through physicalai's RobotRuntime on the MuJoCo sim, a few trials.

    PYTHONPATH=src <studio venv>/bin/python scripts/dev/act_sim_trials.py work_sim/act_export --trials 5

Each trial: arm home, cube at a random spot (seed differs from the demos), RobotRuntime.from_config(runtime.yaml)
runs for --seconds, then the cube's position decides: presented = cube lifted above 0.1 m (it was carried up).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request

import numpy as np

from secondlook.arm.motion import plan


def http(url, body=None):
    req = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(),
                                 method="GET" if body is None else "POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3) as r:
        return json.loads(r.read() or b"null")


class Track:
    def __init__(self):
        self.q, self.ticks, self.t_first = [], 0, None

    def on_tick(self, ev):
        self.ticks += 1
        self.t_first = self.t_first or time.monotonic()
        self.q.append(np.asarray(ev.robot_state.joint_positions, float))


def main() -> None:
    from physicalai.robot.transport import SharedRobot
    from physicalai.runtime import RobotRuntime
    ap = argparse.ArgumentParser()
    ap.add_argument("export_root")
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--sim", default="http://127.0.0.1:18080")
    ap.add_argument("--seed", type=int, default=123)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    home = np.array([0.0, -95.0, 90.0, 60.0, 0.0, 10.0])
    results = []
    os.chdir(a.export_root)                                  # runtime.yaml uses ./exports/openvino
    for t in range(a.trials):
        r = SharedRobot.attach("mujoco-so101-follow", connect_timeout=10)
        r.connect()
        cur = np.asarray(r.get_observation().joint_positions, float)
        for q in plan(cur, home, [60, 60, 60, 80, 120, 150], 30):
            r.send_action(np.float32(q)); time.sleep(1 / 30)
        cube = (0.28 + rng.uniform(-0.02, 0.02), 0.05 + rng.uniform(-0.03, 0.03))
        yaw = rng.uniform(-0.3, 0.3)
        http(f"{a.sim}/objects/block1:joint/pose", {"position": [cube[0], cube[1], 0.02],
                                                     "wxyz": [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]})
        time.sleep(0.5)
        r.disconnect()
        track = Track()
        rt = RobotRuntime.from_config("runtime.yaml")
        rt._bus._callbacks.append(track)                    # noqa: SLF001 - observe ticks for the report
        t0 = time.monotonic()
        with rt:
            steps = rt.run(duration_s=a.seconds)
        wall = time.monotonic() - t0
        pos = http(f"{a.sim}/objects")[0]["position"]
        Q = np.array(track.q)
        moved = float(np.abs(Q - Q[0]).max()) if len(Q) else 0.0
        ok = pos[2] > 0.10
        results.append(ok)
        print(f"trial {t + 1}: cube at ({cube[0]:.3f}, {cube[1]:.3f}) -> final ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}) "
              f"{'PRESENTED' if ok else 'not presented'}; {steps} ticks in {wall:.1f}s, max joint travel {moved:.1f} units, "
              f"final {np.round(Q[-1], 1).tolist() if len(Q) else '-'}", flush=True)
    print(f"presented {sum(results)}/{len(results)}")


if __name__ == "__main__":
    main()
