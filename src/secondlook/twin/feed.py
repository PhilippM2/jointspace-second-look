"""Mirror-twin feed: telemetry (robot units) -> joint angles, link positions and ESTIMATED gravity load.

Runs in the dashboard process (it never touches hardware). Gravity torque comes from the SO-101
MuJoCo model at the measured pose (bias forces at zero velocity) and is shown as a share of the
servo's stall torque. The servos have no torque sensors: these values are estimates.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .kinematics import JOINTS, SO101Model

BODIES = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")


class TwinFeed:
    def __init__(self, mapping: str = "range", calibration: Optional[str] = None) -> None:
        cal = json.loads(Path(calibration).read_text()) if calibration else None
        if mapping == "calibration_midpoint" and cal is None:
            raise ValueError("calibration_midpoint mapping needs the calibration JSON")
        self.k = SO101Model(mapping=mapping, calibration=cal)
        self.mapping = mapping
        mj = self.k.mj
        self.body_ids = [i for i in (mj.mj_name2id(self.k.m, mj.mjtObj.mjOBJ_BODY, b) for b in BODIES) if i >= 0]

    def frame(self, positions: list[float], effort: Optional[list] = None,
              temperature: Optional[list] = None) -> dict[str, Any]:
        q = self.k.to_rad(positions)
        share = self.k.stall_share(q)                     # mj_forward done here: positions below are current
        pts = [self.k.d.xpos[i].tolist() for i in self.body_ids] + [self.k.d.site_xpos[self.k.site].tolist()]
        return {"joints": list(JOINTS), "units": [float(v) for v in positions],
                "angles_deg": np.degrees(q).round(1).tolist(), "points": pts,
                "gravity_share_est": np.round(share, 3).tolist(),
                "effort": effort, "temperature": temperature, "mapping": self.mapping}
