"""SO-101 kinematics and statics from the vendored MuJoCo model.

- unit mapping: robot interface units (normalized) <-> model joint angles (rad)
- forward kinematics of the gripper frame
- gravity torque per joint at a pose (bias forces at zero velocity) and its share of stall torque
- damped-least-squares IK (used to generate simulator waypoints)

Unit mapping. In the MuJoCo sim the normalized value maps linearly over the model's
joint range (physicalai_mujoco_plugin/channels.py). On the real arm the normalized
value maps over the *calibrated tick range*; LeRobot's degree convention puts zero at
the calibrated range midpoint. Whether that midpoint coincides with the model's zero
must be checked on site (docs/ONSITE_TODO.md), by comparing FK with a measured tip
position at a few poses.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

MODEL_XML = Path(__file__).parent / "so101_model" / "so101_nomesh.xml"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
KGCM = 0.0980665
# Stall torque of the STS3215 7.4 V servo: 16.5 kg*cm at 6 V; on the kit's 5 V supply about 5/6 of that.
STALL_NM = {"7.4V servo on 5V": 16.5 * 5 / 6 * KGCM, "12V servo on 12V": 30 * KGCM}
DEFAULT_STALL = "7.4V servo on 5V"


@lru_cache(maxsize=2)
def load(path: str = str(MODEL_XML)):
    import mujoco
    m = mujoco.MjModel.from_xml_path(path)
    return m


class SO101Model:
    def __init__(self, path: Optional[str] = None, mapping: str = "range",
                 calibration: Optional[dict] = None) -> None:
        import mujoco
        self.mj = mujoco
        self.m = load(str(path or MODEL_XML))
        self.d = mujoco.MjData(self.m)
        self.site = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.lo, self.hi = self.m.jnt_range[:, 0].copy(), self.m.jnt_range[:, 1].copy()
        self.mapping, self.calibration = mapping, calibration

    # ------------------------------------------------------------------ units
    def to_rad(self, units: Sequence[float]) -> np.ndarray:
        u = np.asarray(units, float)
        if self.mapping == "range":                     # MuJoCo sim: linear over the model range
            frac = np.empty(6)
            frac[:5] = (u[:5] + 100.0) / 200.0
            frac[5] = u[5] / 100.0
            return self.lo + np.clip(frac, 0, 1) * (self.hi - self.lo)
        if self.mapping == "calibration_midpoint":      # real arm: degrees from the calibrated midpoint
            q = np.zeros(6)
            for i, name in enumerate(JOINTS[:5]):
                c = self.calibration[name]
                span = c["range_max"] - c["range_min"]
                ticks = c["range_min"] + (u[i] + 100.0) / 200.0 * span
                q[i] = np.radians((ticks - (c["range_min"] + c["range_max"]) / 2) * 360 / 4095)
            q[5] = self.lo[5] + np.clip(u[5] / 100.0, 0, 1) * (self.hi[5] - self.lo[5])
            return q
        raise ValueError(f"unknown mapping {self.mapping!r}")

    def to_units(self, q: Sequence[float]) -> np.ndarray:
        if self.mapping != "range":
            raise NotImplementedError("to_units is only needed for the sim mapping")
        qa = np.asarray(q, float)
        frac = (qa - self.lo) / (self.hi - self.lo)
        u = np.empty(6)
        u[:5] = frac[:5] * 200.0 - 100.0
        u[5] = frac[5] * 100.0
        return u

    # ------------------------------------------------------------------ kinematics / statics
    def fk(self, q: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Gripper-frame position (m, robot base frame) and rotation matrix."""
        self.d.qpos[:] = q
        self.mj.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def gravity(self, q: Sequence[float], payload_kg: float = 0.0) -> np.ndarray:
        """Joint torques (N*m) that hold the arm still at q: MuJoCo bias forces at zero velocity."""
        self.d.qpos[:] = q
        self.d.qvel[:] = 0
        self.mj.mj_forward(self.m, self.d)
        tau = self.d.qfrc_bias.copy()
        if payload_kg:
            jacp = np.zeros((3, self.m.nv))
            self.mj.mj_jacSite(self.m, self.d, jacp, None, self.site)
            tau += jacp.T @ np.array([0, 0, payload_kg * 9.81])
        return tau

    def stall_share(self, q: Sequence[float], stall: str = DEFAULT_STALL, payload_kg: float = 0.0) -> np.ndarray:
        return np.abs(self.gravity(q, payload_kg)) / STALL_NM[stall]

    def ik(self, target: Sequence[float], q0: Sequence[float], down_weight: float = 0.05,
           iters: int = 300, roll: Optional[float] = None) -> tuple[np.ndarray, float]:
        """Position IK for the gripper frame with the tool axis pointing down (soft constraint).

        Solves for the first four joints; wrist roll and gripper keep q0 (or `roll`).
        Returns (q, position error in metres).
        """
        q = np.asarray(q0, float).copy()
        if roll is not None:
            q[4] = roll
        tgt = np.asarray(target, float)
        jacp = np.zeros((3, self.m.nv))
        jacr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            pos, R = self.fk(q)
            self.mj.mj_comPos(self.m, self.d)               # the Jacobian needs com-based quantities
            self.mj.mj_jacSite(self.m, self.d, jacp, jacr, self.site)
            e_pos = tgt - pos
            tool = R[:, 0]                                   # gripperframe x axis = approach (wrist -> fingertips)
            e_rot = np.cross(tool, np.array([0.0, 0.0, -1.0]))
            e = np.concatenate([e_pos, down_weight * e_rot])
            J = np.vstack([jacp[:, :4], down_weight * jacr[:, :4]])
            lam = 1e-3
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(6), e)
            q[:4] = np.clip(q[:4] + dq, self.lo[:4], self.hi[:4])
            if np.linalg.norm(e_pos) < 5e-4:
                break
        return q, float(np.linalg.norm(tgt - self.fk(q)[0]))
