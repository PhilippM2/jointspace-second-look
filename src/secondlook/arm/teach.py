"""Teach waypoints by leader teleoperation: the follower mirrors the leader, under torque, and a typed name
saves the follower's MEASURED pose. Replaces hand-posing with torque off (sag, relax goes home first,
record re-enables torque).

Same mapping as physicalai's TeleopSource (leader joint positions -> follower action, identity in the shared
normalized units), but every command goes through RobotArm's SafetyFilter (limits + per-tick max_step), and
the start is a slow planned move (max_speed) to the leader's pose instead of a jump.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Optional

import numpy as np

from .robot_arm import GRIPPER, RobotArm

TEACH = ("above_pick", "pick", "inspect", "above_good", "drop_good", "above_bad", "drop_bad",
         "above_review", "drop_review")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
WRIST = (3, 4)                         # wrist_flex, wrist_roll
SWING_UNITS = 10.0
NAME = re.compile(r"^[a-z][a-z0-9_]*$")


def swing_warnings(poses: dict) -> list[str]:
    """pick vs above_pick: a wrist difference means the claw swings while it descends onto the brick."""
    if "pick" not in poses or "above_pick" not in poses:
        return []
    a, b = np.asarray(poses["above_pick"]["q"], float), np.asarray(poses["pick"]["q"], float)
    return [f"WARNING: pick and above_pick differ by {abs(b[j] - a[j]):.1f} units in {JOINTS[j]} (> {SWING_UNITS:g}): "
            "the claw would swing while descending; re-teach one of them" for j in WRIST
            if abs(b[j] - a[j]) > SWING_UNITS]


class Teacher:
    def __init__(self, arm: RobotArm, leader: Any, out: Callable[[str], None] = print) -> None:
        self.arm, self.leader, self.out = arm, leader, out

    def leader_pose(self) -> np.ndarray:
        return np.asarray(self.leader.get_observation().joint_positions, float)

    def approach(self, speed_scale: float = 0.3) -> None:
        """Slow planned move (max_speed, max_step) from the follower's pose to the leader's current pose."""
        self.arm.move_to(self.leader_pose(), "teach: approach the leader", speed_scale=speed_scale, settle_s=0.3)

    def step(self) -> None:
        """One teleop tick: leader pose -> safety filter -> follower, then read the follower back."""
        self.arm._send(self.leader_pose())                    # noqa: SLF001 - same path as every scripted tick
        self.arm._observe()                                   # noqa: SLF001

    def missing(self) -> list[str]:
        return [n for n in TEACH if n not in self.arm.wp.poses]

    def save(self, name: str) -> None:
        q = self.arm._observe().copy()                        # noqa: SLF001 - the measured pose, under torque
        old = self.arm.wp.poses.get(name)
        self.arm.wp.set(name, q.tolist(), "teach (leader teleop)")
        self.arm.wp.save()
        self.out(f"saved {name}{' (overwrote the old pose)' if old else ''} = "
                 + ", ".join(f"{j} {v:.1f}" for j, v in zip(JOINTS, q)) + f"  -> {self.arm.wp.path}")
        if name in ("pick", "above_pick"):
            for w in swing_warnings(self.arm.wp.poses):
                self.out(w)

    def prompt(self) -> None:
        m = self.missing()
        self.out(f"still missing: {', '.join(m) if m else 'none'}.  Type a name + Enter to save, q + Enter to quit.")

    def run(self, poll: Callable[[], Optional[str]]) -> None:
        """Mirror the leader at arm.hz until "q". poll() returns a typed line or None (never blocks).
        Any exception, Ctrl+C included, holds the follower's measured pose and propagates."""
        arm = self.arm
        period = 1.0 / arm.hz
        self.prompt()
        try:
            nxt = arm.clock()
            while True:
                line = poll()
                if line is not None:
                    name = line.strip()
                    if name == "q":
                        break
                    if not name:
                        pass
                    elif not NAME.match(name):
                        self.out(f"not a waypoint name: {name!r} (lowercase letters, digits, _)")
                    else:
                        self.save(name)
                        self.prompt()
                self.step()
                nxt += period
                d = nxt - arm.clock()
                if d > 0:
                    arm.sleep(d)
                else:
                    nxt = arm.clock()
        finally:
            arm.hold()                                        # q, Ctrl+C or an error: hold where it is


def make_leader(port: str, calibration: str, unit: str) -> Any:
    from physicalai_so101_plugin import SO101
    return SO101(port=port, calibration=calibration, unit=unit, role="leader")   # leader: torque stays off


def gripper_value(arm: RobotArm) -> float:
    return float(arm._observe()[GRIPPER])                     # noqa: SLF001
