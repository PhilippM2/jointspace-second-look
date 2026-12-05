"""The Arm protocol the state machine drives.

Implementations: MockArm (arm/mock.py), SimArm and RealArm (arm/robot_arm.py).
"""
from __future__ import annotations

from typing import Literal, Optional, Protocol

GraspState = Literal["ok", "empty", "unknown"]


class Arm(Protocol):
    def home(self) -> None: ...
    def present(self) -> None: ...                    # pick the next brick, hold it at the inspect pose
    def grasp_check(self) -> GraspState: ...          # after closing: brick in the jaws?
    def rotate_wrist(self, degrees: float) -> None: ...
    def present_view(self, name: str) -> None: ...    # extra held view (e.g. bottom): go to waypoint inspect_<name>
    def place(self, bowl: str) -> None: ...           # drop into the "good", "defect" or "review" bowl
    def stage(self) -> None: ...                      # flow staged: brick to the staging mark, set down, arm home
    def present_from_mark(self) -> None: ...          # flow staged: scripted pick from the mark, hold at inspect
    def telemetry(self) -> Optional[dict]: ...        # joints, effort, temperature (None if unavailable)
    def hold(self) -> None: ...                       # stop and hold the measured pose
