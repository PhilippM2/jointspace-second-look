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
    # flow: station (the brick is inspected lying on the pick station)
    def park(self) -> None: ...                       # go to pick_station.park: out of the inspection camera's view
    def station_pick(self) -> None: ...               # open, above_pick, pick, close (grasp_check() tells if it held)
    def station_release(self) -> None: ...            # missed grasp: open, back to above_pick
    def station_lift(self) -> None: ...               # held brick up to above_pick (before going to a bin)
    def station_turn(self, degrees: float) -> None: ...   # held brick: up, roll, set back down turned, open, up
    def telemetry(self) -> Optional[dict]: ...        # joints, effort, temperature (None if unavailable)
    def hold(self) -> None: ...                       # stop and hold the measured pose
