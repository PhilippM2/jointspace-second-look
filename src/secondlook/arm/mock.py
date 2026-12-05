"""Mock arm over the mock world.

Durations roughly match an SO-101 doing slow, safe moves. Joint angles for the
dashboard twin are synthesised from named poses (they are labelled mock data).
"""
from __future__ import annotations

from typing import Optional

from ..core.clock import Clock
from ..core.mock_world import MockWorld
from .base import GraspState

# Named poses in normalized units (body -100..100, gripper 0..100). Illustrative only.
MOCK_POSES = {
    "home":    [0.0, -95.0, 95.0, 60.0, 0.0, 10.0],
    "pick":    [0.0, 10.0, 20.0, 60.0, 0.0, 5.0],
    "inspect": [35.0, -30.0, 40.0, 0.0, 0.0, 5.0],
    "inspect_extra": [35.0, -30.0, 40.0, -90.0, 0.0, 5.0],   # wrist pitched: the underside toward the camera
    "good":    [-60.0, -10.0, 30.0, 40.0, 0.0, 60.0],
    "bad":     [70.0, -10.0, 30.0, 40.0, 0.0, 60.0],
    "review":  [-10.0, -45.0, 55.0, 35.0, 0.0, 60.0],   # third place position, in front of the arm
}


class MockArm:
    # seconds (invented, mock): stage = pick from the table + set down at the mark + home; present_mark = pick
    # from the mark to inspect (shorter: same pose every time)
    T = {"home": 1.5, "present": 4.0, "rotate": 1.2, "place": 3.0, "relook": 0.4, "present_view": 1.5,
         "stage": 6.0, "present_mark": 3.5, "station_pick": 2.5, "station_release": 1.0, "station_lift": 0.8,
         "station_turn": 4.0}

    def __init__(self, world: MockWorld, clock: Clock, on_motion=None, time_scale: float = 1.0) -> None:
        self.w, self.clock = world, clock
        if time_scale != 1.0:
            self.T = {k: v * time_scale for k, v in self.T.items()}
        self.joints = list(MOCK_POSES["home"])
        self.roll = 0.0
        self.on_motion = on_motion             # live mode: called with the joints at 10 Hz while moving

    def _go(self, pose: str, seconds: float) -> None:
        target = list(MOCK_POSES[pose])
        if self.on_motion is None or not getattr(self.clock, "pace", False):
            self.joints = target
            self.clock.spend(seconds)
            return
        start, n = list(self.joints), max(1, int(seconds * 10))
        for i in range(1, n + 1):
            self.joints = lerp_pose(start, target, i / n)
            self.clock.spend(seconds / n)
            self.on_motion(self.joints)

    def home(self) -> None:
        self.roll = 0.0
        self._go("home", self.T["home"])

    def reset_home(self) -> str:
        self.home()
        return "moved"

    def present(self) -> None:
        if self.w.done:                  # a re-grasp keeps the same brick
            self.w.idx += 1
            self.w.done = False
        self.w.roll = 0
        self.w.at_view = None
        self.roll = -56.5
        self.w.holding = self.w.rng.random() >= self.w.pick_fail_rate
        self._lose_on_the_way()
        self._go("inspect", self.T["present"])
        self.joints[4] = self.roll

    def _lose_on_the_way(self) -> None:
        """lose_rate > 0: remember the grasp, then maybe drop the brick between the pick and the inspect spot."""
        self.grasped = self.w.holding
        if self.w.lose_rate and self.w.holding and self.w.rng.random() < self.w.lose_rate:
            self.w.holding = False

    def stage(self) -> None:
        """Staged flow: the next brick goes to the staging mark (no pick failure here: it is re-tried below)."""
        if self.w.done:
            self.w.idx += 1
            self.w.done = False
        self.w.holding = False
        self.w.at_view = None
        self._go("pick", self.T["stage"] - self.T["home"])
        self._go("home", self.T["home"])

    def present_from_mark(self) -> None:
        self.w.roll = 0
        self.w.at_view = None
        self.roll = -56.5
        self.w.holding = self.w.rng.random() >= self.w.pick_fail_rate
        self._lose_on_the_way()
        self._go("inspect", self.T["present_mark"])
        self.joints[4] = self.roll

    # ------------------------------------------------------------------ flow: station
    # The brick lies on the station (the world's `upcoming` brick) until station_pick takes it; w.roll is the
    # side toward the inspection camera, turned by station_turn.
    def park(self) -> None:
        self._go("home", self.T["home"])

    def station_pick(self) -> None:
        if self.w.done:                  # a new brick on the station (a retry keeps the same brick)
            self.w.idx += 1
            self.w.done = False
        self.station = True
        self.w.at_view = None
        self.w.holding = self.w.rng.random() >= self.w.pick_fail_rate
        self.grasped = self.w.holding
        self._go("pick", self.T["station_pick"])

    def station_release(self) -> None:
        self.w.holding = False
        self.clock.spend(self.T["station_release"])

    def station_lift(self) -> None:
        self.clock.spend(self.T["station_lift"])

    def station_turn(self, degrees: float) -> None:
        self.w.roll = (self.w.roll + round(degrees / 90)) % 4
        self.w.holding = False           # set back down on the station
        self._go("pick", self.T["station_turn"])

    def present_view(self, name: str) -> None:
        """Move the held brick to an extra held view's waypoint (inspect_<name>), e.g. the bottom look."""
        self.w.at_view = name
        roll = self.roll
        self._go("inspect_extra", self.T["present_view"])
        self.joints[4] = roll

    def grasp_check(self) -> GraspState:
        if getattr(self, "station", False):          # station flow: the gripper reports what it closed on
            return "ok" if self.w.holding else "empty"
        if self.w.lose_rate:             # mock with drops: the gripper reports what it closed on
            return "ok" if getattr(self, "grasped", False) else "empty"
        return "unknown"                 # the mock reports an empty grasp through the side view instead

    def rotate_wrist(self, degrees: float) -> None:
        self.w.roll = (self.w.roll + round(degrees / 90)) % 4
        # Display only: the SO-101 roll range is about 318 degrees over 200 normalized units.
        self.roll = 56.5 if self.roll <= 0 else -56.5
        if self.on_motion is not None and getattr(self.clock, "pace", False):
            start = list(self.joints)
            target = list(self.joints)
            target[4] = self.roll
            for i in range(1, 13):
                self.joints = lerp_pose(start, target, i / 12)
                self.clock.spend(self.T["rotate"] / 12)
                self.on_motion(self.joints)
        else:
            self.joints[4] = self.roll
            self.clock.spend(self.T["rotate"])

    def relook(self, wiggle_deg: float) -> None:
        """Small wrist wiggle and back: the same face stays toward the camera (mock: time only)."""
        self.clock.spend(self.T["relook"])

    def place(self, bowl: str) -> None:
        if isinstance(bowl, bool):
            bowl = "defect" if bowl else "good"
        self.w.holding = False
        self.w.at_view = None
        self.w.done = True
        self.w.roll = 0                  # the next brick arrives with its front toward the camera
        self.placed = bowl
        self._go({"good": "good", "defect": "bad", "review": "review"}[bowl], self.T["place"])

    def telemetry(self) -> Optional[dict]:
        # Synthetic, labelled mock: positions from the named poses, no effort or temperature.
        return {"positions": list(self.joints), "effort": None, "temperature": None, "source": "mock"}

    def hold(self) -> None:
        pass


def lerp_pose(a: list[float], b: list[float], s: float) -> list[float]:
    """Minimum-jerk blend between two poses, s in [0, 1] (used by the live mock)."""
    s = min(max(s, 0.0), 1.0)
    k = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    return [x + (y - x) * k for x, y in zip(a, b)]

