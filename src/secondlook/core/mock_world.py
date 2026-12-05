"""Mock world: bricks with a defect on one face, and the six-face visibility model.

A brick picked from above in a parallel gripper, seen by a side camera at right
angles to the wrist-roll axis:
  - rolling in 90 degree steps cycles front -> jaw -> back -> jaw
  - the two jaw faces are covered by the jaws, so a defect there is never visible
  - the studs face the gripper palm, the bottom points along the roll axis
A top camera sees only the studs, and only while the brick lies on the table.
So top + side together cover 3 of 6 faces (studs, front, back).

The random number stream is consumed in exactly the same order as the seed
sorter, so the regression table in BUILD_SPEC.md 4.2 reproduces.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from .config import FACES

ROLL_RING = ("front", "jawL", "back", "jawR")      # faces around the roll axis, 90 degrees apart


@dataclass
class MockBrick:
    defect_face: Optional[str]      # one of FACES, or None for a good brick
    subtle: bool                    # subtle defects score near the threshold
    scenario: str = "plain"         # trial-plan scenario (mock cases: container, foreign_item, surface, ...)


class MockWorld:
    """Bricks with a defect on ONE face only, spread uniformly over all six faces."""

    def __init__(self, n: int, defect_rate: float, subtle_rate: float, pick_fail_rate: float,
                 seed: int) -> None:
        self.rng = random.Random(seed)
        self.bricks = [MockBrick(self.rng.choice(FACES) if self.rng.random() < defect_rate else None,
                                 self.rng.random() < subtle_rate) for _ in range(n)]
        self.pick_fail_rate = pick_fail_rate
        self.lose_rate = 0.0         # >0: the gripper reports its grasp, and a held brick can drop on the way
        self.idx = -1
        self.roll = 0                # index into ROLL_RING facing the side camera
        self.holding = False
        self.done = True             # current brick finished, so the next pick takes a new brick
        self.at_view: Optional[str] = None   # extra held view the brick is presented to (None: the side view)

    @classmethod
    def from_faces(cls, faces: list, subtle_rate: float, pick_fail_rate: float, seed: int,
                   scenarios: Optional[list] = None) -> "MockWorld":
        """Bricks from a trial plan: one entry per trial, the defect face or None for a good brick."""
        w = cls(0, 0.0, subtle_rate, pick_fail_rate, seed)
        sc = list(scenarios or [])
        w.bricks = [MockBrick(f, w.rng.random() < subtle_rate, (sc[i] if i < len(sc) and sc[i] else "plain"))
                    for i, f in enumerate(faces)]
        return w

    @property
    def brick(self) -> MockBrick:
        return self.bricks[self.idx]

    @property
    def upcoming(self) -> MockBrick:
        """The brick on the table that the next pick will take (for the top camera)."""
        return self.bricks[self.idx + 1] if self.done else self.bricks[self.idx]

    @property
    def side_face(self) -> str:
        return ROLL_RING[self.roll]

    def remaining(self) -> int:
        return len(self.bricks) - (self.idx + 1 if self.done else self.idx)
