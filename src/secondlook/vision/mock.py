"""Mock inspector over the mock world (same score model as the seed)."""
from __future__ import annotations

from typing import Optional

from ..core.mock_world import ROLL_RING, MockBrick, MockWorld
from .base import InspectionResult


class MockInspector:
    """view='side': the held brick's face toward the side camera.
    view='top': the studs of the brick still lying on the table."""

    def __init__(self, world: MockWorld, view: str = "side", kind: str = "held",
                 latency_ms: float = 6.0, faces: Optional[list] = None) -> None:
        self.w, self.view, self.kind, self.latency_ms = world, view, kind, latency_ms
        self.faces = list(faces or [])

    def _score(self, brick: MockBrick, visible_face: str) -> float:
        rng = self.w.rng
        if brick.scenario == "foreign_item":               # not a brick: far outside the trained good images
            return min(max(rng.gauss(0.96, 0.02), 0.0), 1.0)
        if brick.defect_face == visible_face:
            score = rng.gauss(0.54, 0.03) if brick.subtle else rng.gauss(0.75, 0.05)
        else:
            score = rng.gauss(0.30, 0.06)
        return min(max(score, 0.0), 1.0)

    @property
    def station(self) -> bool:
        """flow: station: a before_pick view that names sides (front, side) looks at the brick on the station."""
        return self.kind == "before_pick" and self.faces != ["studs"] and bool(self.faces)

    def table_present(self) -> bool:
        """Top view: is anything left on the table? (no score drawn: the random stream stays the seed's)"""
        return self.w.remaining() > 0

    def inspect(self) -> InspectionResult:
        if self.station:
            if self.w.remaining() <= 0:
                return InspectionResult(False, None, 0.5, 0.5, threshold=0.5)
            seen = ROLL_RING[self.w.roll]                   # on the table no jaw covers a side: all four visible
            face = self.faces[self.w.roll % len(self.faces)]
            return InspectionResult(True, self._score(self.w.upcoming, seen), self.latency_ms, self.latency_ms,
                                    face=face, threshold=0.5)
        if self.kind == "before_pick":
            if self.w.remaining() <= 0:                     # nothing left on the table
                return InspectionResult(False, None, 0.5, 0.5, face="studs", threshold=0.5)
            b = self.w.upcoming
            if b.scenario == "container":                   # the walls hide the studs: look not usable
                return InspectionResult(True, None, 0.5, 0.5, face="studs", threshold=0.5, usable=False,
                                        unusable_why="brick in a container: the top view cannot see the studs")
            if b.scenario == "occluded":                    # partly hidden: the studs cannot all be seen
                return InspectionResult(True, None, 0.5, 0.5, face="studs", threshold=0.5, usable=False,
                                        unusable_why="brick partly hidden: the top view cannot see all studs")
            s = self._score(b, "studs")
            if b.scenario == "surface":                     # unfamiliar table surface: mock adds a small shift
                s = min(1.0, s + 0.03)
            if b.scenario == "tilted":                      # brick on a slope: studs seen at an angle (mock shift)
                s = min(1.0, s + 0.05)
            return InspectionResult(True, s, self.latency_ms, self.latency_ms, face="studs", threshold=0.5)
        if not self.w.holding:
            return InspectionResult(False, None, 0.5, 0.5, threshold=0.5)
        if self.w.at_view == self.view and self.faces:      # an extra held view (e.g. bottom) sees its face
            face = self.faces[0]
            return InspectionResult(True, self._score(self.w.brick, face), self.latency_ms, self.latency_ms,
                                    face=face, threshold=0.5)
        face = self.w.side_face
        seen = "occluded" if face.startswith("jaw") else face   # the camera sees the jaw, not the face
        return InspectionResult(True, self._score(self.w.brick, seen), self.latency_ms, self.latency_ms,
                                face=face, threshold=0.5)
