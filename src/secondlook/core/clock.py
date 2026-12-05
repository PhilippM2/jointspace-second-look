"""Clocks: real time for hardware, simulated time for fast mock runs."""
from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    def now(self) -> float: ...
    def spend(self, seconds: float) -> None: ...


class WallClock:
    """Real hardware or real-time mock: time passes by itself while the arm moves."""

    def __init__(self, pace: bool = False, stop_event=None) -> None:
        self.pace = pace           # True: spend() sleeps (mock arm shown live on the dashboard)
        self.stop_event = stop_event

    def now(self) -> float:
        return time.monotonic()

    def spend(self, seconds: float) -> None:
        if not (self.pace and seconds > 0):
            return
        end = time.monotonic() + seconds
        while True:                # sleep in slices so an operator Stop is seen within 20 ms
            if self.stop_event is not None and self.stop_event.is_set():
                from .control import OperatorStop
                raise OperatorStop("operator stop")
            left = end - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(0.02, left))


class SimClock:
    """Mock mode: arm motions advance a simulated clock instead of sleeping."""

    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def spend(self, seconds: float) -> None:
        self.t += seconds
