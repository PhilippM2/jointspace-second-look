"""Safety on the real arm (spec 9): clamp, per-tick step limit, tracking watchdog, stage timeout.

These run on every command we send, including actions coming from a policy.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np


class ArmAbort(RuntimeError):
    """Raised to stop a move; the caller holds the measured pose."""


@dataclass
class Limits:
    lo: np.ndarray
    hi: np.ndarray

    @staticmethod
    def normalized(n_body: int = 5, margin: float = 2.0) -> "Limits":
        """SO-101 normalized units: body joints -100..100, gripper 0..100, kept `margin` inside."""
        lo = np.array([-100.0 + margin] * n_body + [0.0])
        hi = np.array([100.0 - margin] * n_body + [100.0])
        return Limits(lo, hi)


@dataclass
class SafetyFilter:
    limits: Limits
    max_step: np.ndarray                      # per joint, per control tick
    last: Optional[np.ndarray] = None
    clamped: int = 0
    step_limited: int = 0

    def reset(self, measured: Sequence[float]) -> None:
        self.last = np.asarray(measured, float).copy()

    def __call__(self, cmd: Sequence[float]) -> np.ndarray:
        c = np.asarray(cmd, float)
        if not np.all(np.isfinite(c)):
            raise ArmAbort(f"non-finite command {c}")
        clipped = np.clip(c, self.limits.lo, self.limits.hi)
        if np.any(clipped != c):
            self.clamped += 1
        if self.last is not None:
            delta = np.clip(clipped - self.last, -self.max_step, self.max_step)
            if np.any(delta != clipped - self.last):
                self.step_limited += 1
            clipped = self.last + delta
        self.last = clipped
        return clipped


@dataclass
class Watchdog:
    """Aborts when the tracking error stays above `max_error` for `max_error_s`, or a stage overruns."""
    max_error: float
    max_error_s: float
    stage_timeout_s: float
    joints: Sequence[str] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
    ignore: Sequence[int] = (5,)              # the gripper legitimately stalls on a brick
    _since: Optional[float] = None
    _stage_start: float = field(default_factory=time.monotonic)
    _stage: str = ""

    def start_stage(self, name: str, now: Optional[float] = None) -> None:
        self._stage, self._stage_start, self._since = name, now if now is not None else time.monotonic(), None

    def check(self, commanded: Sequence[float], measured: Sequence[float], now: Optional[float] = None) -> float:
        now = now if now is not None else time.monotonic()
        if now - self._stage_start > self.stage_timeout_s:
            raise ArmAbort(f"stage '{self._stage}' exceeded its {self.stage_timeout_s:.0f}s timeout")
        err = np.abs(np.asarray(commanded, float) - np.asarray(measured, float))
        for i in self.ignore:
            err[i] = 0.0
        worst = int(np.argmax(err))
        if err[worst] > self.max_error:
            if self._since is None:
                self._since = now
            elif now - self._since >= self.max_error_s:
                raise ArmAbort(f"tracking error on {self.joints[worst]} is {err[worst]:.1f} units for "
                               f"{now - self._since:.2f}s (limit {self.max_error}); blocked or collided?")
        else:
            self._since = None
        return float(err[worst])
