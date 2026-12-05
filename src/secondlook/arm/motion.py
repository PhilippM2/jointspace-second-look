"""Joint-space motion: minimum-jerk interpolation with per-joint speed limits.

Units are the robot interface's own (normalized for the SO-101: body -100..100,
gripper 0..100). Pure numpy; no robot imports.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

MIN_JERK_PEAK = 1.875           # peak velocity of a min-jerk profile = 1.875 * distance / duration


def min_jerk(s: np.ndarray | float) -> np.ndarray | float:
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def move_duration(q0: Sequence[float], q1: Sequence[float], max_speed: Sequence[float],
                  speed_scale: float = 1.0, min_duration: float = 0.2) -> float:
    """Shortest min-jerk duration that keeps every joint under its speed limit."""
    d = np.abs(np.asarray(q1, float) - np.asarray(q0, float))
    v = np.asarray(max_speed, float) * max(speed_scale, 1e-6)
    return float(max(min_duration, np.max(MIN_JERK_PEAK * d / v)))


def plan(q0: Sequence[float], q1: Sequence[float], max_speed: Sequence[float], hz: float,
         speed_scale: float = 1.0, min_duration: float = 0.2) -> np.ndarray:
    """Setpoints at the control rate from q0 (exclusive) to q1 (inclusive), shape (n, joints)."""
    q0a, q1a = np.asarray(q0, float), np.asarray(q1, float)
    T = move_duration(q0a, q1a, max_speed, speed_scale, min_duration)
    n = max(1, int(np.ceil(T * hz)))
    s = min_jerk(np.arange(1, n + 1) / n)[:, None]
    return q0a + (q1a - q0a) * s


def max_velocity(traj: np.ndarray, q0: Sequence[float], hz: float) -> np.ndarray:
    full = np.vstack([np.asarray(q0, float)[None], traj])
    return np.max(np.abs(np.diff(full, axis=0)), axis=0) * hz
