"""Loop timing under load (job B 2): control period, camera frame age when used, dropped frames per camera,
policy inference latency. Recorded for every run; stored as a "loop_timing" event (table loop_timing).

What each number is:
  control period   time between successive control ticks: RobotArm.move_to / reset_home steps (scripted moves,
                   at arm.control_hz) and the policy runtime's ticks (policy pick, at the export's fps).
                   median, p99, max over the run, with the target period.
  frame age        when a frame is used (read() / read_new() by the loop), now minus the time the grabber thread
                   received it. For the policy runtime's cameras: now minus the Frame's own timestamp.
                   For the sim's HTTP snapshot camera: the request time (rendered on demand).
  dropped frames   per camera: a gap between two received frames longer than 1.5 nominal periods counts
                   round(gap / period) - 1 frames as dropped (the driver delivered fewer than configured).
  policy latency   physicalai InferenceEvent.latency_s per policy inference.

Recording costs one deque append per sample (no locks on the control thread).
A run with nothing measured (mock arm, file cameras) stores "not measured" with the reason.
"""
from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Optional

MAXLEN = 200_000


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[k]


def stats_ms(xs: list[float]) -> Optional[dict]:
    if not xs:
        return None
    ms = [x * 1000.0 for x in xs]
    return {"n": len(ms), "median_ms": round(_pct(ms, 0.5), 3), "p99_ms": round(_pct(ms, 0.99), 3),
            "max_ms": round(max(ms), 3)}


class Ticker:
    """Periods between ticks of one loop. A pause longer than `gap_s` (loop idle between moves) starts over."""

    def __init__(self, target_hz: Optional[float] = None, gap_s: float = 0.5) -> None:
        self.target_hz, self.gap_s = target_hz, gap_s
        self.periods: deque = deque(maxlen=MAXLEN)
        self._last: Optional[float] = None

    def tick(self, now: Optional[float] = None) -> None:
        now = time.perf_counter() if now is None else now
        if self._last is not None and now - self._last <= self.gap_s:
            self.periods.append(now - self._last)
        self._last = now

    def pause(self) -> None:
        self._last = None


class CameraStats:
    def __init__(self, fps: Optional[float]) -> None:
        self.fps = fps
        self.ages: deque = deque(maxlen=MAXLEN)
        self.received = 0
        self.dropped = 0
        self._last: Optional[float] = None

    def received_at(self, t: float) -> None:
        """Grabber thread: a frame arrived at monotonic time t."""
        self.received += 1
        if self._last is not None and self.fps:
            period = 1.0 / self.fps
            gap = t - self._last
            if gap > 1.5 * period:
                self.dropped += max(0, int(round(gap / period)) - 1)
        self._last = t

    def used(self, age_s: float) -> None:
        self.ages.append(max(0.0, age_s))


def cpu_times() -> Optional[tuple[float, float]]:
    """(busy, total) jiffies of all CPUs from /proc/stat, or None where it is not readable."""
    try:
        with open("/proc/stat") as f:
            v = [float(x) for x in f.readline().split()[1:]]
    except (OSError, ValueError):
        return None
    idle = v[3] + (v[4] if len(v) > 4 else 0.0)              # idle + iowait
    return sum(v) - idle, sum(v)


class Recorder:
    def __init__(self) -> None:
        self.loops: dict[str, Ticker] = {}
        self.cameras: dict[str, CameraStats] = {}
        self.policy_latency: deque = deque(maxlen=MAXLEN)
        self.t0 = time.monotonic()
        self.cpu0 = cpu_times()

    def reset(self) -> None:
        """Clear the samples; loops and cameras already registered (sources opened) stay registered."""
        for t in self.loops.values():
            t.periods.clear()
            t.pause()
        for c in self.cameras.values():
            c.ages.clear()
            c.received = c.dropped = 0
            c._last = None                                  # noqa: SLF001
        self.policy_latency.clear()
        self.t0 = time.monotonic()
        self.cpu0 = cpu_times()

    def forget(self) -> None:
        """Drop every registration (a new process-level session, tests)."""
        self.__init__()

    def loop(self, name: str, target_hz: Optional[float] = None) -> Ticker:
        t = self.loops.get(name)
        if t is None:
            t = self.loops[name] = Ticker(target_hz)
        elif target_hz:
            t.target_hz = target_hz
        return t

    def camera(self, name: str, fps: Optional[float] = None) -> CameraStats:
        c = self.cameras.get(name)
        if c is None:
            c = self.cameras[name] = CameraStats(fps)
        return c

    def summary(self) -> dict[str, Any]:
        loops = {}
        for name, t in self.loops.items():
            s = stats_ms(list(t.periods))
            loops[name] = {"target_ms": round(1000.0 / t.target_hz, 3) if t.target_hz else None,
                           **(s or {"n": 0})}
        cams = {}
        for name, c in self.cameras.items():
            s = stats_ms(list(c.ages))
            cams[name] = {"fps": c.fps, "received": c.received, "dropped": c.dropped if c.fps else None,
                          "age": s}
        lat = stats_ms(list(self.policy_latency))
        c1 = cpu_times()
        cpu = (round((c1[0] - self.cpu0[0]) / (c1[1] - self.cpu0[1]), 3)
               if c1 and self.cpu0 and c1[1] > self.cpu0[1] else None)
        out: dict[str, Any] = {"duration_s": round(time.monotonic() - self.t0, 1), "loops": loops,
                               "cameras": cams, "policy_latency": lat, "cpu_busy": cpu}
        why = []
        if not any(v.get("n") for v in loops.values()):
            why.append("control period not measured: no control loop ran (mock arm has none)")
        if not cams:
            why.append("frame age not measured: no live camera was read (mock or file frames)")
        if lat is None:
            why.append("policy latency not measured: no policy inference ran")
        out["not_measured"] = why
        return out


REC = Recorder()
