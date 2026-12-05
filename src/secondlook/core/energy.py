"""Package energy from the Linux powercap RAPL counter (Intel, and AMD through the same interface).

The counter (energy_uj) is root-only on current kernels. We never use sudo: if it is unreadable, every
energy value is "not measured" with the reason, and ONSITE_TODO.md has the one-time fix.

Per brick: energy read at cycle start and end; net = gross - idle baseline power x duration. The baseline
is measured with the arm idle before the run (energy.baseline_s, 30 s by default). The package domain covers
the CPU cores and, on the event laptop's Intel SoC, the iGPU and NPU too.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

POWERCAP = Path("/sys/class/powercap")


def find_package(root: Path = POWERCAP) -> Optional[Path]:
    """The package-level RAPL zone (intel-rapl:0 or the one named package-*)."""
    if not root.is_dir():
        return None
    zones = sorted(p for p in root.iterdir() if p.name.startswith("intel-rapl:") and p.name.count(":") == 1)
    for z in zones:
        try:
            if (z / "name").read_text().strip().startswith("package"):
                return z
        except OSError:
            continue
    return zones[0] if zones else None


class EnergyMeter:
    def __init__(self, zone: Optional[str | Path] = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.zone = Path(zone) if zone else find_package()
        self.clock = clock
        self.readable, self.why = False, ""
        self.max_uj: Optional[int] = None
        if self.zone is None:
            self.why = "no RAPL powercap zone on this machine"
            return
        f = self.zone / "energy_uj"
        try:
            int(f.read_text())
            self.readable = True
        except PermissionError:
            self.why = f"{f} is readable by root only (one-time fix in ONSITE_TODO.md)"
        except (OSError, ValueError) as e:
            self.why = f"{f}: {e}"
        try:
            self.max_uj = int((self.zone / "max_energy_range_uj").read_text())
        except (OSError, ValueError):
            self.max_uj = None

    def read_uj(self) -> Optional[int]:
        if not self.readable:
            return None
        try:
            return int((self.zone / "energy_uj").read_text())
        except (OSError, ValueError):
            return None

    def delta_j(self, a_uj: Optional[int], b_uj: Optional[int]) -> Optional[float]:
        if a_uj is None or b_uj is None:
            return None
        d = b_uj - a_uj
        if d < 0 and self.max_uj:                # the counter wrapped
            d += self.max_uj
        return d / 1e6 if d >= 0 else None

    def baseline_w(self, seconds: float, sleep: Callable[[float], None] = time.sleep) -> Optional[float]:
        """Average package power over `seconds` while nothing runs."""
        a, t0 = self.read_uj(), self.clock()
        sleep(seconds)
        b, t1 = self.read_uj(), self.clock()
        e = self.delta_j(a, b)
        return e / (t1 - t0) if e is not None and t1 > t0 else None


class BrickEnergy:
    """Start/stop around one cycle: gross and net (baseline subtracted) joules, or None with a reason."""

    def __init__(self, meter: EnergyMeter, baseline_w: Optional[float], why: str = "") -> None:
        self.m, self.baseline, self.why = meter, baseline_w, why or meter.why
        self._a: Optional[int] = None
        self._t = 0.0

    def start(self) -> None:
        self._a, self._t = self.m.read_uj(), self.m.clock()

    def stop(self) -> tuple[Optional[float], Optional[float]]:
        if self.why:
            return None, None
        gross = self.m.delta_j(self._a, self.m.read_uj())
        if gross is None:
            return None, None
        dt = self.m.clock() - self._t
        net = gross - self.baseline * dt if self.baseline is not None else None
        return round(gross, 3), (round(net, 3) if net is not None else None)
