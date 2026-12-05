"""Package energy from the Linux powercap RAPL counter (Intel, and AMD through the same interface).

The counter (energy_uj) is root-only on current kernels. We never use sudo: if it is unreadable, every
energy value is "not measured" with the reason, and ONSITE_TODO.md has the one-time fix.

Per brick: energy read at cycle start and end; net = gross - idle baseline power x duration. The baseline
is measured with the arm idle before the run (energy.baseline_s, 30 s by default), one reading per second,
so its spread is known too. The package domain covers the CPU cores and, on the event laptop's Intel SoC,
the iGPU and NPU too.

Idle noise: idle power wanders (background programs, turbo, the fan), so a net below
noise_j = NOISE_K x (spread of the 1 s idle readings) x duration cannot be told apart from zero. Such a net,
and any negative net, is shown as "below idle noise", never as a number (net_shown). The raw net is stored.
"""
from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Callable, Optional

POWERCAP = Path("/sys/class/powercap")
NOISE_K = 2.0                    # noise band = 2 standard deviations of idle power, times the brick's duration
BELOW_NOISE = "below idle noise"


def net_shown(net_j: Optional[float], noise_j: Optional[float]) -> tuple[Optional[float], bool]:
    """(value to show, below_noise). A net that is negative or below the idle noise is not shown as a number.
    Unknown noise (older runs): only a negative net counts as below noise."""
    if net_j is None:
        return None, False
    if net_j < 0 or (noise_j is not None and net_j < noise_j):
        return None, True
    return net_j, False


def median_or_none(xs: list[float]) -> Optional[float]:
    return statistics.median(xs) if xs else None


def summarize(bricks: list[dict]) -> dict:
    """Per-run energy over sorted bricks: median total, median net (or below_noise), counts. Same rule
    everywhere energy is shown (dashboard, report, milestones)."""
    b = [x for x in bricks if x.get("verdict") not in ("ABORTED", "LOST")]
    gross = [x["energy_j"] for x in b if x.get("energy_j") is not None]
    nets = [x for x in b if x.get("energy_net_j") is not None]
    raw = median_or_none([x["energy_net_j"] for x in nets])
    noises = [x["energy_noise_j"] for x in nets if x.get("energy_noise_j") is not None]
    noise = median_or_none(noises)
    shown, below = net_shown(raw, noise)
    return {"median_gross_j": median_or_none(gross), "median_net_j": shown, "net_below_noise": below,
            "median_noise_j": noise, "n": len(nets), "n_gross": len(gross),
            "n_below_noise": sum(net_shown(x["energy_net_j"], x.get("energy_noise_j"))[1] for x in nets)}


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
        return self.baseline(seconds, sleep)[0]

    def baseline(self, seconds: float, sleep: Callable[[float], None] = time.sleep,
                 step_s: float = 1.0) -> tuple[Optional[float], Optional[float]]:
        """(mean W, standard deviation W of the 1 s readings) over `seconds` while nothing runs.
        The spread is None with fewer than two readings."""
        a, t0 = self.read_uj(), self.clock()
        prev, tp, powers = a, t0, []
        n = max(1, int(round(seconds / step_s)))
        for _ in range(n):
            sleep(seconds / n)
            cur, tc = self.read_uj(), self.clock()
            e = self.delta_j(prev, cur)
            if e is not None and tc > tp:
                powers.append(e / (tc - tp))
            prev, tp = cur, tc
        e = self.delta_j(a, prev)
        mean = e / (tp - t0) if e is not None and tp > t0 else None
        sd = statistics.stdev(powers) if len(powers) >= 2 else None
        return mean, sd


class BrickEnergy:
    """Start/stop around one cycle: gross and net (baseline subtracted) joules, or None with a reason."""

    def __init__(self, meter: EnergyMeter, baseline_w: Optional[float], why: str = "",
                 baseline_sd_w: Optional[float] = None) -> None:
        self.m, self.baseline, self.why = meter, baseline_w, why or meter.why
        self.sd = baseline_sd_w
        self._a: Optional[int] = None
        self._t = 0.0

    def start(self) -> None:
        self._a, self._t = self.m.read_uj(), self.m.clock()

    def stop(self) -> tuple[Optional[float], Optional[float], Optional[float]]:
        """(gross J, raw net J, idle noise J). The raw net may be negative; show it through net_shown()."""
        if self.why:
            return None, None, None
        gross = self.m.delta_j(self._a, self.m.read_uj())
        if gross is None:
            return None, None, None
        dt = self.m.clock() - self._t
        net = gross - self.baseline * dt if self.baseline is not None else None
        noise = NOISE_K * self.sd * dt if self.sd is not None and net is not None else None
        return (round(gross, 3), (round(net, 3) if net is not None else None),
                (round(noise, 3) if noise is not None else None))
