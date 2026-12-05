"""Live device activity for the dashboard's top bar: busy share and temperature of CPU, iGPU and NPU.

System counters are used where a normal user can read them (no sudo, ever):
  CPU busy      /proc/stat
  CPU temp      the package sensor: hwmon coretemp "Package id N" (Intel) or k10temp/zenpower Tctl/Tdie (AMD),
                found by name and label (not by hwmon number, which can change after resume) and checked
                again on every sample. Every page shows this one value, labelled (temp_label), with the
                highest reading of the last 60 s (temp_max_60s) so a short spike is not mistaken for a mismatch.
  iGPU busy     amdgpu gpu_busy_percent (AMD). Intel xe: 1 - idle (RC6) residency of the render/compute GT
                (tile*/gt*/gtidle/idle_residency_ms); Intel i915: the same from gt/gt*/rc6_residency_ms.
                Both are world-readable. Only without them is the perf PMU (root) the remaining source.
  iGPU temp     hwmon amdgpu. Intel iGPUs have no own sensor: the CPU package temperature is shown instead,
                labelled temp_src = SHARED_TEMP ("CPU package (shared with iGPU)")
  NPU busy      intel_vpu npu_busy_time_us (accel device)
  NPU temp      no sensor
Where no counter is readable, the busy share is derived from our own inference: the summed latency of the
looks that ran on that device in the last `window_s` seconds, divided by the window. It is labelled
"ours": other processes on that device are not counted.

Every entry also splits the load: `ours` is our own share (CPU: CPU time of the robot loop and this server
from /proc/<pid>/stat over all cores; iGPU/NPU: our inference time share) and `other` = the system counter
minus ours (other programs: desktop, browser, ...), or None where there is no system counter.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

SYS = Path("/sys")
CPU_HWMON = ("coretemp", "k10temp", "zenpower", "cpu_thermal")
SHARED_TEMP = "CPU package (shared with iGPU)"


def _read(p: Path) -> Optional[str]:
    try:
        return p.read_text().strip()
    except (OSError, ValueError):
        return None


def _hwmon(sys_root: Path, names: tuple[str, ...]) -> Optional[Path]:
    base = sys_root / "class" / "hwmon"
    if not base.is_dir():
        return None
    for h in sorted(base.iterdir()):
        if _read(h / "name") in names and (h / "temp1_input").exists():
            return h / "temp1_input"
    return None


PACKAGE_LABELS = ("Package id", "Tctl", "Tdie")


def _cpu_package(sys_root: Path) -> tuple[Optional[Path], str]:
    """(temperature input, label) of the CPU package sensor, e.g. (hwmon10/temp1_input, "coretemp Package id 0").
    A labelled package input wins over temp1 (the first input is the package on coretemp, not on every chip)."""
    base = sys_root / "class" / "hwmon"
    if not base.is_dir():
        return None, ""
    for h in sorted(base.iterdir()):
        name = _read(h / "name")
        if name not in CPU_HWMON:
            continue
        for lab in sorted(h.glob("temp*_label")):
            text = _read(lab) or ""
            inp = h / lab.name.replace("_label", "_input")
            if text.startswith(PACKAGE_LABELS) and inp.exists():
                return inp, f"{name} {text}"
        if (h / "temp1_input").exists():
            return h / "temp1_input", f"{name} temp1"
    return None, ""


def _temp_c(p: Optional[Path]) -> Optional[float]:
    v = _read(p) if p else None
    try:
        return round(int(v) / 1000.0, 1) if v is not None else None
    except ValueError:
        return None


class DeviceSampler:
    def __init__(self, sys_root: Path = SYS, proc_stat: Path = Path("/proc/stat"), window_s: float = 5.0,
                 clock=time.monotonic) -> None:
        self.sys, self.proc_stat, self.window_s, self.clock = Path(sys_root), Path(proc_stat), window_s, clock
        self.lock = threading.Lock()
        self.ours: dict[str, deque] = {"CPU": deque(), "GPU": deque(), "NPU": deque()}
        self.used: set[str] = set()                       # devices our views run on (this run)
        self._cpu_prev: Optional[tuple[int, int]] = None
        self._npu_prev: Optional[tuple[float, int]] = None
        self.cpu_temp, self.cpu_temp_label = _cpu_package(self.sys)
        self.temp_hist: dict[str, deque] = {"CPU": deque(), "GPU": deque(), "NPU": deque()}
        self.gpu_busy, self.gpu_temp, self.gpu_driver = self._find_igpu()
        self.gpu_idle = self._find_gpu_idle()              # Intel: idle-residency counters (ms), render GT
        self._gpu_prev: Optional[tuple[float, list[int]]] = None
        self.npu_busy = self._find_npu()
        self.last: dict = {}
        self.pids: set[int] = {os.getpid()}                # our processes: this server, plus the robot loop
        self._pid_prev: dict[int, tuple[float, int]] = {}
        self.ncpu = os.cpu_count() or 1
        self.tick = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100

    # ------------------------------------------------------------------ discovery
    def _find_igpu(self) -> tuple[Optional[Path], Optional[Path], Optional[str]]:
        drm = self.sys / "class" / "drm"
        if not drm.is_dir():
            return None, None, None
        driver = None
        for card in sorted(drm.glob("card[0-9]*")):
            if "-" in card.name:
                continue
            dev = card / "device"
            drv = (dev / "driver").resolve().name if (dev / "driver").exists() else None
            if drv == "amdgpu" and (dev / "gpu_busy_percent").exists():
                return dev / "gpu_busy_percent", _hwmon(self.sys, ("amdgpu",)), "amdgpu"
            if drv in ("i915", "xe"):
                driver = drv
        return None, None, driver

    def _find_gpu_idle(self) -> list[Path]:
        """Idle (RC6) residency counters of the Intel iGPU's render/compute GT, readable without root.
        xe: device/tile*/gt*/gtidle/idle_residency_ms, the GT whose gtidle/name ends in -rc (the media GT,
        -mc, does not run inference). i915: card*/gt/gt*/rc6_residency_ms."""
        drm = self.sys / "class" / "drm"
        if not drm.is_dir() or self.gpu_driver not in ("i915", "xe"):
            return []
        for card in sorted(drm.glob("card[0-9]*")):
            if "-" in card.name:
                continue
            if self.gpu_driver == "xe":
                gts = sorted((card / "device").glob("tile*/gt*/gtidle"))
                rc = [g / "idle_residency_ms" for g in gts if (_read(g / "name") or "").endswith("-rc")]
                found = [f for f in (rc or [g / "idle_residency_ms" for g in gts]) if (_read(f) or "").isdigit()]
            else:
                found = [f for f in sorted(card.glob("gt/gt*/rc6_residency_ms")) if (_read(f) or "").isdigit()]
                found = found[:1] or [f for f in [card / "power" / "rc6_residency_ms"] if (_read(f) or "").isdigit()]
            if found:
                return found
        return []

    def _gpu_idle_share(self, now: float) -> Optional[float]:
        """Busy share since the last sample = 1 - idle residency / wall time, averaged over the GTs."""
        vals = [_read(f) for f in self.gpu_idle]
        if not vals or not all(v and v.isdigit() for v in vals):
            return None
        cur = [int(v) for v in vals]                         # type: ignore[arg-type]
        prev, self._gpu_prev = self._gpu_prev, (now, cur)
        if prev is None or now <= prev[0]:
            return None
        dt_ms = (now - prev[0]) * 1000.0
        idle = sum(max(0, c - p) for c, p in zip(cur, prev[1])) / len(cur)
        return round(min(1.0, max(0.0, 1.0 - idle / dt_ms)), 3)

    def _find_npu(self) -> Optional[Path]:
        acc = self.sys / "class" / "accel"
        if not acc.is_dir():
            return None
        for a in sorted(acc.iterdir()):
            p = a / "device" / "npu_busy_time_us"
            if _read(p) is not None:
                return p
        return None

    # ------------------------------------------------------------------ our inference
    def set_devices(self, devices: set[str]) -> None:
        with self.lock:
            self.used = {d for d in devices if d in self.ours}

    def note_inference(self, device: str, ms: float, t: Optional[float] = None) -> None:
        if device not in self.ours or ms is None:
            return
        with self.lock:
            self.ours[device].append((self.clock() if t is None else t, float(ms)))

    def _ours_share(self, device: str, now: float) -> float:
        lo = now - self.window_s
        kept = [(t, ms) for t, ms in self.ours[device] if t >= lo]     # samples may arrive out of order
        self.ours[device] = deque(kept)
        return min(1.0, sum(ms for _, ms in kept) / 1000.0 / self.window_s)

    def set_robot_pid(self, pid: Optional[int]) -> None:
        with self.lock:
            self.pids = {os.getpid()} | ({int(pid)} if pid else set())

    def _ours_cpu(self, now: float) -> Optional[float]:
        """CPU time of our processes over all cores since the last sample (None on the first sample)."""
        total, have = 0.0, False
        for pid in list(self.pids):
            st = _read(Path(f"/proc/{pid}/stat"))
            if not st:
                self._pid_prev.pop(pid, None)
                continue
            f = st.rsplit(")", 1)[-1].split()
            ticks = int(f[11]) + int(f[12])                 # utime + stime
            prev, self._pid_prev[pid] = self._pid_prev.get(pid), (now, ticks)
            if prev is None or now <= prev[0]:
                continue
            total += (ticks - prev[1]) / self.tick / (now - prev[0]) / self.ncpu
            have = True
        return round(min(1.0, max(0.0, total)), 3) if have else None

    # ------------------------------------------------------------------ one sample
    def _cpu_busy(self) -> Optional[float]:
        line = (_read(self.proc_stat) or "").split("\n")[0].split()
        if not line or line[0] != "cpu":
            return None
        v = [int(x) for x in line[1:]]
        total, idle = sum(v[:8]), v[3] + (v[4] if len(v) > 4 else 0)
        prev, self._cpu_prev = self._cpu_prev, (total, idle)
        if prev is None or total <= prev[0]:
            return None
        return round(1.0 - (idle - prev[1]) / (total - prev[0]), 3)

    def _npu_share(self, now: float) -> Optional[float]:
        v = _read(self.npu_busy) if self.npu_busy else None
        if v is None:
            return None
        prev, self._npu_prev = self._npu_prev, (now, int(v))
        if prev is None or now <= prev[0]:
            return None
        return round(min(1.0, (int(v) - prev[1]) / 1e6 / (now - prev[0])), 3)

    def _entry(self, dev: str, busy: Optional[float], src: str, temp: Optional[float], temp_why: str,
               busy_why: str, now: float) -> dict:
        if busy is None and src != "pending":
            if dev in self.used:                           # no counter: derive from our own inference
                busy, src = round(self._ours_share(dev, now), 3), "ours"
            else:
                src = "none"
        ours = self._ours_cpu_now if dev == "CPU" else round(self._ours_share(dev, now), 3)
        if src == "ours":
            ours = busy
        other = round(max(0.0, busy - (ours or 0.0)), 3) if src == "system" and busy is not None else None
        return {"busy": busy, "busy_src": src, "busy_why": busy_why if src in ("ours", "none") else "",
                "ours": ours, "other": other,
                "temp_c": temp, "temp_why": "" if temp is not None else temp_why,
                "temp_src": "sensor" if temp is not None else ""}

    def _cpu_temp_now(self) -> Optional[float]:
        """The package sensor, re-checked: if its hwmon entry no longer has the same name and label (renumbered
        after resume, driver reload), find it again rather than read whatever now sits at that path."""
        p = self.cpu_temp
        if p is not None:
            name, lab = (self.cpu_temp_label.split(" ", 1) + [""])[:2]
            here = _read(p.parent / "name")
            lab_file = p.parent / p.name.replace("_input", "_label")
            ok = here == name and (lab == "temp1" or _read(lab_file) == lab)
            if not ok:
                p = None
        if p is None:
            self.cpu_temp, self.cpu_temp_label = _cpu_package(self.sys)
            p = self.cpu_temp
        return _temp_c(p)

    def _with_max(self, dev: str, entry: dict, now: float) -> None:
        """temp_max_60s: the highest reading of the last 60 s (None when there is no reading)."""
        h = self.temp_hist[dev]
        if entry.get("temp_c") is not None:
            h.append((now, entry["temp_c"]))
        while h and h[0][0] < now - 60.0:
            h.popleft()
        entry["temp_max_60s"] = max((v for _, v in h), default=None)

    def sample(self) -> dict:
        now = self.clock()
        with self.lock:
            cpu = self._cpu_busy()
            self._ours_cpu_now = self._ours_cpu(now)
            out = {"CPU": self._entry("CPU", cpu, "system" if cpu is not None else "pending",
                                      self._cpu_temp_now(), "no CPU sensor readable", "", now)}
            out["CPU"]["temp_label"] = f"CPU package ({self.cpu_temp_label})" if out["CPU"]["temp_c"] is not None else ""
            if self.gpu_busy is not None:
                g = _read(self.gpu_busy)
                gb = round(int(g) / 100.0, 3) if g and g.isdigit() else None
                out["GPU"] = self._entry("GPU", gb, "system", _temp_c(self.gpu_temp), "no iGPU sensor",
                                         "", now)
                out["GPU"]["busy_how"] = "amdgpu gpu_busy_percent"
            elif self.gpu_idle:
                gb = self._gpu_idle_share(now)
                out["GPU"] = self._entry("GPU", gb, "system" if gb is not None else "pending", None,
                                         "Intel iGPU has no own sensor", "", now)
                out["GPU"]["busy_how"] = f"{self.gpu_driver}: 1 - idle (RC6) residency of the render GT"
            else:
                why = (f"{self.gpu_driver}: no readable idle-residency counter (only the perf PMU, root)"
                       if self.gpu_driver else "no integrated GPU counter")
                out["GPU"] = self._entry("GPU", None, "", None,
                                         "Intel iGPU has no own sensor" if self.gpu_driver else "no iGPU sensor",
                                         why, now)
            if self.gpu_driver in ("i915", "xe") and out["GPU"]["temp_c"] is None and out["CPU"]["temp_c"] is not None:
                # one die: the iGPU sits in the CPU package and has no sensor of its own
                out["GPU"].update(temp_c=out["CPU"]["temp_c"], temp_src=SHARED_TEMP, temp_why="",
                                  temp_label=SHARED_TEMP)
            n = self._npu_share(now)
            if self.npu_busy is not None:
                out["NPU"] = self._entry("NPU", n, "system" if n is not None else "pending", None,
                                         "no NPU sensor", "", now)
            else:
                out["NPU"] = self._entry("NPU", None, "", None, "no NPU sensor", "no NPU counter (no NPU or no intel_vpu)", now)
            for dev in ("CPU", "GPU", "NPU"):
                e = out[dev]
                if not e.get("temp_label"):
                    e["temp_label"] = ("iGPU sensor (hwmon amdgpu)" if dev == "GPU" and e.get("temp_c") is not None
                                       else "")
                self._with_max(dev, e, now)
            out["gpu_driver"] = self.gpu_driver
            out["window_s"] = self.window_s
            self.last = out
            return out
