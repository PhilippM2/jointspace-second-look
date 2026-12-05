"""Camera controls through v4l2-ctl: list, lock (auto modes off, values fixed), verify by read-back.

Control names differ between drivers and kernel versions; each logical control
lists its known variants. A missing control is reported and skipped.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Optional

# logical name -> (variants, value that switches the AUTO mode off, or None for value controls)
AUTO_OFF = {
    "auto_exposure": (["auto_exposure", "exposure_auto"], 1),                       # 1 = manual mode
    "dynamic_framerate": (["exposure_dynamic_framerate", "exposure_auto_priority"], 0),
    "auto_white_balance": (["white_balance_automatic", "white_balance_temperature_auto"], 0),
    "autofocus": (["focus_automatic_continuous", "focus_auto"], 0),
    "auto_gain": (["gain_automatic", "autogain"], 0),
}
VALUES = {
    "exposure": ["exposure_time_absolute", "exposure_absolute"],
    "gain": ["gain", "analogue_gain"],
    "white_balance": ["white_balance_temperature"],
    "focus": ["focus_absolute"],
}

_LINE = re.compile(r"^\s*(\w+)\s+0x[0-9a-f]+\s+\((\w+)\)\s*:\s*(.*)$")


@dataclass
class Control:
    name: str
    kind: str                       # int | bool | menu | ...
    value: Optional[int]
    min: Optional[int] = None
    max: Optional[int] = None
    default: Optional[int] = None
    inactive: bool = False
    menu: dict[int, str] = field(default_factory=dict)
    step: int = 1


def snap(c: Optional[Control], value: int) -> int:
    """`value` clamped to the control's range and rounded to its v4l2 step (min + k*step). A driver rounds a
    value that is off the step itself (white_balance_temperature 4187 -> 4190), so write the rounded one."""
    v = int(value)
    if c is None:
        return v
    if c.min is not None:
        v = max(c.min, v)
    if c.max is not None:
        v = min(c.max, v)
    if c.step > 1:
        base = c.min if c.min is not None else 0
        v = base + int(round((v - base) / c.step)) * c.step
        if c.max is not None and v > c.max:
            v -= c.step
    return v


def matches(c: Optional[Control], want: int, got: Optional[int]) -> bool:
    """Read-back check: equal, or within one step of the control (the driver's own rounding)."""
    if got is None:
        return False
    return abs(int(got) - int(want)) <= (c.step if c is not None else 0)


class V4L2Error(RuntimeError):
    pass


def _run(args: list[str]) -> str:
    if not shutil.which("v4l2-ctl"):
        raise V4L2Error("v4l2-ctl not found (sudo apt install v4l-utils; ask first)")
    r = subprocess.run(["v4l2-ctl", *args], capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        raise V4L2Error(f"v4l2-ctl {' '.join(args)} failed: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout


def parse_controls(text: str) -> dict[str, Control]:
    out: dict[str, Control] = {}
    last: Optional[Control] = None
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            name, kind, rest = m.groups()
            kv = dict(re.findall(r"(\w+)=(-?\d+)", rest))
            c = Control(name, kind, int(kv["value"]) if "value" in kv else None,
                        int(kv["min"]) if "min" in kv else None, int(kv["max"]) if "max" in kv else None,
                        int(kv["default"]) if "default" in kv else None, "inactive" in rest,
                        step=max(1, int(kv["step"])) if "step" in kv else 1)
            out[name] = c
            last = c
            continue
        mm = re.match(r"^\s+(\d+):\s+(.*)$", line)
        if mm and last is not None and last.kind == "menu":
            last.menu[int(mm.group(1))] = mm.group(2).strip()
    return out


def list_controls(device: str) -> dict[str, Control]:
    return parse_controls(_run(["-d", device, "--list-ctrls-menus"]))


def get_controls(device: str, names: list[str]) -> dict[str, int]:
    if not names:
        return {}
    text = _run(["-d", device, f"--get-ctrl={','.join(names)}"])
    return {k: int(v) for k, v in re.findall(r"^(\w+):\s*(-?\d+)", text, re.M)}


def set_controls(device: str, values: dict[str, int]) -> None:
    """Set in the given order (auto-off switches must come before their values)."""
    for name, value in values.items():
        _run(["-d", device, f"--set-ctrl={name}={int(value)}"])


def _pick(ctrls: dict[str, Control], variants: list[str]) -> Optional[str]:
    return next((v for v in variants if v in ctrls), None)


@dataclass
class LockResult:
    applied: dict[str, int]                 # ordered: auto switches first, then values
    verified: dict[str, int]                # read back from the device
    missing: list[str]                      # logical controls this camera does not have
    mismatched: dict[str, tuple[int, int]]  # name -> (wanted, read back)

    @property
    def ok(self) -> bool:
        return not self.mismatched


def plan_lock(ctrls: dict[str, Control], wanted: dict[str, Optional[int]]) -> tuple[dict[str, int], list[str]]:
    """Ordered control values that switch auto modes off and freeze values.

    wanted: logical value name -> value, or None to freeze the camera's current value.
    """
    plan: dict[str, int] = {}
    missing: list[str] = []
    for logical, (variants, off) in AUTO_OFF.items():
        name = _pick(ctrls, variants)
        if name is None:
            if logical in ("auto_exposure", "auto_white_balance"):
                missing.append(logical)
            continue
        c = ctrls[name]
        if logical == "auto_exposure" and c.menu and off not in c.menu:
            off = next((k for k, v in c.menu.items() if "manual" in v.lower()), off)
        plan[name] = off
    for logical, variants in VALUES.items():
        name = _pick(ctrls, variants)
        if name is None:
            missing.append(logical)
            continue
        c = ctrls[name]
        value = wanted.get(logical)
        if value is None:
            value = c.value if c.value is not None else c.default
        if value is None:
            missing.append(logical)
            continue
        plan[name] = snap(c, value)
    return plan, missing


def lock(device: str, wanted: Optional[dict[str, Optional[int]]] = None) -> LockResult:
    ctrls = list_controls(device)
    plan, missing = plan_lock(ctrls, wanted or {})
    set_controls(device, plan)
    got = get_controls(device, list(plan))
    mism = {k: (v, got.get(k)) for k, v in plan.items() if not matches(ctrls.get(k), v, got.get(k))}
    return LockResult(plan, got, missing, mism)


def apply(device: str, controls: dict[str, int]) -> dict[str, tuple[int, Optional[int]]]:
    """Re-apply stored controls (controls reset on unplug). Returns mismatches after read-back."""
    if not controls:
        return {}
    ctrls = list_controls(device)
    present = {k: snap(ctrls[k], v) for k, v in controls.items() if k in ctrls}
    set_controls(device, present)
    got = get_controls(device, list(present))
    return {k: (v, got.get(k)) for k, v in present.items() if not matches(ctrls[k], v, got.get(k))}


def device_info(device: str) -> dict[str, str]:
    text = _run(["-d", device, "--info"])
    info = dict(re.findall(r"^\s*(Driver name|Card type|Bus info)\s*:\s*(.*)$", text, re.M))
    caps = "Video Capture" in text.split("Device Caps")[-1] if "Device Caps" in text else "Video Capture" in text
    info["capture"] = "yes" if caps else "no"
    return info


def list_formats(device: str) -> list[tuple[str, int, int]]:
    text = _run(["-d", device, "--list-formats-ext"])
    out = []
    fmt = None
    for line in text.splitlines():
        m = re.search(r"'(\w+)'", line)
        if "]: '" in line and m:
            fmt = m.group(1)
        s = re.search(r"Size: Discrete (\d+)x(\d+)", line)
        if s and fmt:
            out.append((fmt, int(s.group(1)), int(s.group(2))))
    return out
