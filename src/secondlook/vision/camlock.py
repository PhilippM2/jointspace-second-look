"""Reference-image camera lock (spec v2, 7.2).

Cameras report stale values while auto is on, so "freeze what auto picked" is not
reliable. Instead:
  1. auto modes on, let them settle with a brick at the inspection spot, store the reference image;
  2. auto modes off; search fixed values that reproduce the reference inside the ROI:
       focus          sweep for the sharpest image (variance of the Laplacian)
       exposure       bisect to the reference brightness, under a cap that keeps the frame rate
       gain           bisect for whatever brightness exposure cannot reach under the cap
       white balance  bisect to the reference blue/red ratio (on a correctly exposed image)
       exposure       short touch-up, since white balance shifts brightness slightly
  3. verify: locked image vs reference, brightness and colour within tolerance.

The search functions only see `set_value(name, v)` and `measure() -> Stats`, so they are
unit-tested against a simulated camera.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import cv2
import numpy as np

from . import camctl

EXPOSURE_UNITS_PER_MS = 10.0          # UVC exposure_time_absolute / exposure_absolute is in 100 us units


@dataclass
class Stats:
    brightness: float                  # mean grey level 0..255
    br_ratio: float                    # mean blue / mean red
    sharpness: float                   # variance of the Laplacian


def stats(img: np.ndarray) -> Stats:
    f = img.astype(np.float32)
    b, r = float(f[..., 0].mean()), float(f[..., 2].mean())
    grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return Stats(float(grey.mean()), b / max(r, 1e-3), float(cv2.Laplacian(grey, cv2.CV_64F).var()))


def bisect(set_value: Callable[[int], None], measure: Callable[[], float], target: float, lo: int, hi: int,
           increasing: Optional[bool] = None, iters: int = 9, tol: float = 0.0) -> tuple[int, float]:
    """Integer bisection of a monotonic control. Returns (value, measured) closest to target."""
    if increasing is None:
        set_value(lo)
        m_lo = measure()
        set_value(hi)
        m_hi = measure()
        increasing = m_hi >= m_lo
        best = (lo, m_lo) if abs(m_lo - target) <= abs(m_hi - target) else (hi, m_hi)
    else:
        best = (lo, float("inf"))
    a, b = lo, hi
    for _ in range(iters):
        if b - a <= 1:
            break
        mid = (a + b) // 2
        set_value(mid)
        m = measure()
        if abs(m - target) < abs(best[1] - target):
            best = (mid, m)
        if abs(m - target) <= tol:
            break
        if (m < target) == increasing:
            a = mid
        else:
            b = mid
    set_value(best[0])
    return best[0], best[1]


@dataclass
class LockPlan:
    names: dict[str, str]                          # logical -> v4l2 control name present on this camera
    ranges: dict[str, tuple[int, int]]
    auto_on: dict[str, int]                        # v4l2 name -> value that enables auto
    auto_off: dict[str, int]                       # v4l2 name -> value that disables auto


@dataclass
class LockOutcome:
    controls: dict[str, int]                       # ordered: auto-off switches first, then values
    reference: Stats
    locked: Stats
    ok: bool
    notes: list[str] = field(default_factory=list)


def make_plan(ctrls: dict[str, camctl.Control]) -> LockPlan:
    names, ranges, on, off = {}, {}, {}, {}
    for logical, (variants, off_val) in camctl.AUTO_OFF.items():
        n = camctl._pick(ctrls, variants)              # noqa: SLF001
        if n is None:
            continue
        c = ctrls[n]
        on_val = 1
        if logical == "auto_exposure":
            on_val = 3 if (not c.menu or 3 in c.menu) else max(c.menu)
            if c.menu and off_val not in c.menu:
                off_val = next((k for k, v in c.menu.items() if "manual" in v.lower()), off_val)
        if logical == "dynamic_framerate":
            on_val = c.default if c.default is not None else 1
        on[n], off[n] = on_val, off_val
    for logical, variants in camctl.VALUES.items():
        n = camctl._pick(ctrls, variants)              # noqa: SLF001
        if n is not None and ctrls[n].min is not None and ctrls[n].max is not None:
            names[logical], ranges[logical] = n, (ctrls[n].min, ctrls[n].max)
    return LockPlan(names, ranges, on, off)


def search(plan: LockPlan, set_value: Callable[[str, int], None], measure: Callable[[], Stats],
           reference: Stats, exposure_cap_ms: float = 33.0, tol_brightness: float = 6.0,
           tol_ratio: float = 0.06) -> LockOutcome:
    notes: list[str] = []
    values: dict[str, int] = {}
    for n, v in plan.auto_off.items():
        set_value(n, v)
    n = plan.names
    if "focus" in n:
        lo, hi = plan.ranges["focus"]
        step = max(1, (hi - lo) // 12)
        best = (lo, -1.0)
        for v in range(lo, hi + 1, step):
            set_value(n["focus"], v)
            s = measure().sharpness
            if s > best[1]:
                best = (v, s)
        set_value(n["focus"], best[0])
        values[n["focus"]] = best[0]
    else:
        notes.append("focus: no control (fixed-focus camera)")
    if "gain" in n:
        set_value(n["gain"], plan.ranges["gain"][0])
        values[n["gain"]] = plan.ranges["gain"][0]
    if "exposure" in n:
        lo, hi = plan.ranges["exposure"]
        cap = min(hi, int(exposure_cap_ms * EXPOSURE_UNITS_PER_MS))
        v, got = bisect(lambda x: set_value(n["exposure"], x), lambda: measure().brightness,
                        reference.brightness, lo, cap, increasing=True, tol=tol_brightness / 3)
        values[n["exposure"]] = v
        if got < reference.brightness - tol_brightness:
            notes.append(f"exposure alone reaches {got:.0f} of {reference.brightness:.0f} at <= {exposure_cap_ms:.0f} ms "
                         "(30 fps limits exposure to one frame period); raising gain")
            if "gain" in n:
                glo, ghi = plan.ranges["gain"]
                gv, got = bisect(lambda x: set_value(n["gain"], x), lambda: measure().brightness,
                                 reference.brightness, glo, ghi, increasing=True, tol=tol_brightness / 3)
                values[n["gain"]] = gv
    else:
        notes.append("exposure: no control")
    if "white_balance" in n:
        lo, hi = plan.ranges["white_balance"]
        v, got = bisect(lambda x: set_value(n["white_balance"], x), lambda: measure().br_ratio,
                        reference.br_ratio, lo, hi, tol=tol_ratio / 4)
        values[n["white_balance"]] = v
    else:
        notes.append("white balance: no control")
    if "exposure" in n and "white_balance" in n:          # WB changes brightness a little: touch exposure up
        lo, hi = plan.ranges["exposure"]
        cap = min(hi, int(exposure_cap_ms * EXPOSURE_UNITS_PER_MS))
        v0 = values[n["exposure"]]
        v, _ = bisect(lambda x: set_value(n["exposure"], x), lambda: measure().brightness, reference.brightness,
                      max(lo, v0 // 2), min(cap, v0 * 2), increasing=True, iters=5, tol=tol_brightness / 3)
        values[n["exposure"]] = v
    locked = measure()
    ok = (abs(locked.brightness - reference.brightness) <= tol_brightness
          and abs(locked.br_ratio - reference.br_ratio) <= tol_ratio)
    if not ok:
        notes.append(f"locked image differs from the reference: brightness {locked.brightness:.1f} vs "
                     f"{reference.brightness:.1f}, blue/red {locked.br_ratio:.3f} vs {reference.br_ratio:.3f}")
    ordered = {**plan.auto_off, **values}
    return LockOutcome(ordered, reference, locked, ok, notes)


def lock_camera(device: str, source_read: Callable[[], np.ndarray], roi: Optional[list[int]] = None,
                settle_s: float = 3.0, exposure_cap_ms: float = 33.0, ref_path: Optional[str] = None,
                frames: int = 3) -> LockOutcome:
    """Live lock: `source_read()` returns a fresh BGR frame (from a V4L2Source opened by the caller)."""
    from .frames import crop
    ctrls = camctl.list_controls(device)
    plan = make_plan(ctrls)

    def grab() -> np.ndarray:
        imgs = [crop(source_read(), roi) for _ in range(frames)]
        return np.median(np.stack(imgs), axis=0).astype(np.uint8)

    camctl.set_controls(device, plan.auto_on)
    time.sleep(settle_s)
    ref_img = grab()
    if ref_path:
        cv2.imwrite(ref_path, ref_img)
    reference = stats(ref_img)

    def set_value(name: str, v: int) -> None:
        camctl.set_controls(device, {name: camctl.snap(ctrls.get(name), v)})   # on the control's step
        time.sleep(0.25)                              # let the sensor apply it, then drop stale frames
        for _ in range(2):
            source_read()

    out = search(plan, set_value, lambda: stats(grab()), reference, exposure_cap_ms)
    out.controls = {k: camctl.snap(ctrls.get(k), v) for k, v in out.controls.items()}   # what was written
    return out
