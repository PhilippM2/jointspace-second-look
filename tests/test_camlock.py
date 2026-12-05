"""Reference-image lock search against a simulated camera (spec v2, 7.2)."""
import numpy as np
import pytest

from secondlook.vision import camctl
from secondlook.vision.camlock import Stats, bisect, make_plan, search, stats
from tests.test_cameras import NEW_NAMES, OLD_NAMES


class SimCam:
    """brightness = k * exposure * (1 + gain/32), saturating; blue/red falls with WB temperature; focus peak."""

    def __init__(self, k=0.5, focus_peak=None):
        self.v = {}
        self.k, self.focus_peak = k, focus_peak

    def set(self, name, val):
        self.v[name] = val

    def measure(self):
        exp = self.v.get("exposure_time_absolute", self.v.get("exposure_absolute", 100))
        gain = self.v.get("gain", 0)
        b = min(255.0, self.k * exp * (1 + gain / 32))
        wb = self.v.get("white_balance_temperature", 4600)
        ratio = 1.8 - (wb - 2800) / 3700
        sharp = 0.0
        if self.focus_peak is not None:
            sharp = 1000 - abs(self.v.get("focus_absolute", 0) - self.focus_peak) * 5
        return Stats(b, ratio, sharp)


def test_bisect_finds_monotonic_target():
    state = {}
    v, got = bisect(lambda x: state.__setitem__("x", x), lambda: state["x"] * 2.0, 300, 0, 1000)
    assert abs(v - 150) <= 1


def test_search_reproduces_reference_under_exposure_cap():
    plan = make_plan(camctl.parse_controls(NEW_NAMES))
    cam = SimCam(k=0.5)
    ref = Stats(brightness=120.0, br_ratio=1.30, sharpness=0)
    out = search(plan, cam.set, cam.measure, ref, exposure_cap_ms=33)
    assert out.ok, out.notes
    assert out.controls["auto_exposure"] == 1 and out.controls["white_balance_automatic"] == 0
    assert out.controls["exposure_time_absolute"] <= 330          # 33 ms cap in 100 us units
    assert abs(out.locked.brightness - 120) <= 6 and abs(out.locked.br_ratio - 1.30) <= 0.06
    assert "focus: no control (fixed-focus camera)" in out.notes


def test_search_raises_gain_when_exposure_is_capped():
    plan = make_plan(camctl.parse_controls(NEW_NAMES))
    cam = SimCam(k=0.2)                                            # dark scene: 330 * 0.2 = 66 < 150
    out = search(plan, cam.set, cam.measure, Stats(150.0, 1.3, 0), exposure_cap_ms=33)
    assert out.ok and out.controls["gain"] > 0
    assert any("raising gain" in n for n in out.notes)


def test_search_sweeps_focus_and_handles_old_names():
    plan = make_plan(camctl.parse_controls(OLD_NAMES))
    cam = SimCam(k=0.5, focus_peak=120)
    out = search(plan, cam.set, cam.measure, Stats(100.0, 1.0, 0))
    assert out.ok and out.controls["exposure_auto"] == 1 and out.controls["focus_auto"] == 0
    assert abs(out.controls["focus_absolute"] - 120) <= 20


def test_failed_reproduction_is_reported():
    plan = make_plan(camctl.parse_controls(NEW_NAMES))
    cam = SimCam(k=0.01)                                           # far too dark even at max gain
    out = search(plan, cam.set, cam.measure, Stats(200.0, 1.3, 0))
    assert not out.ok and any("differs" in n for n in out.notes)


def test_stats_on_image():
    img = np.zeros((10, 10, 3), np.uint8)
    img[..., 0], img[..., 2] = 100, 50
    s = stats(img)
    assert s.br_ratio == pytest.approx(2.0)
