"""Mirror twin: unit mapping, gravity estimate, and the mapping check by end-effector position (spec 12)."""
import json
import urllib.request

import numpy as np
import pytest

from secondlook.twin.feed import TwinFeed
from secondlook.twin.kinematics import JOINTS, SO101Model


def test_range_mapping_round_trip_and_limits():
    k = SO101Model(mapping="range")
    u = np.array([-100, -50, 0, 50, 100, 30.0])
    q = k.to_rad(u)
    assert np.allclose(k.to_units(q), u)
    assert np.isclose(q[0], k.lo[0]) and np.isclose(q[4], k.hi[4])


def test_calibration_midpoint_mapping():
    cal = {n: {"range_min": 1000, "range_max": 3000} for n in JOINTS}
    k = SO101Model(mapping="calibration_midpoint", calibration=cal)
    q = k.to_rad([0, 0, 0, 0, 0, 0])
    assert np.allclose(q[:5], 0)                                   # range midpoint = model zero (to verify on site)
    q2 = k.to_rad([100, 0, 0, 0, 0, 0])
    assert q2[0] == pytest.approx(np.radians(1000 * 360 / 4095))


def test_gravity_estimate_is_largest_on_the_shoulder_when_stretched():
    f = TwinFeed()
    q, err = f.k.ik((0.38, 0.0, 0.06), f.k.to_rad([0, 0, 0, 0, 0, 50]), down_weight=0.0)   # reaching forward
    assert err < 1e-3
    stretched = f.frame(f.k.to_units(q).tolist())
    folded = f.frame([0, -95, 90, 60, 0, 10])
    s, g = stretched["gravity_share_est"], folded["gravity_share_est"]
    assert s[1] > g[1] and s[1] == max(s)
    assert len(stretched["points"]) == 8 and stretched["mapping"] == "range"


def _sim():
    try:
        return json.loads(urllib.request.urlopen("http://127.0.0.1:18080/objects", timeout=1).read())
    except (OSError, ValueError):
        return None


@pytest.mark.skipif(_sim() is None, reason="MuJoCo sim not running on :18080")
def test_sim_mapping_check_by_end_effector_position(tmp_path):
    """Hold the cube at a few poses; the cube must sit at the FK gripper position of the MEASURED joints."""
    from secondlook.arm.factory import build_arm
    from secondlook.core.config import load_config
    cfg = load_config("config/cell.sim.yaml")
    closers = []
    arm = build_arm(cfg, "sim", "scripted", None, closers)
    k = SO101Model(mapping="range")
    try:
        arm.next_brick()
        arm.reset_home()
        arm.present()
        errs = []
        for pose in ("inspect", "above_good", "above_bad"):
            arm.go(pose)
            cube = np.array(_sim()[0]["position"])
            tip, _ = k.fk(k.to_rad(arm._observe()))
            errs.append(float(np.linalg.norm(cube - tip)))
        arm.go("drop_good")
        arm.gripper(cfg.arm.gripper.open, "release")
        arm.reset_home()
    finally:
        for c in closers:
            c()
    assert max(errs) < 0.04, errs                                 # cube centre within 4 cm of the jaw site
