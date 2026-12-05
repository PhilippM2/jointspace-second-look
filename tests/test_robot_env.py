"""Real SO-101 driver path, without hardware. Runs in .venv-robot (Python >= 3.12); skipped elsewhere."""
import json

import pytest

so101 = pytest.importorskip("physicalai_so101_plugin")

from secondlook.arm.factory import connect_robot, real_roll_units_per_degree  # noqa: E402
from secondlook.arm.robot_arm import RegisterReader  # noqa: E402
from secondlook.arm.waypoints import calibration_id  # noqa: E402
from secondlook.core.config import load_config  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


@pytest.fixture
def cal(tmp_path):
    data = {n: {"id": i + 1, "drive_mode": 0, "homing_offset": 0, "range_min": 1000, "range_max": 3000}
            for i, n in enumerate(JOINTS)}
    data["wrist_roll"].update(range_min=200, range_max=3900)
    p = tmp_path / "follower.json"
    p.write_text(json.dumps(data))
    return p


def test_real_driver_builds_and_refuses_a_missing_port(cal, tmp_path):
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.arm.calibration = str(cal)
    cfg.arm.serial_port = str(tmp_path / "no-such-tty")
    robot, cid = connect_robot(cfg, "real")
    assert type(robot).__name__ == "SO101" and robot.unit == "normalized"
    assert robot.joint_names == JOINTS and cid == calibration_id(str(cal))
    assert not RegisterReader(robot).available                  # no bus connection before connect()
    with pytest.raises((ConnectionError, OSError)):
        robot.connect()
    assert not robot.is_connected()


def test_roll_units_from_calibration(cal):
    span_deg = (3900 - 200) * 360 / 4096
    assert real_roll_units_per_degree(str(cal)) == pytest.approx(200 / span_deg)
