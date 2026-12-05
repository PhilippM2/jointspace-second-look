"""`secondlook gripper open|close|VALUE`: moves only the jaws, to the config's values, via RobotArm.gripper()."""
import numpy as np
import pytest

import secondlook.arm.cli as arm_cli
from secondlook.cli import main
from secondlook.core.config import load_config
from tests.test_arm import FakeRobot, make_arm


@pytest.fixture
def fake(tmp_path, monkeypatch):
    robot = FakeRobot(q0=[12, -80, 85, 55, -20, 30])
    arm, _ = make_arm(tmp_path, robot)
    monkeypatch.setattr(arm_cli, "_arm", lambda cfg, mode, need_waypoints=False: (arm, arm.wp))
    return robot


@pytest.mark.parametrize("target,key", [("open", "open"), ("close", "closed_cmd"), ("42.5", None)])
def test_gripper_moves_jaws_only(fake, target, key, capsys):
    g = load_config("tests/fixtures/cell.yaml").arm.gripper
    want = float(getattr(g, key)) if key else 42.5
    assert main(["gripper", target, "--arm", "sim"]) == 0
    sent = np.array(fake.sent)
    assert np.allclose(sent[:, :5], [12, -80, 85, 55, -20])           # joints 1-5 never commanded elsewhere
    assert sent[-1, 5] == pytest.approx(want, abs=0.5)                # ends on the target (last = hold)
    assert not fake.connected                                         # disconnected afterwards, like play
    assert f"= {want:g}" in capsys.readouterr().out


def test_slower_speed_takes_more_steps(fake):
    main(["gripper", "close", "--arm", "sim", "--speed", "1.0"])
    fast = len(fake.sent)
    fake.sent.clear()
    fake.q[5] = 30.0
    main(["gripper", "close", "--arm", "sim", "--speed", "0.25"])
    assert len(fake.sent) > fast


@pytest.mark.parametrize("bad", ["101", "-1", "half"])
def test_bad_values_refused_before_connecting(fake, bad):
    with pytest.raises(SystemExit):
        main(["gripper", bad, "--arm", "sim"])
    assert fake.sent == []
