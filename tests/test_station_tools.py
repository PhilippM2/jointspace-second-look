"""Tool fixes that came with the station design: capture without the arm (turn countdown), camera controls on
their v4l2 step, `waypoints record` with torque off, `relax` says where the arm really is."""
import argparse

import numpy as np
import pytest

from secondlook.vision import camctl
from tests.test_cameras import NEW_NAMES


# ---------------------------------------------------------------- cameras lock: v4l2 step
def test_controls_parse_their_step_and_values_snap_to_it():
    c = camctl.parse_controls(NEW_NAMES)
    wb = c["white_balance_temperature"]
    assert wb.step == 10 and c["gain"].step == 1
    assert camctl.snap(wb, 4187) == 4190 and camctl.snap(wb, 4184) == 4180
    assert camctl.snap(wb, 9999) == 6500 and camctl.snap(wb, 1) == 2800
    assert camctl.matches(wb, 4187, 4190) and not camctl.matches(wb, 4170, 4190)
    assert camctl.matches(c["gain"], 12, 12) and not camctl.matches(c["gain"], 12, 14)


def test_lock_writes_snapped_values_and_accepts_one_step_readback(monkeypatch):
    written = {}
    monkeypatch.setattr(camctl, "list_controls", lambda d: camctl.parse_controls(NEW_NAMES))
    monkeypatch.setattr(camctl, "set_controls", lambda d, v: written.update(v))
    # the driver reads back its own rounding of what it was given
    monkeypatch.setattr(camctl, "get_controls", lambda d, names: {n: written[n] + (3 if n == "white_balance_temperature" else 0)
                                                                   for n in names})
    res = camctl.lock("/dev/x", {"white_balance": 4187, "exposure": 309, "gain": 12})
    assert written["white_balance_temperature"] == 4190                    # on the step before writing
    assert res.ok, res.mismatched                                           # 4193 is within one step of 4190
    mism = camctl.apply("/dev/x", {"white_balance_temperature": 4187, "gain": 12})
    assert mism == {} and written["white_balance_temperature"] == 4190


# ---------------------------------------------------------------- capture with the brick on the station
def test_countdown_tells_the_operator_to_turn_then_hold():
    out, slept = [], []
    from secondlook.vision.capture import countdown
    countdown(2.0, 1, 4, out.append, sleep=slept.append)
    assert "TURN THE BRICK NOW: frame 2/4 in 2.0 s" in out[0] and "in 0.5 s" in out[-2]
    assert "hold still: frame 2/4" in out[-1] and sum(slept) == pytest.approx(2.0)


def test_capture_waits_between_frames_with_the_callback(tmp_path):
    from secondlook.vision.capture import capture
    waits = []
    s = capture(lambda: np.zeros((8, 8, 3), np.uint8), tmp_path, "side", "train", "good", n=3, interval_s=0.5,
                session="tr1", brick_id="B01", face="front", wait=lambda sec, k: waits.append(k))
    assert len(s.files) == 3 and waits == [1, 2]                           # between frames only


def test_capture_refuses_arm_for_a_station_view(tmp_path):
    from secondlook.core.config import load_config
    from secondlook.vision.cli import run_capture
    cfg = load_config("tests/fixtures/cell_station.yaml")
    a = argparse.Namespace(view="side", split="train", label="good", count=3, interval=0.0, session="s",
                           brick_id="B01", face="front", source="file:x", data=str(tmp_path), notes=None,
                           arm="real", wiggle_deg=None)
    with pytest.raises(SystemExit, match="leave --arm out"):
        run_capture(a, cfg)


def test_station_capture_has_no_wiggle_guidance_and_counts_down(tmp_path, monkeypatch, capsys):
    import secondlook.vision.frames as frames
    import secondlook.vision.capture as cap
    from secondlook.core.config import load_config
    from secondlook.vision.cli import run_capture

    class Src:
        def read(self):
            return np.zeros((8, 8, 3), np.uint8)

        def close(self):
            pass
    monkeypatch.setattr(frames, "open_source", lambda spec, cfg: Src())
    monkeypatch.setattr(cap.time, "sleep", lambda s: None)
    cfg = load_config("tests/fixtures/cell_station.yaml")
    a = argparse.Namespace(view="side", split="train", label="good", count=2, interval=1.5, session="s",
                           brick_id="B01", face="side", source="file:x", data=str(tmp_path), notes=None,
                           arm=None, wiggle_deg=None)
    sess = run_capture(a, cfg)
    out = capsys.readouterr().out
    assert len(sess.files) == 2 and "GUIDANCE" not in out and "TURN THE BRICK NOW" in out


# ---------------------------------------------------------------- waypoints record: torque stays off
class ReadOnlyRobot:
    """Like the driver's leader role: positions readable, every action refused."""
    def __init__(self, q):
        self.q, self.connected, self.torque_calls = np.array(q, float), False, 0

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def get_observation(self):
        from tests.test_arm import Obs
        return Obs(self.q.copy())

    def send_action(self, *a, **k):
        raise RuntimeError("Cannot send actions to a leader arm")

    def set_torque(self, **k):
        self.torque_calls += 1


def test_record_reads_the_pose_without_sending_anything(tmp_path):
    from secondlook.arm import cli as arm_cli
    from tests.test_arm import make_arm
    robot = ReadOnlyRobot([1, 2, 3, 4, 5, 6])
    arm, _ = make_arm(tmp_path, robot)
    prompts = []
    a = argparse.Namespace(name="clear", arm="real", note="")
    assert arm_cli.record(arm.cfg, a, arm=arm, wait=prompts.append) == 0
    assert arm.wp.poses["clear"]["q"] == [1, 2, 3, 4, 5, 6] and prompts
    assert robot.torque_calls == 0 and not robot.connected


def test_record_opens_the_real_follower_in_the_read_only_role(monkeypatch):
    import sys
    import types
    from secondlook.arm import factory
    from secondlook.core.config import load_config
    made = {}
    fake = types.ModuleType("physicalai_so101_plugin")
    fake.SO101 = lambda **k: made.update(k) or object()
    monkeypatch.setitem(sys.modules, "physicalai_so101_plugin", fake)
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.arm.calibration = "config/calibration/so101_follower.json"
    factory.connect_robot(cfg, "real", read_only=True)
    assert made["role"] == "leader"                                         # torque off, actions refused
    factory.connect_robot(cfg, "real")
    assert made["role"] == "follower"


# ---------------------------------------------------------------- relax: where the arm really is
def test_relax_says_not_home_when_the_arm_is_not_there(tmp_path):
    from tests.test_arm import FakeRobot, make_arm
    robot = FakeRobot(q0=[0, -90, 90, 60, 0, 10], gain=1.0, blocked=1)    # shoulder_lift stuck at -90
    arm, _ = make_arm(tmp_path, robot, mode="real")
    arm.wp.set("home", [0, -60, 90, 60, 0, 10])
    asked = []
    arm.confirm = lambda m: m.startswith("First run") or asked.append(m) or False   # slow first run: yes
    arm.watchdog.max_error = 1e9                                            # let the move end without an abort
    arm.relax()
    assert "NOT at home" in asked[0] and "shoulder_lift" in asked[0]


def test_relax_says_home_when_it_is(tmp_path):
    from tests.test_arm import FakeRobot, make_arm
    robot = FakeRobot(q0=[0, -90, 90, 60, 0, 10], gain=1.0)
    arm, _ = make_arm(tmp_path, robot, mode="real")
    asked = []
    arm.confirm = lambda m: m.startswith("First run") or asked.append(m) or False   # slow first run: yes
    arm.relax()
    assert asked[-1].startswith("Arm is home")
