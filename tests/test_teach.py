"""waypoints teach (leader teleop) and capture-cycle, on the fake robot: no hardware, no cameras."""
import argparse

import numpy as np
import pytest

from secondlook.arm import cli as arm_cli
from secondlook.arm.teach import TEACH, Teacher, swing_warnings
from tests.test_arm import FakeRobot, Obs, make_arm


class FakeLeader:
    """Read-only like the real leader role: send_action raises."""
    def __init__(self, q):
        self.q = np.array(q, float)
        self.connected = False

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def get_observation(self):
        return Obs(self.q.copy())

    def send_action(self, *a, **k):
        raise RuntimeError("Cannot send actions to a leader arm")


def lines(*xs):
    it = iter(xs)
    return lambda: next(it, None)


def ticks_then(n, *xs):
    """poll() that returns None n times, then the given lines, then 'q'."""
    seq = [None] * n + list(xs) + ["q"]
    it = iter(seq)
    return lambda: next(it, "q")


LEADER = [20, -60, 70, 40, 15, 45]


def test_approach_is_slow_and_safe_then_mirroring_includes_the_gripper(tmp_path):
    robot = FakeRobot(q0=[0, -90, 90, 60, 0, 10], gain=1.0)
    arm, _ = make_arm(tmp_path, robot)
    leader = FakeLeader(LEADER)
    t = Teacher(arm, leader, out=lambda s: None)
    t.approach(0.3)
    sent = np.array(robot.sent)
    steps = np.abs(np.diff(np.vstack([[0, -90, 90, 60, 0, 10], sent]), axis=0))
    assert np.all(steps <= np.asarray(arm.cfg.arm.safety.max_step) + 1e-9)      # never faster than max_step
    assert np.allclose(robot.q, LEADER, atol=0.5)
    leader.q[5] = 5.0                                                           # squeeze the leader trigger
    leader.q[0] = 25.0
    for _ in range(60):
        t.step()
    assert robot.q[5] == pytest.approx(5.0, abs=0.1) and robot.q[0] == pytest.approx(25.0, abs=0.1)


def test_jumps_are_step_limited_and_out_of_range_is_clamped(tmp_path):
    robot = FakeRobot(q0=LEADER, gain=1.0)
    arm, _ = make_arm(tmp_path, robot)
    leader = FakeLeader(LEADER)
    t = Teacher(arm, leader, out=lambda s: None)
    leader.q[0] = 200.0                                                         # glitch / out of range
    t.step()
    assert robot.q[0] - LEADER[0] <= arm.cfg.arm.safety.max_step[0] + 1e-9
    for _ in range(200):
        t.step()
    assert robot.q[0] <= 100 - arm.cfg.arm.safety.limit_margin + 1e-9


def test_typed_name_saves_the_measured_pose_and_keeps_the_others(tmp_path):
    robot = FakeRobot(q0=LEADER, gain=1.0)
    arm, _ = make_arm(tmp_path, robot)
    out = []
    t = Teacher(arm, FakeLeader(LEADER), out=out.append)
    t.run(ticks_then(5, "inspect", "Bad Name!"))
    assert np.allclose(arm.wp.poses["inspect"]["q"], robot.q, atol=1e-3)       # follower's measured pose
    assert "home" in arm.wp.poses and "drop_good" in arm.wp.poses               # existing poses kept
    text = "\n".join(out)
    assert "saved inspect" in text and "not a waypoint name" in text
    assert "still missing:" in text and "above_review" in text
    assert np.allclose(robot.sent[-1], robot.q)                                 # q: holds the measured pose
    from secondlook.arm.waypoints import Waypoints
    assert np.allclose(Waypoints.load(arm.wp.path).poses["inspect"]["q"], robot.q, atol=1e-3)   # on disk


def test_missing_list_shrinks(tmp_path):
    arm, _ = make_arm(tmp_path, FakeRobot(q0=LEADER, gain=1.0))
    t = Teacher(arm, FakeLeader(LEADER), out=lambda s: None)
    before = t.missing()
    assert "above_review" in before and "inspect" not in before                 # make_arm has inspect already
    t.save("above_review")
    assert "above_review" not in t.missing() and set(t.missing()) <= set(TEACH)


def test_swing_warning_for_wrist_differences():
    p = {"above_pick": {"q": [0, 0, 0, 50, 0, 50]}, "pick": {"q": [0, 10, 0, 62, 5, 50]}}
    w = swing_warnings(p)
    assert len(w) == 1 and "wrist_flex" in w[0]
    p["pick"]["q"][4] = -11
    assert len(swing_warnings(p)) == 2
    p["pick"]["q"][3], p["pick"]["q"][4] = 55, 3
    assert swing_warnings(p) == []


def test_save_prints_swing_warning(tmp_path):
    robot = FakeRobot(q0=LEADER, gain=1.0)
    arm, _ = make_arm(tmp_path, robot)                                          # above_pick wrist_flex 60, roll 0
    out = []
    Teacher(arm, FakeLeader(LEADER), out=out.append).save("pick")               # wrist_flex 40, roll 15
    assert any("WARNING" in s and "wrist_flex" in s for s in out)
    assert any("WARNING" in s and "wrist_roll" in s for s in out)


def test_ctrl_c_holds_and_disconnects_both(tmp_path, monkeypatch):
    robot = FakeRobot(q0=LEADER, gain=1.0)
    arm, _ = make_arm(tmp_path, robot)
    leader = FakeLeader(LEADER)
    n = {"i": 0}

    def poll():
        n["i"] += 1
        if n["i"] > 10:
            raise KeyboardInterrupt
        return None
    a = argparse.Namespace(arm="real", leader_port="x", leader_calibration="y", approach_speed=0.3)
    robot.connected = True
    with pytest.raises(KeyboardInterrupt):
        arm_cli.teach(arm.cfg, a, arm=arm, leader=leader, poll=poll)
    assert np.allclose(robot.sent[-1], robot.q)                                 # holds the measured pose
    assert not robot.connected and not leader.connected


# ---------------------------------------------------------------- capture-cycle
def cyc(**k):
    d = dict(split="train", label="good", brick_id="B01", count=3, speed=0.6, interval=0.0, data="data", notes=None)
    d.update(k)
    return argparse.Namespace(**d)


def run_cycle(tmp_path, robot, label="good", on_nothing=2.0):
    arm, _ = make_arm(tmp_path, robot, **{"arm.gripper.on_nothing": on_nothing})
    went, caps, waits = [], [], []
    orig = arm.go
    arm.go = lambda name, speed_scale=1.0: (went.append(name), orig(name, speed_scale=speed_scale))[1]
    rc = arm_cli.capture_cycle(arm, arm.cfg, cyc(label=label), lambda c, cfg, a: caps.append((c, a)),
                               wait=waits.append)
    return rc, arm, went, caps, waits


def test_good_cycle_picks_presents_captures_and_releases(tmp_path):
    robot = FakeRobot(q0=[0, -90, 90, 60, 0, 10], gain=1.0, gripper_stop=25.0)  # jaws stop on the brick
    rc, arm, went, caps, waits = run_cycle(tmp_path, robot)
    assert rc == 0 and went == ["above_pick", "pick", "above_pick", "inspect"]
    (c, a), = caps
    assert a is arm and c.view == "side" and c.face == "front" and c.arm == "real" and c.session == "train-a"
    assert c.split == "train" and c.label == "good" and c.brick_id == "B01" and c.count == 3
    assert waits and "Enter to release" in waits[0]
    assert robot.sent[-1][5] == pytest.approx(arm.cfg.arm.gripper.open, abs=0.5)  # released


def test_missed_pick_does_not_capture_and_exits_nonzero(tmp_path, capsys):
    robot = FakeRobot(q0=[0, -90, 90, 60, 0, 10], gain=1.0)                     # closes on air: reads closed_cmd
    rc, arm, went, caps, waits = run_cycle(tmp_path, robot, on_nothing=0.0)
    assert rc != 0 and caps == [] and waits == []
    assert went == ["above_pick", "pick", "above_pick"]
    assert robot.q[5] == pytest.approx(arm.cfg.arm.gripper.open, abs=0.5)
    assert "MISSED PICK, re-place the brick" in capsys.readouterr().out


def test_uncalibrated_on_nothing_warns_and_continues(tmp_path, capsys):
    robot = FakeRobot(q0=[0, -90, 90, 60, 0, 10], gain=1.0, gripper_stop=25.0)
    rc, _, _, caps, _ = run_cycle(tmp_path, robot, on_nothing=None)
    assert rc == 0 and len(caps) == 1 and "missed-pick check is OFF" in capsys.readouterr().out


def test_empty_skips_the_pick_and_closes_at_inspect(tmp_path):
    robot = FakeRobot(q0=[0, -90, 90, 60, 0, 10], gain=1.0)
    rc, arm, went, caps, waits = run_cycle(tmp_path, robot, label="empty")
    assert rc == 0 and went == ["inspect"] and len(caps) == 1 and waits == []
    assert robot.q[5] == pytest.approx(arm.cfg.arm.gripper.closed_cmd, abs=0.5)


class FakeSource:
    def read(self):
        return np.zeros((8, 8, 3), np.uint8)

    def close(self):
        pass


def test_run_capture_uses_the_given_arm_and_leaves_it_connected(tmp_path, monkeypatch):
    import secondlook.vision.frames as frames
    from secondlook.vision.cli import run_capture
    monkeypatch.setattr(frames, "open_source", lambda spec, cfg: FakeSource())
    robot = FakeRobot(q0=[30, -30, 40, 0, -56, 25], gain=1.0)
    arm, _ = make_arm(tmp_path, robot)
    robot.connected = True
    c = argparse.Namespace(view="side", split="train", label="good", count=3, interval=0.0, session="train-a",
                           brick_id="B01", face="front", source="file:x", data=str(tmp_path / "data"), notes=None,
                           arm="real", wiggle_deg=None)
    sess = run_capture(c, arm.cfg, arm)
    assert len(sess.files) == 3 and sess.poses == ["base", "w+8", "w-8"]
    assert robot.connected                                                      # caller's arm stays connected
    assert np.allclose(robot.q[:5], [30, -30, 40, 0, -56], atol=0.5)            # back at base
