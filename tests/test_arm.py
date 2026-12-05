"""M4: motion, safety and hold-on-abort against a fake robot object (no hardware)."""
from dataclasses import dataclass

import numpy as np
import pytest

from secondlook.arm.motion import max_velocity, min_jerk, move_duration, plan
from secondlook.arm.robot_arm import RobotArm
from secondlook.arm.safety import ArmAbort, Limits, SafetyFilter, Watchdog
from secondlook.arm.waypoints import WaypointError, Waypoints, calibration_id
from secondlook.core.config import load_config


@dataclass
class Obs:
    joint_positions: np.ndarray
    timestamp: float = 0.0
    sensor_data: dict | None = None
    images: dict | None = None


class FakeRobot:
    """Follows commands with a first-order lag; a 'blocked' joint stays where it is."""
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

    def __init__(self, q0=None, gain=0.5, blocked=None, gripper_stop=None):
        self.q = np.array(q0 if q0 is not None else [0, -90, 90, 60, 0, 10], float)
        self.gain, self.blocked, self.gripper_stop = gain, blocked, gripper_stop
        self.sent = []
        self.connected = False

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def is_connected(self):
        return self.connected

    def get_observation(self):
        return Obs(self.q.copy())

    def send_action(self, action, *, goal_time=0.1):
        a = np.asarray(action, float)
        self.sent.append(a.copy())
        new = self.q + self.gain * (a - self.q)
        if self.blocked is not None:
            new[self.blocked] = self.q[self.blocked]
        if self.gripper_stop is not None:
            new[5] = max(new[5], self.gripper_stop)          # jaws stop on a brick
        self.q = new


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, d):
        self.t += d


WP = {"home": [0, -90, 90, 60, 0, 10], "inspect": [30, -30, 40, 0, -56, 10], "above_pick": [0, 10, 20, 60, 0, 10],
      "pick": [0, 20, 10, 70, 0, 10], "above_good": [-50, 0, 30, 40, 0, 10], "drop_good": [-50, 10, 30, 40, 0, 10],
      "above_bad": [50, 0, 30, 40, 0, 10], "drop_bad": [50, 10, 30, 40, 0, 10]}


def make_arm(tmp_path, robot=None, mode="sim", **cfg_changes):
    cfg = load_config("tests/fixtures/cell.yaml")
    for k, v in cfg_changes.items():
        obj, attr = k.rsplit(".", 1) if "." in k else ("", k)
        target = cfg
        for part in obj.split(".") if obj else []:
            target = getattr(target, part)
        setattr(target, attr, v)
    wp = Waypoints(tmp_path / "wp.yaml", "sim:so101")
    for n, q in WP.items():
        wp.set(n, q)
    clock = Clock()
    arm = RobotArm(robot or FakeRobot(), cfg, wp, None, mode, "scripted", 200 / 320,
                   confirm=lambda m: True, history_path=str(tmp_path / "hist.json"),
                   sleep=clock.sleep, clock=clock)
    arm.connect()
    return arm, clock


# ---------------------------------------------------------------- interpolation
def test_min_jerk_profile():
    assert min_jerk(0.0) == 0 and min_jerk(1.0) == 1 and min_jerk(0.5) == pytest.approx(0.5)
    s = np.linspace(0, 1, 101)
    v = np.gradient(min_jerk(s), s)
    assert v[0] == pytest.approx(0, abs=1e-3) and v[-1] == pytest.approx(0, abs=1e-3)
    assert v.max() == pytest.approx(1.875, abs=0.01)


def test_plan_respects_speed_limits_and_ends_on_target():
    q0, q1 = [0, 0, 0, 0, 0, 0], [80, -40, 10, 0, 100, 50]
    vmax = [60, 60, 60, 80, 120, 150]
    traj = plan(q0, q1, vmax, hz=50)
    assert np.allclose(traj[-1], q1)
    assert np.all(max_velocity(traj, q0, 50) <= np.array(vmax) * 1.01)
    assert move_duration(q0, q1, vmax) == pytest.approx(1.875 * 80 / 60)
    slow = plan(q0, q1, vmax, hz=50, speed_scale=0.3)
    assert len(slow) > 3 * len(traj) - 3


# ---------------------------------------------------------------- clamping and step limit
def test_safety_filter_clamps_and_limits_steps():
    f = SafetyFilter(Limits.normalized(margin=2), np.array([3, 3, 3, 4, 6, 8.0]))
    f.reset([0, 0, 0, 0, 0, 50])
    out = f([500, -500, 1, 0, 0, 200])
    assert np.allclose(out, [3, -3, 1, 0, 0, 58])            # per-tick step limit
    for _ in range(100):
        out = f([500, -500, 1, 0, 0, 200])
    assert np.allclose(out, [98, -98, 1, 0, 0, 100])          # range clamp (2 units margin, gripper 0..100)
    with pytest.raises(ArmAbort):
        f([np.nan, 0, 0, 0, 0, 0])


# ---------------------------------------------------------------- watchdog
def test_watchdog_needs_sustained_error_and_ignores_gripper():
    w = Watchdog(max_error=10, max_error_s=0.5, stage_timeout_s=30)
    w.start_stage("x", now=0)
    w.check([0] * 6, [20, 0, 0, 0, 0, 0], now=0.1)             # starts the timer
    w.check([0] * 6, [0] * 6, now=0.3)                          # recovered: timer reset
    w.check([0] * 6, [0, 0, 0, 0, 0, 90], now=5)                # gripper stalled on a brick: fine
    w.check([0] * 6, [20, 0, 0, 0, 0, 0], now=10.0)
    with pytest.raises(ArmAbort, match="shoulder_pan"):
        w.check([0] * 6, [20, 0, 0, 0, 0, 0], now=10.6)
    with pytest.raises(ArmAbort, match="timeout"):
        w.check([0] * 6, [0] * 6, now=31)


# ---------------------------------------------------------------- hold on abort
def test_blocked_joint_aborts_and_holds_measured_pose(tmp_path):
    robot = FakeRobot(blocked=1)                                # shoulder_lift cannot move
    arm, _ = make_arm(tmp_path, robot)
    with pytest.raises(ArmAbort, match="shoulder_lift"):
        arm.go("inspect")
    assert np.allclose(robot.sent[-1], robot.q)                 # last command = measured pose (hold)
    assert np.allclose(arm.commanded, robot.q)


def test_exception_mid_move_holds(tmp_path):
    robot = FakeRobot()
    arm, clock = make_arm(tmp_path, robot)
    calls = {"n": 0}
    orig = robot.get_observation

    def flaky():
        calls["n"] += 1
        if calls["n"] == 20:
            raise KeyboardInterrupt
        return orig()
    robot.get_observation = flaky
    with pytest.raises(KeyboardInterrupt):
        arm.go("inspect")
    assert np.allclose(robot.sent[-1], robot.q)


def test_full_scripted_cycle_and_every_command_is_safe(tmp_path):
    robot = FakeRobot(gripper_stop=30)
    arm, _ = make_arm(tmp_path, robot)
    arm.home()
    arm.present()
    arm.rotate_wrist(180)
    arm.place("defect")
    arm.home()
    sent = np.array(robot.sent)
    lim = Limits.normalized(margin=2)
    assert np.all(sent >= lim.lo - 1e-9) and np.all(sent <= lim.hi + 1e-9)
    steps = np.abs(np.diff(sent, axis=0))
    assert np.all(steps <= np.array([3, 3, 3, 4, 6, 8]) + 1e-6)
    assert arm._at == "home"


def test_roll_reverses_to_stay_in_range(tmp_path):
    arm, _ = make_arm(tmp_path)
    arm.go("inspect")                                            # roll at -56
    arm.rotate_wrist(180)                                        # +112.5 units -> 56.5
    assert arm.commanded[4] == pytest.approx(-56 + 112.5, abs=0.5)
    arm.rotate_wrist(180)                                        # +112.5 would exceed 98: goes back
    assert arm.commanded[4] == pytest.approx(-56, abs=0.5)


def test_grasp_check_uses_calibrated_gripper_positions(tmp_path):
    arm, _ = make_arm(tmp_path, FakeRobot(gripper_stop=30))
    assert arm.grasp_check() == "unknown"
    arm.cfg.arm.gripper.on_brick, arm.cfg.arm.gripper.on_nothing = 30.0, 2.0
    arm.gripper(0, "close")
    assert arm.grasp_check() == "ok"
    arm2, _ = make_arm(tmp_path, FakeRobot())
    arm2.cfg.arm.gripper.on_brick, arm2.cfg.arm.gripper.on_nothing = 30.0, 2.0
    arm2.gripper(0, "close")
    assert arm2.grasp_check() == "empty"


def test_first_run_of_a_motion_is_slow_and_confirmed_on_real(tmp_path):
    asked = []
    arm, clock = make_arm(tmp_path, mode="real")
    arm.confirm = lambda m: asked.append(m) or True
    arm.go("inspect")
    t_first = clock.t
    arm.go("home")
    arm.go("inspect")                                            # second run of home->inspect? no: first was unknown->inspect
    arm.go("home")
    t0 = clock.t
    arm.go("inspect")                                            # home->inspect now known: full speed
    assert len(asked) == 3 and (clock.t - t0) < t_first
    arm.confirm = lambda m: False
    with pytest.raises(ArmAbort, match="declined"):
        arm.go("above_pick")


def test_waypoints_refuse_other_calibration(tmp_path):
    p = tmp_path / "cal.json"
    p.write_text('{"a": 1}')
    cid = calibration_id(str(p))
    wp = Waypoints(tmp_path / "w.yaml", cid)
    wp.set("home", [0] * 6)
    wp.save()
    assert Waypoints.load(tmp_path / "w.yaml", cid).get("home") == [0.0] * 6
    with pytest.raises(WaypointError, match="recorded under calibration"):
        Waypoints.load(tmp_path / "w.yaml", "sha256:other")
    with pytest.raises(WaypointError, match="not recorded"):
        Waypoints.load(tmp_path / "w.yaml", cid).get("inspect")


# ---------------------------------------------------------------- policy path (physicalai RobotRuntime)
def test_policy_actions_pass_safety_and_presence_stops_runtime(tmp_path):
    pytest.importorskip("physicalai.runtime")
    from secondlook.arm.policy import PolicyPicker

    robot = FakeRobot(gain=1.0)
    arm, _ = make_arm(tmp_path, robot)

    class WildSource:                                           # a policy that asks for a huge jump
        def connect(self, *, bus, session_id):
            pass

        def update(self, robot_state, camera_frames, step):   # wild jumps first, then head for `inspect`
            return np.array([500, 0, 0, 0, 0, 50] if step < 5 else WP["inspect"], np.float32)

        def disconnect(self):
            pass

    class Cam:
        frame = None

        def connect(self, timeout=5.0):
            pass

        def disconnect(self):
            pass

        def read_latest(self):
            from physicalai.capture import Frame
            return Frame(np.zeros((8, 8, 3), np.uint8), 0.0, 0)

    seen = {"n": 0}

    def present():                                   # reads the inspection camera directly, not a policy camera
        seen["n"] += 1
        return seen["n"] > 2
    picker = PolicyPicker(robot, arm, WildSource(), {"top": Cam(), "wrist": Cam()}, fps=100,
                          present=present, seen_s=0.05, timeout_s=5.0)
    picker.presence.period = 0.0
    arm.policy = picker
    picker.run_until_presented(arm)
    assert picker.presence.reached
    sent = np.array(robot.sent)
    assert np.all(np.abs(np.diff(sent[:, 0])) <= 3 + 1e-6)       # step limit applied to policy actions
    assert sent[:, 0].max() <= 98
    assert np.max(np.abs(robot.q[:4] - np.array(WP["inspect"][:4]))) <= 15     # stopped only once at the pose
    picker.close()


def test_register_reader_decodes_sign_magnitude_load():
    from types import SimpleNamespace

    from secondlook.arm.robot_arm import RegisterReader

    class PH:
        def read2ByteTxRx(self, port, sid, addr):
            return ({60: 0x400 | 123, 69: 40}[addr], 0, 0)       # load -123 (sign bit 10), current 40

        def read1ByteTxRx(self, port, sid, addr):
            return (41, 0, 0)                                     # 41 degrees C
    robot = SimpleNamespace(_connection=SimpleNamespace(packet_handler=PH(), port_handler=None),
                            servo_ids={n: i + 1 for i, n in enumerate(FakeRobot.joint_names)})
    r = RegisterReader(robot)
    assert r.available
    for _ in range(6):
        r.step()
    assert r.load == [-123] * 6 and r.temperature == [41] * 6 and r.current == [40] * 6
    assert not RegisterReader(FakeRobot()).available             # no private connection -> disabled


# ---------------------------------------------------------------- spec v2: reset home (4.3)
def test_reset_home_skips_when_close_moves_otherwise_and_aborts_on_lag(tmp_path):
    robot = FakeRobot(q0=[1, -89, 89, 60, 0, 60], gain=1.0)          # jaws open: home has them open
    arm, clock = make_arm(tmp_path, robot)
    assert arm.reset_home() == "skipped"                         # within 10% of home
    robot2 = FakeRobot(q0=[40, 0, 0, 0, 0, 10], gain=1.0)
    arm2, clock2 = make_arm(tmp_path, robot2)
    t0 = clock2.t
    assert arm2.reset_home() == "moved"
    assert np.allclose(robot2.q[:5], WP["home"][:5], atol=0.5) and clock2.t - t0 >= 0.5 + 2.5 - 0.05
    robot3 = FakeRobot(q0=[40, 0, 0, 0, 0, 10], gain=1.0, blocked=0)   # pan blocked: lags the whole move
    arm3, _ = make_arm(tmp_path, robot3)
    with pytest.raises(ArmAbort, match="shoulder_pan lags"):
        arm3.reset_home()
    assert np.allclose(robot3.sent[-1], robot3.q)                # held the measured pose


def test_reset_home_ignores_slow_start_of_first_steps(tmp_path):
    class SlowStart(FakeRobot):                                  # shoulder sags/lags only at the start
        n = 0

        def send_action(self, action, *, goal_time=0.1):
            self.n += 1
            if self.n <= 8:
                a = np.asarray(action, float).copy()
                a[1] = self.q[1]
                return super().send_action(a, goal_time=goal_time)
            return super().send_action(action, goal_time=goal_time)
    robot = SlowStart(q0=[0, 20, 20, 0, 0, 10], gain=1.0)
    arm, _ = make_arm(tmp_path, robot)
    assert arm.reset_home() == "moved"


def test_presence_polling_starts_after_first_tick():
    from types import SimpleNamespace

    from secondlook.arm.policy import PresenceStop
    calls = []
    ps = PresenceStop(lambda: None, lambda: calls.append(1) or False, seen_s=1.0, check_hz=1e9)
    ev = SimpleNamespace(camera_frames={"top": np.zeros((4, 4, 3), np.uint8)})
    ps.on_tick(ev)
    assert calls == []                                           # first control tick: no polling yet
    ps.on_tick(ev)
    assert calls == [1]


def test_grasp_check_open_gripper_is_not_ok(tmp_path):
    arm, _ = make_arm(tmp_path, FakeRobot(q0=[0, -90, 90, 60, 0, 60]))      # jaws open at 60
    arm.cfg.arm.gripper.on_brick, arm.cfg.arm.gripper.on_nothing = 25.0, 0.0
    assert arm.grasp_check() == "empty"


def test_presence_needs_the_arm_at_the_presentation_pose():
    from types import SimpleNamespace

    from secondlook.arm.policy import PresenceStop
    stopped = []
    rt = SimpleNamespace(stop=lambda: stopped.append(1))
    t = [0.0]
    ps = PresenceStop(lambda: rt, lambda: True, seen_s=0.5, check_hz=1e9, clock=lambda: t[0],
                      at_pose=lambda q: q[0] > 50)
    far = SimpleNamespace(camera_frames={"side": np.zeros((2, 2, 3))}, robot_state=SimpleNamespace(joint_positions=[0] * 6))
    near = SimpleNamespace(camera_frames={"side": np.zeros((2, 2, 3))}, robot_state=SimpleNamespace(joint_positions=[60] * 6))
    for _ in range(10):                                  # image says "present" but the arm is far away
        t[0] += 0.2
        ps.on_tick(far)
    assert not stopped and not ps.reached
    for _ in range(5):
        t[0] += 0.2
        ps.on_tick(near)
    assert ps.reached and stopped
