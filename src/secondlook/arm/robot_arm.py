"""RobotArm: the Arm protocol on top of any physicalai `Robot` (real SO101 driver or the MuJoCo sim).

All motion goes through one control loop here:
    minimum-jerk setpoints -> SafetyFilter (clamp + per-tick step) -> robot.send_action
    -> robot.get_observation -> Watchdog (tracking error, stage timeout) -> telemetry
On any exception the arm holds its measured pose and the error propagates.
Torque is never disabled here; only `secondlook relax` does that, after a slow move home.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..core.config import CellConfig
from ..core.events import EventBus
from .base import GraspState
from .motion import plan
from .safety import ArmAbort, Limits, SafetyFilter, Watchdog
from .waypoints import Waypoints

log = logging.getLogger(__name__)
GRIPPER = 5
ROLL = 4
HOME_TOL = 5.0          # units: `relax` calls the arm home only when every joint is this close


class RegisterReader:
    """Load (60), temperature (63) and current (69) from the SO-101 servos over the driver's own bus.

    Reads one servo per call (round-robin) so a control tick never waits for all six.
    Uses the driver's private `_connection`; if it is absent, `available` is False.
    """

    ADDR = {"load": (60, 2), "temperature": (63, 1), "current": (69, 2)}

    def __init__(self, robot: Any) -> None:
        conn = getattr(robot, "_connection", None)
        self.robot = robot
        self.ids = list(getattr(robot, "servo_ids", {}).values())
        self.available = conn is not None and hasattr(conn, "packet_handler") and len(self.ids) == 6
        self.load = [None] * 6
        self.temperature = [None] * 6
        self.current = [None] * 6
        self.i = 0
        self.errors = 0

    def step(self) -> None:
        if not self.available:
            return
        conn = self.robot._connection          # noqa: SLF001 - same connection, same thread (half-duplex bus)
        sid = self.ids[self.i]
        try:
            ph, port = conn.packet_handler, conn.port_handler
            v, res, err = ph.read2ByteTxRx(port, sid, 60)
            if res == 0:
                mag = v & 0x3FF
                self.load[self.i] = -mag if v & 0x400 else mag          # sign-magnitude, sign in bit 10
            v, res, err = ph.read1ByteTxRx(port, sid, 63)
            if res == 0:
                self.temperature[self.i] = v
            v, res, err = ph.read2ByteTxRx(port, sid, 69)
            if res == 0:
                self.current[self.i] = v
        except Exception:  # noqa: BLE001 - telemetry must never stop motion
            self.errors += 1
            if self.errors > 50:
                self.available = False
                log.warning("servo register telemetry disabled after repeated errors")
        self.i = (self.i + 1) % 6


class RobotArm:
    def __init__(self, robot: Any, cfg: CellConfig, waypoints: Waypoints, bus: Optional[EventBus] = None,
                 mode: str = "sim", pick_mode: str = "scripted", roll_units_per_degree: float = 200 / 320,
                 confirm: Optional[Callable[[str], bool]] = None, history_path: str = "runs/motion_history.json",
                 before_pick: Optional[Callable[[], None]] = None, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        a = cfg.arm
        self.robot, self.cfg, self.wp, self.bus = robot, cfg, waypoints, bus
        self.mode, self.pick_mode = mode, pick_mode
        self.hz = a.control_hz                    # build_policy sets the policy export's fps when one is loaded
        self.hz_source = "arm.control_hz"
        self.max_speed = np.asarray(a.safety.max_speed, float)
        self.safety = SafetyFilter(Limits.normalized(margin=a.safety.limit_margin), np.asarray(a.safety.max_step, float))
        self.watchdog = Watchdog(a.safety.tracking_error_max, a.safety.tracking_error_s, a.safety.stage_timeout_s)
        self.roll_units_per_degree = roll_units_per_degree
        self.confirm = confirm or (lambda msg: input(f"{msg} [y/N] ").strip().lower() == "y")
        self.history_path = Path(history_path)
        self.before_pick = before_pick
        self.sleep, self.clock = sleep, clock
        self.regs = RegisterReader(robot) if mode == "real" else None
        self.measured: Optional[np.ndarray] = None
        self.commanded: Optional[np.ndarray] = None
        self.policy: Any = None                   # PolicyPicker, set by the factory in policy mode
        self._last_tel = 0.0
        self._at = "unknown"
        self.grasp_closed_at: Optional[float] = None
        self.stop_event: Any = None                   # threading.Event set by the operator's Stop

    def _check_stop(self) -> None:
        if self.stop_event is not None and self.stop_event.is_set():
            from ..core.control import OperatorStop
            raise OperatorStop("operator stop")

    # ------------------------------------------------------------------ lifecycle
    def connect(self) -> None:
        self.robot.connect()
        obs = self.robot.get_observation()
        self.measured = np.asarray(obs.joint_positions, float)
        self.commanded = self.measured.copy()
        self.safety.reset(self.measured)

    def close(self) -> None:
        try:
            self.hold()
        finally:
            if self.policy is not None:
                self.policy.close()
            self.robot.disconnect()

    def runtime_cameras(self) -> dict:
        return self.policy.cameras if self.policy is not None else {}

    # ------------------------------------------------------------------ low level
    def _observe(self) -> np.ndarray:
        self.measured = np.asarray(self.robot.get_observation().joint_positions, float)
        return self.measured

    def _send(self, q: Sequence[float]) -> np.ndarray:
        cmd = self.safety(q)
        self.robot.send_action(cmd.astype(np.float32), goal_time=1.0 / self.hz)
        self.commanded = cmd
        return cmd

    def _telemetry_tick(self) -> None:
        if self.regs is not None:
            self.regs.step()
        now = self.clock()
        if self.bus is not None and now - self._last_tel >= 1.0 / max(self.cfg.arm.telemetry_hz, 0.1):
            self._last_tel = now
            self.bus.emit("telemetry", None, **self.telemetry())

    def _first_run_scale(self, key: str) -> float:
        if self.mode != "real":
            return 1.0
        hist = json.loads(self.history_path.read_text()) if self.history_path.is_file() else {}
        done = hist.get(self.wp.calibration_id, [])
        if key in done:
            return 1.0
        if not self.confirm(f"First run of motion {key} on this calibration: run at "
                            f"{self.cfg.arm.safety.first_run_speed_scale:.0%} speed?"):
            raise ArmAbort(f"operator declined the first run of {key}")
        hist.setdefault(self.wp.calibration_id, []).append(key)
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self.history_path.write_text(json.dumps(hist, indent=1))
        return self.cfg.arm.safety.first_run_speed_scale

    def move_to(self, target: Sequence[float], stage: str, speed_scale: float = 1.0, settle_s: float = 0.6,
                settle_tol: float = 3.0) -> None:
        if self.commanded is None:
            self.connect()
        q0 = self.commanded.copy()
        traj = plan(q0, target, self.max_speed, self.hz, speed_scale)
        self.watchdog.start_stage(stage, self.clock())
        period = 1.0 / self.hz
        from ..core.looptiming import REC
        tick = REC.loop("scripted", self.hz)
        tick.pause()
        try:
            nxt = self.clock()
            steps = list(traj) + [np.asarray(target, float)] * int(settle_s * self.hz)
            for i, sp in enumerate(steps):
                self._check_stop()
                tick.tick()
                cmd = self._send(sp)
                nxt += period
                d = nxt - self.clock()
                if d > 0:
                    self.sleep(d)
                meas = self._observe()
                self.watchdog.check(cmd, meas, self.clock())
                self._telemetry_tick()
                if i >= len(traj) and np.max(np.abs(np.delete(cmd - meas, GRIPPER))) < settle_tol:
                    break
        except BaseException:
            self.hold()
            raise

    def go(self, name: str, speed_scale: float = 1.0) -> None:
        key = f"{self._at}->{name}"
        scale = min(speed_scale, self._first_run_scale(key))
        q = list(self.wp.get(name))
        if self.commanded is not None:
            q[GRIPPER] = float(self.commanded[GRIPPER])        # waypoints move the arm; gripper() moves the jaws
        self.move_to(q, f"go {name}", scale)
        self._at = name

    def reset_home(self, settle_s: float = 0.5, duration_s: float = 2.5, hz: float = 30.0,
                   skip_within: float = 0.10, max_lag: float = 0.30, ignore_steps: int = 10) -> str:
        """Reset to the saved home pose (spec 4.3): hold still `settle_s` so policy motion settles, then
        interpolate over `duration_s` at `hz`. Skip when already within `skip_within` of the pose
        (relative distance). Abort and hold when a joint lags more than `max_lag` of the move, ignoring
        the first `ignore_steps` steps while the gravity-loaded shoulder starts moving.
        Returns "skipped" or "moved"; raises ArmAbort on a likely collision."""
        target = np.asarray(self.wp.get("home"), float)
        target[GRIPPER] = self.cfg.arm.gripper.open      # home always has the jaws open: identical top-camera scene
        self.hold()
        t_end = self.clock() + settle_s
        while self.clock() < t_end:
            self._check_stop()
            self.sleep(1.0 / hz)
            self._observe()
            self._telemetry_tick()
        cur = self._observe().copy()
        rel = float(np.linalg.norm(target - cur) / max(np.linalg.norm(target), 1e-8))
        if rel <= skip_within:
            self.hold()
            self._at = "home"
            return "skipped"
        travel = np.abs(target - cur)
        scale = max(float(travel.max()), 1e-6)
        # never faster than the per-joint speed limits allow
        dur = max(duration_s, float(np.max(1.875 * travel / self.max_speed)))
        steps = max(1, int(round(dur * hz)))
        lim = self.safety.limits
        self.watchdog.start_stage("reset home", self.clock())
        try:
            nxt = self.clock()
            for i in range(1, steps + 1):
                self._check_stop()
                s = i / steps
                k = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
                cmd = np.clip(cur + (target - cur) * k, lim.lo, lim.hi)
                self.robot.send_action(cmd.astype(np.float32), goal_time=1.0 / hz)
                self.commanded = cmd
                nxt += 1.0 / hz
                d = nxt - self.clock()
                if d > 0:
                    self.sleep(d)
                meas = self._observe()
                self._telemetry_tick()
                if i > ignore_steps:
                    lag = np.abs(meas - cmd)
                    lag[GRIPPER] = 0.0
                    j = int(np.argmax(lag))
                    if lag[j] / scale > max_lag:
                        raise ArmAbort(f"reset home: {self.watchdog.joints[j]} lags {lag[j] / scale:.0%} of the move "
                                       f"at step {i}/{steps} (likely collision); holding the measured pose")
        except BaseException:
            self.hold()
            raise
        self.safety.reset(self._observe())
        self.commanded = self.measured.copy()
        self._at = "home"
        return "moved"

    def gripper(self, value: float, stage: str, speed_scale: float = 1.0) -> None:
        q = self.commanded.copy()
        q[GRIPPER] = value
        self.move_to(q, stage, speed_scale=speed_scale, settle_s=0.5, settle_tol=1e9)

    # ------------------------------------------------------------------ Arm protocol
    def next_brick(self) -> None:
        """Called at the start of each brick, before the top look (sim: places the brick on its spot)."""
        if self.before_pick:
            self.before_pick()
            self.sleep(0.5)

    def home(self) -> None:
        self.go("home")
        if self.commanded is not None and abs(self.commanded[GRIPPER] - self.cfg.arm.gripper.open) > 1.0:
            self.gripper(self.cfg.arm.gripper.open, "open at home")   # same scene for every top look

    def present(self) -> None:
        g = self.cfg.arm.gripper
        if self.pick_mode == "policy" and self.policy is not None:
            self.policy.run_until_presented(self)            # ends with the brick in view, then exact pose:
            self.go("inspect", speed_scale=0.5)
            return
        self.go("above_pick")
        self.gripper(g.open, "open")
        self.go("pick")
        self.gripper(g.closed_cmd, "close")
        self.grasp_closed_at = float(self._observe()[GRIPPER])
        self.go("above_pick")
        self.go("inspect")

    def stage(self) -> None:
        """Staged flow: bring the brick to the staging mark (policy, or the scripted pick), set it down flat
        there with a scripted place, open, and go home so the top view sees it."""
        g = self.cfg.arm.gripper
        if self.pick_mode == "policy" and self.policy is not None:
            self.policy.run_until_presented(self)            # brick held; the place below is scripted
        else:
            self.go("above_pick")
            self.gripper(g.open, "open")
            self.go("pick")
            self.gripper(g.closed_cmd, "close")
            self.go("above_pick")
        self.go("above_mark")
        self.go("mark", speed_scale=0.5)
        self.gripper(g.open, "set down")
        self.go("above_mark")
        self.go("home")

    def present_from_mark(self) -> None:
        """Staged flow: scripted pick from the mark (always the same pose), then hold at inspect."""
        g = self.cfg.arm.gripper
        self.go("above_mark")
        self.gripper(g.open, "open")
        self.go("pick_mark", speed_scale=0.5)               # where a brick set down at `mark` is gripped from
        self.gripper(g.closed_cmd, "close")
        self.grasp_closed_at = float(self._observe()[GRIPPER])
        self.go("above_mark")
        self.go("inspect")

    # ------------------------------------------------------------------ flow: station
    def park(self) -> None:
        name = self.cfg.pick_station.park
        if self._at != name:                               # already parked: no move (and no first-run prompt)
            self.go(name)

    def station_pick(self) -> None:
        g = self.cfg.arm.gripper
        self.gripper(g.open, "open")
        self.go("above_pick")
        self.go("pick")
        self.gripper(g.closed_cmd, "close")
        self.grasp_closed_at = float(self._observe()[GRIPPER])

    def station_release(self) -> None:
        self.gripper(self.cfg.arm.gripper.open, "open (missed grasp)")
        self.go("above_pick")

    def station_lift(self) -> None:
        self.go("above_pick")

    def station_turn(self, degrees: float) -> None:
        """Held brick: lift, roll the wrist, set it back down on the station with that roll, open, lift."""
        self.go("above_pick")
        self.rotate_wrist(degrees)
        q = np.asarray(self.wp.get("pick"), float)
        q[ROLL] = float(self.commanded[ROLL])              # keep the turn while descending
        q[GRIPPER] = float(self.commanded[GRIPPER])        # still closed on the brick
        self.move_to(q, "set down turned", speed_scale=0.5)
        self.gripper(self.cfg.arm.gripper.open, "release turned")
        self.go("above_pick")

    def present_view(self, name: str) -> None:
        """Move the held brick to an extra held view's waypoint, e.g. inspect_bottom: gripper pointed at the
        side camera so the underside faces it. One waypoint per extra view (`waypoints record inspect_<name>`)."""
        self.go(f"inspect_{name}", speed_scale=0.5)

    def grasp_check(self) -> GraspState:
        g = self.cfg.arm.gripper
        pos = float(self._observe()[GRIPPER])
        if g.on_brick is None or g.on_nothing is None:
            return "unknown"
        # ok only near the calibrated closed-on-brick value: closed on nothing AND not closed at all are "empty"
        tol = max(3.0, 0.3 * abs(g.on_brick - g.on_nothing))
        return "ok" if abs(pos - g.on_brick) <= tol else "empty"

    def rotate_wrist(self, degrees: float) -> None:
        q = self.commanded.copy()
        du = degrees * self.roll_units_per_degree
        lim = self.safety.limits
        if q[ROLL] + du > lim.hi[ROLL] or q[ROLL] + du < lim.lo[ROLL]:
            du = -du                                         # roll the other way to stay in range
        if q[ROLL] + du > lim.hi[ROLL] or q[ROLL] + du < lim.lo[ROLL]:
            raise ArmAbort(f"a {degrees:.0f} degree roll does not fit the wrist range from {q[ROLL]:.1f}; "
                           "re-record the inspect waypoint with the roll near one end")
        q[ROLL] += du
        self.move_to(q, f"rotate {degrees:.0f}")

    def relook(self, wiggle_deg: float = 8.0) -> None:
        """Roll the wrist by a few degrees and back so the camera gets a fresh view of the same face."""
        q0 = self.commanded.copy()
        q = q0.copy()
        du = wiggle_deg * self.roll_units_per_degree
        q[ROLL] = q0[ROLL] + du if q0[ROLL] + du <= self.safety.limits.hi[ROLL] else q0[ROLL] - du
        self.move_to(q, "relook wiggle", settle_s=0.1)
        self.move_to(q0, "relook back", settle_s=0.3)

    def policy_sort(self, task: str) -> bool:
        """flow: station with a task-conditioned policy: the policy picks the brick at the station and places
        it in the bowl the task names (as recorded in Studio, rest pose to rest pose). Park pose = rest."""
        rest = np.asarray(self.wp.get(self.cfg.pick_station.park), float)
        self._at = "unknown"                            # the policy moves the arm: no known waypoint afterwards
        return self.policy.run_sort(self, task, self.cfg.pick.policy_sort_timeout_s, rest)

    def place(self, bowl: str) -> None:
        """bowl: good | defect | review (cell.yaml bowls maps it to the waypoint suffix)."""
        if isinstance(bowl, bool):                       # older callers: place(defective)
            bowl = "defect" if bowl else "good"
        bowl = self.cfg.bowls[bowl]
        via = f"via_{bowl}" if f"via_{bowl}" in self.wp.poses else None   # optional detour (e.g. high, around a camera)
        if via:
            self.go(via)
        self.go(f"above_{bowl}")
        self.go(f"drop_{bowl}")
        self.gripper(self.cfg.arm.gripper.open, "release")
        self.go(f"above_{bowl}")
        if via:
            self.go(via)                                   # same detour on the way back to park

    def telemetry(self) -> Optional[dict]:
        r = self.regs
        return {"positions": None if self.measured is None else [round(float(v), 3) for v in self.measured],
                "commanded": None if self.commanded is None else [round(float(v), 3) for v in self.commanded],
                "effort": list(r.load) if r and r.available else None,
                "temperature": list(r.temperature) if r and r.available else None,
                "current": list(r.current) if r and r.available else None,
                "source": self.mode}

    def home_error(self) -> tuple[str, float]:
        """(joint, units) of the largest gap between the measured pose and the home waypoint, gripper excluded."""
        d = np.abs(self._observe() - np.asarray(self.wp.get("home"), float))
        d[GRIPPER] = 0.0
        j = int(np.argmax(d))
        return self.watchdog.joints[j], float(d[j])

    def hold(self) -> None:
        try:
            meas = self._observe()
            self.robot.send_action(meas.astype(np.float32), goal_time=1.0 / self.hz)
            self.commanded = meas.copy()
            self.safety.reset(meas)
        except Exception:  # noqa: BLE001
            log.exception("hold: could not command the measured pose")

    def relax(self, confirm: bool = True) -> None:
        """Slow move home, then torque off (real arm only)."""
        self.go("home", speed_scale=0.3)
        if self.mode != "real":
            return
        joint, off = self.home_error()
        where = (f"Arm is home (every joint within {off:.1f} units)" if off <= HOME_TOL else
                 f"Arm is NOT at home: {joint} is {off:.1f} units away (blocked, or the move ended early)")
        if confirm and not self.confirm(f"{where}. Disable torque now (it will sag)?"):
            return
        set_torque = getattr(self.robot, "set_torque", None)
        if set_torque is None:
            raise RuntimeError("this robot driver has no set_torque()")
        if hasattr(self.robot, "torque_on_disconnect"):
            self.robot.torque_on_disconnect = False
        set_torque(enabled=False)
