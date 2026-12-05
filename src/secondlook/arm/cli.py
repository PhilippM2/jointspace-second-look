"""`secondlook waypoints record|list|goto|play|teach|sim-generate`, `secondlook gripper`, `secondlook capture-cycle`
and `secondlook relax`."""
from __future__ import annotations

import argparse
from typing import Optional

import numpy as np

from ..cli import _load, command


def _arm(cfg, mode: str, need_waypoints: bool = False, read_only: bool = False):
    from .factory import SIM_ROLL_UNITS_PER_DEG, connect_robot, real_roll_units_per_degree
    from .robot_arm import RobotArm
    from .waypoints import Waypoints
    robot, cal = connect_robot(cfg, mode, read_only=read_only)
    wp = Waypoints.load(cfg.arm.waypoints, cal, cfg.arm.unit)
    roll = SIM_ROLL_UNITS_PER_DEG if mode == "sim" else real_roll_units_per_degree(cfg.arm.calibration)
    arm = RobotArm(robot, cfg, wp, None, mode, "scripted", roll)
    return arm, wp


@command
def add_waypoints(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("waypoints", help="record and replay arm poses")
    ws = p.add_subparsers(dest="wp_cmd", required=True, metavar="action")
    for name in ("record", "goto"):
        q = ws.add_parser(name)
        q.add_argument("name")
        q.add_argument("--arm", choices=["sim", "real"], required=True)
        q.add_argument("--note", default="")
        q.add_argument("--speed", type=float, default=0.5, help="speed scale for goto")
    pl = ws.add_parser("play", help="visit waypoints in order")
    pl.add_argument("names", nargs="+")
    pl.add_argument("--arm", choices=["sim", "real"], required=True)
    pl.add_argument("--speed", type=float, default=0.5)
    te = ws.add_parser("teach", help="teach poses with the leader arm: the follower mirrors it under torque")
    te.add_argument("--arm", choices=["real"], required=True)
    te.add_argument("--leader-port", default=LEADER_PORT)
    te.add_argument("--leader-calibration", default=LEADER_CALIBRATION)
    te.add_argument("--approach-speed", type=float, default=0.3, help="speed scale of the first move to the leader")
    ws.add_parser("list")
    sg = ws.add_parser("sim-generate", help="DEV: compute simulator waypoints by IK (single_pick_place scene)")
    sg.add_argument("--force", action="store_true")

    def run(a: argparse.Namespace) -> int:
        cfg = _load(a)
        if a.wp_cmd == "list":
            from .waypoints import Waypoints
            wp = Waypoints.load(cfg.arm.waypoints)
            print(f"{wp.path}  calibration {wp.calibration_id}  unit {wp.unit}")
            for n, v in wp.poses.items():
                print(f"  {n:12s} {np.round(v['q'], 1).tolist()}  {v.get('recorded', '')} {v.get('note', '')}")
            for mode in ("scripted", "policy"):
                print(f"  missing for {mode} pick: {', '.join(wp.missing(mode)) or 'none'}")
            return 0
        if a.wp_cmd == "sim-generate":
            return sim_generate(cfg, a.force)
        if a.wp_cmd == "teach":
            return teach(cfg, a)
        if a.wp_cmd == "record":
            return record(cfg, a)
        arm, wp = _arm(cfg, a.arm)
        arm.connect()
        try:
            if a.wp_cmd == "goto":
                arm.go(a.name, speed_scale=a.speed)
                print(f"at {a.name}: measured {np.round(arm.measured, 1).tolist()}")
            elif a.wp_cmd == "play":
                for n in a.names:
                    arm.go(n, speed_scale=a.speed)
                    print(f"at {n}")
        finally:
            arm.hold()
            arm.robot.disconnect()
        return 0
    p.set_defaults(func=run)


def sim_generate(cfg, force: bool) -> int:
    """IK waypoints for the MuJoCo single_pick_place scene (brick spot 0.28, 0.05; bowls either side)."""
    from ..twin.kinematics import SO101Model
    from .waypoints import Waypoints
    wp = Waypoints.load(cfg.arm.waypoints)
    if wp.poses and not force:
        raise SystemExit(f"{wp.path} already has poses; pass --force to overwrite")
    wp = Waypoints(wp.path, "sim:so101", "normalized")
    k = SO101Model(mapping="range")
    seed = k.to_rad([0, -20, 20, 60, 0, 60])
    targets = {   # name: (xyz in the robot base frame, down_weight)
        # The gripperframe site is at the fixed jaw; it goes 2 cm short of the brick centre so the
        # jaws straddle the 4 cm cube (tested in the sim: the cube lifts, gripper reads ~25 on it).
        "above_pick": ((0.26, 0.05, 0.08), 0.3), "pick": ((0.26, 0.05, 0.018), 0.3),
        "above_good": ((0.22, -0.28, 0.10), 0.05), "drop_good": ((0.22, -0.28, 0.06), 0.05),
        "above_bad": ((0.22, 0.28, 0.10), 0.05), "drop_bad": ((0.22, 0.28, 0.06), 0.05),
        # bins: 3 - the review place: on the table in front of the base, clear of the pick spot and both bowls
        "above_review": ((0.12, 0.20, 0.10), 0.05), "drop_review": ((0.12, 0.20, 0.05), 0.05),
        "inspect": ((0.20, 0.0, 0.22), 0.0),
        # flow: staged - the staging mark, 15 cm to the right of the pick spot (brick centre 0.28, -0.10)
        "above_mark": ((0.26, -0.10, 0.08), 0.3), "mark": ((0.26, -0.10, 0.018), 0.3),
        # a cube set down at `mark` rests under the fixed jaw (0.26): grip it from 2 cm short, like `pick`
        "pick_mark": ((0.24, -0.105, 0.018), 0.3),
    }
    wp.set("home", [0.0, -95.0, 90.0, 60.0, 0.0, 10.0], "sim: folded")
    for name, (xyz, dw) in targets.items():
        q, err = k.ik(xyz, seed, down_weight=dw)
        u = k.to_units(q)
        u[4] = -56.0 if name == "inspect" else 0.0         # inspect roll near one end: a 180 deg roll fits
        u[5] = 60.0
        wp.set(name, u.tolist(), f"sim IK target {xyz}, residual {err * 1000:.1f} mm")
        print(f"{name:11s} {np.round(u, 1).tolist()}  residual {err * 1000:.1f} mm")
    wp.save()
    print(f"saved {wp.path} (calibration sim:so101)")
    return 0


def record(cfg, a: argparse.Namespace, arm=None, wait=input) -> int:
    """`waypoints record`: read the pose of a hand-posed arm. On the real arm the follower is opened read-only
    (the driver's leader role): torque stays OFF the whole time, so the arm can be posed by hand."""
    real = a.arm == "real"
    if arm is None:
        arm, _ = _arm(cfg, a.arm, read_only=real)
    if real:
        print("Torque stays OFF (read-only connection): support the arm, it is limp.")
    arm.connect()
    try:
        if real:
            wait("Pose the arm by hand, then press Enter to record. ")
        q = arm._observe().tolist()                           # noqa: SLF001
        arm.wp.set(a.name, q, a.note)
        arm.wp.save()
        print(f"recorded {a.name} = {np.round(q, 1).tolist()} -> {arm.wp.path}")
    finally:
        arm.robot.disconnect()                                # read-only: never enables torque on the way out
    return 0


LEADER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C94086751-if00"
LEADER_CALIBRATION = "config/calibration/so101_leader.json"


def teach(cfg, a: argparse.Namespace, arm=None, leader=None, poll=None) -> int:
    """`waypoints teach`: follower mirrors the leader; a typed name saves the follower's measured pose."""
    import queue
    import sys
    import threading

    from .teach import Teacher, make_leader
    if arm is None:
        arm, _ = _arm(cfg, a.arm)
    if leader is None:
        leader = make_leader(a.leader_port, a.leader_calibration, cfg.arm.unit)
    if poll is None:
        lines: "queue.Queue[str]" = queue.Queue()

        def reader() -> None:
            for line in sys.stdin:
                lines.put(line)
            lines.put("q")                                          # stdin closed: quit like "q"

        threading.Thread(target=reader, daemon=True).start()

        def poll():
            try:
                return lines.get_nowait()
            except queue.Empty:
                return None
    leader.connect()
    try:
        arm.connect()
        try:
            t = Teacher(arm, leader)
            print(f"leader {a.leader_port} (torque off), follower {cfg.arm.serial_port}. Ctrl+C stops and holds.")
            print("moving the follower slowly to the leader's pose ...")
            t.approach(a.approach_speed)
            print(f"mirroring the leader at {arm.hz:g} Hz (gripper too), through arm.safety limits")
            t.run(poll)
            print("quit: follower holds its pose with torque on; leader stays limp")
        finally:
            arm.hold()
            arm.robot.disconnect()                                  # follower: torque stays on (holds)
    finally:
        leader.disconnect()                                         # leader: torque stays off
    return 0


def missed_pick(pos: float, g) -> Optional[bool]:
    """True when the closed gripper reads near arm.gripper.on_nothing (closed on air). None: not calibrated."""
    if g.on_nothing is None:
        return None
    tol = 3.0 if g.on_brick is None else max(3.0, 0.3 * abs(g.on_brick - g.on_nothing))
    return abs(pos - g.on_nothing) <= tol


def capture_cycle(arm, cfg, a: argparse.Namespace, capture_fn, wait=input) -> int:
    """One pick -> inspect -> capture -> release cycle through RobotArm.go()/gripper() and the capture command."""
    from .robot_arm import GRIPPER
    g = cfg.arm.gripper
    s = a.speed
    if a.label == "empty":
        arm.go("inspect", speed_scale=s)
        arm.gripper(g.closed_cmd, "close (empty)", speed_scale=s)
    else:
        arm.gripper(g.open, "open", speed_scale=s)
        arm.go("above_pick", speed_scale=s)
        arm.go("pick", speed_scale=s)
        arm.gripper(g.closed_cmd, "close", speed_scale=s)
        pos = float(arm._observe()[GRIPPER])                        # noqa: SLF001
        missed = missed_pick(pos, g)
        if missed is None:
            print(f"WARNING: arm.gripper.on_nothing is not set in cell.yaml: missed-pick check is OFF "
                  f"(gripper reads {pos:.1f}). Check by eye that the brick is in the jaws.")
        elif missed:
            arm.go("above_pick", speed_scale=s)
            arm.gripper(g.open, "open", speed_scale=s)
            print(f"MISSED PICK, re-place the brick (gripper {pos:.1f}, on_nothing {g.on_nothing:g})")
            return 2
        else:
            print(f"grasped: gripper {pos:.1f} (on_nothing {g.on_nothing:g})")
        arm.go("above_pick", speed_scale=s)
        arm.go("inspect", speed_scale=s)
    cap = argparse.Namespace(view="side", split=a.split, label=a.label, count=a.count, interval=a.interval,
                             session=f"{a.split}-a", brick_id=a.brick_id, face="front", source=None, data=a.data,
                             notes=a.notes, arm="real", wiggle_deg=None)
    capture_fn(cap, cfg, arm)
    if a.label != "empty":
        wait("hand under the brick, Enter to release ")
        arm.gripper(g.open, "release", speed_scale=s)
    return 0


@command
def add_capture_cycle(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("capture-cycle", help="pick the brick, present it at inspect, capture the side view, release")
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--label", required=True, choices=["good", "defect", "empty"])
    p.add_argument("--brick-id")
    p.add_argument("--count", type=int, default=3, help="images (cycled over base, +wiggle, -wiggle)")
    p.add_argument("--speed", type=float, default=0.6)
    p.add_argument("--interval", type=float, default=0.2)
    p.add_argument("--data", default="data")
    p.add_argument("--notes")

    def run(a: argparse.Namespace) -> int:
        if a.label != "empty" and not a.brick_id:
            raise SystemExit("capture-cycle: --brick-id is required for good and defect")
        from ..vision.cli import run_capture
        cfg = _load(a)
        arm, _ = _arm(cfg, "real")
        arm.connect()
        try:
            return capture_cycle(arm, cfg, a, run_capture)
        finally:
            arm.hold()
            arm.robot.disconnect()
    p.set_defaults(func=run)


def gripper_target(cfg, target: str) -> tuple[float, str]:
    """open -> arm.gripper.open; close -> arm.gripper.closed_cmd (what every grasp in the loop commands);
    a number -> that many gripper units (0..100)."""
    g = cfg.arm.gripper
    if target == "open":
        return float(g.open), "arm.gripper.open"
    if target == "close":
        return float(g.closed_cmd), "arm.gripper.closed_cmd"
    try:
        v = float(target)
    except ValueError:
        raise SystemExit(f"gripper: expected open, close or a number 0..100, got {target!r}") from None
    if not 0.0 <= v <= 100.0:
        raise SystemExit(f"gripper: {v} is outside the gripper range 0..100")
    return v, "value"


@command
def add_gripper(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("gripper", help="open or close the jaws only (joints 1-5 hold where they are)")
    p.add_argument("target", help="open, close, or a value in gripper units (0..100)")
    p.add_argument("--arm", choices=["sim", "real"], required=True)
    p.add_argument("--speed", type=float, default=0.5, help="speed scale")

    def run(a: argparse.Namespace) -> int:
        cfg = _load(a)
        value, src = gripper_target(cfg, a.target)
        arm, _ = _arm(cfg, a.arm)
        arm.connect()
        try:
            before = float(arm.measured[5])
            arm.gripper(value, f"gripper {a.target}", speed_scale=a.speed)   # commanded joints 1-5 = measured
            print(f"gripper {a.target} = {value:g} ({src}): measured {before:.1f} -> {float(arm.measured[5]):.1f}")
        finally:
            arm.hold()
            arm.robot.disconnect()
        return 0
    p.set_defaults(func=run)


@command
def add_home(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("home", help="save the current pose as home, or go there with the reset procedure")
    p.add_argument("action", choices=["save", "go"])
    p.add_argument("--arm", choices=["sim", "real"], required=True)

    def run(a: argparse.Namespace) -> int:
        cfg = _load(a)
        arm, wp = _arm(cfg, a.arm)
        arm.connect()
        try:
            if a.action == "save":
                q = arm._observe().tolist()                       # noqa: SLF001
                wp.set("home", q, "home save")
                wp.save()
                print(f"home = {np.round(q, 1).tolist()} saved to {wp.path}")
            else:
                print("REMINDER: a software stop is not a physical emergency stop.")
                print(f"reset home: {arm.reset_home()}  measured {np.round(arm.measured, 1).tolist()}")
        finally:
            arm.hold()
            arm.robot.disconnect()
        return 0
    p.set_defaults(func=run)


@command
def add_relax(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("relax", help="move home slowly, then disable torque (real arm only)")
    p.add_argument("--arm", choices=["sim", "real"], default="real")

    def run(a: argparse.Namespace) -> int:
        cfg = _load(a)
        arm, _ = _arm(cfg, a.arm)
        arm.connect()
        print("REMINDER: a software stop is not a physical emergency stop.")
        arm.relax()                                       # says where the arm really is before torque goes off
        if a.arm == "real":
            arm.robot.disconnect()
        return 0
    p.set_defaults(func=run)
