"""`secondlook waypoints record|list|goto|play|sim-generate`, `secondlook gripper` and `secondlook relax`."""
from __future__ import annotations

import argparse

import numpy as np

from ..cli import _load, command


def _arm(cfg, mode: str, need_waypoints: bool = False):
    from .factory import SIM_ROLL_UNITS_PER_DEG, connect_robot, real_roll_units_per_degree
    from .robot_arm import RobotArm
    from .waypoints import Waypoints
    robot, cal = connect_robot(cfg, mode)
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
        arm, wp = _arm(cfg, a.arm)
        arm.connect()
        try:
            if a.wp_cmd == "record":
                if a.arm == "real":
                    print("Move the arm to the pose (teleoperate, or by hand with torque off), then press Enter.")
                    input()
                q = arm._observe().tolist()                       # noqa: SLF001
                wp.set(a.name, q, a.note)
                wp.save()
                print(f"recorded {a.name} = {np.round(q, 1).tolist()} -> {wp.path}")
            elif a.wp_cmd == "goto":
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
        arm.relax()
        if a.arm == "real":
            arm.robot.disconnect()
        return 0
    p.set_defaults(func=run)
