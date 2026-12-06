"""Build SimArm / RealArm from cell.yaml. Only `--arm real` ever opens a serial port."""
from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

from ..core.config import CellConfig
from ..core.events import EventBus
from .robot_arm import RobotArm
from .waypoints import Waypoints, calibration_id

log = logging.getLogger(__name__)

# SO-101 wrist roll in the MuJoCo model spans -2.7438..2.8412 rad (about 320 degrees) over 200 units.
SIM_ROLL_UNITS_PER_DEG = 200.0 / 319.99


def real_roll_units_per_degree(calibration_path: str) -> float:
    c = json.loads(Path(calibration_path).read_text())["wrist_roll"]
    span_deg = (c["range_max"] - c["range_min"]) * 360.0 / 4096.0
    return 200.0 / span_deg


def sim_place_brick(base_url: str, joint: str = "block1:joint", pos=(0.28, 0.05, 0.02)) -> Callable[[], None]:
    """Simulator stand-in for the operator putting the brick on the marked spot."""
    def place() -> None:
        body = json.dumps({"position": list(pos), "wxyz": [1, 0, 0, 0]}).encode()
        req = urllib.request.Request(f"{base_url}/objects/{joint}/pose", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(req, timeout=2).read()
        except OSError as e:
            log.warning("could not place the sim brick: %s", e)
    return place


def connect_robot(cfg: CellConfig, mode: str, read_only: bool = False) -> tuple[Any, str]:
    """read_only (real arm): connect in the driver's leader role, which reads positions with torque OFF and
    refuses every action. `waypoints record` uses it so a hand-posed arm is never stiffened."""
    if mode == "sim":
        from physicalai.robot.transport import SharedRobot
        robot = SharedRobot.attach(cfg.arm.sim_robot_name, connect_timeout=10.0)
        return robot, "sim:so101"
    if mode == "real":
        try:
            from physicalai_so101_plugin import SO101
        except ImportError as e:
            raise RuntimeError("the real arm needs physicalai-so101-plugin (Python >= 3.12): "
                               "pip install -e '.[robot]' in the robot env; see docs/DECISIONS.md #1") from e
        if not cfg.arm.calibration:
            raise RuntimeError("arm.calibration is not set in cell.yaml (follower LeRobot calibration JSON)")
        robot = SO101(port=cfg.arm.serial_port, calibration=cfg.arm.calibration, unit=cfg.arm.unit,
                      role="leader" if read_only else "follower")
        return robot, calibration_id(cfg.arm.calibration)
    raise ValueError(f"unknown arm mode {mode!r}")


def build_arm(cfg: CellConfig, mode: str, pick: str, bus: Optional[EventBus], closers: list,
              confirm: Optional[Callable[[str], bool]] = None, place_sim_brick: bool = True,
              scenario: Optional[str] = None, shared: Optional[dict] = None) -> RobotArm:
    if pick == "policy":
        from .export import validate                      # a broken export must fail before anything moves
        if not cfg.pick.policy_export:
            raise RuntimeError("pick.policy_export is not set in cell.yaml")
        info = validate(cfg.pick.policy_export)
        cfg.pick.policy_export = str(info.root)
    robot, cal_id = connect_robot(cfg, mode)
    wp = Waypoints.load(cfg.arm.waypoints, cal_id, cfg.arm.unit)
    missing = wp.missing(pick, cfg.bins, cfg.bowls.get("review", "review"), cfg.flow, cfg.pick_station.park)
    if cfg.flow == "staged":
        from .waypoints import STAGED
        missing += [n for n in STAGED if n not in wp.poses]
    held = [v for v in cfg.active_views() if v.when == "held"]
    missing += [f"inspect_{v.name}" for v in held[1:] if f"inspect_{v.name}" not in wp.poses]   # extra held views
    if missing:
        raise RuntimeError(f"waypoints missing in {cfg.arm.waypoints}: {', '.join(missing)} "
                           "(secondlook waypoints teach --arm real)")
    roll = SIM_ROLL_UNITS_PER_DEG if mode == "sim" else real_roll_units_per_degree(cfg.arm.calibration)
    # sim only: stand-in for the operator putting the brick on its spot (both pick modes)
    before = None
    if mode == "sim" and place_sim_brick:
        from ..sim.scenes import StandIn
        before = StandIn(cfg.arm.sim_http, scenario)
    arm = RobotArm(robot, cfg, wp, bus, mode, pick, roll, confirm=confirm, before_pick=before)
    arm.connect()
    closers.append(arm.close)
    if pick == "policy":
        arm.policy = build_policy(cfg, robot, arm, closers, shared if shared is not None else {})
    return arm


def policy_camera_problem(export_cams: list[str], cfg: CellConfig) -> Optional[str]:
    """None when the export's camera list is the one cell.yaml expects (pick.policy_cameras), else what differs."""
    want, have = sorted(cfg.pick.policy_cameras), sorted(export_cams)
    if want == have:
        return None
    extra, missing = sorted(set(have) - set(want)), sorted(set(want) - set(have))
    parts = ([f"the export has {extra} that cell.yaml does not list"] if extra else []) + \
            ([f"cell.yaml lists {missing} that the export lacks"] if missing else [])
    held = {v.frame_source.partition(":")[2] for v in cfg.active_views() if v.when in ("held", "before_pick")}
    if set(extra) & held:
        parts.append(f"{sorted(set(extra) & held)} is the inspection camera: the policy uses top and wrist only, "
                     "the loop opens the inspection camera itself (POLICY_PIPELINE.md)")
    return (f"policy export cameras {have} do not match pick.policy_cameras {want}: " + "; ".join(parts) +
            ". Re-record and retrain with the cameras in pick.policy_cameras, or fix pick.policy_cameras")


def adopt_policy_rate(arm: Any, fps: Optional[float]) -> None:
    """The whole loop (scripted moves too) runs at the rate the policy was recorded and trained at."""
    if not fps:
        return
    if abs(float(fps) - arm.hz) > 1e-6:
        log.info("control rate %g Hz from the policy export (arm.control_hz was %g)", float(fps), arm.hz)
    arm.hz, arm.hz_source = float(fps), "policy export"


def build_policy(cfg: CellConfig, robot: Any, arm: RobotArm, closers: Optional[list] = None,
                 shared: Optional[dict] = None) -> Any:
    """The policy drives the pick with its own cameras (pick.policy_cameras, e.g. top and wrist). The inspection
    camera stays ours: the presence check that ends the policy reads it directly, like the looks do."""
    from ..vision.factory import open_view_source
    from ..vision.frames import crop
    from ..vision.ov_inspector import ModelMeta, presence_stat
    from .policy import PolicyPicker, load_runtime_parts
    want = "before_pick" if cfg.flow == "station" else "held"   # station: the brick lies on the station
    side = next(v for v in cfg.active_views() if v.when == want)
    kind, _, cam = side.frame_source.partition(":")
    if kind in ("camera", "runtime") and cam in cfg.pick.policy_cameras:
        raise RuntimeError(f"views[{side.name}] uses camera {cam!r}, which pick.policy_cameras gives to the policy; "
                           "the inspection camera must be one the loop opens itself (cameras: in cell.yaml)")
    meta = ModelMeta.load(Path(side.model))
    if meta.presence_ref is None or meta.presence_threshold is None:
        raise RuntimeError(f"policy pick needs the {side.name} view's presence check: capture "
                           f"--label empty images and rerun `secondlook inspect all --view {side.name}`")
    import cv2
    ref = cv2.imread(str(Path(side.model) / meta.presence_ref))
    thr = side.presence_threshold if side.presence_threshold is not None else meta.presence_threshold

    from .export import validate
    info = validate(cfg.pick.policy_export)
    problem = policy_camera_problem(list(info.cameras), cfg)
    if problem:
        raise RuntimeError(problem)
    if cfg.pick.policy_task and not info.takes_text:
        log.warning("pick.policy_task is set, but %s; the task text is not passed", info.text_reason)
    src = open_view_source(cfg, side, None, closers if closers is not None else [], shared, "policy")

    def present() -> bool:
        try:
            bgr = src.read()
        except Exception:  # noqa: BLE001 - no fresh frame: not presented (yet)
            return False
        return presence_stat(crop(bgr, side.roi), ref) >= thr

    import os
    import time
    cache = Path(os.environ.get("SECONDLOOK_OV_CACHE") or ".ov_cache") / "policy"
    t0 = time.perf_counter()
    source, cams, fps = load_runtime_parts(cfg.pick.policy_export, cfg.pick.policy_device, cfg.pick.policy_task,
                                           cache_dir=cache)
    load_s = time.perf_counter() - t0
    adopt_policy_rate(arm, fps)
    picker = PolicyPicker(robot, arm, source, cams, fps, present, cfg.pick.present_seen_s,
                          cfg.pick.present_timeout_s)
    picker.policy_name, picker.takes_text, picker.text_reason = info.policy, info.takes_text, info.text_reason
    picker.load_s, picker.cache_dir = round(load_s, 3), str(cache)
    picker.default_task = cfg.pick.policy_task if info.takes_text else None
    return picker
