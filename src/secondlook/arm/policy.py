"""Pick mode `policy`: run a Studio-exported policy through physicalai's RobotRuntime.

The runtime drives the arm until the side view reports a brick continuously for
`pick.present_seen_s`, or `pick.present_timeout_s` passes. Every policy action
passes our SafetyFilter (on_action_ready) and the Watchdog (on_tick). The
runtime's cameras are opened once and stay open; the inspection views take
their frames from them (frame_source runtime:<camera>), so no camera is ever
opened twice.

Studio exports wrap cameras in `SharedCamera` (a publisher subprocess over
iceoryx2). We unwrap them to the inner camera config, as the reference team had
to; set `keep_shared=True` to keep Studio's form.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import yaml

from .safety import ArmAbort

log = logging.getLogger(__name__)


def load_runtime_parts(export_dir: str | Path, device: str, task: Optional[str] = None,
                       keep_shared: bool = False, cache_dir: Optional[str | Path] = None) -> tuple[Any, dict, float]:
    """Return (action_source, cameras, fps) built from a Studio export's runtime.yaml.

    cache_dir: OpenVINO compiled-model cache for the policy. physicalai's InferenceModel passes extra keyword
    arguments to OpenVINOAdapter, which hands them to compile_model as its config, so CACHE_DIR reaches it."""
    from physicalai.config import instantiate

    from .export import validate
    info = validate(export_dir)                                # validated before any motion
    root = info.root
    doc = yaml.safe_load((root / "runtime.yaml").read_text())
    args = doc.get("init_args", doc.get("runtime", {}))
    if "init_args" in args:
        args = args["init_args"]
    cams = {}
    for name, c in (args.get("cameras") or {}).items():
        if not keep_shared and c.get("class_path", "").endswith("SharedCamera"):
            c = c["init_args"]["camera"]
        cams[name] = instantiate(c)
    src_cfg = args["action_source"]
    model = src_cfg["init_args"]["model"]["init_args"]
    model["export_dir"] = str((root / model.get("export_dir", "exports/openvino")).resolve())
    model["device"] = device                                  # "auto" means CPU in physicalai; be explicit
    if cache_dir is not None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        model["CACHE_DIR"] = str(Path(cache_dir).resolve())
    if task is not None and info.takes_text:                  # only policies that read text get the instruction
        src_cfg["init_args"]["task"] = task
    source = instantiate(src_cfg)
    return source, cams, float(args.get("fps", 30.0))


class SafetyCallback:
    """RobotRuntime hook: every action passes the clamp and step limit; tracking is watched."""

    def __init__(self, arm: Any, fps: Optional[float] = None) -> None:
        from ..core.looptiming import REC
        self.arm, self.rec = arm, REC
        self.tick = REC.loop("policy", fps)

    def on_inference(self, event: Any) -> None:
        lat = getattr(event, "latency_s", None)
        if lat is not None:
            self.rec.policy_latency.append(float(lat))

    def on_action_ready(self, *, action: np.ndarray, step: int) -> np.ndarray:
        return self.arm.safety(action).astype(np.float32)

    def on_tick(self, event: Any) -> None:
        self.tick.tick()
        meas = np.asarray(event.robot_state.joint_positions, float)
        self.arm.measured = meas
        if event.action_sent is not None:
            self.arm.commanded = np.asarray(event.action_sent, float)
            try:
                self.arm.watchdog.check(self.arm.commanded, meas)
            except ArmAbort as e:
                self.arm.policy_abort = str(e)
                self.arm.policy.runtime.stop()
        self.arm._telemetry_tick()                            # noqa: SLF001


class PresenceStop:
    """Stops the runtime once `present()` holds continuously for `seen_s` seconds.

    present() reads the inspection camera itself (the loop's own source, never the policy's cameras: the
    policy records and runs with top and wrist only). It must not block: it takes the newest grabbed frame."""

    def __init__(self, runtime_getter: Callable[[], Any], present: Callable[[], bool],
                 seen_s: float, check_hz: float = 5.0, clock: Callable[[], float] = time.monotonic,
                 at_pose: Optional[Callable[[np.ndarray], bool]] = None) -> None:
        self.rt, self.present, self.seen_s = runtime_getter, present, seen_s
        self.at_pose = at_pose          # presented = brick in view WHILE the arm is at the presentation pose
        self.period, self.clock = 1.0 / check_hz, clock
        self._last = 0.0
        self._since: Optional[float] = None
        self.reached = False
        self.ticks = 0

    def reset(self) -> None:
        self._since, self.reached, self._last, self.ticks = None, False, 0.0, 0

    def on_tick(self, event: Any) -> None:
        self.ticks += 1
        if self.ticks == 1:                 # presence polling starts only after the policy's first control tick
            return
        now = self.clock()
        if now - self._last < self.period:
            return
        self._last = now
        q = getattr(getattr(event, "robot_state", None), "joint_positions", None)
        near = self.at_pose is None or (q is not None and self.at_pose(np.asarray(q, float)))
        if near and self.present():
            self._since = self._since if self._since is not None else now
            if now - self._since >= self.seen_s:
                self.reached = True
                self.rt().stop()
        else:
            self._since = None


class FoldedStop:
    """Stops a pick-and-place episode once the arm is back in the folded rest pose after it has left it.

    The episodes are recorded from rest to rest (Studio, sort-bowls), so "back folded for hold_s" is the end.
    Only lift, elbow and wrist flex are compared: the recorded rest pose varies in pan and roll."""

    def __init__(self, runtime_getter: Callable[[], Any], rest: np.ndarray, min_s: float = 4.0,
                 hold_s: float = 0.7, tol: float = 10.0, leave: float = 25.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.rt, self.rest, self.min_s, self.hold_s = runtime_getter, np.asarray(rest, float), min_s, hold_s
        self.tol, self.leave, self.clock = tol, leave, clock
        self.reset()

    def reset(self) -> None:
        self.t0: Optional[float] = None
        self._since: Optional[float] = None
        self.left = False
        self.reached = False

    def on_tick(self, event: Any) -> None:
        q = getattr(getattr(event, "robot_state", None), "joint_positions", None)
        if q is None:
            return
        now = self.clock()
        self.t0 = self.t0 if self.t0 is not None else now
        d = float(np.max(np.abs(np.asarray(q, float)[1:4] - self.rest[1:4])))
        if d > self.leave:
            self.left = True
        if self.left and d <= self.tol and now - self.t0 >= self.min_s:
            self._since = self._since if self._since is not None else now
            if now - self._since >= self.hold_s:
                self.reached = True
                self.rt().stop()
        else:
            self._since = None


class PolicyPicker:
    def __init__(self, robot: Any, arm: Any, source: Any, cameras: dict, fps: float,
                 present: Callable[[], bool], seen_s: float, timeout_s: float,
                 pose_tolerance: float = 15.0) -> None:
        from physicalai.runtime import RobotRuntime
        self.cameras = cameras
        target = np.asarray(arm.wp.get("inspect"), float) if "inspect" in arm.wp.poses else None

        def at_pose(q: np.ndarray) -> bool:     # body joints except the roll, within tolerance of `inspect`
            return target is not None and float(np.max(np.abs(q[:4] - target[:4]))) <= pose_tolerance
        self.presence = PresenceStop(lambda: self.runtime, present, seen_s,
                                     at_pose=at_pose if target is not None else None)
        self.safety_cb = SafetyCallback(arm, fps)
        self._sort_stop: Optional[FoldedStop] = None
        picker = self

        class _SortHook:                       # forwards ticks to the end-of-episode check during run_sort only
            def on_tick(self, event: Any) -> None:
                if picker._sort_stop is not None:
                    picker._sort_stop.on_tick(event)

        callbacks = [self.safety_cb, _SortHook()] if getattr(arm.cfg, "flow", None) == "station" \
            else [self.safety_cb, self.presence]
        self.runtime = RobotRuntime(robot=robot, action_source=source, fps=fps, cameras=cameras,
                                    callbacks=callbacks)
        self.timeout_s = timeout_s
        self.runtime.connect()
        # station flow: the policy cameras stream only while the policy runs. The top RealSense shares a USB
        # bus with the inspection camera, whose 1080p frames arrive truncated while top streams (06.12. test).
        self.cameras_on_demand = getattr(arm.cfg, "flow", None) == "station"
        if self.cameras_on_demand:
            self._cameras_off()

    def run_until_presented(self, arm: Any) -> None:
        self.presence.reset()
        arm.policy_abort = None
        arm.safety.reset(arm._observe())                       # noqa: SLF001
        arm.watchdog.start_stage("policy pick")
        self.safety_cb.tick.pause()                             # time between policy picks is not a period
        self.runtime.run(duration_s=self.timeout_s, stop_event=getattr(arm, "stop_event", None))
        arm.hold()
        arm._check_stop()                                       # noqa: SLF001 - operator Stop ends the stage
        if getattr(arm, "policy_abort", None):
            raise ArmAbort(f"policy pick aborted: {arm.policy_abort}")
        if not self.presence.reached:
            log.warning("policy did not present a brick within %.0fs", self.timeout_s)

    def run_sort(self, arm: Any, task: str, timeout_s: float, rest: np.ndarray) -> bool:
        """flow: station, task-conditioned policy: one recorded-style episode, pick at the station and place in
        the bowl the task names, back to rest. True when the arm came back folded within timeout_s."""
        src = self.runtime.action_source
        if hasattr(src, "set_task"):
            src.set_task(task)
        stop = FoldedStop(lambda: self.runtime, rest)
        arm.policy_abort = None
        arm.safety.reset(arm._observe())                       # noqa: SLF001
        arm.watchdog.start_stage("policy sort")
        self.safety_cb.tick.pause()
        self._sort_stop = stop
        try:
            if self.cameras_on_demand:
                self._cameras_on()
            self.runtime.run(duration_s=timeout_s, stop_event=getattr(arm, "stop_event", None))
        finally:
            self._sort_stop = None
            if self.cameras_on_demand:
                self._cameras_off()
        arm.hold()
        arm._check_stop()                                       # noqa: SLF001
        if getattr(arm, "policy_abort", None):
            raise ArmAbort(f"policy sort aborted: {arm.policy_abort}")
        if not stop.reached:
            log.warning("policy sort (%s) did not end folded within %.0fs", task, timeout_s)
        return stop.reached

    def _cameras_off(self) -> None:
        for name, cam in self.cameras.items():
            try:
                cam.disconnect()
            except Exception:  # noqa: BLE001 - already closed
                log.debug("policy camera %s: disconnect failed", name, exc_info=True)

    def _cameras_on(self, warmup_s: float = 1.0) -> None:
        """Open the policy cameras and read for warmup_s so auto exposure settles before the first action."""
        t0 = time.perf_counter()
        for cam in self.cameras.values():
            cam.connect()
        end = time.monotonic() + warmup_s
        while time.monotonic() < end:
            for cam in self.cameras.values():
                try:
                    cam.read(timeout=1.0)
                except Exception:  # noqa: BLE001 - first frames may time out
                    pass
        log.info("policy cameras on in %.2fs", time.perf_counter() - t0)

    def close(self) -> None:
        try:
            self.runtime.disconnect()
        except Exception:  # noqa: BLE001
            log.exception("policy runtime disconnect failed")
