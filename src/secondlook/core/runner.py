"""`secondlook run`: build the cell from config + flags and sort bricks."""
from __future__ import annotations

import dataclasses
import logging
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from .clock import Clock, SimClock, WallClock
from .config import CellConfig, ViewConfig, faces_summary
from .events import EventBus, Sink
from .state_machine import BrickRecord, Cell, emit_brick_finished

log = logging.getLogger(__name__)


@dataclass
class RunOptions:
    arm: str = "mock"                     # mock | sim | real
    pick: Optional[str] = None            # policy | scripted (default from config)
    inspect: str = "auto"                 # mock | model | auto (mock with the mock arm, model otherwise)
    bricks: int = 20
    views: Optional[list[str]] = None     # subset of config view names, in order
    realtime: bool = False                # mock arm: take real time per move (for the live dashboard)
    publish: bool = True
    db: Optional[str] = None
    kind: str = "run"
    quiet: bool = False
    notes: Optional[str] = None
    plan_faces: Optional[list] = None     # mock world from a trial plan (eval sort)
    plan_scenarios: Optional[list] = None  # the plan's scenario per trial (mock cases)
    scenario: Optional[str] = None        # every brick's scenario (sim scene, or a run on one scene); plan rows win
    interactive: bool = False             # `up`: stay alive; operator Start/Finish/Stop/Reset drive the loop
    wait_start: bool = False              # begin idle and wait for the operator's Start
    control: bool = True                  # open the operator control channel
    startup_only: bool = False            # stop after the first arm action (startup-bench)


def git_commit() -> Optional[str]:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             timeout=5, cwd=Path(__file__).resolve().parents[3])
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                               text=True, timeout=5, cwd=Path(__file__).resolve().parents[3])
        if out.returncode == 0:
            return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]


def select_views(cfg: CellConfig, names: Optional[list[str]]) -> list[ViewConfig]:
    if not names:
        return cfg.active_views()
    out = []
    for n in names:
        v = cfg.view(n)
        if v is None:
            raise ValueError(f"--views: no view named {n!r} in {cfg.path} (have: {', '.join(x.name for x in cfg.views)})")
        out.append(v)
    return out


class Session:
    """Everything one run needs, built from config + options. Use as a context manager."""

    def __init__(self, cfg: CellConfig, opts: RunOptions, extra_sinks: Optional[list[Sink]] = None) -> None:
        self.cfg, self.opts = cfg, opts
        self.run_id = new_run_id()
        self.views = select_views(cfg, opts.views)
        inspect = opts.inspect if opts.inspect != "auto" else ("mock" if opts.arm == "mock" else "model")
        self.inspect_mode = inspect
        self.source = "mock" if (opts.arm == "mock" or inspect == "mock") else opts.arm
        self.sinks: list[Sink] = list(extra_sinks or [])
        self.closers: list[Callable[[], None]] = []
        self.world = None

        from ..logging.db import DbWriter
        self.db = DbWriter(opts.db or cfg.logging.db, cfg.logging.media_dir, cfg.logging.telemetry_hz)
        self.db.run_id = self.run_id
        self.sinks.append(self.db)
        if opts.publish:
            from .transport import ZmqPublisher
            try:
                pub = ZmqPublisher(cfg.transport.events, cfg.transport.hwm)
                self.sinks.append(pub)
                self.closers.append(pub.close)
            except Exception as e:  # noqa: BLE001 - e.g. address in use; the run continues without live view
                log.warning("event publisher not started (%s); the dashboard will not see this run live", e)
        from .control import ControlServer, Operator
        self.op = Operator()
        self.op.mode = self.source           # reported in every control reply, so a late dashboard knows the mode
        self.clock: Clock = (WallClock(pace=opts.realtime, stop_event=self.op.stop_event)
                             if (opts.arm != "mock" or opts.realtime) else SimClock())
        self.bus = EventBus(self.run_id, self.sinks)
        self.op.on_change = lambda st, why: self.bus.emit("alert", self.op.brick, level="info", kind="operator",
                                                         state=st, message=why)
        self.control = None
        if opts.control:
            try:
                self.control = ControlServer(cfg.transport.control, self.op)
                self.closers.append(self.control.close)
            except Exception as e:  # noqa: BLE001
                if opts.interactive:
                    raise RuntimeError(f"operator control channel {cfg.transport.control} unavailable: {e}") from e
                log.warning("control channel not started (%s)", e)
        self.frames = None
        if opts.publish:
            from .frames_pub import FramePublisher
            self.frames = FramePublisher(self.bus)
            self.closers.append(self.frames.close)
        self.arm, view_pairs = self._build()
        if hasattr(self.arm, "stop_event"):
            self.arm.stop_event = self.op.stop_event
        pol = getattr(self.arm, "policy", None)
        self.op.policy_available = pol is not None
        self.op.policy_takes_text = bool(getattr(pol, "takes_text", False))
        if pol is not None and not self.op.policy_takes_text:
            self.op.instruction_why = getattr(pol, "text_reason", "") or "the loaded policy takes no text"
        elif pol is None:
            self.op.instruction_why = ("no policy loaded: mock arm" if opts.arm == "mock"
                                       else "no policy loaded (pick mode is scripted)")
        self.cell = Cell(self.arm, view_pairs, cfg.decision, self.clock, self.bus,
                         media=self.db.media_sink, frames=self.frames, foreign_score=cfg.scenes.foreign_score,
                         flow=cfg.flow, bins=cfg.bins, grasp_retries=cfg.pick_station.grasp_retries)
        self.camcheck = self._camera_check(view_pairs)
        Path("runs").mkdir(exist_ok=True)
        Path("runs/robot_loop.pid").write_text(str(__import__("os").getpid()))

    def _build(self) -> tuple[Any, list]:
        cfg, opts = self.cfg, self.opts
        if opts.arm == "mock":
            from ..arm.mock import MockArm
            from .mock_world import MockWorld
            m = cfg.mock
            if opts.plan_faces is not None:
                self.world = MockWorld.from_faces(opts.plan_faces, m.subtle_rate, m.pick_fail_rate, m.seed,
                                                  opts.plan_scenarios)
            else:
                n = opts.bricks if opts.bricks > 0 else 100000          # 0 = no limit (operator decides)
                self.world = MockWorld(n, m.defect_rate, m.subtle_rate, m.pick_fail_rate, m.seed)
            on_motion = None
            if opts.realtime and opts.publish:
                on_motion = lambda q: self.bus.emit("telemetry", None, positions=list(q), effort=None,  # noqa: E731
                                                    temperature=None, source="mock")
            self.world.lose_rate = m.lose_rate
            arm = MockArm(self.world, self.clock, on_motion, m.time_scale if opts.realtime else 1.0)
        shared: dict = {}                       # one frame source per camera, even with several views on it
        if opts.arm != "mock":
            from ..arm.factory import build_arm
            arm = build_arm(cfg, opts.arm, opts.pick or cfg.pick.mode, self.bus, self.closers,
                            scenario=opts.scenario, shared=shared)
        pairs = []
        for v in self.views:
            if self.inspect_mode == "mock":
                if self.world is None:
                    raise ValueError("--inspect mock needs --arm mock (the mock inspector scores the mock world)")
                from ..vision.mock import MockInspector
                insp = MockInspector(self.world, v.name, v.when, cfg.mock.latency_ms, faces=v.faces)
            else:
                from ..vision.factory import build_inspector
                insp = build_inspector(cfg, v, arm, self.closers, shared, opts.pick or cfg.pick.mode)
            pairs.append((v, insp))
        return arm, pairs

    def _camera_check(self, pairs: list) -> Any:
        """Scene check (moved, lighting, blocked, frozen, bowl), one per camera; None when disabled."""
        cc = self.cfg.camera_check
        if not cc.enabled:
            return None
        from ..vision.camshift import CameraCheck, MockSceneSource, MOCK_BOWLS, camera_rois, one_per_camera
        names = cc.views or one_per_camera(self.views)
        if self.world is not None and self.inspect_mode == "mock":
            # mock: a synthetic bench, referenced at start; mock.camera_shift_px / scene_fault change it
            self.mock_scenes = {n: MockSceneSource() for n in names}
            views = [(n, self.mock_scenes[n], camera_rois(self.views, n)) for n in names]
            chk = CameraCheck(views, cc.ref_dir, cc.max_shift_px, cc.margin_px, persist=False,
                              bowls={n: cc.bowls.get(n, MOCK_BOWLS) for n in names}, sleep=lambda s: None)
            chk.recapture("mock: taken at start")
            return chk
        views, seen = [], set()
        for v, insp in pairs:
            src = getattr(insp, "source", None)
            if v.name in names and src is not None and id(src) not in seen:   # one check per camera
                seen.add(id(src))
                views.append((v.name, src, camera_rois(self.views, v.name)))
        return CameraCheck(views, cc.ref_dir, cc.max_shift_px, cc.margin_px, bowls=cc.bowls) if views else None

    def apply_mock_camera_shift(self, done: int) -> None:
        m = self.cfg.mock
        if not getattr(self, "mock_scenes", None):
            return
        for src in self.mock_scenes.values():
            if m.camera_shift_px and done >= m.camera_shift_after:
                src.shift = (float(m.camera_shift_px[0]), float(m.camera_shift_px[1]))
            if m.scene_fault and done >= m.scene_fault_after:
                if m.scene_fault == "lighting":
                    src.gain, src.offset = 1.0, 25.0          # a lamp switched on: everything brighter
                elif m.scene_fault == "blocked":
                    src.blocked = True
                elif m.scene_fault == "frozen":
                    src.frozen = True
                elif m.scene_fault == "bowl":
                    src.bowl_shift = 40

    def models_snapshot(self) -> dict[str, Any]:
        out = {}
        for v in self.views:
            out[v.name] = {"model": v.model, "device": v.device, "precision": v.precision,
                           "inspect": self.inspect_mode}
        return out

    def close(self) -> None:
        for c in reversed(self.closers):
            try:
                c()
            except Exception:  # noqa: BLE001
                log.exception("cleanup failed")
        self.db.close()

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def run(cfg: CellConfig, opts: RunOptions, extra_sinks: Optional[list[Sink]] = None,
        brick_info: Optional[Callable[[int], dict]] = None,
        on_brick: Optional[Callable[[BrickRecord], None]] = None) -> list[BrickRecord]:
    """Sort bricks. Non-interactive (`run`, `eval`): starts at once, ends after opts.bricks bricks or a Stop.
    Interactive (`up`): stays alive; the operator's Start / Finish after this brick / Stop / Reset drive it.
    brick_info(i) may supply ground truth for eval runs."""
    from .control import OperatorStop
    from ..arm.safety import ArmAbort
    records: list[BrickRecord] = []
    with Session(cfg, opts, extra_sinks) as s:
        snap = cfg.to_dict()
        snap["decision"] = dataclasses.asdict(cfg.decision)
        from .ladder import Streak, detect
        level = detect(cfg)                                  # switch-on ladder level of this config (core/ladder.py)
        streak = Streak(level)
        s.bus.emit("run_started", None, config=snap, git_commit=git_commit(), source=s.source,
                   arm_mode=opts.arm, pick_mode=opts.pick or cfg.pick.mode, inspect_mode=s.inspect_mode,
                   models=s.models_snapshot(), kind=opts.kind, notes=opts.notes,
                   views=[v.name for v in s.views], mock=s.source == "mock", pid=__import__("os").getpid(),
                   interactive=opts.interactive, faces_visible=faces_summary(s.views), level=level,
                   control_hz=getattr(s.cell.arm, "hz", None), control_hz_source=getattr(s.cell.arm, "hz_source", None))
        s.bus.emit("alert", None, level="info", kind="operator", state=s.op.state,      # the first state: on_change
                   message=getattr(s.op, "reason", "") or "")                         # only fires on a change
        if opts.arm == "real":
            print("REMINDER: a software stop is not a physical emergency stop. Keep a hand on the power switch.")
        arm, op = s.cell.arm, s.op
        energy = measure_baseline(s)
        reset = getattr(arm, "reset_home", arm.home)
        status = "finished"
        done = 0
        camera_moved = camera_note_sent = False
        station = cfg.flow == "station"
        station_waiting = False                              # station empty: alert once, then look again quietly

        def limit_reached() -> bool:
            if s.world is not None and s.world.done and s.world.idx + 1 >= len(s.world.bricks):
                return True
            return opts.bricks > 0 and done >= opts.bricks

        def hold_stopped(why: str) -> None:
            _safe(arm.hold)
            op.set("stopped", why)
            s.bus.emit("alert", op.brick, level="warning", message=why)

        emit_startup(s)                                      # process start -> first arm action
        from .looptiming import REC
        REC.reset()                                          # this run's loop timing (core/looptiming.py)
        try:
            try:
                reset()                                      # every run starts with the reset procedure
            except (OperatorStop, ArmAbort) as e:
                hold_stopped(f"start reset interrupted: {e}")
            if opts.startup_only:
                op.set("stopped", "startup-only run: first action done")
                status = "startup_only"
            if op.state in ("running", "finishing") and opts.wait_start:
                pass                     # Start or Sort one arrived while the cell was being built: keep it
            elif op.state != "stopped":
                op.set("idle" if opts.wait_start else "running", "waiting for Start" if opts.wait_start else "auto start")
            while True:
                try:                                          # operator actions that move the arm
                    act, args = op.pending.get_nowait()
                except Exception:  # noqa: BLE001 - queue.Empty
                    act = None
                if act is not None:
                    try:
                        if act == "reset":
                            reset()
                        elif act == "reref":
                            if s.camcheck is None:
                                raise RuntimeError("camera check is off (camera_check.enabled: false)")
                            where = s.camcheck.recapture("operator re-reference")
                            camera_moved = False
                            s.bus.emit("alert", op.brick, level="info", kind="camera_ok",
                                       message="camera reference recaptured: " + ", ".join(where))
                        elif act == "analyze":
                            analyze_now(s, args.get("view"))
                        elif act == "instruction":
                            src = arm.policy.runtime.action_source
                            src.set_task(args["text"])
                            try:
                                arm.policy.run_until_presented(arm)
                            finally:                         # automatic picks go back to cell.yaml's task
                                src.set_task(getattr(arm.policy, "default_task", None))
                        op.set("idle", f"{act} done")
                    except (OperatorStop, ArmAbort) as e:
                        hold_stopped(f"{act} stopped: {e}")
                    except RuntimeError as e:
                        if act == "analyze":
                            op.set("idle", f"analyze failed: {e}")
                            s.bus.emit("alert", op.brick, level="warning", kind="analyze", message=f"analyze failed: {e}")
                            continue
                        if act != "reref":
                            raise
                        op.set("idle", f"re-reference failed: {e}")
                        s.bus.emit("alert", op.brick, level="error", kind="camera_check", message=str(e))
                    continue
                st = op.state
                if st == "stopping":
                    hold_stopped("operator stop")
                    continue
                if st in ("running", "finishing"):
                    if opts.bricks > 0 and done >= opts.bricks:
                        if not opts.interactive:
                            break
                        op.set("idle", f"brick limit reached ({done})")
                        continue
                    if s.camcheck is not None and not station_waiting:   # camera-moved check, arm home, views empty
                        s.apply_mock_camera_shift(done)
                        bad, unmeasured = camera_check(s, op.brick)
                        if bad:
                            streak.error()
                            camera_moved = True
                            from ..vision.camshift import KINDS
                            first = bad[0]
                            head = KINDS[first.kind][0]
                            op.set("idle", head)
                            s.bus.emit("alert", op.brick, level="error",
                                       kind="camera_moved" if first.kind == "moved" else f"scene_{first.kind}",
                                       message=f"{head}: " + "; ".join(f"{r.view}: {r.message}" for r in bad)
                                       + f". Fix: {first.fix.replace('<view>', first.view)}")
                            if not opts.interactive:
                                status = "stopped"
                                break
                            continue
                        if unmeasured and not camera_note_sent:
                            camera_note_sent = True
                            s.bus.emit("alert", op.brick, level="warning", kind="camera_check",
                                       message="; ".join(unmeasured))
                        if camera_moved:
                            camera_moved = False
                            s.bus.emit("alert", op.brick, level="info", kind="camera_ok",
                                       message="camera check passed")
                    nb = getattr(arm, "next_brick", None)
                    if nb:                                    # sim: the stand-in sets up the next brick first
                        nb()
                    if station:                               # the brick lies on the station, the arm is parked
                        if not station_waiting:
                            _safe(lambda: arm.park())         # out of the camera's view before it looks
                        empty = s.cell.station_empty(op.brick + 1 if not station_waiting else 0)
                        if empty:
                            if not station_waiting:
                                s.bus.emit("alert", op.brick, level="info", kind="station_empty", message=empty)
                                station_waiting = True
                            if not opts.interactive:
                                break
                            op.reason = "Station empty: waiting for a brick"
                            time.sleep(cfg.pick_station.empty_poll_s)   # stays running: Stop still works
                            continue
                        if station_waiting:
                            # the hand that puts the brick down triggers presence first: let it leave, then look
                            time.sleep(float(getattr(cfg.pick_station, "settle_s", 2.5)))
                            if s.cell.station_empty(0):
                                continue
                            station_waiting = False
                            s.bus.emit("alert", op.brick, level="info", kind="station_ok",
                                       message="brick on the station")
                    elif cfg.scenes.until_top_empty:
                        empty = s.cell.top_empty()
                        if empty:                             # several bricks: the auto cycle ends here
                            s.bus.emit("alert", op.brick, level="info", kind="top_empty", message=empty)
                            if not opts.interactive:
                                break
                            op.set("idle", "Top view empty, all bricks done")
                            continue
                    if limit_reached():
                        if not opts.interactive:
                            break
                        op.set("idle", f"brick limit reached ({done})")
                        continue
                    i = done
                    op.brick = i + 1
                    info = brick_info(i) if brick_info else {}
                    try:
                        energy.start()
                        rec = s.cell.sort_one(i + 1, scene=info.get("scenario") or opts.scenario)
                        rec.energy_j, rec.energy_net_j, rec.energy_noise_j = energy.stop()
                    except OperatorStop:
                        streak.error()
                        hold_stopped(f"operator stop during brick {i + 1}")
                        if not opts.interactive:
                            status = "stopped"
                            break
                        continue
                    if rec.verdict == "EMPTY":                # station emptied between the check and the look
                        continue
                    done += 1
                    if s.world is not None and s.inspect_mode == "mock":   # truth only means something for mock scores
                        rec.truth_defective = s.world.brick.defect_face is not None
                        rec.truth_face = s.world.brick.defect_face
                    if opts.scenario and not info.get("scenario"):
                        rec.scenario = opts.scenario
                    for k, v in info.items():
                        setattr(rec, k, v)
                    emit_brick_finished(s.bus, rec)
                    tel = arm.telemetry()
                    if tel is not None:
                        s.bus.emit("telemetry", rec.brick, **tel)
                    records.append(rec)
                    s.bus.emit("loop_health", rec.brick, level=level, streak=streak.n, **REC.summary())
                    if streak.brick(rec.verdict):
                        s.bus.emit("ladder_pass", rec.brick, level=level, bricks=streak.n, source=s.source,
                                   arm_mode=opts.arm)
                        if not opts.quiet:
                            print(f"ladder: level {level} passed ({streak.n} bricks in a row without error)")
                    if on_brick:
                        on_brick(rec)
                    if not opts.quiet:
                        print(f"brick {rec.brick:>3}: {rec.verdict:<9} looks={rec.looks_used} regrasps={rec.regrasps} "
                              f"score={'-' if rec.max_score is None else f'{rec.max_score:.2f}'} "
                              f"cycle={rec.cycle_s:.1f}s  {rec.reason}")
                    if rec.verdict == "LOST":                 # reported; the arm is home; the cycle goes on
                        s.bus.emit("alert", rec.brick, level="warning", kind="brick_lost",
                                   message=f"Brick lost: brick {rec.brick} dropped on the way to the inspection spot; "
                                           "it may lie on the table or the floor")
                    if rec.verdict == "ABORTED" and (cfg.scenes.stop_on_failed_pick or station):
                        missed = rec.reason.startswith("MISSED PICK")
                        msg = "MISSED PICK, operator needed" if missed else "Could not pick, operator needed"
                        s.bus.emit("alert", rec.brick, level="error", kind="missed_pick" if missed else "pick_failed",
                                   message=f"{msg}: brick {rec.brick}, {rec.regrasps + 1} attempts. Re-place the "
                                           "brick on the station, then press Start" if missed else
                                           f"{msg}: brick {rec.brick}, {rec.regrasps + 1} attempts")
                        op.set("idle", msg)
                        if not opts.interactive:
                            status = "stopped"
                            break
                        continue
                    if op.state == "finishing":             # say which button ended it and how to go on
                        op.set("idle", f"finished after brick {rec.brick}: " + (
                            "Sort one brick sorts one brick only; press Start to keep sorting"
                            if op.reason == "sort one brick" else "Finish after brick; press Start to go on"))
                        if not opts.interactive:
                            status = "stopped"
                            break
                    if s.cell.stop_requested:
                        status = "stopped"
                        break
                    continue
                if not opts.interactive and st in ("idle", "stopped"):
                    status = "stopped" if st == "stopped" and status != "startup_only" else status
                    break
                time.sleep(0.02)
        except KeyboardInterrupt:
            status = "interrupted"
            print("\nInterrupted: holding the arm at its measured pose.")
            _safe(arm.hold)
        except Exception as e:
            status = "error"
            s.bus.emit("alert", None, level="error", message=f"{type(e).__name__}: {e}")
            _safe(arm.hold)
            s.bus.emit("loop_timing", None, **REC.summary())
            s.bus.emit("run_finished", None, status=status, bricks=len(records))
            raise
        if status == "finished":
            try:
                reset()                                      # ... and ends with it (not after errors/stops: hold)
            except Exception as e:  # noqa: BLE001
                status = "error"
                s.bus.emit("alert", None, level="error", message=f"reset home failed: {e}")
                _safe(arm.hold)
        s.bus.emit("loop_timing", None, **REC.summary())
        s.bus.emit("run_finished", None, status=status, bricks=len(records))
        if not opts.quiet:
            print(summarize(records, source=s.source))
            print(f"run {s.run_id} -> {opts.db or cfg.logging.db}")
    return records


def process_start_wall() -> Optional[float]:
    """Wall time this process started (Linux /proc), so startup includes interpreter and imports."""
    try:
        import os
        ticks = int(open(f"/proc/{os.getpid()}/stat").read().rsplit(")", 1)[1].split()[19])
        uptime = float(open("/proc/uptime").read().split()[0])
        return time.time() - (uptime - ticks / os.sysconf("SC_CLK_TCK"))
    except (OSError, ValueError, IndexError):
        return None


def analyze_now(s: "Session", view: Optional[str] = None) -> dict:
    """Score what one view's camera sees at this moment, without moving the arm (control command "analyze").
    Default: the inspection camera (the first held view). Emits "analysis" and a frame; nothing is sorted."""
    cell = s.cell
    if view is None:
        v, insp = cell.side_view, cell.side
    else:
        found = [(v, i) for v, i in cell.top + cell.held if v.name == view]
        if not found:
            raise RuntimeError(f"no active view {view!r} (have: {', '.join(v.name for v, _ in cell.top + cell.held)})")
        v, insp = found[0]
    res = insp.inspect()
    T, m = s.cfg.decision.threshold, s.cfg.decision.uncertain_margin
    if not res.present:
        says = "no brick in view"
    elif res.score is None:
        says = res.unusable_why or "look not usable"
    elif res.score >= T + m:
        says = f"looks defective ({res.score:.3f} >= {T + m:.3f})"
    elif res.score <= T - m:
        says = f"looks clean ({res.score:.3f} <= {T - m:.3f})"
    else:
        says = f"unsure ({res.score:.3f} inside {T - m:.3f}-{T + m:.3f})"
    out = {"view": v.name, "present": bool(res.present), "score": res.score, "threshold": T, "margin": m,
           "latency_ms": round(res.latency_ms, 2), "device": v.device, "says": says, "sorted": False}
    s.bus.emit("analysis", None, **out)
    if cell.frames is not None:
        cell.frames.submit(v.name, 0, 0, None, res)
    return out


def emit_startup(s: Session) -> None:
    import os
    t0, now = process_start_wall(), time.time()
    compile_s = {}
    for v, insp in getattr(s.cell, "top", []) + list(getattr(s.cell, "held", [])):
        m = getattr(insp, "model", None)
        if m is not None and hasattr(m, "compile_s"):
            compile_s[v.name] = {"compile_s": round(m.compile_s, 4), "first_ms": round(getattr(insp, "first_ms", 0.0), 2),
                                 "device": v.device}
    s.bus.emit("startup", None, seconds=None if t0 is None else round(now - t0, 3), process_start_wall=t0,
               first_action_wall=now, models=compile_s, policy=getattr(getattr(s.arm, "policy", None), "policy_name", None),
               policy_load_s=getattr(getattr(s.arm, "policy", None), "load_s", None),
               ov_cache=os.environ.get("SECONDLOOK_OV_CACHE") or ".ov_cache",
               cache_state=os.environ.get("SECONDLOOK_CACHE_STATE", "unknown"),
               arm=s.opts.arm, inspect=s.inspect_mode)


def measure_baseline(s: Session) -> Any:
    """Idle package power before the run (arm still, nothing inspected), for per-brick net energy."""
    from .energy import BrickEnergy, EnergyMeter
    ec = s.cfg.energy
    meter = EnergyMeter(ec.zone)
    why = ""
    if not ec.enabled:
        why = "energy.enabled is false"
    elif s.opts.startup_only:
        why = "startup-only run (no bricks)"
    elif isinstance(s.clock, SimClock):
        why = "simulated time (mock run without real-time moves)"
    elif not meter.readable:
        why = meter.why
    base, sd = None, None
    if not why:
        s.bus.emit("alert", None, level="info", kind="energy",
                   message=f"measuring the idle power baseline ({ec.baseline_s:g} s) before the first brick")
        base, sd = meter.baseline(ec.baseline_s)
        if base is None:
            why = "the RAPL counter did not advance during the baseline"
    s.bus.emit("energy_baseline", None, baseline_w=None if base is None else round(base, 3),
               window_s=ec.baseline_s if base is not None else 0.0, measured=base is not None,
               baseline_sd_w=None if sd is None else round(sd, 3),
               why=why, zone=str(meter.zone) if meter.zone else None)
    return BrickEnergy(meter, base, why, sd)


def camera_check(s: Session, brick: int) -> tuple[list, list[str]]:
    """Run the scene check; returns (results with a problem, not-measured messages) and logs each result."""
    bad, unmeasured = [], []
    for r in s.camcheck.check():
        s.bus.emit("camera_check", brick or None, **r.to_dict())
        if r.problem:
            bad.append(r)
        elif not r.measurable:
            unmeasured.append(r.message)
    return bad, unmeasured


def _safe(fn: Callable[[], Any]) -> None:
    try:
        fn()
    except Exception:  # noqa: BLE001
        log.exception("hold failed")


def summarize(records: list[BrickRecord], source: str = "mock") -> str:
    n = len(records)
    done = [r for r in records if r.verdict not in ("ABORTED", "LOST")]
    cyc = sorted(r.cycle_s for r in done)
    lines = [f"\n=== {n} bricks | {len(done)} sorted | {n - len(done)} aborted ==="
             + ("   [MOCK DATA]" if source == "mock" else "")]
    if cyc:
        lines.append(f"cycle time  median {cyc[len(cyc) // 2]:.1f} s   max {cyc[-1]:.1f} s   "
                     f"throughput {3600 / (sum(cyc) / len(cyc)):.0f} bricks/h")
    lines.append(f"looks/brick {sum(r.looks_used for r in done) / max(len(done), 1):.2f}   "
                 f"re-grasps {sum(r.regrasps for r in records)}   "
                 f"inference {sum(r.infer_ms_total for r in done) / max(len(done), 1):.1f} ms/brick")
    known = [r for r in done if r.truth_defective is not None]
    if known:
        from .bins import flagged, outcomes
        o = outcomes(known)
        ok = sum(flagged(r.verdict) == bool(r.truth_defective) for r in known)
        e, fr, rv = o["escaped"], o["false_reject"], o["review"]
        lines.append(f"accuracy {ok / len(known):.0%}   defects caught {o['caught'].k}/{o['defective']}   "
                     f"escaped defects {e.k}   false rejects {fr.k}"
                     + (f"   to review {rv.k}" if any(r.verdict == "REVIEW" for r in known) else ""))
        lines.append(f"defects to the good bin {_ci(e)}   good to defective {_ci(fr)}   to review {_ci(rv)}")
        faces = sorted({r.truth_face for r in known if r.truth_face})
        if faces:
            parts = []
            for f in faces:
                on_f = [r for r in known if r.truth_face == f]
                parts.append(f"{f} {sum(r.verdict in ('DEFECTIVE', 'REVIEW') for r in on_f)}/{len(on_f)}")
            lines.append("caught by face: " + "   ".join(parts))
    return "\n".join(lines)


def _ci(r) -> str:
    return f"{r.k}/{r.n} ({r.p:.0%}, 95% CI {r.lo:.0%}-{r.hi:.0%})" if r.n else "not measured"


def caught(records: list[BrickRecord]) -> tuple[int, int]:
    """Defects kept out of the good bin (DEFECTIVE or REVIEW), of all defective bricks."""
    done = [r for r in records if r.verdict not in ("ABORTED", "LOST") and r.truth_defective is not None]
    tp = sum(r.verdict in ("DEFECTIVE", "REVIEW") and bool(r.truth_defective) for r in done)
    fn = sum(r.verdict == "GOOD" and bool(r.truth_defective) for r in done)
    return tp, tp + fn
