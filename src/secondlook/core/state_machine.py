"""Inspection-and-sorting cell: state machine with a closed re-inspection loop.

    TOP LOOK -> PICK/PRESENT -> GRASP CHECK -> SIDE LOOK -> DECIDE --GOOD/DEFECTIVE--> PLACE -> HOME
                                     ^                         |
                                     |---------ROTATE----------|   (roll the wrist, look at another face)
                                     |---------REGRASP---------|   (no brick: pick again, at most N times)

flow: station (the brick is inspected lying on the pick station, never while it dangles in the gripper):

    PARK -> LOOK 1 (front) -> DECIDE --unsure, looks left--> PICK -> TURN (roll, set down) -> PARK -> LOOK 2 (side)
                                |                                                                    |
                                +------------- final <---------------- DECIDE over both looks <------+
            final -> PICK (missed grasp: open, above_pick, retry once; then MISSED PICK) -> bin -> PARK

Every brick produces one BrickRecord with every look, score, stage timing and
the reason sentence, and the matching events on the EventBus.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Optional

from ..arm.base import Arm
from ..vision.base import InspectionResult, Inspector
from .clock import Clock
from .config import TOP_BLOCKED, DecisionSettings, ViewConfig
from .decision import Decision, DecisionConfig, Look, Verdict, decide
from .events import EventBus

log = logging.getLogger(__name__)


@dataclass
class LookRecord:
    index: int                      # 1-based within the brick (all views)
    view: str
    face: Optional[str]
    present: bool
    score: Optional[float]
    latency_ms: float
    total_ms: float
    presence_stat: Optional[float] = None
    threshold: Optional[float] = None
    crop_path: Optional[str] = None
    heatmap_path: Optional[str] = None
    grasp: int = 0                  # grasp attempt the look belongs to (0 = before the pick)
    raw_score: Optional[float] = None
    skipped: Optional[str] = None   # the look could not be used (why); it is not given to decide()


@dataclass
class BrickRecord:
    brick: int
    verdict: str                    # GOOD | DEFECTIVE | ABORTED
    reason: str
    looks_used: int
    regrasps: int
    max_score: Optional[float]
    cycle_s: float
    infer_ms_total: float
    looks: list[LookRecord] = field(default_factory=list)
    stages: list[tuple[str, float]] = field(default_factory=list)
    truth_defective: Optional[bool] = None
    truth_face: Optional[str] = None
    brick_id: Optional[str] = None
    position_cell: Optional[str] = None
    seen_position: Optional[bool] = None
    scenario: Optional[str] = None            # trial plan scenario (plain, container, multi, ...)
    scene_note: Optional[str] = None          # trial plan: what exactly was on the table
    faces_required: Optional[int] = None      # faces this brick needed clean (fewer when a look was skipped)
    top_skipped: Optional[str] = None         # why the top look was not used
    one_look_verdict: Optional[str] = None   # what a single side look would have decided (same brick)
    face_scores: dict = field(default_factory=dict)   # {face: {median, n, scores}} used by the verdict
    relooks: int = 0                         # extra looks of an already-seen face
    energy_j: Optional[float] = None         # package energy over the cycle (None: not measured)
    energy_net_j: Optional[float] = None     # minus the idle baseline power x cycle time (raw: may be < 0)
    energy_noise_j: Optional[float] = None   # idle noise over the cycle: a net below it reads "below idle noise"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MediaSink = Callable[[str, int, int, InspectionResult], tuple[Optional[str], Optional[str]]]


class Cell:
    """Drives one Arm through the cycle and turns looks into verdicts.

    views: (ViewConfig, Inspector) pairs. Views with when=before_pick look at
    the brick on the table before the pick; views with when=held look at the
    brick at the inspect pose (the first held view is the side view).
    """

    def __init__(self, arm: Arm, views: list[tuple[ViewConfig, Inspector]], settings: DecisionSettings,
                 clock: Clock, bus: Optional[EventBus] = None, media: Optional[MediaSink] = None,
                 frames: Any = None, foreign_score: Optional[float] = None, flow: str = "direct",
                 bins: int = 2, grasp_retries: int = 1) -> None:
        self.arm, self.settings, self.clock = arm, settings, clock
        self.bins = bins                         # 3: unsure and unknown items go to REVIEW (core/bins.py)
        self.foreign_score = foreign_score       # reject at/above this: reported "not a known good brick"
        self.flow = flow                         # direct | staged (see CellConfig.flow)
        self.cfg = DecisionConfig(settings.threshold, settings.uncertain_margin, settings.max_looks,
                                  settings.require_faces, settings.max_relooks_per_face, settings.rule)
        self.top = [(v, i) for v, i in views if v.when == "before_pick"]
        held = [(v, i) for v, i in views if v.when == "held"]
        self.station = None                  # flow station: the (view, inspector) that looks at the station
        self.grasp_retries = grasp_retries
        self._first: Optional[InspectionResult] = None   # station look taken by the empty check, reused as look 1
        if flow == "station":
            if len(self.top) != 1:
                raise ValueError("flow: station needs exactly one before_pick view (the station view)")
            self.station = self.top[0]
            self.top = []
            self.side_view, self.side = self.station
            self.held = []
        else:
            if not held:
                raise ValueError("Cell needs at least one view with when: held")
            self.side_view, self.side = held[0]
            self.held = held                 # held[1:]: extra held views (e.g. bottom), each at its own waypoint
        self.bus = bus or EventBus("no-run")
        self.media = media
        self.frames = frames                 # FramePublisher (dashboard images), optional
        self.stop_requested = False

    # ------------------------------------------------------------------ helpers
    def _stage(self, brick: int, name: str, fn: Callable[[], Any], stages: list) -> Any:
        self.bus.emit("stage_started", brick, stage=name)
        t = self.clock.now()
        try:
            return fn()
        finally:
            dt = self.clock.now() - t
            stages.append((name, dt))
            self.bus.emit("stage_finished", brick, stage=name, duration_s=dt)

    def _look(self, brick: int, view: ViewConfig, insp: Inspector, index: int, face: Optional[str],
              grasp: int, stages: list, res: Optional[InspectionResult] = None) -> LookRecord:
        if res is None:
            res = self._stage(brick, f"look_{view.name}", insp.inspect, stages)
        else:                                  # taken already (station empty check): logged as this look
            self.bus.emit("stage_started", brick, stage=f"look_{view.name}")
            stages.append((f"look_{view.name}", res.total_ms / 1000.0))
            self.bus.emit("stage_finished", brick, stage=f"look_{view.name}", duration_s=res.total_ms / 1000.0)
        crop_path = heat_path = None
        if self.media is not None and res.crop is not None:
            crop_path, heat_path = self.media(view.name, brick, index, res)
        rec = LookRecord(index, view.name, res.face or face, res.present, res.score, res.latency_ms,
                         res.total_ms, res.presence_stat, res.threshold, crop_path, heat_path, grasp, res.raw_score,
                         None if res.usable else (res.unusable_why or "look not usable"))
        self.bus.emit("look", brick, **asdict(rec))
        if self.frames is not None:
            self.frames.submit(view.name, brick, index, rec.face, res)
        return rec

    def _decide(self, brick: int, looks: list[LookRecord], cfg: Optional[DecisionConfig] = None) -> Decision:
        cfg = cfg or self.cfg
        d = decide([Look(lk.present, lk.score, lk.latency_ms, lk.face) for lk in looks], cfg)
        self.bus.emit("verdict", brick, verdict=d.verdict.value, reason=d.reason, max_score=d.max_score,
                      looks_used=d.looks_used, final=d.verdict in (Verdict.GOOD, Verdict.DEFECTIVE),
                      face_scores=d.details.get("face_scores"), target_face=d.details.get("face"),
                      faces_required=cfg.require_faces)
        return d

    def _skip(self, brick: int, view: ViewConfig, index: int, why: str) -> LookRecord:
        rec = LookRecord(index, view.name, (view.faces or [None])[0], True, None, 0.0, 0.0, skipped=why)
        self.bus.emit("look", brick, **asdict(rec))
        return rec

    def station_empty(self, brick: int = 0) -> Optional[str]:
        """flow station, arm parked: is the station empty? The look is kept and used as the brick's first look
        (no second capture). Empty means the model's presence check (difference against the median empty-station
        image from the `empty` captures) found nothing; without empty captures it always finds a brick."""
        view, insp = self.station
        check = getattr(insp, "table_present", None)      # mock: presence without drawing a score
        if check is not None and not getattr(insp, "station", False):
            present = check()
        else:
            res = insp.inspect()
            present = res.present
            self._first = res if present else None
            if not present and self.frames is not None:      # the dashboard shows the empty station
                self.frames.submit(view.name, brick, 0, None, res)
        return None if present else "Station empty: put a brick on the pick station"

    def top_empty(self) -> Optional[str]:
        """Before a brick: does the top view show nothing on the table? Returns the message, or None.
        Staged flow: the top view watches the staging mark, which is empty before every brick: no check."""
        if self.station is not None:
            return self.station_empty()
        if not self.top or self.flow == "staged":
            return None
        view, insp = self.top[0]
        check = getattr(insp, "table_present", None)      # cheap presence-only check where the inspector has one
        present = check() if check is not None else insp.inspect().present
        return None if present else f"Top view empty: nothing left on the table ({view.name} view)"

    # ------------------------------------------------------------------ one brick
    def _relook(self, brick: int, stages: list) -> None:
        fn = getattr(self.arm, "relook", None)
        if fn is not None:                     # small wrist wiggle: a fresh view of the same face
            self._stage(brick, "relook", lambda: fn(self.settings.relook_wiggle_deg), stages)

    def sort_one(self, brick_no: int, scene: Optional[str] = None) -> BrickRecord:
        """scene: the trial plan's scenario for this brick, if known (container: the top look is skipped)."""
        if self.station is not None:
            return self._sort_station(brick_no)
        t0 = self.clock.now()
        stages: list[tuple[str, float]] = []
        regrasps = relooks = 0
        looks: list[LookRecord] = []
        all_looks: list[LookRecord] = []
        d: Optional[Decision] = None
        cfg = self.cfg
        skipped: list[str] = []
        staged = self.flow == "staged"
        pick = self.arm.present_from_mark if staged else self.arm.present
        if staged:                               # 0. brick to the staging mark: every later look in the trained pose
            self._stage(brick_no, "stage", self.arm.stage, stages)

        # 1. Top look: free, while the arm is home and the brick lies on the table. The studs can only
        #    be seen now, so an unsure studs face is re-looked here, before the pick. A top look that cannot
        #    be used (brick in a container) is skipped: the verdict then comes from the held looks alone,
        #    and this brick needs that many fewer faces clean.
        for view, insp in self.top:
            while True:
                if scene in TOP_BLOCKED:
                    rec = self._skip(brick_no, view, len(all_looks) + 1, f"trial plan: {scene}, top view blocked")
                else:
                    rec = self._look(brick_no, view, insp, len(all_looks) + 1, "studs", 0, stages)
                all_looks.append(rec)
                if rec.skipped:
                    skipped.append(f"{view.name}: {rec.skipped}")
                    held_faces = {f for v, _ in self.held for f in v.faces}
                    lost = [f for f in view.faces if f not in held_faces]
                    cfg = replace(cfg, require_faces=max(1, cfg.require_faces - len(lost)))
                    break
                looks.append(rec)
                d = self._decide(brick_no, looks, cfg)
                if d.verdict is Verdict.RELOOK and d.details.get("face") == "studs":
                    relooks += 1
                    continue
                break
        top_looks = len(looks)

        # 2. Pick and present.
        self._stage(brick_no, "pick", pick, stages)
        face_idx = 0                             # which of the side view's faces is toward the camera
        at = 0                                   # which held view the brick is presented to (0 = side)
        visited = {0}
        new_face = True                          # False after a RELOOK (same face again)
        held_ok = False                          # the gripper confirmed it closed on a brick (this grasp)
        one_look: Optional[str] = None
        if d is not None and d.verdict is Verdict.DEFECTIVE:
            pass                                   # studs already failed: pick and reject, no side look
        else:
            while True:
                # 3. Grasp check (gripper closed too far = nothing in the jaws).
                grasp = self._stage(brick_no, "grasp_check", self.arm.grasp_check, stages)
                if grasp == "ok":
                    held_ok = True
                if grasp == "empty":
                    rec = LookRecord(len(all_looks) + 1, "grasp", None, False, None, 0.0, 0.0, grasp=regrasps + 1)
                    self.bus.emit("look", brick_no, **asdict(rec))
                    all_looks.append(rec)
                    d = Decision(Verdict.REGRASP, "gripper closed on nothing (empty grasp)",
                                 looks_used=len(looks))
                    self.bus.emit("verdict", brick_no, verdict=d.verdict.value, reason=d.reason,
                                  max_score=None, looks_used=d.looks_used, final=False)
                else:
                    # 4. Side look at the face toward the camera (or the extra held view's face).
                    hv, hi = self.held[at]
                    faces = hv.faces
                    face = faces[face_idx % len(faces)] if at == 0 else faces[0]
                    rec = self._look(brick_no, hv, hi, len(all_looks) + 1, face, regrasps + 1, stages)
                    looks.append(rec)
                    all_looks.append(rec)
                    # 5. Decide.
                    if not rec.present and held_ok:
                        # the gripper had the brick, the inspection spot has none: dropped on the way
                        self._stage(brick_no, "home", self.arm.home, stages)
                        self.bus.emit("verdict", brick_no, verdict="LOST", reason="Brick lost", max_score=None,
                                      looks_used=len(looks), final=True)
                        return BrickRecord(brick_no, "LOST",
                                           "Brick lost: the gripper closed on it, the inspection spot shows none",
                                           len(looks), regrasps, None, self.clock.now() - t0, _infer(all_looks),
                                           all_looks, stages, relooks=relooks, faces_required=cfg.require_faces,
                                           top_skipped="; ".join(skipped) or None)
                    d = self._decide(brick_no, looks, cfg)
                    if one_look is None and rec.present and rec.score is not None:
                        one_look = self._one_look_verdict(rec)
                log.info("brick %d | look %d | %s: %s", brick_no, len(looks), d.verdict.value, d.reason)

                if d.verdict is Verdict.RELOOK:
                    relooks += 1
                    self._relook(brick_no, stages)
                    continue
                if d.verdict is Verdict.ROTATE:
                    nxt = self._next_held(at, visited, face_idx, d.details.get("face"))
                    if nxt is not None:              # side faces done: present the brick to the next held view
                        at = nxt
                        visited.add(nxt)
                        name = self.held[nxt][0].name
                        self._stage(brick_no, f"present_{name}", lambda: self.arm.present_view(name), stages)
                        continue
                    self._stage(brick_no, "rotate", lambda: self.arm.rotate_wrist(self.settings.roll_deg), stages)
                    face_idx += 1
                    continue
                if d.verdict is Verdict.REGRASP:
                    if regrasps >= self.settings.max_regrasps:
                        self._stage(brick_no, "home", self.arm.home, stages)
                        rec_ab = BrickRecord(brick_no, "ABORTED",
                                             f"Could not pick, operator needed ({regrasps + 1} attempts)",
                                             len(looks), regrasps, None, self.clock.now() - t0, _infer(all_looks),
                                             all_looks, stages, relooks=relooks, faces_required=cfg.require_faces,
                                             top_skipped="; ".join(skipped) or None)
                        return rec_ab
                    regrasps += 1
                    held_ok = False
                    looks = looks[:top_looks]          # new grasp: keep the top look(s), redo side looks
                    face_idx, at, visited = 0, 0, {0}
                    self._stage(brick_no, "regrasp", pick, stages)
                    continue
                break

        # 6. Place and return home.
        assert d is not None
        from .bins import BOWL, final_bin
        verdict, reason = final_bin(d.verdict.value, d.max_score, d.reason, self.bins, self.cfg.threshold,
                                    self.cfg.uncertain_margin, self.foreign_score)
        self._stage(brick_no, "place", lambda: self.arm.place(BOWL[verdict]), stages)
        self._stage(brick_no, "home", self.arm.home, stages)
        rec_b = BrickRecord(brick_no, verdict, reason, d.looks_used, regrasps, d.max_score,
                            self.clock.now() - t0, _infer(all_looks), all_looks, stages,
                            one_look_verdict=one_look, face_scores=d.details.get("face_scores") or {},
                            relooks=relooks, faces_required=cfg.require_faces,
                            top_skipped="; ".join(skipped) or None)
        return rec_b

    # ------------------------------------------------------------------ flow: station
    def _station_grasp(self, brick: int, stages: list, attempts: list) -> bool:
        """Pick from the station; a missed grasp opens, goes back to above_pick and tries again
        (pick_station.grasp_retries times). True when the gripper holds the brick (or cannot tell)."""
        for k in range(1 + self.grasp_retries):
            attempts[0] += 1
            self._stage(brick, "pick", self.arm.station_pick, stages)
            g = self._stage(brick, "grasp_check", self.arm.grasp_check, stages)
            if g != "empty":                   # ok, or unknown (on_brick / on_nothing not calibrated)
                return True
            rec = LookRecord(0, "grasp", None, False, None, 0.0, 0.0, grasp=attempts[0])
            self.bus.emit("look", brick, **asdict(rec))
            self._stage(brick, "release_retry", self.arm.station_release, stages)
            self.bus.emit("alert", brick, level="warning", kind="grasp_missed",
                          message=f"grasp {attempts[0]} missed (gripper closed on nothing)"
                                  + ("; retrying" if k < self.grasp_retries else ""))
        return False

    def _sort_station(self, brick_no: int) -> BrickRecord:
        from .bins import BOWL, final_bin, is_unsure
        t0 = self.clock.now()
        stages: list[tuple[str, float]] = []
        looks: list[LookRecord] = []
        attempts = [0]
        view, insp = self.station
        faces = view.faces
        cfg = self.cfg
        first, self._first = self._first, None

        def record(verdict: str, reason: str, d: Optional[Decision] = None) -> BrickRecord:
            return BrickRecord(brick_no, verdict, reason, len(looks), max(0, attempts[0] - 1),
                               d.max_score if d else None, self.clock.now() - t0, _infer(looks), looks, stages,
                               one_look_verdict=one_look, face_scores=(d.details.get("face_scores") or {}) if d else {},
                               relooks=0, faces_required=cfg.require_faces)

        one_look: Optional[str] = None
        if first is None:                       # nothing taken yet (sort one, or after a missed pick): park first
            self._stage(brick_no, "park", self.arm.park, stages)
        rec = self._look(brick_no, view, insp, 1, faces[0], 0, stages, res=first)
        looks.append(rec)
        if not rec.present:
            self.bus.emit("verdict", brick_no, verdict="EMPTY", reason="station empty", max_score=None,
                          looks_used=0, final=True)
            return record("EMPTY", "Station empty: nothing to pick")
        d = self._decide(brick_no, looks, cfg)
        if rec.score is not None:
            one_look = self._one_look_verdict(rec)
        # Second look: unsure after the first, looks left -> pick, turn on the station, park, look again.
        while (d.verdict in (Verdict.ROTATE, Verdict.RELOOK)
               or (d.verdict is Verdict.DEFECTIVE and is_unsure(d.max_score, cfg.threshold, cfg.uncertain_margin))) \
                and len(looks) < cfg.max_looks:
            if not self._station_grasp(brick_no, stages, attempts):
                self._stage(brick_no, "park", self.arm.park, stages)
                return record("ABORTED", f"MISSED PICK: the gripper closed on nothing {attempts[0]} times "
                                         "(before the turn); operator needed", d)
            self._stage(brick_no, "turn", lambda: self.arm.station_turn(self.settings.roll_deg), stages)
            self._stage(brick_no, "park", self.arm.park, stages)
            k = len(looks)
            rec = self._look(brick_no, view, insp, k + 1, faces[k % len(faces)], attempts[0], stages)
            looks.append(rec)
            if not rec.present:
                self.bus.emit("verdict", brick_no, verdict="LOST", reason="Brick lost", max_score=None,
                              looks_used=len(looks), final=True)
                return record("LOST", "Brick lost: not on the station after the turn (it may lie next to it)", d)
            d = self._decide(brick_no, looks, cfg)
        log.info("brick %d | %d look(s) | %s: %s", brick_no, len(looks), d.verdict.value, d.reason)
        verdict, reason = final_bin(d.verdict.value, d.max_score, d.reason, self.bins, self.cfg.threshold,
                                    self.cfg.uncertain_margin, self.foreign_score)
        tasks = cfg_pick_tasks(self.arm)
        if tasks:                              # task-conditioned policy: pick AND place, the verdict is the task
            bowl = BOWL[verdict]
            task = tasks.get(self.arm.cfg.bowls.get(bowl, bowl)) or tasks.get(bowl)
            if not task:
                raise RuntimeError(f"pick.policy_tasks has no task for bowl {bowl!r}")
            self.bus.emit("alert", brick_no, level="info", kind="policy_task",
                          message=f"{verdict} -> policy task: {task}")
            ok = self._stage(brick_no, "policy_sort", lambda: self.arm.policy_sort(task), stages)
            self._stage(brick_no, "park", self.arm.park, stages)
            if ok is False:
                return record("ABORTED", f"policy did not finish '{task}' in time; operator needed "
                                         f"(the brick was {verdict})", d)
            return record(verdict, reason, d)
        if not self._station_grasp(brick_no, stages, attempts):
            self._stage(brick_no, "park", self.arm.park, stages)
            return record("ABORTED", f"MISSED PICK: the gripper closed on nothing {attempts[0]} times; "
                                     f"operator needed (the brick was {verdict})", d)
        self._stage(brick_no, "lift", self.arm.station_lift, stages)
        self._stage(brick_no, "place", lambda: self.arm.place(BOWL[verdict]), stages)
        self._stage(brick_no, "park", self.arm.park, stages)
        return record(verdict, reason, d)

    def _next_held(self, at: int, visited: set, face_idx: int, target: Optional[str]) -> Optional[int]:
        """Index of the extra held view to present to next, or None to roll the wrist as usual.
        Only after every side face has been looked at; a target face picks the view that sees it."""
        if len(self.held) == 1 or at != 0 or face_idx + 1 < len(self.side_view.faces):
            return None
        for k in range(1, len(self.held)):
            v = self.held[k][0]
            if k not in visited and (target is None or target in v.faces):
                return k
        return None

    def _one_look_verdict(self, rec: LookRecord) -> str:
        """Verdict of a one-look system on this brick's first side look (unsure -> reject)."""
        d = decide([Look(True, rec.score, face=rec.face)],
                   DecisionConfig(self.cfg.threshold, self.cfg.uncertain_margin, 1, 1, 0, self.cfg.rule))
        return d.verdict.value


def _infer(looks: list[LookRecord]) -> float:
    return sum(lk.latency_ms for lk in looks)


def emit_brick_finished(bus: EventBus, rec: BrickRecord) -> None:
    """Called by the run loop after it has filled in ground truth (when known)."""
    bus.emit("brick_finished", rec.brick, **rec.to_dict())


def cfg_pick_tasks(arm) -> Optional[dict]:
    """pick.policy_tasks when the arm runs a task-conditioned pick-and-place policy, else None."""
    if getattr(arm, "pick_mode", None) != "policy" or getattr(arm, "policy", None) is None:
        return None
    if not hasattr(arm.policy, "run_sort"):
        return None
    return getattr(arm.cfg.pick, "policy_tasks", None) or None
