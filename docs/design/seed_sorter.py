"""Inspection-and-sorting cell: state machine with a closed re-inspection loop.

    HOME -> PRESENT -> INSPECT -> DECIDE --GOOD/DEFECTIVE--> PLACE -> HOME
                          ^          |
                          |-ROTATE---|   (turn wrist, inspect another face)
                          |-REGRASP--|   (brick missing: pick again)

Every cycle is logged with its timing, so you get END-TO-END seconds per brick,
not just model latency (the number Junction's 2nd-place team did not measure).

Run without hardware:
    python sorter.py --mock --bricks 20
    python sorter.py --mock --bricks 20 --require-faces 2                       # side: front + back
    python sorter.py --mock --bricks 20 --top-camera --require-faces 3          # studs + front + back
    python sorter.py --mock --bricks 20 --max-looks 1                           # one look, for comparison

With a real anomaly model and camera (arm still mocked):
    python sorter.py --inspector openvino --model models/patchcore/model.xml --device NPU --camera 2

On site: implement the Arm protocol (Plan B waypoints or ACT policy stages) and pass it in.
"""
from __future__ import annotations

import argparse
import csv
import logging
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Protocol

from decision import Decision, DecisionConfig, Look, Verdict, decide

log = logging.getLogger("sorter")


# ----------------------------------------------------------------------------- clocks
class Clock(Protocol):
    def now(self) -> float: ...
    def spend(self, seconds: float) -> None: ...


class WallClock:
    """Real hardware: time passes by itself while the arm moves."""
    def now(self) -> float:
        return time.perf_counter()

    def spend(self, seconds: float) -> None:  # real arm already took the time
        pass


class SimClock:
    """Mock mode: arm motions advance a simulated clock instead of sleeping."""
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def spend(self, seconds: float) -> None:
        self.t += seconds


# ----------------------------------------------------------------------------- interfaces
class Arm(Protocol):
    def home(self) -> None: ...
    def present(self) -> None: ...            # pick next brick, hold it at the inspection spot
    def rotate_wrist(self, degrees: float) -> None: ...
    def place(self, defective: bool) -> None: ...  # drop into the bad or good bin


class Inspector(Protocol):
    def inspect(self) -> Look: ...


# ----------------------------------------------------------------------------- mock world
# A brick held in a parallel gripper (picked from above), seen by a side camera
# perpendicular to the wrist-roll axis:
#   - rolling in 90 degree steps cycles front -> jaw -> back -> jaw
#   - the two jaw faces are covered by the jaws, so a defect there is never visible
#   - the studs face the gripper palm, the bottom points along the roll axis
# A top camera sees only the studs, and only while the brick lies on the table.
FACES = ("studs", "front", "back", "jawL", "jawR", "bottom")
ROLL_RING = ("front", "jawL", "back", "jawR")      # faces around the roll axis, 90 degrees apart


@dataclass
class MockBrick:
    defect_face: str | None      # one of FACES, or None for a good brick
    subtle: bool                 # subtle defects score near the threshold


class MockWorld:
    """Bricks with a defect on ONE face only, spread uniformly over all six faces."""

    def __init__(self, n: int, defect_rate: float, subtle_rate: float, pick_fail_rate: float,
                 seed: int) -> None:
        self.rng = random.Random(seed)
        self.bricks = [MockBrick(self.rng.choice(FACES) if self.rng.random() < defect_rate else None,
                                 self.rng.random() < subtle_rate) for _ in range(n)]
        self.pick_fail_rate = pick_fail_rate
        self.idx = -1
        self.roll = 0                # index into ROLL_RING facing the side camera
        self.holding = False
        self.done = True             # current brick finished (placed), so the next pick is a new brick

    @property
    def brick(self) -> MockBrick:
        return self.bricks[self.idx]

    @property
    def upcoming(self) -> MockBrick:
        """The brick on the table that the next pick will take (for the top camera)."""
        return self.bricks[self.idx + 1] if self.done else self.bricks[self.idx]

    @property
    def side_face(self) -> str:
        return ROLL_RING[self.roll]


class MockArm:
    """Durations roughly match an SO-101 doing slow, safe moves."""
    T = {"home": 1.5, "present": 4.0, "rotate": 1.2, "place": 3.0}

    def __init__(self, world: MockWorld, clock: Clock) -> None:
        self.w, self.clock = world, clock

    def home(self) -> None:
        self.clock.spend(self.T["home"])

    def present(self) -> None:
        if self.w.done:                  # a re-grasp keeps the same brick
            self.w.idx += 1
            self.w.done = False
        self.w.roll = 0
        self.w.holding = self.w.rng.random() >= self.w.pick_fail_rate
        self.clock.spend(self.T["present"])

    def rotate_wrist(self, degrees: float) -> None:
        self.w.roll = (self.w.roll + round(degrees / 90)) % 4
        self.clock.spend(self.T["rotate"])

    def place(self, defective: bool) -> None:
        self.w.holding = False
        self.w.done = True
        self.clock.spend(self.T["place"])


class MockInspector:
    """view='side': the held brick's face toward the side camera.
    view='top': the studs of the brick still lying on the table."""

    def __init__(self, world: MockWorld, view: str = "side", latency_ms: float = 6.0) -> None:
        self.w, self.view, self.latency_ms = world, view, latency_ms

    def _score(self, brick: MockBrick, visible_face: str) -> float:
        rng = self.w.rng
        if brick.defect_face == visible_face:
            score = rng.gauss(0.54, 0.03) if brick.subtle else rng.gauss(0.75, 0.05)
        else:
            score = rng.gauss(0.30, 0.06)
        return min(max(score, 0.0), 1.0)

    def inspect(self) -> Look:
        if self.view == "top":
            return Look(present=True, score=self._score(self.w.upcoming, "studs"),
                        latency_ms=self.latency_ms)
        if not self.w.holding:
            return Look(present=False, latency_ms=0.5)
        face = self.w.side_face
        if face.startswith("jaw"):           # the camera sees the jaw, not the brick face
            face = "occluded"
        return Look(present=True, score=self._score(self.w.brick, face), latency_ms=self.latency_ms)


# ----------------------------------------------------------------------------- real inspector
class OpenVINOInspector:
    """Anomalib (2.x) OpenVINO export + camera. Needs only openvino, opencv and numpy.

    The Anomalib export already contains normalisation: `pred_score` is in [0, 1]
    with the trained threshold at 0.5.
    Presence check: if an empty-scene reference image is given, the crop is compared
    to it first (a failed pick is reported as present=False, not scored).
    """

    def __init__(self, model_xml: str, device: str = "CPU", camera: int | str = 0,
                 roi: tuple[int, int, int, int] | None = None, size: int = 256,
                 empty_ref: str | None = None, presence_thresh: float = 12.0,
                 cache_dir: str = ".ov_cache") -> None:
        import cv2
        import numpy as np
        import openvino as ov

        self.cv2, self.np = cv2, np
        core = ov.Core()
        core.set_property({"CACHE_DIR": cache_dir})      # 10x faster restarts (compiled-model cache)
        model = core.read_model(model_xml)
        model.reshape({model.inputs[0]: [1, 3, size, size]})  # static shape: required for NPU
        self.model = core.compile_model(model, device)
        self.size, self.roi, self.device = size, roi, device
        self.cap = cv2.VideoCapture(camera)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {camera!r}")
        self.empty = None
        if empty_ref:
            ref = cv2.imread(empty_ref)
            if ref is None:
                raise FileNotFoundError(empty_ref)
            self.empty = cv2.resize(self._crop(ref), (size, size)).astype(np.float32)
        self.presence_thresh = presence_thresh
        log.info("OpenVINO inspector on %s, input %dx%d", device, size, size)

    def _crop(self, frame):
        if self.roi is None:
            return frame
        x, y, w, h = self.roi
        return frame[y:y + h, x:x + w]

    def inspect(self) -> Look:
        cv2, np = self.cv2, self.np
        for _ in range(3):                    # drop stale buffered frames
            self.cap.grab()
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        crop = cv2.resize(self._crop(frame), (self.size, self.size))
        if self.empty is not None:
            diff = float(np.abs(crop.astype(np.float32) - self.empty).mean())
            if diff < self.presence_thresh:
                return Look(present=False)
        x = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None]
        t0 = time.perf_counter()
        out = self.model(x)
        latency = (time.perf_counter() - t0) * 1000
        score = float(np.asarray(out["pred_score"]).ravel()[0])
        return Look(present=True, score=score, latency_ms=latency)


# ----------------------------------------------------------------------------- state machine
@dataclass
class CycleRecord:
    brick: int
    verdict: str
    looks: int
    regrasps: int
    max_score: float | None
    infer_ms_total: float
    cycle_s: float
    reason: str
    truth_defective: bool | None = None   # only known in mock mode
    truth_face: str | None = None         # mock only: which face carried the defect


class Sorter:
    def __init__(self, arm: Arm, inspector: Inspector, cfg: DecisionConfig, clock: Clock,
                 max_regrasps: int = 2, rotate_deg: float = 180.0,
                 top_inspector: Inspector | None = None) -> None:
        self.arm, self.insp, self.cfg, self.clock = arm, inspector, cfg, clock
        self.max_regrasps, self.rotate_deg = max_regrasps, rotate_deg
        self.top = top_inspector

    def sort_one(self, brick_no: int) -> CycleRecord:
        t0 = self.clock.now()
        regrasps, infer_ms = 0, 0.0
        looks: list[Look] = []
        if self.top is not None:
            # Free look: the top camera checks the studs before the pick, while the arm is home.
            look = self.top.inspect()
            infer_ms += look.latency_ms
            looks.append(look)
            log.info("brick %d | top look | score %.3f", brick_no, look.score or 0.0)
        top_looks = len(looks)
        d: Decision = decide(looks, self.cfg) if looks else None  # type: ignore[assignment]
        self.arm.present()
        if d is not None and d.verdict is Verdict.DEFECTIVE:
            pass                                   # studs already failed: pick and reject, no side look
        else:
            while True:
                look = self.insp.inspect()
                infer_ms += look.latency_ms
                looks.append(look)
                d = decide(looks, self.cfg)
                log.info("brick %d | look %d | %s: %s", brick_no, len(looks), d.verdict.value, d.reason)

                if d.verdict is Verdict.ROTATE:
                    self.arm.rotate_wrist(self.rotate_deg)
                    continue
                if d.verdict is Verdict.REGRASP:
                    if regrasps >= self.max_regrasps:
                        self.arm.home()
                        return CycleRecord(brick_no, "ABORTED", len(looks), regrasps, None, infer_ms,
                                           self.clock.now() - t0, "pick failed too often")
                    regrasps += 1
                    looks = looks[:top_looks]        # new grasp: keep the top look, redo side looks
                    self.arm.present()
                    continue
                break

        self.arm.place(defective=d.verdict is Verdict.DEFECTIVE)
        self.arm.home()
        return CycleRecord(brick_no, d.verdict.value, d.looks_used, regrasps, d.max_score,
                           infer_ms, self.clock.now() - t0, d.reason)


# ----------------------------------------------------------------------------- reporting
def summarize(records: list[CycleRecord]) -> None:
    n = len(records)
    done = [r for r in records if r.verdict != "ABORTED"]
    cyc = sorted(r.cycle_s for r in done)
    print(f"\n=== {n} bricks | {len(done)} sorted | {n - len(done)} aborted ===")
    if cyc:
        print(f"cycle time  median {cyc[len(cyc) // 2]:.1f} s   max {cyc[-1]:.1f} s   "
              f"throughput {3600 / (sum(cyc) / len(cyc)):.0f} bricks/h")
    print(f"looks/brick {sum(r.looks for r in done) / max(len(done), 1):.2f}   "
          f"re-grasps {sum(r.regrasps for r in records)}   "
          f"inference {sum(r.infer_ms_total for r in done) / max(len(done), 1):.1f} ms/brick")
    known = [r for r in done if r.truth_defective is not None]
    if known:
        tp = sum(r.verdict == "DEFECTIVE" and r.truth_defective for r in known)
        fn = sum(r.verdict == "GOOD" and r.truth_defective for r in known)
        fp = sum(r.verdict == "DEFECTIVE" and not r.truth_defective for r in known)
        tn = sum(r.verdict == "GOOD" and not r.truth_defective for r in known)
        print(f"accuracy {(tp + tn) / len(known):.0%}   defects caught {tp}/{tp + fn}   "
              f"escaped defects {fn}   false rejects {fp}")
        faces = sorted({r.truth_face for r in known if r.truth_face})
        if faces:
            parts = []
            for f in faces:
                on_f = [r for r in known if r.truth_face == f]
                caught = sum(r.verdict == "DEFECTIVE" for r in on_f)
                parts.append(f"{f} {caught}/{len(on_f)}")
            print("caught by face: " + "   ".join(parts))


def write_csv(records: list[CycleRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(records[0])))
        w.writeheader()
        w.writerows(asdict(r) for r in records)
    print(f"per-brick log: {path}")


# ----------------------------------------------------------------------------- CLI
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mock", action="store_true", help="mock arm AND mock inspector")
    p.add_argument("--inspector", choices=["mock", "openvino"], default="mock")
    p.add_argument("--model", help="Anomalib OpenVINO model.xml")
    p.add_argument("--device", default="CPU", help="CPU, GPU, NPU or AUTO")
    p.add_argument("--camera", default="0", help="camera index or /dev/v4l/by-id/... path")
    p.add_argument("--roi", help="x,y,w,h crop in camera pixels")
    p.add_argument("--empty-ref", help="image of the empty inspection area (presence check)")
    p.add_argument("--bricks", type=int, default=20)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.08, help="uncertain band half-width")
    p.add_argument("--max-looks", type=int, default=3)
    p.add_argument("--require-faces", type=int, default=1,
                   help="looks that must be clean before GOOD (top look counts as one)")
    p.add_argument("--rotate-deg", type=float, default=180.0,
                   help="wrist roll between side looks; 180 shows the back face, 90 shows a jaw")
    p.add_argument("--top-camera", action="store_true",
                   help="mock only: free studs look from the top camera before the pick")
    p.add_argument("--defect-rate", type=float, default=0.4, help="mock only")
    p.add_argument("--subtle-rate", type=float, default=0.3, help="mock only")
    p.add_argument("--pick-fail-rate", type=float, default=0.1, help="mock only")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="logs/cycles.csv")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(message)s")

    cfg = DecisionConfig(a.threshold, a.margin, a.max_looks, a.require_faces)
    world = MockWorld(a.bricks, a.defect_rate, a.subtle_rate, a.pick_fail_rate, a.seed)

    if a.mock or a.inspector == "mock":
        clock: Clock = SimClock()
        inspector: Inspector = MockInspector(world)
    else:
        if not a.model:
            p.error("--inspector openvino needs --model")
        clock = WallClock()
        cam = int(a.camera) if a.camera.isdigit() else a.camera
        roi = tuple(int(v) for v in a.roi.split(",")) if a.roi else None
        inspector = OpenVINOInspector(a.model, a.device, cam, roi, empty_ref=a.empty_ref)
    arm = MockArm(world, clock)   # TODO on site: replace with the real arm (waypoints or ACT stages)
    top = MockInspector(world, view="top") if a.top_camera else None

    sorter = Sorter(arm, inspector, cfg, clock, rotate_deg=a.rotate_deg, top_inspector=top)
    arm.home()
    records = []
    for i in range(a.bricks):
        if world.done and world.idx + 1 >= len(world.bricks):
            break
        rec = sorter.sort_one(i + 1)
        if a.mock or a.inspector == "mock":
            rec.truth_defective = world.brick.defect_face is not None
            rec.truth_face = world.brick.defect_face
        records.append(rec)
        print(f"brick {rec.brick:>3}: {rec.verdict:<9} looks={rec.looks} regrasps={rec.regrasps} "
              f"score={'-' if rec.max_score is None else f'{rec.max_score:.2f}'} "
              f"cycle={rec.cycle_s:.1f}s  {rec.reason}")
    summarize(records)
    write_csv(records, Path(a.out))


if __name__ == "__main__":
    main()
