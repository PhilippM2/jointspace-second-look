"""Decision logic for one brick: turn inspection looks into an action.

Pure Python, no robot or model imports, so it can be unit-tested and reused on site.

Rule `per_face_median` (default). Every look records the face it saw. Repeated looks of the
same face are aggregated with the MEDIAN; the brick's score is the maximum of the per-face
medians. In this order:
1. The latest look found no brick in the inspection area -> REGRASP (the pick failed).
2. Some face's median is clearly above the threshold -> DEFECTIVE (one bad face is enough).
3. A face's median is inside the unsure band:
     - it is the face in view and may still be re-looked -> RELOOK (look at the same face again)
     - another unsure face may still be re-looked         -> ROTATE (bring it back into view)
     - no re-looks left (per face, or max_looks reached)  -> DEFECTIVE ("still unsure: reject")
4. Fewer distinct clean faces than require_faces -> ROTATE (inspect another face); if no looks
   remain for that -> DEFECTIVE (not enough of the brick was seen).
5. Otherwise -> GOOD.
A single noisy unsure reading can therefore resolve to GOOD after clean re-looks of that face,
and a subtle defect that keeps reading unsure is rejected.

Rule `legacy_max` is the seed's original rule (max over all looks; unsure -> ROTATE to another
face). It is kept to reproduce the BUILD_SPEC 4.2 regression table and for comparison.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Verdict(str, Enum):
    GOOD = "GOOD"
    DEFECTIVE = "DEFECTIVE"
    ROTATE = "ROTATE"
    REGRASP = "REGRASP"
    RELOOK = "RELOOK"


@dataclass(frozen=True)
class Look:
    """One inspection of one face of the brick."""
    present: bool                 # was a brick in the inspection area at all?
    score: Optional[float] = None  # anomaly score; None when no brick
    latency_ms: float = 0.0       # model inference time for this look
    face: Optional[str] = None    # face seen (None: treated as a new, unnamed face)


@dataclass(frozen=True)
class DecisionConfig:
    threshold: float = 0.5        # score at or above -> anomalous
    uncertain_margin: float = 0.08  # |score - threshold| < margin -> unsure
    max_looks: int = 3            # total looks per brick (re-looks included)
    require_faces: int = 1        # distinct faces that must be seen clean
    max_relooks_per_face: int = 2  # extra looks of one unsure face
    rule: str = "per_face_median"  # per_face_median | legacy_max

    def __post_init__(self) -> None:
        if not 0 <= self.uncertain_margin < 1:
            raise ValueError("uncertain_margin must be in [0, 1)")
        if self.max_looks < 1 or self.require_faces < 1:
            raise ValueError("max_looks and require_faces must be >= 1")
        if self.require_faces > self.max_looks:
            raise ValueError("require_faces cannot exceed max_looks")
        if self.max_relooks_per_face < 0:
            raise ValueError("max_relooks_per_face must be >= 0")
        if self.rule not in ("per_face_median", "legacy_max"):
            raise ValueError("rule must be per_face_median or legacy_max")


@dataclass(frozen=True)
class Decision:
    verdict: Verdict
    reason: str
    max_score: Optional[float] = None
    looks_used: int = 0
    details: dict = field(default_factory=dict)   # face_scores {face: {median, n}}, target face


def face_scores(looks: list[Look]) -> dict[str, dict]:
    """Per-face aggregate: median of that face's present scores, and how many looks it took."""
    by: dict[str, list[float]] = {}
    for i, lk in enumerate(looks):
        if lk.present and lk.score is not None:
            by.setdefault(lk.face or f"look{i + 1}", []).append(lk.score)
    return {f: {"median": statistics.median(v), "n": len(v), "scores": list(v)} for f, v in by.items()}


def decide(looks: list[Look], cfg: DecisionConfig) -> Decision:
    if not looks:
        raise ValueError("decide() needs at least one look")
    if cfg.rule == "legacy_max":
        return decide_legacy_max(looks, cfg)
    last = looks[-1]
    n = sum(1 for lk in looks if lk.present and lk.score is not None)
    if not last.present:
        return Decision(Verdict.REGRASP, "no brick in the inspection area (failed pick?)", looks_used=len(looks))

    fs = face_scores(looks)
    agg = {f: v["median"] for f, v in fs.items()}
    worst_face = max(agg, key=agg.get)
    top = agg[worst_face]
    hi, lo = cfg.threshold + cfg.uncertain_margin, cfg.threshold - cfg.uncertain_margin
    det = {"face_scores": fs}

    def desc(f: str) -> str:
        k = fs[f]["n"]
        return f"{agg[f]:.3f}" if k == 1 else f"median {agg[f]:.3f} of {k} looks"

    if top >= hi:
        return Decision(Verdict.DEFECTIVE, f"clear defect on the {worst_face} face ({desc(worst_face)} >= {hi:.3f})",
                        top, n, det)

    unsure = [f for f, a in agg.items() if lo < a < hi]
    if unsure:
        cur = last.face or f"look{len(looks)}"
        order = ([cur] if cur in unsure else []) + [f for f in unsure if f != cur]
        for f in order:
            if fs[f]["n"] <= cfg.max_relooks_per_face and n < cfg.max_looks:
                det["face"] = f
                if f == cur:
                    return Decision(Verdict.RELOOK, f"the {f} face is unsure ({desc(f)}, band {lo:.3f}-{hi:.3f}); "
                                    "look at it again", top, n, det)
                return Decision(Verdict.ROTATE, f"the {f} face is unsure ({desc(f)}); turn it back into view",
                                top, n, det)
        f = max(unsure, key=agg.get)
        return Decision(Verdict.DEFECTIVE, f"the {f} face is still unsure after {fs[f]['n']} look(s) "
                        f"({desc(f)}); reject by default", top, n, det)

    if len(agg) < cfg.require_faces:
        if n < cfg.max_looks:
            return Decision(Verdict.ROTATE, f"{len(agg)} face(s) clean; {cfg.require_faces - len(agg)} more "
                            "face(s) required", top, n, det)
        return Decision(Verdict.DEFECTIVE, f"only {len(agg)} of {cfg.require_faces} required faces could be "
                        "inspected; reject by default", top, n, det)

    return Decision(Verdict.GOOD, f"all {len(agg)} face(s) clean (max face {top:.3f} <= {lo:.3f})", top, n, det)


def decide_legacy_max(looks: list[Look], cfg: DecisionConfig) -> Decision:
    """The seed's rule: max over every look; unsure -> ROTATE to another face (never resolves to GOOD)."""
    last = looks[-1]
    if not last.present:
        return Decision(Verdict.REGRASP, "no brick in the inspection area (failed pick?)", looks_used=len(looks))
    scores = [lk.score for lk in looks if lk.present and lk.score is not None]
    top = max(scores)
    hi, lo = cfg.threshold + cfg.uncertain_margin, cfg.threshold - cfg.uncertain_margin
    n = len(scores)
    if top >= hi:
        return Decision(Verdict.DEFECTIVE, f"clear defect on face {scores.index(top) + 1} "
                        f"(score {top:.3f} >= {hi:.3f})", top, n)
    if lo < top < hi:
        if n < cfg.max_looks:
            return Decision(Verdict.ROTATE, f"unsure (score {top:.3f} in band {lo:.3f}-{hi:.3f}); "
                            "rotate and inspect another face", top, n)
        return Decision(Verdict.DEFECTIVE, f"still unsure after {n} looks (max {top:.3f}); reject by default", top, n)
    if n < cfg.require_faces:
        return Decision(Verdict.ROTATE, f"face {n} clean; {cfg.require_faces - n} more face(s) required", top, n)
    return Decision(Verdict.GOOD, f"all {n} face(s) clean (max {top:.3f} <= {lo:.3f})", top, n)
