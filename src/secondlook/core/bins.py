"""Bins: where a decided brick goes (cell.yaml `bins: 3 | 2`, default 3).

decide() is unchanged; this maps its final decision to a bin. The one allowed change to the outcome:
  bins 3:  GOOD -> good bin
           DEFECTIVE because a face is still unsure after the allowed re-looks -> REVIEW
           DEFECTIVE and the item is not a known brick (score >= scenes.foreign_score) -> REVIEW
           any other DEFECTIVE (a clear defect, too few faces inspected) -> defect bin
  bins 2:  exactly as before: GOOD -> good, DEFECTIVE -> defect.

"Unsure" is read from decide()'s own numbers, not its wording: the decision's max_score (the worst face
median, or the max look for legacy_max) inside the unsure band (threshold - margin, threshold + margin).

Outcome numbers (with Wilson intervals), used by the run summary, the report and the dashboard:
  escaped        truly defective bricks that reached the GOOD bin / truly defective
  false_reject   truly good bricks sent to the DEFECTIVE bin / truly good
  review         bricks sent to REVIEW / all bricks with known truth
  caught         truly defective bricks kept out of the good bin (DEFECTIVE or REVIEW) / truly defective
"""
from __future__ import annotations

from typing import Any, Iterable, Optional

GOOD, DEFECTIVE, REVIEW = "GOOD", "DEFECTIVE", "REVIEW"
BOWL = {GOOD: "good", DEFECTIVE: "defect", REVIEW: "review"}      # keys of cell.yaml `bowls`


def is_unsure(max_score: Optional[float], threshold: float, margin: float) -> bool:
    return max_score is not None and threshold - margin < max_score < threshold + margin


def final_bin(verdict: str, max_score: Optional[float], reason: str, bins: int, threshold: float, margin: float,
              foreign_score: Optional[float]) -> tuple[str, str]:
    """(verdict for the record and the bin, reason) for a final decision GOOD or DEFECTIVE."""
    foreign = (verdict == DEFECTIVE and foreign_score is not None and max_score is not None
               and max_score >= foreign_score)
    if bins == 3 and verdict == DEFECTIVE:
        if foreign:
            return REVIEW, f"not a known brick ({reason}); to review"
        if is_unsure(max_score, threshold, margin):
            return REVIEW, reason.replace("; reject by default", "") + "; to review"
    if foreign:
        return verdict, f"not a known good brick ({reason})"
    return verdict, reason


def flagged(verdict: str) -> bool:
    """Kept out of the good bin."""
    return verdict in (DEFECTIVE, REVIEW)


def outcomes(rows: Iterable[Any], verdict_key: str = "verdict", truth_key: str = "truth_defective") -> dict:
    """The three outcome numbers (plus caught) over rows with known truth; Wilson 95% intervals."""
    from ..eval.stats import wilson

    def get(r: Any, k: str) -> Any:
        return r[k] if isinstance(r, dict) else getattr(r, k)
    known = [r for r in rows if get(r, verdict_key) in (GOOD, DEFECTIVE, REVIEW) and get(r, truth_key) is not None]
    bad = [r for r in known if get(r, truth_key)]
    good = [r for r in known if not get(r, truth_key)]
    return {
        "n": len(known), "defective": len(bad), "good": len(good),
        "escaped": wilson(sum(get(r, verdict_key) == GOOD for r in bad), len(bad)),
        "false_reject": wilson(sum(get(r, verdict_key) == DEFECTIVE for r in good), len(good)),
        "review": wilson(sum(get(r, verdict_key) == REVIEW for r in known), len(known)),
        "caught": wilson(sum(flagged(get(r, verdict_key)) for r in bad), len(bad)),
    }
