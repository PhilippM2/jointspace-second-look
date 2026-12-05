"""Statistics used everywhere a rate or a timing is reported.

Every rate comes with a Wilson 95% interval; every timing with median and p95.
Pure numpy, no scipy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Rate:
    k: int
    n: int
    lo: float
    hi: float

    @property
    def p(self) -> float:
        return self.k / self.n if self.n else float("nan")

    def fmt(self, pct: bool = True) -> str:
        if not self.n:
            return "n/a (0 trials)"
        if pct:
            return f"{self.p:.1%} [{self.lo:.1%}, {self.hi:.1%}] ({self.k}/{self.n})"
        return f"{self.p:.3f} [{self.lo:.3f}, {self.hi:.3f}] ({self.k}/{self.n})"

    def as_dict(self) -> dict:
        return {"k": self.k, "n": self.n, "p": None if not self.n else self.p, "lo": self.lo, "hi": self.hi}


def wilson(k: int, n: int, z: float = Z95) -> Rate:
    if n <= 0:
        return Rate(k, n, float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return Rate(k, n, max(0.0, centre - half), min(1.0, centre + half))


def auroc(scores_neg: Sequence[float], scores_pos: Sequence[float]) -> Optional[float]:
    """Probability a random positive scores higher than a random negative (ties count half)."""
    neg, pos = np.asarray(scores_neg, float), np.asarray(scores_pos, float)
    if len(neg) == 0 or len(pos) == 0:
        return None
    allv = np.concatenate([neg, pos])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv), float)
    sorted_v = allv[order]
    i = 0
    while i < len(allv):                                    # average ranks for ties
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    r_pos = ranks[len(neg):].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def timing(values: Sequence[float]) -> dict:
    v = np.asarray([x for x in values if x is not None], float)
    if v.size == 0:
        return {"n": 0, "median": None, "p95": None, "mean": None, "max": None}
    return {"n": int(v.size), "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
            "mean": float(v.mean()), "max": float(v.max())}


@dataclass
class BinaryMetrics:
    """Positive class = defective. A rejected good part is a false reject; a passed defect escaped."""
    tp: int
    fn: int
    fp: int
    tn: int

    @property
    def recall(self) -> Rate:              # defects caught
        return wilson(self.tp, self.tp + self.fn)

    @property
    def precision(self) -> Rate:
        return wilson(self.tp, self.tp + self.fp)

    @property
    def escaped(self) -> Rate:             # escaped defects / all defects
        return wilson(self.fn, self.tp + self.fn)

    @property
    def false_reject(self) -> Rate:        # rejected good / all good
        return wilson(self.fp, self.fp + self.tn)

    @property
    def accuracy(self) -> Rate:
        return wilson(self.tp + self.tn, self.tp + self.tn + self.fp + self.fn)

    def as_dict(self) -> dict:
        return {"tp": self.tp, "fn": self.fn, "fp": self.fp, "tn": self.tn,
                "recall": self.recall.as_dict(), "precision": self.precision.as_dict(),
                "escaped": self.escaped.as_dict(), "false_reject": self.false_reject.as_dict(),
                "accuracy": self.accuracy.as_dict()}


def confusion(truth_defective: Sequence[bool], predicted_defective: Sequence[bool]) -> BinaryMetrics:
    tp = fn = fp = tn = 0
    for t, p in zip(truth_defective, predicted_defective):
        if t and p:
            tp += 1
        elif t:
            fn += 1
        elif p:
            fp += 1
        else:
            tn += 1
    return BinaryMetrics(tp, fn, fp, tn)
