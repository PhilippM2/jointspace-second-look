import math

import pytest

from secondlook.eval.stats import auroc, confusion, timing, wilson


def test_wilson_known_values():
    r = wilson(81, 263)                      # textbook example: 0.3080, CI [0.2553, 0.3662]
    assert r.lo == pytest.approx(0.2553, abs=5e-4) and r.hi == pytest.approx(0.3662, abs=5e-4)
    z = wilson(0, 10)
    assert z.lo == 0.0 and z.hi == pytest.approx(0.2775, abs=5e-4)
    assert math.isnan(wilson(0, 0).lo)


def test_auroc():
    assert auroc([0.1, 0.2], [0.8, 0.9]) == 1.0
    assert auroc([0.8, 0.9], [0.1, 0.2]) == 0.0
    assert auroc([0.5, 0.5], [0.5, 0.5]) == 0.5
    assert auroc([0.1, 0.4, 0.35, 0.8], [0.9, 0.35, 0.6]) == pytest.approx(8.5 / 12)
    assert auroc([], [1.0]) is None


def test_confusion_and_timing():
    m = confusion([True, True, False, False, False], [True, False, True, False, False])
    assert (m.tp, m.fn, m.fp, m.tn) == (1, 1, 1, 2)
    assert m.escaped.k == 1 and m.false_reject.n == 3
    t = timing([1, 2, 3, 4, 100])
    assert t["median"] == 3 and t["p95"] == pytest.approx(80.8)
