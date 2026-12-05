"""Decision rules. The seed's tests run against `legacy_max`; the per-face rule has its own tests."""
import pytest

from secondlook.core.decision import DecisionConfig, Look, Verdict, decide, face_scores

LEGACY = DecisionConfig(threshold=0.5, uncertain_margin=0.08, max_looks=3, rule="legacy_max")
CFG = DecisionConfig(threshold=0.5, uncertain_margin=0.08, max_looks=6, require_faces=1, max_relooks_per_face=2)


def L(score, face=None):
    return Look(present=True, score=score, face=face)


# ---------------------------------------------------------------- seed rule (legacy_max), unchanged
def test_legacy_missing_brick_means_regrasp():
    assert decide([Look(present=False)], LEGACY).verdict is Verdict.REGRASP


def test_legacy_clear_good_and_clear_defect():
    assert decide([L(0.2)], LEGACY).verdict is Verdict.GOOD
    assert decide([L(0.8)], LEGACY).verdict is Verdict.DEFECTIVE


def test_legacy_unsure_rotates_then_resolves():
    assert decide([L(0.5)], LEGACY).verdict is Verdict.ROTATE
    assert decide([L(0.5), L(0.9)], LEGACY).verdict is Verdict.DEFECTIVE
    assert decide([L(0.5), L(0.2)], LEGACY).verdict is Verdict.ROTATE      # max stays unsure forever


def test_legacy_unsure_after_all_looks_rejects():
    assert decide([L(0.5), L(0.52), L(0.49)], LEGACY).verdict is Verdict.DEFECTIVE


def test_legacy_one_bad_face_is_enough():
    assert decide([L(0.1), L(0.1), L(0.9)], LEGACY).verdict is Verdict.DEFECTIVE


def test_legacy_multi_face_mode():
    cfg = DecisionConfig(max_looks=4, require_faces=4, rule="legacy_max")
    assert decide([L(0.1)], cfg).verdict is Verdict.ROTATE
    assert decide([L(0.1)] * 4, cfg).verdict is Verdict.GOOD


def test_legacy_regrasp_only_looks_at_latest_look():
    assert decide([L(0.2), Look(present=False)], LEGACY).verdict is Verdict.REGRASP


# ---------------------------------------------------------------- per-face median rule (default)
def test_unsure_then_two_clean_readings_of_the_same_face_is_good():
    looks = [L(0.56, "front")]
    assert decide(looks, CFG).verdict is Verdict.RELOOK
    looks.append(L(0.30, "front"))
    d = decide(looks, CFG)
    assert d.verdict is Verdict.RELOOK                       # median of (0.56, 0.30) = 0.43: still unsure
    looks.append(L(0.28, "front"))
    d = decide(looks, CFG)
    assert d.verdict is Verdict.GOOD                         # median 0.30: clean
    assert d.max_score == pytest.approx(0.30) and d.details["face_scores"]["front"]["n"] == 3


def test_unsure_then_clear_defect_is_defective():
    d = decide([L(0.53, "back"), L(0.85, "back"), L(0.90, "back")], CFG)
    assert d.verdict is Verdict.DEFECTIVE and "back" in d.reason
    d2 = decide([L(0.53, "back"), L(0.85, "back")], CFG)    # median 0.69 >= 0.58 already after one re-look
    assert d2.verdict is Verdict.DEFECTIVE


def test_still_unsure_after_all_relooks_is_defective():
    looks = [L(0.52, "front"), L(0.55, "front"), L(0.49, "front")]   # 1 look + 2 re-looks, all unsure
    d = decide(looks, CFG)
    assert d.verdict is Verdict.DEFECTIVE and "still unsure after 3 look(s)" in d.reason


def test_max_looks_caps_relooks():
    cfg = DecisionConfig(max_looks=2, require_faces=1, max_relooks_per_face=5)
    assert decide([L(0.52, "front"), L(0.53, "front")], cfg).verdict is Verdict.DEFECTIVE


def test_unsure_other_face_is_brought_back_into_view():
    looks = [L(0.52, "front"), L(0.20, "back")]              # front unsure, now looking at back
    d = decide(looks, DecisionConfig(max_looks=6, require_faces=2))
    assert d.verdict is Verdict.ROTATE and d.details["face"] == "front"


def test_require_faces_counts_distinct_faces():
    cfg = DecisionConfig(max_looks=6, require_faces=3)
    assert decide([L(0.2, "studs"), L(0.2, "front")], cfg).verdict is Verdict.ROTATE
    assert decide([L(0.2, "studs"), L(0.2, "front"), L(0.2, "back")], cfg).verdict is Verdict.GOOD
    tight = DecisionConfig(max_looks=3, require_faces=3)
    assert decide([L(0.2, "studs"), L(0.2, "front"), L(0.2, "front")], tight).verdict is Verdict.DEFECTIVE


def test_one_bad_face_is_enough_and_regrasp_wins():
    assert decide([L(0.1, "studs"), L(0.9, "front")], CFG).verdict is Verdict.DEFECTIVE
    assert decide([L(0.2, "studs"), Look(present=False)], CFG).verdict is Verdict.REGRASP


def test_face_scores_use_the_median():
    fs = face_scores([L(0.1, "a"), L(0.9, "a"), L(0.3, "a"), L(0.4, "b")])
    assert fs["a"]["median"] == pytest.approx(0.3) and fs["b"]["n"] == 1


def test_config_validation():
    with pytest.raises(ValueError):
        DecisionConfig(rule="mean")
    with pytest.raises(ValueError):
        DecisionConfig(max_relooks_per_face=-1)
