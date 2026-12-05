"""Scene check: camera moved, lighting changed, camera blocked, camera frozen, bowl moved; thresholds from
the calibration capture; each pauses the loop with its own message and fix."""
import json

import numpy as np
import pytest

from secondlook.core.config import load_config
from secondlook.core.events import ListSink
from secondlook.core.runner import RunOptions, run
from secondlook.vision.camshift import KINDS, MOCK_BOWLS, CameraCheck, MockSceneSource

ROI = [[160, 80, 320, 260]]


def _chk(src, tmp_path=None, **kw):
    c = CameraCheck([("side", src, ROI)], tmp_path or "unused", 4.0, 20, persist=tmp_path is not None,
                    bowls={"side": MOCK_BOWLS}, sleep=lambda s: None, **kw)
    c.recapture("test")
    return c


def test_calibration_sets_the_thresholds_from_the_noise(tmp_path):
    quiet, noisy = _chk(MockSceneSource(noise=0.5)), _chk(MockSceneSource(noise=6.0))
    q, n = quiet.calib["side"], noisy.calib["side"]
    assert n["light_noise_p95"] > q["light_noise_p95"] and n["bowl_tol"] > q["bowl_tol"]
    assert n["frame_diff_min"] > q["frame_diff_min"] > 0 and q["ref_contrast"] > 10
    _chk(MockSceneSource(), tmp_path)                                    # stored with the reference
    assert json.loads((tmp_path / "side.json").read_text())["calibration"]["frames"] == 12


@pytest.mark.parametrize("fault,kind", [(None, "ok"), ("shift", "moved"), ("gain", "lighting"), ("dim", "lighting"),
                                        ("blocked", "blocked"), ("frozen", "frozen"), ("bowl", "bowl")])
def test_each_case_is_classified(fault, kind):
    src = MockSceneSource()
    chk = _chk(src)
    if fault == "shift":
        src.shift = (8.0, 0.0)
    elif fault == "gain":
        src.offset = 25.0
    elif fault == "dim":
        src.gain = 0.7
    elif fault == "blocked":
        src.blocked = True
    elif fault == "frozen":
        src.frozen = True
    elif fault == "bowl":
        src.bowl_shift = 40
    r = chk.check()[0]
    assert r.kind == kind, r.message
    assert r.problem == (kind != "ok") and (r.fix == KINDS[kind][1] if kind != "ok" else not r.fix)


def test_a_brick_in_the_roi_and_noise_are_not_problems():
    src = MockSceneSource(noise=3.0)
    chk = _chk(src)
    import cv2
    base = src.base.copy()
    cv2.rectangle(src.base, (220, 120), (420, 300), (30, 40, 200), -1)        # brick inside the ROI
    assert all(chk.check()[0].kind == "ok" for _ in range(5))
    src.base = base


def test_noise_free_source_cannot_tell_frozen_and_says_nothing_wrong():
    src = MockSceneSource(noise=0.0)                                           # e.g. the simulator's renderer
    chk = _chk(src)
    assert chk.calib["side"]["frame_diff_min"] == 0
    assert chk.check()[0].kind == "ok"                                        # identical frames are normal here


def test_old_reference_without_calibration_checks_movement_only(tmp_path):
    src = MockSceneSource()
    _chk(src, tmp_path)
    meta = json.loads((tmp_path / "side.json").read_text())
    meta.pop("calibration")
    (tmp_path / "side.json").write_text(json.dumps(meta))
    again = CameraCheck([("side", src, ROI)], tmp_path, 4.0, sleep=lambda s: None)
    src.blocked = True
    r = again.check()[0]
    assert r.kind == "moved"                                                   # can only say "no match"
    src.blocked = False
    assert "not measured" in again.check()[0].message


@pytest.mark.parametrize("fault,kind,head", [("lighting", "scene_lighting", "Lighting changed"),
                                             ("blocked", "scene_blocked", "Camera blocked"),
                                             ("frozen", "scene_frozen", "Camera frozen"),
                                             ("bowl", "scene_bowl", "Bowl moved")])
def test_mock_run_pauses_with_its_own_message_and_fix(tmp_path, fault, kind, head):
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.logging.db, cfg.logging.media_dir = str(tmp_path / "s.db"), str(tmp_path / "m")
    cfg.mock.scene_fault, cfg.mock.scene_fault_after = fault, 2
    sink = ListSink()
    recs = run(cfg, RunOptions(arm="mock", bricks=6, publish=False, db=cfg.logging.db, quiet=True, control=False),
               extra_sinks=[sink])
    assert len(recs) == 2
    al = [e.data for e in sink.events if e.type == "alert" and e.data.get("kind") == kind]
    assert len(al) == 1 and al[0]["message"].startswith(head) and "Fix: " in al[0]["message"]
    ops = [e.data for e in sink.events if e.type == "alert" and e.data.get("kind") == "operator"]
    assert ops[-1]["message"] == KINDS[fault][0]
    checks = [e.data for e in sink.events if e.type == "camera_check" and e.data["view"] == "side"]
    assert [c["kind"] for c in checks] == ["ok", "ok", fault]
