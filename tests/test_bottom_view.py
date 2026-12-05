"""Optional bottom look: a third held view (gripper pointed at the side camera), off by default."""
import copy

import pytest

from secondlook.core.config import ConfigError, faces_summary, load_config, parse_config
from secondlook.core.events import ListSink
from secondlook.core.runner import RunOptions, run
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)


def _cfg(tmp_path, bottom: bool):
    cfg = load_config(CELL)
    cfg.logging.db, cfg.logging.media_dir = str(tmp_path / "b.db"), str(tmp_path / "media")
    cfg.mock.subtle_rate, cfg.mock.pick_fail_rate = 0.0, 0.0
    if bottom:
        cfg.view("bottom").enabled = True
        cfg.decision.require_faces, cfg.decision.max_looks = 4, 5
    return cfg


def test_off_by_default_three_of_six():
    cfg = load_config(CELL)
    assert cfg.view("bottom") is not None and not cfg.view("bottom").enabled
    assert [v.name for v in cfg.active_views()] == ["top", "side"]
    assert faces_summary(cfg.active_views()) == "3 of 6 faces (studs, front, back)"


def test_turning_it_on_needs_require_faces_4():
    raw = load_config(CELL).to_dict()
    raw = copy.deepcopy(raw)
    for v in raw["views"]:
        if v["name"] == "bottom":
            v["enabled"] = True
    with pytest.raises(ConfigError, match="require_faces: 4"):
        parse_config(raw)
    raw["decision"]["require_faces"], raw["decision"]["max_looks"] = 4, 5
    cfg = parse_config(raw)
    assert faces_summary(cfg.active_views()) == "4 of 6 faces (studs, front, back, bottom)"


def _sort(cfg, faces):
    sink = ListSink()
    recs = run(cfg, RunOptions(arm="mock", publish=False, db=cfg.logging.db, quiet=True, control=False,
                               plan_faces=faces, bricks=len(faces)), extra_sinks=[sink])
    return recs, sink.events


def test_bottom_defects_escape_without_the_bottom_view(tmp_path):
    recs, evs = _sort(_cfg(tmp_path, False), ["bottom", "bottom", None])
    assert [r.verdict for r in recs] == ["GOOD", "GOOD", "GOOD"]           # never seen: escapes
    assert not any(lk.view == "bottom" for r in recs for lk in r.looks)
    started = next(e for e in evs if e.type == "run_started")
    assert started.data["faces_visible"] == "3 of 6 faces (studs, front, back)"


def test_bottom_view_on_catches_bottom_defects_and_reads_4_of_6(tmp_path):
    recs, evs = _sort(_cfg(tmp_path, True), ["bottom", "bottom", None, "front", "jawL"])
    assert [r.verdict for r in recs] == ["DEFECTIVE", "DEFECTIVE", "GOOD", "DEFECTIVE", "GOOD"]
    good = recs[2]
    first = list(dict.fromkeys((lk.view, lk.face) for lk in good.looks))      # order faces were first seen
    assert first == [("top", "studs"), ("side", "front"), ("side", "back"), ("bottom", "bottom")]
    st = [s for s, _ in good.stages]
    assert st.index("rotate") < st.index("present_bottom") < st.index("look_bottom") < st.index("place")
    assert "bottom" in recs[0].reason and recs[0].face_scores["bottom"]["median"] >= 0.58
    started = next(e for e in evs if e.type == "run_started")
    assert started.data["faces_visible"] == "4 of 6 faces (studs, front, back, bottom)"
    assert recs[3].looks[-1].view == "side"                                 # front defect: no bottom look needed


def test_regrasp_returns_to_the_side_view(tmp_path):
    cfg = _cfg(tmp_path, True)
    cfg.mock.pick_fail_rate = 0.5
    recs, _ = _sort(cfg, [None] * 8)
    for r in recs:
        if r.verdict == "GOOD":                                             # every good brick saw all four faces
            assert {lk.face for lk in r.looks if lk.present} == {"studs", "front", "back", "bottom"}
    assert any(r.regrasps for r in recs)


def test_two_views_on_one_camera_open_it_once(monkeypatch):
    import secondlook.vision.factory as F
    opened = []

    class Src:
        def close(self):
            pass

    monkeypatch.setattr(F, "open_source", lambda spec, cfg, rt=None, name=None, pick_mode="scripted": opened.append(spec) or Src())
    monkeypatch.setattr(F, "OpenVINOInspector", lambda view, model, src, *a, **k: (view, src))
    cfg = load_config(CELL)
    shared, closers = {}, []
    a = F.build_inspector(cfg, cfg.view("side"), None, closers, shared)
    b = F.build_inspector(cfg, cfg.view("bottom"), None, closers, shared)
    assert opened == ["camera:inspect"] and a[1] is b[1] and len(closers) == 1
