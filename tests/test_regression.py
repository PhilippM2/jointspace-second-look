"""BUILD_SPEC 4.2 regression table: the mock must reproduce the seed numbers exactly."""
import json
import sqlite3

import pytest

from secondlook.core.config import load_config
from secondlook.core.runner import RunOptions, caught, run
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)

# (rule, views, max_looks, require_faces, defects caught of 129). legacy_max = BUILD_SPEC 4.2 seed table.
ROWS = [
    ("legacy_max", ["side"], 1, 1, 26),
    ("legacy_max", ["side"], 3, 2, 45),
    ("legacy_max", ["top", "side"], 3, 3, 67),
    ("per_face_median", ["side"], 1, 1, 26),
    ("per_face_median", ["side"], 3, 2, 42),
    ("per_face_median", ["top", "side"], 3, 3, 64),
    ("per_face_median", ["top", "side"], 4, 3, 62),
]


@pytest.mark.parametrize("rule,views,max_looks,require,expected", ROWS)
def test_regression_table(tmp_path, rule, views, max_looks, require, expected):
    cfg = load_config(CELL)
    cfg.scenes.stop_on_failed_pick = False                    # the seed carried on past a failed pick
    cfg.decision.rule = rule
    cfg.decision.max_looks, cfg.decision.require_faces = max_looks, require
    db = tmp_path / "r.db"
    recs = run(cfg, RunOptions(arm="mock", bricks=300, views=views, publish=False, db=str(db), quiet=True))
    assert caught(recs) == (expected, 129)
    con = sqlite3.connect(db)
    assert con.execute("select count(*) from bricks").fetchone()[0] == 300
    assert con.execute("select source, status from runs").fetchone() == ("mock", "finished")
    assert con.execute("select count(*) from looks").fetchone()[0] == sum(len(r.looks) for r in recs)
    if rule == "per_face_median":
        row = con.execute("select face_scores, relooks from bricks where relooks > 0 limit 1").fetchone()
        if row:
            assert json.loads(row[0]) and row[1] >= 1


def test_per_face_rule_catches_every_visible_defect_with_few_false_rejects(tmp_path):
    cfg = load_config(CELL)                     # spec defaults: top+side, max_looks 4, require 3
    recs = run(cfg, RunOptions(arm="mock", bricks=300, publish=False, db=str(tmp_path / "r.db"), quiet=True))
    done = [r for r in recs if r.verdict != "ABORTED"]
    visible = [r for r in done if r.truth_face in ("studs", "front", "back")]
    assert visible and all(r.verdict in ("DEFECTIVE", "REVIEW") for r in visible)   # none reaches the good bin
    false_rejects = sum(r.verdict == "DEFECTIVE" and not r.truth_defective for r in done)
    assert false_rejects <= 2                                  # legacy_max: 13 on the same bricks
    assert any(r.relooks for r in done)


def test_top_look_clear_defect_skips_side_looks(tmp_path):
    cfg = load_config(CELL)
    cfg.scenes.stop_on_failed_pick = False                    # the seed carried on past a failed pick
    recs = run(cfg, RunOptions(arm="mock", bricks=300, publish=False, db=str(tmp_path / "r.db"), quiet=True))
    studs_clear = [r for r in recs if r.looks and r.looks[0].view == "top" and r.looks[0].score is not None
                   and r.looks[0].score >= cfg.decision.threshold + cfg.decision.uncertain_margin]
    assert studs_clear, "expected some clear stud defects in 300 mock bricks"
    for r in studs_clear:
        assert r.verdict == "DEFECTIVE"
        assert [lk.view for lk in r.looks] == ["top"]          # picked and rejected without a side look
        assert "place" in [s for s, _ in r.stages]


def test_default_config_covers_three_faces(tmp_path):
    cfg = load_config(CELL)
    cfg.scenes.stop_on_failed_pick = False                    # the seed carried on past a failed pick
    recs = run(cfg, RunOptions(arm="mock", bricks=100, publish=False, db=str(tmp_path / "r.db"), quiet=True))
    good = [r for r in recs if r.verdict == "GOOD"]
    assert good
    for r in good:   # GOOD needs studs + front + back clean (require_faces 3)
        faces = {lk.face for lk in r.looks if lk.present}
        assert {"studs", "front", "back"} <= faces


def test_doctor_runs():
    from secondlook.core.doctor import diagnose
    doc = diagnose(CELL, "mock", "auto", compile_models=False)
    names = {c.name: c.status for c in doc.checks}
    assert names["config"] == "PASS" and names["package openvino"] == "PASS"


def test_readme_regression_table_matches_these_rows():
    """README numbers come from runs; this keeps them equal to the asserted ones."""
    import re
    from pathlib import Path
    rows = {}
    for line in Path(__file__).resolve().parents[1].joinpath("README.md").read_text().splitlines():
        m = re.match(r"\| (legacy_max|per_face_median)(?: \(default\))? \| ([a-z, ]+) \| (\d) \| (\d) \| (\d+)/129 \|", line)
        if m:
            rows[(m[1], tuple(v.strip() for v in m[2].split(",")), int(m[3]), int(m[4]))] = int(m[5])
    want = {(r, tuple(v), ml, rq): e for r, v, ml, rq, e in ROWS}
    assert rows == want
