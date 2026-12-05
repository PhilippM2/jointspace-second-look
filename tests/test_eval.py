"""M5: trial plans, eval sort/policy on the mock, and the report."""
import json
import sqlite3

import pytest

from secondlook.core.config import load_config
from secondlook.core.runner import RunOptions
from secondlook.eval.plan import load_plan
from secondlook.eval.report import build_report
from secondlook.eval.trials import eval_policy, eval_sort
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)

PLAN = "config/trial_plan.example.csv"


def test_plan_loads_and_validates(tmp_path):
    plan = load_plan(PLAN)
    assert len(plan) == 48 and sum(t.defective for t in plan) == 24 and any(not t.seen for t in plan)
    bad = tmp_path / "p.csv"
    bad.write_text("trial,brick_id,truth,defect_face,cell,seen\n1,B1,defective,,A1,yes\n")
    with pytest.raises(ValueError, match="defect_face"):
        load_plan(bad)


def test_eval_sort_stores_plan_truth_and_report_builds_every_chart(tmp_path):
    db = str(tmp_path / "e.db")
    cfg = load_config(CELL)
    recs = eval_sort(cfg, PLAN, RunOptions(arm="mock", publish=False, db=db, quiet=True))
    plan = load_plan(PLAN)
    assert len(recs) == len(plan)
    for r, t in zip(recs, plan):
        assert r.truth_defective == t.defective and r.truth_face == t.defect_face
        assert r.position_cell == t.cell and r.brick_id == t.brick_id
    for d in (25, 50, 100):
        eval_policy(cfg, PLAN, "mock", f"mock-{d}", d, db)
    con = sqlite3.connect(db)
    assert con.execute("select count(*) from policy_trials").fetchone()[0] == 3 * len(plan)
    assert con.execute("select distinct source from policy_trials").fetchall() == [("mock",)]
    out = build_report(db, str(tmp_path / "rep"), cfg=cfg)
    pngs = sorted(p.name for p in out.glob("*.png"))
    assert len(pngs) == 20                                  # 10 + bench 11-17 + ledger 18 + loop timing 19 + milestones 20
    summary = (out / "summary.md").read_text()
    assert "MOCK DATA" in summary and "One look vs second look" in summary
    acc = json.loads((out / "01_sorting_accuracy.json").read_text())
    assert acc["source"] == "mock" and acc["tp"] + acc["fn"] + acc["fp"] + acc["tn"] == len(recs)
    pick = json.loads((out / "07_pick_vs_demos.json").read_text())
    assert pick["source"] == "mock"
