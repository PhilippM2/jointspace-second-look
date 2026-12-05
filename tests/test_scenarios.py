"""Scenarios: trial-plan column, mock case per scenario, and the loop's behaviour (never refuse before trying)."""
import sqlite3

import pytest

from secondlook.core.config import SCENARIOS, load_config
from secondlook.core.decision import decide
from secondlook.core.events import ListSink
from secondlook.core.runner import RunOptions, run
from secondlook.eval.plan import load_plan
from secondlook.eval.trials import eval_policy, eval_sort
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)

PLAN = "config/trial_plan.scenarios.csv"


def _cfg(tmp_path):
    cfg = load_config(CELL)
    cfg.logging.db, cfg.logging.media_dir = str(tmp_path / "s.db"), str(tmp_path / "m")
    cfg.camera_check.enabled = False
    return cfg


def _plan(tmp_path, rows):
    p = tmp_path / "p.csv"
    p.write_text("trial,brick_id,truth,defect_face,cell,seen,scenario,note\n"
                 + "\n".join(f"{i + 1},B{i + 1},{r}" for i, r in enumerate(rows)) + "\n")
    return str(p)


def test_plans_load_with_scenarios_and_the_legacy_distractor_column(tmp_path):
    plan = load_plan(PLAN)
    assert {t.scenario for t in plan} == set(SCENARIOS)
    assert all(t.defective and t.defect_face is None for t in plan if t.scenario == "foreign_item")
    assert all(t.scenario == "distractor" and t.note for t in load_plan("config/trial_plan.clutter.csv"))
    assert {t.scenario for t in load_plan("config/trial_plan.example.csv")} == {"plain"}
    old = tmp_path / "old.csv"
    old.write_text("trial,brick_id,truth,defect_face,cell,seen,distractor\n1,B1,good,,A1,yes,screw\n2,B2,good,,A2,no,\n")
    assert [(t.scenario, t.note) for t in load_plan(old)] == [("distractor", "screw"), ("plain", None)]
    bad = tmp_path / "bad.csv"
    bad.write_text("trial,brick_id,truth,defect_face,cell,seen,scenario\n1,B1,good,,A1,yes,lava\n")
    with pytest.raises(ValueError, match="scenario must be one of"):
        load_plan(bad)


def test_container_skips_the_top_look_and_needs_one_face_fewer(tmp_path):
    cfg = _cfg(tmp_path)
    sink = ListSink()
    recs = eval_sort(cfg, _plan(tmp_path, ["good,,B2,yes,container,tray", "good,,B2,yes,plain,"]),
                     RunOptions(arm="mock", publish=False, db=cfg.logging.db, quiet=True, control=False))
    box, plain = recs
    assert box.top_skipped and "container" in box.top_skipped and box.faces_required == 2
    assert box.looks[0].skipped and box.looks[0].view == "top" and box.looks[0].score is None
    assert box.verdict == "GOOD" and set(box.face_scores) == {"front", "back"}      # verdict from the held looks
    assert plain.top_skipped is None and plain.faces_required == 3
    con = sqlite3.connect(cfg.logging.db)
    assert con.execute("SELECT faces_required, top_skipped IS NOT NULL, scenario FROM bricks ORDER BY brick").fetchall() \
        == [(2, 1, "container"), (3, 0, "plain")]
    assert con.execute("SELECT skipped FROM looks WHERE brick=1 AND idx=1").fetchone()[0]


def test_foreign_item_is_picked_inspected_and_rejected_as_not_a_known_good_brick(tmp_path):
    cfg = _cfg(tmp_path)
    recs = eval_sort(cfg, _plan(tmp_path, ["defective,,B2,yes,foreign_item,bottle cap"]),
                     RunOptions(arm="mock", publish=False, db=cfg.logging.db, quiet=True, control=False))
    r = recs[0]
    assert r.verdict == "REVIEW" and r.reason.startswith("not a known brick")            # bins: 3 (default)
    stages = [s for s, _ in r.stages]
    assert stages[0] == "look_top" and "pick" in stages and "place" in stages               # tried, not refused
    (tmp_path / "two").mkdir()
    cfg2 = _cfg(tmp_path / "two")
    cfg2.bins = 2
    r2 = eval_sort(cfg2, _plan(tmp_path / "two", ["defective,,B2,yes,foreign_item,bottle cap"]),
                   RunOptions(arm="mock", publish=False, db=cfg2.logging.db, quiet=True, control=False))[0]
    assert r2.verdict == "DEFECTIVE" and r2.reason.startswith("not a known good brick")    # bins: 2, as before


def test_failed_pick_stops_with_operator_needed(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.mock.pick_fail_rate = 1.0
    sink = ListSink()
    recs = run(cfg, RunOptions(arm="mock", bricks=5, publish=False, db=cfg.logging.db, quiet=True, control=False),
               extra_sinks=[sink])
    assert len(recs) == 1 and recs[0].verdict == "ABORTED"
    assert recs[0].reason.startswith("Could not pick, operator needed") and recs[0].regrasps == cfg.decision.max_regrasps
    al = [e.data for e in sink.events if e.type == "alert" and e.data.get("kind") == "pick_failed"]
    assert al and al[0]["message"].startswith("Could not pick, operator needed")
    ops = [e.data for e in sink.events if e.type == "alert" and e.data.get("kind") == "operator"]
    assert ops[-1]["message"] == "Could not pick, operator needed"
    assert sink.of("run_finished")[0].data["status"] == "stopped"


def test_multi_auto_cycle_runs_until_the_top_view_is_empty(tmp_path):
    cfg = _cfg(tmp_path)
    sink = ListSink()
    p = _plan(tmp_path, ["good,,A1,yes,multi,", "defective,studs,A2,yes,multi,", "good,,A3,yes,multi,"])
    from secondlook.eval.plan import load_plan as lp
    trials = lp(p)
    opts = RunOptions(arm="mock", bricks=0, publish=False, db=cfg.logging.db, quiet=True, control=False,
                      plan_faces=[t.defect_face for t in trials], plan_scenarios=[t.scenario for t in trials])
    recs = run(cfg, opts, extra_sinks=[sink])                    # bricks=0: no limit, the table decides
    assert len(recs) == 3
    empty = [e.data for e in sink.events if e.type == "alert" and e.data.get("kind") == "top_empty"]
    assert len(empty) == 1 and empty[0]["message"].startswith("Top view empty")
    assert sink.of("run_finished")[0].data["status"] == "finished"


def test_every_scenario_runs_in_mock_and_the_report_splits_by_scenario(tmp_path):
    cfg = _cfg(tmp_path)
    db = cfg.logging.db
    recs = eval_sort(cfg, PLAN, RunOptions(arm="mock", publish=False, db=db, quiet=True, control=False))
    assert len(recs) == len(load_plan(PLAN))
    assert {r.scenario for r in recs} == set(SCENARIOS)
    assert all(r.verdict == "REVIEW" for r in recs if r.scenario == "foreign_item")
    eval_policy(cfg, PLAN, "mock", "act-50", 50, db, seed=1)
    con = sqlite3.connect(db)
    assert {r[0] for r in con.execute("SELECT scenario FROM policy_trials")} == set(SCENARIOS)
    from secondlook.eval.report import build_report
    build_report(db, str(tmp_path / "rep"))
    md = next((tmp_path / "rep").rglob("summary.md")).read_text()
    sec = md.split("## Per scenario")[1].split("\n## ")[0]
    assert "(MOCK DATA)" in sec and all(f"| {x} |" in sec for x in SCENARIOS)
    assert "| container |" in sec and "2 of 2" in sec.split("| container |")[1].split("\n")[0]


def test_decide_is_unchanged_a_skipped_look_is_never_given_to_it():
    import inspect

    import secondlook.core.decision as D
    assert "skipped" not in inspect.getsource(D) and decide.__module__ == "secondlook.core.decision"


def test_brick_lost_on_the_way_reports_goes_home_and_continues(tmp_path):
    from secondlook.core.config import load_config
    from secondlook.core.events import ListSink
    from secondlook.core.runner import RunOptions, run
    cfg = load_config(CELL)
    cfg.logging.db, cfg.logging.media_dir = str(tmp_path / "l.db"), str(tmp_path / "m")
    cfg.mock.lose_rate, cfg.mock.pick_fail_rate = 0.4, 0.0
    cfg.camera_check.enabled = False
    sink = ListSink()
    recs = run(cfg, RunOptions(arm="mock", bricks=10, publish=False, db=cfg.logging.db, quiet=True, control=False),
               extra_sinks=[sink])
    lost = [r for r in recs if r.verdict == "LOST"]
    assert len(recs) == 10 and lost and len(lost) < 10                       # reported, and the run went on
    assert all(r.reason.startswith("Brick lost") for r in lost)
    al = [e.data for e in sink.events if e.type == "alert" and e.data.get("kind") == "brick_lost"]
    assert len(al) == len(lost) and al[0]["message"].startswith("Brick lost")
    for r in lost:                                                            # arm sent home after the loss
        assert r.stages[-1][0] == "home" and not any(n.startswith("drop") for n, _ in r.stages)


def test_tilted_and_occluded_in_the_mock():
    from secondlook.core.config import SCENARIOS, TOP_BLOCKED
    assert {"tilted", "occluded"} <= set(SCENARIOS) and "occluded" in TOP_BLOCKED


def test_bins_mapping_leaves_decide_alone_and_bins_2_is_exactly_as_before():
    """Job B 1: only an unsure-after-re-looks or unknown item changes bin, and only with bins: 3."""
    from secondlook.core.bins import final_bin, outcomes
    T, m, fs = 0.5, 0.08, 0.9
    unsure = "the front face is still unsure after 3 look(s) (median 0.48); reject by default"
    assert final_bin("DEFECTIVE", 0.48, unsure, 3, T, m, fs) == ("REVIEW", unsure.replace("; reject by default", "") + "; to review")
    assert final_bin("DEFECTIVE", 0.48, unsure, 2, T, m, fs) == ("DEFECTIVE", unsure)
    assert final_bin("DEFECTIVE", 0.95, "clear defect", 3, T, m, fs)[0] == "REVIEW"            # not a known brick
    assert final_bin("DEFECTIVE", 0.95, "clear defect", 2, T, m, fs) == ("DEFECTIVE", "not a known good brick (clear defect)")
    assert final_bin("DEFECTIVE", 0.70, "clear defect", 3, T, m, fs) == ("DEFECTIVE", "clear defect")
    assert final_bin("GOOD", 0.45, "all clean", 3, T, m, fs) == ("GOOD", "all clean")              # GOOD never moves
    rows = [{"verdict": v, "truth_defective": t} for v, t in
            [("GOOD", True), ("REVIEW", True), ("DEFECTIVE", True), ("DEFECTIVE", False), ("GOOD", False), ("REVIEW", False)]]
    o = outcomes(rows)
    assert (o["escaped"].k, o["escaped"].n, o["false_reject"].k, o["false_reject"].n, o["review"].k, o["review"].n,
            o["caught"].k) == (1, 3, 1, 3, 2, 6, 2)
    assert o["review"].lo <= o["review"].p <= o["review"].hi


def test_three_bins_need_the_review_waypoints(tmp_path):
    from secondlook.arm.waypoints import Waypoints
    wp = Waypoints.load("config/waypoints.sim.yaml")
    assert wp.missing("scripted", 3) == [] and wp.missing("scripted", 2) == []
    del wp.poses["drop_review"]
    assert wp.missing("scripted", 3) == ["drop_review"] and wp.missing("scripted", 2) == []
