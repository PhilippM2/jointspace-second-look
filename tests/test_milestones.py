"""Job B 5: milestones store a snapshot of the measured numbers; list shows them; the report charts them."""
import json
import sqlite3
import time

from secondlook.core.config import load_config
from secondlook.core.runner import RunOptions, run
from secondlook.eval import milestones as M
from secondlook.logging.db import connect
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)


def _db(tmp_path):
    db = str(tmp_path / "m.db")
    con = connect(db)
    t = time.time()
    con.execute("INSERT INTO benchmarks (t_wall, host, view, precision, device, device_name, mode, median_ms, p95_ms, "
                "session) VALUES (?,?,?,?,?,?,?,?,?,?)", (t, "h", "side", "FP16", "CPU", "cpu", "single", 40.0, 45.0, "s1"))
    con.execute("INSERT INTO benchmarks (t_wall, host, view, precision, device, device_name, mode, median_ms, p95_ms, "
                "session) VALUES (?,?,?,?,?,?,?,?,?,?)", (t, "h", "side", "INT8", "GPU", "igpu", "single", 12.0, 15.0, "s1"))
    for st, sec in (("cold", 9.0), ("cached", 4.0), ("cached", 5.0)):
        con.execute("INSERT INTO startup_bench (session, t_wall, host, arm, state, run, seconds) VALUES (?,?,?,?,?,?,?)",
                    ("a", t, "h", "mock", st, 1, sec))
    con.execute("INSERT INTO loop_timing (run_id, t_wall, kind, label, json) VALUES (?,?,?,?,?)",
                (None, t, "loadbench", "front end closed, models on", json.dumps(
                    {"front_end": "closed", "models": "on", "policy_latency": {"median_ms": 80.0, "p99_ms": 99.0, "n": 50}})))
    con.commit()
    return db


def test_snapshot_takes_every_measure_or_says_why_not(tmp_path):
    db = str(tmp_path / "empty.db")
    snap = M.snapshot(db)
    assert set(snap["not_measured"]) == {"inspection", "policy", "cycle", "energy", "busy", "time_to_ready", "sorting"}
    assert all(v is None for v in M.values(snap).values())

    db = _db(tmp_path)
    cfg = load_config(CELL)
    from secondlook.eval.plan import load_plan
    from secondlook.eval.trials import eval_sort
    eval_sort(cfg, "config/trial_plan.example.csv", RunOptions(arm="mock", publish=False, db=db, quiet=True, control=False))
    snap = M.snapshot(db)
    v = M.values(snap)
    assert v["inspection_ms"] == 12.0 and v["policy_ms"] == 80.0 and v["ready_s"] == 4.5
    assert v["cycle_s"] > 0 and 0 <= v["accuracy"] <= 100 and v["escaped"] is not None
    assert snap["sorting"]["n"] == len(load_plan("config/trial_plan.example.csv"))
    assert snap["run"]["source"] == "mock" and "energy" in snap["not_measured"]       # mock: no energy, said why
    assert v["cpu_busy"] is not None and 0 <= v["cpu_busy"] <= 100                    # /proc/stat over the run


def test_add_list_change_and_report_chart(tmp_path, capsys):
    db = _db(tmp_path)
    M.add(db, "baseline")
    con = sqlite3.connect(db)
    con.execute("UPDATE benchmarks SET median_ms = 8.0 WHERE device = 'GPU'")
    con.commit()
    M.add(db, "int8 on igpu")
    ms = M.rows(db)
    assert [m["name"] for m in ms] == ["baseline", "int8 on igpu"] and ms[0]["git_commit"]
    c = M.change(ms, "inspection_ms")
    assert (c["start"], c["latest"], c["change"]) == (12.0, 8.0, -4.0)
    assert M.change(ms, "accuracy")["n"] == 0                                         # no evaluation in this db
    from secondlook.cli import build_parser
    a = build_parser().parse_args(["milestone", "list", "--db", db])
    assert a.func(a) == 0
    out = capsys.readouterr().out
    assert "| baseline |" in out and "12.0 ms (baseline) -> 8.0 ms (int8 on igpu), change -4.00" in out
    assert "not measured" in out
    import sys

    from secondlook.eval import loopcharts, report
    name = M.chart(tmp_path, ms, loopcharts.helpers_from(sys.modules[report.__name__]))
    d = json.loads((tmp_path / f"{name}.json").read_text())
    assert name == "20_milestones" and d["values"]["inspection_ms"] == [12.0, 8.0]
    assert (tmp_path / "20_milestones.png").exists()


def test_run_loop_timing_records_cpu_busy(tmp_path):
    db = tmp_path / "r.db"
    run(load_config(CELL), RunOptions(arm="mock", bricks=2, publish=False, db=str(db), quiet=True,
                                                    control=False))
    d = json.loads(sqlite3.connect(db).execute("SELECT json FROM loop_timing").fetchone()[0])
    assert d["cpu_busy"] is None or 0.0 <= d["cpu_busy"] <= 1.0
