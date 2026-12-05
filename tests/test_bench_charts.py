"""Benchmark charts in `secondlook report`: drawn from measured rows, labelled by source, "not measured" otherwise."""
import json
import sqlite3

import pytest

from secondlook.core.config import load_config
from secondlook.core.runner import RunOptions
from secondlook.eval.benchcharts import BENCH_CHARTS, source_label
from secondlook.eval.report import build_report
from secondlook.eval.trials import eval_sort
from secondlook.inspect_train.bench import BenchRow, store
from secondlook.eval import startup


def _sorted_run(tmp_path):
    db = str(tmp_path / "b.db")
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.camera_check.enabled = False
    eval_sort(cfg, "config/trial_plan.clutter.csv", RunOptions(arm="mock", publish=False, db=db, quiet=True))
    return cfg, db


def _bench(db, host="evbox"):
    rows = []
    for prec, base in (("FP16", 120.0), ("INT8", 60.0)):
        for mode in ("single", "sustained", "concurrent"):
            r = BenchRow("side", "m.xml", prec, "CPU", "Intel CPU", mode=mode, cold_compile_s=0.5,
                         cached_compile_s=0.1, median_ms=base * (1.3 if mode == "concurrent" else 1),
                         p95_ms=base * 1.2 * (1.3 if mode == "concurrent" else 1), n_iter=50,
                         energy_j=base / 100, power_w=18.5, samples_ms=[base + i % 7 for i in range(50)])
            if mode == "sustained":
                r.peak_temp_c, r.duration_s, r.throughput_change = 88.0, 100.0, -0.04
            rows.append(r)
    import secondlook.inspect_train.bench as B
    orig = B.socket.gethostname
    B.socket.gethostname = lambda: host
    try:
        store(rows, db)
    finally:
        B.socket.gethostname = orig
    startup.store([{"session": "s1", "t_wall": 1.0, "host": host, "arm": "mock", "inspect": "model", "state": s,
                    "run": 1, "seconds": v, "models": {}, "policy": None} for s, v in (("cold", 9.0), ("cached", 4.0))],
                  db)


def test_every_bench_chart_is_drawn_and_labelled_with_its_host(tmp_path):
    cfg, db = _sorted_run(tmp_path)
    _bench(db, "evbox")
    con = sqlite3.connect(db)
    con.execute("UPDATE bricks SET energy_j = 40 + brick, energy_net_j = 10 + brick")
    con.commit()
    cfg.event_host = "evbox"
    out = build_report(db, str(tmp_path / "rep"), cfg=cfg)
    for name, _, _ in BENCH_CHARTS:
        data = json.loads((out / f"{name}.json").read_text())
        assert (out / f"{name}.png").is_file() and "no_data" not in data, name
    s = (out / "summary.md").read_text()
    assert "MEASURED on the event laptop (evbox)" in s and "| no, new | drawn |" in s
    assert json.loads((out / "11_latency_distribution.json").read_text())["rows"][0]["samples_ms"][:2] == [120.0, 121.0]
    pair = json.loads((out / "17_alone_vs_policy.json").read_text())["pairs"][0]
    assert pair["policy_median_ms"] > pair["alone_median_ms"]
    assert json.loads((out / "15_cold_vs_cached.json").read_text())["startup"]["median_s"] == {"cold": 9.0, "cached": 4.0}
    from PIL import Image
    assert Image.open(out / "11_latency_distribution.png").size == (1600, 900)          # slide size, 16:9


def test_missing_numbers_say_not_measured_with_the_reason(tmp_path):
    cfg, db = _sorted_run(tmp_path)
    out = build_report(db, str(tmp_path / "rep"), cfg=cfg)
    for name in ("11_latency_distribution", "12_energy_per_inference", "14_peak_temperature", "17_alone_vs_policy"):
        why = json.loads((out / f"{name}.json").read_text())["no_data"]
        assert why.startswith("not measured:"), (name, why)
    assert "inspect bench" in json.loads((out / "17_alone_vs_policy.json").read_text())["no_data"]


@pytest.mark.parametrize("hosts,event,mock,expect", [
    ({"a"}, "a", False, "MEASURED on the event laptop (a)"),
    ({"dev"}, "a", False, "LAPTOP DATA: dev, not the event machine"),
    ({"dev"}, None, False, "LAPTOP DATA: dev, event_host not set in cell.yaml"),
    ({"a"}, "a", True, "MOCK DATA")])
def test_source_label(hosts, event, mock, expect):
    assert source_label(hosts, event, mock) == expect
