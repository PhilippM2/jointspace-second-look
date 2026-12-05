"""Start-to-first-action time, cold and with the model cache (startup-bench), in the DB and the report."""
import sqlite3
import time
from pathlib import Path

import pytest

from secondlook.core.config import load_config
from secondlook.core.events import ListSink
from secondlook.core.runner import RunOptions, process_start_wall, run
from secondlook.eval.report import startup_section
from secondlook.eval.startup import latest, run_bench, summary


def test_process_start_is_before_now():
    t0 = process_start_wall()
    assert t0 is not None and time.time() - 3600 * 24 < t0 < time.time()


def test_startup_only_run_emits_the_time_and_does_one_action(tmp_path):
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.logging.db, cfg.logging.media_dir = str(tmp_path / "s.db"), str(tmp_path / "m")
    sink = ListSink()
    recs = run(cfg, RunOptions(arm="mock", bricks=5, publish=False, db=cfg.logging.db, quiet=True, control=False,
                               startup_only=True), extra_sinks=[sink])
    assert recs == []
    st = sink.of("startup")[0].data
    assert st["seconds"] > 0 and st["first_action_wall"] > st["process_start_wall"] and st["arm"] == "mock"
    assert sink.of("run_finished")[0].data["status"] == "startup_only"
    eb = sink.of("energy_baseline")[0].data
    assert not eb["measured"] and "startup-only" in eb["why"]                  # no 30 s baseline before it


def test_bench_cold_then_cached_is_stored_and_reported(tmp_path):
    db = str(tmp_path / "b.db")
    lines = []
    rows = run_bench("tests/fixtures/cell.yaml", "mock", "mock", 1, db=db, work=str(tmp_path / "w"), out=lines.append)
    assert [r["state"] for r in rows] == ["cold", "cached"] and all(r["seconds"] > 0 for r in rows)
    assert lines[-1].startswith("start to first action: cold ")
    got = latest(db)
    assert len(got) == 2 and got[0]["host"]
    sec = "\n".join(startup_section(db))
    assert "## Start to first action" in sec and "| cold | 1 |" in sec and "| cached | 1 |" in sec
    assert "not measured" in "\n".join(startup_section(str(tmp_path / "none.db")))
    assert summary([]) == "start to first action: not measured"


@pytest.mark.skipif(not Path("models/side/model_int8.xml").is_file(), reason="no trained side model here")
def test_bench_with_openvino_fills_the_cold_cache_and_the_cached_run_compiles_faster(tmp_path):
    rows = run_bench("tests/fixtures/cell.yaml", "mock", "model", 1, views="side", frames="data/side/test/good",
                     db=str(tmp_path / "b.db"), work=str(tmp_path / "w"), out=lambda *_: None)
    cold, cached = rows
    assert any((tmp_path / "w" / "ov_cache_cold0").iterdir())                      # the cold run filled it
    assert cold["models"]["side"]["compile_s"] > cached["models"]["side"]["compile_s"]
    con = sqlite3.connect(tmp_path / "b.db")
    assert con.execute("SELECT COUNT(*) FROM startup_bench").fetchone()[0] == 2


def test_policy_gets_the_openvino_cache_dir(tmp_path, monkeypatch):
    """physicalai's InferenceModel passes extra kwargs to the OpenVINO adapter's compile config."""
    import physicalai.config as pc

    from secondlook.arm import policy as P
    seen = {}
    import secondlook.arm.export as E
    monkeypatch.setattr(E, "validate", lambda d: type("I", (), {"root": tmp_path, "takes_text": False})())
    (tmp_path / "runtime.yaml").write_text(
        "init_args:\n  cameras: {}\n  action_source:\n    class_path: x.Y\n    init_args:\n      model:\n"
        "        class_path: physicalai.inference.InferenceModel\n        init_args: {export_dir: exports/openvino}\n")
    monkeypatch.setattr(pc, "instantiate", lambda c: seen.setdefault("src", c))
    P.load_runtime_parts(tmp_path, "CPU", cache_dir=tmp_path / "c" / "policy")
    m = seen["src"]["init_args"]["model"]["init_args"]
    assert m["CACHE_DIR"] == str((tmp_path / "c" / "policy").resolve()) and m["device"] == "CPU"
    import inspect

    from physicalai.inference.adapters.openvino import OpenVINOAdapter
    src = inspect.getsource(OpenVINOAdapter.load)
    assert "_compile_config(self.device, self.config)" in src      # the kwargs reach compile_model
