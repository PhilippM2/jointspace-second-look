"""`inspect all` writes inspect_status.json (running -> done/failed); the dashboard shows it on the training card."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from fastapi.testclient import TestClient

from secondlook.cli import main
from secondlook.inspect_train import status as S

META = {"view": "side", "data": {"counts": {"train_good": 40}}, "roi": None,
        "train_info": {"n_train": 40, "train_s": 12.5},
        "calibration": {"threshold": 0.4321, "margin_norm": 0.08, "method": "val-good p99"},
        "validation": {"auroc": 0.97, "n_good": 20, "n_defect": 10, "at_threshold": {"fn": 1, "fp": 2}},
        "synthetic_defects": True, "int8": {"verdict": "keep FP16"}, "wiggle_check": {"verdict": "PASS"}}


def test_status_file_running_then_done_with_metrics_from_metadata(tmp_path):
    t = [100.0]
    st = S.StatusFile(tmp_path / S.NAME, "side", ["train", "export"], clock=lambda: t[0])
    db = str(tmp_path / "x.db")
    r = S.read_status(db, now=130.0, alive=lambda pid: True)
    assert r["state"] == "running" and r["view"] == "side" and r["elapsed_s"] == 30.0 and r["metrics"] is None
    t[0] = 110.0
    st.step("export", 1)
    assert S.read_status(db, alive=lambda pid: True)["step"] == "export"
    meta = tmp_path / "metadata.json"
    meta.write_text(json.dumps(META))
    t[0] = 160.0
    st.finish(0, meta, ["w1"])
    r = S.read_status(db, now=999.0, alive=lambda pid: False)              # done: elapsed is fixed, pid irrelevant
    assert r["state"] == "done" and r["elapsed_s"] == 60.0 and r["rc"] == 0 and r["warnings"] == ["w1"]
    m = r["metrics"]
    assert m == {"n_train": 40, "train_s": 12.5, "threshold": 0.4321, "margin_norm": 0.08, "auroc": 0.97,
                 "missed": 1, "false_rejects": 2, "n_good": 20, "n_defect": 10, "synthetic_defects": True,
                 "int8": "keep FP16", "wiggle_check": "PASS"}


def test_missing_metrics_stay_null_not_invented(tmp_path):
    st = S.StatusFile(tmp_path / S.NAME, "side", ["train"])
    (tmp_path / "metadata.json").write_text(json.dumps({"view": "side"}))
    st.finish(0, tmp_path / "metadata.json", [])
    m = S.read_status(str(tmp_path / "x.db"))["metrics"]
    assert all(v is None for k, v in m.items() if k != "synthetic_defects") and m["synthetic_defects"] is False
    st.finish(0, tmp_path / "nothing.json", [])
    assert S.read_status(str(tmp_path / "x.db"))["metrics"] is None


def test_running_file_whose_process_is_gone_reads_stopped(tmp_path):
    t = [100.0]
    st = S.StatusFile(tmp_path / S.NAME, "side", ["train"], clock=lambda: t[0])
    t[0] = 140.0
    st.step("train", 0)
    r = S.read_status(str(tmp_path / "x.db"), now=500.0, alive=lambda pid: False)
    assert r["state"] == "stopped" and "gone" in r["error"] and r["elapsed_s"] == 40.0


def test_no_file_reads_none(tmp_path):
    assert S.read_status(str(tmp_path / "x.db"))["state"] == "none"


def test_own_pid_is_alive():
    assert S._alive(os.getpid()) and not S._alive(None)


# ---- the real `inspect all` command with the heavy steps replaced

class FakePipeline:
    fail_on = None

    def __init__(self, cfg, view, data, work, train_py):
        self.model_dir = Path(os.environ["FAKE_MODEL_DIR"])
        self.crops = SimpleNamespace(root=self.model_dir / "crops")
        self.v = SimpleNamespace(precision="FP16")
        self.seen = []

    def _step(self, name):
        if FakePipeline.fail_on == name:
            raise RuntimeError(f"{name} broke")

    def train(self):
        self._step("train")
        return {"n_train": 40, "train_s": 12.5}

    def export(self):
        self._step("export")
        return {"export_s": 1.0, "outputs": []}

    def calibrate_and_test(self, prec):
        self._step("calibrate")
        return {"threshold": 0.43, "margin_norm": 0.08, "method": "m"}, {}

    def write(self, cal, tst):
        (self.model_dir / "metadata.json").write_text(json.dumps(META))

    def quantize(self, devices):
        return {"verdict": "keep FP16", "status": "ok"}


@pytest.fixture
def fake_inspect(tmp_path, monkeypatch):
    from secondlook.inspect_train import bench, calibrate, pipeline
    from secondlook.inspect_train import cli as icli
    monkeypatch.setattr(icli, "summary_table", lambda meta: "")     # needs the full metadata of a real run
    model = tmp_path / "model"
    model.mkdir()
    monkeypatch.setenv("FAKE_MODEL_DIR", str(model))
    monkeypatch.setattr(pipeline, "Pipeline", FakePipeline)
    monkeypatch.setattr(calibrate, "wiggle_check", lambda *a, **k: {"band_lower_edge": 0.4, "precision": "FP16",
                                                                     "poses": {}, "verdict": "PASS"})
    monkeypatch.setattr(bench, "run_bench", lambda *a, **k: [])
    monkeypatch.setattr(bench, "store", lambda rows, db: None)
    monkeypatch.setattr(bench, "table", lambda rows: "")
    monkeypatch.setattr(bench, "recommend", lambda rows, use: None)
    d = yaml.safe_load(open("config/cell.sim.yaml"))
    d["logging"]["db"] = str(tmp_path / "runs" / "s.db")
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(yaml.safe_dump(d))
    FakePipeline.fail_on = None
    yield cfgp, tmp_path / "runs" / S.NAME
    FakePipeline.fail_on = None


def _run(cfgp, tmp_path):
    return main(["--config", str(cfgp), "inspect", "all", "--view", "side", "--devices", "CPU",
                 "--work", str(tmp_path / "w")])


def test_inspect_all_writes_done_with_metrics(fake_inspect, tmp_path):
    cfgp, sp = fake_inspect
    assert _run(cfgp, tmp_path) == 0
    d = json.loads(sp.read_text())
    assert d["state"] == "done" and d["view"] == "side" and d["step"] == "bench" and d["step_index"] == 5
    assert d["metrics"]["auroc"] == 0.97 and d["metrics"]["n_train"] == 40 and d["rc"] == 0


def test_inspect_all_writes_failed_when_a_step_raises(fake_inspect, tmp_path):
    cfgp, sp = fake_inspect
    FakePipeline.fail_on = "export"
    assert _run(cfgp, tmp_path) == 1                                  # main() reports RuntimeError as exit 1
    d = json.loads(sp.read_text())
    assert d["state"] == "failed" and d["step"] == "export" and "export broke" in d["error"]


def test_single_steps_do_not_touch_the_status_file(fake_inspect, tmp_path):
    cfgp, sp = fake_inspect
    main(["--config", str(cfgp), "inspect", "train", "--view", "side", "--devices", "CPU", "--work", str(tmp_path / "w")])
    assert not sp.exists()


def test_dashboard_endpoint_serves_the_status(fake_inspect, tmp_path):
    from secondlook.core.config import load_config
    from secondlook.dash.server import make_app
    cfgp, sp = fake_inspect
    _run(cfgp, tmp_path)
    cfg = load_config(str(cfgp))
    with TestClient(make_app(cfg, subscribe=False)) as c:
        r = c.get("/api/inspect_status").json()
    assert r["state"] == "done" and r["metrics"]["missed"] == 1 and r["elapsed_s"] is not None
