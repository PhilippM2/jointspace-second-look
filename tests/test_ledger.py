"""Training ledger: submit -> refresh (duration, model, final loss) -> export -> eval success -> report."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from secondlook.core.config import load_config
from secondlook.eval import ledger
from secondlook.studio import Studio

TASKS = ["Pick up the brick and hold it in front of the side camera."] * 18 + \
        ["Pick up the brick from the tray and hold it in front of the side camera."] * 5 + ["wave"] * 2


class Fake(BaseHTTPRequestHandler):
    state: dict = {}

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        s = self.state
        if self.path == "/api/projects/p1":
            return self._send({"id": "p1", "datasets": [{"id": "d1", "name": "present-25"}]})
        if self.path == "/api/dataset/d1/episodes":
            return self._send([{"episode_index": i, "tasks": [t]} for i, t in enumerate(TASKS)])
        if self.path == "/api/jobs/t1":
            done = s["done"]
            return self._send({"id": "t1", "status": "completed" if done else "running",
                               "start_time": "2026-12-05T10:00:00Z", "end_time": "2026-12-05T10:42:30Z" if done else None})
        if self.path == "/api/projects/p1/models":
            return self._send([{"id": "m0", "train_job_id": "other"}, {"id": "m1", "train_job_id": "t1"}])
        if self.path == "/api/models/m1/metrics":                 # SSE, never closed by the server
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(b"event: issues\ndata: []\n\n")
            for step, loss in ((100, 0.9), (200, 0.31), (300, 0.12)):
                self.wfile.write(f"data: {json.dumps({'step': step, 'train_loss': loss, 'epoch': 1})}\n\n".encode())
            self.wfile.write(b"data: {\"step\": 300, \"val_loss\": 0.2}\n\n")
            self.wfile.flush()
            time.sleep(6)
            return
        return self._send({"detail": "nf"}, 404)


@pytest.fixture
def studio():
    Fake.state = {"done": False}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield Studio(f"http://127.0.0.1:{srv.server_port}"), Fake.state
    srv.shutdown()


def test_scenario_mix_from_task_texts():
    assert ledger.scenario_mix({TASKS[0]: 18, TASKS[20]: 5, "wave": 2, "": 1}) == {
        "plain/surface": 18, "container": 5, "other: wave": 2, "no task text": 1}


def test_metrics_stream_is_read_until_quiet(studio):
    st, _ = studio
    t = time.time()
    rows = st.model_metrics("m1", quiet_s=0.5)
    assert len(rows) == 4 and time.time() - t < 3                   # the server keeps the stream open
    assert ledger.final_loss(rows) == (0.12, "train_loss")
    assert ledger.final_loss([{"step": 1}]) == (None, None)


def test_full_ledger_flow_into_the_report(studio, tmp_path, monkeypatch):
    st, state = studio
    db = str(tmp_path / "l.db")
    payload = {"project_id": "p1", "dataset_id": "d1", "policy": "act", "model_name": "act-25"}
    rid = ledger.record_submit(db, {"id": "t1", "status": "pending"}, payload, st.episodes("d1"), "present-25")
    r = ledger.refresh(db, st)[0]
    assert r["status"] == "running" and r["model_id"] is None and r["final_loss"] is None
    state["done"] = True
    monkeypatch.setattr(st, "model_metrics", lambda mid: Studio.model_metrics(st, mid, quiet_s=0.5))
    r = ledger.refresh(db, st)[0]
    assert r["id"] == rid and r["model_id"] == "m1" and r["duration_s"] == 2550.0
    assert r["final_loss"] == 0.12 and r["loss_note"] == "train_loss" and r["episode_count"] == 25
    assert json.loads(r["scenario_mix"]) == {"plain/surface": 18, "container": 5, "other: wave": 2}
    exp = tmp_path / "exports" / "act-25"
    exp.mkdir(parents=True)
    assert ledger.record_export(db, "m1", str(exp)) == 1
    res = [{"success": i % 5 != 0} for i in range(20)]
    assert ledger.record_success(db, str(exp), "whatever", res, "run-x") == rid
    assert ledger.record_success(db, None, "act-25", res) == rid              # by name too
    assert ledger.record_success(db, None, "nope", res) is None
    from secondlook.eval.report import build_report
    from secondlook.eval.trials import eval_sort
    from secondlook.core.runner import RunOptions
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.camera_check.enabled = False
    eval_sort(cfg, "config/trial_plan.clutter.csv", RunOptions(arm="mock", publish=False, db=db, quiet=True))
    out = build_report(db, str(tmp_path / "rep"), cfg=cfg)
    md = (out / "summary.md").read_text()
    assert "## Training ledger" in md and "| act | present-25 | 25 | plain/surface 18, container 5, other: wave 2 |" in md
    assert "0.1200 (train_loss)" in md and "16/20 (80%)" in md and "2550 s" in md
    data = json.loads((out / "18_ledger_success_vs_demos.json").read_text())
    assert data["act"][0]["episodes"] == 25 and data["act"][0]["k"] == 16


def test_no_runs_says_not_measured(tmp_path):
    from secondlook.eval.report import build_report
    from secondlook.eval.trials import eval_sort
    from secondlook.core.runner import RunOptions
    db = str(tmp_path / "e.db")
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.camera_check.enabled = False
    eval_sort(cfg, "config/trial_plan.clutter.csv", RunOptions(arm="mock", publish=False, db=db, quiet=True))
    out = build_report(db, str(tmp_path / "rep"), cfg=cfg)
    assert json.loads((out / "18_ledger_success_vs_demos.json").read_text())["no_data"].startswith("not measured")
    assert "No training runs recorded." in (out / "summary.md").read_text()
