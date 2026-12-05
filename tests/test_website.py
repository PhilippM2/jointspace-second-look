"""Job C: the website is served at /, the classic page at /classic; read-only endpoints; the command box."""
import os

import pytest
from fastapi.testclient import TestClient

from secondlook.core.config import load_config
from secondlook.dash import assist
from secondlook.dash.server import WEB, make_app


@pytest.fixture()
def client(tmp_path):
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.logging.db = str(tmp_path / "w.db")
    return TestClient(make_app(cfg, subscribe=False, control_timeout_s=0.2))


def test_site_pages_classic_and_assets(client):
    assert (WEB / "index.html").is_file(), "run `npm run build` in web/ (the built site is committed)"
    r = client.get("/")
    assert r.status_code == 200 and '<div id="root">' in r.text
    for p in ("command", "inspector", "flow", "twin", "processors", "alerts", "analytics", "training", "history"):
        assert client.get(f"/{p}").status_code == 200
    assert client.get("/nope").status_code == 404
    c = client.get("/classic")
    assert c.status_code == 200 and '<div id="root">' not in c.text
    js = [ln.split('"')[1] for ln in r.text.split() if ln.startswith('src="/assets/')]
    assert js and client.get(js[0]).status_code == 200
    # nothing loads from the internet at run time
    body = r.text + client.get(js[0]).text
    assert "fonts.googleapis" not in body and "cdn." not in body


def test_read_only_endpoints_on_an_empty_db(client):
    m = client.get("/api/meta").json()
    assert m["bins"] == 3 and m["level"] and "stop" in m["commands"]
    h = client.get("/api/history").json()
    assert h["milestones"] == [] and all(x["n"] == 0 for x in h["measures"])
    assert client.get("/api/runs").json() == {"runs": []}
    lad = client.get("/api/ladder").json()
    assert [lv["level"] for lv in lad["levels"]][0] == "L0"


@pytest.mark.parametrize("text,und", [
    ("stop", "stop()"), ("Start", "start()"), ("finish after brick", "finish()"), ("sort one brick", "sort_one()"),
    ("analyze now", "analyze()"), ("analyze side", 'analyze(view="side")'), ("reset", "reset()"),
    ("show brick 12", "show_brick(brick=12)"), ("why was brick 23 rejected", "explain_brick(brick=23)"),
    ("explain brick 23", "explain_brick(brick=23)"), ("open page history", 'open_page(page="history")'),
    ("open digital twin", 'open_page(page="twin")'),
    ('run policy instruction "pick up the red brick"', 'instruction(text="pick up the red brick")'),
])
def test_local_commands(text, und):
    r = assist.handle(text, db="/nonexistent.db", live_bricks=[], use_model=False)
    assert r.get("understood") == und and r["via"] == "local", r


def test_unknown_text_without_key_says_so(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    r = assist.handle("please tidy the table", db="/nonexistent.db", live_bricks=[])
    assert "error" in r and r["via"] == "none" and "command" not in r


def test_model_answers_are_validated_and_never_stop(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-key")
    monkeypatch.setattr(assist, "model_available", lambda: True)
    for raw, ok in (({"command": "stop"}, False), ({"command": "move_arm", "brick": None}, False),
                    ({"command": "explain_brick", "brick": "23"}, False), ({"command": "open_page", "page": "x"}, False),
                    ({"command": "sort_one", "brick": None, "page": None, "view": None, "text": None}, True)):
        monkeypatch.setattr(assist, "ask_model", lambda t, raw=raw: (raw, ""))
        r = assist.handle("could you do the thing", db="/nonexistent.db", live_bricks=[])
        assert ("command" in r) == ok, (raw, r)
        if ok:
            assert r["via"] == "claude" and r["understood"] == "sort_one()"


def test_key_never_reaches_the_browser(client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-SECRET-test")
    monkeypatch.setattr(assist, "ask_model", lambda t: (None, "offline"))
    for r in (client.get("/api/ask/info"), client.post("/api/ask", json={"text": "do something odd"}),
              client.get("/api/meta"), client.get("/")):
        assert "SECRET" not in r.text


def test_explain_reads_the_stored_reason():
    live = [{"brick": 23, "verdict": "DEFECTIVE", "reason": "clear defect on the studs face (0.91 >= 0.58)",
             "looks": [{"index": 0, "view": "side", "face": "studs", "score": 0.91}]}]
    r = assist.handle("why was brick 23 rejected", db="/nonexistent.db", live_bricks=live, use_model=False)
    assert r["found"] and "studs" in r["answer"] and "0.910" in r["answer"]
    r = assist.handle("explain brick 99", db="/nonexistent.db", live_bricks=live, use_model=False)
    assert r["found"] is False


def test_control_forwards_view(client, monkeypatch):
    seen = {}
    from secondlook.core import control
    monkeypatch.setattr(control, "request", lambda ep, cmd, args, timeout_s: seen.update(cmd=cmd, args=args) or {"ok": True})
    assert client.post("/api/control/analyze", json={"view": "side"}).json()["ok"]
    assert seen == {"cmd": "analyze", "args": {"view": "side"}}
    _ = os


def test_brick_and_models_endpoints(tmp_path):
    from secondlook.core.runner import RunOptions, run
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.logging.db = str(tmp_path / "b.db")
    run(cfg, RunOptions(arm="mock", bricks=2, publish=False, db=cfg.logging.db, quiet=True, control=False))
    c = TestClient(make_app(cfg, subscribe=False))
    lst = c.get("/api/bricks").json()
    assert [b["brick"] for b in lst["bricks"]] == [1, 2]
    b = c.get("/api/brick/2").json()
    assert b["found"] and b["looks"] and b["stages"] and b["verdict"] in ("GOOD", "DEFECTIVE", "REVIEW", "ABORTED")
    assert c.get("/api/brick/99").json()["found"] is False
    ms = c.get("/api/models").json()["models"]
    assert {m["view"] for m in ms} == {v.name for v in cfg.views if v.enabled}


def test_placement_and_loadbench_endpoints(tmp_path):
    import json as _json
    import time as _time

    from secondlook.logging.db import connect
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.logging.db = str(tmp_path / "p.db")
    con = connect(cfg.logging.db)
    t = _time.time()
    side = next(v for v in cfg.views if v.name == "side")
    other = "GPU" if side.device != "GPU" else "CPU"
    for dev, med in ((side.device, 50.0), (other, 20.0)):
        con.execute("INSERT INTO benchmarks (t_wall, host, view, precision, device, device_name, mode, median_ms, p95_ms, "
                    "session, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?)", (t, "h", "side", side.precision, dev, dev, "single", med,
                                                                        med + 5, "s1", ""))
    con.execute("INSERT INTO loop_timing (run_id, t_wall, kind, label, json) VALUES (?,?,?,?,?)",
                (None, t, "loadbench", "front end closed, models on",
                 _json.dumps({"loops": {"scripted": {"n": 10, "median_ms": 20.0, "p99_ms": 22.0}}})))
    con.commit()
    c = TestClient(make_app(cfg, subscribe=False))
    v = next(x for x in c.get("/api/placement").json()["views"] if x["view"] == "side")
    assert v["advice"] == "move" and v["best"]["device"] == other and v["current"]["p95_ms"] == 55.0
    cases = c.get("/api/loadbench").json()["cases"]
    assert cases[0]["label"] == "front end closed, models on" and cases[0]["loops"]["scripted"]["p99_ms"] == 22.0


def test_analytics_endpoint(tmp_path):
    from secondlook.logging.db import connect
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.logging.db = str(tmp_path / "a.db")
    con = connect(cfg.logging.db)
    con.execute("INSERT INTO runs (run_id, started_wall, source, kind) VALUES ('r1', 1.0, 'mock', 'sort')")
    for i, (v, t) in enumerate([("GOOD", 0), ("GOOD", 0), ("DEFECTIVE", 1), ("GOOD", 1), ("REVIEW", 0)]):
        con.execute("INSERT INTO bricks (run_id, brick, verdict, truth_defective) VALUES ('r1', ?, ?, ?)", (i, v, t))
    con.commit()
    d = TestClient(make_app(cfg, subscribe=False)).get("/api/analytics").json()
    r = d["runs"][0]
    assert d["last_truth_run"] == "r1" and r["accuracy"]["k"] == 3 and r["accuracy"]["n"] == 5
    assert r["escaped"]["k"] == 1 and r["false_reject"]["k"] == 0 and r["review"]["k"] == 1
    assert len(d["last_truth_bricks"]) == 5 and d["pick"] == []


def test_training_endpoint(tmp_path):
    import json as _json
    from secondlook.logging.db import connect
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.logging.db = str(tmp_path / "t.db")
    con = connect(cfg.logging.db)
    con.execute("INSERT INTO training_runs (t_wall, policy, dataset_name, episode_count, scenario_mix, status, payload_json) "
                "VALUES (1, 'act', 'plain_a', 20, '{\"plain\": 20}', 'COMPLETED', '{\"secret\": 1}')")
    con.execute("INSERT INTO runs (run_id, started_wall, source, kind, policy_checkpoint, demo_count) "
                "VALUES ('p1', 1.0, 'mock', 'eval_policy', 'ck', 20)")
    for i, ok in enumerate([1, 1, 0, 1]):
        con.execute("INSERT INTO policy_trials (run_id, trial, success, source) VALUES ('p1', ?, ?, 'mock')", (i, ok))
    con.commit()
    (tmp_path / "dataset_check.json").write_text(_json.dumps(
        [{"dataset": "/d/plain_a", "episode": 0, "length": 9, "keep": True, "reasons": []},
         {"dataset": "/d/plain_a", "episode": 1, "length": 2, "keep": False, "reasons": ["arm barely moves"]}]))
    d = TestClient(make_app(cfg, subscribe=False)).get("/api/training").json()
    assert d["ledger"][0]["scenario_mix"] == {"plain": 20} and "payload_json" not in d["ledger"][0]
    assert d["datasets"] == [{"dataset": "/d/plain_a", "episodes": 2, "kept": 1, "dropped": 1}]
    assert d["curve"][0]["demos"] == 20 and d["curve"][0]["k"] == 3 and d["curve"][0]["n"] == 4


def test_loop_status_sets_idle_and_no_loop():
    from secondlook.dash.server import DashState
    st = DashState(load_config("tests/fixtures/cell.yaml"))
    assert st.loop_status({"state": "idle", "reason": "", "pid": 4242})["operator"]["state"] == "idle"
    assert st.robot_pid == 4242 and st.loop_status({"state": "idle", "reason": ""}) is None   # no change: no message
    assert st.loop_status(None)["operator"]["state"] == "no loop"


def test_control_rate_from_policy_export_and_in_meta(client):
    from types import SimpleNamespace
    from secondlook.arm.factory import adopt_policy_rate
    arm = SimpleNamespace(hz=30.0, hz_source="arm.control_hz")
    adopt_policy_rate(arm, 15)
    assert arm.hz == 15.0 and arm.hz_source == "policy export"
    adopt_policy_rate(arm, None)
    assert arm.hz == 15.0
    m = client.get("/api/meta").json()
    assert m["control_hz"] == 30 and m["control_hz_source"] == "arm.control_hz" and m["level"] == "L0"


def test_stored_brick_milestone_and_ledger_carry_their_run_source(tmp_path):
    """The pages label mock data from these fields (MOCK DATA in the page head)."""
    from secondlook.logging.db import connect
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.logging.db = str(tmp_path / "s.db")
    con = connect(cfg.logging.db)
    con.execute("INSERT INTO runs (run_id, started_wall, source, kind, status) VALUES ('m1', 1, 'mock', 'run', 'done')")
    con.execute("INSERT INTO runs (run_id, started_wall, source, kind, status) VALUES ('e1', 2, 'mock', 'eval_policy', 'done')")
    con.execute("INSERT INTO bricks (run_id, brick, t_wall, verdict, reason, cycle_s) VALUES ('m1', 21, 2, 'ABORTED', 'x', 3)")
    con.execute("INSERT INTO bricks (run_id, brick, t_wall, verdict, reason, cycle_s) VALUES ('m1', 20, 1, 'GOOD', 'x', 9)")
    con.execute("INSERT INTO training_runs (t_wall, policy, eval_run_id) VALUES (3, 'act', 'e1')")
    con.commit()
    from secondlook.eval import milestones as M
    M.add(cfg.logging.db, "baseline")
    c = TestClient(make_app(cfg, subscribe=False))
    assert c.get("/api/brick/21").json()["source"] == "mock"
    assert c.get("/api/bricks").json()["source"] == "mock"
    assert c.get("/api/history").json()["milestones"][0]["source"] == "mock"
    assert c.get("/api/training").json()["ledger"][0]["eval_source"] == "mock"
