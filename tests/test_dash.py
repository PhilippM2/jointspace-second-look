"""M7: dashboard server, keyboard mapping (node), replay, and robot-loop independence from the dashboard."""
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from secondlook.core.config import load_config
from secondlook.core.control import ControlServer, Operator
from secondlook.core.events import Event, EventBus, ListSink
from secondlook.core.runner import RunOptions, run
from secondlook.dash.cli import replay
from secondlook.dash.server import make_app
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)

ROOT = Path(__file__).resolve().parents[1]


def _cfg(tmp_path, port_base):
    cfg = load_config(CELL)
    cfg.transport.events = f"tcp://127.0.0.1:{port_base}"
    cfg.transport.control = f"tcp://127.0.0.1:{port_base + 1}"
    cfg.logging.db = str(tmp_path / "d.db")
    cfg.logging.media_dir = str(tmp_path / "media")
    return cfg


def test_keyboard_mapping_in_node():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    r = subprocess.run([node, str(ROOT / "tests/js/keys.test.mjs")], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert "keys ok" in r.stdout


def test_state_from_events_strict_json_and_websocket(tmp_path):
    cfg = _cfg(tmp_path, 56010)
    app = make_app(cfg, subscribe=False)
    sink = ListSink()
    recs = run(cfg, RunOptions(arm="mock", bricks=5, publish=False, db=cfg.logging.db, quiet=True, control=False),
               extra_sinks=[sink])
    for ev in sink.events:
        app.state.ingest(ev)
    with TestClient(app) as c:
        st = c.get("/api/state")
        assert "NaN" not in st.text                                    # strict JSON for the browser
        d = st.json()
        assert d["badge"] == "MOCK DATA" and len(d["bricks"]) == len(recs) == 5
        assert d["kpis"]["sorted"] == 5 and d["twin"]["points"] and len(d["twin"]["gravity_share_est"]) == 6
        assert "3 of 6 faces" in d["faces_note"]
        with c.websocket_connect("/ws") as ws:
            snap = json.loads(ws.receive_text())
            assert snap["type"] == "snapshot" and len(snap["state"]["bricks"]) == 5
        assert c.get("/classic").status_code == 200 and "Stop now" in c.get("/classic").text
        assert c.get("/static/vendor/three.min.js").status_code == 200
        assert c.get("/media/../../etc/passwd").status_code == 404           # no path escape
        assert c.get("/media/runs/../../etc/passwd").status_code == 404


def test_snapshot_carries_up_to_200_earlier_bricks(tmp_path):
    cfg = _cfg(tmp_path, 56030)
    app = make_app(cfg, subscribe=False)
    sink = ListSink()
    run(cfg, RunOptions(arm="mock", bricks=45, publish=False, db=cfg.logging.db, quiet=True, control=False),
        extra_sinks=[sink])
    for ev in sink.events:
        app.state.ingest(ev)
    assert len(app.state.dash.snapshot()["bricks"]) == 45               # not cut to 30 for a page opened mid-run
    for ev in sink.events * 5:                                          # the server keeps at most 200
        if ev.type == "brick_finished":
            app.state.ingest(ev)
    assert len(app.state.dash.snapshot()["bricks"]) == 200


def test_late_dashboard_adopts_the_running_run(tmp_path):
    cfg = _cfg(tmp_path, 56020)
    sink = ListSink()
    run(cfg, RunOptions(arm="mock", bricks=2, publish=False, db=cfg.logging.db, quiet=True, control=False),
        extra_sinks=[sink])
    app = make_app(cfg, subscribe=False)
    for ev in sink.events:
        if ev.type != "run_started":                                    # it missed the start
            app.state.ingest(ev)
    d = app.state.dash.snapshot()
    assert d["badge"] == "MOCK DATA" and d["run"]["adopted"] and d["run"]["decision"]["threshold"] == 0.5


def test_controls_forwarded_timeout_and_force_kill_guard(tmp_path):
    cfg = _cfg(tmp_path, 56030)
    op = Operator()
    srv = ControlServer(cfg.transport.control, op)
    app = make_app(cfg, subscribe=False, control_timeout_s=1.0)
    with TestClient(app) as c:
        r = c.post("/api/control/start", json={}).json()
        assert r["ok"] and r["state"] == "running" and r["round_trip_ms"] < 100
        r = c.post("/api/control/finish", json={}).json()
        assert r["state"] == "finishing"
        r = c.post("/api/control/stop", json={}).json()
        assert r["ok"] and op.stop_event.is_set()
        assert c.post("/api/control/dance", json={}).status_code == 400
        srv.close()
        r = c.post("/api/control/stop", json={}).json()                 # robot loop gone: no answer
        assert r["timeout"] and not r["ok"]
        assert c.post("/api/force-kill", json={"pid": 1}).status_code == 400   # never an arbitrary pid


def test_replay_reproduces_order_and_timing(tmp_path):
    cfg = _cfg(tmp_path, 56040)
    cfg.mock.time_scale = 0.05
    recs = run(cfg, RunOptions(arm="mock", bricks=3, realtime=True, publish=False, db=cfg.logging.db,
                               quiet=True, control=False))
    cfg2 = cfg
    con = sqlite3.connect(cfg.logging.db)
    stored = [json.loads(j) for (j,) in con.execute("SELECT json FROM events ORDER BY seq")]

    class Pub:
        def __init__(self):
            self.events = []

        def put(self, ev):
            self.events.append(ev)
    pub, slept, now = Pub(), [], [0.0]

    def fake_sleep(d):
        slept.append(d)
        now[0] += d
    n = replay(cfg2.logging.db, None, cfg2.transport.events, speed=10.0, sleep=fake_sleep, publisher=pub,
               clock=lambda: now[0])
    assert n == len(stored) == len(pub.events)
    assert [e.type for e in pub.events] == [h["type"] for h in stored]
    assert all(e.data.get("_replay") for e in pub.events)
    span = stored[-1]["t_mono"] - stored[0]["t_mono"]
    assert sum(slept) == pytest.approx(span / 10.0, rel=1e-6)          # original timing, 10x faster
    app = make_app(cfg, subscribe=False)
    for ev in pub.events:
        app.state.ingest(ev)
    d = app.state.dash.snapshot()
    assert d["badge"] == "REPLAY · MOCK DATA" and len(d["bricks"]) == len(recs) == 3


def test_robot_loop_survives_dashboard_death(tmp_path):
    cfg = yaml.safe_load(open(CELL))
    cfg["transport"]["events"], cfg["transport"]["control"] = "tcp://127.0.0.1:56051", "tcp://127.0.0.1:56052"
    cfg["dashboard"]["port"] = 56053
    cfg["logging"]["db"] = str(tmp_path / "r.db")
    cfg["logging"]["media_dir"] = str(tmp_path / "media")
    cfg["mock"]["time_scale"] = 0.05
    cpath = tmp_path / "cell.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    dash = subprocess.Popen([sys.executable, "-m", "secondlook", "--config", str(cpath), "dash"], cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2.0)
    robot = subprocess.Popen([sys.executable, "-m", "secondlook", "--config", str(cpath), "run", "--arm", "mock",
                              "--realtime", "--bricks", "8"], cwd=ROOT, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(1.5)
    dash.send_signal(signal.SIGKILL)                                     # dashboard dies mid-run
    dash.wait(5)
    out, _ = robot.communicate(timeout=60)
    assert robot.returncode == 0, out
    assert "=== 8 bricks | 8 sorted" in out
    con = sqlite3.connect(tmp_path / "r.db")
    assert con.execute("SELECT status FROM runs").fetchone()[0] == "finished"


def test_up_terminates_its_dashboard_on_sigterm(tmp_path):
    cfg = yaml.safe_load(open(CELL))
    cfg["transport"]["events"], cfg["transport"]["control"] = "tcp://127.0.0.1:56061", "tcp://127.0.0.1:56062"
    cfg["dashboard"]["port"] = 56063
    cfg["logging"]["db"] = str(tmp_path / "u.db")
    cfg["logging"]["media_dir"] = str(tmp_path / "media")
    cpath = tmp_path / "cell.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    up = subprocess.Popen([sys.executable, "-m", "secondlook", "--config", str(cpath), "up", "--arm", "mock",
                           "--bricks", "0", "--skip-doctor"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL)
    time.sleep(5)
    import urllib.request
    assert urllib.request.urlopen("http://127.0.0.1:56063/api/state", timeout=3).status == 200   # dashboard up
    up.send_signal(signal.SIGTERM)
    up.wait(15)
    time.sleep(1)
    with pytest.raises(OSError):
        urllib.request.urlopen("http://127.0.0.1:56063/api/state", timeout=2)                    # and gone with it


def test_dashboard_loads_nothing_from_the_internet():
    """Every script, style, font, image and fetch is served by our own server (vendored under static/)."""
    import re
    static = Path(__file__).resolve().parents[1] / "src" / "secondlook" / "dash" / "static"
    pat = re.compile(r"""(?:src|href)\s*=\s*["'](?:https?:)?//|@import\s+(?:url\()?["']?(?:https?:)?//|"""
                     r"""url\(\s*["']?(?:https?:)?//|fetch\(\s*["'](?:https?:)?//|from\s+["'](?:https?:)?//|"""
                     r"""import\(\s*["'](?:https?:)?//""")
    hits = [f"{f.relative_to(static)}: {m.group(0)}" for f in static.rglob("*") if f.suffix in (".html", ".js", ".css")
            for m in pat.finditer(f.read_text(errors="replace"))]
    assert not hits, hits


def test_a_full_browser_queue_drops_live_pictures_never_bricks():
    import asyncio
    from secondlook.dash.server import _offer
    q = asyncio.Queue(maxsize=4)
    for m in ({"type": "brick", "n": 1}, {"type": "twin", "n": 2}, {"type": "verdict", "n": 3}, {"type": "twin", "n": 4}):
        q.put_nowait(m)
    _offer(q, {"type": "loop_health", "n": 5})
    got = [q.get_nowait()["n"] for _ in range(q.qsize())]
    assert got == [1, 3, 4, 5]                                    # the oldest twin went, order kept
    for m in ({"type": "brick", "n": 6}, {"type": "verdict", "n": 7}, {"type": "operator", "n": 8}, {"type": "alert", "n": 9}):
        q.put_nowait(m)
    _offer(q, {"type": "brick", "n": 10})
    assert [q.get_nowait()["n"] for _ in range(q.qsize())] == [7, 8, 9, 10]   # nothing replaceable: the oldest


def test_devices_message_carries_the_sync_counts(tmp_path):
    """The page reloads /api/state when its brick count or run differs from these (a lost message)."""
    cfg = _cfg(tmp_path, 56090)
    app = make_app(cfg, subscribe=False)
    ing = app.state.ingest
    ing(Event("run_started", "r1", None, 1.0, 1.0, {"source": "mock"}))
    ing(Event("brick_finished", "r1", 1, 2.0, 2.0, {"brick": 1, "verdict": "GOOD", "reason": "", "looks": [],
                                                   "cycle_s": 9.7}))
    ing(Event("loop_health", "r1", 1, 2.1, 2.1, {"level": "L0", "streak": 1}))
    with TestClient(app) as c, c.websocket_connect("/ws") as ws:
        snap = json.loads(ws.receive_text())
        assert snap["state"]["kpis"]["sorted"] == 1
        for _ in range(50):
            m = json.loads(ws.receive_text())
            if m["type"] == "devices":
                break
        assert m["sync"] == {"run_id": "r1", "bricks": 1, "loop_health_t": 2.1}
