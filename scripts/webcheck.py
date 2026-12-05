"""Headless check of the website (job C): every page at 1920x1080 and 1366x768, in idle, running and replay.

The states come from a real mock run (the same events the robot loop sends), fed into a dashboard server:
  idle     empty database, no run
  running  a mock run's events up to the last brick, operator state "running"
  replay   the same events marked as replay
Fails on script errors, overlapping or clipped text, and (1920x1080) on a page that needs scrolling.

  .venv/bin/python scripts/webcheck.py [--states idle,running,replay] [--out web/check-out]
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def serve(state: str, tmp: Path) -> tuple[int, object]:
    import uvicorn

    from secondlook.core.config import load_config
    from secondlook.core.events import ListSink
    from secondlook.core.runner import RunOptions, run
    from secondlook.dash.server import make_app
    cfg = load_config(str(ROOT / "config/cell.yaml"))
    cfg.logging.db = str(tmp / f"{state}.db")
    cfg.logging.media_dir = str(tmp / f"m_{state}")
    app = make_app(cfg, subscribe=False, control_timeout_s=0.3)
    if state != "idle":
        sink = ListSink()
        run(cfg, RunOptions(arm="mock", bricks=6, publish=False, db=cfg.logging.db, quiet=True, control=False),
            extra_sinks=[sink])
        from secondlook.eval import milestones
        milestones.add(cfg.logging.db, "check: after mock run")      # real snapshot of this database
        if state == "replay":                                         # layout fixture for the Training page only
            import json as _j
            import sqlite3 as _sq
            (tmp / "dataset_check.json").write_text(_j.dumps(
                [{"dataset": f"/data/check_fixture/plain_{i % 3}", "episode": i, "length": 600,
                  "keep": i % 5 != 0, "reasons": [] if i % 5 else ["gripper never closes; far shorter than the median"]}
                 for i in range(24)]))
            con = _sq.connect(cfg.logging.db)
            con.execute("INSERT INTO training_runs (t_wall, policy, dataset_name, episode_count, scenario_mix, "
                        "duration_s, status, final_loss, loss_note) VALUES (1, 'act', 'plain_0', 19, "
                        "'{\"plain\": 19}', 3900, 'COMPLETED', NULL, 'check fixture: not reported')")
            con.commit()
            con.close()
        evs = [e for e in sink.events if e.type != "run_finished"]
        for e in evs:
            if state == "replay":
                e.data = {**e.data, "_replay": True}
            app.state.ingest(e)
        st = app.state.dash
        with st.lock:
            st.operator = {"state": "running" if state == "running" else "replay", "message": ""}
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=srv.run, daemon=True).start()
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    return port, srv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="idle,running,replay")
    ap.add_argument("--pages", default="")
    ap.add_argument("--out", default=str(ROOT / "web/check-out"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fails = 0
    with tempfile.TemporaryDirectory() as td:
        for state in a.states.split(","):
            port, srv = serve(state, Path(td))
            r = subprocess.run(["node", str(ROOT / "web/scripts/check.mjs"), f"http://127.0.0.1:{port}", state, str(out),
                                a.pages], capture_output=True, text=True, timeout=600)
            sys.stdout.write(r.stdout)
            sys.stderr.write(r.stderr[-3000:])
            fails += r.returncode != 0
            srv.should_exit = True
            time.sleep(0.3)
    res = sorted(out.glob("*.json"))
    print(json.dumps({"states": a.states, "result_files": len(res), "failed_states": fails}))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
