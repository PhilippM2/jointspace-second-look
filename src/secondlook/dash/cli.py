"""`secondlook dash`, `secondlook replay`, `secondlook stop`."""
from __future__ import annotations

import argparse
import json
import os
import signal
import sqlite3
import time
from pathlib import Path
from typing import Optional

from ..cli import _load, command


def replay(db: str, run_id: Optional[str], address: str, speed: float = 1.0, hwm: int = 1000,
           sleep=time.sleep, publisher=None, clock=time.monotonic) -> int:
    """Re-publish a stored run's events with their original timing (scaled by `speed`)."""
    from ..core.events import Event
    from ..core.transport import ZmqPublisher
    con = sqlite3.connect(db)
    if run_id is None:
        row = con.execute("SELECT run_id FROM runs WHERE kind != 'replay' ORDER BY started_wall DESC LIMIT 1").fetchone()
        if row is None:
            raise SystemExit(f"no runs in {db}")
        run_id = row[0]
    rows = con.execute("SELECT json FROM events WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
    if not rows:
        raise SystemExit(f"run {run_id} has no stored events in {db}")
    pub = publisher or ZmqPublisher(address, hwm)
    if publisher is None:
        time.sleep(0.5)                                   # let subscribers connect (PUB/SUB slow joiner)
    t0 = None
    start = clock()
    for (js,) in rows:
        h = json.loads(js)
        h.setdefault("data", {})["_replay"] = True
        ev = Event.from_header(h)
        if t0 is None:
            t0 = ev.t_mono
        due = start + (ev.t_mono - t0) / max(speed, 1e-6)
        d = due - clock()
        if d > 0:
            sleep(d)
        pub.put(ev)
    if publisher is None:
        time.sleep(0.2)
        pub.close()
    return len(rows)


@command
def add_dash(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("dash", help="dashboard server (never opens the arm or a camera)")
    p.add_argument("--host")
    p.add_argument("--port", type=int)

    def run(a: argparse.Namespace) -> int:
        import uvicorn

        from .server import make_app
        cfg = _load(a)
        host, port = a.host or cfg.dashboard.host, a.port or cfg.dashboard.port
        print(f"dashboard: http://{host}:{port}/")
        uvicorn.run(make_app(cfg), host=host, port=port, log_level="warning")
        return 0
    p.set_defaults(func=run)


@command
def add_replay(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("replay", help="re-publish a stored run to the dashboard with its original timing")
    p.add_argument("--run", help="run ID (default: the latest)")
    p.add_argument("--db")
    p.add_argument("--speed", type=float, default=1.0)

    def run(a: argparse.Namespace) -> int:
        cfg = _load(a)
        n = replay(a.db or cfg.logging.db, a.run, cfg.transport.events, a.speed)
        print(f"replayed {n} events")
        return 0
    p.set_defaults(func=run)


@command
def add_stop(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("stop", help="ask the robot loop to stop now (hold); offers a force-kill if it does not answer")
    p.add_argument("--timeout", type=float, default=5.0)

    def run(a: argparse.Namespace) -> int:
        from ..core.control import request
        cfg = _load(a)
        rep = request(cfg.transport.control, "stop", timeout_s=a.timeout)
        if rep is not None:
            print(f"{rep['message']} (state {rep['state']})")
            return 0
        pidf = Path("runs/robot_loop.pid")
        pid = int(pidf.read_text()) if pidf.is_file() else None
        print(f"the robot loop did not answer within {a.timeout:.0f}s")
        if pid and input(f"force-kill robot loop pid {pid}? Servos keep their last goal with torque on. [y/N] ") == "y":
            os.kill(pid, signal.SIGKILL)
            print("killed")
        return 1
    p.set_defaults(func=run)
