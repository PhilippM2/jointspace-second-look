"""`secondlook startup-bench`: start-to-first-action time, cold and with the model cache.

Each measurement is a fresh process: `secondlook run --startup-only` builds the cell (config, cameras,
OpenVINO models, policy if any), does the first arm action (the reset procedure) and exits. The robot loop
emits a `startup` event with the seconds from process start to that first action.

  cold    an empty OpenVINO compiled-model cache (a new directory per run)
  cached  the cache the first cold run filled
The OS file cache is not dropped (that needs root), so "cold" means a cold model cache, not a cold disk.
The policy (physicalai InferenceModel) gets CACHE_DIR <cache>/policy through the adapter's compile options, so
it is cold and cached like the inspection models; its load time is listed as model "policy".
"""
from __future__ import annotations

import json
import os
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import yaml


def _latest_startup(db: str) -> Optional[dict]:
    con = sqlite3.connect(db)
    row = con.execute("SELECT json FROM events WHERE type='startup' ORDER BY t_wall DESC LIMIT 1").fetchone()
    con.close()
    return json.loads(row[0])["data"] if row else None


def _config_with_frames(cfg_path: str, frames: str, out_dir: Path) -> str:
    """A copy of the config whose views read images from `frames` (folder:<dir>), for a bench away from the cell."""
    d = yaml.safe_load(Path(cfg_path).read_text())
    for v in d.get("views", []):
        v["frame_source"] = f"folder:{frames}"
    p = out_dir / "cell.startup.yaml"
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return str(p)


def run_bench(cfg_path: str, arm: str = "mock", inspect: str = "model", runs: int = 3,
              views: Optional[str] = None, frames: Optional[str] = None, db: str = "runs/secondlook.db",
              work: Optional[str] = None, timeout_s: float = 600.0, python: str = sys.executable,
              out=print) -> list[dict]:
    work_dir = Path(work or tempfile.mkdtemp(prefix="secondlook-startup-"))
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = _config_with_frames(cfg_path, frames, work_dir) if frames else cfg_path
    session = time.strftime("%Y%m%d-%H%M%S")
    run_db = str(work_dir / "startup_runs.db")
    rows: list[dict] = []
    warm: Optional[Path] = None
    for state in ("cold", "cached"):
        for i in range(runs):
            cache = work_dir / f"ov_cache_cold{i}" if state == "cold" else warm
            if state == "cold":
                if cache.exists():
                    raise RuntimeError(f"{cache} exists; a cold run needs an empty cache directory")
                warm = warm or cache
            env = dict(os.environ, SECONDLOOK_OV_CACHE=str(cache), SECONDLOOK_CACHE_STATE=state)
            cmd = [python, "-m", "secondlook", "--config", cfg, "run", "--arm", arm, "--inspect", inspect,
                   "--startup-only", "--no-publish", "--db", run_db, "--bricks", "1",
                   "--require-faces", "1"]                 # no brick is sorted; a view subset stays valid
            if views:
                cmd += ["--views", views]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
            if r.returncode != 0:
                raise RuntimeError(f"startup run failed ({state} {i + 1}): {r.stderr.strip()[-400:]}")
            ev = _latest_startup(run_db)
            if not ev or ev.get("seconds") is None:
                raise RuntimeError("the run emitted no startup time")
            row = {"session": session, "t_wall": time.time(), "host": socket.gethostname(), "arm": arm,
                   "inspect": inspect, "state": state, "run": i + 1, "seconds": ev["seconds"],
                   "models": ev.get("models") or {}, "policy": ev.get("policy")}
            if ev.get("policy_load_s") is not None:
                row["models"]["policy"] = {"compile_s": ev["policy_load_s"], "device": "policy (load incl. compile)"}
            rows.append(row)
            comp = ", ".join(f"{v} {m['compile_s']:.2f} s on {m['device']}" for v, m in row["models"].items())
            out(f"   {state:6s} run {i + 1}: {row['seconds']:6.2f} s to first action"
                + (f"  (compile {comp})" if comp else "  (no OpenVINO models)"))
    store(rows, db)
    out(summary(rows))
    if work is None:                                       # temp caches (tens of MB each): remove
        import shutil
        shutil.rmtree(work_dir, ignore_errors=True)
    return rows


def store(rows: list[dict], db: str) -> None:
    from ..logging.db import connect
    con = connect(db)
    with con:
        for r in rows:
            con.execute("INSERT INTO startup_bench (session, t_wall, host, arm, inspect, state, run, seconds, "
                        "models_json, policy) VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (r["session"], r["t_wall"], r["host"], r["arm"], r["inspect"], r["state"], r["run"],
                         r["seconds"], json.dumps(r["models"]), r["policy"]))
    con.close()


def summary(rows: list[dict]) -> str:
    def med(state: str) -> Optional[float]:
        v = [r["seconds"] for r in rows if r["state"] == state]
        return statistics.median(v) if v else None
    c, w = med("cold"), med("cached")
    if c is None or w is None:
        return "start to first action: not measured"
    n = sum(r["state"] == "cold" for r in rows)
    return (f"start to first action: cold {c:.2f} s, with the model cache {w:.2f} s "
            f"(median of {n} each; saved {c - w:.2f} s)")


def latest(db: str) -> list[dict]:
    """Rows of the latest startup-bench session (for the report)."""
    if not Path(db).is_file():
        return []
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        s = con.execute("SELECT session FROM startup_bench ORDER BY t_wall DESC LIMIT 1").fetchone()
        if not s:
            return []
        out = [dict(r) for r in con.execute("SELECT * FROM startup_bench WHERE session=? ORDER BY id", (s[0],))]
    except sqlite3.Error:
        return []
    finally:
        con.close()
    for r in out:
        r["models"] = json.loads(r.pop("models_json") or "{}")
    return out
