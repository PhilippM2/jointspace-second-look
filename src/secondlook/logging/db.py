"""SQLite schema and the non-blocking writer thread.

The robot loop only ever calls `put()` (a non-blocking queue put). A writer
thread drains the queue into SQLite and writes crop/heatmap JPEG files. If the
queue is ever full, the event is dropped and counted; the loop never waits.
"""
from __future__ import annotations

import json
import logging
import queue
import socket
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

from ..core.events import Event

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_wall REAL, finished_wall REAL,
    config_json TEXT, git_commit TEXT,
    source TEXT CHECK (source IN ('real', 'sim', 'mock')),
    arm_mode TEXT, pick_mode TEXT, inspect_mode TEXT,
    policy_checkpoint TEXT, demo_count INTEGER,
    models_json TEXT,              -- {view: {path, device, precision, threshold}}
    kind TEXT,                     -- run | eval_sort | eval_policy | replay
    status TEXT, notes TEXT
);
CREATE TABLE IF NOT EXISTS bricks (
    run_id TEXT, brick INTEGER, t_wall REAL,
    verdict TEXT, reason TEXT, looks_used INTEGER, regrasps INTEGER, max_score REAL,
    cycle_s REAL, infer_ms_total REAL,
    truth_defective INTEGER, truth_face TEXT, brick_id TEXT,
    position_cell TEXT, seen_position INTEGER, one_look_verdict TEXT,
    face_scores TEXT, relooks INTEGER,             -- per-face medians used by the verdict; extra looks
    PRIMARY KEY (run_id, brick)
);
CREATE TABLE IF NOT EXISTS looks (
    run_id TEXT, brick INTEGER, idx INTEGER, view TEXT, face TEXT, present INTEGER,
    score REAL, latency_ms REAL, total_ms REAL, presence_stat REAL, threshold REAL,
    crop_path TEXT, heatmap_path TEXT, grasp INTEGER, raw_score REAL,
    PRIMARY KEY (run_id, brick, idx)
);
CREATE TABLE IF NOT EXISTS stage_timings (
    run_id TEXT, brick INTEGER, seq INTEGER, stage TEXT, duration_s REAL,
    PRIMARY KEY (run_id, brick, seq)
);
CREATE TABLE IF NOT EXISTS telemetry (
    run_id TEXT, t_mono REAL, t_wall REAL,
    positions TEXT, effort TEXT, temperature TEXT, predicted_torque TEXT, source TEXT
);
CREATE TABLE IF NOT EXISTS benchmarks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    t_wall REAL, host TEXT, view TEXT, model_path TEXT, precision TEXT,
    device TEXT, device_name TEXT, mode TEXT,          -- mode: single | concurrent
    cold_compile_s REAL, cached_compile_s REAL, first_infer_ms REAL,
    median_ms REAL, p95_ms REAL, n_iter INTEGER,
    energy_j REAL, energy_note TEXT, source TEXT, notes TEXT,
    p99_ms REAL, duty_cycle REAL, duration_s REAL, throughput_start REAL, throughput_end REAL,
    throughput_change REAL, peak_temp_c REAL, ir_weights TEXT, exec_precision TEXT,
    session TEXT                                       -- one `inspect bench` run; reports use the latest per view
);
CREATE TABLE IF NOT EXISTS policy_trials (
    run_id TEXT, trial INTEGER, brick_id TEXT, checkpoint TEXT, demo_count INTEGER,
    cell TEXT, seen INTEGER, success INTEGER, duration_s REAL, failure TEXT, source TEXT, t_wall REAL,
    PRIMARY KEY (run_id, trial)
);
CREATE TABLE IF NOT EXISTS startup_bench (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session TEXT, t_wall REAL, host TEXT, arm TEXT, inspect TEXT,
    state TEXT,                    -- cold (empty OpenVINO model cache) | cached
    run INTEGER, seconds REAL,     -- process start -> first arm action
    models_json TEXT, policy TEXT
);
CREATE TABLE IF NOT EXISTS training_runs (   -- training ledger (eval/ledger.py)
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    t_wall REAL, host TEXT, job_id TEXT, model_id TEXT, model_name TEXT, policy TEXT,
    dataset_id TEXT, dataset_name TEXT, episode_count INTEGER, scenario_mix TEXT,
    started TEXT, duration_s REAL, status TEXT, final_loss REAL, loss_note TEXT,
    export_path TEXT, success_k INTEGER, success_n INTEGER, eval_run_id TEXT, payload_json TEXT
);
CREATE TABLE IF NOT EXISTS loop_timing (     -- core/looptiming.py: one row per run or load-bench case
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT, t_wall REAL, kind TEXT,        -- run | loadbench
    label TEXT, json TEXT
);
CREATE TABLE IF NOT EXISTS ladder_passes (   -- core/ladder.py: ten bricks in a row without error
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    level TEXT, t_wall REAL, run_id TEXT, source TEXT, arm_mode TEXT, bricks INTEGER
);
CREATE TABLE IF NOT EXISTS milestones (      -- eval/milestones.py: `secondlook milestone add "<name>"`
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT, t_wall REAL, git_commit TEXT, host TEXT, json TEXT
);
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT, seq INTEGER, type TEXT, brick INTEGER, t_mono REAL, t_wall REAL, json TEXT,
    PRIMARY KEY (run_id, seq)
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, seq);
CREATE INDEX IF NOT EXISTS idx_telemetry_run ON telemetry(run_id, t_mono);
"""


MIGRATIONS = {   # columns added after the first schema; added to existing databases on connect
    "benchmarks": {"p99_ms": "REAL", "duty_cycle": "REAL", "duration_s": "REAL", "throughput_start": "REAL",
                   "throughput_end": "REAL", "throughput_change": "REAL", "peak_temp_c": "REAL",
                   "ir_weights": "TEXT", "exec_precision": "TEXT", "session": "TEXT",
                   "power_w": "REAL", "samples_json": "TEXT"},
    "looks": {"raw_score": "REAL", "skipped": "TEXT"},
    "bricks": {"face_scores": "TEXT", "relooks": "INTEGER", "energy_j": "REAL", "energy_net_j": "REAL",
               "energy_noise_j": "REAL",
               "distractor": "TEXT",           # superseded by scenario + scene_note; kept for older databases
               "scenario": "TEXT", "scene_note": "TEXT", "faces_required": "INTEGER", "top_skipped": "TEXT"},
    "policy_trials": {"distractor": "TEXT", "scenario": "TEXT", "scene_note": "TEXT"},
    "runs": {"energy_baseline_w": "REAL", "energy_note": "TEXT", "host": "TEXT"},
}


def connect(path: str | Path) -> sqlite3.Connection:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p), timeout=10.0)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.executescript(SCHEMA)
    for table, cols in MIGRATIONS.items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for col, typ in cols.items():
            if col not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
    return con


def _j(v: Any) -> Optional[str]:
    return None if v is None else json.dumps(v, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def _b(v: Optional[bool]) -> Optional[int]:
    return None if v is None else int(bool(v))


class DbWriter:
    """Event sink: queue + writer thread. Use as a context manager or call close()."""

    def __init__(self, db_path: str | Path, media_dir: str | Path = "runs/media",
                 telemetry_hz: float = 5.0, maxsize: int = 10000) -> None:
        self.db_path = Path(db_path)
        self.media_dir = Path(media_dir)
        self.telemetry_period = 1.0 / telemetry_hz if telemetry_hz > 0 else 0.0
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.dropped = 0
        self.written = 0
        self._seq: dict[str, int] = {}
        self._last_tel: dict[str, float] = {}
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._loop, name="secondlook-db", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ producer side (robot loop)
    def put(self, event: Event) -> None:
        if event.type == "frame":
            return                               # frames are live-only, never stored in the DB
        try:
            self.q.put_nowait(("event", event))
        except queue.Full:
            self.dropped += 1

    def media_sink(self, view: str, brick: int, index: int, res: Any) -> tuple[Optional[str], Optional[str]]:
        """Return the paths the crop/heatmap will have; encoding happens on the writer thread."""
        run = getattr(self, "run_id", "run")
        base = self.media_dir / run / f"b{brick:04d}_l{index}_{view}"
        crop = f"{base}_crop.jpg"
        heat = f"{base}_heat.jpg" if res.heatmap is not None else None
        try:
            self.q.put_nowait(("media", (crop, res.crop, heat, res.heatmap)))
        except queue.Full:
            self.dropped += 1
            return None, None
        return crop, heat

    def close(self, timeout: float = 10.0) -> None:
        self.q.put(("stop", None))
        self._thread.join(timeout)

    def __enter__(self) -> "DbWriter":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ consumer side (writer thread)
    def _loop(self) -> None:
        con = connect(self.db_path)
        pending = 0
        last_commit = time.monotonic()
        try:
            while True:
                try:
                    kind, item = self.q.get(timeout=0.2)
                except queue.Empty:
                    kind, item = None, None
                if kind == "stop":
                    break
                try:
                    if kind == "event":
                        pending += self._write_event(con, item)
                    elif kind == "media":
                        self._write_media(*item)
                except Exception as e:  # noqa: BLE001 - keep the writer alive, log once per type
                    log.exception("db writer failed on %s", kind)
                    self._error = e
                if pending and (pending > 200 or time.monotonic() - last_commit > 0.5):
                    con.commit()
                    pending, last_commit = 0, time.monotonic()
        finally:
            con.commit()
            con.close()

    def _write_media(self, crop_path: str, crop: Any, heat_path: Optional[str], heat: Any) -> None:
        import cv2
        import numpy as np
        Path(crop_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(crop_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if heat_path is not None and heat is not None:
            h = np.clip(np.asarray(heat, dtype=np.float32), 0, 1)
            colored = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
            if crop is not None and colored.shape[:2] != crop.shape[:2]:
                colored = cv2.resize(colored, (crop.shape[1], crop.shape[0]))
            overlay = cv2.addWeighted(crop, 0.5, colored, 0.5, 0) if crop is not None else colored
            cv2.imwrite(heat_path, overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])

    def _write_event(self, con: sqlite3.Connection, ev: Event) -> int:
        d = ev.data
        if ev.type == "telemetry":
            last = self._last_tel.get(ev.run_id, -1e9)
            if ev.t_mono - last < self.telemetry_period:
                return 0
            self._last_tel[ev.run_id] = ev.t_mono
            con.execute("INSERT INTO telemetry VALUES (?,?,?,?,?,?,?,?)",
                        (ev.run_id, ev.t_mono, ev.t_wall, _j(d.get("positions")), _j(d.get("effort")),
                         _j(d.get("temperature")), _j(d.get("predicted_torque")), d.get("source")))
        seq = self._seq.get(ev.run_id, 0)
        self._seq[ev.run_id] = seq + 1
        con.execute("INSERT OR REPLACE INTO events VALUES (?,?,?,?,?,?,?)",
                    (ev.run_id, seq, ev.type, ev.brick, ev.t_mono, ev.t_wall, ev.to_json()))
        if ev.type == "run_started":
            self.run_id = ev.run_id
            con.execute(
                "INSERT OR REPLACE INTO runs (run_id, started_wall, config_json, git_commit, source, arm_mode, "
                "pick_mode, inspect_mode, policy_checkpoint, demo_count, models_json, kind, status, notes, host) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ev.run_id, ev.t_wall, _j(d.get("config")), d.get("git_commit"), d.get("source"),
                 d.get("arm_mode"), d.get("pick_mode"), d.get("inspect_mode"), d.get("policy_checkpoint"),
                 d.get("demo_count"), _j(d.get("models")), d.get("kind", "run"), "running", d.get("notes"),
                 socket.gethostname()))
        elif ev.type == "brick_finished":
            con.execute(
                "INSERT OR REPLACE INTO bricks (run_id, brick, t_wall, verdict, reason, looks_used, regrasps, "
                "max_score, cycle_s, infer_ms_total, truth_defective, truth_face, brick_id, position_cell, "
                "seen_position, one_look_verdict, face_scores, relooks, energy_j, energy_net_j, scenario, "
                "scene_note, faces_required, top_skipped, energy_noise_j) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ev.run_id, d["brick"], ev.t_wall, d["verdict"], d["reason"], d["looks_used"], d["regrasps"],
                 d.get("max_score"), d["cycle_s"], d["infer_ms_total"], _b(d.get("truth_defective")),
                 d.get("truth_face"), d.get("brick_id"), d.get("position_cell"), _b(d.get("seen_position")),
                 d.get("one_look_verdict"), _j(d.get("face_scores")), d.get("relooks"), d.get("energy_j"),
                 d.get("energy_net_j"), d.get("scenario"), d.get("scene_note"), d.get("faces_required"),
                 d.get("top_skipped"), d.get("energy_noise_j")))
            for lk in d.get("looks", []):
                con.execute(
                    "INSERT OR REPLACE INTO looks (run_id, brick, idx, view, face, present, score, latency_ms, "
                    "total_ms, presence_stat, threshold, crop_path, heatmap_path, grasp, raw_score, skipped) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ev.run_id, d["brick"], lk["index"], lk["view"], lk.get("face"), _b(lk["present"]),
                     lk.get("score"), lk.get("latency_ms"), lk.get("total_ms"), lk.get("presence_stat"),
                     lk.get("threshold"), lk.get("crop_path"), lk.get("heatmap_path"), lk.get("grasp"),
                     lk.get("raw_score"), lk.get("skipped")))
            for i, (stage, dur) in enumerate(d.get("stages", [])):
                con.execute("INSERT OR REPLACE INTO stage_timings VALUES (?,?,?,?,?)",
                            (ev.run_id, d["brick"], i, stage, dur))
        elif ev.type == "energy_baseline":
            con.execute("UPDATE runs SET energy_baseline_w=?, energy_note=? WHERE run_id=?",
                        (d.get("baseline_w"), d.get("why") or None, ev.run_id))
        elif ev.type == "ladder_pass":
            con.execute("INSERT INTO ladder_passes (level, t_wall, run_id, source, arm_mode, bricks) VALUES (?,?,?,?,?,?)",
                        (d.get("level"), ev.t_wall, ev.run_id, d.get("source"), d.get("arm_mode"), d.get("bricks")))
        elif ev.type == "loop_timing":
            con.execute("INSERT INTO loop_timing (run_id, t_wall, kind, label, json) VALUES (?,?,?,?,?)",
                        (ev.run_id, ev.t_wall, "run", None, _j(d)))
        elif ev.type == "run_finished":
            con.execute("UPDATE runs SET finished_wall=?, status=? WHERE run_id=?",
                        (ev.t_wall, d.get("status", "finished"), ev.run_id))
        self.written += 1
        return 1
