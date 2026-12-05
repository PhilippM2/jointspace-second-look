"""Training ledger: every training run started through `secondlook studio train`, in the `training_runs` table.

Filled in steps, each by the command that knows the value:
  studio train     policy, dataset, episode count, scenario mix (episode task texts, DATA_PLAN instructions),
                   start, the submitted payload
  studio ledger    (and `studio jobs --follow` when the job ends) status, duration (Studio's start/end time),
                   model id, final loss (last row of the model's metrics stream that has a loss column;
                   "not reported" if Studio has none)
  studio export    export path
  eval policy      measured success (k of n) from the trials, matched by export path or checkpoint name
`report` prints the table and draws success against demo count from it.
"""
from __future__ import annotations

import json
import socket
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# DATA_PLAN.md instruction texts -> scenario (plain and surface share one text)
INSTRUCTIONS = {
    "pick up the brick and hold it in front of the side camera.": "plain/surface",
    "pick up the brick from the tray and hold it in front of the side camera.": "container",
    "pick up one brick and hold it in front of the side camera.": "multi",
    "pick up the brick, not the other objects, and hold it in front of the side camera.": "distractor",
    "pick up the tilted brick and hold it in front of the side camera.": "tilted",
    "pick up the partly hidden brick and hold it in front of the side camera.": "occluded",
}
DONE = ("completed", "failed", "canceled", "cancelled")


def scenario_mix(task_counts: dict[str, int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for text, n in task_counts.items():
        key = INSTRUCTIONS.get((text or "").strip().lower(), f"other: {text}" if text else "no task text")
        out[key] = out.get(key, 0) + n
    return out


def _con(db: str) -> sqlite3.Connection:
    from ..logging.db import connect
    con = connect(db)
    con.row_factory = sqlite3.Row
    return con


def record_submit(db: str, job: dict, payload: dict, episodes: list[dict], dataset_name: Optional[str] = None) -> int:
    from ..studio import tasks_summary
    con = _con(db)
    with con:
        cur = con.execute(
            "INSERT INTO training_runs (t_wall, host, job_id, policy, dataset_id, dataset_name, episode_count, "
            "scenario_mix, model_name, started, status, payload_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), socket.gethostname(), job.get("id"), payload.get("policy"), payload.get("dataset_id"),
             dataset_name, len(episodes), json.dumps(scenario_mix(tasks_summary(episodes))),
             payload.get("model_name"), datetime.now().isoformat(timespec="seconds"), job.get("status") or "submitted",
             json.dumps(payload)))
    rid = cur.lastrowid
    con.close()
    return rid


def _iso_s(v: Optional[str]) -> Optional[float]:
    if not v:
        return None
    try:
        return datetime.fromisoformat(v.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def final_loss(rows: list[dict]) -> tuple[Optional[float], Optional[str]]:
    """The last train loss in the metrics rows, else the last loss of any kind: (value, column)."""
    for want_train in (True, False):
        for r in reversed(rows):
            keys = sorted(k for k, v in r.items() if "loss" in k.lower() and isinstance(v, (int, float))
                          and (not want_train or "train" in k.lower()))
            if keys:
                return float(r[keys[0]]), keys[0]
    return None, None


def refresh(db: str, studio: Any, out=print) -> list[dict]:
    """Update unfinished runs (and runs without a loss) from Studio; returns all rows."""
    con = _con(db)
    rows = [dict(r) for r in con.execute("SELECT * FROM training_runs ORDER BY id")]
    for r in rows:
        if r["status"] in DONE and r["model_id"] and r["loss_note"]:
            continue
        try:
            jb = studio.job(r["job_id"])
        except Exception as e:  # noqa: BLE001 - Studio down: keep what we have
            out(f"run {r['id']}: Studio not reachable ({e})")
            continue
        upd: dict = {"status": jb.get("status")}
        t0, t1 = _iso_s(jb.get("start_time")), _iso_s(jb.get("end_time"))
        if t0 and t1:
            upd["duration_s"] = round(t1 - t0, 1)
        if jb.get("status") == "completed" and not r["model_id"]:
            pid = (json.loads(r["payload_json"] or "{}")).get("project_id")
            m = next((m for m in (studio.models(pid) if pid else []) if m.get("train_job_id") == r["job_id"]), None)
            if m:
                upd["model_id"] = m["id"]
        mid = upd.get("model_id") or r["model_id"]
        if mid and jb.get("status") == "completed":
            try:
                loss, key = final_loss(studio.model_metrics(mid))
            except Exception as e:  # noqa: BLE001
                loss, key = None, None
                out(f"run {r['id']}: metrics not readable ({e})")
            upd["final_loss"] = loss
            upd["loss_note"] = key or "not reported by Studio"
        sets = ", ".join(f"{k}=?" for k in upd)
        with con:
            con.execute(f"UPDATE training_runs SET {sets} WHERE id=?", (*upd.values(), r["id"]))
        r.update(upd)
    con.close()
    return rows


def record_export(db: str, model_id: str, path: str) -> int:
    con = _con(db)
    with con:
        n = con.execute("UPDATE training_runs SET export_path=? WHERE model_id=?",
                        (str(Path(path).resolve()), model_id)).rowcount
    con.close()
    return n


def record_success(db: str, export_path: Optional[str], checkpoint: str, results: list[dict],
                   run_id: Optional[str] = None) -> Optional[int]:
    """Measured success of `eval policy` onto the matching ledger row (export path first, then model name)."""
    k, n = sum(bool(r["success"]) for r in results), len(results)
    con = _con(db)
    row = None
    if export_path:
        row = con.execute("SELECT id FROM training_runs WHERE export_path=? ORDER BY id DESC LIMIT 1",
                          (str(Path(export_path).resolve()),)).fetchone()
    if row is None:
        row = con.execute("SELECT id FROM training_runs WHERE model_name=? ORDER BY id DESC LIMIT 1",
                          (checkpoint,)).fetchone()
    if row is None:
        con.close()
        return None
    with con:
        con.execute("UPDATE training_runs SET success_k=?, success_n=?, eval_run_id=? WHERE id=?",
                    (k, n, run_id, row["id"]))
    con.close()
    return row["id"]


def rows(db: str) -> list[dict]:
    if not Path(db).is_file():
        return []
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM training_runs ORDER BY id")]
    except sqlite3.Error:
        return []
    finally:
        con.close()


def table(rs: list[dict]) -> list[str]:
    """Markdown table of all runs; every missing number says so."""
    def nm(v, fmt="{}"):
        return fmt.format(v) if v is not None else "not measured"
    out = ["| # | policy | dataset | episodes | scenario mix | start | duration | final loss | export | success |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        mix = ", ".join(f"{k} {v}" for k, v in json.loads(r["scenario_mix"] or "{}").items()) or "not measured"
        loss = (f"{r['final_loss']:.4f} ({r['loss_note']})" if r["final_loss"] is not None
                else (r["loss_note"] or "not measured"))
        succ = (f"{r['success_k']}/{r['success_n']} ({r['success_k'] / r['success_n']:.0%})"
                if r["success_n"] else "not measured")
        out.append(f"| {r['id']} | {r['policy']} | {r['dataset_name'] or r['dataset_id']} | {r['episode_count']} | "
                   f"{mix} | {r['started']} | {nm(r['duration_s'], '{:.0f} s')} | {loss} | "
                   f"{r['export_path'] or 'not exported'} | {succ} |")
    return out


def chart(out: Path, rs: list[dict], event_host: Optional[str]) -> str:
    """18_ledger_success_vs_demos: measured success against episode count, one line per policy type."""
    from .benchcharts import source_label
    from .report import BLUES, INK, S1, S2, S3, _badge, _no_data, _save, plt
    from .stats import wilson
    done = [r for r in rs if r["success_n"]]
    if not done:
        return _no_data(out, "18_ledger_success_vs_demos", "Training ledger: success against demos",
                        "not measured: no ledger run has an `eval policy` result yet")
    fig, ax = plt.subplots()
    pols = sorted({r["policy"] or "?" for r in done})
    colors = [S1, S2, S3] + BLUES
    data = {}
    for i, pol in enumerate(pols):
        pts = sorted((r["episode_count"], wilson(r["success_k"], r["success_n"]), r) for r in done
                     if (r["policy"] or "?") == pol)
        x = [p[0] for p in pts]
        y = [p[1].p * 100 for p in pts]
        lo = [max(0.0, (p[1].p - p[1].lo) * 100) for p in pts]
        hi = [max(0.0, (p[1].hi - p[1].p) * 100) for p in pts]
        ax.errorbar(x, y, yerr=[lo, hi], marker="o", color=colors[i % len(colors)], capsize=4, label=pol)
        for xi, yi, p in zip(x, y, pts):
            ax.text(xi, yi + 3, f"{p[1].k}/{p[1].n}", ha="center", fontsize=8, color=INK)
        data[pol] = [{"episodes": p[0], "run": p[2]["id"], **p[1].as_dict()} for p in pts]
    ax.set_xlabel("demo episodes in the training dataset")
    ax.set_ylabel("pick and present success, % (Wilson 95%)")
    ax.set_ylim(0, 110)
    ax.legend(loc="lower right")
    ax.set_title("Training ledger: success against demos")
    _badge(fig, source_label({r.get("host") for r in done}, event_host))
    return _save(fig, out, "18_ledger_success_vs_demos", data)
