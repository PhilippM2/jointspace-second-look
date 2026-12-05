"""Milestones (job B 5): a named snapshot of the measured numbers, to see what each optimization changed.

`secondlook milestone add "<name>"` stores, from the database as it is now:
  inspection     latest benchmark session per view: median / p95 ms per precision and device (`inspect bench`)
  policy         policy inference latency: the latest `loadbench` case "front end closed, models on", else the
                 latest run that ran the policy (median / p99 ms)
  cycle          median cycle time of the latest run with sorted bricks (any kind; its source is kept)
  energy         median net package energy per sorted brick in that run (J), or why not measured
  busy           busy share per processor in that run: CPU from /proc/stat over the run; each inference device
                 as our inference time on it / sorted-brick time ("ours")
  time_to_ready  start to first action (`startup-bench`): median cold and cached seconds of the latest session
  sorting        latest `eval sort` run: accuracy, escaped defects (defects that reached the good bin), false rejects,
                 share to review, with Wilson intervals; absent when no evaluation exists
Every missing value is stored as null with the reason under "not_measured". Table: milestones.
"""
from __future__ import annotations

import json
import socket
import sqlite3
import statistics
import time
from typing import Any, Optional

# the measures charted across milestones: (key, label, unit, getter)
MEASURES = [
    ("inspection_ms", "inspection latency (side view, best device)", "ms"),
    ("policy_ms", "policy latency", "ms"),
    ("cycle_s", "cycle time (median)", "s"),
    ("energy_j", "energy per brick", "J"),
    ("cpu_busy", "CPU busy share", "%"),
    ("ready_s", "time to ready (cached)", "s"),
    ("accuracy", "sorting accuracy", "%"),
    ("escaped", "escaped defects", "%"),
]


def _rows(con: sqlite3.Connection, sql: str, args: tuple = ()) -> list[dict]:
    try:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(sql, args)]
    except sqlite3.OperationalError:
        return []


def snapshot(db: str) -> dict[str, Any]:
    from ..core.bins import flagged, outcomes
    from ..logging.db import connect
    from .stats import wilson
    con = connect(db)
    why: dict[str, str] = {}
    out: dict[str, Any] = {}

    # inspection: latest benchmark session per view
    from ..inspect_train.bench import LATEST_SESSION_SQL
    bench = [b for b in _rows(con, LATEST_SESSION_SQL) if b.get("median_ms") is not None]
    out["inspection"] = [{k: b.get(k) for k in ("view", "precision", "device", "device_name", "mode", "median_ms",
                                                 "p95_ms", "energy_j", "host", "t_wall")} for b in bench]
    if not bench:
        why["inspection"] = "no benchmark: run `secondlook inspect bench --view side`"

    # policy latency
    pol = None
    for r in _rows(con, "SELECT run_id, kind, label, json, t_wall FROM loop_timing ORDER BY id DESC"):
        d = json.loads(r["json"])
        lat = d.get("policy_latency")
        if not lat:
            continue
        if r["kind"] == "loadbench" and not (d.get("front_end") == "closed" and d.get("models") == "on"):
            continue
        pol = {"median_ms": lat["median_ms"], "p99_ms": lat["p99_ms"], "n": lat["n"],
               "from": r["label"] or f"run {r['run_id']}", "t_wall": r["t_wall"]}
        break
    out["policy"] = pol
    if pol is None:
        why["policy"] = "no policy latency stored: run `secondlook loadbench --policy <export>` or a policy pick run"

    # latest run with sorted bricks: cycle, energy, busy
    run = next(iter(_rows(con, "SELECT r.* FROM runs r WHERE EXISTS (SELECT 1 FROM bricks b WHERE b.run_id=r.run_id "
                               "AND b.verdict NOT IN ('ABORTED','LOST')) ORDER BY r.started_wall DESC LIMIT 1")), None)
    out["run"] = None
    out["cycle"] = out["energy"] = None
    out["busy"] = {}
    if run is None:
        why["cycle"] = why["energy"] = why["busy"] = "no run with sorted bricks"
    else:
        rid = run["run_id"]
        out["run"] = {"run_id": rid, "source": run["source"], "kind": run["kind"], "started_wall": run["started_wall"]}
        bs = _rows(con, "SELECT * FROM bricks WHERE run_id=? AND verdict NOT IN ('ABORTED','LOST')", (rid,))
        cyc = [b["cycle_s"] for b in bs if b["cycle_s"] is not None]
        out["cycle"] = {"median_s": statistics.median(cyc), "n": len(cyc)} if cyc else None
        from ..core.energy import summarize
        es = summarize(bs)
        if es["median_net_j"] is not None:
            out["energy"] = {"median_net_j": es["median_net_j"], "median_gross_j": es["median_gross_j"], "n": es["n"]}
        elif es["net_below_noise"]:
            why["energy"] = (f"net energy below idle noise in run {rid} (total {es['median_gross_j']:.0f} J per brick)"
                             if es["median_gross_j"] is not None else f"net energy below idle noise in run {rid}")
        else:
            why["energy"] = f"not measured in run {rid}: {run.get('energy_note') or 'no energy counter readable'}"
        lt = next(iter(_rows(con, "SELECT json FROM loop_timing WHERE kind='run' AND run_id=? ORDER BY id DESC LIMIT 1",
                             (rid,))), None)
        cpu = json.loads(lt["json"]).get("cpu_busy") if lt else None
        if cpu is not None:
            out["busy"]["CPU"] = {"share": cpu, "how": "/proc/stat over the run"}
        models = json.loads(run["models_json"] or "{}") or {}
        total_ms = sum(cyc) * 1000.0
        if models and total_ms > 0 and run["inspect_mode"] != "mock":
            per: dict[str, float] = {}
            for lk in _rows(con, "SELECT view, latency_ms FROM looks WHERE run_id=? AND latency_ms IS NOT NULL", (rid,)):
                dev = (models.get(lk["view"]) or {}).get("device")
                if dev:
                    per[dev] = per.get(dev, 0.0) + lk["latency_ms"]
            for dev, ms in per.items():
                key = dev.split(".")[0].upper()
                if key == "CPU" and "CPU" in out["busy"]:
                    out["busy"]["CPU"]["ours"] = round(ms / total_ms, 4)
                else:
                    out["busy"][key] = {"share": round(ms / total_ms, 4),
                                        "how": "ours: inference time on it / sorted-brick time"}
        if not out["busy"]:
            why["busy"] = f"not measured in run {rid}" + (" (mock inspection)" if run["inspect_mode"] == "mock" else "")

    # time to ready
    sb = _rows(con, "SELECT * FROM startup_bench WHERE session=(SELECT session FROM startup_bench ORDER BY t_wall "
                    "DESC LIMIT 1)")
    if sb:
        cold = [r["seconds"] for r in sb if r["state"] == "cold"]
        cached = [r["seconds"] for r in sb if r["state"] == "cached"]
        out["time_to_ready"] = {"cold_s": statistics.median(cold) if cold else None,
                                "cached_s": statistics.median(cached) if cached else None,
                                "arm": sb[0]["arm"], "host": sb[0]["host"]}
    else:
        out["time_to_ready"] = None
        why["time_to_ready"] = "no startup benchmark: run `secondlook startup-bench`"

    # sorting accuracy from the latest evaluation
    ev = next(iter(_rows(con, "SELECT * FROM runs WHERE kind='eval_sort' ORDER BY started_wall DESC LIMIT 1")), None)
    out["sorting"] = None
    if ev is None:
        why["sorting"] = "no evaluation: run `secondlook eval sort --plan ...`"
    else:
        known = [b for b in _rows(con, "SELECT * FROM bricks WHERE run_id=?", (ev["run_id"],))
                 if b["verdict"] not in ("ABORTED", "LOST") and b["truth_defective"] is not None]
        if known:
            o = outcomes(known)
            ok = sum(flagged(b["verdict"]) == bool(b["truth_defective"]) for b in known)
            out["sorting"] = {"run_id": ev["run_id"], "source": ev["source"], "n": len(known),
                              "accuracy": wilson(ok, len(known)).as_dict(), "escaped": o["escaped"].as_dict(),
                              "false_reject": o["false_reject"].as_dict(), "review": o["review"].as_dict()}
        else:
            why["sorting"] = f"evaluation {ev['run_id']} has no bricks with known truth"
    con.close()
    out["not_measured"] = why
    return out


def values(snap: dict) -> dict[str, Optional[float]]:
    """The charted numbers of one snapshot (None = not measured)."""
    insp = [b for b in snap.get("inspection") or [] if b.get("view") == "side" and b.get("mode") != "sustained"] or \
        [b for b in snap.get("inspection") or [] if b.get("mode") != "sustained"]
    srt = snap.get("sorting") or {}

    def rate(k: str) -> Optional[float]:
        r = srt.get(k)
        return None if not r or not r.get("n") else 100.0 * r["p"]
    cpu = ((snap.get("busy") or {}).get("CPU") or {}).get("share")
    return {
        "inspection_ms": min(b["median_ms"] for b in insp) if insp else None,
        "policy_ms": (snap.get("policy") or {}).get("median_ms"),
        "cycle_s": (snap.get("cycle") or {}).get("median_s"),
        "energy_j": (snap.get("energy") or {}).get("median_net_j"),
        "cpu_busy": None if cpu is None else 100.0 * cpu,
        "ready_s": (snap.get("time_to_ready") or {}).get("cached_s"),
        "accuracy": rate("accuracy"),
        "escaped": rate("escaped"),
    }


def add(db: str, name: str) -> dict:
    from ..core.runner import git_commit
    from ..logging.db import connect
    snap = snapshot(db)
    con = connect(db)
    t = time.time()
    con.execute("INSERT INTO milestones (name, t_wall, git_commit, host, json) VALUES (?,?,?,?,?)",
                (name, t, git_commit(), socket.gethostname(), json.dumps(snap, default=float)))
    con.commit()
    con.close()
    return {"name": name, "t_wall": t, **snap}


def rows(db: str) -> list[dict]:
    from pathlib import Path
    if not Path(db).exists():
        return []
    con = sqlite3.connect(db)
    out = []
    for r in _rows(con, "SELECT * FROM milestones ORDER BY t_wall"):
        r["snapshot"] = json.loads(r.pop("json"))
        r["values"] = values(r["snapshot"])
        out.append(r)
    con.close()
    return out


def _fmt(key: str, v: Optional[float]) -> str:
    if v is None:
        return "not measured"
    unit = next(m[2] for m in MEASURES if m[0] == key)
    return f"{v:.1f}%" if unit == "%" else f"{v:.2f} {unit}" if unit in ("s", "J") else f"{v:.1f} {unit}"


def table(ms: list[dict]) -> list[str]:
    head = "| milestone | when | commit | " + " | ".join(m[1] for m in MEASURES) + " |"
    lines = [head, "|" + "---|" * (3 + len(MEASURES))]
    for r in ms:
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["t_wall"]))
        lines.append(f"| {r['name']} | {when} | {(r['git_commit'] or '?')[:7]} | "
                     + " | ".join(_fmt(m[0], r["values"][m[0]]) for m in MEASURES) + " |")
    return lines


def change(ms: list[dict], key: str) -> dict:
    """Start value (first milestone that measured it), latest value, change."""
    pts = [(r["name"], r["values"][key]) for r in ms if r["values"][key] is not None]
    if not pts:
        return {"start": None, "latest": None, "change": None, "n": 0}
    return {"start": pts[0][1], "latest": pts[-1][1], "change": pts[-1][1] - pts[0][1], "n": len(pts),
            "start_name": pts[0][0], "latest_name": pts[-1][0]}


def chart(out: Any, ms: list[dict], helpers: dict) -> str:
    """Report chart 20: one line chart per measure across milestones."""
    plt = helpers["plt"]
    _save, _no_data, _badge = helpers["_save"], helpers["_no_data"], helpers["_badge"]
    S1, MUTED, INK = helpers["S1"], helpers["MUTED"], helpers["INK"]
    name = "20_milestones"
    if not ms:
        return _no_data(out, name, "Milestones", "no milestones: `secondlook milestone add \"baseline\"`")
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    x = list(range(len(ms)))
    labels = [r["name"] for r in ms]
    data = {}
    for ax, (key, label, unit) in zip(axes.flat, MEASURES):
        ys = [r["values"][key] for r in ms]
        data[key] = ys
        pts = [(i, y) for i, y in zip(x, ys) if y is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=S1, marker="o", lw=2)
            c = change(ms, key)
            ax.set_title(f"{label}\n{_fmt(key, c['start'])} → {_fmt(key, c['latest'])}", fontsize=9)
            for i, y in pts:
                ax.annotate(_fmt(key, y).replace(" not measured", ""), (i, y), textcoords="offset points",
                            xytext=(0, 6), ha="center", fontsize=7, color=INK)
            lo, hi = min(p[1] for p in pts), max(p[1] for p in pts)
            pad = max((hi - lo) * 0.25, abs(hi) * 0.1, 1e-6)      # flat lines stay flat (no float-noise slope)
            ax.set_ylim(lo - pad, hi + pad)
            ax.ticklabel_format(axis="y", useOffset=False, style="plain")
            ax.set_ylabel(unit, fontsize=8)
        else:
            ax.set_title(f"{label}\nnot measured", fontsize=9, color=MUTED)
            ax.set_yticks([])
            ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center", va="center", color=MUTED)
        ax.set_xticks(x, labels, rotation=30, ha="right", fontsize=7)
    _badge(fig, "MEASURED")
    return _save(fig, out, name, {"milestones": labels, "values": data})
