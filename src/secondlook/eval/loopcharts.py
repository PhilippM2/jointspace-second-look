"""Report chart 19 and its table: loop timing of the reported run, and the latest `secondlook loadbench`."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

NAME = "19_loop_timing"


def latest(con: sqlite3.Connection, rid: Optional[str]) -> tuple[Optional[dict], dict[tuple[str, str], dict]]:
    """(this run's loop timing, the newest loadbench row per case)."""
    try:
        run_row = con.execute("SELECT json FROM loop_timing WHERE kind='run' AND run_id=? ORDER BY id DESC LIMIT 1",
                              (rid,)).fetchone() if rid else None
        rows = con.execute("SELECT json FROM loop_timing WHERE kind='loadbench' ORDER BY id DESC LIMIT 40").fetchall()
    except sqlite3.OperationalError:                     # database from before the table existed
        return None, {}
    cases: dict[tuple[str, str], dict] = {}
    for (j,) in rows:
        d = json.loads(j)
        cases.setdefault((d.get("front_end"), d.get("models")), d)
    return (json.loads(run_row[0]) if run_row else None), cases


def chart_and_md(con: sqlite3.Connection, out: Path, rid: Optional[str], helpers: dict) -> tuple[str, list[str]]:
    plt, np = helpers["plt"], helpers["np"]
    _save, _no_data, _badge = helpers["_save"], helpers["_no_data"], helpers["_badge"]
    S1, S2, S3, MUTED, INK = helpers["S1"], helpers["S2"], helpers["S3"], helpers["MUTED"], helpers["INK"]
    from .loadbench import CASES, compare
    run, cases = latest(con, rid)
    md = ["## Loop timing", ""]
    groups: list[tuple[str, dict]] = []
    if run:
        for name, lp in (run.get("loops") or {}).items():
            if lp.get("n"):
                groups.append((f"this run ({name})", lp))
        cams = run.get("cameras") or {}
        md += ["This run: " + ("; ".join(f"{k} control period median {v['median_ms']:.2f} ms, p99 {v['p99_ms']:.2f}, "
                                         f"max {v['max_ms']:.2f} (target {v['target_ms']} ms, {v['n']} ticks)"
                                         for k, v in (run.get("loops") or {}).items() if v.get("n"))
                                or "control period not measured"), ""]
        for k, v in cams.items():
            age = v.get("age")
            md.append(f"- camera {k}: frame age when used " +
                      (f"median {age['median_ms']:.1f} ms, p99 {age['p99_ms']:.1f}, max {age['max_ms']:.1f} ({age['n']} frames)"
                       if age else "not measured") +
                      f"; dropped frames {v['dropped'] if v.get('dropped') is not None else 'not measured'}")
        for w in run.get("not_measured") or []:
            md.append(f"- {w}")
        md.append("")
    else:
        md += ["This run: not measured (no loop timing stored; runs before job B 2 have none).", ""]
    for fe, m in CASES:
        r = cases.get((fe, m))
        lp = ((r or {}).get("loops") or {}).get("scripted")
        if lp and lp.get("n"):
            groups.append((f"front end {fe}, models {m}", lp | {"policy": r.get("policy_latency")}))
    if cases:
        any_r = next(iter(cases.values()))
        md += [f"Load bench (`secondlook loadbench`, arm {any_r.get('arm')}, {any_r.get('seconds')} s per case):", ""]
        md += compare(cases) + [""]
    else:
        md += ["Load bench: not measured (run `secondlook loadbench`).", ""]
    if not groups:
        return _no_data(out, NAME, "Control loop period", "not measured: no control loop ran (mock arm) and no "
                        "`secondlook loadbench` result"), md
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [3, 2]})
    y = np.arange(len(groups))
    h = 0.26
    for i, (key, col) in enumerate((("median_ms", S1), ("p99_ms", S3), ("max_ms", S2))):
        vals = [g[1][key] for g in groups]
        ax.barh(y + (i - 1) * h, vals, height=h, color=col, label=key.replace("_ms", ""))
        for yi, v in zip(y, vals):
            ax.text(v + 0.2, yi + (i - 1) * h, f"{v:.1f}", va="center", fontsize=7, color=INK)
    tgt = next((g[1].get("target_ms") for g in groups if g[1].get("target_ms")), None)
    if tgt:
        ax.axvline(tgt, color=INK, ls="--", lw=1, label=f"target {tgt:.0f} ms")
    ax.set_yticks(y, [g[0] for g in groups], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("control period (ms)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8, frameon=False)
    ax.set_title("Control period")
    pol = [(g[0], g[1].get("policy")) for g in groups if g[1].get("policy")]
    if pol:
        y2 = np.arange(len(pol))
        ax2.barh(y2 - 0.18, [p[1]["median_ms"] for p in pol], height=0.36, color=S1, label="median")
        ax2.barh(y2 + 0.18, [p[1]["p99_ms"] for p in pol], height=0.36, color=S3, label="p99")
        ax2.set_yticks(y2, [p[0].replace("front end ", "") for p in pol], fontsize=8)
        ax2.invert_yaxis()
        ax2.set_xlabel("policy inference latency (ms)")
        ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8, frameon=False)
        ax2.set_title("Policy latency")
    else:
        ax2.axis("off")
        ax2.text(0.5, 0.5, "policy latency\nnot measured", ha="center", va="center", color=MUTED)
    _badge(fig, "MEASURED")
    return _save(fig, out, NAME, {"run": run, "loadbench": {f"{k[0]}-{k[1]}": v for k, v in cases.items()}}), md


def helpers_from(mod: Any) -> dict:
    return {k: getattr(mod, k) for k in ("plt", "np", "_save", "_no_data", "_badge", "S1", "S2", "S3", "MUTED", "INK")}
