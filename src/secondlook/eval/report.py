"""`secondlook report`: every chart from spec 11 as PNG (slide size) + its data as JSON + summary.md.

Every number comes from the database. Charts built from mock runs carry a visible
"MOCK DATA" badge; benchmark charts name the machine they were measured on.
Palette: validated categorical slots 1-3 (blue, orange, aqua) on white; orange and aqua
are below 3:1 contrast, so every bar carries a visible value label and summary.md has the table.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .stats import confusion, timing, wilson  # noqa: E402

INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
S1, S2, S3, MUTED = "#257de0", "#f47230", "#00b894", "#9c9c9c"
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
FACES = ["studs", "front", "back", "jawL", "jawR", "bottom"]


def _style() -> None:
    plt.rcParams.update({
        "figure.figsize": (8, 4.5), "figure.dpi": 200, "savefig.dpi": 200, "font.size": 10,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.titlelocation": "left", "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "legend.frameon": False, "legend.labelcolor": INK2,
    })


def _badge(fig: Any, text: str) -> None:
    fig.text(0.985, 0.975, text, ha="right", va="top", fontsize=9, fontweight="bold", color=INK,
             bbox={"boxstyle": "round,pad=0.35", "fc": "#f9f9f9", "ec": INK, "lw": 1.0})


def _save(fig: Any, out: Path, name: str, data: dict) -> str:
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / f"{name}.png", facecolor=SURFACE)
    plt.close(fig)
    (out / f"{name}.json").write_text(json.dumps(data, indent=2, default=float))
    return name


def _rate_bars(ax: Any, labels: list[str], rates: list[Any], colors: list[str]) -> None:
    y = np.arange(len(labels))
    p = [r.p * 100 if r.n else 0 for r in rates]
    lo = [max(0.0, max(0.0, r.p - r.lo) * 100) if r.n else 0 for r in rates]
    hi = [max(0.0, max(0.0, r.hi - r.p) * 100) if r.n else 0 for r in rates]
    ax.barh(y, p, height=0.45, color=colors, edgecolor=SURFACE, linewidth=2)
    ax.errorbar(p, y, xerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    for yi, r in zip(y, rates):
        txt = f"{r.p:.0%}  [{r.lo:.0%}, {r.hi:.0%}]  ({r.k}/{r.n})" if r.n else "no trials"
        ax.text(102, yi, txt, va="center", ha="left", color=INK, fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 160)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("percent (bars: Wilson 95% interval)")
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def _no_data(out: Path, name: str, title: str, why: str) -> str:
    fig, ax = plt.subplots()
    ax.axis("off")
    ax.set_title(title)
    import textwrap
    head, body = ("NOT MEASURED", why.split(":", 1)[1].strip()) if why.startswith("not measured:") else ("NO DATA", why)
    ax.text(0.5, 0.5, head + "\n" + "\n".join(textwrap.wrap(body, 70)), ha="center", va="center", color=INK2,
            fontsize=12, transform=ax.transAxes)
    return _save(fig, out, name, {"no_data": why})


def _short_error(note: Optional[str]) -> str:
    """One table-safe line: the most specific part of an OpenVINO error (after its last '[GPU]'/'[NPU]' tag)."""
    text = " ".join((note or "").split())
    for tag in ("[GPU]", "[NPU]", "[CPU]"):
        if tag in text:
            text = tag + text.rsplit(tag, 1)[1]
            break
    return text.replace("|", "/")[:180]


def startup_section(db: str) -> list[str]:
    """Start-to-first-action, cold vs model cache, from the latest `secondlook startup-bench` session."""
    from .startup import latest, summary
    rows = latest(db)
    if not rows:
        return ["## Start to first action", "", "not measured (run `secondlook startup-bench`)", ""]
    r0 = rows[0]
    out = ["## Start to first action", "",
           f"{summary(rows)}. Host {r0['host']}, arm {r0['arm']}, inspect {r0['inspect']}, session {r0['session']}. "
           "Process start to the first arm action (reset). Cold = empty OpenVINO model cache; the OS file cache "
           "was not dropped (root only); the policy compile has no cache.", "",
           "| state | run | seconds | model compile |", "|---|---|---|---|"]
    for r in rows:
        comp = ", ".join(f"{v} {m['compile_s']:.2f} s ({m['device']})" for v, m in r["models"].items()) or "none"
        out.append(f"| {r['state']} | {r['run']} | {r['seconds']:.2f} | {comp} |")
    return out + [""]


def _bins_of(run: Any) -> int:
    """bins setting of the run (stored config snapshot); runs from before the setting existed had 2."""
    try:
        return int((json.loads(run["config_json"] or "{}") or {}).get("bins", 2))
    except (TypeError, ValueError, KeyError, IndexError):
        return 2


def models_section(cfg: Any) -> list[str]:
    """Inspection model per enabled view, from its metadata.json: model, test AUROC, INT8 status."""
    if cfg is None:
        return []
    out = ["## Inspection models", "", "| view | model | test AUROC | INT8 |", "|---|---|---|---|"]
    for v in cfg.active_views():
        p = Path(v.model or "") / "metadata.json"
        if not v.model or not p.is_file():
            out.append(f"| {v.name} | not trained | not measured | not measured |")
            continue
        m = json.loads(p.read_text())
        name = ((m.get("train_info") or {}).get("model")) or "patchcore"
        auc = (m.get("test") or {}).get("auroc")
        q = m.get("int8") or {}
        if q.get("status") == "failed":
            qs = "quantization FAILED, FP16 used: " + (q.get("error") or "").splitlines()[-1][:120].replace("|", "/")
        elif q:
            qs = q.get("verdict", "")
        else:
            qs = "not quantized"
        out.append(f"| {v.name} | {name} | {f'{auc:.3f}' if auc is not None else 'not measured'} | {qs} |")
    return out + [""]


def scenario_section(known: list[dict], prow: list[dict], rate: Any, mock: bool) -> list[str]:
    """Sorting accuracy (bricks) and pick success (policy trials) per trial-plan scenario."""
    from ..core.config import SCENARIOS
    scen = [x for x in SCENARIOS if any((b.get("scenario") or "plain") == x for b in known + prow)]
    if not any((b.get("scenario") or "plain") != "plain" for b in known + prow):
        return []
    from ..core.bins import flagged, outcomes
    out = ["## Per scenario" + (" (MOCK DATA)" if mock else ""), "",
           "| scenario | sorting accuracy | defects to the good bin | good to defective | to review | pick success | "
           "top look skipped |", "|---|---|---|---|---|---|---|"]
    for x in scen:
        bs = [b for b in known if (b.get("scenario") or "plain") == x]
        ok = sum(flagged(b["verdict"]) == bool(b["truth_defective"]) for b in bs)
        o = outcomes(bs)
        three = " | ".join(rate(o[k]) if o[k].n else "not measured" for k in ("escaped", "false_reject", "review"))
        ps = [p for p in prow if (p.get("scenario") or "plain") == x]
        acc = rate(wilson(ok, len(bs))) if bs else "not measured"
        pick = rate(wilson(sum(p["success"] for p in ps), len(ps))) if ps else "not measured"
        skip = f"{sum(1 for b in bs if b.get('top_skipped'))} of {len(bs)}" if bs else "-"
        out.append(f"| {x} | {acc} | {three} | {pick} | {skip} |")
    return out + [""]


def energy_summary(bricks: list[dict], run: Any) -> str:
    """Median net package energy per sorted brick, or "not measured" with the reason."""
    keys = run.keys() if hasattr(run, "keys") else []
    note = run["energy_note"] if "energy_note" in keys else None
    base = run["energy_baseline_w"] if "energy_baseline_w" in keys else None
    from ..core.energy import BELOW_NOISE, summarize
    es = summarize([dict(b) for b in bricks])
    if es["median_gross_j"] is None:
        return "not measured" + (f" ({note})" if note else "")
    bl = f"the {base:.1f} W idle baseline" if base is not None else "the idle baseline"
    tot = f"total {es['median_gross_j']:.0f} J"
    if es["median_net_j"] is not None:
        net = f"{es['median_net_j']:.0f} J net of {bl}"
    elif es["net_below_noise"]:
        nz = f", noise {es['median_noise_j']:.0f} J" if es["median_noise_j"] is not None else ""
        net = f"net of {bl} {BELOW_NOISE}{nz}"
    else:
        net = "net not measured (no idle baseline)"
    return f"median {tot}; {net}; {es['n_gross']} bricks, RAPL package"


def build_report(db: str, out_dir: str, run_id: Optional[str] = None, cfg: Any = None) -> Path:
    _style()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    run = (con.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone() if run_id else
           con.execute("SELECT * FROM runs WHERE kind='eval_sort' ORDER BY started_wall DESC LIMIT 1").fetchone())
    md: list[str] = ["# Second Look: evaluation report", ""]
    charts: list[str] = []
    if run is None:
        raise SystemExit(f"no eval_sort run in {db}: run `secondlook eval sort --plan ...` first")
    rid, source = run["run_id"], run["source"]
    mock = source == "mock"
    badge = "MOCK DATA - simulated, not measured" if mock else f"{source.upper()} RUN {rid}"
    cfgsnap = json.loads(run["config_json"]) if run["config_json"] else {}
    vs = [v for v in cfgsnap.get("views") or [] if v.get("enabled", True)]
    seen = [f for f in FACES if any(f in v.get("faces", []) for v in vs) and not f.startswith("jaw")] \
        or ["studs", "front", "back"]
    visible = set(seen)
    blind = [f for f in FACES if f not in visible]
    coverage = (f"the views see {len(seen)} of {len(FACES)} faces ({', '.join(seen)}). Defects on "
                f"{', '.join(blind)} can only be caught by chance.")
    dec = cfgsnap.get("decision", {"threshold": 0.5, "uncertain_margin": 0.08})
    md += [f"Sorting run `{rid}`, source **{source}**" + (" (**MOCK DATA**)" if mock else "") +
           f", git {run['git_commit']}, arm {run['arm_mode']}, inspect {run['inspect_mode']}.", ""]

    bricks = [dict(r) for r in con.execute("SELECT * FROM bricks WHERE run_id=? ORDER BY brick", (rid,))]
    known = [b for b in bricks if b["verdict"] not in ("ABORTED", "LOST") and b["truth_defective"] is not None]
    aborted = sum(b["verdict"] == "ABORTED" for b in bricks)
    energy_line = energy_summary(bricks, run)
    from ..core.bins import flagged, outcomes
    cm = confusion([bool(b["truth_defective"]) for b in known], [flagged(b["verdict"]) for b in known])
    oc = outcomes(known)
    bins_n = _bins_of(run)

    # 1. sorting accuracy
    fig, ax = plt.subplots()
    _rate_bars(ax, ["accuracy", "defects caught (recall)", "precision"], [cm.accuracy, cm.recall, cm.precision],
               [S1, S1, S1])
    ax.set_title(f"Sorting accuracy, {len(known)} bricks with known truth ({aborted} aborted)")
    _badge(fig, badge)
    charts.append(_save(fig, out, "01_sorting_accuracy", {"run": rid, "source": source, **cm.as_dict(),
                                                          "aborted": aborted}))

    # 2. confusion matrix
    fig, ax = plt.subplots(figsize=(6, 4.5))
    M = np.array([[cm.tn, cm.fp], [cm.fn, cm.tp]])
    vmax = max(int(M.max()), 1)
    for i in range(2):
        for j in range(2):
            v = M[i, j]
            c = BLUES[min(len(BLUES) - 1, int(round(v / vmax * (len(BLUES) - 1))))]
            ax.add_patch(plt.Rectangle((j, 1 - i), 0.97, 0.97, color=c))
            ax.text(j + 0.485, 1 - i + 0.485, str(v), ha="center", va="center", fontsize=18, fontweight="bold",
                    color="#ffffff" if BLUES.index(c) >= 3 else INK)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.485, 1.485], ["sorted GOOD", "sorted DEFECTIVE"])
    ax.set_yticks([1.485, 0.485], ["truly good", "truly defective"])
    ax.grid(False)
    ax.set_title("Confusion matrix")
    _badge(fig, badge)
    charts.append(_save(fig, out, "02_confusion_matrix", {"tn": cm.tn, "fp": cm.fp, "fn": cm.fn, "tp": cm.tp}))

    # 3. the three bin outcomes: defects in the good bin, good bricks in the defect bin, share sent to review
    fig, ax = plt.subplots()
    _rate_bars(ax, ["defects that reached the good bin / defective", "good bricks sent to defective / good",
                    f"sent to review / all ({bins_n} bins)"], [oc["escaped"], oc["false_reject"], oc["review"]],
               [S2, S3, MUTED])
    ax.set_title("Where the bricks went: escaped defects, false rejects, review")
    _badge(fig, badge)
    charts.append(_save(fig, out, "03_escaped_and_false_rejects", {
        "bins": bins_n, "escaped": oc["escaped"].as_dict(), "false_reject": oc["false_reject"].as_dict(),
        "review": oc["review"].as_dict()}))

    # 4. defects caught by face
    fig, ax = plt.subplots()
    rates, labels, colors = [], [], []
    by_face = {}
    for f in FACES:
        on = [b for b in known if b["truth_face"] == f]
        r = wilson(sum(flagged(b["verdict"]) for b in on), len(on))
        by_face[f] = r.as_dict()
        rates.append(r)
        labels.append(f + ("" if f in visible else "  (never visible)"))
        colors.append(S1 if f in visible else MUTED)
    _rate_bars(ax, labels, rates, colors)
    ax.set_title(f"Defects caught by face (the views cover {len(seen)} of {len(FACES)} faces)")
    _badge(fig, badge)
    charts.append(_save(fig, out, "04_caught_by_face", by_face))

    # 5. score histogram with threshold and unsure band
    looks = [dict(r) for r in con.execute(
        "SELECT l.*, b.truth_face FROM looks l JOIN bricks b ON b.run_id=l.run_id AND b.brick=l.brick "
        "WHERE l.run_id=? AND l.present=1 AND l.score IS NOT NULL", (rid,))]
    on_defect = [lk["score"] for lk in looks if lk["face"] and lk["face"] == lk["truth_face"]]
    clean = [lk["score"] for lk in looks if not (lk["face"] and lk["face"] == lk["truth_face"])]
    T, m = float(dec.get("threshold", 0.5)), float(dec.get("uncertain_margin", 0.08))
    fig, ax = plt.subplots()
    bins = np.linspace(0, 1, 41)
    ax.axvspan(T - m, T + m, color=GRID, zorder=0, label=f"unsure band {T - m:.2f}-{T + m:.2f}")
    ax.hist(clean, bins=bins, color=S1, edgecolor=SURFACE, linewidth=1, label=f"looks at a clean face ({len(clean)})")
    ax.hist(on_defect, bins=bins, color=S2, edgecolor=SURFACE, linewidth=1, alpha=0.9,
            label=f"looks at the defective face ({len(on_defect)})")
    ax.axvline(T, color=INK, lw=1.5, ls="--", label=f"threshold {T:.2f}")
    ax.set_xlabel("score on the decision scale")
    ax.set_ylabel("looks")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.9))
    ax.set_title("Score distribution per look")
    _badge(fig, badge)
    charts.append(_save(fig, out, "05_score_histogram", {"threshold": T, "margin": m, "clean": clean,
                                                         "defect_face": on_defect}))

    # 6. one look vs second look on the same bricks
    both = [b for b in known if b["one_look_verdict"] in ("GOOD", "DEFECTIVE")]
    one = confusion([bool(b["truth_defective"]) for b in both], [b["one_look_verdict"] == "DEFECTIVE" for b in both])
    two = confusion([bool(b["truth_defective"]) for b in both], [flagged(b["verdict"]) for b in both])
    fig, ax = plt.subplots()
    _rate_bars(ax, ["one look: defects caught", "second look: defects caught", "one look: false rejects",
                    "second look: false rejects"], [one.recall, two.recall, one.false_reject, two.false_reject],
               [MUTED, S1, MUTED, S1])
    ax.set_title(f"One look vs second look, same {len(both)} bricks")
    _badge(fig, badge)
    charts.append(_save(fig, out, "06_one_vs_second_look", {"one_look": one.as_dict(), "second_look": two.as_dict()}))

    # 7 + 8. policy: success vs demo count, seen vs unseen
    prow = [dict(r) for r in con.execute(
        "SELECT p.* FROM policy_trials p WHERE p.run_id IN (SELECT run_id FROM runs r WHERE r.kind='eval_policy' AND "
        "r.started_wall = (SELECT MAX(started_wall) FROM runs r2 WHERE r2.kind='eval_policy' AND "
        "r2.demo_count = r.demo_count AND r2.policy_checkpoint = r.policy_checkpoint))")]
    pol_mock = any(p["source"] == "mock" for p in prow)
    pbadge = "MOCK DATA - invented success model" if pol_mock else "MEASURED"
    demos = sorted({p["demo_count"] for p in prow})
    if demos:
        fig, ax = plt.subplots()
        rs = [wilson(sum(p["success"] for p in prow if p["demo_count"] == d),
                     sum(1 for p in prow if p["demo_count"] == d)) for d in demos]
        x = np.arange(len(demos))
        ax.plot(x, [r.p * 100 for r in rs], color=S1, lw=2, marker="o", ms=8, mec=SURFACE, mew=2)
        ax.errorbar(x, [r.p * 100 for r in rs], yerr=[[max(0.0, r.p - r.lo) * 100 for r in rs], [max(0.0, r.hi - r.p) * 100 for r in rs]],
                    fmt="none", ecolor=INK, capsize=4, elinewidth=1.2)
        for xi, r in zip(x, rs):
            ax.annotate(f"{r.p:.0%} ({r.k}/{r.n})", (xi, r.p * 100), textcoords="offset points", xytext=(8, 8),
                        ha="left", color=INK, fontsize=9,
                        bbox={"boxstyle": "round,pad=0.2", "fc": SURFACE, "ec": "none"})
        ax.set_xticks(x, [f"{d} demos" for d in demos])
        ax.set_ylim(0, 105)
        ax.set_ylabel("pick-and-present success, % (Wilson 95%)")
        ax.set_title("Pick success against demo count")
        _badge(fig, pbadge)
        charts.append(_save(fig, out, "07_pick_vs_demos", {str(d): r.as_dict() for d, r in zip(demos, rs)} |
                            {"source": "mock" if pol_mock else "measured"}))
        fig, ax = plt.subplots()
        w = 0.36
        data8 = {}
        for k, (seen, col, lab) in enumerate(((True, S1, "seen cells"), (False, S2, "unseen cells"))):
            rr = [wilson(sum(p["success"] for p in prow if p["demo_count"] == d and bool(p["seen"]) == seen),
                         sum(1 for p in prow if p["demo_count"] == d and bool(p["seen"]) == seen)) for d in demos]
            xs = x + (k - 0.5) * w
            ax.bar(xs, [r.p * 100 if r.n else 0 for r in rr], width=w - 0.04, color=col, label=lab,
                   edgecolor=SURFACE, linewidth=2)
            ax.errorbar(xs, [r.p * 100 if r.n else 0 for r in rr],
                        yerr=[[max(0.0, r.p - r.lo) * 100 if r.n else 0 for r in rr], [max(0.0, r.hi - r.p) * 100 if r.n else 0 for r in rr]],
                        fmt="none", ecolor=INK, capsize=3, elinewidth=1)
            for xi, r in zip(xs, rr):
                ax.text(xi, 2, f"{r.k}/{r.n}", ha="center", va="bottom", color="#ffffff" if col == S1 else INK, fontsize=8)
            data8[lab] = {str(d): r.as_dict() for d, r in zip(demos, rr)}
        ax.set_xticks(x, [f"{d} demos" for d in demos])
        ax.set_ylim(0, 110)
        ax.set_ylabel("success, % (Wilson 95%)")
        ax.legend(loc="upper left")
        ax.set_title("Seen vs unseen table positions")
        _badge(fig, pbadge)
        charts.append(_save(fig, out, "08_seen_vs_unseen", data8))
    else:
        charts.append(_no_data(out, "07_pick_vs_demos", "Pick success against demo count",
                               "run `secondlook eval policy --plan ... --checkpoint ... --demos N`"))
        charts.append(_no_data(out, "08_seen_vs_unseen", "Seen vs unseen table positions", "no policy trials"))

    # 9. time per stage
    st: dict[str, list[float]] = {}
    for r in con.execute("SELECT stage, duration_s FROM stage_timings WHERE run_id=?", (rid,)):
        st.setdefault(r["stage"], []).append(r["duration_s"])
    cyc = timing([b["cycle_s"] for b in bricks if b["verdict"] not in ("ABORTED", "LOST")])
    order = sorted(st, key=lambda s: -float(np.median(st[s])))
    tdata = {s: timing(v) for s, v in st.items()}
    fig, ax = plt.subplots()
    y = np.arange(len(order))
    med = [tdata[s]["median"] for s in order]
    p95 = [tdata[s]["p95"] for s in order]
    ax.barh(y, med, height=0.45, color=S1, edgecolor=SURFACE, linewidth=2, label="median")
    ax.scatter(p95, y, marker="|", s=250, color=INK, label="p95", zorder=3)
    for yi, mm, pp, s in zip(y, med, p95, order):
        ax.text(max(pp, mm) * 1.02 + 0.05, yi, f"{mm:.2f}s (p95 {pp:.2f}s, n={tdata[s]['n']})", va="center",
                color=INK, fontsize=9)
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlim(0, max(p95 + [1]) * 1.6)
    ax.set_xlabel("seconds per stage occurrence")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title(f"Time per stage (cycle median {cyc['median'] or 0:.1f}s, p95 {cyc['p95'] or 0:.1f}s)")
    _badge(fig, badge + ("  (mock arm durations are fixed constants)" if mock else ""))
    charts.append(_save(fig, out, "09_time_per_stage", {"stages": tdata, "cycle": cyc}))

    # 10. device and precision comparison (measured benchmarks)
    from ..inspect_train.bench import LATEST_SESSION_SQL
    try:
        bench_all = [dict(r) for r in con.execute(LATEST_SESSION_SQL)]   # each view's most recent bench session
    except sqlite3.OperationalError:
        bench_all = []
    failed = [b for b in bench_all if b["median_ms"] is None]
    bench = [b for b in bench_all if b["median_ms"] is not None]
    if bench:
        fig, ax = plt.subplots()
        labels = [f"{b['view']} {b['precision']} {b['device']}{' (computes ' + b['exec_precision'] + ')' if b.get('exec_precision') else ''}"
                  f"{' +policy' if b['mode'] == 'concurrent' else ' sustained' if b['mode'] == 'sustained' else ''}" for b in bench]
        y = np.arange(len(bench))
        colors = [S1 if b["precision"] == "FP16" else S3 for b in bench]
        ax.barh(y, [b["median_ms"] for b in bench], height=0.5, color=colors, edgecolor=SURFACE, linewidth=2)
        ax.scatter([b["p95_ms"] for b in bench], y, marker="|", s=250, color=INK, zorder=3)
        for yi, b in zip(y, bench):
            e = f", {b['energy_j']:.2f} J" if b["energy_j"] is not None else ", energy not measured"
            ax.text(b["p95_ms"] * 1.03 + 2, yi, f"{b['median_ms']:.0f} ms (p95 {b['p95_ms']:.0f}{e})", va="center",
                    color=INK, fontsize=8)
        ax.set_yticks(y, labels, fontsize=8)
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=S1, label="FP16"), Patch(color=S3, label="INT8")], loc="upper left",
                  bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
        ax.invert_yaxis()
        ax.set_xlim(0, max(b["p95_ms"] for b in bench) * 1.7)
        ax.set_xlabel("ms per inspection incl. preprocessing (bar median, tick p95)")
        ax.grid(axis="y", visible=False)
        devs = sorted({f"{b['device']}={b['device_name']}" for b in bench})
        ax.set_title("Inspection latency by device and precision")
        fails = "; ".join(sorted({f"{b['view']} {b['precision']} on {b['device']} FAILED to compile" for b in failed}))
        fig.text(0.01, 0.01, "devices: " + "; ".join(devs) + (f"   |   {fails}" if fails else ""), fontsize=7, color=INK2)
        from .benchcharts import source_label
        _badge(fig, source_label({b.get("host") for b in bench}, getattr(cfg, "event_host", None)))
        charts.append(_save(fig, out, "10_device_precision", {"rows": [{k: v for k, v in b.items()
                                                                         if k != "samples_json"} for b in bench]}))
    else:
        charts.append(_no_data(out, "10_device_precision", "Inspection latency by device and precision",
                               "not measured: run `secondlook inspect bench --view side`"))
    from .benchcharts import bench_charts
    more, bench_md = bench_charts(con, out, bench, bricks, run, mock, getattr(cfg, "event_host", None), db)
    charts += more
    import sys as _sys
    from . import loopcharts
    c19, loop_md = loopcharts.chart_and_md(con, out, rid, loopcharts.helpers_from(_sys.modules[__name__]))
    charts.append(c19)
    from . import milestones as _ms
    mrows = _ms.rows(db)
    charts.append(_ms.chart(out, mrows, loopcharts.helpers_from(_sys.modules[__name__])))
    loop_md += ["## Milestones", ""] + (_ms.table(mrows) if mrows else
                                         ['No milestones: `secondlook milestone add "baseline"`.']) + [""]

    # summary.md
    def rate(r: Any) -> str:
        return f"{r.p:.1%} [{r.lo:.1%}, {r.hi:.1%}] ({r.k}/{r.n})" if r.n else "n/a"
    md += ["## Sorting" + (" (MOCK DATA)" if mock else ""), "",
           "| metric | value (Wilson 95%) |", "|---|---|",
           f"| accuracy | {rate(cm.accuracy)} |", f"| defects caught | {rate(cm.recall)} |",
           f"| precision | {rate(cm.precision)} |",
           f"| defects that reached the good bin | {rate(oc['escaped'])} |",
           f"| good bricks sent to defective | {rate(oc['false_reject'])} |",
           f"| sent to review ({bins_n} bins) | {rate(oc['review'])} |", f"| aborted cycles | {aborted} |",
           f"| energy per brick | {energy_line} |", "",
           f"Confusion: TN {cm.tn}, FP {cm.fp}, FN {cm.fn}, TP {cm.tp}.", "",
           "Face coverage: " + coverage, "",
           "| face | caught |", "|---|---|"] + [f"| {f} | {rate(wilson(int(by_face[f]['k']), int(by_face[f]['n'])))} |" for f in FACES] + [
           "", "## One look vs second look (same bricks)", "", "| | defects caught | false rejects |", "|---|---|---|",
           f"| one look | {rate(one.recall)} | {rate(one.false_reject)} |",
           f"| second look | {rate(two.recall)} | {rate(two.false_reject)} |", "",
           ] + scenario_section(known, prow, rate, mock or pol_mock) + startup_section(db) + [
           "## Time per stage", "", "| stage | median s | p95 s | n |", "|---|---|---|---|"] + [
           f"| {s} | {tdata[s]['median']:.2f} | {tdata[s]['p95']:.2f} | {tdata[s]['n']} |" for s in order] + [
           f"| whole cycle | {cyc['median'] or 0:.2f} | {cyc['p95'] or 0:.2f} | {cyc['n']} |", ""]
    if demos:
        md += ["## Pick and present" + (" (MOCK DATA: invented success model)" if pol_mock else ""), "",
               "| demos | all | seen cells | unseen cells | plain scene | other scenarios |", "|---|---|---|---|---|---|"]
        for d in demos:
            al = [p for p in prow if p["demo_count"] == d]

            def r_(sel):
                return rate(wilson(sum(p["success"] for p in al if sel(p)), sum(1 for p in al if sel(p))))
            md.append(f"| {d} | {r_(lambda p: True)} | {r_(lambda p: p['seen'])} | {r_(lambda p: not p['seen'])} | "
                      f"{r_(lambda p: (p.get('scenario') or 'plain') == 'plain')} | "
                      f"{r_(lambda p: (p.get('scenario') or 'plain') != 'plain')} |")
        md.append("")
    if bench:
        md += ["## Inspection latency (measured, latest benchmark session per view)", "",
               "`precision` names the IR file (FP16 = FP16-compressed weights, INT8 = NNCF-quantized); "
               "`computes` is what the device actually executes in (OpenVINO INFERENCE_PRECISION_HINT).", "",
               "| view | precision | IR weights | device | computes | mode | cold s | cached s | median ms | p95 ms | energy |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for b in bench:
            md.append(f"| {b['view']} | {b['precision']} | {b.get('ir_weights') or '?'} | {b['device']} ({b['device_name']}) | "
                      f"{b.get('exec_precision') or '?'} | {b['mode']} | "
                      f"{b['cold_compile_s']:.2f} | {b['cached_compile_s']:.2f} | {b['median_ms']:.1f} | {b['p95_ms']:.1f} | "
                      f"{'%.3f J' % b['energy_j'] if b['energy_j'] is not None else 'not measured'} |")
        for b in failed:
            md.append(f"| {b['view']} | {b['precision']} | {b.get('ir_weights') or '?'} | {b['device']} ({b['device_name']}) | "
                      f"- | {b['mode']} | - | - | **FAILED** | - | {_short_error(b.get('notes'))} |")
        md.append("")
    from . import ledger
    lrows = ledger.rows(db)
    charts.append(ledger.chart(out, lrows, getattr(cfg, "event_host", None)))
    lmd = ["## Training ledger", "", "Every training run started with `secondlook studio train`; success from "
           "`eval policy` on that run's export.", ""] + (ledger.table(lrows) if lrows else ["No training runs recorded."]) + [""]
    md += models_section(cfg) + bench_md + loop_md + lmd + ["## Charts", ""] + [f"![{c}]({c}.png)" for c in charts]
    # data for `secondlook deck` (and anyone else): per scenario, the ledger, and what the run was
    from ..core.config import SCENARIOS
    scen = []
    for x in SCENARIOS:
        bs = [b for b in known if (b.get("scenario") or "plain") == x]
        ps = [p for p in prow if (p.get("scenario") or "plain") == x]
        if bs or ps:
            ok = sum(flagged(b["verdict"]) == bool(b["truth_defective"]) for b in bs)
            scen.append({"scenario": x, "accuracy": wilson(ok, len(bs)).as_dict() if bs else None,
                         "pick": wilson(sum(p["success"] for p in ps), len(ps)).as_dict() if ps else None,
                         "top_skipped": sum(1 for b in bs if b.get("top_skipped"))})
    (out / "scenarios.json").write_text(json.dumps({"mock": mock or pol_mock, "rows": scen}, indent=2))
    (out / "ledger.json").write_text(json.dumps(lrows, indent=2, default=str))
    not_measured = {c: json.loads((out / f"{c}.json").read_text()).get("no_data") for c in charts}
    (out / "report_meta.json").write_text(json.dumps({
        "run": rid, "source": source, "mock": mock, "policy_mock": pol_mock, "bricks": len(bricks),
        "aborted": aborted, "cycle_s": cyc, "energy_per_brick": energy_line,
        "generated": __import__("time").strftime("%Y-%m-%d %H:%M"),
        "not_measured": {k: v for k, v in not_measured.items() if v}}, indent=2, default=float))
    (out / "summary.md").write_text("\n".join(md) + "\n")
    return out
