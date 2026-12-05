"""Benchmark charts for `secondlook report` (slide size, 16:9 at 1600x900 px).

  10_device_precision        latency per device per model, median and p95       (existed before)
  11_latency_distribution    every timed latency per device/model (box 25-75 %, whiskers 5-99 %)
  12_energy_per_inference    RAPL package joules per inspection
  13_power_while_inferring   RAPL package watts over the timed loop
  14_peak_temperature        package temperature peak during the sustained run
  15_cold_vs_cached          start to first action (startup-bench) and model compile, cold vs cache
  16_energy_per_brick        per-brick joules of the sorted run (gross and net of idle)
  17_alone_vs_policy         inspection latency alone vs while the policy runs (bench --policy)

Every chart says where its numbers come from: "MOCK DATA", "MEASURED on the event laptop (<host>)" or
"LAPTOP DATA: <host>, not the event machine" (cell.yaml event_host decides). A chart without data is drawn
as "NOT MEASURED" with the reason and the command that measures it.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, Optional

import numpy as np

from .report import INK, INK2, S1, S2, S3, SURFACE, _badge, _no_data, _save, plt

BENCH_CHARTS = [
    ("10_device_precision", "Latency per device and model (median, p95)", True),
    ("11_latency_distribution", "Latency distribution", False),
    ("12_energy_per_inference", "Energy per inference", False),
    ("13_power_while_inferring", "Power while inferring", False),
    ("14_peak_temperature", "Peak temperature under sustained load", False),
    ("15_cold_vs_cached", "Cold vs cached load time", False),
    ("16_energy_per_brick", "Energy per brick", False),
    ("17_alone_vs_policy", "Inspection latency alone vs while the policy runs", False),
]


def source_label(hosts: set, event_host: Optional[str], mock: bool = False) -> str:
    if mock:
        return "MOCK DATA"
    hosts = {h for h in hosts if h}
    names = ", ".join(sorted(hosts)) or "unknown host"
    if event_host and hosts == {event_host}:
        return f"MEASURED on the event laptop ({names})"
    why = "not the event machine" if event_host else "event_host not set in cell.yaml"
    return f"LAPTOP DATA: {names}, {why}"


def _label(b: dict) -> str:
    return f"{b['view']} {b['precision']} {b['device']}"


def _not_measured(out: Path, name: str, title: str, why: str) -> str:
    return _no_data(out, name, title, f"not measured: {why}")


def _hbars(ax: Any, labels: list[str], values: list[float], fmt: str, color: str = S1) -> None:
    y = np.arange(len(labels))
    ax.barh(y, values, height=0.5, color=color, edgecolor=SURFACE, linewidth=2)
    top = max(values) if values else 1
    for yi, v in zip(y, values):
        ax.text(v + top * 0.02, yi, fmt.format(v), va="center", color=INK, fontsize=9)
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(0, top * 1.3)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)


def energy_why() -> str:
    from ..core.energy import EnergyMeter
    return EnergyMeter().why or "the counter was unreadable during the benchmark"


def bench_charts(con: Any, out: Path, bench: list[dict], bricks: list[dict], run: Any, mock: bool,
                 event_host: Optional[str], db: str) -> tuple[list[str], list[str]]:
    """Charts 11-17 and their summary.md lines."""
    charts, md = [], []
    hosts = {b.get("host") for b in bench}
    label = source_label(hosts, event_host)
    single = [b for b in bench if b["mode"] == "single" and b["median_ms"] is not None]

    # 11 latency distribution
    rows = [(b, json.loads(b["samples_json"])) for b in single if b.get("samples_json")]
    if rows:
        fig, ax = plt.subplots()
        data = [s for _, s in rows]
        bp = ax.boxplot(data, vert=False, whis=(5, 99), showfliers=False, widths=0.5, patch_artist=True,
                        medianprops={"color": INK, "lw": 1.5})
        for patch in bp["boxes"]:
            patch.set(facecolor=S1, alpha=0.35, edgecolor=S1)
        for i, (b, s) in enumerate(rows, start=1):
            p95 = float(np.percentile(s, 95))
            ax.scatter([p95], [i], marker="|", s=200, color=S2, zorder=3)
            ax.text(float(np.percentile(s, 99)) * 1.02, i, f"median {np.median(s):.0f} ms, p95 {p95:.0f}, "
                    f"n={len(s)}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(1, len(rows) + 1), [_label(b) for b, _ in rows], fontsize=9)
        ax.set_xlim(0, max(float(np.percentile(s, 99)) for s in data) * 1.6)
        ax.invert_yaxis()
        ax.set_xlabel("ms per inspection incl. preprocessing (box 25-75 %, whiskers 5-99 %, orange tick p95)")
        ax.set_title("Latency distribution")
        _badge(fig, label)
        charts.append(_save(fig, out, "11_latency_distribution",
                            {"rows": [{"label": _label(b), "host": b["host"], "samples_ms": s} for b, s in rows]}))
    else:
        charts.append(_not_measured(out, "11_latency_distribution", "Latency distribution",
                                    "no latency samples stored; run `secondlook inspect bench --view side` "
                                    "(samples are stored from this version on)" if single else
                                    "run `secondlook inspect bench --view side`"))

    # 12 energy per inference, 13 power while inferring
    en = [b for b in single if b.get("energy_j") is not None]
    if en:
        fig, ax = plt.subplots()
        _hbars(ax, [_label(b) for b in en], [b["energy_j"] * 1000 for b in en], "{:.0f} mJ")
        ax.set_xlabel("mJ per inspection (RAPL package energy over the timed loop / inspections)")
        ax.set_title("Energy per inference")
        _badge(fig, label)
        charts.append(_save(fig, out, "12_energy_per_inference", {"rows": [{"label": _label(b),
                            "energy_j": b["energy_j"], "host": b["host"]} for b in en]}))
    else:
        charts.append(_not_measured(out, "12_energy_per_inference", "Energy per inference", energy_why()))
    pw = [b for b in single if b.get("power_w") is not None]
    if pw:
        fig, ax = plt.subplots()
        _hbars(ax, [_label(b) for b in pw], [b["power_w"] for b in pw], "{:.1f} W", S3)
        ax.set_xlabel("W, package, while inferring back to back (includes idle and other load)")
        ax.set_title("Power while inferring")
        _badge(fig, label)
        charts.append(_save(fig, out, "13_power_while_inferring", {"rows": [{"label": _label(b),
                            "power_w": b["power_w"], "host": b["host"]} for b in pw]}))
    else:
        why = energy_why() if not en else "this bench session predates the power column; rerun `inspect bench`"
        charts.append(_not_measured(out, "13_power_while_inferring", "Power while inferring", why))

    # 14 peak temperature under sustained load
    sus = [b for b in bench if b["mode"] == "sustained" and b.get("peak_temp_c") is not None]
    if sus:
        fig, ax = plt.subplots()
        _hbars(ax, [_label(b) for b in sus], [b["peak_temp_c"] for b in sus], "{:.0f} °C", S2)
        for i, b in enumerate(sus):
            ch = b.get("throughput_change")
            ax.text(2, i + 0.32, f"{b.get('duration_s') or 0:.0f} s sustained"
                    + (f", throughput {ch:+.0%} start to end" if ch is not None else ""), fontsize=7, color=SURFACE)
        ax.set_xlabel("°C, CPU package sensor, peak during the sustained run")
        ax.set_title("Peak temperature under sustained load")
        _badge(fig, label)
        charts.append(_save(fig, out, "14_peak_temperature", {"rows": [{"label": _label(b), "peak_temp_c":
                            b["peak_temp_c"], "duration_s": b.get("duration_s"),
                            "throughput_change": b.get("throughput_change"), "host": b["host"]} for b in sus]}))
    else:
        charts.append(_not_measured(out, "14_peak_temperature", "Peak temperature under sustained load",
                                    "run `secondlook inspect bench --view side --sustained-s 100`"))

    # 15 cold vs cached load time
    from .startup import latest as startup_latest
    st = startup_latest(db)
    comp = [b for b in single if b.get("cold_compile_s") is not None and b.get("cached_compile_s") is not None]
    if st or comp:
        fig, axes = plt.subplots(1, 2 if st and comp else 1, squeeze=False)
        k = 0
        data15: dict = {}
        if st:
            ax = axes[0][k]
            k += 1
            med = {s: statistics.median([r["seconds"] for r in st if r["state"] == s] or [0]) for s in ("cold", "cached")}
            ax.bar(["cold model cache", "with cache"], [med["cold"], med["cached"]], color=[S2, S1], width=0.5)
            for i, s in enumerate(("cold", "cached")):
                ax.text(i, med[s] * 1.02, f"{med[s]:.1f} s", ha="center", va="bottom", color=INK)
            ax.set_ylabel("s from process start to first arm action")
            n = sum(r["state"] == "cold" for r in st)
            ax.set_title(f"Start to first action (median of {n})", fontsize=10)
            ax.grid(axis="x", visible=False)
            data15["startup"] = {"median_s": med, "runs": st}
            hosts |= {r.get("host") for r in st}
        if comp:
            ax = axes[0][k]
            y = np.arange(len(comp))
            ax.barh(y - 0.18, [b["cold_compile_s"] for b in comp], height=0.35, color=S2, label="cold")
            ax.barh(y + 0.18, [b["cached_compile_s"] for b in comp], height=0.35, color=S1, label="cached")
            for yi, b in zip(y, comp):
                ax.text(b["cold_compile_s"], yi - 0.18, f" {b['cold_compile_s']:.2f} s", va="center", fontsize=8)
                ax.text(b["cached_compile_s"], yi + 0.18, f" {b['cached_compile_s']:.2f} s", va="center", fontsize=8)
            ax.set_yticks(y, [_label(b) for b in comp], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, max(b["cold_compile_s"] for b in comp) * 1.4)
            ax.set_xlabel("s to compile the inspection model")
            ax.legend(loc="lower right")
            ax.set_title("Model compile", fontsize=10)
            ax.grid(axis="y", visible=False)
            data15["compile"] = [{"label": _label(b), "cold_s": b["cold_compile_s"], "cached_s":
                                  b["cached_compile_s"]} for b in comp]
        fig.suptitle("Cold vs cached load time", x=0.01, ha="left", fontweight="bold", fontsize=12)
        _badge(fig, source_label(hosts, event_host))
        charts.append(_save(fig, out, "15_cold_vs_cached", data15))
    else:
        charts.append(_not_measured(out, "15_cold_vs_cached", "Cold vs cached load time",
                                    "run `secondlook startup-bench` and `secondlook inspect bench --view side`"))

    # 16 energy per brick
    eb = [b for b in bricks if b.get("energy_j") is not None and b.get("verdict") not in ("ABORTED", "LOST")]
    if eb:
        fig, ax = plt.subplots()
        x = [b["brick"] for b in eb]
        ax.bar(x, [b["energy_j"] for b in eb], color=S1, width=0.7, label="gross")
        from ..core.energy import BELOW_NOISE, net_shown
        shown = [net_shown(b.get("energy_net_j"), b.get("energy_noise_j")) for b in eb]
        net = [v for v, _ in shown]
        if any(v is not None for v in net):
            ax.bar(x, [v or 0 for v in net], color=S2, width=0.4, label="net of idle")
        for xi, (v, below) in zip(x, shown):          # never a negative bar: say it is in the idle noise
            if below:
                ax.text(xi, 0, BELOW_NOISE, rotation=90, ha="center", va="bottom", fontsize=7, color=INK)
        g = statistics.median(b["energy_j"] for b in eb)
        ax.axhline(g, color=INK, lw=1, ls="--")
        ax.text(x[-1], g, f" median {g:.0f} J", va="bottom", ha="right", fontsize=9, color=INK)
        ax.set_xlabel("brick")
        ax.set_ylabel("J per brick (RAPL package): total, net of idle")
        ax.legend(loc="upper left")
        ax.grid(axis="x", visible=False)
        ax.set_title("Energy per brick")
        run_host = run["host"] if run is not None and "host" in run.keys() else None
        _badge(fig, "MOCK DATA" if mock else source_label({run_host}, event_host))
        charts.append(_save(fig, out, "16_energy_per_brick", {"bricks": [{"brick": b["brick"], "energy_j":
                            b["energy_j"], "energy_net_j": v, "net_below_noise": below}
                            for b, (v, below) in zip(eb, shown)]}))
    else:
        why = (run["energy_note"] if run is not None and "energy_note" in run.keys() and run["energy_note"]
               else energy_why())
        charts.append(_not_measured(out, "16_energy_per_brick", "Energy per brick", why))

    # 17 alone vs while the policy runs
    conc = {(b["view"], b["precision"], b["device"]): b for b in bench
            if b["mode"] == "concurrent" and b["median_ms"] is not None}
    pairs = [(b, conc[(b["view"], b["precision"], b["device"])]) for b in single
             if (b["view"], b["precision"], b["device"]) in conc]
    if pairs:
        fig, ax = plt.subplots()
        y = np.arange(len(pairs))
        for off, idx, col, name in ((-0.18, 0, S1, "alone"), (0.18, 1, S2, "policy running")):
            med = [p[idx]["median_ms"] for p in pairs]
            p95 = [p[idx]["p95_ms"] for p in pairs]
            ax.barh(y + off, med, height=0.35, color=col, label=name)
            ax.scatter(p95, y + off, marker="|", s=120, color=INK, zorder=3)
            for yi, m, q in zip(y + off, med, p95):
                ax.text(q * 1.03, yi, f"{m:.0f} ms (p95 {q:.0f})", va="center", fontsize=8, color=INK)
        ax.set_yticks(y, [_label(a) for a, _ in pairs], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(p[1]["p95_ms"] for p in pairs) * 1.6)
        ax.set_xlabel("ms per inspection (bar median, tick p95)")
        ax.legend(loc="lower right")
        ax.grid(axis="y", visible=False)
        ax.set_title("Inspection latency alone vs while the policy runs")
        _badge(fig, label)
        charts.append(_save(fig, out, "17_alone_vs_policy", {"pairs": [{"label": _label(a), "alone_median_ms":
                            a["median_ms"], "alone_p95_ms": a["p95_ms"], "policy_median_ms": c["median_ms"],
                            "policy_p95_ms": c["p95_ms"], "notes": c.get("notes")} for a, c in pairs]}))
    else:
        charts.append(_not_measured(out, "17_alone_vs_policy", "Inspection latency alone vs while the policy runs",
                                    "run `secondlook inspect bench --view side --policy-xml <policy.xml>`"))

    made = set(charts)
    md += ["## Benchmark charts", "", f"Source: {label if bench else 'no benchmark session'}.", "",
           "| chart | existed before job 2 | data |", "|---|---|---|"]
    for name, title, existed in BENCH_CHARTS:
        data = json.loads((out / f"{name}.json").read_text()) if (out / f"{name}.json").is_file() else {}
        state = data["no_data"] if "no_data" in data else ("drawn" if name in made or name == "10_device_precision"
                                                            else "")
        md.append(f"| {title} (`{name}.png`) | {'yes' if existed else 'no, new'} | {state} |")
    md.append("")
    return charts, md
