// History: the milestones (`secondlook milestone add "<name>"`) and one line chart per measure, each with its
// start value, latest value and change. Values come from /api/history; a measure a milestone did not have is a gap.
import { useEffect, useState } from "react";
import { getJSON } from "../live";
import { Card, Empty, PageHead, NM, useSize } from "../ui";

type Measure = { key: string; label: string; unit: string; start: number | null; latest: number | null; change: number | null; n: number; start_name?: string; latest_name?: string };
type Milestone = { name: string; t_wall: number; git_commit: string | null; host: string | null; values: Record<string, number | null>; busy: Record<string, { share: number }>; not_measured: Record<string, string> };

const HIGHER_BETTER = new Set(["accuracy"]);
const COLOR: Record<string, string> = { inspection_ms: "var(--npu)", policy_ms: "var(--igpu)", cycle_s: "var(--good)", energy_j: "var(--igpu)", cpu_busy: "var(--cpu)", ready_s: "var(--warn)", accuracy: "var(--good)", escaped: "var(--defect)" };
const TITLE: Record<string, string> = { inspection_ms: "Inspection latency", policy_ms: "Policy latency", cycle_s: "Cycle time", energy_j: "Energy per brick", cpu_busy: "Busy share", ready_s: "Time to ready", accuracy: "Sorting accuracy", escaped: "Escaped defects" };

function fmtV(v: number | null | undefined, unit: string): string {
  if (v === null || v === undefined) return "—";
  const d = Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2;
  return `${v.toFixed(d)}${unit === "%" ? "%" : ` ${unit}`}`;
}

function Line({ series, n, labels }: { series: { color: string; pts: (number | null)[]; label?: string }[]; n: number; labels: string[] }) {
  const [ref, sz] = useSize<HTMLDivElement>();
  const all = series.flatMap((s) => s.pts.filter((v): v is number => v !== null));
  if (!all.length) return null;
  let lo = Math.min(...all), hi = Math.max(...all);
  if (hi - lo < 1e-9) { const p = Math.abs(hi) * 0.1 || 1; lo -= p; hi += p; }
  const pad = (hi - lo) * 0.12; lo -= pad; hi += pad;
  const W = Math.max(60, sz.w), H = Math.max(40, sz.h), X = (i: number) => 14 + (n <= 1 ? (W - 28) / 2 : (i * (W - 28)) / (n - 1)), Y = (v: number) => 8 + (1 - (v - lo) / (hi - lo)) * (H - 22);
  return (
    <div ref={ref} style={{ width: "100%", height: "100%" }}>{sz.w > 0 && <svg width={W} height={H} style={{ display: "block" }}>
      {[0.25, 0.5, 0.75].map((f) => <line key={f} x1={0} x2={W} y1={8 + f * (H - 22)} y2={8 + f * (H - 22)} stroke="#1a2438" vectorEffect="non-scaling-stroke" />)}
      {series.map((s, k) => {
        const segs: string[] = []; let cur = "";
        s.pts.forEach((v, i) => { if (v === null) { if (cur) segs.push(cur); cur = ""; } else cur += `${cur ? "L" : "M"}${X(i)},${Y(v)}`; });
        if (cur) segs.push(cur);
        return (<g key={k}>{segs.map((d, i) => <path key={i} d={d} fill="none" stroke={s.color} strokeWidth={2} vectorEffect="non-scaling-stroke" />)}
          {s.pts.map((v, i) => v !== null && <circle key={i} cx={X(i)} cy={Y(v)} r={3} fill={s.color} vectorEffect="non-scaling-stroke" />)}</g>);
      })}
      {labels.map((l, i) => <text key={i} x={X(i)} y={H - 2} fontSize={9.5} fill="var(--faint)" textAnchor="middle" fontFamily="JetBrains Mono">{l}</text>)}
      {series.length === 1 && series[0].pts.map((v, i) => v !== null && (i === 0 || i === series[0].pts.length - 1) && <text key={`v${i}`} x={X(i) + 6} y={Y(v) - 6} fontSize={10} fill="var(--muted)" fontFamily="JetBrains Mono">{v.toFixed(Math.abs(v) >= 100 ? 0 : 1)}</text>)}
    </svg>}</div>
  );
}

function MeasureCard({ m, ms }: { m: Measure; ms: Milestone[] }) {
  const labels = ms.map((_, i) => `M${i + 1}`);
  const better = m.change === null || m.change === 0 ? null : HIGHER_BETTER.has(m.key) ? m.change > 0 : m.change < 0;
  const rel = m.change !== null && m.start ? (100 * m.change) / Math.abs(m.start) : null;
  const badge = m.n < 2 ? null : m.unit === "%" ? `${m.change! > 0 ? "+" : ""}${m.change!.toFixed(1)} pts` : rel !== null ? `${rel > 0 ? "+" : ""}${rel.toFixed(0)}%` : `${m.change! > 0 ? "+" : ""}${m.change!.toFixed(2)}`;
  const busyDevs = m.key === "cpu_busy" ? [...new Set(ms.flatMap((x) => Object.keys(x.busy || {})))] : [];
  const series = m.key === "cpu_busy" && busyDevs.length
    ? busyDevs.map((d) => ({ color: d === "CPU" ? "var(--cpu)" : d.startsWith("GPU") ? "var(--igpu)" : "var(--npu)", pts: ms.map((x) => (x.busy?.[d]?.share !== undefined ? 100 * x.busy[d].share : null)), label: d }))
    : [{ color: COLOR[m.key] ?? "var(--good)", pts: ms.map((x) => x.values[m.key] ?? null), label: m.key }];
  const why = ms.length ? ms[ms.length - 1].not_measured?.[{ inspection_ms: "inspection", policy_ms: "policy", cycle_s: "cycle", energy_j: "energy", cpu_busy: "busy", ready_s: "time_to_ready", accuracy: "sorting", escaped: "sorting" }[m.key] ?? ""] : null;
  return (
    <Card title={TITLE[m.key] ?? m.label} meta={m.unit === "%" && m.key !== "cpu_busy" ? "% of bricks" : m.unit}>
      <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
        <div className="row">
          <span className="mono" style={{ fontSize: 24, fontWeight: 600, color: m.latest === null ? "var(--faint)" : "var(--text)" }}>{fmtV(m.latest, m.unit)}</span>
          {badge && <span className="chip" style={{ marginLeft: "auto", color: better === null ? "var(--muted)" : better ? "var(--ok)" : "var(--stop)", borderColor: "currentColor" }}>{badge}</span>}
        </div>
        {busyDevs.length > 1 && <div className="row" style={{ fontSize: 10.5, gap: 8 }}>{series.map((s) => <span key={s.label} style={{ color: s.color }}>{s.label}</span>)}</div>}
        <div style={{ flex: 1, minHeight: 0, marginTop: 4 }}>{m.n ? <Line series={series} n={ms.length} labels={labels} /> : <Empty>{NM}{why ? `: ${why}` : ""}</Empty>}</div>
        <div className="muted" style={{ fontSize: 11, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }} title={m.label}>
          {m.n ? `start ${fmtV(m.start, m.unit)} (${m.start_name}) → latest ${fmtV(m.latest, m.unit)} (${m.latest_name})` : m.label}
        </div>
      </div>
    </Card>
  );
}

export default function History() {
  const [h, setH] = useState<{ measures: Measure[]; milestones: Milestone[] } | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { getJSON("/api/history", 10000).then(setH).catch((e) => setErr(String(e))); }, []);
  const ms = h?.milestones || [];
  const fmtT = (t: number) => new Date(t * 1000).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit", hour12: false });
  return (<>
    <PageHead sources={ms.map((m: any) => m.source)} kicker="From first run to final" title="History" sub="How the cell changed at each milestone: speed, energy, processor load and quality." />
    <Card title="Milestones" meta={ms.length ? `${fmtT(ms[0].t_wall)} to ${fmtT(ms[ms.length - 1].t_wall)}` : ""} style={{ flex: "none", height: 132 }}>
      {!ms.length ? <Empty>{err ? `Could not read the history: ${err}` : <>No milestone yet. Record one with <span className="mono">&nbsp;secondlook milestone add "Baseline"&nbsp;</span> before any optimization.</>}</Empty> : (
        <div style={{ position: "relative", display: "grid", gridTemplateColumns: `repeat(${ms.length}, minmax(0,1fr))`, height: "100%" }}>
          <div style={{ position: "absolute", left: `${50 / ms.length}%`, right: `${50 / ms.length}%`, top: 21, height: 2, background: "var(--line2)" }} />
          {ms.map((m, i) => (
            <div key={i} style={{ textAlign: "center", minWidth: 0, position: "relative" }}>
              <div className="mono faint" style={{ fontSize: 9.5 }}>M{i + 1}</div>
              <div style={{ width: 14, height: 14, borderRadius: 7, margin: "1px auto 4px", border: "2px solid var(--good)", background: i === ms.length - 1 ? "var(--ok)" : "var(--panel)" }} />
              <div style={{ fontWeight: 600, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis", padding: "0 4px" }} title={m.name}>{m.name}</div>
              <div className="faint" style={{ fontSize: 10.5, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{m.git_commit ? m.git_commit.slice(0, 7) : "no commit"}{m.host ? ` · ${m.host}` : ""}</div>
              <div className="mono faint" style={{ fontSize: 10 }}>{fmtT(m.t_wall)}</div>
            </div>
          ))}
        </div>
      )}
    </Card>
    <div className="grid" style={{ gridTemplateColumns: "repeat(4, minmax(0,1fr))", gridTemplateRows: "repeat(2, minmax(0,1fr))" }}>
      {(h?.measures || []).map((m) => <MeasureCard key={m.key} m={m} ms={ms} />)}
      {!h && <Empty>{err || "Loading…"}</Empty>}
    </div>
  </>);
}
