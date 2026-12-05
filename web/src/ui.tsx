// Small shared pieces. Numbers: shown when measured, otherwise "not measured" (never invented).
import type { ReactNode } from "react";

export const NM = "not measured";
export const BELOW_NOISE = "below idle noise";
/** Net-of-idle energy as shown: never negative; below the idle noise it is not a number (core/energy.py net_shown). */
export function netShown(net: number | null | undefined, noise: number | null | undefined): { v: number | null; below: boolean } {
  if (net === null || net === undefined) return { v: null, below: false };
  if (net < 0 || (noise !== null && noise !== undefined && net < noise)) return { v: null, below: true };
  return { v: net, below: false };
}
/** One temperature text for every page: the same sensor reading, its label, and the 60 s maximum. */
export function tempText(d: any): { now: string; max: string; label: string } {
  if (d?.temp_c === null || d?.temp_c === undefined) return { now: NM, max: "", label: d?.temp_why || "" };
  const m = d.temp_max_60s;
  return { now: `${Math.round(d.temp_c)} °C`, max: m !== null && m !== undefined && Math.round(m) > Math.round(d.temp_c) ? `max ${Math.round(m)} °C in 60 s` : "",
           label: d.temp_label || "" };
}
/** Energy KPI text from kpis.energy: total, and net or "below idle noise". */
export function energyText(e: any): { total: string | null; net: string } {
  const total = e?.median_gross_j !== null && e?.median_gross_j !== undefined ? `${e.median_gross_j.toFixed(0)} J` : null;
  const net = e?.median_net_j !== null && e?.median_net_j !== undefined ? `${e.median_net_j.toFixed(0)} J net of idle`
    : e?.net_below_noise ? `net ${BELOW_NOISE}` : total ? "net not measured" : NM;
  return { total, net };
}
export function fmt(v: number | null | undefined, digits = 1, unit = ""): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return `${v.toFixed(digits)}${unit}`;
}
export function pct(v: number | null | undefined, digits = 0): string {
  return v === null || v === undefined ? "—" : `${(v * 100).toFixed(digits)}%`;
}
export function ago(t: number | null | undefined): string {
  if (!t) return "—";
  const s = Date.now() / 1000 - t;
  if (s < 60) return `${Math.max(0, Math.round(s))} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(t * 1000).toLocaleDateString();
}
export function clock(t: number | null | undefined): string {
  return t ? new Date(t * 1000).toLocaleTimeString([], { hour12: false }) : "—";
}
export function Card({ title, meta, children, className, style }: { title: string; meta?: ReactNode; children: ReactNode; className?: string; style?: React.CSSProperties }) {
  return (
    <section className={`card ${className ?? ""}`} style={style}>
      <div className="ch"><span className="t">{title}</span>{meta !== undefined && <span className="m">{meta}</span>}</div>
      <div className="body">{children}</div>
    </section>
  );
}
export function Empty({ children }: { children: ReactNode }) { return <div className="empty">{children}</div>; }
export function Verdict({ v }: { v: string | null | undefined }) { return v ? <span className={`vchip ${v}`}>{v}</span> : <span className="faint">—</span>; }
/** "MOCK DATA" / "SIM DATA" when any of the given run sources is mock / sim; nothing for real data. */
export function SourceTag({ sources }: { sources?: (string | null | undefined)[] }) {
  const s = sources || [];
  if (s.includes("mock")) return <span className="chip src-MOCK" title="from a mock run: simulated arm and scores, not real bricks">MOCK DATA</span>;
  if (s.includes("sim")) return <span className="chip src-SIM" title="from a simulation run">SIM DATA</span>;
  return null;
}
/** Page header. `sources`: the run source of every piece of data the page shows (mock data is always labelled). */
export function PageHead({ kicker, title, sub, children, sources }: { kicker: string; title: string; sub?: ReactNode; children?: ReactNode; sources?: (string | null | undefined)[] }) {
  return (
    <header className="phead">
      <div><div className="kicker">{kicker}</div><h1 style={{ display: "flex", alignItems: "center", gap: 10 }}>{title}<SourceTag sources={sources} /></h1>{sub && <div className="sub">{sub}</div>}</div>
      {children && <div className="actions">{children}</div>}
    </header>
  );
}
export const VERDICT_COLOR: Record<string, string> = { GOOD: "var(--good)", DEFECTIVE: "var(--defect)", REVIEW: "var(--review)", ABORTED: "var(--stop)", LOST: "var(--stop)" };

// A tiny line chart (SVG); draws only real points, says why when there are none.
export function Spark({ values, color = "var(--good)", height = 28, band }: { values: (number | null)[]; color?: string; height?: number; band?: [number, number] }) {
  const pts = values.map((v, i) => [i, v] as const).filter((p): p is readonly [number, number] => p[1] !== null && p[1] !== undefined);
  if (pts.length < 2) return <div className="faint" style={{ height, fontSize: 10 }}>{pts.length ? "1 point" : ""}</div>;
  const ys = pts.map((p) => p[1]); let lo = Math.min(...ys), hi = Math.max(...ys);
  if (band) { lo = Math.min(lo, band[0]); hi = Math.max(hi, band[1]); }
  if (hi - lo < 1e-9) { lo -= 1; hi += 1; }
  const w = 100, n = values.length - 1 || 1;
  const d = pts.map((p, i) => `${i ? "L" : "M"}${(p[0] / n) * w},${height - 2 - ((p[1] - lo) / (hi - lo)) * (height - 4)}`).join("");
  return <svg viewBox={`0 0 ${w} ${height}`} preserveAspectRatio="none" style={{ width: "100%", height }}><path d={d} fill="none" stroke={color} strokeWidth={1.5} vectorEffect="non-scaling-stroke" /></svg>;
}

// Size of an element in CSS pixels (charts draw at real size, so dots stay round and text undistorted).
import { useLayoutEffect, useRef, useState } from "react";
export function useSize<T extends HTMLElement>(): [React.RefObject<T | null>, { w: number; h: number }] {
  const ref = useRef<T>(null);
  const [sz, setSz] = useState({ w: 0, h: 0 });
  useLayoutEffect(() => {
    if (!ref.current) return;
    const ro = new ResizeObserver(([e]) => setSz({ w: Math.round(e.contentRect.width), h: Math.round(e.contentRect.height) }));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, sz];
}

/** Processor load in two parts: our own share (colour) and other programs (grey); either may be unknown. */
export function splitLoad(d: { busy: number | null; busy_src: string; ours?: number | null; other?: number | null } | undefined | null) {
  const ours = d?.ours ?? (d?.busy_src === "ours" ? d?.busy ?? null : null);
  const other = d?.other ?? null;
  return { ours, other, total: d?.busy ?? null };
}
const p0 = (v: number | null) => (v === null ? "—" : `${Math.round(v * 100)}%`);
export function SplitBar({ d, color, height = 6, legend = true, width }: { d: any; color: string; height?: number; legend?: boolean; width?: number | string }) {
  const { ours, other } = splitLoad(d);
  return (
    <div style={{ minWidth: 0, width }}>
      <div className="bar" style={{ display: "flex", height }} title={`ours ${p0(ours)} · other programs ${other === null ? "not measured" : p0(other)}`}>
        <i style={{ width: `${(ours ?? 0) * 100}%`, background: color }} />
        <i style={{ width: `${(other ?? 0) * 100}%`, background: "repeating-linear-gradient(135deg,#5d6a80 0 3px,#3a4559 3px 6px)" }} />
      </div>
      {legend && <div className="mono muted" style={{ fontSize: 10, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis", marginTop: 2 }}
        title={`ours ${p0(ours)} · other programs ${other === null ? NM : p0(other)}`}>{`ours ${p0(ours)} · other programs ${other === null ? NM : p0(other)}`}</div>}
    </div>
  );
}
