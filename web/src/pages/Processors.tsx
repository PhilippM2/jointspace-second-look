// Processors: what runs where, how busy, latency, energy, temperature; cycle timeline per processor;
// latency by device (benchmark); energy per brick; loop timing under load; placement advice with its numbers.
import { Fragment, useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { getJSON, useLive, type Brick, type State } from "../live";
import { Card, Empty, PageHead, NM, SplitBar, energyText, BELOW_NOISE, tempText } from "../ui";
import { DEVS, runsOn } from "./CommandCenter";
import { stageLabel } from "../components/decision";

const median = (v: number[]) => { if (!v.length) return null; const s = [...v].sort((a, b) => a - b); return s[Math.floor((s.length - 1) / 2)]; };
const pq = (v: number[], q: number) => { if (!v.length) return null; const s = [...v].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.ceil(q * s.length) - 1)]; };
const devOfView = (s: State | null, meta: any, view: string) => ((s?.run?.models?.[view]?.device ?? meta?.views?.find((v: any) => v.name === view)?.device) || "").toUpperCase();

function Ring({ v, color, ours, other }: { v: number | null | undefined; color: string; ours?: number | null; other?: number | null }) {
  const r = 34, c = 2 * Math.PI * r, f = v ?? 0;
  const fo = ours ?? (other === null || other === undefined ? f : 0), fx = other ?? 0;
  return (
    <svg viewBox="0 0 84 84" style={{ width: 84, height: 84, flex: "none" }}>
      <circle cx={42} cy={42} r={r} fill="none" stroke="#1a2438" strokeWidth={7} />
      {v !== null && v !== undefined && fx > 0 && <circle cx={42} cy={42} r={r} fill="none" stroke="#5d6a80" strokeWidth={7} strokeDasharray={`${c * fx} ${c}`} transform={`rotate(${-90 + 360 * fo} 42 42)`} />}
      {v !== null && v !== undefined && fo > 0 && <circle cx={42} cy={42} r={r} fill="none" stroke={color} strokeWidth={7} strokeDasharray={`${c * fo} ${c}`} transform="rotate(-90 42 42)" />}
      <text x={42} y={44} textAnchor="middle" fontSize={16} fontWeight={600} fill="var(--text)" fontFamily="JetBrains Mono">{v !== null && v !== undefined ? `${Math.round(f * 100)}%` : "—"}</text>
      <text x={42} y={58} textAnchor="middle" fontSize={9} fill="var(--muted)">busy</text>
    </svg>
  );
}

function DevCard({ d, s, meta, bench }: { d: { k: string; l: string; c: string }; s: State | null; meta: any; bench: any[] }) {
  const x = s?.devices?.[d.k];
  const lats = (s?.bricks || []).flatMap((b) => b.looks || []).filter((l) => devOfView(s, meta, l.view).startsWith(d.k) && l.latency_ms !== null && l.latency_ms !== undefined).map((l) => l.latency_ms as number);
  const lh = s?.loop_health;
  const loop = lh?.loops?.policy?.n ? lh.loops.policy : lh?.loops?.scripted?.n ? lh.loops.scripted : null;
  const e = bench.find((r) => r.device === d.k && r.energy_j !== null && r.energy_j !== undefined);
  const cells = d.k === "CPU" ? [
    { l: "Control period", v: loop?.median_ms ? `${loop.median_ms.toFixed(1)} ms` : "—" },
    { l: "p99", v: loop?.p99_ms ? `${loop.p99_ms.toFixed(1)} ms` : "—" },
    { l: lats.length ? "Inference median" : "Inference", v: lats.length ? `${median(lats)!.toFixed(0)} ms` : "—" },
    { l: tempText(x).label ? `Temperature · ${tempText(x).label}` : "Temperature", v: tempText(x).now + (tempText(x).max ? ` (${tempText(x).max})` : "") },
  ] : [
    { l: "Median latency", v: lats.length ? `${median(lats)!.toFixed(0)} ms` : "—" },
    { l: "p99", v: lats.length ? `${pq(lats, 0.99)!.toFixed(0)} ms` : "—" },
    { l: "Energy / inference", v: e ? `${(e.energy_j * 1000).toFixed(0)} mJ` : NM },
    { l: tempText(x).label ? `Temperature · ${tempText(x).label}` : "Temperature", v: tempText(x).now + (tempText(x).max ? ` (${tempText(x).max})` : "") },
  ];
  return (
    <section className="card">
      <div className="row"><i style={{ width: 10, height: 10, borderRadius: 5, background: d.c }} /><span style={{ fontSize: 20, fontWeight: 700 }}>{d.l}</span></div>
      <div className="muted" style={{ fontSize: 12, margin: "2px 0 8px", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{runsOn(s, meta, d.k)}</div>
      <div className="row" style={{ gap: 14, alignItems: "center" }}>
        <Ring v={x?.busy} color={d.c} ours={x?.ours} other={x?.other} />
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px 12px", flex: 1, minWidth: 0 }}>
          {cells.map((c) => <div key={c.l} style={{ minWidth: 0 }}><div className="muted" title={c.l} style={{ fontSize: 10.5, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{c.l}</div><div className="mono" style={{ fontSize: c.v === NM ? 11 : 16, color: c.v === "—" || c.v === NM ? "var(--faint)" : "var(--text)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{c.v}</div></div>)}
        </div>
      </div>
      <div style={{ marginTop: 6 }}><SplitBar d={x} color={d.c} /></div>
      <div className="faint" style={{ fontSize: 10, marginTop: 2, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{!x ? `busy share ${NM}` : x.busy_src === "ours" ? `busy = our inference time share (${x.busy_why})` : x.busy === null ? `busy ${NM}: ${x.busy_why}` : `busy = system counter${x.busy_how ? ` (${x.busy_how})` : ""}, last second`}</div>
    </section>
  );
}

function Timeline({ b, s, meta }: { b: Brick | null; s: State | null; meta: any }) {
  if (!b?.stages?.length) return <Empty>No brick has finished yet. The timeline shows the last brick's stages and where each inference ran.</Empty>;
  const st = b.stages as [string, number][];
  const T = st.reduce((a, x) => a + (x[1] || 0), 0) || 1;
  let t0 = 0;
  const segs = st.map(([n, d]) => { const r = { n, t: t0, d: d || 0 }; t0 += d || 0; return r; });
  const looksAt: Record<string, number[]> = {};
  segs.forEach((g) => { if (g.n.startsWith("look_") || g.n === "relook") (looksAt[g.n] ??= []).push(g.t); });
  const lanes = DEVS.map((d) => ({ ...d, items: [] as { t: number; w: number; label?: string }[] }));
  const used: Record<string, number> = {};
  (b.looks || []).forEach((l) => {
    const key = `look_${l.view}`; const k = used[key] ?? 0; used[key] = k + 1;
    const t = (looksAt[key] ?? [])[k] ?? (looksAt["relook"] ?? [])[0];
    const dev = devOfView(s, meta, l.view);
    const lane = lanes.find((x) => dev.startsWith(x.k)); if (lane && t !== undefined) lane.items.push({ t, w: (l.latency_ms ?? 0) / 1000 });
  });
  const pdev = (meta?.pick?.mode === "policy" ? meta.pick.device || "" : "").toUpperCase();
  segs.filter((g) => g.n === "pick" || g.n === "regrasp").forEach((g) => { const lane = lanes.find((x) => pdev.startsWith(x.k)); if (lane) lane.items.push({ t: g.t, w: g.d, label: "policy" }); });
  const X = (t: number) => `${(100 * t) / T}%`;
  const ticks = Array.from({ length: Math.floor(T / 2) + 1 }, (_, i) => i * 2);
  return (
    <div style={{ display: "grid", gridTemplateColumns: "54px 1fr", rowGap: 8, alignItems: "center", fontSize: 11.5 }}>
      <span />
      <div style={{ position: "relative", height: 24 }}>{segs.map((g, i) => <div key={i} title={`${stageLabel(g.n)} ${g.d.toFixed(2)} s`} style={{ position: "absolute", left: X(g.t), width: X(g.d), top: 0, bottom: 0, border: "1px solid var(--line2)", background: g.n.startsWith("look") || g.n === "relook" ? "#a78bfa22" : g.n === "pick" ? "#2dd4bf22" : "var(--panel2)", borderRadius: 4, overflow: "hidden", whiteSpace: "nowrap", fontSize: 10.5, padding: "3px 4px", textOverflow: "clip" }}>{(100 * g.d) / T > 5 ? stageLabel(g.n) : ""}</div>)}</div>
      {lanes.map((ln) => (<Fragment key={ln.k}>
        <b>{ln.l}</b>
        <div style={{ position: "relative", height: 22, background: "#0e1626", border: "1px solid var(--line)", borderRadius: 5 }}>
          {ln.k === "CPU" && <div style={{ position: "absolute", left: 0, right: 0, top: 9, height: 3, background: "#94a3b844" }} title="robot loop and cameras: the whole cycle" />}
          {ln.items.map((it, i) => <div key={i} title={it.label ? `${it.label} ${it.w.toFixed(1)} s` : `inference ${(it.w * 1000).toFixed(0)} ms`} style={{ position: "absolute", left: X(it.t), width: `max(5px, ${X(it.w)})`, top: 3, bottom: 3, background: ln.c, borderRadius: 3, opacity: 0.9, fontSize: 10, color: "#0b1220", overflow: "hidden", whiteSpace: "nowrap", paddingLeft: 3 }}>{it.label && (100 * it.w) / T > 8 ? it.label : ""}</div>)}
          {!ln.items.length && ln.k !== "CPU" && <span className="faint" style={{ position: "absolute", left: 6, top: 3, fontSize: 10 }}>nothing of ours ran here</span>}
        </div>
      </Fragment>))}
      <span />
      <div style={{ position: "relative", height: 14 }}>{ticks.map((t) => <span key={t} className="mono faint" style={{ position: "absolute", left: X(t), fontSize: 9.5, transform: t ? "translateX(-50%)" : undefined }}>{t} s</span>)}</div>
    </div>
  );
}

function Hist({ vals, unit }: { vals: number[]; unit: string }) {
  const lo = Math.min(...vals), hi = Math.max(...vals); const k = Math.min(12, Math.max(4, Math.ceil(Math.sqrt(vals.length))));
  const w = (hi - lo) / k || 1; const bins = Array(k).fill(0); vals.forEach((v) => bins[Math.min(k - 1, Math.floor((v - lo) / w))]++);
  const mx = Math.max(...bins);
  return (<>
    <div style={{ display: "flex", alignItems: "flex-end", gap: 3, height: "calc(100% - 18px)" }}>{bins.map((c, i) => <div key={i} title={`${(lo + i * w).toFixed(0)}–${(lo + (i + 1) * w).toFixed(0)} ${unit}: ${c}`} style={{ flex: 1, height: `${(100 * c) / mx}%`, minHeight: c ? 2 : 0, background: "var(--igpu)", opacity: 0.75, borderRadius: "2px 2px 0 0" }} />)}</div>
    <div className="row mono faint" style={{ fontSize: 10 }}><span>{lo.toFixed(0)} {unit}</span><span style={{ marginLeft: "auto" }}>{hi.toFixed(0)} {unit}</span></div>
  </>);
}

export default function Processors() {
  const { state: s } = useLive();
  const nav = useNavigate();
  const [meta, setMeta] = useState<any>(null);
  const [bench, setBench] = useState<any>(null);
  const [place, setPlace] = useState<any>(null);
  const [lb, setLb] = useState<any>(null);
  useEffect(() => {
    getJSON("/api/meta", 30000).then(setMeta).catch(() => {}); getJSON("/api/bench", 30000).then(setBench).catch(() => {});
    getJSON("/api/placement", 30000).then(setPlace).catch(() => {}); getJSON("/api/loadbench", 30000).then(setLb).catch(() => {});
  }, []);
  const rows: any[] = bench?.rows || [];
  const b = s?.bricks?.[0] ?? null;
  const sorted = (s?.bricks || []).filter((x) => x.verdict !== "ABORTED" && x.verdict !== "LOST");
  const en = sorted.map((x) => x.energy_j).filter((v): v is number => v !== null && v !== undefined);   // total per brick
  const et = energyText(s?.kpis?.energy);
  const byModel = useMemo(() => {
    const m: Record<string, any[]> = {};
    rows.filter((r) => r.mode === "single").forEach((r) => (m[`${r.view} · ${r.precision}`] ??= []).push(r));
    return Object.entries(m);
  }, [rows]);
  const cases: any[] = lb?.cases || [];
  const cmax = Math.max(1, ...cases.map((c) => Object.values(c.loops || {}).reduce((a: number, l: any) => Math.max(a, l.p99_ms ?? 0), 0)));
  return (<>
    <PageHead sources={[s?.run?.source]} kicker="Where the work runs" title="Processors" sub="What runs on each part of the chip, how busy it is, and what it costs per brick.">
      <button className="btn" onClick={() => nav("/history")}>History →</button>
    </PageHead>
    <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0,1fr))", gap: 12 }}>{DEVS.map((d) => <DevCard key={d.k} d={d} s={s} meta={meta} bench={rows} />)}</div>
    <div className="grid" style={{ gridTemplateColumns: "1fr 1fr 1fr 1.05fr", gridTemplateRows: "minmax(0,0.62fr) minmax(0,1fr)" }}>
      <div style={{ gridColumn: "1 / 5", display: "grid", minHeight: 0 }}>
        <Card title={`Cycle timeline${b ? ` · brick ${b.brick}` : ""}`} meta={b?.cycle_s ? `${b.cycle_s.toFixed(1)} s · inference marks start at the look` : ""}><div style={{ height: "100%", overflowY: "auto" }}><Timeline b={b} s={s} meta={meta} /></div></Card>
      </div>
      <Card title="Latency by device" meta="benchmark median, ms">
        {!byModel.length ? <Empty>{`Benchmark ${NM}. Run \`secondlook inspect bench\` on this laptop.`}</Empty> : (
          <div style={{ height: "100%", overflowY: "auto" }}>{byModel.map(([k, rs]) => {
            const mx = Math.max(...rs.map((r) => r.median_ms));
            return (<div key={k} style={{ marginBottom: 8 }}><div style={{ fontWeight: 600, marginBottom: 2 }}>{k}</div>
              {rs.map((r) => { const d = DEVS.find((x) => r.device.startsWith(x.k)); return (
                <div key={r.device} className="row" style={{ fontSize: 11 }} title={r.device_name}><span className="muted" style={{ width: 40 }}>{d?.l ?? r.device}</span><div className="bar" style={{ flex: 1 }}><i style={{ width: `${(100 * r.median_ms) / mx}%`, background: d?.c ?? "var(--muted)" }} /></div><span className="mono" style={{ width: 44, textAlign: "right" }}>{r.median_ms.toFixed(r.median_ms < 10 ? 1 : 0)}</span></div>); })}
            </div>);
          })}<div className="faint" style={{ fontSize: 10 }}>Latest benchmark session; each model scaled to its slowest device.</div></div>
        )}
      </Card>
      <Card title="Energy per brick" meta="total · net of idle">
        {!en.length ? <Empty>{`${NM}${s?.kpis?.energy?.why ? `: ${s.kpis.energy.why}` : s?.run?.run_id ? "" : ": no run"}`}</Empty> : (
          <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
            <div className="row" style={{ alignItems: "baseline", gap: 10 }}><span className="mono" style={{ fontSize: 26, fontWeight: 600 }}>{median(en)!.toFixed(0)} J</span><span className="muted" style={{ fontSize: 11 }}>total</span>
              <span className="mono" style={{ fontSize: 13, color: s?.kpis?.energy?.net_below_noise ? "var(--faint)" : undefined }} title={s?.kpis?.energy?.median_noise_j ? `idle noise ±${s.kpis.energy.median_noise_j.toFixed(0)} J per brick` : ""}>{et.net}</span></div>
            <div className="muted" style={{ fontSize: 11 }}>median of {en.length} brick{en.length === 1 ? "" : "s"}{s?.kpis?.energy?.baseline_w ? ` · idle baseline ${s.kpis.energy.baseline_w.toFixed(1)} W` : ""}{s?.kpis?.energy?.n_below_noise ? ` · ${s.kpis.energy.n_below_noise} ${BELOW_NOISE}` : ""}</div>
            <div style={{ flex: 1, minHeight: 0, marginTop: 6 }}><Hist vals={en} unit="J" /></div>
          </div>
        )}
      </Card>
      <Card title="Loop timing under load" meta="control period, ms">
        {!cases.length ? <Empty>{`${NM}. Run \`secondlook loadbench\` (front end closed, open, open on the Digital Twin).`}</Empty> : (
          <div style={{ height: "100%", overflowY: "auto" }}>{cases.map((c) => {
            const l: any = Object.values(c.loops || {}).find((x: any) => x.n) || {};
            return (<div key={c.label} style={{ marginBottom: 7 }}>
              <div className="row" style={{ fontSize: 12 }}><b style={{ whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{c.label}</b><span className="mono muted" style={{ marginLeft: "auto", fontSize: 11 }}>p99 {l.p99_ms?.toFixed(1) ?? "—"}</span></div>
              <div style={{ position: "relative", height: 6, background: "#1a2438", borderRadius: 3 }}><i style={{ position: "absolute", left: 0, top: 0, bottom: 0, width: `${(100 * (l.median_ms ?? 0)) / cmax}%`, background: "var(--good)", borderRadius: 3 }} /><i style={{ position: "absolute", left: `${(100 * (l.p99_ms ?? 0)) / cmax}%`, top: -3, height: 12, width: 2, background: "var(--text)" }} /></div>
              <div className="mono faint" style={{ fontSize: 10 }}>median {l.median_ms?.toFixed(1) ?? "—"}{c.policy_latency ? ` · policy p99 ${c.policy_latency.p99_ms.toFixed(0)} ms` : ""}</div>
            </div>);
          })}</div>
        )}
      </Card>
      <Card title="Placement advice" meta="from our benchmark">
        {!place?.views?.length ? <Empty>No view configured.</Empty> : (
          <div style={{ height: "100%", overflowY: "auto", display: "flex", flexDirection: "column", gap: 8 }}>{place.views.map((v: any) => (
            <div key={v.view} style={{ border: "1px solid var(--line2)", borderRadius: 8, padding: "7px 9px" }}>
              <div style={{ fontWeight: 600 }}>{!v.advice ? `${v.view}: no advice` : v.advice === "keep" ? `Keep ${v.view} inspection on ${v.device}` : `Move ${v.view} inspection to ${v.best.device}`}</div>
              <div className="muted" style={{ fontSize: 11.5 }}>{!v.advice ? v.why ?? `no ${v.precision} row in the benchmark` : v.advice === "keep"
                ? `${v.device} ${v.precision} is the fastest measured: p95 ${v.best.p95_ms.toFixed(0)} ms (median ${v.best.median_ms.toFixed(0)} ms, ${v.best.mode}).`
                : `${v.best.device} ${v.precision}: p95 ${v.best.p95_ms.toFixed(0)} ms against ${v.current ? `${v.current.p95_ms.toFixed(0)} ms` : "not measured"} on ${v.device} (${v.best.mode}). Set views[${v.view}].device in cell.yaml.`}</div>
            </div>))}
            <div className="faint" style={{ fontSize: 10 }}>Advice only: nothing is changed from here.</div>
          </div>
        )}
      </Card>
    </div>
  </>);
}
