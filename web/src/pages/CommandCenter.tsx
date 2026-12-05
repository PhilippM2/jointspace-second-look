// Command Center: live sorting, what the cell decided and why, and the next action. Real data only.
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowRight, Mic } from "lucide-react";
import { control, getJSON, ladderPath, useLive, type Brick, type State } from "../live";
import { Card, Empty, PageHead, Spark, SplitBar, Verdict, fmt, NM, ago, energyText, tempText } from "../ui";
import { ArmSketch, DecisionPath, FaceTiles, ScoreAxis, effortColor, effortShares, media } from "../components/decision";
import { ask, type Reply } from "../ask";
import { toast } from "../toast";

export async function send(cmd: string, args: { view?: string; text?: string } = {}) {
  const r = await control(cmd, args).catch(() => null);
  toast(!r ? `${cmd}: the dashboard server did not answer` : r.ok === false ? `${cmd}: ${r.error || r.message || "refused"}` : `${cmd}: ${r.message || r.state || "sent"}`);
}

export function opState(s: State | null) { return (s?.operator?.state || "unknown").toLowerCase(); }

function Kpis({ s }: { s: State | null }) {
  const k = s?.kpis || {};
  const b = useMemo(() => [...(s?.bricks || [])].reverse().filter((r) => r.verdict !== "ABORTED" && r.verdict !== "LOST"), [s?.bricks]);
  const cum = (f: (r: Brick) => boolean) => { let n = 0; return b.map((r) => (n += f(r) ? 1 : 0)); };
  const truth = b.some((r) => r.truth_defective !== null && r.truth_defective !== undefined);
  const fr = k.false_rejects;
  const items = [
    { t: "Sorted", v: s?.run?.run_id ? String(k.sorted ?? 0) : "—", sub: "bricks this run", c: "var(--text)", sp: b.map((_, i) => i + 1), sc: "var(--good)" },
    { t: "Escaped defects", v: truth ? String(k.escaped ?? 0) : "—", sub: truth ? "defect in the good bin" : `${NM}: no ground truth`, c: "var(--good)", sp: truth ? cum((r) => r.verdict === "GOOD" && !!r.truth_defective) : [], sc: "var(--good)" },
    { t: "False rejects", v: truth ? String(fr?.k ?? 0) : "—", sub: truth ? "good in the defect bin" : `${NM}: no ground truth`, c: "var(--defect)", sp: truth ? cum((r) => r.verdict === "DEFECTIVE" && r.truth_defective === false) : [], sc: "var(--defect)" },
    { t: "Sent to review", v: s?.run?.run_id ? String(k.review ?? 0) : "—", sub: k.sorted ? `${((100 * (k.review ?? 0)) / k.sorted).toFixed(1)}% of bricks` : "of bricks", c: "var(--review)", sp: cum((r) => r.verdict === "REVIEW"), sc: "var(--review)" },
    { t: "Median cycle", v: k.cycle?.median ? `${k.cycle.median.toFixed(1)} s` : "—", sub: k.cycle?.p95 ? `p95 ${k.cycle.p95.toFixed(1)} s` : NM, c: "var(--text)", sp: b.map((r) => r.cycle_s), sc: "var(--muted)" },
    { t: "Energy / brick", v: energyText(k.energy).total ?? "—", sub: energyText(k.energy).total ? `total · ${energyText(k.energy).net}` : `${NM}${k.energy?.why ? `: ${k.energy.why}` : ""}`, c: "var(--igpu)", sp: b.map((r) => r.energy_j), sc: "var(--igpu)" },
  ];
  return (
    <div className="kpis">
      {items.map((i) => (
        <section className="card kpi" key={i.t} style={{ padding: "8px 12px" }}>
          <div className="row"><span style={{ fontSize: 10.5, letterSpacing: ".12em", textTransform: "uppercase", color: "var(--muted)", fontWeight: 600, whiteSpace: "nowrap" }}>{i.t}</span>
            <div style={{ marginLeft: "auto", width: "45%" }}><Spark values={i.sp} color={i.sc} height={22} /></div></div>
          <div className="v" style={{ color: i.v === "—" ? "var(--faint)" : i.c }}>{i.v}</div>
          <div className="s" title={i.sub}>{i.sub}</div>
        </section>
      ))}
    </div>
  );
}

/** Why the loop is not sorting (idle or stopped after a run): the loop's own reason, always visible. */
export function whyStopped(s: State | null): string | null {
  const st = opState(s), msg = s?.operator?.message || "";
  if (!s?.run?.run_id || !msg || !["idle", "stopped", "no loop", "finished"].includes(st)) return null;
  if (st === "idle" && /^(waiting for Start|auto start)$/.test(msg)) return null;   // never started: nothing to explain
  return msg;
}

function WhyStopped({ s }: { s: State | null }) {
  const why = whyStopped(s);
  if (!why) return null;
  const st = opState(s);
  return (
    <div className={`banner ${st === "idle" ? "info" : "warning"}`} role="status">
      <span className="chip">{st === "idle" ? "IDLE" : st.toUpperCase()}</span>
      <span style={{ flex: 1, minWidth: 0 }}>{why}</span>
    </div>
  );
}

function Banner({ s }: { s: State | null }) {
  const nav = useNavigate();
  const a = (s?.alerts || []).find((x) => ["critical", "error", "warning"].includes(x.level));
  if (!a) return null;
  const lvl = a.level === "warning" ? "warning" : "critical";
  return (
    <div className={`banner ${lvl}`}>
      <span className="chip" style={{ color: lvl === "warning" ? "var(--warn)" : "var(--stop)" }}>{a.level.toUpperCase()}</span>
      <span style={{ flex: 1, minWidth: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{a.message}</span>
      <span className="faint mono">{ago(a.t)}</span>
      <button className="btn" onClick={() => nav("/alerts")}>Open alert <ArrowRight size={12} /></button>
    </div>
  );
}

/** flow: station. The pick station's state from the loop's latest station alert: "STATION EMPTY" while it waits
 *  for a brick, "MISSED PICK" after the grasp failed twice (until Start), "GRASP MISSED" while it retries. */
export function stationState(s: State | null): { label: string; tone: string; why: string } | null {
  const kinds = ["station_empty", "station_ok", "missed_pick", "grasp_missed"];
  const a = (s?.alerts || []).find((x) => x.kind && kinds.includes(x.kind));
  const st = s?.operator?.state;
  if (!a) return null;
  if (a.kind === "station_empty") return { label: "STATION EMPTY", tone: "var(--muted)", why: "waiting for a brick on the pick station" };
  if (a.kind === "missed_pick" && st !== "running") return { label: "MISSED PICK", tone: "var(--stop)", why: a.message };
  if (a.kind === "grasp_missed" && s?.current?.brick === a.brick) return { label: "GRASP MISSED", tone: "var(--warn)", why: a.message };
  return null;
}

function Camera({ s, tick }: { s: State | null; tick: Record<string, number> }) {
  const views = Object.keys(s?.run?.view_faces || {});
  const [view, setView] = useState<string | null>(null);
  const [heat, setHeat] = useState(true);
  const v = view && views.includes(view) ? view : views.includes("side") ? "side" : views[0];
  const meta = v ? s?.frames?.[v] : undefined;
  const looks = (s?.current?.looks?.length ? s.current.looks : s?.bricks?.[0]?.looks) || [];
  const last = [...looks].reverse().find((l) => l.view === v);
  const hm = heat ? media(last?.heatmap_path) : null;
  const dev = v ? s?.run?.models?.[v]?.device : null;
  const station = stationState(s);
  const maxLooks = (s?.run as any)?.decision?.max_looks as number | undefined;
  const isStation = (s?.run as any)?.flow === "station";
  const curVerdict = s?.current?.verdict && meta && s.current.brick === meta.brick ? s.current.verdict.verdict : null;
  return (
    <Card title="What the camera sees" meta={v ? `${v.toUpperCase()}${meta ? ` · look ${meta.index ?? "—"}${meta.face ? ` · ${meta.face}` : ""}` : ""}` : "no run"}>
      <div className="row" style={{ marginBottom: 6 }}>
        <div className="tabs">{views.map((x) => <button key={x} className={x === v ? "on" : ""} onClick={() => setView(x)}>{x}</button>)}</div>
        <div className="tabs" style={{ marginLeft: "auto" }}><button className={heat ? "on" : ""} onClick={() => setHeat(!heat)}>Heat overlay</button></div>
      </div>
      <div style={{ position: "relative", flex: 1, minHeight: 0, height: "calc(100% - 64px)", background: "#070c16", borderRadius: 8, overflow: "hidden" }}>
        {v && meta ? (<>
          <img src={`/frame/${v}.jpg?t=${tick[v] ?? meta.t}`} alt={`${v} camera`} style={{ width: "100%", height: "100%", objectFit: "contain" }} />
          {hm && <img src={hm} alt="" style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain", opacity: 0.45, mixBlendMode: "screen" }} />}
          {meta.score !== null && meta.score !== undefined && <span className="mono" style={{ position: "absolute", right: 8, top: 6, color: "var(--defect)", fontSize: 11 }}>score {meta.score.toFixed(2)}</span>}
          {meta.mock && <span className="chip src-MOCK" style={{ position: "absolute", left: 8, top: 6 }}>MOCK IMAGE</span>}
          {station && <span className="chip" title={station.why} style={{ position: "absolute", left: 8, bottom: 8, color: station.tone, fontWeight: 700 }}>{station.label}</span>}
          {meta.index ? <span className="chip mono" style={{ position: "absolute", right: 8, bottom: 8 }}>{`look ${meta.index}${isStation && maxLooks ? ` of max ${maxLooks}` : ""}${isStation && meta.index === 2 ? " · second look (turned 90°)" : ""}`}</span> : null}
        </>) : <Empty>{v ? "No camera frame yet. Frames arrive with each look." : "No run: no camera is open."}</Empty>}
      </div>
      <div className="row" style={{ marginTop: 6, flexWrap: "nowrap", overflow: "hidden" }}>
        {meta && <span className="chip" style={{ color: meta.present ? "var(--good)" : "var(--muted)" }}>{meta.present ? "Brick present" : isStation ? "Station empty" : "No brick"}</span>}
        {curVerdict && <Verdict v={curVerdict} />}
        {last && last.latency_ms !== null && last.latency_ms !== undefined && <span className="chip" style={{ color: "var(--npu)" }}>Scored on {dev ?? "?"} · {last.latency_ms.toFixed(0)} ms</span>}
        {meta && <span className="faint mono" style={{ marginLeft: "auto", fontSize: 10.5 }}>{ago(meta.t)}</span>}
      </div>
    </Card>
  );
}

function CellMap({ s, bins }: { s: State | null; bins: number }) {
  const c = { GOOD: 0, DEFECTIVE: 0, REVIEW: 0 } as Record<string, number>;
  (s?.bricks || []).forEach((b) => { if (b.verdict in c) c[b.verdict]++; });
  const out = [{ k: "GOOD", l: "Good", col: "var(--good)" }, { k: "DEFECTIVE", l: "Defective", col: "var(--defect)" }, ...(bins === 3 ? [{ k: "REVIEW", l: "Review", col: "var(--review)" }] : [])];
  const stage = s?.current?.stage || "";
  return (
    <Card title="Cell map" meta="diagram · counts this run">
      <svg viewBox="0 0 400 170" style={{ width: "100%", height: "100%" }} role="img" aria-label="cell map">
        <rect x={10} y={20} width={110} height={110} rx={8} fill="none" stroke="var(--line2)" strokeDasharray="5 4" />
        <text x={14} y={146} fontSize={10} fill="var(--muted)" letterSpacing="1">PICK ZONE</text>
        <rect x={150} y={20} width={90} height={60} rx={8} fill={stage.startsWith("look") || stage.startsWith("present") || stage === "relook" ? "#3b82f622" : "none"} stroke="var(--good)" />
        <text x={152} y={14} fontSize={10} fill="var(--good)" letterSpacing="1">INSPECTION</text>
        <circle cx={195} cy={140} r={12} fill="none" stroke="var(--muted)" />
        <text x={212} y={144} fontSize={10} fill="var(--muted)">ARM{stage ? ` · ${stage.replace(/_/g, " ")}` : ""}</text>
        {out.map((o, i) => (
          <g key={o.k}>
            <text x={318} y={36 + i * 50} fontSize={11} fill={o.col} textAnchor="end">{o.l}</text>
            <circle cx={350} cy={32 + i * 50} r={20} fill="none" stroke={o.col} strokeWidth={2} />
            <text x={350} y={37 + i * 50} fontSize={14} fill="var(--text)" textAnchor="middle" fontFamily="JetBrains Mono">{s?.run?.run_id ? c[o.k] : "—"}</text>
          </g>
        ))}
      </svg>
    </Card>
  );
}

function DecisionCard({ s }: { s: State | null }) {
  const cur = s?.current;
  const last = s?.bricks?.[0];
  const live = cur?.brick !== null && cur?.brick !== undefined && cur.brick !== last?.brick;
  const brick: Partial<Brick> | null = live ? { brick: cur!.brick!, verdict: cur!.verdict?.verdict ?? "", reason: cur!.verdict?.reason ?? "", looks: cur!.looks } : last ?? null;
  const looks = (live ? cur!.looks : last?.looks) || [];
  const d = s?.run?.decision || {};
  const T = d.threshold as number | undefined, m = d.uncertain_margin as number | undefined;
  const seen = [...new Set(Object.values(s?.run?.view_faces || {}).flat() as string[])];
  const v = brick?.verdict;
  const col = v === "GOOD" ? "var(--good)" : v === "DEFECTIVE" ? "var(--defect)" : v === "REVIEW" ? "var(--review)" : v ? "var(--stop)" : "var(--muted)";
  const bin = v === "GOOD" ? "BIN · GOOD" : v === "DEFECTIVE" ? "BIN · DEFECTIVE" : v === "REVIEW" ? "BIN · REVIEW" : null;
  return (
    <Card title={`Decision${brick?.brick !== undefined ? ` · brick ${brick.brick}` : ""}`} meta={brick ? `${looks.length} looks${!live && last?.cycle_s ? ` · ${last.cycle_s.toFixed(1)} s` : ""}` : ""}>
      {!brick ? <Empty>No brick decided yet. Start a run or press Sort one brick.</Empty> : (<>
        <div className="row"><span className="vbig" style={{ color: col }}>{v || (live ? "LOOKING…" : "—")}</span>{bin && <span className="chip" style={{ color: col, borderColor: col }}>{bin}</span>}</div>
        <div className="reason" style={{ overflow: "hidden", display: "-webkit-box", WebkitLineClamp: 2, WebkitBoxOrient: "vertical" }}>{brick.reason || (live ? `stage: ${cur?.stage ?? "—"}` : "")}</div>
        <ScoreAxis looks={looks} T={T} m={m} />
        <div style={{ fontSize: 10, letterSpacing: ".12em", textTransform: "uppercase", color: "var(--muted)", margin: "6px 0 4px" }}>Faces checked · {Object.keys(brick.face_scores || {}).length || new Set(looks.filter((l) => l.score !== null).map((l) => l.face)).size} of 6</div>
        <FaceTiles brick={brick} looks={looks} T={T} m={m} seen={seen} />
      </>)}
    </Card>
  );
}

function CommandCard() {
  const nav = useNavigate();
  const [text, setText] = useState("");
  const [log, setLog] = useState<Reply[]>([]);
  const go = async () => { if (!text.trim()) return; const t = text; setText(""); const r = await ask(t, nav); setLog((l) => [r, ...l].slice(0, 3)); };
  const r = log[0];
  return (
    <Card title="Command" meta="type or speak · allowed commands only">
      <div style={{ display: "flex", flexDirection: "column", height: "100%", gap: 6 }}>
        <div style={{ flex: 1, minHeight: 0, overflow: "hidden" }}>
          {!r ? <div className="faint" style={{ fontSize: 12 }}>Fixed commands work offline: start, finish after brick, stop, sort one brick, analyze now, reset, show brick N, explain brick N, open page X, instruction "…".</div> : (<>
            <div style={{ textAlign: "right" }}><span className="chip" style={{ color: "var(--text)", fontWeight: 500, letterSpacing: 0 }}>{r.text}</span></div>
            <div style={{ fontSize: 12.5, marginTop: 4, overflow: "hidden", display: "-webkit-box", WebkitLineClamp: 2, WebkitBoxOrient: "vertical" }}>{r.answer || r.result || r.error || "done"}</div>
            <div className="row"><span className="und mono faint" style={{ fontSize: 10.5 }}>{r.understood ? `understood as ${r.understood}${r.via === "claude" ? " · via Claude" : ""}${r.understood.startsWith("explain") ? " · read-only" : ""}` : ""}</span>
              {r.brick !== undefined && <button className="btn" style={{ marginLeft: "auto", padding: "2px 8px", fontSize: 11 }} onClick={() => nav(`/inspector?brick=${r.brick}`)}>Open in Inspector →</button>}</div>
          </>)}
        </div>
        <div className="row">
          <input value={text} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === "Enter" && go()} placeholder="Try: sort one brick · analyze now · show brick 21" aria-label="Command"
            style={{ flex: 1, minWidth: 0, background: "var(--bg)", border: "1px solid var(--line2)", borderRadius: 8, color: "var(--text)", padding: "6px 10px", font: "inherit" }} />
          <button className="btn primary" onClick={go} aria-label="Send"><Mic size={14} style={{ display: "none" }} />Send</button>
        </div>
      </div>
    </Card>
  );
}

export const DEVS = [{ k: "CPU", l: "CPU", c: "var(--cpu)" }, { k: "GPU", l: "iGPU", c: "var(--igpu)" }, { k: "NPU", l: "NPU", c: "var(--npu)" }];
export function runsOn(s: State | null, meta: any, dev: string): string {
  const parts: string[] = [];
  Object.entries(s?.run?.models || meta?.views?.reduce((a: any, v: any) => ({ ...a, [v.name]: { device: v.device } }), {}) || {}).forEach(([view, m]: [string, any]) => { if ((m?.device || "").toUpperCase().startsWith(dev)) parts.push(`inspection ${view}`); });
  if (meta?.pick?.mode === "policy" && (meta.pick.device || "").toUpperCase().startsWith(dev)) parts.push("pick policy");
  if (dev === "CPU") parts.unshift("robot loop, cameras, decision");
  return parts.join(" · ") || "nothing of ours";
}

function ProcessorsCard({ s, hist, meta }: { s: State | null; hist: { d: Record<string, any> }[]; meta: any }) {
  return (
    <Card title="Processors" meta="busy share · last 2 min">
      {DEVS.map((d) => {
        const x = s?.devices?.[d.k];
        const sp = hist.map((h) => h.d?.[d.k]?.busy ?? null);
        return (
          <div key={d.k} style={{ display: "grid", gridTemplateColumns: "1fr 90px", gap: 8, alignItems: "center", marginBottom: 6 }}>
            <div style={{ minWidth: 0 }}>
              <div className="row" style={{ overflow: "hidden" }}><i style={{ width: 8, height: 8, borderRadius: 4, background: d.c, flex: "none" }} /><b>{d.l}</b><span className="muted" style={{ fontSize: 11, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{runsOn(s, meta, d.k)}</span></div>
              <div className="row" style={{ marginTop: 3, alignItems: "flex-start" }}>
                <div style={{ flex: 1, minWidth: 0 }}><SplitBar d={x} color={d.c} /></div>
                <span className="mono" style={{ width: 40, textAlign: "right" }} title="total busy share">{x?.busy !== null && x?.busy !== undefined ? `${Math.round(x.busy * 100)}%` : "—"}</span>
              </div>
              <div className="faint mono" style={{ fontSize: 10, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}><span title={tempText(x).label}>{x?.temp_c !== null && x?.temp_c !== undefined ? [tempText(x).now, tempText(x).max, tempText(x).label].filter(Boolean).join(" · ") : `temp ${NM}`}</span>{x?.busy_src === "ours" ? " · our inference share" : x?.busy === null ? ` · ${x?.busy_why || NM}` : ""}</div>
            </div>
            <Spark values={sp} color={d.c} height={30} band={[0, 0.05]} />
          </div>
        );
      })}
    </Card>
  );
}

function ArmCard({ s }: { s: State | null }) {
  const tw = s?.twin ?? null;
  const eff = effortShares(tw);
  const names = ["Pan", "Lift", "Elbow", "Wrist", "Roll", "Grip"];
  return (
    <Card title="Arm twin" meta={tw?.effort ? "effort per motor (measured)" : tw ? `effort ${NM}` : ""}>
      {!tw ? <Empty>No joint data yet.</Empty> : (
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, height: "100%" }}>
          <ArmSketch twin={tw} height={110} />
          <div>
            {names.map((n, i) => (
              <div key={n} className="row" style={{ fontSize: 11, marginBottom: 2, lineHeight: 1.25 }}>
                <span style={{ width: 38 }}>{n}</span>
                <div className="bar" style={{ flex: 1 }}><i style={{ width: `${(eff[i] ?? 0) * 100}%`, background: eff[i] !== null ? effortColor(eff[i]!) : "none" }} /></div>
                <span className="mono" style={{ width: 34, textAlign: "right" }}>{eff[i] !== null && eff[i] !== undefined ? `${Math.round(eff[i]! * 100)}%` : "—"}</span>
              </div>
            ))}
            <div className="faint hide-sm" style={{ fontSize: 10 }}>{tw.effort ? "share of stall torque" : "no load reading from the motors"}</div>
          </div>
        </div>
      )}
    </Card>
  );
}

export function LadderStrip({ level, ladder }: { level?: string | null; ladder: any }) {
  const levels = ["L0", "L1", "L2", "L3", "L4", "L5"];
  const passed = new Set((ladder?.levels || []).filter((l: any) => l.passes?.length).map((l: any) => l.level));
  const cur = ladder ? ladder.shown?.current : level;     // never above the highest level passed plus one
  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(6, minmax(0,1fr))", gap: 6 }}>
      {levels.map((l) => {
        const nb = (ladder?.levels || []).find((x: any) => x.level === l)?.not_built;
        const st = l === cur ? "current" : passed.has(l) ? "passed" : nb ? "not built" : "not passed";
        const col = l === cur ? "var(--ok)" : passed.has(l) ? "var(--good)" : "var(--faint)";
        return <div key={l} style={{ border: `1px solid ${col}`, borderRadius: 7, textAlign: "center", padding: "3px 0", background: l === cur ? "#22c55e14" : "none" }}><div className="mono" style={{ color: col, fontWeight: 600 }}>{l}</div><div style={{ fontSize: 9, color: "var(--muted)" }}>{st}</div></div>;
      })}
    </div>
  );
}

function LoopHealth({ s, ladder }: { s: State | null; ladder: any }) {
  const h = s?.loop_health;
  const loop = h?.loops?.policy?.n ? h.loops.policy : h?.loops?.scripted?.n ? h.loops.scripted : null;
  const cams = Object.entries(h?.cameras || {});
  const dropped = cams.reduce((a, [, c]) => a + (c.dropped ?? 0), 0);
  const cells = [
    { l: "Control period", v: loop?.median_ms ? `${loop.median_ms.toFixed(1)} ms` : "—", s: loop?.p99_ms ? `p99 ${loop.p99_ms.toFixed(1)}` : NM },
    ...cams.slice(0, 2).map(([n, c]) => ({ l: `Frame age · ${n}`, v: c.age ? `${c.age.median_ms.toFixed(0)} ms` : "—", s: c.age ? `p99 ${c.age.p99_ms.toFixed(0)}` : NM })),
    { l: "Dropped frames", v: h ? String(dropped) : "—", s: h ? "this run" : NM },
  ];
  return (
    <Card title="Loop health" meta={h ? `level ${h.level ?? "—"} · streak ${h.streak} of ${ladder?.need ?? 10}` : "no brick yet this run"}>
      <div style={{ display: "grid", gridTemplateColumns: `repeat(${cells.length}, minmax(0,1fr))`, gap: 8, marginBottom: 8 }}>
        {cells.map((c) => <div key={c.l} style={{ minWidth: 0 }}><div className="muted" style={{ fontSize: 10, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{c.l}</div><div className="mono" style={{ fontSize: 17, fontWeight: 600, color: c.v === "—" ? "var(--faint)" : "var(--text)" }}>{c.v}</div><div className="faint mono" style={{ fontSize: 10 }}>{c.s}</div></div>)}
      </div>
      <LadderStrip level={s?.run?.level} ladder={ladder} />
      {ladder?.shown?.capped && <div className="faint" style={{ fontSize: 10.5 }}>{`config is set to ${ladder.shown.config}; ${ladder.shown.highest_passed ? `highest passed ${ladder.shown.highest_passed}` : "no level passed yet"}${ladder.shown.source ? ` (${ladder.shown.source})` : ""}`}</div>}
    </Card>
  );
}

export default function CommandCenter() {
  const { state: s, frameTick, devHist } = useLive();
  const [meta, setMeta] = useState<any>(null);
  const [ladder, setLadder] = useState<any>(null);
  useEffect(() => { getJSON("/api/meta", 30000).then(setMeta).catch(() => {}); getJSON(ladderPath(s), 3000).then(setLadder).catch(() => {}); }, [s?.run?.run_id, s?.run?.level, s?.ladder_passes?.length]);
  const st = opState(s);
  const views = Object.keys(s?.run?.view_faces || {});
  return (<>
    <PageHead sources={[s?.run?.source]} kicker="Live cell" title="Command Center" sub="Live sorting, what the cell decided and why, and the next action.">
      <button className="btn primary" disabled={!(st === "idle" || st === "stopped")} onClick={() => send("start")} title="keep sorting until Stop or Finish after brick (allowed when idle or stopped)">Start</button>
      <button className="btn" disabled={!(st === "idle" || st === "stopped")} onClick={() => send("sort_one")} title="sort exactly one brick, then idle (allowed when idle or stopped)">Sort one brick</button>
      <button className="btn" disabled={st !== "idle"} onClick={() => send("analyze", { view: views.includes("side") ? "side" : views[0] })} title="allowed when idle">Analyze now</button>
      <button className="btn" disabled={st !== "running"} onClick={() => send("finish")} title="allowed while running">Finish after brick</button>
    </PageHead>
    <Kpis s={s} />
    <WhyStopped s={s} />
    <Banner s={s} />
    <div className="grid" style={{ gridTemplateColumns: "1fr 1fr 0.92fr", gridTemplateRows: "minmax(0,1.2fr) minmax(0,0.72fr) minmax(0,0.75fr)" }}>
      <div style={{ gridColumn: 1, gridRow: "1 / 3", display: "grid", minHeight: 0 }}><Camera s={s} tick={frameTick} /></div>
      <div style={{ gridColumn: 1, gridRow: 3, display: "grid", minHeight: 0 }}><CellMap s={s} bins={meta?.bins ?? s?.run?.bins ?? 3} /></div>
      <div style={{ gridColumn: 2, gridRow: 1, display: "grid", minHeight: 0 }}><DecisionCard s={s} /></div>
      <div style={{ gridColumn: 2, gridRow: 2, display: "grid", minHeight: 0 }}>
        <Card title="Decision path" meta={s?.current?.brick !== null && s?.current?.brick !== undefined ? `brick ${s.current.brick}` : ""}>
          <DecisionPath stages={(s?.current?.stages?.length ? s.current.stages : s?.bricks?.[0]?.stages) || []} current={s?.current?.stage} verdict={(s?.current?.brick === s?.bricks?.[0]?.brick ? s?.bricks?.[0]?.verdict : null) ?? s?.current?.verdict?.verdict} />
        </Card>
      </div>
      <div style={{ gridColumn: 2, gridRow: 3, display: "grid", minHeight: 0 }}><CommandCard /></div>
      <div style={{ gridColumn: 3, gridRow: 1, display: "grid", minHeight: 0 }}><ProcessorsCard s={s} hist={devHist} meta={meta} /></div>
      <div style={{ gridColumn: 3, gridRow: 2, display: "grid", minHeight: 0 }}><ArmCard s={s} /></div>
      <div style={{ gridColumn: 3, gridRow: 3, display: "grid", minHeight: 0 }}><LoopHealth s={s} ladder={ladder} /></div>
    </div>
  </>);
}

export { fmt };
