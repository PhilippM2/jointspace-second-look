// Analytics: accuracy by run with its 95 % interval; truth against bin; score distribution with the threshold
// and unsure band; defects caught by face; pick success by scenario; time per stage. Ground truth only exists
// for trial-plan runs (`secondlook eval sort`); without it each card says so instead of showing a number.
import { useEffect, useMemo, useState } from "react";
import { getJSON, useLive, type Brick } from "../live";
import { Card, Empty, PageHead, NM, useSize } from "../ui";
import { FACE_LABEL, stageLabel } from "../components/decision";

type R = { k: number; n: number; p: number | null; lo: number; hi: number };
const pc = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? "—" : `${(100 * v).toFixed(d)}%`);

function AccuracyChart({ runs }: { runs: { run_id: string; accuracy: R; source: string }[] }) {
  const [ref, sz] = useSize<HTMLDivElement>();
  const W = Math.max(60, sz.w), H = Math.max(40, sz.h), n = runs.length;
  const lo = Math.max(0, Math.min(...runs.map((r) => r.accuracy.lo)) - 0.05);
  const X = (i: number) => 34 + (n <= 1 ? (W - 44) / 2 : (i * (W - 44)) / (n - 1)), Y = (v: number) => 6 + (1 - (v - lo) / (1 - lo)) * (H - 24);
  const band = runs.map((r, i) => `${X(i)},${Y(r.accuracy.hi)}`).concat([...runs].reverse().map((r, j) => `${X(n - 1 - j)},${Y(r.accuracy.lo)}`)).join(" ");
  const ticks = [1, 0.9, 0.8, 0.7, 0.6, 0.5].filter((t) => t >= lo);
  return (
    <div ref={ref} style={{ width: "100%", height: "100%" }}>{sz.w > 0 && (
      <svg width={W} height={H} style={{ display: "block" }}>
        {ticks.map((t) => <g key={t}><line x1={30} x2={W} y1={Y(t)} y2={Y(t)} stroke="#1a2438" /><text x={0} y={Y(t) + 3} fontSize={9.5} fill="var(--faint)" fontFamily="JetBrains Mono">{t * 100}%</text></g>)}
        {n > 1 && <polygon points={band} fill="#3b82f622" />}
        {n > 1 && <polyline points={runs.map((r, i) => `${X(i)},${Y(r.accuracy.p ?? 0)}`).join(" ")} fill="none" stroke="var(--good)" strokeWidth={2} />}
        {runs.map((r, i) => <g key={r.run_id}>{n === 1 && <line x1={X(i)} x2={X(i)} y1={Y(r.accuracy.hi)} y2={Y(r.accuracy.lo)} stroke="#3b82f677" strokeWidth={6} />}<circle cx={X(i)} cy={Y(r.accuracy.p ?? 0)} r={3.5} fill={r.source === "mock" ? "var(--warn)" : "var(--good)"} /><text x={X(i)} y={H - 3} fontSize={9.5} fill="var(--faint)" textAnchor="middle" fontFamily="JetBrains Mono">run {i + 1}</text></g>)}
      </svg>)}
    </div>
  );
}

function ScoreHist({ scores, T, m }: { scores: { score: number; truth: boolean | null }[]; T?: number; m?: number }) {
  const [ref, sz] = useSize<HTMLDivElement>();
  const k = 30, W = Math.max(60, sz.w), H = Math.max(40, sz.h);
  const groups = { good: Array(k).fill(0), bad: Array(k).fill(0), unk: Array(k).fill(0) };
  scores.forEach((s) => { const i = Math.min(k - 1, Math.max(0, Math.floor(s.score * k))); (s.truth === null || s.truth === undefined ? groups.unk : s.truth ? groups.bad : groups.good)[i]++; });
  const mx = Math.max(1, ...groups.good.map((g, i) => g + groups.bad[i] + groups.unk[i]));
  const bw = (W - 8) / k, X = (v: number) => 4 + v * (W - 8), Y = (c: number) => (c / mx) * (H - 18);
  return (
    <div ref={ref} style={{ width: "100%", height: "100%" }}>{sz.w > 0 && (
      <svg width={W} height={H} style={{ display: "block" }}>
        {T !== undefined && m !== undefined && <rect x={X(T - m)} y={0} width={X(T + m) - X(T - m)} height={H - 14} fill="#9ca3af1c" />}
        {groups.good.map((_, i) => { let y = H - 14; return (<g key={i}>{([["good", "var(--good)"], ["bad", "var(--defect)"], ["unk", "var(--review)"]] as const).map(([g, c]) => { const h = Y(groups[g][i]); y -= h; return h > 0 ? <rect key={g} x={4 + i * bw + 1} y={y} width={bw - 2} height={h} fill={c} opacity={0.85} /> : null; })}</g>); })}
        {T !== undefined && <line x1={X(T)} x2={X(T)} y1={0} y2={H - 14} stroke="var(--text)" />}
        <text x={4} y={H - 2} fontSize={9.5} fill="var(--faint)" fontFamily="JetBrains Mono">0</text>
        {T !== undefined && <text x={X(T)} y={H - 2} fontSize={9.5} fill="var(--muted)" textAnchor="middle" fontFamily="JetBrains Mono">{T.toFixed(2)}</text>}
        <text x={W - 4} y={H - 2} fontSize={9.5} fill="var(--faint)" textAnchor="end" fontFamily="JetBrains Mono">1</text>
      </svg>)}
    </div>
  );
}

export default function Analytics() {
  const { state: s } = useLive();
  const [a, setA] = useState<any>(null);
  const [meta, setMeta] = useState<any>(null);
  useEffect(() => { getJSON("/api/analytics", 10000).then(setA).catch(() => {}); getJSON("/api/meta", 30000).then(setMeta).catch(() => {}); }, [s?.bricks?.length]);
  const live = (s?.bricks || []).filter((b) => b.truth_defective !== null && b.truth_defective !== undefined && ["GOOD", "DEFECTIVE", "REVIEW"].includes(b.verdict));
  const known: Partial<Brick>[] = live.length ? live : a?.last_truth_bricks?.filter((b: any) => ["GOOD", "DEFECTIVE", "REVIEW"].includes(b.verdict)) || [];
  const src = live.length ? "this run" : a?.last_truth_run ? `run ${a.last_truth_run}` : null;
  const cm = (t: boolean, v: string) => known.filter((b) => !!b.truth_defective === t && b.verdict === v).length;
  const bins = s?.run?.bins ?? meta?.bins ?? 3;
  const T = (s?.run?.decision?.threshold ?? meta?.decision?.threshold) as number | undefined;
  const M = (s?.run?.decision?.uncertain_margin ?? meta?.decision?.margin) as number | undefined;
  const runs = a?.runs || [];
  const cur = runs[runs.length - 1];
  const faces = useMemo(() => {
    const bad = known.filter((b) => b.truth_defective && b.truth_face);
    const by: Record<string, { n: number; caught: number; review: number }> = {};
    bad.forEach((b) => { const f = b.truth_face as string; by[f] ??= { n: 0, caught: 0, review: 0 }; by[f].n++; if (b.verdict === "DEFECTIVE") by[f].caught++; if (b.verdict === "REVIEW") by[f].review++; });
    return by;
  }, [known]);
  const stageAvg = useMemo(() => {
    const bs = (s?.bricks || []).filter((b) => b.stages?.length);
    const sum: Record<string, number> = {}; const order: string[] = [];
    bs.forEach((b) => (b.stages as [string, number][]).forEach(([n, d]) => { if (!(n in sum)) { sum[n] = 0; order.push(n); } sum[n] += d || 0; }));
    return { n: bs.length, rows: order.map((n) => ({ n, t: sum[n] / Math.max(1, bs.length) })) };
  }, [s?.bricks]);
  const stTotal = stageAvg.rows.reduce((x, r) => x + r.t, 0) || 1;
  const stCol = (n: string) => (n.startsWith("look") || n === "relook" ? "var(--npu)" : n === "pick" || n === "regrasp" ? "var(--igpu)" : n === "place" ? "var(--good)" : "var(--cpu)");
  const cell = (v: number, label: string, col: string, ok: boolean) => (
    <div style={{ border: `1px solid ${col}`, borderRadius: 8, background: ok ? "#3b82f61c" : "#ffffff05", textAlign: "center", padding: "8px 0", minWidth: 0 }}>
      <div className="mono" style={{ fontSize: 26, fontWeight: 600 }}>{known.length ? v : "—"}</div><div className="muted" style={{ fontSize: 10.5 }}>{label}</div>
    </div>
  );
  return (<>
    <PageHead sources={[s?.run?.source, ...(a?.runs || []).map((r: any) => r.source), a?.pick_mock ? "mock" : null]} kicker="How well it works" title="Analytics" sub="Results of this run and across runs. Every rate carries its 95% interval." />
    <div className="grid" style={{ gridTemplateColumns: "repeat(3, minmax(0,1fr))", gridTemplateRows: "minmax(0,1fr) minmax(0,1fr)" }}>
      <Card title="Sorting accuracy by run" meta="with 95% interval">
        {!runs.length ? <Empty>{`${NM}: no run with ground truth yet. Run \`secondlook eval sort --plan <trial plan>\`.`}</Empty> : (
          <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
            <div className="mono" style={{ fontSize: 28, fontWeight: 600 }}>{pc(cur.accuracy.p)}</div>
            <div className="muted" style={{ fontSize: 11.5 }}>latest run · {cur.accuracy.k} of {cur.accuracy.n} · interval {pc(cur.accuracy.lo, 0)} to {pc(cur.accuracy.hi, 0)}{cur.source === "mock" ? " · MOCK DATA" : ""}</div>
            <div style={{ flex: 1, minHeight: 0, marginTop: 6 }}><AccuracyChart runs={runs} /></div>
          </div>
        )}
      </Card>
      <Card title="Where bricks went" meta={src ? `truth against bin · ${src}` : "truth against bin"}>
        {!known.length ? <Empty>{`${NM}: no brick with ground truth. Trial-plan runs record what each brick really is.`}</Empty> : (
          <div style={{ display: "flex", flexDirection: "column", height: "100%", gap: 6 }}>
            <div style={{ display: "grid", gridTemplateColumns: `92px repeat(${bins}, minmax(0,1fr))`, gap: 6, alignItems: "center" }}>
              <span /><b style={{ textAlign: "center" }}>Good bin</b><b style={{ textAlign: "center" }}>Defect bin</b>{bins === 3 && <b style={{ textAlign: "center" }}>Review bin</b>}
              <b>Truly good</b>{cell(cm(false, "GOOD"), "correct", "var(--good)", true)}{cell(cm(false, "DEFECTIVE"), "false reject", "var(--defect)", false)}{bins === 3 && cell(cm(false, "REVIEW"), "to a person", "var(--review)", false)}
              <b>Truly defective</b>{cell(cm(true, "GOOD"), "escaped", "var(--defect)", false)}{cell(cm(true, "DEFECTIVE"), "caught", "var(--good)", true)}{bins === 3 && cell(cm(true, "REVIEW"), "to a person", "var(--review)", false)}
            </div>
            <table className="t" style={{ marginTop: "auto" }}><tbody>
              <tr><td>Escaped defects</td><td className="mono" style={{ textAlign: "right" }}>{cm(true, "GOOD")} of {known.filter((b) => b.truth_defective).length}</td></tr>
              <tr><td>False rejects</td><td className="mono" style={{ textAlign: "right" }}>{cm(false, "DEFECTIVE")} of {known.filter((b) => !b.truth_defective).length}</td></tr>
              <tr><td>Sent to review</td><td className="mono" style={{ textAlign: "right" }}>{known.filter((b) => b.verdict === "REVIEW").length} of {known.length}</td></tr>
            </tbody></table>
          </div>
        )}
      </Card>
      <Card title="Score distribution" meta={`all looks this run${T !== undefined && M !== undefined ? ` · band ${(T - M).toFixed(2)}–${(T + M).toFixed(2)}` : ""}`}>
        {!s?.scores?.length ? <Empty>No scored look in this run yet.</Empty> : (
          <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
            <div className="row" style={{ fontSize: 11 }}><span className="good">good bricks</span><span className="defect">defective bricks</span><span className="review">truth unknown</span><span className="faint" style={{ marginLeft: "auto" }}>{s.scores.length} looks</span></div>
            <div style={{ flex: 1, minHeight: 0, marginTop: 4 }}><ScoreHist scores={s.scores} T={T} m={M} /></div>
          </div>
        )}
      </Card>
      <Card title="Defects caught by face" meta={src ? `${known.filter((b) => b.truth_defective).length} defective bricks` : ""}>
        {!Object.keys(faces).length ? <Empty>{`${NM}: no defective brick with a known defect face.`}</Empty> : (
          <div style={{ height: "100%", overflowY: "auto" }}>{Object.entries(faces).map(([f, v]) => (
            <div key={f} style={{ marginBottom: 8 }}>
              <div className="row"><b>{FACE_LABEL[f] ?? f}</b><span className="mono" style={{ marginLeft: "auto" }}>{v.caught + v.review} of {v.n}</span></div>
              <div className="bar" style={{ display: "flex" }}><i style={{ width: `${(100 * v.caught) / v.n}%`, background: "var(--good)" }} /><i style={{ width: `${(100 * v.review) / v.n}%`, background: "var(--review)" }} /></div>
              <div className="faint" style={{ fontSize: 10.5 }}>{v.caught} to the defect bin{v.review ? ` · ${v.review} to review` : ""}{v.n - v.caught - v.review ? ` · ${v.n - v.caught - v.review} escaped` : ""}</div>
            </div>))}</div>
        )}
      </Card>
      <Card title="Pick success by scenario" meta={a?.pick?.length ? `latest policy evaluation${a.pick_mock ? " · MOCK DATA" : ""}` : ""}>
        {!a?.pick?.length ? <Empty>{`${NM}: no policy evaluation. Run \`secondlook eval policy\` with the trial plan.`}</Empty> : (
          <div style={{ height: "100%", overflowY: "auto" }}>{a.pick.map((p: R & { scenario: string }) => (
            <div key={p.scenario} style={{ marginBottom: 7 }}>
              <div className="row"><b>{p.scenario}</b><span className="mono faint" style={{ marginLeft: "auto", fontSize: 11 }}>{p.k} of {p.n} · {pc(p.lo, 0)}–{pc(p.hi, 0)}</span><span className="mono" style={{ width: 52, textAlign: "right" }}>{pc(p.p, 0)}</span></div>
              <div className="bar"><i style={{ width: `${100 * (p.p ?? 0)}%`, background: (p.p ?? 0) >= 0.8 ? "var(--good)" : "var(--warn)" }} /></div>
            </div>))}</div>
        )}
      </Card>
      <Card title="Time per stage" meta={stageAvg.n ? `mean of ${stageAvg.n} bricks · ${stTotal.toFixed(1)} s` : ""}>
        {!stageAvg.n ? <Empty>No brick has finished in this run.</Empty> : (
          <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
            <div style={{ display: "flex", height: 16, borderRadius: 4, overflow: "hidden", marginBottom: 6 }}>{stageAvg.rows.map((r) => <i key={r.n} title={stageLabel(r.n)} style={{ width: `${(100 * r.t) / stTotal}%`, background: stCol(r.n), borderRight: "1px solid var(--panel)" }} />)}</div>
            <div style={{ flex: 1, minHeight: 0, overflowY: "auto" }}>{stageAvg.rows.map((r) => (
              <div key={r.n} className="row" style={{ fontSize: 12, marginBottom: 2 }}><i style={{ width: 8, height: 8, borderRadius: 2, background: stCol(r.n) }} /><span style={{ flex: 1 }}>{stageLabel(r.n)}</span><span className="mono" style={{ width: 56, textAlign: "right" }}>{r.t.toFixed(1)} s</span><span className="mono faint" style={{ width: 40, textAlign: "right" }}>{Math.round((100 * r.t) / stTotal)}%</span></div>))}</div>
          </div>
        )}
      </Card>
    </div>
  </>);
}
