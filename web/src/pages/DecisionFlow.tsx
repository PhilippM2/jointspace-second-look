// Decision Flow: the path every brick takes (counts for this run), the chosen brick's path highlighted,
// the rule (with this run's numbers), decision history, and one look against second look on the same bricks.
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router-dom";
import { getJSON, useLive, type Brick } from "../live";
import { Card, Empty, PageHead, Verdict, NM } from "../ui";
import { FACE_LABEL } from "../components/decision";

type Node = { id: string; label: string; x: number; y: number; test: (st: string[], b: Brick) => boolean; sub: (bs: Brick[]) => string; kind?: "main" | "exc" | "bin" };
const has = (st: string[], p: (s: string) => boolean) => st.some(p);
const n = (bs: Brick[]) => `${bs.length}`;

function nodes(views: string[]): Node[] {
  const main: Node[] = [
    { id: "top", label: "Top look", x: 0, y: 1, test: (st) => has(st, (s) => s === "look_top"), sub: n },
    { id: "pick", label: "Pick", x: 1, y: 1, test: (st) => has(st, (s) => s === "pick"), sub: (bs) => `${bs.reduce((a, b) => a + (b.stages || []).filter((x) => x[0] === "pick" || x[0] === "regrasp").length, 0)} attempts` },
    { id: "grasp", label: "Grasp check", x: 2, y: 1, test: (st) => has(st, (s) => s === "grasp_check"), sub: n },
    ...views.filter((v) => v !== "top").map((v, i) => ({ id: `look_${v}`, label: `${v[0].toUpperCase()}${v.slice(1)} look`, x: 3 + i, y: 1, test: (st: string[]) => has(st, (s) => s === `look_${v}`), sub: (bs: Brick[]) => `${bs.length} · ${bs.reduce((a, b) => a + (b.stages || []).filter((x) => x[0] === `look_${v}`).length, 0)} looks` })),
  ];
  const k = main.length;
  return [
    ...main,
    { id: "roll", label: "Roll", x: k, y: 1, test: (st) => has(st, (s) => s === "rotate"), sub: (bs) => `${bs.length} bricks` },
    { id: "decide", label: "Decide", x: k + 1, y: 1, test: (_st, b) => ["GOOD", "DEFECTIVE", "REVIEW"].includes(b.verdict), sub: n },
    { id: "regrasp", label: "Re-grasp", x: 1.5, y: 0, test: (st) => has(st, (s) => s === "regrasp"), sub: (bs) => `${bs.length} bricks`, kind: "exc" },
    { id: "relook", label: "Re-look", x: 3.5, y: 0, test: (st) => has(st, (s) => s === "relook"), sub: (bs) => `${bs.length} bricks · ${bs.reduce((a, b) => a + (b.relooks ?? (b.stages || []).filter((x) => x[0] === "relook").length), 0)} looks`, kind: "exc" },
    { id: "aborted", label: "Could not pick", x: 2, y: 2, test: (_st, b) => b.verdict === "ABORTED", sub: (bs) => `${bs.length} stop${bs.length === 1 ? "" : "s"}`, kind: "exc" },
    { id: "lost", label: "Brick lost", x: k - 0.65, y: 2, test: (_st, b) => b.verdict === "LOST", sub: n, kind: "exc" },
    { id: "GOOD", label: "Good", x: k + 0.25, y: 2.55, test: (_s, b) => b.verdict === "GOOD", sub: n, kind: "bin" },
    { id: "DEFECTIVE", label: "Defective", x: k + 1.05, y: 2.55, test: (_s, b) => b.verdict === "DEFECTIVE", sub: n, kind: "bin" },
    { id: "REVIEW", label: "Review", x: k + 1.85, y: 2.55, test: (_s, b) => b.verdict === "REVIEW", sub: n, kind: "bin" },
  ];
}
const EDGES_EXTRA: [string, string][] = [["grasp", "regrasp"], ["regrasp", "pick"], ["grasp", "aborted"], ["roll", "lost"], ["decide", "GOOD"], ["decide", "DEFECTIVE"], ["decide", "REVIEW"]];

function Flow({ bricks, chosen, views, bins }: { bricks: Brick[]; chosen: Brick | null; views: string[]; bins: number }) {
  const ns = useMemo(() => nodes(views).filter((x) => bins === 3 || x.id !== "REVIEW"), [views, bins]);
  const mainIds = ns.filter((x) => !x.kind).map((x) => x.id);
  const relookTarget = mainIds.find((i) => i.startsWith("look_") && i !== "look_top") ?? "grasp";
  const edges: [string, string][] = [...mainIds.slice(1).map((id, i) => [mainIds[i], id] as [string, string]), ...EDGES_EXTRA, [relookTarget, "relook"], ["relook", relookTarget]];
  const per = (nd: Node) => bricks.filter((b) => nd.test((b.stages || []).map((s) => s[0]), b));
  const onPath = (nd: Node) => !!chosen && nd.test((chosen.stages || []).map((s) => s[0]), chosen);
  const cols = Math.max(...ns.map((x) => x.x)) + 1.4;
  const W = 1600, H = 340, bw = 128, bh = 46;
  const X = (x: number) => 20 + (x / (cols - 1)) * (W - 40 - bw), Y = (y: number) => 30 + y * 100;
  const pos = Object.fromEntries(ns.map((d) => [d.id, d]));
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "100%" }} preserveAspectRatio="xMidYMid meet" role="img" aria-label="decision flow">
      <defs><marker id="ar" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="var(--line2)" /></marker>
        <marker id="arh" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="var(--good)" /></marker></defs>
      {edges.map(([a, b], i) => {
        const p = pos[a], q = pos[b]; if (!p || !q) return null;
        const hot = onPath(p) && onPath(q);
        const exc = p.kind === "exc" || q.kind === "exc";
        const x1 = X(p.x) + (q.x > p.x && p.y === q.y ? bw : bw / 2), y1 = Y(p.y) + (q.y > p.y ? bh : q.y < p.y ? 0 : bh / 2);
        const x2 = X(q.x) + (q.x > p.x && p.y === q.y ? 0 : bw / 2), y2 = Y(q.y) + (q.y > p.y ? 0 : q.y < p.y ? bh : bh / 2);
        const col = hot ? (q.id === "DEFECTIVE" ? "var(--defect)" : "var(--good)") : "var(--line2)";
        const d = p.y === q.y ? `M${x1},${y1} L${x2},${y2}` : `M${x1},${y1} L${x1},${(y1 + y2) / 2} L${x2},${(y1 + y2) / 2} L${x2},${y2}`;
        return <path key={i} d={d} fill="none" stroke={col} strokeWidth={hot ? 2.4 : 1.3} strokeDasharray={exc && !hot ? "5 4" : undefined} markerEnd={`url(#${hot ? "arh" : "ar"})`} />;
      })}
      {ns.map((d) => {
        const c = per(d).length, hot = onPath(d);
        const col = d.kind === "bin" ? (d.id === "GOOD" ? "var(--good)" : d.id === "DEFECTIVE" ? "var(--defect)" : "var(--review)") : d.kind === "exc" ? "var(--warn)" : "var(--good)";
        return (
          <g key={d.id}>
            <rect x={X(d.x)} y={Y(d.y)} width={bw} height={bh} rx={8} fill={hot ? "#16264a" : "var(--panel2)"} stroke={hot ? col : c ? "var(--line2)" : "#1c2740"} strokeWidth={hot ? 2 : 1} strokeDasharray={d.kind === "exc" && !c ? "4 3" : undefined} />
            <text x={X(d.x) + bw / 2} y={Y(d.y) + 19} fontSize={13} fontWeight={600} fill={c || hot ? "var(--text)" : "var(--faint)"} textAnchor="middle">{d.label}</text>
            <text x={X(d.x) + bw / 2} y={Y(d.y) + 36} fontSize={10.5} fill={d.kind === "bin" && c ? col : "var(--muted)"} textAnchor="middle" fontFamily="JetBrains Mono">{bricks.length ? d.sub(per(d)) : "—"}</text>
          </g>
        );
      })}
    </svg>
  );
}

function worst(b: Brick): string {
  const fs = b.face_scores || {};
  const e = Object.entries(fs).sort((a, c) => c[1].median - a[1].median)[0];
  if (e) return `${FACE_LABEL[e[0]] ?? e[0]} ${e[1].median.toFixed(2)}`;
  const l = (b.looks || []).filter((x) => x.score !== null).sort((a, c) => (c.score as number) - (a.score as number))[0];
  return l ? `${l.face ?? l.view} ${(l.score as number).toFixed(2)}` : "none";
}

function Compare({ bricks }: { bricks: Brick[] }) {
  const both = bricks.filter((b) => b.one_look_verdict && ["GOOD", "DEFECTIVE", "REVIEW"].includes(b.verdict));
  const truth = both.filter((b) => b.truth_defective !== null && b.truth_defective !== undefined);
  if (!both.length) return <Empty>No brick has both verdicts yet. The one-look verdict is computed on the same brick from its first side look.</Empty>;
  const rows = truth.length ? [
    { t: "Escaped defects", a: truth.filter((b) => b.truth_defective && b.one_look_verdict === "GOOD").length, b: truth.filter((b) => b.truth_defective && b.verdict === "GOOD").length, c: "var(--good)" },
    { t: "False rejects", a: truth.filter((b) => !b.truth_defective && b.one_look_verdict === "DEFECTIVE").length, b: truth.filter((b) => !b.truth_defective && b.verdict === "DEFECTIVE").length, c: "var(--defect)" },
    { t: "Sent to review", a: truth.filter((b) => b.one_look_verdict === "REVIEW").length, b: truth.filter((b) => b.verdict === "REVIEW").length, c: "var(--review)" },
  ] : [
    { t: "Said good", a: both.filter((b) => b.one_look_verdict === "GOOD").length, b: both.filter((b) => b.verdict === "GOOD").length, c: "var(--good)" },
    { t: "Said defective", a: both.filter((b) => b.one_look_verdict === "DEFECTIVE").length, b: both.filter((b) => b.verdict === "DEFECTIVE").length, c: "var(--defect)" },
    { t: "Sent to review", a: both.filter((b) => b.one_look_verdict === "REVIEW").length, b: both.filter((b) => b.verdict === "REVIEW").length, c: "var(--review)" },
  ];
  const mx = Math.max(1, ...rows.flatMap((r) => [r.a, r.b]));
  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%", gap: 6 }}>
      {rows.map((r) => (
        <div key={r.t}>
          <div style={{ fontWeight: 600, marginBottom: 2 }}>{r.t}</div>
          {[["one look", r.a], ["second look", r.b]].map(([l, v]) => (
            <div key={l as string} className="row" style={{ fontSize: 11 }}><span className="muted" style={{ width: 78 }}>{l}</span><div className="bar" style={{ flex: 1 }}><i style={{ width: `${(100 * (v as number)) / mx}%`, background: l === "one look" ? "var(--muted)" : r.c }} /></div><span className="mono" style={{ width: 24, textAlign: "right" }}>{v}</span></div>
          ))}
        </div>
      ))}
      <div className="faint" style={{ fontSize: 10.5, marginTop: "auto" }}>{both.length} bricks, both rules on the same bricks.{truth.length ? ` ${truth.length} with ground truth.` : ` Escaped defects and false rejects: ${NM} (no ground truth in this run).`}</div>
    </div>
  );
}

export default function DecisionFlow() {
  const { state: s } = useLive();
  const nav = useNavigate();
  const [meta, setMeta] = useState<any>(null);
  const [chosenN, setChosenN] = useState<number | null>(null);
  useEffect(() => { getJSON("/api/meta", 30000).then(setMeta).catch(() => {}); }, []);
  const bricks = s?.bricks || [];
  const chosen = bricks.find((b) => b.brick === chosenN) ?? bricks[0] ?? null;
  const views = Object.keys(s?.run?.view_faces || {}).length ? Object.keys(s!.run.view_faces) : (meta?.views || []).filter((v: any) => v.enabled).map((v: any) => v.name);
  const d = s?.run?.decision && Object.keys(s.run.decision).length ? { threshold: s.run.decision.threshold, margin: s.run.decision.uncertain_margin, relooks: s.run.decision.max_relooks_per_face, faces: s.run.decision.require_faces } : meta ? { threshold: meta.decision.threshold, margin: meta.decision.margin, relooks: meta.decision.max_relooks_per_face, faces: meta.decision.require_faces } : null;
  const bins = s?.run?.bins ?? meta?.bins ?? 3;
  const lo = d ? (d.threshold - d.margin).toFixed(2) : "?", hi = d ? (d.threshold + d.margin).toFixed(2) : "?";
  const rules = [
    "Each face gets its own score. Repeated looks at one face are combined by their median.",
    `A face is clear below ${lo}, a defect above ${hi}, and unsure in between.`,
    `An unsure face is looked at again, up to ${d?.relooks ?? "?"} more time${d?.relooks === 1 ? "" : "s"}.`,
    "The worst face decides the brick. One defect face means Defective.",
    bins === 3 ? "A face still unsure after its re-looks, or an object that is not a known brick, sends it to Review." : "A face still unsure after its re-looks is rejected by default (2 bins).",
  ];
  return (<>
    <PageHead sources={[s?.run?.source]} kicker="Why the cell decided" title="Decision Flow" sub="The path every brick takes, where it branches, and the rule behind each verdict." />
    <div className="grid" style={{ gridTemplateColumns: "0.9fr 1.35fr 0.8fr", gridTemplateRows: "minmax(0,0.92fr) minmax(0,1fr)" }}>
      <div style={{ gridColumn: "1 / 4", display: "grid", minHeight: 0 }}>
        <Card title="Decision flow · this run" meta={bricks.length ? `counts are bricks · the bright path is brick ${chosen?.brick}` : "no brick this run"}>
          {!bricks.length ? <Empty>No brick has finished in this run. The graph fills in as bricks are sorted.</Empty> : <Flow bricks={bricks} chosen={chosen} views={views} bins={bins} />}
        </Card>
      </div>
      <Card title="The rule" meta={d ? `threshold ${d.threshold.toFixed(2)} · band ${lo}–${hi}` : ""}>
        <ol style={{ margin: 0, paddingLeft: 18, display: "flex", flexDirection: "column", gap: 6, fontSize: 12.5 }}>{rules.map((r) => <li key={r}>{r}</li>)}</ol>
        <div className="mono muted" style={{ marginTop: 8, fontSize: 11, border: "1px solid var(--line)", borderRadius: 6, padding: "4px 8px" }}>score(face) = median(looks) · verdict = worst(faces) · band = [{lo}, {hi}]</div>
      </Card>
      <Card title="Decision history" meta={bricks.length ? `latest ${Math.min(12, bricks.length)} of ${bricks.length} · click to trace` : ""}>
        {!bricks.length ? <Empty>No decisions yet.</Empty> : (
          <div style={{ height: "100%", overflowY: "auto" }}>
            <table className="t" style={{ tableLayout: "fixed" }}><colgroup><col style={{ width: 34 }} /><col style={{ width: 92 }} /><col style={{ width: 96 }} /><col /><col style={{ width: 46 }} /><col style={{ width: 62 }} /></colgroup><thead><tr><th>#</th><th>Verdict</th><th>Worst face</th><th>Reason</th><th>Looks</th><th>Regrasp</th></tr></thead>
              <tbody>{bricks.slice(0, 12).map((b) => (
                <tr key={b.brick} onClick={() => setChosenN(b.brick)} onDoubleClick={() => nav(`/inspector?brick=${b.brick}`)} style={{ cursor: "pointer", background: chosen?.brick === b.brick ? "#16264a" : undefined }}>
                  <td className="mono">{b.brick}</td><td><Verdict v={b.verdict} /></td><td className="mono">{worst(b)}</td><td title={b.reason} style={{ maxWidth: "none" }}>{b.reason}</td><td className="mono">{b.looks_used}</td><td className="mono">{b.regrasps}</td>
                </tr>))}</tbody></table>
          </div>
        )}
      </Card>
      <Card title="One look against second look"><Compare bricks={bricks} /></Card>
    </div>
  </>);
}
