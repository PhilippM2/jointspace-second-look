// Decision widgets shared by Command Center, Inspector and Decision Flow. Real values only.
import type { Brick, Look, Twin } from "../live";

export const FACES = ["studs", "front", "back", "bottom", "jawL", "jawR"];
export const FACE_LABEL: Record<string, string> = { studs: "Studs", front: "Front", back: "Back", bottom: "Bottom", jawL: "Jaw L", jawR: "Jaw R" };
export const media = (p?: string | null) => (p ? `/media/${p}` : null);

export function scoreColor(s: number | null | undefined, T?: number, m?: number): string {
  if (s === null || s === undefined || T === undefined) return "var(--muted)";
  if (m !== undefined && Math.abs(s - T) <= m) return "var(--review)";
  return s >= T ? "var(--defect)" : "var(--good)";
}

/** Score axis 0..1: threshold line, unsure band, one dot per look (colour by side of the line). */
export function ScoreAxis({ looks, T, m, height = 54 }: { looks: Look[]; T?: number; m?: number; height?: number }) {
  if (T === undefined) return <div className="empty">threshold not known for this run</div>;
  const x = (v: number) => 8 + Math.max(0, Math.min(1, v)) * 384;
  const pts = looks.filter((l) => l.score !== null && l.score !== undefined && l.present !== false);
  const top = pts.length ? pts.reduce((a, b) => ((b.score ?? 0) > (a.score ?? 0) ? b : a)) : null;
  return (
    <svg viewBox={`0 0 400 ${height}`} style={{ width: "100%", height }} role="img" aria-label="score axis">
      <line x1={8} x2={392} y1={24} y2={24} stroke="var(--line2)" />
      {m !== undefined && <rect x={x(T - m)} y={14} width={x(T + m) - x(T - m)} height={20} rx={4} fill="#9ca3af22" stroke="#9ca3af55" />}
      <line x1={x(T)} x2={x(T)} y1={8} y2={40} stroke="var(--text)" strokeWidth={1.5} />
      {pts.map((l, i) => <circle key={i} cx={x(l.score!)} cy={24} r={l === top ? 5.5 : 4} fill={scoreColor(l.score, T, m)} opacity={l === top ? 1 : 0.75} />)}
      {top && <text x={Math.min(360, Math.max(30, x(top.score!)))} y={10} fontSize={9} textAnchor="middle" fill={scoreColor(top.score, T, m)} fontFamily="JetBrains Mono">{top.face ?? top.view} {top.score!.toFixed(2)}</text>}
      <text x={8} y={height - 2} fontSize={9} fill="var(--faint)" fontFamily="JetBrains Mono">0</text>
      <text x={x(T)} y={height - 2} fontSize={9} fill="var(--muted)" textAnchor="middle" fontFamily="JetBrains Mono">{T.toFixed(2)} threshold{m !== undefined ? ` · unsure ${(T - m).toFixed(2)}–${(T + m).toFixed(2)}` : ""}</text>
      <text x={392} y={height - 2} fontSize={9} fill="var(--faint)" textAnchor="end" fontFamily="JetBrains Mono">1</text>
    </svg>
  );
}

/** One tile per face: median score used by the verdict, or why it was not seen. */
export function FaceTiles({ brick, looks, T, m, seen }: { brick: Partial<Brick> | null; looks: Look[]; T?: number; m?: number; seen: string[] }) {
  const fs = (brick?.face_scores || {}) as Record<string, { median: number; n: number }>;
  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(6, minmax(0,1fr))", gap: 6 }}>
      {FACES.map((f) => {
        const s = fs[f]; const raw = looks.filter((l) => l.face === f && l.score !== null);
        const v = s ? s.median : raw.length ? Math.max(...raw.map((l) => l.score as number)) : null;
        const n = s ? s.n : raw.length;
        const c = scoreColor(v, T, m);
        const visible = seen.includes(f);
        return (
          <div key={f} style={{ border: `1px solid ${v !== null ? c : "var(--line)"}`, borderStyle: visible ? "solid" : "dashed", borderRadius: 7, padding: "4px 6px", minWidth: 0, background: v !== null ? "#ffffff05" : "none" }}>
            <div style={{ fontSize: 9, letterSpacing: ".08em", textTransform: "uppercase", color: "var(--muted)" }}>{FACE_LABEL[f]}</div>
            <div className="mono tilev" style={{ color: v !== null ? c : "var(--faint)" }}>{v !== null ? v.toFixed(2) : visible ? "—" : "hidden"}</div>
            <div className="hide-sm" style={{ fontSize: 9, color: "var(--faint)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{v !== null ? (n > 1 ? `median of ${n}` : c === "var(--defect)" ? "defect" : c === "var(--review)" ? "unsure" : "clear") : visible ? "not looked" : "no view sees it"}</div>
          </div>
        );
      })}
    </div>
  );
}

const STAGE_LABEL: Record<string, string> = {
  pick: "Pick", grasp_check: "Grasp check", relook: "Re-look", regrasp: "Regrasp", rotate: "Roll", place: "Place",
  home: "Home", stage: "Stage brick",
};
export const stageLabel = (s: string) => STAGE_LABEL[s] ??
  (s.startsWith("look_") ? `${cap(s.slice(5))} look` : s.startsWith("present_") ? `Present ${s.slice(8)}` : cap(s.replace(/_/g, " ")));
const cap = (s: string) => s.replace(/^./, (c) => c.toUpperCase());

/** The stages this brick went through, in order, with their measured time. */
export function DecisionPath({ stages, current, verdict }: { stages: [string, number][]; current?: string | null; verdict?: string | null }) {
  const items: { name: string; s: number | null; now?: boolean }[] = stages.map(([n, s]) => ({ name: n, s }));
  if (current && !items.some((i, k) => i.name === current && k === items.length - 1)) items.push({ name: current, s: null, now: true });
  if (!items.length) return <div className="empty">No brick has started yet.</div>;
  const bin = verdict === "GOOD" ? "Good bin" : verdict === "DEFECTIVE" ? "Defect bin" : verdict === "REVIEW" ? "Review bin" : null;
  const col = verdict === "GOOD" ? "var(--good)" : verdict === "DEFECTIVE" ? "var(--defect)" : "var(--review)";
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: 6, alignContent: "flex-start", height: "100%", overflowY: "auto" }}>
      {items.map((i, k) => (
        <span key={k} className="chip" style={{ borderColor: i.now ? "var(--good)" : "var(--line2)", color: i.now ? "var(--text)" : "var(--muted)", fontWeight: 500, letterSpacing: 0 }}>
          {stageLabel(i.name)}{i.s !== null && <span className="mono faint">{i.s.toFixed(1)}s</span>}
        </span>
      ))}
      {bin && <span className="chip" style={{ borderColor: col, color: col }}>{bin}</span>}
    </div>
  );
}

/** Side view of the arm from the twin's joint points (x forward, z up). */
export function ArmSketch({ twin, height = 150 }: { twin: Twin | null; height?: number }) {
  if (!twin || twin.error || !twin.points?.length) return <div className="empty">{twin?.error ? `twin: ${twin.error}` : "No joint data yet."}</div>;
  const pts = chain(twin.points).map((p) => [Math.hypot(p[0], p[1]) * Math.sign(p[0] || 1), p[2]]);
  const xs = pts.map((p) => p[0]), zs = pts.map((p) => p[1]);
  const span = Math.max(0.35, Math.max(...xs) - Math.min(...xs), Math.max(...zs) - Math.min(...zs));
  const cx = (Math.max(...xs) + Math.min(...xs)) / 2, cz = (Math.max(...zs) + Math.min(...zs)) / 2;
  const W = 220, H = height, s = (Math.min(W, H) - 30) / span;
  const P = (p: number[]) => [W / 2 + (p[0] - cx) * s, H / 2 - (p[1] - cz) * s];
  const eff = effortShares(twin);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: H }} role="img" aria-label="arm side view">
      <ellipse cx={P(pts[0])[0]} cy={P(pts[0])[1] + 8} rx={34} ry={6} fill="#ffffff08" />
      <polyline points={pts.map((p) => P(p).join(",")).join(" ")} fill="none" stroke="#c7d2e4" strokeWidth={6} strokeLinecap="round" strokeLinejoin="round" />
      {pts.map((p, i) => { const j = i - 1; const e = j >= 0 ? eff[j] : null; return <circle key={i} cx={P(p)[0]} cy={P(p)[1]} r={5} fill="var(--panel)" stroke={e !== null && e !== undefined ? effortColor(e) : "var(--faint)"} strokeWidth={2.5} />; })}
    </svg>
  );
}

/** Twin points are base, shoulder, upper arm, lower arm, wrist, gripper, moving jaw, tip: draw the chain to the tip. */
export function chain(points: number[][]): number[][] { return points.length >= 8 ? [0, 1, 2, 3, 4, 5, 7].map((i) => points[i]) : points; }

/** Measured load (STS3215 Present_Load, 0..1000 = 0..100 % of stall torque), or null when not measured. */
export function effortShares(twin: Twin | null): (number | null)[] {
  const e = twin?.effort;
  if (!e) return (twin?.joints || []).map(() => null);
  return e.map((v) => (v === null || v === undefined ? null : Math.min(1, Math.abs(v) / 1000)));
}
export function effortColor(v: number): string { return v > 0.6 ? "var(--stop)" : v > 0.35 ? "var(--warn)" : "var(--igpu)"; }
