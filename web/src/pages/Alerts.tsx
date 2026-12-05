// Alerts: grouped by severity; each with time, subject, cause, effect, recommended fix, source and state.
// Fed by the scene check (camera moved/lighting/blocked/frozen/bowl), loop stops (pick failed, brick lost,
// stopped, errors), ladder passes and model warnings (/api/models). Texts per kind mirror vision/camshift.KINDS.
import { useEffect, useMemo, useState } from "react";
import { getJSON, useLive, type Alert } from "../live";
import { Card, Empty, PageHead, clock, NM } from "../ui";

type Row = { id: string; t: number | null; sev: "critical" | "high" | "medium" | "info"; subject: string; cause: string; effect: string; fix: string; source: string; state: string; brick?: number | null };

const SCENE: Record<string, { subject: string; effect: string; fix: string }> = {
  camera_moved: { subject: "Camera moved", effect: "Looks from this view are not valid; the loop paused itself.", fix: "Put the camera back, or re-reference it (`secondlook cameras reref`); if the region no longer fits, `secondlook recover --view <view>`." },
  scene_lighting: { subject: "Lighting changed", effect: "Scores may drift toward the unsure band; the loop paused.", fix: "Restore the light; if the new light stays, re-reference and run `secondlook inspect test --view <view>`." },
  scene_blocked: { subject: "Camera blocked", effect: "The view cannot be inspected; the loop paused.", fix: "Remove what covers the camera, then press Start." },
  scene_frozen: { subject: "Camera frozen", effect: "No new frames; the loop paused.", fix: "Replug the camera, check it with `secondlook cameras list`, then press Start." },
  scene_bowl: { subject: "Bowl moved", effect: "The next brick may miss its bin; the loop paused.", fix: "Put the bowl back on its mark, or re-record its drop waypoint and re-reference." },
};

export function rows(alerts: Alert[], ladder: any[], models: any[]): Row[] {
  const out: Row[] = [];
  const okTimes = alerts.filter((a) => a.kind === "camera_ok").map((a) => a.t);
  alerts.forEach((a, i) => {
    const id = a.id ?? `${a.t}-${i}`;
    const k = a.kind ?? "";
    if (k === "operator") return;
    const [head, ...rest] = (a.message || "").split(": ");
    const tail = rest.join(": ");
    if (SCENE[k]) {
      const fixAt = (a.message || "").indexOf(". Fix: ");
      const resolved = okTimes.find((t) => t > a.t);
      out.push({ id, t: a.t, sev: k === "camera_moved" ? "critical" : "high", subject: `${SCENE[k].subject}${tail ? ` · ${tail.split(":")[0]}` : ""}`,
        cause: fixAt > 0 ? a.message.slice(head.length + 2, fixAt) : a.message, effect: SCENE[k].effect,
        fix: fixAt > 0 ? a.message.slice(fixAt + 7) : SCENE[k].fix, source: "scene check", state: resolved ? `resolved · ${Math.round(resolved - a.t)} s` : "open" });
    } else if (k === "pick_failed") {
      out.push({ id, t: a.t, sev: "high", subject: `Could not pick${a.brick !== null && a.brick !== undefined ? ` · brick ${a.brick}` : ""}`, cause: a.message, effect: "The cycle stopped. The brick is still in the pick zone.", fix: "Clear or re-place the brick in the pick zone and press Start.", source: "loop", state: "open", brick: a.brick });
    } else if (k === "brick_lost") {
      out.push({ id, t: a.t, sev: "medium", subject: `Brick lost${a.brick !== null && a.brick !== undefined ? ` · brick ${a.brick}` : ""}`, cause: a.message.replace(/^Brick lost: /, ""), effect: "The arm went home and the cycle went on.", fix: "Pick the brick up from the table or floor.", source: "loop", state: "open", brick: a.brick });
    } else if (k === "camera_check") {
      out.push({ id, t: a.t, sev: a.level === "error" ? "high" : "medium", subject: "Scene check could not measure", cause: a.message, effect: "A camera change on that view would not be noticed.", fix: "Take a reference image: `secondlook cameras reref`.", source: "scene check", state: "open" });
    } else if (k === "analyze") {
      out.push({ id, t: a.t, sev: "medium", subject: "Analyze now failed", cause: a.message.replace(/^analyze failed: /, ""), effect: "Nothing was scored; nothing moved.", fix: "Check the view name and that the camera is open.", source: "loop", state: "closed" });
    } else if (k === "camera_ok" || k === "top_empty" || k === "energy") {
      out.push({ id, t: a.t, sev: "info", subject: k === "camera_ok" ? "Camera check passed" : k === "top_empty" ? "Pick zone empty" : "Energy", cause: a.message, effect: k === "top_empty" ? "The automatic cycle ended." : "None.", fix: "None needed.", source: k === "energy" ? "energy" : "loop", state: "note" });
    } else {
      const stop = a.level === "warning" && !k;
      out.push({ id, t: a.t, sev: a.level === "error" ? "critical" : a.level === "warning" ? "high" : "info", subject: stop ? "Loop stopped" : a.level === "error" ? "Loop error" : (k || "Note"), cause: a.message, effect: stop ? "The arm holds its position." : a.level === "error" ? "The run may have ended." : "None.", fix: stop ? "Find the reason above, then Reset and Start." : a.level === "error" ? "Read the message; check the robot loop's terminal output." : "None needed.", source: "loop", state: a.level === "info" ? "note" : "open" });
    }
  });
  ladder.forEach((p, i) => out.push({ id: `lad${i}`, t: p.t_wall ?? null, sev: "info", subject: `Level ${String(p.level).replace("L", "")} passed`, cause: `${p.bricks ?? 10} bricks in a row without error (${p.source ?? "?"} arm).`, effect: "The next ladder level may be switched on.", fix: "`secondlook ladder apply <next level>` when ready.", source: "ladder", state: "note" }));
  models.forEach((m) => {
    if (!m.found) out.push({ id: `mdl-${m.view}`, t: null, sev: "high", subject: `No model metadata · ${m.view} view`, cause: `${m.dir}/metadata.json not found.`, effect: "This view cannot be inspected with a trained model.", fix: `Train it: \`secondlook inspect all --view ${m.view}\`.`, source: "model", state: "open" });
    else if (m.synthetic_defects) out.push({ id: `syn-${m.view}`, t: null, sev: "info", subject: `Synthetic defects · ${m.view} view`, cause: "Validation and test defects of this model were made synthetically.", effect: "Its missed-defect rate on real defects is not measured yet.", fix: "Capture real defective bricks and re-run `secondlook inspect test`.", source: "model", state: "note" });
  });
  return out;
}

const SEV = [
  { k: "critical", l: "Critical", c: "var(--stop)" }, { k: "high", l: "High", c: "var(--warn)" },
  { k: "medium", l: "Medium", c: "var(--good)" }, { k: "info", l: "Informational", c: "var(--review)" },
] as const;

export function openCount(all: Row[]): number {
  let ack: Record<string, boolean> = {};
  try { ack = JSON.parse(localStorage.getItem("sl-ack") || "{}"); } catch { /* none */ }
  return all.filter((r) => r.state === "open" && !ack[r.id]).length;
}

export default function Alerts() {
  const { state: s } = useLive();
  const [models, setModels] = useState<any[]>([]);
  const [ack, setAck] = useState<Record<string, boolean>>(() => { try { return JSON.parse(localStorage.getItem("sl-ack") || "{}"); } catch { return {}; } });
  useEffect(() => { getJSON("/api/models", 30000).then((r) => setModels(r.models)).catch(() => {}); }, []);
  const all = useMemo(() => rows(s?.alerts || [], s?.ladder_passes || [], models), [s?.alerts, s?.ladder_passes, models]);
  const doAck = (id: string) => { const n = { ...ack, [id]: true }; setAck(n); localStorage.setItem("sl-ack", JSON.stringify(n)); };
  const open = all.filter((r) => r.state === "open" && !ack[r.id]).length;
  const st = (s?.operator?.state || "").toLowerCase();
  const fixed = all.filter((r) => r.state.startsWith("resolved")).map((r) => Number(r.state.split("· ")[1].replace(" s", "")));
  const med = fixed.length ? [...fixed].sort((a, b) => a - b)[Math.floor((fixed.length - 1) / 2)] : null;
  const scene = all.filter((r) => r.source === "scene check" && r.sev !== "info").length;
  const kpi = [
    { l: "Open alerts", v: String(open), c: open ? "var(--warn)" : "var(--ok)" },
    { l: "Loop paused now", v: !s?.run?.run_id ? "no run" : st.includes("stop") ? `Yes · ${s.operator.message || "stopped"}` : "No", c: st.includes("stop") ? "var(--stop)" : "var(--ok)" },
    { l: "Median time to fix", v: med !== null ? `${Math.floor(med / 60)} min ${Math.round(med % 60)} s` : NM, c: med !== null ? "var(--text)" : "var(--faint)" },
    { l: "Scene check this run", v: !s?.run?.run_id ? "no run" : `${scene} problem${scene === 1 ? "" : "s"} found`, c: scene ? "var(--warn)" : "var(--ok)" },
  ];
  return (<>
    <PageHead sources={[s?.run?.source]} kicker="What needs attention" title="Alerts" sub="Scene checks, loop stops and model warnings. Each one states the cause, the effect and the fix." />
    <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0,1fr))", gap: 12 }}>
      {kpi.map((k) => <section key={k.l} className="card"><div style={{ fontSize: 10.5, letterSpacing: ".12em", textTransform: "uppercase", color: "var(--muted)", fontWeight: 600 }}>{k.l}</div><div style={{ fontSize: k.v.length > 14 ? 15 : 22, fontWeight: 700, color: k.c, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{k.v}</div></section>)}
    </div>
    <div style={{ flex: 1, minHeight: 0, overflowY: "auto", display: "flex", flexDirection: "column", gap: 10 }}>
      {!all.length && <Card title="Alerts" style={{ flex: 1 }}><Empty>No alerts. The scene check, the robot loop and the model checks report here.</Empty></Card>}
      {SEV.map((g) => {
        const rs = all.filter((r) => r.sev === g.k);
        if (!rs.length) return null;
        return (
          <section key={g.k} className="card" style={{ borderLeft: `3px solid ${g.c}`, flex: "none", overflow: "visible" }}>
            <div style={{ fontSize: 10.5, letterSpacing: ".12em", textTransform: "uppercase", color: g.c, fontWeight: 700, marginBottom: 4 }}>{g.l} ({rs.length})</div>
            <table className="t" style={{ tableLayout: "fixed" }}>
              <colgroup><col style={{ width: 64 }} /><col style={{ width: "16%" }} /><col style={{ width: "24%" }} /><col style={{ width: "20%" }} /><col style={{ width: "24%" }} /><col style={{ width: 86 }} /><col style={{ width: 136 }} /></colgroup>
              <thead><tr><th>Time</th><th>Subject</th><th>Root cause</th><th>Effect</th><th>Recommended</th><th>Source</th><th>State</th></tr></thead>
              <tbody>{rs.map((r) => (
                <tr key={r.id} style={{ verticalAlign: "top" }}>
                  <td className="mono">{r.t ? clock(r.t) : "config"}</td>
                  <td style={{ color: g.k === "info" ? "var(--text)" : g.c, fontWeight: 600, whiteSpace: "normal" }}>{r.subject}</td>
                  <td style={{ whiteSpace: "normal" }}>{r.cause}</td>
                  <td style={{ whiteSpace: "normal" }}>{r.effect}</td>
                  <td style={{ whiteSpace: "normal" }}>{r.fix}</td>
                  <td className="mono muted">{r.source}</td>
                  <td>{r.state === "open" && !ack[r.id] ? <button className="btn" style={{ padding: "1px 8px", fontSize: 11 }} onClick={() => doAck(r.id)} title="kept in this browser only">acknowledge</button>
                    : <span className="vchip" style={{ background: "#ffffff0a", color: r.state.startsWith("resolved") ? "var(--ok)" : "var(--muted)" }}>{ack[r.id] && r.state === "open" ? "ACKNOWLEDGED" : r.state.toUpperCase()}</span>}</td>
                </tr>))}</tbody>
            </table>
          </section>
        );
      })}
    </div>
  </>);
}
