// Training: demo datasets with the dataset check result, dropped episodes with their reasons, the training
// ledger, pick success against demo count, and the inspection model per view. All read-only: /api/training
// (ledger, last `secondlook dataset check`, policy trials) and /api/models (metadata.json per view).
import { useEffect, useState } from "react";
import { getJSON } from "../live";
import { Card, Empty, PageHead, NM, ago, useSize } from "../ui";

type Pt = { checkpoint: string | null; demos: number | null; source: string; k: number; n: number; p: number | null; lo: number; hi: number };
const pc = (v: number | null | undefined) => (v === null || v === undefined ? "—" : `${Math.round(100 * v)}%`);
const dur = (s: number | null | undefined) => (s === null || s === undefined ? "—" : `${Math.floor(s / 3600)} h ${String(Math.round((s % 3600) / 60)).padStart(2, "0")}`);
const base = (p: string) => p.split("/").filter(Boolean).pop() || p;

function Curve({ pts }: { pts: Pt[] }) {
  const [ref, sz] = useSize<HTMLDivElement>();
  const W = Math.max(60, sz.w), H = Math.max(40, sz.h);
  const ds = pts.map((p) => p.demos ?? 0), dmax = Math.max(1, ...ds), dmin = Math.min(...ds, 0);
  const X = (d: number) => 40 + ((d - dmin) / (dmax - dmin || 1)) * (W - 60), Y = (v: number) => 6 + (1 - v) * (H - 24);
  const groups = [...new Set(pts.map((p) => p.checkpoint ?? "?"))];
  const col = (i: number) => ["var(--good)", "var(--ok)", "var(--igpu)", "var(--npu)"][i % 4];
  return (
    <div ref={ref} style={{ width: "100%", height: "100%" }}>{sz.w > 0 && (
      <svg width={W} height={H} style={{ display: "block" }}>
        {[1, 0.8, 0.6, 0.4, 0.2, 0].map((t) => <g key={t}><line x1={36} x2={W} y1={Y(t)} y2={Y(t)} stroke="#1a2438" /><text x={0} y={Y(t) + 3} fontSize={9.5} fill="var(--faint)" fontFamily="JetBrains Mono">{t * 100}%</text></g>)}
        {groups.map((g, gi) => {
          const ps = pts.filter((p) => (p.checkpoint ?? "?") === g);
          return (<g key={g}>
            {ps.length > 1 && <polyline points={ps.map((p) => `${X(p.demos ?? 0)},${Y(p.p ?? 0)}`).join(" ")} fill="none" stroke={col(gi)} strokeWidth={2} />}
            {ps.map((p, i) => <g key={i}><line x1={X(p.demos ?? 0)} x2={X(p.demos ?? 0)} y1={Y(p.hi)} y2={Y(p.lo)} stroke={col(gi)} strokeOpacity={0.35} strokeWidth={5} /><circle cx={X(p.demos ?? 0)} cy={Y(p.p ?? 0)} r={3.5} fill={col(gi)} /></g>)}
          </g>);
        })}
        {[...new Set(ds)].map((d) => <text key={d} x={X(d)} y={H - 3} fontSize={9.5} fill="var(--faint)" textAnchor="middle" fontFamily="JetBrains Mono">{d} demos</text>)}
      </svg>)}
    </div>
  );
}

/** `inspect all` status from <db dir>/inspect_status.json, polled every 2 s while the page is open. */
function InspectCard() {
  const [st, setSt] = useState<any>(null);
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    let live = true;
    const poll = () => getJSON("/api/inspect_status", 1500).then((v) => live && setSt(v)).catch(() => live && setSt({ state: "error" }));
    poll();
    const id = setInterval(() => { poll(); setNow(Date.now()); }, 2000);
    return () => { live = false; clearInterval(id); };
  }, []);
  const s = st?.state;
  const run = s === "running";
  const el = run && st.started_wall ? now / 1000 - st.started_wall : st?.elapsed_s;
  const dur = (x: number | null | undefined) => x === null || x === undefined ? "—" : x < 60 ? `${Math.round(x)} s` : `${Math.floor(x / 60)} min ${Math.round(x % 60)} s`;
  const m = st?.metrics;
  const label = run ? "TRAINING RUNNING" : s === "done" ? "TRAINING DONE" : s === "failed" ? "TRAINING FAILED" : s === "stopped" ? "TRAINING STOPPED" : "";
  const color = run ? "var(--ok)" : s === "done" ? "var(--good)" : "var(--warn)";
  const v = (x: any, f?: (y: number) => string) => x === null || x === undefined ? NM : f ? f(x) : String(x);
  const cells: [string, string][] = m ? [
    ["Trained on", v(m.n_train, (y) => `${y} images`)], ["Train time", v(m.train_s, (y) => dur(y))],
    ["Threshold", v(m.threshold, (y) => y.toPrecision(4))], ["Margin", v(m.margin_norm, (y) => y.toFixed(3))],
    ["AUROC", v(m.auroc, (y) => y.toFixed(3))], ["Missed / FR", m.missed === null || m.missed === undefined ? NM : `${m.missed} missed · ${m.false_rejects ?? "?"} FR`],
    ["INT8", v(m.int8)], ["Wiggle check", v(m.wiggle_check)],
  ] : [];
  return (
    <Card title="Inspection training" meta={st?.view ? `inspect all · view ${st.view}` : ""}>
      {!s || s === "none" ? <Empty>No <span className="mono">&nbsp;secondlook inspect all --view &lt;view&gt;&nbsp;</span> run yet on this laptop.</Empty>
        : s === "error" ? <Empty>Could not read the training status.</Empty> : (
        <div style={{ display: "flex", flexDirection: "column", gap: 8, height: "100%", overflowY: "auto" }}>
          <div className="row" style={{ gap: 10, alignItems: "baseline" }}>
            <b style={{ color }}>{label}</b>
            <span className="mono">{dur(el)}</span>
            {st.step && <span className="muted mono" style={{ fontSize: 11.5 }}>{run ? "step" : "last step"} {st.step} ({(st.step_index ?? 0) + 1}/{st.steps?.length ?? "?"})</span>}
          </div>
          {st.error && <div className="mono" style={{ fontSize: 11, color: "var(--warn)" }}>{st.error}</div>}
          {s === "done" && !m && <div className="muted" style={{ fontSize: 11.5 }}>Finished, but no metadata.json was found: metrics {NM}.</div>}
          {m?.synthetic_defects && <div style={{ fontSize: 11, color: "var(--warn)" }}>Validation used SYNTHETIC defects: missed-defect rate on real defects {NM}.</div>}
          {m && <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "6px 12px" }}>{cells.map(([l, x]) => (
            <div key={l} style={{ minWidth: 0 }}><div className="faint" style={{ fontSize: 9.5, letterSpacing: ".1em", textTransform: "uppercase" }}>{l}</div><div className="mono" title={x} style={{ fontSize: 12, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis", color: x === NM ? "var(--faint)" : undefined }}>{x}</div></div>))}</div>}
          {(st.warnings || []).map((w: string) => <div key={w} style={{ fontSize: 11, color: "var(--warn)" }}>{w}</div>)}
        </div>)}
    </Card>
  );
}

export default function Training() {
  const [t, setT] = useState<any>(null);
  const [models, setModels] = useState<any[] | null>(null);
  const [err, setErr] = useState("");
  useEffect(() => { getJSON("/api/training", 10000).then(setT).catch((e) => setErr(String(e))); getJSON("/api/models", 30000).then((r) => setModels(r.models)).catch(() => setModels([])); }, []);
  const ds: any[] = t?.datasets || [];
  const drops: any[] = (t?.check || []).filter((v: any) => !v.keep);
  const led: any[] = t?.ledger || [];
  const curve: Pt[] = t?.curve || [];
  const mock = curve.some((p) => p.source === "mock");
  const groups = [...new Set(curve.map((p) => p.checkpoint ?? "?"))];
  const tot = ds.reduce((a, d) => [a[0] + d.episodes, a[1] + d.kept], [0, 0]);
  return (<>
    <PageHead sources={[...(t?.curve || []).map((p: any) => p.source), ...(t?.ledger || []).map((r: any) => r.eval_source)]} kicker="Data and models" title="Training" sub="What was recorded, what was dropped before training, every training run, and how success grew with data." />
    <div style={{ marginBottom: 12 }}><InspectCard /></div>
    <div className="grid" style={{ gridTemplateColumns: "1.6fr 1fr", gridTemplateRows: "minmax(0,1fr) minmax(0,1fr) minmax(0,1fr)" }}>
      <Card title="Demo datasets" meta={ds.length ? `${tot[0]} recorded · ${tot[1]} kept · checked ${ago(t.check_t)}` : ""}>
        {!ds.length ? <Empty>{err ? `Could not read: ${err}` : <>No dataset check yet. Run <span className="mono">&nbsp;secondlook dataset check &lt;dataset dirs&gt;&nbsp;</span> before training; its result is saved to {t?.check_path ?? "dataset_check.json"}.</>}</Empty> : (
          <div style={{ height: "100%", overflowY: "auto" }}><table className="t" style={{ tableLayout: "fixed" }}>
            <colgroup><col style={{ width: "46%" }} /><col /><col /><col /><col style={{ width: "26%" }} /></colgroup>
            <thead><tr><th>Dataset</th><th style={{ textAlign: "right" }}>Episodes</th><th style={{ textAlign: "right" }}>Kept</th><th style={{ textAlign: "right" }}>Dropped</th><th>Used in</th></tr></thead>
            <tbody>{ds.map((d) => { const used = led.filter((r) => r.dataset_name && d.dataset.includes(r.dataset_name)).map((r) => `R${r.id}`); return (
              <tr key={d.dataset}><td className="mono" title={d.dataset} style={{ overflow: "hidden", textOverflow: "ellipsis" }}>{base(d.dataset)}</td>
                <td className="mono" style={{ textAlign: "right" }}>{d.episodes}</td><td className="mono" style={{ textAlign: "right" }}>{d.kept}</td>
                <td className="mono" style={{ textAlign: "right", color: d.dropped ? "var(--warn)" : "var(--muted)" }}>{d.dropped}</td>
                <td className="mono muted">{used.join(", ") || "—"}</td></tr>); })}</tbody>
          </table></div>
        )}
      </Card>
      <Card title="Dataset check" meta="run before every training · nothing is deleted">
        {!t?.check ? <Empty>No dataset check result yet.</Empty> : !drops.length ? <Empty>All {t.check.length} episodes kept.</Empty> : (
          <div style={{ height: "100%", overflowY: "auto" }}>{drops.map((v: any, i: number) => (
            <div key={i} className="row" style={{ alignItems: "flex-start", padding: "5px 0", borderBottom: "1px solid var(--line)", fontSize: 12 }}>
              <span className="vchip" style={{ background: "#f59e0b22", color: "var(--warn)", flex: "none" }}>DROP</span>
              <span className="mono" style={{ width: 150, flex: "none", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={v.dataset}>{base(v.dataset)} · {v.episode}</span>
              <span style={{ flex: 1, minWidth: 0 }}>{v.reasons.join("; ")}</span>
            </div>))}</div>
        )}
      </Card>
      <Card title="Training ledger" meta={led.length ? `${led.length} run${led.length === 1 ? "" : "s"}` : ""}>
        {!led.length ? <Empty>No training run yet. Runs started with <span className="mono">&nbsp;secondlook studio train&nbsp;</span> are recorded here.</Empty> : (
          <div style={{ height: "100%", overflowY: "auto" }}><table className="t" style={{ tableLayout: "fixed" }}>
            <colgroup><col style={{ width: 40 }} /><col style={{ width: "12%" }} /><col style={{ width: 56 }} /><col /><col style={{ width: 70 }} /><col style={{ width: 84 }} /><col style={{ width: 92 }} /><col style={{ width: 92 }} /></colgroup>
            <thead><tr><th>Run</th><th>Policy</th><th style={{ textAlign: "right" }}>Demos</th><th>Scenarios</th><th style={{ textAlign: "right" }}>Duration</th><th style={{ textAlign: "right" }}>Final loss</th><th style={{ textAlign: "right" }}>Success</th><th style={{ paddingLeft: 10 }}>Status</th></tr></thead>
            <tbody>{led.map((r) => (
              <tr key={r.id}><td className="mono">R{r.id}</td><td>{r.policy ?? "—"}</td><td className="mono" style={{ textAlign: "right" }}>{r.episode_count ?? "—"}</td>
                <td style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={r.scenario_mix ? JSON.stringify(r.scenario_mix) : ""}>{r.scenario_mix && typeof r.scenario_mix === "object" ? Object.keys(r.scenario_mix).join(", ") : r.scenario_mix ?? "—"}</td>
                <td className="mono" style={{ textAlign: "right" }}>{dur(r.duration_s)}</td>
                <td className="mono" style={{ textAlign: "right" }} title={r.loss_note ?? ""}>{r.final_loss !== null && r.final_loss !== undefined ? r.final_loss.toFixed(3) : r.loss_note ? "not reported" : "—"}</td>
                <td className="mono" style={{ textAlign: "right" }}>{r.success_n ? `${pc(r.success_k / r.success_n)} (${r.success_k}/${r.success_n})` : NM}</td>
                <td style={{ paddingLeft: 10 }}><span className="vchip" style={{ background: "#ffffff0a", color: r.status === "COMPLETED" || r.status === "done" ? "var(--ok)" : "var(--muted)" }}>{(r.status ?? "?").toUpperCase()}</span></td></tr>))}</tbody>
          </table></div>
        )}
      </Card>
      <div style={{ gridRow: "2 / 4", gridColumn: 2, display: "grid", minHeight: 0 }}>
        <Card title="Inspection models" meta="one per view">
          {models === null ? <Empty>Loading…</Empty> : !models.length ? <Empty>No inspection view is enabled.</Empty> : (
            <div style={{ height: "100%", overflowY: "auto", display: "flex", flexDirection: "column", gap: 8 }}>{models.map((m) => (
              <div key={m.view} style={{ border: "1px solid var(--line)", borderRadius: 8, padding: "8px 10px" }}>
                <div className="row"><b style={{ textTransform: "capitalize" }}>{m.view} view</b><span className="muted" style={{ fontSize: 11 }}>{m.kind}{m.backbone ? ` · ${m.backbone}` : ""}</span>{m.synthetic_defects && <span className="vchip" style={{ background: "#f59e0b22", color: "var(--warn)", marginLeft: "auto" }}>SYNTHETIC DEFECTS</span>}</div>
                {!m.found ? <div className="faint" style={{ fontSize: 12 }}>No metadata.json in {m.dir}: not trained yet.</div> : (<>
                  <div className="muted" style={{ fontSize: 11.5 }}>{m.n_train ?? "?"} good training images{m.roi_mode ? ` · ROI ${m.roi_mode}` : ""}{m.created ? ` · ${String(m.created).slice(0, 16).replace("T", " ")}` : ""}</div>
                  <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0,1fr))", gap: 6, marginTop: 4 }}>
                    {[["AUROC", m.validation?.auroc !== undefined && m.validation?.auroc !== null ? m.validation.auroc.toFixed(2) : NM],
                      ["Validation", m.validation ? `${m.validation.missed ?? "?"} missed · ${m.validation.false_rejects ?? "?"} FR` : NM],
                      ["Calibration", m.calibration ?? "—"], ["Device", `${m.device} · ${m.precision}`]].map(([l, v]) => (
                      <div key={l} style={{ minWidth: 0 }}><div className="faint" style={{ fontSize: 9.5, letterSpacing: ".1em", textTransform: "uppercase" }}>{l}</div><div className="mono" style={{ fontSize: 12, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }} title={String(v)}>{v}</div></div>))}
                  </div></>)}
              </div>))}</div>
          )}
        </Card>
      </div>
      <Card title="Pick success against demos" meta={curve.length ? `measured after each run · 95% interval${mock ? " · MOCK DATA" : ""}` : ""}>
        {!curve.length ? <Empty>{`${NM}: no policy evaluation yet (\`secondlook eval policy\`).`}</Empty> : (
          <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
            {groups.length > 1 && <div className="row" style={{ fontSize: 10.5 }}>{groups.map((g, i) => <span key={g} className="mono" style={{ color: ["var(--good)", "var(--ok)", "var(--igpu)", "var(--npu)"][i % 4] }}>{base(g)}</span>)}</div>}
            <div style={{ flex: 1, minHeight: 0 }}><Curve pts={curve} /></div>
          </div>
        )}
      </Card>
    </div>
  </>);
}
