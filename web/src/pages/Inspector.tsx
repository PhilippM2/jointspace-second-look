// Inspector: every look of one brick (image, face, score, device, latency), large heatmap, unfolded brick,
// verdict, model settings and time per stage. Live bricks come from the stream, older ones from /api/brick.
import { useEffect, useMemo, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { getJSON, useLive, type Brick, type Look } from "../live";
import { Card, Empty, PageHead, Verdict, NM } from "../ui";
import { FACE_LABEL, media, scoreColor, stageLabel } from "../components/decision";

type Full = Brick & { found?: boolean; run_id?: string; source?: string | null };

function word(s: number | null | undefined, T?: number, m?: number) {
  if (s === null || s === undefined || T === undefined) return "—";
  if (m !== undefined && Math.abs(s - T) <= m) return "unsure";
  return s >= T ? "defect" : "clear";
}

function LookTile({ l, i, n, T, m, dev, on, pick }: { l: Look; i: number; n: number; T?: number; m?: number; dev?: string; on: boolean; pick: () => void }) {
  const c = l.present === false || l.skipped ? "var(--faint)" : scoreColor(l.score, T, m);
  const img = media(l.crop_path) ?? media(l.heatmap_path);
  return (
    <button onClick={pick} className="card" style={{ padding: 6, textAlign: "left", borderColor: on ? "var(--good)" : c === "var(--defect)" ? "#7c3a12" : "var(--line)", background: on ? "#14213a" : "var(--panel)", display: "grid", gridTemplateRows: "minmax(0,1fr) auto", gap: 4 }}>
      <div style={{ position: "relative", background: "#070c16", borderRadius: 6, overflow: "hidden", minHeight: 0 }}>
        {img ? <img src={img} alt={`look ${l.index}`} style={{ width: "100%", height: "100%", objectFit: "contain" }} /> : <div className="empty">no image stored</div>}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr auto", alignItems: "end", gap: 4, minWidth: 0 }}>
        <div style={{ minWidth: 0 }}>
          <div style={{ fontWeight: 600, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{l.face ? FACE_LABEL[l.face] ?? l.face : "no face"}</div>
          <div className="muted" style={{ fontSize: 10.5, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{l.view} camera{l.skipped ? ` · skipped: ${l.skipped}` : l.present === false ? " · no brick" : ""}</div>
          <div className="faint mono" style={{ fontSize: 10, whiteSpace: "nowrap" }}>look {i + 1}/{n} · {dev ?? "?"} · {l.latency_ms !== null && l.latency_ms !== undefined ? `${l.latency_ms.toFixed(0)} ms` : NM}</div>
        </div>
        <div style={{ textAlign: "right" }}>
          <div className="mono" style={{ fontSize: 19, fontWeight: 600, color: c }}>{l.score !== null && l.score !== undefined ? l.score.toFixed(2) : "—"}</div>
          <span className="vchip" style={{ background: "#ffffff0a", color: c }}>{word(l.score, T, m).toUpperCase()}</span>
        </div>
      </div>
    </button>
  );
}

function Unfolded({ b, looks, T, m, seen }: { b: Full; looks: Look[]; T?: number; m?: number; seen: string[] }) {
  const fs = (b.face_scores || {}) as Record<string, { median: number; n: number }>;
  const val = (f: string) => fs[f]?.median ?? (looks.filter((l) => l.face === f && l.score !== null).map((l) => l.score as number).sort((x, y) => y - x)[0] ?? null);
  const cell = (f: string) => {
    const v = val(f); const c = scoreColor(v, T, m); const vis = seen.includes(f) || v !== null;
    return (
      <div style={{ border: `1px ${vis ? "solid" : "dashed"} ${v !== null ? c : "var(--line)"}`, borderRadius: 7, textAlign: "center", padding: "6px 2px", background: v !== null ? "#ffffff06" : "none" }}>
        <div style={{ fontSize: 9.5, letterSpacing: ".1em", textTransform: "uppercase", color: "var(--muted)" }}>{FACE_LABEL[f]}</div>
        <div className="mono" style={{ fontSize: 16, fontWeight: 600, color: v !== null ? c : "var(--faint)" }}>{v !== null ? v.toFixed(2) : vis ? "—" : "hidden"}</div>
      </div>
    );
  };
  const g = { display: "grid", gridTemplateColumns: "repeat(4, minmax(0,1fr))", gap: 6 } as const;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 6, justifyContent: "center", height: "100%" }}>
      <div style={g}><div /> {cell("studs")}<div /><div /></div>
      <div style={g}>{cell("jawL")}{cell("front")}{cell("jawR")}{cell("back")}</div>
      <div style={g}><div />{cell("bottom")}<div /><div /></div>
    </div>
  );
}

export default function Inspector() {
  const { state: s } = useLive();
  const [params] = useSearchParams();
  const nav = useNavigate();
  const [meta, setMeta] = useState<any>(null);
  const [models, setModels] = useState<any[]>([]);
  const [dbList, setDbList] = useState<{ run_id: string | null; bricks: { brick: number }[] }>({ run_id: null, bricks: [] });
  const [stored, setStored] = useState<Full | null>(null);
  const [sel, setSel] = useState<number | null>(null);
  const [mode, setMode] = useState<"overlay" | "image" | "heat">("overlay");
  useEffect(() => { getJSON("/api/meta", 30000).then(setMeta).catch(() => {}); getJSON("/api/models", 30000).then((r) => setModels(r.models)).catch(() => {}); }, []);
  useEffect(() => { getJSON("/api/bricks", 5000).then(setDbList).catch(() => {}); }, [s?.bricks?.length]);

  const live = s?.bricks || [];
  const nums = useMemo(() => [...new Set([...live.map((b) => b.brick), ...dbList.bricks.map((b) => b.brick)])].sort((a, b) => a - b), [live, dbList]);
  const want = params.get("brick") !== null ? Number(params.get("brick")) : nums[nums.length - 1];
  const liveB = live.find((b) => b.brick === want);
  useEffect(() => {
    setSel(null);
    if (liveB || want === undefined || Number.isNaN(want)) { setStored(null); return; }
    getJSON(`/api/brick/${want}`, 3000).then(setStored).catch(() => setStored(null));
  }, [want, !!liveB]);
  const b: Full | null = liveB ?? (stored?.found ? stored : null);
  const looks = b?.looks || [];
  const T = (s?.run?.decision?.threshold ?? meta?.decision?.threshold) as number | undefined;
  const m = (s?.run?.decision?.uncertain_margin ?? meta?.decision?.margin) as number | undefined;
  const devOf = (v: string) => s?.run?.models?.[v]?.device ?? meta?.views?.find((x: any) => x.name === v)?.device;
  const seen = [...new Set((Object.values(s?.run?.view_faces || {}) as string[][]).flat().concat((meta?.views || []).filter((v: any) => v.enabled).flatMap((v: any) => v.faces)))];
  const scored = looks.filter((l) => l.score !== null && l.score !== undefined);
  const top = scored.length ? scored.reduce((a, c) => ((c.score as number) > (a.score as number) ? c : a)) : null;
  const cur = sel !== null ? looks[sel] : top ?? looks[0];
  const idx = nums.indexOf(want);
  const go = (n: number | undefined) => n !== undefined && nav(`/inspector?brick=${n}`);
  const mdl = models.find((x) => x.view === cur?.view) ?? models[0];
  const stages = (b?.stages || []) as [string, number][];
  const total = stages.reduce((a, x) => a + (x[1] || 0), 0);
  const maxSt = Math.max(0.001, ...stages.map((x) => x[1] || 0));
  const col = b?.verdict === "GOOD" ? "var(--good)" : b?.verdict === "DEFECTIVE" ? "var(--defect)" : b?.verdict === "REVIEW" ? "var(--review)" : "var(--stop)";
  const imgA = media(cur?.crop_path), imgH = media(cur?.heatmap_path);

  return (<>
    <PageHead sources={[b ? (liveB ? s?.run?.source : stored?.source) : null]} kicker="One brick, every look" title="Inspector" sub="Every image the cell took of one brick, what it scored, and how the verdict was reached.">
      <button className="btn" disabled={idx <= 0} onClick={() => go(nums[idx - 1])}>‹ Previous</button>
      <span className="btn" style={{ cursor: "default" }}>{want !== undefined && !Number.isNaN(want) ? `Brick ${want}` : "No brick"}</span>
      <button className="btn" disabled={idx < 0 || idx >= nums.length - 1} onClick={() => go(nums[idx + 1])}>Next ›</button>
    </PageHead>
    {!b ? <div className="grid"><Card title="Looks"><Empty>{nums.length ? `No stored record of brick ${want}.` : "No brick has been inspected yet. Run the cell or replay a run; each brick's looks appear here."}</Empty></Card></div> : (
      <div className="grid" style={{ gridTemplateColumns: "1.08fr 1fr 0.86fr", gridTemplateRows: "minmax(0,1fr) minmax(0,0.62fr)" }}>
        <div style={{ gridRow: "1 / 3", display: "grid", minHeight: 0 }}>
          <Card title={`Looks · brick ${b.brick}`} meta={`${looks.length} looks · ${new Set(looks.map((l) => l.face).filter(Boolean)).size} faces${liveB ? "" : " · stored"}`}>
            {!looks.length ? <Empty>This brick has no stored looks.</Empty> : (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(0,1fr))", gridAutoRows: looks.length > 6 ? "minmax(150px, 1fr)" : `minmax(0, calc((100% - ${(Math.ceil(looks.length / 2) - 1) * 8}px) / ${Math.max(2, Math.ceil(looks.length / 2))}))`, gap: 8, height: "100%", overflowY: "auto" }}>
                {looks.map((l, i) => <LookTile key={i} l={l} i={looks.filter((x, k) => k < i && x.face === l.face).length} n={looks.filter((x) => x.face === l.face).length} T={T} m={m} dev={devOf(l.view)} on={cur === l} pick={() => setSel(i)} />)}
              </div>
            )}
          </Card>
        </div>
        <div style={{ display: "grid", minHeight: 0 }}>
          <Card title={`Heatmap${cur?.face ? ` · ${FACE_LABEL[cur.face] ?? cur.face} face` : ""}`} meta={cur ? `look ${cur.index}${cur.score !== null && cur.score !== undefined ? ` · score ${cur.score.toFixed(2)}` : ""}` : ""}>
            <div className="tabs" style={{ marginBottom: 6 }}>
              {(["overlay", "image", "heat"] as const).map((k) => <button key={k} className={mode === k ? "on" : ""} onClick={() => setMode(k)}>{k === "overlay" ? "Overlay" : k === "image" ? "Image" : "Heatmap"}</button>)}
            </div>
            <div style={{ position: "relative", height: "calc(100% - 66px)", background: "#070c16", borderRadius: 8, overflow: "hidden" }}>
              {mode !== "heat" && imgA && <img src={imgA} alt="look" style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain" }} />}
              {mode !== "image" && imgH && <img src={imgH} alt="heatmap" style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain", opacity: mode === "overlay" && imgA ? 0.5 : 1, mixBlendMode: mode === "overlay" && imgA ? "screen" : "normal" }} />}
              {!(mode !== "heat" && imgA) && !(mode !== "image" && imgH) && <Empty>{mode === "image" ? "No image stored for this look." : "No heatmap stored for this look (mock looks and skipped looks have none)."}</Empty>}
            </div>
            <div style={{ height: 6, borderRadius: 3, marginTop: 6, background: "linear-gradient(90deg, #1e293b, #7c2d12, var(--defect))" }} />
            <div className="row faint" style={{ fontSize: 10 }}><span>normal</span><span style={{ marginLeft: "auto" }}>anomalous</span></div>
          </Card>
        </div>
        <div style={{ display: "grid", gridTemplateRows: "minmax(0,1fr) minmax(0,0.8fr)", gap: 12, minHeight: 0 }}>
          <Card title="Unfolded brick" meta={`${Object.keys(b.face_scores || {}).length || new Set(scored.map((l) => l.face)).size} of 6 faces`}><Unfolded b={b} looks={looks} T={T} m={m} seen={seen} /></Card>
          <Card title="Verdict">
            <div className="vbig" style={{ color: col }}>{b.verdict}</div>
            <div className="reason" style={{ overflow: "hidden", display: "-webkit-box", WebkitLineClamp: 3, WebkitBoxOrient: "vertical" }}>{b.reason}</div>
            <div className="row"><Verdict v={b.verdict} />{b.one_look_verdict && <span className="faint" style={{ fontSize: 11 }}>one look would have said <b>{b.one_look_verdict}</b></span>}</div>
          </Card>
        </div>
        <div style={{ display: "grid", minHeight: 0 }}>
          <Card title="Inspection model" meta={mdl ? `${mdl.view} view` : ""}>
            {!mdl ? <Empty>No model information.</Empty> : (
              <table className="t"><tbody>
                <tr><td className="muted">Model</td><td>{mdl.kind}{mdl.backbone ? ` · ${mdl.backbone}` : ""}{mdl.found ? "" : " · metadata not found"}</td></tr>
                <tr><td className="muted">Input</td><td>{mdl.size ? `${mdl.size} × ${mdl.size}` : NM} · {mdl.roi_mode === "brick" ? "brick-only crop" : "fixed region"}</td></tr>
                <tr><td className="muted">Threshold</td><td className="mono">{T !== undefined ? T.toFixed(2) : "—"}{m !== undefined ? ` · unsure ${(T! - m).toFixed(2)}–${(T! + m).toFixed(2)}` : ""}</td></tr>
                <tr><td className="muted">Device</td><td>{mdl.device} · {mdl.precision}</td></tr>
                <tr><td className="muted">Trained on</td><td>{mdl.n_train !== null && mdl.n_train !== undefined ? `${mdl.n_train} good images` : NM}{mdl.synthetic_defects ? " · synthetic defects in val/test" : ""}</td></tr>
                <tr><td className="muted">Validation</td><td>{mdl.validation ? `${mdl.validation.missed} missed of ${mdl.validation.n_defect} · ${mdl.validation.false_rejects} false rejects of ${mdl.validation.n_good}` : NM}</td></tr>
              </tbody></table>
            )}
          </Card>
        </div>
        <div style={{ display: "grid", minHeight: 0 }}>
          <Card title="Time of this brick" meta={total ? `${total.toFixed(1)} s` : ""}>
            {!stages.length ? <Empty>No stage timings stored.</Empty> : (
              <div style={{ height: "100%", overflowY: "auto" }}>
                {stages.map(([n, t], i) => (
                  <div key={i} className="row" style={{ fontSize: 11.5, marginBottom: 3 }}>
                    <span style={{ width: 96, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{stageLabel(n)}</span>
                    <div className="bar" style={{ flex: 1 }}><i style={{ width: `${(100 * (t || 0)) / maxSt}%`, background: n.startsWith("look") || n === "relook" ? "var(--npu)" : "var(--good)" }} /></div>
                    <span className="mono" style={{ width: 44, textAlign: "right" }}>{(t || 0).toFixed(1)} s</span>
                  </div>
                ))}
              </div>
            )}
          </Card>
        </div>
      </div>
    )}
  </>);
}
