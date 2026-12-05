// Digital Twin: the SO-101 drawn from the twin feed (joint positions computed on the server from the arm's
// MuJoCo model at the measured pose), each motor coloured by measured effort; the gravity load is an estimate
// and labelled so. Draws at most 15 fps, only when new joint data arrives (or the view is dragged), no
// shadows, and not at all while the tab is hidden.
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { useLive, type Twin } from "../live";
import { Card, Empty, PageHead, NM, useSize } from "../ui";
import { ArmSketch, chain, effortColor, effortShares, stageLabel } from "../components/decision";

const NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"];
const MIN_FRAME_MS = 1000 / 15;
const hex = (v: number | null | undefined) => (v === null || v === undefined ? 0x5d6a80 : v > 0.6 ? 0xef4444 : v > 0.35 ? 0xf59e0b : 0x2dd4bf);

function Arm3D({ twin, tick }: { twin: Twin | null; tick: number }) {
  const host = useRef<HTMLDivElement>(null);
  const ctx = useRef<{ r: THREE.WebGLRenderer; scene: THREE.Scene; cam: THREE.PerspectiveCamera; ctl: OrbitControls; arm: THREE.Group; last: number; pending: boolean; draw: () => void } | null>(null);
  const [frames, setFrames] = useState(0);

  useEffect(() => {
    const el = host.current!;
    let r: THREE.WebGLRenderer;
    try { r = new THREE.WebGLRenderer({ antialias: true, alpha: true }); } catch { el.textContent = "3D is not available in this browser: use 2D."; return; }
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
    r.shadowMap.enabled = false;
    el.appendChild(r.domElement);
    const scene = new THREE.Scene();
    const cam = new THREE.PerspectiveCamera(40, 1, 0.01, 10);
    cam.position.set(0.38, -0.42, 0.3); cam.up.set(0, 0, 1);
    const ctl = new OrbitControls(cam, r.domElement);
    ctl.target.set(0.1, 0, 0.1); ctl.enableDamping = false; ctl.update();
    scene.add(new THREE.HemisphereLight(0xffffff, 0x334155, 1.1));
    const dl = new THREE.DirectionalLight(0xffffff, 0.8); dl.position.set(1, -1, 2); dl.castShadow = false; scene.add(dl);
    const grid = new THREE.GridHelper(0.8, 16, 0x2c3b58, 0x1a2438); grid.rotation.x = Math.PI / 2; scene.add(grid);
    const arm = new THREE.Group(); scene.add(arm);
    const c = { r, scene, cam, ctl, arm, last: 0, pending: false, draw: () => {} };
    c.draw = () => {
      if (document.hidden) { c.pending = true; return; }
      const now = performance.now();
      if (now - c.last < MIN_FRAME_MS) { if (!c.pending) { c.pending = true; setTimeout(() => { c.pending = false; c.draw(); }, MIN_FRAME_MS - (now - c.last)); } return; }
      c.last = now;
      const w = el.clientWidth, h = el.clientHeight;
      if (w && h && (r.domElement.width !== Math.round(w * r.getPixelRatio()) || r.domElement.height !== Math.round(h * r.getPixelRatio()))) { r.setSize(w, h, false); r.domElement.style.width = "100%"; r.domElement.style.height = "100%"; cam.aspect = w / h; cam.updateProjectionMatrix(); }
      r.render(scene, cam);
      setFrames((f) => f + 1);
    };
    ctl.addEventListener("change", c.draw);
    const vis = () => { if (!document.hidden && c.pending) { c.pending = false; c.draw(); } };
    document.addEventListener("visibilitychange", vis);
    const ro = new ResizeObserver(() => c.draw()); ro.observe(el);
    ctx.current = c;
    return () => { ro.disconnect(); document.removeEventListener("visibilitychange", vis); ctl.dispose(); r.dispose(); el.removeChild(r.domElement); ctx.current = null; };
  }, []);

  useEffect(() => {
    const c = ctx.current; if (!c || !twin?.points?.length) return;
    c.arm.clear();
    const pts = chain(twin.points).map((p) => new THREE.Vector3(p[0], p[1], p[2]));
    const eff = effortShares(twin);
    const link = new THREE.MeshStandardMaterial({ color: 0xc7d2e4, roughness: 0.55 });
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i], b = pts[i + 1], len = a.distanceTo(b); if (len < 1e-4) continue;
      const m = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, len, 12), link);
      m.position.copy(a.clone().add(b).multiplyScalar(0.5));
      m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
      c.arm.add(m);
    }
    pts.forEach((p, i) => {
      const j = i - 1;
      const m = new THREE.Mesh(new THREE.SphereGeometry(i === 0 ? 0.03 : 0.02, 16, 12), new THREE.MeshStandardMaterial({ color: i === 0 ? 0x334155 : hex(j >= 0 ? eff[j] : null), roughness: 0.4 }));
      m.position.copy(p); c.arm.add(m);
    });
    c.draw();
  }, [tick]);

  return (<div style={{ position: "relative", width: "100%", height: "100%" }}>
    <div ref={host} style={{ position: "absolute", inset: 0 }} data-nocheck />
    <span className="mono faint" style={{ position: "absolute", right: 6, bottom: 4, fontSize: 10 }}>{frames} frames drawn</span>
  </div>);
}

function EffortChart({ hist, joints }: { hist: { t: number; e: (number | null)[] | null; g: number[]; stage: string | null }[]; joints: number[] }) {
  const [ref, sz] = useSize<HTMLDivElement>();
  const measured = hist.some((h) => h.e && h.e.some((v) => v !== null));
  const t0 = hist[0]?.t ?? 0, T = Math.max(0.5, (hist[hist.length - 1]?.t ?? 0) - t0);
  const W = Math.max(60, sz.w), H = Math.max(40, sz.h);
  const X = (t: number) => 4 + ((t - t0) / T) * (W - 8), Y = (v: number) => 6 + (1 - Math.min(1, v / 0.6)) * (H - 20);
  const cols = ["var(--warn)", "var(--good)", "var(--igpu)"];
  const val = (h: (typeof hist)[0], j: number) => (measured ? (h.e?.[j] !== null && h.e?.[j] !== undefined ? Math.min(1, Math.abs(h.e![j] as number) / 1000) : null) : h.g?.[j] ?? null);
  const stages: { s: string; t: number }[] = [];
  hist.forEach((h) => { if (h.stage && h.stage !== stages[stages.length - 1]?.s) stages.push({ s: h.stage, t: h.t }); });
  return (
    <div ref={ref} style={{ width: "100%", height: "100%" }}>{sz.w > 0 && (
      <svg width={W} height={H} style={{ display: "block" }}>
        {stages.map((st, i) => <g key={i}><line x1={X(st.t)} x2={X(st.t)} y1={0} y2={H - 14} stroke="#22304a" /><text x={X(st.t) + 3} y={10} fontSize={9.5} fill="var(--muted)">{stageLabel(st.s)}</text></g>)}
        {[0.25, 0.5].map((v) => <g key={v}><line x1={0} x2={W} y1={Y(v)} y2={Y(v)} stroke="#1a2438" /><text x={W - 4} y={Y(v) - 2} fontSize={9} textAnchor="end" fill="var(--faint)" fontFamily="JetBrains Mono">{v * 100}%</text></g>)}
        {joints.map((j, k) => {
          let d = ""; hist.forEach((h) => { const v = val(h, j); if (v === null) return; d += `${d ? "L" : "M"}${X(h.t).toFixed(1)},${Y(v).toFixed(1)}`; });
          return <path key={j} d={d} fill="none" stroke={cols[k]} strokeWidth={1.8} strokeDasharray={measured ? undefined : "5 3"} />;
        })}
        <text x={4} y={H - 2} fontSize={9.5} fill="var(--faint)" fontFamily="JetBrains Mono">0 s</text>
        <text x={W - 4} y={H - 2} fontSize={9.5} fill="var(--faint)" textAnchor="end" fontFamily="JetBrains Mono">{T.toFixed(1)} s</text>
      </svg>)}
    </div>
  );
}

export default function DigitalTwin() {
  const { state: s, twinTick, twinHist } = useLive();
  const [mode, setMode] = useState<"3d" | "2d">("3d");
  const tw = s?.twin ?? null;
  const eff = effortShares(tw);
  const est = tw?.gravity_share_est || [];
  const measured = !!tw?.effort?.some((v) => v !== null);
  const brick = s?.current?.brick ?? null;
  const hist = useMemo(() => { const b = twinHist.filter((h) => h.brick === brick && brick !== null); return b.length > 1 ? b : twinHist.slice(-300); }, [twinHist, brick]);
  const hottest = eff.reduce<number>((a, v, i) => (v !== null && (a < 0 || v > (eff[a] ?? -1)) ? i : a), -1);
  return (<>
    <PageHead sources={[tw?.source, s?.run?.source]} kicker="The arm, live" title="Digital Twin" sub="A live copy of the arm: where each joint is, how hard each motor works, and what the model expected.">
      <div className="tabs"><button className={mode === "3d" ? "on" : ""} onClick={() => setMode("3d")} style={{ padding: "6px 14px" }}>3D</button><button className={mode === "2d" ? "on" : ""} onClick={() => setMode("2d")} style={{ padding: "6px 14px" }}>2D</button></div>
    </PageHead>
    <div className="grid" style={{ gridTemplateColumns: "1.55fr 1fr", gridTemplateRows: "minmax(0,1fr) minmax(0,1fr) minmax(0,0.85fr)" }}>
      <div style={{ gridRow: "1 / 3", display: "grid", minHeight: 0 }}>
        <Card title="Arm · live" meta={tw ? `≤ 15 fps · redraws on new joint data · ${tw.source ?? "?"} · mapping ${tw.mapping}` : ""}>
          {!tw ? <Empty>No joint data yet. The twin follows the arm's telemetry while a run is on.</Empty> : tw.error ? <Empty>{`twin: ${tw.error}`}</Empty> : (
            <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
              <div style={{ flex: 1, minHeight: 0 }}>{mode === "3d" ? <Arm3D twin={tw} tick={twinTick} /> : <ArmSketch twin={tw} height={360} />}</div>
              <div className="row" style={{ gap: 6 }}>
                <span className="chip" style={{ color: "var(--igpu)" }}>under 35% of stall</span><span className="chip" style={{ color: "var(--warn)" }}>35 to 60%</span><span className="chip" style={{ color: "var(--stop)" }}>over 60%</span>
                <span className="faint" style={{ fontSize: 11, marginLeft: "auto" }}>{measured ? "colour = measured effort" : `effort ${NM}: joints grey`}</span>
              </div>
            </div>
          )}
        </Card>
      </div>
      <Card title="Per motor" meta="effort measured · gravity load estimated from the model">
        {!tw ? <Empty>No joint data yet.</Empty> : (
          <table className="t" style={{ tableLayout: "fixed" }}>
            <colgroup><col style={{ width: "26%" }} /><col /><col /><col /><col style={{ width: "24%" }} /><col /></colgroup>
            <thead><tr><th>Joint</th><th style={{ textAlign: "right" }}>Angle</th><th style={{ textAlign: "right" }}>Effort</th><th style={{ textAlign: "right" }}>Est.</th><th>Share of stall</th><th style={{ textAlign: "right" }}>Temp</th></tr></thead>
            <tbody>{NAMES.map((n, i) => (
              <tr key={n}><td className="mono">{tw.joints?.[i] ?? n}</td>
                <td className="mono" style={{ textAlign: "right" }}>{tw.angles_deg?.[i] !== undefined ? `${tw.angles_deg[i].toFixed(1)}°` : "—"}</td>
                <td className="mono" style={{ textAlign: "right", fontWeight: 600 }}>{eff[i] !== null && eff[i] !== undefined ? `${Math.round(eff[i]! * 100)}%` : "—"}</td>
                <td className="mono muted" style={{ textAlign: "right" }}>{est[i] !== undefined && i !== 5 ? `${Math.round(est[i] * 100)}%` : "—"}</td>
                <td><div className="bar"><i style={{ width: `${((eff[i] ?? est[i] ?? 0) as number) * 100}%`, background: eff[i] !== null && eff[i] !== undefined ? effortColor(eff[i]!) : "#5d6a80", opacity: eff[i] !== null && eff[i] !== undefined ? 1 : 0.6 }} /></div></td>
                <td className="mono" style={{ textAlign: "right" }}>{tw.temperature?.[i] !== null && tw.temperature?.[i] !== undefined ? `${tw.temperature[i]} °C` : "—"}</td></tr>))}</tbody>
          </table>
        )}
      </Card>
      <Card title="Shadow twin" meta="optional · off">
        <Empty>Shadow twin not built (ONSITE_TODO #38): no expected-effort trace to compare against. The estimate column is the gravity load at the measured pose, not a prediction of the cycle.</Empty>
      </Card>
      <div style={{ gridColumn: "1 / 3", display: "grid", minHeight: 0 }}>
        <Card title={`Effort over the cycle${brick !== null ? ` · brick ${brick}` : ""}`} meta={hist.length ? `${hist.length} samples · ${measured ? "measured" : "estimated gravity load (dashed): effort not measured"}` : ""}>
          {hist.length < 2 ? <Empty>No joint samples yet.</Empty> : (
            <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
              <div style={{ flex: 1, minHeight: 0 }}><EffortChart hist={hist} joints={[1, 2, 3]} /></div>
              <div className="row" style={{ fontSize: 11 }}><span style={{ color: "var(--warn)" }}>shoulder lift</span><span style={{ color: "var(--good)" }}>elbow flex</span><span style={{ color: "var(--igpu)" }}>wrist flex</span><span className="faint">share of stall torque, 0 to 60%{hottest >= 0 ? ` · highest now: ${NAMES[hottest]}` : ""}</span></div>
            </div>
          )}
        </Card>
      </div>
    </div>
  </>);
}
