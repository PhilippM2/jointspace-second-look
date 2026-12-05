// Shell: top bar, side menu with nine pages, one route per page. Space and Esc stop on every page.
import { Suspense, lazy, useEffect, useMemo, useState } from "react";
import { NavLink, Navigate, Route, Routes, useNavigate } from "react-router-dom";
import {
  Activity, AlertTriangle, BarChart3, Bot, Cpu, GitBranch, GraduationCap, History as HistoryIcon, LayoutDashboard, ScanSearch,
} from "lucide-react";
import { control, getJSON, ladderPath, useLive, type State } from "./live";
import CommandBox from "./components/CommandBox";
import { SplitBar, splitLoad, tempText } from "./ui";
import CommandCenter from "./pages/CommandCenter";
import Inspector from "./pages/Inspector";
import DecisionFlow from "./pages/DecisionFlow";
const DigitalTwin = lazy(() => import("./pages/DigitalTwin"));
import Processors from "./pages/Processors";
import Alerts, { openCount, rows as alertRows } from "./pages/Alerts";
import Analytics from "./pages/Analytics";
import Training from "./pages/Training";
import History from "./pages/History";

export const PAGES = [
  { path: "command", label: "Command Center", icon: LayoutDashboard, el: <CommandCenter /> },
  { path: "inspector", label: "Inspector", icon: ScanSearch, el: <Inspector /> },
  { path: "flow", label: "Decision Flow", icon: GitBranch, el: <DecisionFlow /> },
  { path: "twin", label: "Digital Twin", icon: Bot, el: <Suspense fallback={null}><DigitalTwin /></Suspense> },
  { path: "processors", label: "Processors", icon: Cpu, el: <Processors /> },
  { path: "alerts", label: "Alerts", icon: AlertTriangle, el: <Alerts /> },
  { path: "analytics", label: "Analytics", icon: BarChart3, el: <Analytics /> },
  { path: "training", label: "Training", icon: GraduationCap, el: <Training /> },
  { path: "history", label: "History", icon: HistoryIcon, el: <History /> },
];

/** REAL, SIM, MOCK or REPLAY: where the numbers on screen come from. */
export function sourceLabel(s: State | null): string {
  if (!s?.run?.run_id) return "NONE";
  if ((s.badge || "").includes("REPLAY")) return "REPLAY";
  const src = s.run.source;
  return src === "mock" ? "MOCK" : src === "sim" ? "SIM" : src === "real" ? "REAL" : "NONE";
}

export function runState(s: State | null): { label: string; cls: string } {
  const st = (s?.operator?.state || "unknown").toLowerCase();
  if (st === "unknown") return s?.run?.run_id ? { label: "UNKNOWN", cls: "warnc" } : { label: "NO RUN", cls: "idle" };
  if (st === "no loop") return { label: "NO LOOP", cls: "warnc" };
  if (st.includes("stop")) return { label: "STOPPED", cls: "stopped" };
  if (st === "running" || st === "finishing" || st === "analyzing") return { label: st.toUpperCase(), cls: "run" };
  return { label: st.toUpperCase(), cls: "idle" };
}

/** Loop rate from the last loop-health record (median control period), or null when not measured. */
export function loopHz(s: State | null): number | null {
  const loops = s?.loop_health?.loops || {};
  const l = loops.policy?.n ? loops.policy : loops.scripted?.n ? loops.scripted : null;
  return l?.median_ms ? 1000 / l.median_ms : null;
}

async function stopNow(setToast: (t: string) => void) {
  try { const r = await control("stop"); setToast(r?.ok === false ? `Stop: ${r.error || r.message || "no reply"}` : "Stop sent"); }
  catch { setToast("Stop: the dashboard server did not answer. Use the hardware stop."); }
}

function TopBar({ setToast }: { setToast: (t: string) => void }) {
  const { state, connected, lastMsg } = useLive();
  const [meta, setMeta] = useState<any>(null);
  useEffect(() => { getJSON("/api/meta", 30000).then(setMeta).catch(() => setMeta(null)); }, [state?.run?.run_id]);
  const rs = runState(state);
  const [ladder, setLadder] = useState<any>(null);
  useEffect(() => { getJSON(ladderPath(state), 3000).then(setLadder).catch(() => setLadder(null)); }, [state?.run?.run_id, state?.run?.level, state?.ladder_passes?.length]);
  const level = ladder?.shown?.current ?? null;
  const levelTitle = ladder?.shown?.capped ? `config is set to ${ladder.shown.config}; shown ${ladder.shown.current}: the highest level passed${ladder.shown.source ? ` (${ladder.shown.source})` : ""} is ${ladder.shown.highest_passed ?? "none"}` : "";
  const src = sourceLabel(state);
  const dev = state?.devices || {};
  const hz = loopHz(state);
  const setHz = state?.run?.control_hz ?? meta?.control_hz ?? null;
  const hzSrc = (state?.run?.control_hz_source ?? meta?.control_hz_source) === "policy export" ? "the policy export" : "arm.control_hz in cell.yaml";
  const fresh = connected && Date.now() - lastMsg < 5000;
  const busy = (k: string) => { const d = dev[k]; return d && d.busy !== null && d.busy !== undefined ? `${Math.round(d.busy * 100)}%` : "—"; };
  const tempTxt = (d: any) => { const t = tempText(d); return d?.temp_c !== null && d?.temp_c !== undefined ? ` · ${[t.now, t.max].filter(Boolean).join(", ")}${t.label ? ` (${t.label})` : ""}` : ` · temp not measured${t.label ? ` (${t.label})` : ""}`; };
  const busyTitle = (k: string) => busyTitle0(k) + tempTxt(dev[k]);
  const busyTitle0 = (k: string) => { const d = dev[k]; return !d ? `${k}: not measured` : d.busy_src === "ours" ? `${k}: our inference time share (${d.busy_why}); other programs not measured` : d.busy === null ? `${k}: ${d.busy_why || "not measured"}` : `${k}: ours ${d.ours !== null && d.ours !== undefined ? Math.round(d.ours * 100) : "?"}%, other programs ${d.other !== null && d.other !== undefined ? Math.round(d.other * 100) : "?"}% (system busy share ${Math.round((d.busy ?? 0) * 100)}%${d.busy_how ? `, ${d.busy_how}` : ""})`; };
  return (
    <header className="topbar">
      <div className="brand"><span className="logo" />Second Look</div>
      <span className="chip hide-sm">{meta?.cell ?? "cell —"}</span>
      <span className={`chip ${rs.cls}`} title={[state?.operator?.message, levelTitle].filter(Boolean).join(" · ")}><span className="dot" />{rs.label}{level ? ` · LEVEL ${String(level).replace("L", "")}` : ""}</span>
      <span className={`chip src-${src}`} title="Where the numbers come from">{src === "NONE" ? "NO SOURCE" : src}</span>
      <CommandBox setToast={setToast} />
      <div className="busy" title="Busy share per processor: ours (colour) and other programs (grey)">
        {([["CPU", "CPU", "var(--cpu)"], ["GPU", "iGPU", "var(--igpu)"], ["NPU", "NPU", "var(--npu)"]] as const).map(([k, l, c]) => {
          const sl = splitLoad(dev[k]);
          return (<span key={k} title={busyTitle(k)} style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
            <i style={{ background: c }} />{l}
            <SplitBar d={dev[k]} color={c} legend={false} width={30} />
            <b className="mono">{sl.ours !== null ? `${Math.round(sl.ours * 100)}%` : busy(k)}</b>
            {sl.other !== null && <span className="mono faint hide-sm" style={{ fontSize: 10.5 }}>+{Math.round(sl.other * 100)}% other programs</span>}
          </span>);
        })}
      </div>
      <div className={`live ${fresh ? "on" : ""}`} title={connected ? "connected to the dashboard server" : "not connected"}>
        <span className="dot" />{connected ? "LIVE" : "OFFLINE"} <span className="muted hide-sm">Loop</span> <b className="mono" title={`measured control rate; set ${setHz ? `${setHz} Hz` : "—"} from ${hzSrc}`}>{hz ? `${hz.toFixed(0)} Hz` : "—"}</b><span className="muted mono hide-sm" style={{ fontSize: 10.5 }}>{setHz ? `/ ${setHz} set` : ""}</span>
      </div>
      <button className="stopbtn" onClick={() => stopNow(setToast)} title="Stop the arm (Space or Esc on any page)">Stop · Space</button>
    </header>
  );
}

function Side() {
  const { state } = useLive();
  const [models, setModels] = useState<any[]>([]);
  useEffect(() => { getJSON("/api/models", 60000).then((r) => setModels(r.models)).catch(() => {}); }, []);
  const open = useMemo(() => openCount(alertRows(state?.alerts || [], state?.ladder_passes || [], models)), [state?.alerts, state?.ladder_passes, models]);
  return (
    <nav className="side">
      {PAGES.map((p) => (
        <NavLink key={p.path} to={`/${p.path}`} className={({ isActive }) => (isActive ? "active" : "")}>
          <p.icon size={16} />{p.label}{p.path === "alerts" && open > 0 && <span className="badge">{open}</span>}
        </NavLink>
      ))}
      <div className="foot"><Activity size={12} style={{ verticalAlign: -2 }} /> Operator<br /><span className="faint">Joint Space</span><br /><a href="/classic" className="faint" style={{ textDecoration: "underline" }}>classic page</a></div>
    </nav>
  );
}

export default function App() {
  const [toast, setToast] = useState("");
  const nav = useNavigate();
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const typing = e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement;
      if (e.key === "Escape" || (e.code === "Space" && !typing)) {
        e.preventDefault();
        if (typing) (e.target as HTMLElement).blur();
        stopNow(setToast);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  useEffect(() => { const f = (e: Event) => setToast((e as CustomEvent).detail); window.addEventListener("sl-toast", f); return () => window.removeEventListener("sl-toast", f); }, []);
  useEffect(() => { if (!toast) return; const t = setTimeout(() => setToast(""), 4000); return () => clearTimeout(t); }, [toast]);
  useEffect(() => { (window as any).__nav = nav; }, [nav]);
  return (
    <div className="app">
      <TopBar setToast={setToast} />
      <Side />
      <main className="main">
        <Routes>
          <Route path="/" element={<Navigate to="/command" replace />} />
          {PAGES.map((p) => <Route key={p.path} path={`/${p.path}`} element={p.el} />)}
          <Route path="*" element={<Navigate to="/command" replace />} />
        </Routes>
      </main>
      {toast && <div className="toast" role="status">{toast}</div>}
    </div>
  );
}
