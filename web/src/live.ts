// Live state from the dashboard server: one WebSocket (/ws) sends a snapshot, then small updates.
// Everything shown comes from here or from the read-only /api endpoints; nothing is invented.
import { useEffect, useSyncExternalStore } from "react";

export type Look = {
  index: number; view: string; face: string | null; score: number | null; present: boolean;
  crop_path?: string | null; heatmap_path?: string | null; latency_ms?: number | null; total_ms?: number | null;
  raw_score?: number | null; threshold?: number | null; skipped?: string | null;
};
export type Brick = {
  brick: number; verdict: string; reason: string; looks_used: number; regrasps: number; max_score: number | null;
  cycle_s: number | null; truth_defective: boolean | null; truth_face: string | null; one_look_verdict: string | null;
  energy_j: number | null; energy_net_j: number | null; energy_noise_j?: number | null; stages?: [string, number][] | null;
  face_scores?: Record<string, { median: number; n: number; scores: number[] }> | null; relooks?: number | null;
  faces_required?: number | null; scenario?: string | null; looks: Look[]; defect_face?: string | null;
};
export type Rate = { k: number; n: number; p: number | null; lo: number; hi: number };
export type Device = { busy: number | null; busy_src: string; busy_why: string; busy_how?: string; ours?: number | null; other?: number | null; temp_c?: number | null; temp_why?: string; temp_src?: string; temp_label?: string; temp_max_60s?: number | null };
export type Alert = { level: string; message: string; t: number; kind: string | null; brick?: number | null; id?: string };
export type CamStat = { fps: number | null; received: number; dropped: number | null; age: { n: number; median_ms: number; p99_ms: number; max_ms: number } | null };
export type LoopHealth = {
  level: string | null; streak: number; t_wall: number; cpu_busy: number | null;
  loops: Record<string, { target_ms: number | null; n: number; median_ms?: number; p99_ms?: number; max_ms?: number }>;
  cameras: Record<string, CamStat>; policy_latency: { median_ms: number; p99_ms: number } | null; not_measured: string[];
};
export type Twin = {
  joints: string[]; units: number[]; angles_deg: number[]; points: number[][]; gravity_share_est: number[];
  effort: (number | null)[] | null; temperature: (number | null)[] | null; mapping: string; source?: string; error?: string;
};
export type Current = { brick: number | null; stage: string | null; stages: [string, number][]; looks: Look[];
  verdict: { verdict: string; reason: string; max_score: number | null; final: boolean; looks_used: number } | null };
export type State = {
  run: Record<string, any>; badge: string; operator: { state: string; message: string };
  current: Current; bricks: Brick[]; kpis: Record<string, any>; twin: Twin | null;
  scores: { score: number; truth: boolean | null; on_defect_face: boolean }[]; alerts: Alert[];
  frames: Record<string, { index: number; face: string | null; score: number | null; present: boolean; mock: boolean; brick: number | null; t: number }>;
  devices: Record<string, Device>; analysis: Record<string, any> | null; loop_health: LoopHealth | null;
  ladder_passes: Record<string, any>[];
};

type Store = { state: State | null; connected: boolean; lastMsg: number; frameTick: Record<string, number>; twinTick: number;
  devHist: { t: number; d: Record<string, Device> }[];
  twinHist: { t: number; brick: number | null; stage: string | null; e: (number | null)[] | null; g: number[] }[] };
let store: Store = { state: null, connected: false, lastMsg: 0, frameTick: {}, twinTick: 0, devHist: [], twinHist: [] };
const subs = new Set<() => void>();
const emit = () => { store = { ...store }; subs.forEach((f) => f()); };

function apply(m: any): void {
  const s = store.state;
  if (m.type === "multi") { m.messages.forEach(apply); return; }
  if (m.type === "snapshot" || m.type === "run") { store.state = m.state; return; }
  if (!s) return;
  switch (m.type) {
    case "operator": s.operator = m.operator; break;
    case "alert": s.alerts = [m.alert, ...s.alerts].slice(0, 200); break;
    case "devices":
      s.devices = m.devices; store.devHist = [...store.devHist, { t: Date.now(), d: m.devices }].slice(-120);
      if (m.sync && outOfSync(s, m.sync)) resync();
      break;
    case "twin":
      s.twin = m.twin; store.twinTick++;
      if (m.twin && !m.twin.error) store.twinHist = [...store.twinHist, { t: Date.now() / 1000, brick: s.current?.brick ?? null, stage: s.current?.stage ?? null, e: m.twin.effort, g: m.twin.gravity_share_est }].slice(-900);
      break;
    case "frame": s.frames = { ...s.frames, [m.view]: m.meta }; store.frameTick = { ...store.frameTick, [m.view]: Date.now() }; break;
    case "brick":                       // after a resync the brick may already be there: never count it twice
      if (!s.bricks.some((b) => b.brick === m.row.brick)) s.bricks = [m.row, ...s.bricks].slice(0, 200);
      s.kpis = m.kpis; break;
    case "loop_health": s.loop_health = m.loop_health; break;
    case "ladder_pass": s.ladder_passes = [...(s.ladder_passes || []), m.pass]; break;
    case "analysis": s.analysis = m.analysis; break;
    case "stage": s.current = { ...s.current, brick: m.brick, stage: m.stage, stages: m.stages ?? s.current.stages }; break;
    case "look":
      if (m.brick !== s.current.brick) s.current = { brick: m.brick, stage: null, stages: [], looks: [], verdict: null };
      s.current = { ...s.current, looks: [...s.current.looks, m.look] }; break;
    case "verdict": if (m.brick === s.current.brick) s.current = { ...s.current, verdict: m.verdict }; break;
    default: break;
  }
  store.state = { ...s };
}

/** The server's run, brick count and last loop-health time against ours: a message was lost if they differ. */
export function outOfSync(s: State, sync: { run_id: string | null; bricks: number; loop_health_t: number | null }): boolean {
  if ((sync.run_id ?? null) !== (s.run?.run_id ?? null)) return true;
  if (sync.bricks !== (s.bricks?.length ?? 0)) return true;
  return (sync.loop_health_t ?? null) !== ((s.loop_health as any)?.t_wall ?? null);
}

let resyncing = false;
/** Reload the whole state from /api/state (after a lost message); the device history is kept. */
function resync(): void {
  if (resyncing) return;
  resyncing = true;
  fetch("/api/state").then((r) => r.json()).then((st) => { store.state = st; emit(); })
    .catch(() => { /* the next devices message tries again */ })
    .finally(() => { setTimeout(() => { resyncing = false; }, 2000); });
}

let started = false;
function connect(): void {
  if (started) return;
  started = true;
  const open = () => {
    const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
    ws.onopen = () => { store.connected = true; emit(); };
    ws.onmessage = (e) => { try { apply(JSON.parse(e.data)); store.lastMsg = Date.now(); emit(); } catch { /* bad message: ignore */ } };
    ws.onclose = () => { store.connected = false; emit(); setTimeout(open, 1500); };
    ws.onerror = () => ws.close();
  };
  open();
}

export function useLive(): Store {
  useEffect(connect, []);
  return useSyncExternalStore((f) => { subs.add(f); return () => subs.delete(f); }, () => store);
}
export const liveStore = () => store;

// read-only JSON from /api, cached per path, refreshed when asked
const cache = new Map<string, { t: number; v: any; p?: Promise<any> }>();
export async function getJSON<T = any>(path: string, maxAgeMs = 5000): Promise<T> {
  const c = cache.get(path);
  if (c && Date.now() - c.t < maxAgeMs) return c.v;
  if (c?.p) return c.p;
  const p = fetch(path).then((r) => { if (!r.ok) throw new Error(`${path}: ${r.status}`); return r.json(); });
  cache.set(path, { t: c?.t ?? 0, v: c?.v, p });
  try { const v = await p; cache.set(path, { t: Date.now(), v }); return v; }
  catch (e) { cache.set(path, { t: c?.t ?? 0, v: c?.v }); throw e; }
}

export async function control(cmd: string, args: { text?: string; view?: string } = {}): Promise<any> {
  const r = await fetch(`/api/control/${cmd}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(args) });
  return r.json();
}

/** /api/ladder for the live run: the shown level is capped at the highest level passed on this source plus one. */
export function ladderPath(s: State | null): string {
  const q = new URLSearchParams();
  if (s?.run?.source) q.set("source", s.run.source);
  if (s?.run?.level) q.set("level", s.run.level);
  const qs = q.toString();
  return `/api/ladder${qs ? `?${qs}` : ""}`;
}
