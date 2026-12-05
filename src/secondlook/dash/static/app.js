// Second Look dashboard client: one WebSocket, plain DOM and SVG, no build step.
// One fixed 1920x1080 screen (docs/design/dashboard_v5_reference.html), scaled to fit the window.
// Every value shown comes from the robot loop's events; what is not measured says so.
import { keyAction, sendCommand } from "./keys.js";
import { C, esc, f2, median, classify, clsColor, NM } from "./ui.js";
import { renderFaces, DEFAULT_SEEN } from "./faces.js";
import { renderDecision } from "./decision.js";
import { renderTimeline } from "./timeline.js";
import { renderTwin } from "./twin.js";

const $ = (id) => document.getElementById(id);
let S = { run: {}, bricks: [], scores: [], current: {}, kpis: {}, operator: {}, badge: "", frames: {}, alerts: [] };
let bench = { rows: [], views: {}, policy_device: null };
let wsUp = false, statusAsked = false, audio = null;
let robotMode = null;
let instruction = null;          // {enabled, why} from the robot loop: does the loaded policy take text?            // "real" | "sim" | "mock", from the robot loop's control replies
// Client-side timing of the current brick: stage durations come from events, the running stage's
// elapsed time from this browser's clock (the robot loop sends no stage_finished to browsers).
let T = { brick: null, activeSince: null, done: false };
let V = { brick: null, list: [] };            // every decide() result of the current brick, in order
let TS = { brick: null, list: [] };           // telemetry samples of the current brick
let twinTimes = [], telemetryKind = "none";
let frameView = null;

// ------------------------------------------------------------------ fit the 1920x1080 screen to the window
function fit() {
  const s = Math.min(window.innerWidth / 1920, window.innerHeight / 1080);
  $("screen").style.transform = `translate(${(window.innerWidth - 1920 * s) / 2}px, ${(window.innerHeight - 1080 * s) / 2}px) scale(${s})`;
}
window.addEventListener("resize", fit);
fit();

// ------------------------------------------------------------------ helpers
const dec = () => ({ threshold: 0.5, uncertain_margin: 0.08, max_looks: null, roll_deg: null, ...(S.run.decision || {}) });
const isReplay = () => (S.badge || "").startsWith("REPLAY");
const isMock = () => (isReplay() ? S.run.source : robotMode || S.run.source) === "mock";
const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);
const devOf = (d) => (!d ? "CPU" : /^GPU/i.test(d) ? "GPU" : /^NPU/i.test(d) ? "NPU" : "CPU");
const inspectMode = () => S.run.inspect || Object.values(S.run.models || {}).map((m) => m && m.inspect).find(Boolean);
const curRow = () => S.bricks.find((b) => b.brick === S.current.brick) || null;

function beep() {
  if ($("mute").checked) return;
  try {
    audio = audio || new (window.AudioContext || window.webkitAudioContext)();
    const o = audio.createOscillator(), g = audio.createGain();
    o.type = "square"; o.frequency.value = 880; g.gain.value = 0.15;
    o.connect(g); g.connect(audio.destination); o.start();
    setTimeout(() => { o.frequency.value = 660; }, 180);
    setTimeout(() => o.stop(), 420);
  } catch (e) { /* audio blocked until the page gets a click */ }
}

let toastTimer = null;
function toast(text, level) {
  const t = $("toast");
  t.textContent = text; t.className = "toast" + (level === "error" ? " error" : ""); t.hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.hidden = true; }, level === "error" ? 12000 : 5000);
}

// ------------------------------------------------------------------ operator controls
async function command(cmd, text) {
  $("ctlmsg").textContent = `${cmd}…`;
  try {
    const r = await sendCommand(cmd, text);
    const msg = r.message + (r.round_trip_ms != null ? ` (${r.round_trip_ms.toFixed(0)} ms)` : "");
    $("ctlmsg").textContent = msg;
    if (cmd !== "status") toast(msg, r.ok === false ? "error" : "info");
    $("btn-kill").hidden = !r.timeout;
    if (r.timeout) { $("btn-kill").dataset.pid = r.pid || ""; $("drawer").hidden = false; $("btn-more").setAttribute("aria-expanded", "true"); }
    if (r.mode) robotMode = r.mode;
    if (r.instruction) instruction = r.instruction;
    if (r.state) setOperator({ state: r.state, message: r.message });
    return r;
  } catch (e) { $("ctlmsg").textContent = `dashboard error: ${e}`; toast(`dashboard error: ${e}`, "error"); return null; }
}
$("btn-start").onclick = () => command("start");
$("btn-finish").onclick = () => command("finish");
$("btn-stop").onclick = () => command("stop");
$("btn-reset").onclick = () => command("reset");
$("btn-reref").onclick = () => command("reref");
$("btn-instr").onclick = () => command("instruction", $("instr").value);
$("btn-more").onclick = () => {
  const open = $("drawer").hidden;
  $("drawer").hidden = !open; $("btn-more").setAttribute("aria-expanded", String(open));
};
document.addEventListener("pointerdown", (e) => {
  if (!$("drawer").hidden && !$("drawer").contains(e.target) && e.target !== $("btn-more")) {
    $("drawer").hidden = true; $("btn-more").setAttribute("aria-expanded", "false");
  }
});
$("btn-kill").onclick = async () => {
  const pid = Number($("btn-kill").dataset.pid);
  if (!pid || !confirm(`Force-kill robot loop pid ${pid}? Servos keep their last goal with torque on.`)) return;
  const r = await fetch("/api/force-kill", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pid }) });
  $("ctlmsg").textContent = (await r.json()).message;
};
window.addEventListener("keydown", (e) => {
  const a = keyAction(e);
  if (a) { e.preventDefault(); command(a); }
});

// The robot loop only announces its state when it changes, and a late page may have missed run_started:
// ask it (read-only "status") for its state and mode after every snapshot.
async function askStatus() {
  if (statusAsked || isReplay() || !wsUp) return;
  statusAsked = true;
  try {
    const r = await sendCommand("status");
    if (r && r.mode && r.mode !== robotMode) { robotMode = r.mode; renderKpis(); }
    if (r && r.instruction) instruction = r.instruction;
    if (r && r.state) setOperator({ state: r.state, message: r.reason || "" });
    else if (r && r.timeout) { robotMode = null; setOperator({ state: "no robot loop", message: r.message }); }
  } catch (e) { /* the chip keeps its last text */ }
}

// ------------------------------------------------------------------ header
function setOperator(op) {
  S.operator = op;
  const st = op.state || "unknown", b = S.current.brick;
  const chip = $("opchip");
  let text, cls = "";
  if (!wsUp) text = "Dashboard reconnecting…";
  else if (isReplay()) text = st === "replay finished" ? "Replay finished" : `Replay${b ? " · brick " + b : ""}`;
  else if (st === "idle" && PAUSES.some((p) => (op.message || "").startsWith(p))) { text = op.message; cls = "stopped"; }
  else if ((st === "idle" || st === "unknown") && cameraMoved()) { text = "Camera moved, re-reference"; cls = "stopped"; }
  else if (st === "idle" && /^finished after brick/.test(op.message || "")) text = op.message;   // why it stopped
  else if (st === "idle" || st === "unknown") text = "Ready, press Start";
  else if (st === "running") { text = `Running${b ? " · brick " + b : ""}`; cls = "running"; }
  else if (st === "finishing") { text = `Finishing brick ${b || ""}`.trim(); cls = "running"; }
  else if (st === "stopping") { text = "Stopping…"; cls = "stopped"; }
  else if (st === "stopped") { text = "Stopped · Reset or Start"; cls = "stopped"; }
  else if (st === "finished") text = "Run finished";
  else if (st === "no robot loop") text = "Robot loop not answering";
  else text = cap(st);
  $("optext").textContent = text;
  chip.className = "opchip " + cls;
  chip.title = op.message || "";
  renderMode();
  const all = ["btn-start", "btn-finish", "btn-stop", "btn-reset", "btn-instr", "btn-reref"];
  if (isReplay()) { all.forEach((id) => { $(id).disabled = true; }); return; }
  all.forEach((id) => { $(id).disabled = false; });
  const idle = ["idle", "stopped", "unknown"].includes(st);
  const showFinish = ["running", "finishing"].includes(st);
  $("btn-start").hidden = showFinish; $("btn-finish").hidden = !showFinish;
  $("btn-start").disabled = !idle;
  $("btn-finish").disabled = st !== "running";
  $("btn-finish").textContent = st === "finishing" ? "Finishing…" : "Finish after brick";
  $("btn-reset").disabled = !idle; $("btn-reref").disabled = !idle;
  // the instruction box: only for a loaded policy that reads text (SmolVLA, Pi0.5), and only when idle
  const off = instruction && !instruction.enabled;
  $("btn-instr").disabled = !idle || !!off; $("instr").disabled = !!off;
  $("instrwhy").hidden = !off; $("instrwhy").textContent = off ? `Instruction off: ${instruction.why}.` : "";
}

// Pauses the loop announces in its operator message (scene check, failed pick); the chip shows them as is.
const PAUSES = ["Camera moved", "Lighting changed", "Camera blocked", "Camera frozen", "Bowl moved",
  "Could not pick", "Top view empty"];
// A page that joins late: the newest scene alert or camera_ok decides (alerts are newest first).
const SCENE_KINDS = ["camera_moved", "scene_lighting", "scene_blocked", "scene_frozen", "scene_bowl"];
function cameraMoved() {
  const a = (S.alerts || []).find((x) => SCENE_KINDS.includes(x.kind) || x.kind === "camera_ok");
  return !!a && a.kind === "camera_moved";
}

function renderMode() {
  // the mode the robot loop reports in its control replies; else the run's source from run_started
  const src = robotMode || S.run.source;
  let mode = src ? src.toUpperCase() : S.run.run_id ? "MODE UNKNOWN" : "NO RUN YET";
  if (isReplay()) mode = S.run.source === "mock" ? "REPLAY, mock data" : "REPLAY";
  const st = S.operator.state;
  const word = isReplay() ? "" : st === "unknown" || !st ? (src ? "state unknown" : "") : st === "no robot loop" ? "" : st;
  $("mode").textContent = word ? `${mode}, ${word}` : mode;
  $("mode").title = S.run.run_id ? `run ${S.run.run_id}` : "no run_started seen by this dashboard yet";
  const tag = $("camtag");
  tag.textContent = isReplay() ? "REPLAY" : src === "real" ? "LIVE" : src ? src.toUpperCase() : S.run.run_id ? "MODE ?" : "NO RUN";
  tag.className = "camtag" + (!isReplay() && src === "real" ? " live" : "");
}

// Live device activity (top bar): busy share and temperature per device. System counters where readable;
// otherwise the share of the last few seconds our own inference ran there, labelled "ours".
function renderDevices() {
  const d = S.devices || {};
  const gpuName = "iGPU";
  const row = (name, e) => {
    if (!e) return `<span class="d">${name}</span><span class="nm span2">${NM}</span>`;
    const busy = e.busy != null ? `${Math.round(e.busy * 100)}%` : null;
    const tip = [e.busy_src === "system" ? `busy: system counter${e.busy_how ? ` (${e.busy_how})` : ""}` : e.busy_src === "ours"
      ? `busy: our inference only (${e.busy_why || "no readable counter"})` : `busy: ${e.busy_why || "first sample pending"}`,
      e.temp_c != null ? `temperature: ${e.temp_label || "hwmon sensor"}${e.temp_max_60s != null && Math.round(e.temp_max_60s) > Math.round(e.temp_c) ? `, max ${Math.round(e.temp_max_60s)}°C in 60 s` : ""}` : `temperature: ${e.temp_why || "no sensor"}`].join(" · ");
    if (busy == null && e.temp_c == null) {
      return `<span class="d" title="${esc(tip)}">${name}</span><span class="nm span2" title="${esc(tip)}">${e.busy_src === "pending" ? "…" : NM}</span>`;
    }
    const b = busy == null ? `<span class="nm">busy ${NM}</span>` : e.busy_src === "ours" ? `${busy} <span class="src">ours</span>` : busy;
    const t = e.temp_c != null ? `${Math.round(e.temp_c)}°C${e.temp_src && e.temp_src !== "sensor" ? ' <span class="src">CPU pkg, shared</span>' : ""}` : `<span class="nm">temp ${NM}</span>`;
    return `<span class="d" title="${esc(tip)}">${name}</span><span title="${esc(tip)}">${b}</span><span title="${esc(tip)}">${t}</span>`;
  };
  $("devs").innerHTML = row("CPU", d.CPU) + row(gpuName, d.GPU) + row("NPU", d.NPU);
}

// Package energy per brick, net of the idle baseline (RAPL). "not measured" with the reason otherwise.
function energyKpi(e, any, kpi) {
  if (e.median_gross_j != null) {          // total always; net only when above the idle noise, never negative
    const net = e.median_net_j != null ? `net ${e.median_net_j.toFixed(0)} J` : e.net_below_noise ? "net below idle noise" : "net not measured";
    return kpi("Energy / brick", `${e.median_gross_j.toFixed(0)} J`,
      `total · ${net} · idle ${e.baseline_w != null ? e.baseline_w.toFixed(1) + " W" : "?"}`);
  }
  const why = e.why || "";
  const short = /root only/.test(why) ? "RAPL is root-only" : /simulated time/.test(why) ? "simulated time"
    : /no RAPL/.test(why) ? "no RAPL counter" : /no run loaded/.test(why) ? "no run loaded" : why ? "see tooltip" : any ? "not reported" : "per brick, net";
  const html = kpi("Energy / brick", any || why ? NM : "—", short);
  return why ? html.replace('<div class="kpi">', `<div class="kpi" title="${esc(why)}">`) : html;
}

function renderKpis() {
  const k = S.kpis || {};
  const mock = isMock() ? "mock · " : "";
  const kpi = (l, v, n, col) => {
    const nm = v === NM;
    return `<div class="kpi"><span class="l">${l}</span><span class="v${nm ? " nm" : ""}" style="${nm ? "" : `color:${col || C.ink}`}">${esc(v)}</span><span class="n">${esc(n)}</span></div>`;
  };
  const any = (k.sorted || 0) > 0;
  const ci = (r) => `${mock}95% CI ${Math.round(r.lo * 100)}–${Math.round(r.hi * 100)}%`;
  const cards = [
    kpi("Sorted", String(k.sorted ?? 0), "bricks this run"),
    k.correct ? kpi("Correct", `${k.correct.k}/${k.correct.n}`, ci(k.correct)) : kpi("Correct", any ? NM : "—", any ? "needs ground truth" : "no bricks yet"),
    k.caught ? kpi("Defects caught", `${k.caught.k}/${k.caught.n}`, `${k.second_look_catches || 0} only on a 2nd look`, C.orange)
      : kpi("Defects caught", any ? NM : "—", any ? "needs ground truth" : "no bricks yet"),
    k.escaped != null ? kpi("Escaped", String(k.escaped), "bad sorted as good", k.escaped ? C.orange : C.blue)
      : kpi("Escaped", any ? NM : "—", "bad sorted as good"),
    k.false_rejects ? kpi("False rejects", String(k.false_rejects.k), "good rejected")
      : kpi("False rejects", any ? NM : "—", "good rejected"),
    kpi("Median cycle", k.cycle && k.cycle.median != null ? `${k.cycle.median.toFixed(1)} s` : "—",
      k.cycle && k.cycle.p95 != null && k.sorted > 1 ? `p95 ${k.cycle.p95.toFixed(1)} s` : "per brick"),
    energyKpi(k.energy || {}, any, kpi),
  ];
  $("kpis").innerHTML = cards.join("");
}

// ------------------------------------------------------------------ current brick model
const STAGE_LABEL = { look_top: "top look", look_side: "side look", pick: "pick and present", grasp_check: "grasp check",
  relook: "re-look wiggle", regrasp: "re-grasp", home: "home" };
function stageLabel(name) {
  if (STAGE_LABEL[name]) return STAGE_LABEL[name];
  if (name === "rotate") return dec().roll_deg != null ? `roll ${Math.round(dec().roll_deg)}°` : "roll";
  if (name === "place") { const r = curRow(); return r ? `place in ${r.verdict === "DEFECTIVE" ? "defect" : r.verdict === "REVIEW" ? "review" : "good"} bowl` : "place"; }
  if (name && name.startsWith("look_")) return `${name.slice(5)} look`;
  return name || "";
}

function nowSec() {
  const st = S.current.stages || [];
  const sum = st.reduce((a, [, d]) => a + (d || 0), 0);
  const row = curRow();
  if (row) return row.cycle_s != null ? Math.max(sum, row.cycle_s) : sum;
  if (S.current.stage && T.activeSince != null) return sum + (performance.now() - T.activeSince) / 1000;
  return sum;
}

function buildSegs() {
  const looks = (S.current.looks || []).slice(), D = dec();
  const segs = [], lookEnd = {};
  let t = 0;
  const attachLook = (seg, view) => {
    const i = looks.findIndex((l) => l.view === view);
    if (i < 0) return;
    const lk = looks.splice(i, 1)[0];
    seg.look = { ...lk, cls: lk.present ? classify(lk.score, D) : null };
    lookEnd[lk.index] = seg.end;
  };
  for (const [name, dur] of S.current.stages || []) {
    const seg = { name, label: stageLabel(name), start: t, end: t + (dur || 0) };
    if (name.startsWith("look_")) attachLook(seg, name.slice(5));
    if (name === "grasp_check") {
      if (looks[0] && looks[0].view === "grasp") { lookEnd[looks[0].index] = seg.end; looks.shift(); seg.grasp = "empty"; } else seg.grasp = "ok";
    }
    segs.push(seg); t = seg.end;
  }
  const now = nowSec();
  if (S.current.stage && !curRow()) {
    const seg = { name: S.current.stage, label: stageLabel(S.current.stage), start: t, end: Math.max(t, now), active: true };
    if (seg.name.startsWith("look_")) seg.look = { view: seg.name.slice(5) };
    segs.push(seg);
  }
  const NEXT_VERDICT = { relook: "RELOOK", rotate: "ROTATE", regrasp: "REGRASP" };
  const seen = new Set(V.list.map((v) => v.lookIndex));
  const inferred = [];
  segs.forEach((g, i) => {
    const idx = g.look && g.look.index != null ? g.look.index : null;
    if (idx == null || seen.has(idx)) return;
    const nx = segs[i + 1];
    if (nx && NEXT_VERDICT[nx.name]) inferred.push({ verdict: NEXT_VERDICT[nx.name], final: false, lookIndex: idx });
  });
  const decides = V.list.concat(inferred).map((v) => ({ ...v, t: lookEnd[v.lookIndex] != null ? lookEnd[v.lookIndex] : now }));
  return { segs, decides, now };
}

// Per-face readings, computed like core/decision.py face_scores(): the median of each face's present
// scores. A re-grasp (empty grasp, or a held look that finds no brick) drops the held looks before it,
// as the state machine does; the top look (studs, before the pick) is kept.
function facesModel() {
  const looks = S.current.looks || [];
  let faces = {};
  for (const lk of looks) {
    if (lk.view === "grasp" || (!lk.present && lk.face !== "studs")) {
      faces = faces.studs ? { studs: faces.studs } : {};
      continue;
    }
    if (!lk.face || !lk.present || lk.score == null) continue;
    (faces[lk.face] = faces[lk.face] || { readings: [] }).readings.push(lk.score);
  }
  for (const f of Object.values(faces)) f.median = median(f.readings);
  for (const lk of looks) {                             // latest image of each face, and looks without a score
    if (!lk.face) continue;
    const f = (faces[lk.face] = faces[lk.face] || { readings: [], median: null });
    if (lk.heatmap_path || lk.crop_path) f.image = lk.heatmap_path || lk.crop_path;
    f.present = lk.present;
  }
  return faces;
}

// ------------------------------------------------------------------ panels
function renderCamera() {
  const D = dec();
  const metas = S.frames || {};
  const view = frameView || latestView();
  const meta = view ? metas[view] : null;
  const looks = S.current.looks || [];
  let lk = meta ? looks.find((l) => l.index === meta.index && l.view === view) : null;
  if (!lk && !meta) lk = [...looks].reverse().find((l) => l.view !== "grasp") || null;
  const v = view || (lk && lk.view);
  const index = meta ? meta.index : lk && lk.index;
  $("camnote").textContent = v ? `${cameraOf(v)} · look ${index ?? "—"}${D.max_looks ? ` of ${D.max_looks}` : ""}` : "no look yet";
  const face = (meta && meta.face) || (lk && lk.face);
  const present = meta ? meta.present : lk && lk.present;
  const score = meta && meta.score != null ? meta.score : lk && lk.score;
  const cls = present ? classify(score, D) : null;
  if (!v) {
    $("camtitle").textContent = S.current.brick ? "Waiting for the first look" : "Waiting for a brick";
    $("camtitle").style.color = C.ink;
  } else {
    const what = present === false ? "no brick in view" : cls === "defect" ? "defect region found" : cls === "unsure" ? "too close to call" : cls === "clean" ? "clean" : "no score";
    $("camtitle").textContent = `${cap(face || v + " view")}${face ? " face" : ""} · ${what}`;
    $("camtitle").style.color = C.ink;
  }
  const model = v && (S.run.models || {})[v];
  const mockInsp = inspectMode() === "mock";
  $("camline1").textContent = !v ? "—" : mockInsp ? "mock inspector: simulated scores, no camera"
    : model ? `${String(model.model || "model").split("/").pop()} · ${model.precision || "precision not reported"}` : "model not reported (run joined late)";
  const lat = lk && lk.latency_ms != null ? `${lk.latency_ms.toFixed(0)} ms` : `time ${NM}`;
  const pres = present === false ? "no brick" : "brick present";
  $("camline2").textContent = !v ? "—" : model ? `${pres} · ${mockInsp ? "mock" : "PatchCore"} on ${mockInsp ? "CPU" : devOf(model.device)} · ${lat}`
    : `${pres} · ${lat} · device not reported`;
  $("camscore").textContent = present ? f2(score) : "—";
  $("camscore").style.color = cls ? clsColor(cls) : C.dim;
  $("heattag").hidden = !(meta && meta.mock === false && $("camimg").hidden === false);
}

function latestView() {
  const metas = S.frames || {};
  return Object.keys(metas).sort((a, b) => (metas[b].t || 0) - (metas[a].t || 0))[0] || null;
}

function showPlaceholder(title, sub) {
  $("camimg").hidden = true;
  $("camph").hidden = false;
  $("camph").innerHTML = `<span class="big">${esc(title)}</span><span>${esc(sub)}</span>`;
  $("heattag").hidden = true;
}
$("camimg").onload = () => { $("camimg").hidden = false; $("camph").hidden = true; renderCamera(); };
$("camimg").onerror = () => showPlaceholder("No image for this look", "The frame is no longer held by the dashboard.");
function refreshFrame(view) {
  if (view) frameView = view;
  const v = frameView || latestView();
  if (!v) { showPlaceholder("No frame yet", S.current.brick ? "The image of each look appears here." : "Press Start: the image of each look appears here."); return; }
  $("camimg").src = `/frame/${v}.jpg?t=${Date.now()}`;
}

// "side camera", or "side camera, bottom look" when a view shares another view's camera.
function cameraOf(v) {
  const src = (S.run.view_sources || {})[v];
  const first = src ? Object.keys(S.run.view_sources).find((k) => S.run.view_sources[k] === src) : v;
  return first && first !== v ? `${first} camera, ${v} look` : `${v} camera`;
}

// Faces the run's enabled views inspect (jaw faces never: the jaws cover them).
function seenFaces() {
  const vf = S.run.view_faces;
  if (!vf || !Object.keys(vf).length) return DEFAULT_SEEN;
  const all = new Set(Object.values(vf).flat());
  // a look skipped for this brick (e.g. top look of a brick in a container) does not count
  const skipped = new Set((S.current.looks || []).filter((l) => l.skipped).map((l) => l.face));
  return ["studs", "front", "back", "bottom"].filter((f) => all.has(f) && !skipped.has(f));
}
const BLIND = { jawL: "gripped", jawR: "gripped", bottom: "bottom", studs: "studs", front: "front", back: "back" };
function renderFaceFoot(seen) {
  $("facefrac").innerHTML = `${seen.length}<span>/6</span>`;
  const blind = ["jawL", "jawR", "studs", "front", "back", "bottom"].filter((f) => !seen.includes(f));
  const nGrip = blind.filter((f) => f.startsWith("jaw")).length;
  const rest = blind.filter((f) => !f.startsWith("jaw"));
  const parts = (nGrip ? [nGrip === 2 ? "the two gripped sides" : "a gripped side"] : []).concat(rest.map((f) => `the ${BLIND[f]}`));
  const list = parts.length > 1 ? parts.slice(0, -1).join(", ") + " and " + parts[parts.length - 1] : parts[0];
  const skip = (S.current.looks || []).find((l) => l.skipped);
  $("ffhead").textContent = skip ? `faces inspected on brick ${S.current.brick}` : "faces inspected on every brick";
  $("ffsub").textContent = (skip ? `${skip.view} look skipped: ${skip.skipped}. ` : "")
    + (list ? `Blind: ${list}. A defect only there escapes.` : "Every face is inspected.");
}

function renderBrick() {
  const D = dec();
  const faces = facesModel();
  const seen = seenFaces();
  renderFaces($("net"), faces, D, D.roll_deg, seen);
  renderFaceFoot(seen);
  const { segs, decides, now } = buildSegs();
  const row = curRow();
  const looks = S.current.looks || [];
  const first = looks.find((l) => l.present && l.face && l.face !== "studs");
  renderDecision({ brick: S.current.brick, verdict: S.current.verdict, faces, dec: D, row,
    bricks: S.bricks.filter((b) => b.brick !== S.current.brick), rolled: segs.some((g) => g.name === "rotate"),
    rollDeg: D.roll_deg, oneLookFace: first && first.face,
    totalEarlier: Math.max(0, (S.kpis.sorted || 0) - (row && !["ABORTED", "LOST"].includes(row.verdict) ? 1 : 0)) });
  const devices = {};
  const mockInsp = inspectMode() === "mock";
  for (const [v, mdl] of Object.entries(S.run.models || {})) devices[v] = mockInsp ? "CPU" : devOf(mdl && mdl.device);
  for (const lk of looks) if (lk.view !== "grasp" && !devices[lk.view]) devices[lk.view] = "CPU";
  const gpuRow = (bench.rows || []).find((r) => r.device === "GPU" && r.device_name);
  $("tltitle").textContent = S.current.brick ? `Cycle timeline · brick ${S.current.brick}` : "Cycle timeline";
  renderTimeline($("timeline"), {
    brick: S.current.brick, segs, decides, now, done: !!row,
    span: (S.kpis.cycle && S.kpis.cycle.median) || 0, devices,
    pick: S.run.pick, policyDevice: bench.policy_device ? devOf(bench.policy_device) : null,
    gpuTitle: gpuRow && !/intel/i.test(gpuRow.device_name) ? "GPU" : "iGPU",
    inspectName: mockInsp ? "mock inspector" : "PatchCore",
    samples: TS.brick === S.current.brick ? TS.list : [], telemetry: telemetryKind,
  });
}

function renderTwinPanel(fr) {
  renderTwin($("twin"), fr);
  const now = performance.now();
  twinTimes = twinTimes.filter((t) => now - t < 5000);
  const hz = twinTimes.length > 1 ? (twinTimes.length - 1) / ((twinTimes[twinTimes.length - 1] - twinTimes[0]) / 1000) : null;
  const rate = hz && Number.isFinite(hz) ? ` · ${hz < 10 ? hz.toFixed(1) : Math.round(hz)} Hz` : "";
  if (!fr || !fr.points) $("twinnote").textContent = fr && fr.error ? "twin error" : "no telemetry yet";
  else {
    const temps = (fr.temperature || []).filter((t) => t != null);
    const hot = temps.length ? ` · hottest ${Math.max(...temps).toFixed(0)} °C` : "";
    $("twinnote").textContent = (isReplay() ? "replayed telemetry" : fr.source === "mock" ? "mock poses, no servo bus" : "live from the servo bus") + rate + hot;
  }
  const noEffort = fr && fr.points && !(fr.effort && fr.effort.some((e) => e != null));
  $("twintext").textContent = "Measured effort is servo load as a share of stall. The physics estimate is the gravity load of the MuJoCo model at this pose."
    + (noEffort ? " This arm reports no load: measured effort not measured." : "");
}

function renderAlerts() {
  $("alerts").innerHTML = (S.alerts || []).slice(0, 8).map((a) => `<li class="${esc(a.level)}">${new Date(a.t * 1000).toLocaleTimeString()} · ${esc(a.message)}</li>`).join("")
    || `<li class="empty">No alerts.</li>`;
}

function renderAll() {
  renderMode(); renderKpis(); renderDevices(); setOperator(S.operator || {}); renderBrick(); renderCamera();
  renderTwinPanel(S.twin); renderAlerts();
  if (Object.keys(S.frames || {}).length) refreshFrame(); else showPlaceholder("No frame yet", S.current.brick ? "The image of each look appears here." : "Press Start: the image of each look appears here.");
}

// ------------------------------------------------------------------ live updates
function newBrick(brick) {
  S.current = { brick, stage: null, stages: [], looks: [], verdict: null };
  T = { brick, activeSince: null, done: false };
  V = { brick, list: [] };
  TS = { brick, list: [] };
}

function adoptSnapshot(state) {
  const prevBrick = S.current && S.current.brick;
  const known = S.operator && S.operator.state && S.operator.state !== "unknown" ? S.operator : null;
  S = { ...S, ...state };
  // the server only learns the operator state from changes; keep what the status query told us
  if (known && (!S.operator || !S.operator.state || S.operator.state === "unknown")) S.operator = known;
  S.current = S.current || {};
  if (S.current.brick !== prevBrick) {
    T = { brick: S.current.brick, activeSince: S.current.stage ? performance.now() : null, done: false };
    V = { brick: S.current.brick, list: [] };
    TS = { brick: S.current.brick, list: [] };
  }
  if (S.current.verdict && !V.list.length) {
    const looks = S.current.looks || [];
    V.list.push({ ...S.current.verdict, lookIndex: looks.length ? looks[looks.length - 1].index : null });
  }
  if (S.twin && S.twin.points) telemetryKind = S.twin.source === "mock" ? "mock" : "real";
}

function outOfSync(sync) {
  return (sync.run_id ?? null) !== ((S.run || {}).run_id ?? null) || sync.bricks !== (S.bricks || []).length;  // no loop health here
}
let resyncing = false;
function resync() {
  if (resyncing) return;
  resyncing = true;
  fetch("/api/state").then((r) => r.json()).then((st) => { adoptSnapshot(st); renderAll(); })
    .catch(() => {}).finally(() => setTimeout(() => { resyncing = false; }, 2000));
}

function handle(msg) {
  switch (msg.type) {
    case "snapshot": case "run":
      adoptSnapshot(msg.state); renderAll(); loadBench();
      statusAsked = false; askStatus();
      break;
    case "operator": setOperator(msg.operator); break;
    case "stage":
      if (msg.brick !== S.current.brick) newBrick(msg.brick);
      S.current.stage = msg.stage; S.current.stages = msg.stages; T.activeSince = performance.now();
      setOperator(S.operator); renderBrick(); break;
    case "look":
      if (msg.brick != null && msg.brick !== S.current.brick) newBrick(msg.brick);   // a skipped look precedes any stage
      if (msg.brick === S.current.brick) { S.current.looks.push(msg.look); renderBrick(); renderCamera(); }
      break;
    case "verdict":
      if (msg.brick === S.current.brick) {
        S.current.verdict = msg.verdict;
        const looks = S.current.looks;
        V.list.push({ ...msg.verdict, lookIndex: looks.length ? looks[looks.length - 1].index : null });
        renderBrick();
      }
      if (msg.verdict.final && msg.verdict.verdict === "DEFECTIVE") beep();
      break;
    case "devices":
      S.devices = msg.devices; renderDevices();
      if (msg.sync && outOfSync(msg.sync)) resync();      // a brick or loop-health message was lost: reload
      break;
    case "brick":
      if (msg.row.brick === S.current.brick && S.current.stage) {   // the last stage (home) ends with the brick
        const sum = (S.current.stages || []).reduce((a, [, d]) => a + (d || 0), 0);
        S.current.stages = [...S.current.stages, [S.current.stage, Math.max(0, (msg.row.cycle_s || sum) - sum)]];
        S.current.stage = null;
      }
      if (!S.bricks.some((b) => b.brick === msg.row.brick)) { S.bricks.unshift(msg.row); S.bricks = S.bricks.slice(0, 200); }
      S.kpis = msg.kpis;
      renderKpis(); renderBrick(); break;
    case "twin": {
      S.twin = msg.twin;
      const fr = msg.twin;
      if (fr && fr.points) {
        twinTimes.push(performance.now());
        telemetryKind = fr.source === "mock" ? "mock" : "real";
        if (S.current.brick && !curRow() && TS.brick === S.current.brick) {
          TS.list.push({ t: nowSec(), eff: fr.effort ? fr.effort.map((e) => (e == null ? null : Math.abs(e) / 1000)) : null, est: fr.gravity_share_est || null });
          if (TS.list.length > 4000) TS.list.shift();
        }
      }
      renderTwinPanel(fr); break;
    }
    case "frame":
      S.frames = S.frames || {}; S.frames[msg.view] = msg.meta;
      refreshFrame(msg.view); renderCamera(); break;
    case "alert":
      (S.alerts = S.alerts || []).unshift(msg.alert); renderAlerts(); setOperator(S.operator || {});
      if (msg.alert.level === "error" || msg.alert.level === "warning") toast(msg.alert.message, msg.alert.level);
      break;
    case "multi": msg.messages.forEach(handle); break;
  }
}

async function loadBench() {
  try { bench = await (await fetch("/api/bench")).json(); renderBrick(); } catch (e) { /* timeline falls back to "iGPU" */ }
}

function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onopen = () => { wsUp = true; };
  ws.onmessage = (m) => handle(JSON.parse(m.data));
  ws.onclose = () => { wsUp = false; statusAsked = false; setOperator(S.operator || {}); setTimeout(connect, 1000); };
}

// the "now" line moves while a stage runs
setInterval(() => { if (S.current.stage && !curRow() && T.activeSince != null) renderBrick(); }, 250);
wsUp = true;                       // until the first connection attempt fails, the idle text is shown
setOperator({ state: "unknown", message: "" });
renderAll();
wsUp = false;
connect();
