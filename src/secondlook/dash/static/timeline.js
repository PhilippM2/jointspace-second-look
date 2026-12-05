// "Cycle timeline": the current brick on one time axis. Stage bars come from stage_started/finished
// durations, chip lanes from each look's view -> device (run_started models) and latency, decide() marks
// from the verdict events, effort traces from telemetry. Anything without data says "not measured".
import { C, esc, f2, svgText, wMono, wSans, clsColor, verdictColor } from "./ui.js";

const LX = 210, RX = 1343, H = 292;
const Y = { stage: 30, cpu: 82, gpu: 124, npu: 166, lift: 206, grip: 252 };
const DECIDE_TEXT = { RELOOK: "look again", ROTATE: "next face", REGRASP: "re-grasp" };

function niceSpan(t) {
  for (const s of [10, 12, 16, 20, 24, 30, 40, 50, 60, 80, 100, 120, 180, 240, 300, 600]) if (t <= s) return s;
  return Math.ceil(t / 300) * 300;
}

// Place labels left to right, dropping any that would overlap the previous one or run past the right edge.
function noOverlap(labels) {
  const out = []; let right = -Infinity;
  for (const l of labels.sort((a, b) => a.x0 - b.x0)) {
    const lim = Math.min(RX + 18, l.max ?? Infinity);
    if (l.x0 >= right + 6 && l.x0 + l.w <= lim) { out.push(l); right = l.x0 + l.w; }
    else if (l.short && l.x0 >= right + 6 && l.x0 + l.shortW <= lim) {
      out.push({ ...l, text: l.short, w: l.shortW }); right = l.x0 + l.shortW;
    }
  }
  return out;
}

function laneHead(y, title, sub, tip = "") {
  const t = svgText(0, y + 7, title, { size: 14, weight: 700, fill: C.ink }) + svgText(0, y + 23, sub, { size: 12 });
  return tip ? `<g><title>${esc(tip)}</title>${t}</g>` : t;
}

function trace(samples, idx, key, x, yBase, h) {
  const pts = samples.filter((s) => s[key] && s[key][idx] != null)
    .map((s) => `${x(s.t).toFixed(1)},${(yBase - Math.min(1, Math.abs(s[key][idx])) * h).toFixed(1)}`);
  return pts.length > 1 ? pts.join(" ") : null;
}

// m: {brick, segs, decides, now, done, span, devices{view:dev}, models, pick, policyDevice, gpuTitle,
//     samples[{t, eff[], est[]}], telemetry: "none"|"mock"|"real"}
export function renderTimeline(el, m) {
  const span = niceSpan(Math.max(m.span || 0, m.now || 0, 10));
  const x = (t) => LX + (Math.max(0, t) / span) * (RX - LX);
  const step = span <= 24 ? 2 : span <= 60 ? 5 : span <= 120 ? 10 : 30;
  let s = "";
  for (let t = 0; t <= span + 1e-6; t += step) {
    s += `<line x1="${x(t).toFixed(1)}" y1="18" x2="${x(t).toFixed(1)}" y2="284" stroke="${C.grid}" stroke-width="1"/>`
      + svgText(x(t).toFixed(1), 13, `${t} s`, { anchor: "middle", mono: true });
  }
  // ---- stage lane
  s += svgText(0, Y.stage + 20, "Stage", { size: 14, weight: 700, fill: C.ink });
  const stageLabels = [];
  for (const g of m.segs) {
    const x0 = x(g.start) + 1, w = Math.max(3, x(g.end) - x(g.start) - 2);
    if (g.look) {
      const col = g.look.present === false ? C.dim : g.look.cls ? clsColor(g.look.cls) : C.dim;
      s += g.active ? `<rect x="${x0}" y="${Y.stage}" width="${w}" height="30" rx="4" fill="none" stroke="${C.ink2}" stroke-width="1.5" stroke-dasharray="5 4"/>`
        : `<rect x="${x0}" y="${Y.stage}" width="${w}" height="30" rx="4" fill="${col}"><title>${g.label}</title></rect>`;
    } else if (g.active) {
      s += `<rect x="${x0}" y="${Y.stage}" width="${w}" height="30" rx="4" fill="none" stroke="#3A4553" stroke-width="1.5" stroke-dasharray="5 4"/>`;
    } else {
      s += `<rect x="${x0}" y="${Y.stage}" width="${w}" height="30" rx="4" fill="${C.bar}"><title>${g.label} · ${(g.end - g.start).toFixed(2)} s</title></rect>`;
    }
    if (!g.look) {
      const tw = wSans(g.label, 13);
      if (tw + 12 <= w) stageLabels.push(svgText((x0 + w / 2).toFixed(1), Y.stage + 20, g.label, { anchor: "middle", size: 13, weight: g.active ? 400 : 600, fill: g.active ? C.ink2 : C.ink }));
    }
  }
  s += stageLabels.join("");

  // ---- chip lanes: CPU (control loop, decide, looks on CPU), iGPU, NPU
  const looksOn = { CPU: [], GPU: [], NPU: [] };
  for (const g of m.segs) if (g.look && !g.active) (looksOn[m.devices[g.look.view] || "CPU"] || looksOn.CPU).push(g);
  const lanes = [
    ["CPU", Y.cpu, "CPU"], ["GPU", Y.gpu, m.gpuTitle || "iGPU"], ["NPU", Y.npu, "NPU"],
  ];
  const nowX = x(m.now || 0);
  for (const [dev, y, title] of lanes) {
    const views = Object.entries(m.devices).filter(([, d]) => d === dev).map(([v]) => v);
    const policyHere = m.pick === "policy" && m.policyDevice === dev;
    const parts = [];
    if (dev === "CPU") parts.push(views.length ? "decide()" : "control loop, decide()");
    const insp = m.inspectName || "PatchCore";
    if (views.length) parts.push(`${insp} ${views.join("+")}`);
    if (policyHere) parts.push("ACT policy");
    let cap = parts.join(", ") || "idle this run";
    if (wSans(cap, 12) > LX - 24 && views.length) {            // too long for the lane head: count the views
      parts[parts.findIndex((p) => p.startsWith(insp))] = `${insp}, ${views.length} views`;
      cap = parts.join(", ");
      if (wSans(cap, 12) > LX - 24) cap = parts.join(", ").replace(`${insp}, `, "");
    }
    s += laneHead(y, title, cap, views.length ? `${insp}: ${views.join(", ")}` : "");
    s += `<rect x="${LX}" y="${y}" width="${Math.max(0, nowX - LX).toFixed(1)}" height="20" rx="3" fill="${C.track}"/>`;
    if (dev === "CPU") s += `<rect x="${LX}" y="${y + 9}" width="${Math.max(0, nowX - LX).toFixed(1)}" height="2" fill="#3A4553"/>`;
    const labels = [];
    if (policyHere) {
      for (const g of m.segs.filter((q) => q.name === "pick" || q.name === "regrasp")) {
        const x0 = x(g.start), w = Math.max(2, x(g.end) - x0);
        s += `<rect x="${x0.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="20" rx="3" fill="#3A4553"><title>ACT policy during ${g.label}</title></rect>`;
        const t = "ACT policy · inference count not measured";
        if (wMono(t, 12) + 12 < w) s += svgText((x0 + w / 2).toFixed(1), y + 15, t, { anchor: "middle", mono: true, fill: C.ink });
        else labels.push({ x0: x0 + w + 6, w: wMono("ACT policy", 12), text: "ACT policy", fill: C.ink2, y: y + 15 });
      }
    }
    looksOn[dev].forEach((g, k) => {
      const lk = g.look, x0 = x(g.start), w = Math.max(10, x(g.end) - x0);
      const next = looksOn[dev][k + 1], max = next ? x(next.start) - 8 : undefined;
      const col = lk.present === false ? C.dim : clsColor(lk.cls);
      s += `<rect x="${x0.toFixed(1)}" y="${y - 4}" width="${w.toFixed(1)}" height="28" rx="3" fill="${col}"><title>look ${lk.index} · ${lk.view} ${lk.face || ""} · ${f2(lk.score)} · ${lk.latency_ms != null ? lk.latency_ms.toFixed(0) + " ms" : ""}</title></rect>`;
      const name = lk.present === false ? "no brick" : `${lk.face || lk.view} ${f2(lk.score)}`;
      const full = lk.latency_ms != null ? `${name} · ${lk.latency_ms.toFixed(0)} ms` : name;
      labels.push({ x0: x0 + w + 6, w: wMono(full, 12), text: full, short: name, shortW: wMono(name, 12), fill: col, y: y + 15, bold: lk.cls === "defect", max });
    });
    for (const l of noOverlap(labels)) s += svgText(l.x0.toFixed(1), l.y, l.text, { mono: true, fill: l.fill, weight: l.bold ? 700 : null });
    if (dev === "CPU") {
      const dl = [];
      for (const d of m.decides) {
        const dx = x(d.t);
        s += `<path d="M${dx.toFixed(1)} ${y - 1} l8 11 l-8 11 l-8 -11 z" fill="${C.ink}" stroke="${C.panel}" stroke-width="1.5"><title>decide(): ${d.verdict}</title></path>`;
        const text = d.final ? d.verdict : DECIDE_TEXT[d.verdict] || d.verdict.toLowerCase();
        dl.push({ x0: dx - 4, w: wMono(text, 12), text, fill: d.final ? verdictColor(d.verdict) : C.ink2, bold: d.final });
      }
      for (const l of noOverlap(dl)) s += svgText(l.x0.toFixed(1), y + 35, l.text, { mono: true, fill: l.fill, weight: l.bold ? 700 : null });
    }
  }

  // ---- effort lanes (servo load share of stall; physics estimate from the MuJoCo model)
  const effortLane = (y, title, idx, withEst) => {
    const base = y + 34, h = 30;
    const last = [...m.samples].reverse().find((q) => q.eff && q.eff[idx] != null);
    const lastEst = [...m.samples].reverse().find((q) => q.est && q.est[idx] != null);
    const caption = last ? (withEst ? "effort vs physics estimate" : "effort, grasp check")
      : m.telemetry === "none" ? "no telemetry: not measured"
      : withEst ? `effort not measured${lastEst ? `, est ${Math.round(lastEst.est[idx] * 100)}%` : ""}` : "effort not measured";
    let o = laneHead(y + 8, title, caption);
    o += `<line x1="${LX}" y1="${base}" x2="${RX}" y2="${base}" stroke="${C.line}" stroke-width="1"/>`;
    const est = withEst ? trace(m.samples, idx, "est", x, base, h) : null;
    const eff = trace(m.samples, idx, "eff", x, base, h);
    if (est) o += `<polyline points="${est}" fill="none" stroke="${C.ink2}" stroke-width="1.6" stroke-linejoin="round" stroke-dasharray="4 4"/>`;
    if (eff) o += `<polyline points="${eff}" fill="none" stroke="${C.ink}" stroke-width="2.2" stroke-linejoin="round"/>`;
    if (last) o += svgText(Math.min(nowX + 10, RX - 40).toFixed(1), base - 14, `${Math.round(Math.abs(last.eff[idx]) * 100)}%`, { mono: true, weight: 700, fill: C.ink });
    return o;
  };
  if (m.brick) {
    s += effortLane(Y.lift, "Shoulder lift", 1, true);
    s += effortLane(Y.grip, "Gripper", 5, false);
  } else {
    s += laneHead(Y.lift + 8, "Shoulder lift", "effort vs physics estimate") + laneHead(Y.grip, "Gripper", "effort, grasp check");
  }
  let right = -Infinity;
  for (const g of m.segs.filter((q) => q.name === "grasp_check" && !q.active && q.grasp)) {
    const gx = x(g.end), ok = g.grasp === "ok", gy = Y.grip + 20;
    s += `<circle cx="${gx.toFixed(1)}" cy="${gy}" r="4.5" fill="${ok ? C.blue : C.grey}"><title>grasp check: ${ok ? "brick in hand" : "empty"}</title></circle>`;
    const t = ok ? "grasp confirmed · brick in hand" : "empty grasp · pick again";
    if (gx + 10 > right + 8 && (!ok || right === -Infinity)) {
      s += svgText((gx + 10).toFixed(1), gy - 6, t, { mono: true, fill: ok ? C.blue : C.grey });
      right = gx + 10 + wMono(t, 12);
    }
  }

  // ---- now line
  if (m.brick) {
    const tag = m.done ? `cycle ${m.now.toFixed(1)} s` : `now ${m.now.toFixed(1)} s`;
    const tw = wMono(tag, 12) + 14, tx = Math.min(Math.max(nowX, LX + tw / 2), RX + 18 - tw / 2);
    s += `<line x1="${nowX.toFixed(1)}" y1="18" x2="${nowX.toFixed(1)}" y2="${H - 4}" stroke="${C.ink}" stroke-width="2"/>`
      + `<rect x="${(tx - tw / 2).toFixed(1)}" y="270" width="${tw.toFixed(1)}" height="20" rx="4" fill="${C.ink}"/>`
      + svgText(tx.toFixed(1), 284, tag, { anchor: "middle", mono: true, weight: 700, fill: C.bg });
  } else {
    s += svgText((LX + RX) / 2, 150, "No brick yet. Press Start: each brick's stages appear here on one time axis.", { anchor: "middle", size: 14, fill: C.ink2 });
  }
  el.innerHTML = `<svg viewBox="0 0 1364 ${H}" width="1364" height="${H}" style="display:block" role="img" aria-label="Timeline of the current brick: stages, when CPU, GPU and NPU worked, arm effort, and the current time.">${s}</svg>`;
}
