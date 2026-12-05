// Arm twin: side view of the SO-101 drawn through the link positions the server computes with forward
// kinematics of the vendored MuJoCo model (twin/feed.py), so the pose is exact. Each motor has a ring:
// the white arc is the measured effort (servo load, share of stall) when the arm reports it, the grey
// tick the gravity-load ESTIMATE of the model at this pose.
import { C, svgText } from "./ui.js";

const W = 410, Hh = 206, BX = 110, GY = 192, K = 520;      // base x, ground y (px), px per metre
const JOINTS = [                                            // point index (feed.py body order), ring radius, label offset
  { name: "pan", p: 1, r: 11, dx: -24, dy: 22, anchor: "end" },
  { name: "shoulder lift", p: 2, r: 15, dx: 24, dy: 5, anchor: "start" },
  { name: "elbow", p: 3, r: 13, dx: 0, dy: -24, anchor: "middle" },
  { name: "wrist", p: 4, r: 11, dx: -6, dy: 32, anchor: "middle" },
  { name: "roll", p: 5, r: 9, dx: 10, dy: -22, anchor: "middle" },
  { name: "grip", p: 6, r: 9, dx: 26, dy: 32, anchor: "middle" },
];

function project(points) {
  const b = points[0], tip = points[points.length - 1];
  let ux = tip[0] - b[0], uy = tip[1] - b[1], n = Math.hypot(ux, uy);
  if (n < 0.02) { ux = points[3][0] - b[0]; uy = points[3][1] - b[1]; n = Math.hypot(ux, uy) || 1; }
  ux /= n; uy /= n;
  return points.map((p) => [BX + ((p[0] - b[0]) * ux + (p[1] - b[1]) * uy) * K, GY - (p[2] - b[2]) * K]);
}

function ring(cx, cy, r, eff, est) {
  const circ = 2 * Math.PI * r, X = cx.toFixed(1), Y = cy.toFixed(1);
  let o = `<circle cx="${X}" cy="${Y}" r="${r}" fill="${C.panel}" stroke="#2A3340" stroke-width="5"/>`;
  if (eff != null) {
    const a = Math.min(1, eff) * circ;
    o += `<circle cx="${X}" cy="${Y}" r="${r}" fill="none" stroke="${C.ink}" stroke-width="5" stroke-dasharray="${a.toFixed(1)} ${circ.toFixed(1)}" transform="rotate(-90 ${X} ${Y})"/>`;
  }
  if (est != null) {
    const t = Math.min(1, est) * 2 * Math.PI - Math.PI / 2;
    const x1 = cx + Math.cos(t) * (r - 5), y1 = cy + Math.sin(t) * (r - 5), x2 = cx + Math.cos(t) * (r + 7), y2 = cy + Math.sin(t) * (r + 7);
    o += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${C.panel}" stroke-width="6"/>`
      + `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${C.grey}" stroke-width="2.5"/>`;
  }
  return o;
}

export function renderTwin(el, fr) {
  if (!fr || !fr.points) {
    el.innerHTML = `<svg viewBox="0 0 ${W} ${Hh}" width="${W}" height="${Hh}" style="display:block" role="img" aria-label="Arm twin: no telemetry yet">`
      + `<line x1="10" y1="${GY + 4}" x2="400" y2="${GY + 4}" stroke="#2A3340" stroke-width="2"/>`
      + svgText(W / 2, 96, fr && fr.error ? `twin error: ${fr.error}` : "No arm telemetry yet", { anchor: "middle", size: 15, fill: C.ink, weight: 600 })
      + svgText(W / 2, 120, "The pose appears once the robot loop reports it.", { anchor: "middle", size: 13 }) + `</svg>`;
    return;
  }
  const P = project(fr.points);
  const pt = (i) => `${P[i][0].toFixed(1)},${P[i][1].toFixed(1)}`;
  let s = `<line x1="10" y1="${GY + 4}" x2="400" y2="${GY + 4}" stroke="#2A3340" stroke-width="2"/>`
    + `<rect x="${BX - 32}" y="${GY - 20}" width="64" height="24" rx="5" fill="#2A3340"/>`
    + `<polyline points="${[0, 1, 2, 3, 4, 5, 7].map(pt).join(" ")}" fill="none" stroke="#4A5564" stroke-width="12" stroke-linecap="round" stroke-linejoin="round"/>`
    + `<line x1="${P[5][0].toFixed(1)}" y1="${P[5][1].toFixed(1)}" x2="${P[6][0].toFixed(1)}" y2="${P[6][1].toFixed(1)}" stroke="#4A5564" stroke-width="7" stroke-linecap="round"/>`;
  const est = fr.gravity_share_est || [];
  const eff = fr.effort ? fr.effort.map((e) => (e == null ? null : Math.abs(e) / 1000)) : null;   // STS3215 load 0..1000 = 0..100 %
  let labels = "";
  const boxes = P.map(([px, py]) => ({ l: px - 8, r: px + 8, t: py - 8, b: py + 8 }));       // keep clear of the joints
  const hit = (a) => boxes.some((b) => a.l < b.r && a.r > b.l && a.t < b.b && a.b > b.t);
  JOINTS.forEach((j, i) => {
    const [cx, cy] = P[j.p];
    const e = eff ? eff[i] : null, g = i < 5 ? est[i] : null;           // no gravity estimate for the jaw
    s += ring(cx, cy, j.r, e, g);
    const txt = e != null ? `${j.name} ${Math.round(e * 100)}%` : g != null ? `${j.name} est ${Math.round(g * 100)}%` : j.name;
    const w = txt.length * 7.8;
    const cand = [[j.dx, j.dy, j.anchor], [j.r + 8, 5, "start"], [-j.r - 8, 5, "end"], [0, -j.r - 10, "middle"], [0, j.r + 20, "middle"],
      [j.r + 8, -14, "start"], [-j.r - 8, -14, "end"], [j.r + 8, 22, "start"], [-j.r - 8, 22, "end"],
      [j.r + 30, -30, "start"], [-j.r - 30, -30, "end"], [j.r + 30, 36, "start"], [-j.r - 30, 36, "end"], [0, -j.r - 34, "middle"], [0, j.r + 44, "middle"]];
    let pick = null;
    for (const [dx, dy, an] of cand) {
      const lx = cx + dx, ly = cy + dy;
      const l = an === "start" ? lx : an === "end" ? lx - w : lx - w / 2;
      const box = { l: l - 2, r: l + w + 2, t: ly - 13, b: ly + 4 };
      if (box.l < 2 || box.r > W - 2 || box.t < 0 || box.b > Hh) continue;
      if (!hit(box)) { pick = { lx, ly, an, box }; break; }
    }
    let leader = "";
    if (!pick) {                                        // crowded pose: stack the label at the right edge, with a leader
      for (let ly = 16; ly < Hh; ly += 18) {
        const box = { l: W - 2 - w, r: W - 2, t: ly - 12, b: ly + 3 };
        if (!hit(box)) { pick = { lx: W - 2, ly, an: "end", box }; break; }
      }
      pick = pick || { lx: W - 2, ly: 16, an: "end", box: { l: W - 2 - w, r: W - 2, t: 4, b: 19 } };
      leader = `<line x1="${(cx + j.r + 2).toFixed(1)}" y1="${cy.toFixed(1)}" x2="${(pick.box.l - 4).toFixed(1)}" y2="${(pick.ly - 4).toFixed(1)}" stroke="${C.dim}" stroke-width="1"/>`;
    }
    boxes.push(pick.box);
    labels += leader;
    labels += svgText(pick.lx.toFixed(1), pick.ly.toFixed(1), txt, { anchor: pick.an, mono: true, size: 13, weight: i === 1 ? 700 : 500, fill: e != null ? C.ink : C.ink2 });
  });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${Hh}" width="${W}" height="${Hh}" style="display:block" role="img" aria-label="Arm twin, side view, with the effort of each motor">${s}${labels}</svg>`;
}
