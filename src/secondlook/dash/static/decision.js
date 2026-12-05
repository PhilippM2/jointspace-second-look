// "Decision": verdict, a reason sentence built from this brick's face readings, and one score axis with
// every earlier brick of the run as a dot and the current brick's readings (each re-look and the median).
import { C, esc, f2, classify, clsColor, verdictColor, svgText, spread, wSans } from "./ui.js";

const W = 712, X0 = 20, X1 = 692, AXIS_Y = 128, PILE_Y = 113;   // piles of dots stand on y = 113
const xs = (v) => X0 + Math.min(1, Math.max(0, v)) * (X1 - X0);
const FACE_ORDER = ["studs", "front", "back"];

const BIG = { GOOD: "GOOD", DEFECTIVE: "DEFECTIVE", REVIEW: "REVIEW", RELOOK: "UNSURE", ROTATE: "CHECKING", REGRASP: "RE-GRASP", ABORTED: "ABORTED", LOST: "LOST" };
const NEXT = { RELOOK: "look again, same face", ROTATE: "look at the next face", REGRASP: "pick again" };

function faceSentence(face, f, dec) {
  const m = f.median, cls = classify(m, dec), T = dec.threshold;
  const read = f.readings.length > 1
    ? `The ${face} face read ${f.readings.map(f2).join(", ")}, median ${f2(m)}`
    : `The ${face} face scored ${f2(m)}`;
  if (cls === "clean") return `${read}: clean.`;
  if (cls === "defect") return `${read}, a clear defect.`;
  return `${read}: ${m < T ? "below" : "above"} the threshold, but too close to call.`;
}

function reasonHTML(v, faces, dec, row, oneLookFace) {
  if (!v) return "";
  const seen = FACE_ORDER.filter((f) => faces[f] && faces[f].median != null)
    .concat(Object.keys(faces).filter((f) => !FACE_ORDER.includes(f) && faces[f].median != null));
  let s = seen.map((f) => faceSentence(f, faces[f], dec)).join(" ");
  if (!s) s = esc(v.reason ? v.reason[0].toUpperCase() + v.reason.slice(1) + "." : "");
  let tail = "";
  const r = v.reason || "";
  let m;
  if ((m = r.match(/still unsure after (\d+) look/))) tail = `<strong>Still unsure after ${m[1]} looks: rejected by default.</strong>`;
  else if ((m = r.match(/only (\d+) of (\d+) required faces/))) tail = `<strong>Only ${m[1]} of ${m[2]} faces could be inspected: rejected by default.</strong>`;
  else if (row && row.verdict === "DEFECTIVE" && row.one_look_verdict === "GOOD") {
    tail = `<strong>A ${esc(oneLookFace || "one-look")}-only check passes this brick as good.</strong>`;
  }
  return `${s} ${tail}`.trim();
}

// Earlier bricks as stacked dots at their decisive score (max_score), coloured by how they were sorted.
function dots(bricks, dec) {
  const hi = dec.threshold + dec.uncertain_margin;
  const pts = bricks.filter((b) => b.max_score != null && (b.verdict === "GOOD" || b.verdict === "DEFECTIVE"));
  if (!pts.length) return { svg: svgText((X0 + xs(dec.threshold - dec.uncertain_margin)) / 2, 92, "earlier bricks appear here", { anchor: "middle", size: 13 }), n: 0 };
  let r = 7, cols, rows, over;
  for (;;) {                                               // shrink the dots until the tallest pile fits
    const step = 2 * r + 2;
    rows = Math.max(1, Math.floor((PILE_Y - 48) / step));
    cols = {};
    for (const b of pts) { const c = Math.round((xs(b.max_score) - X0) / step); (cols[c] = cols[c] || []).push(b); }
    const tallest = Math.max(...Object.values(cols).map((v) => v.length));
    if (tallest <= rows || r <= 3) { over = tallest > rows; break; }
    r -= 1;
  }
  const step = 2 * r + 2;
  let svg = "";
  for (const [c, list] of Object.entries(cols)) {
    const cx = X0 + Number(c) * step;
    list.sort((a, b) => (a.verdict === b.verdict ? 0 : a.verdict === "GOOD" ? -1 : 1));
    list.slice(0, rows).forEach((b, k) => {
      const cy = PILE_Y - r - k * step;
      if (b.verdict === "DEFECTIVE" && b.max_score < hi) {
        svg += `<circle cx="${cx.toFixed(1)}" cy="${cy}" r="${Math.max(2, r - 1)}" fill="${C.panel}" stroke="${C.orange}" stroke-width="2.5"><title>brick ${b.brick}: ${f2(b.max_score)}, rejected while unsure</title></circle>`;
      } else {
        svg += `<circle cx="${cx.toFixed(1)}" cy="${cy}" r="${r}" fill="${verdictColor(b.verdict)}"><title>brick ${b.brick}: ${f2(b.max_score)}, ${b.verdict}</title></circle>`;
      }
    });
    if (over && list.length > rows) svg += svgText(cx, PILE_Y - rows * step - 3, `+${list.length - rows}`, { anchor: "middle", size: 12, mono: true, fill: C.ink });
  }
  return { svg, n: pts.length };
}

function axis(dec, faces, bricks, rolled, rollDeg) {
  const T = dec.threshold, M = dec.uncertain_margin, lo = T - M, hi = T + M;
  let s = `<rect x="${xs(lo)}" y="10" width="${xs(hi) - xs(lo)}" height="170" fill="#1B222C"/>`
    + `<line x1="${xs(T)}" y1="10" x2="${xs(T)}" y2="180" stroke="${C.ink}" stroke-width="1.5" stroke-dasharray="4 4"/>`
    + svgText((xs(0) + xs(lo)) / 2, 24, "GOOD", { anchor: "middle", weight: 700, ls: 1, fill: C.blue })
    + svgText(xs(T), 24, "UNSURE", { anchor: "middle", weight: 700, ls: 1, fill: C.grey })
    + svgText((xs(hi) + xs(1)) / 2, 24, "DEFECT", { anchor: "middle", weight: 700, ls: 1, fill: C.orange })
    + svgText(xs(T), 41, `${T.toFixed(2)} line`, { anchor: "middle", mono: true, fill: C.ink });
  const d = dots(bricks, dec);
  s += d.svg;
  s += `<line x1="${X0}" y1="${AXIS_Y}" x2="${X1}" y2="${AXIS_Y}" stroke="${C.dim}" stroke-width="1.5"/>`;
  for (let v = 0; v <= 1.0001; v += 0.2) {
    s += `<line x1="${xs(v)}" y1="${AXIS_Y}" x2="${xs(v)}" y2="${AXIS_Y + 6}" stroke="${C.dim}" stroke-width="1.5"/>`
      + svgText(xs(v), 150, v.toFixed(1), { anchor: "middle", mono: true });
  }
  // current brick: one marker per face at its median; small ticks on the axis for every reading
  const list = FACE_ORDER.filter((f) => faces[f] && faces[f].median != null)
    .concat(Object.keys(faces).filter((f) => !FACE_ORDER.includes(f) && faces[f].median != null));
  const items = list.map((f) => {
    const fc = faces[f], n = fc.readings.length;
    const l1 = `${f} ${f2(fc.median)}`;
    const cls = classify(fc.median, dec);
    const l2 = n > 1 ? `median of ${fc.readings.map(f2).join(" · ")}` : cls === "clean" ? "clean" : cls === "defect" ? "clear defect" : "not sure";
    return { f, fc, cls, l1, l2, x: xs(fc.median), w: Math.max(wSans(l1, 13), wSans(l2, 12)) + 4 };
  });
  const lx = spread(items, X0, X1, 14);
  items.forEach((it, i) => {
    const col = clsColor(it.cls), x = it.x, X = lx[i];
    for (const r of it.fc.readings) {
      if (it.fc.readings.length > 1) s += `<line x1="${xs(r)}" y1="${AXIS_Y - 9}" x2="${xs(r)}" y2="${AXIS_Y}" stroke="${col}" stroke-width="2.5"><title>${it.f} reading ${f2(r)}</title></line>`;
    }
    const big = it.cls === "defect";
    s += `<path d="M${x - (big ? 7 : 6)} ${AXIS_Y - (big ? 11 : 9)} L${x + (big ? 7 : 6)} ${AXIS_Y - (big ? 11 : 9)} L${x} ${AXIS_Y} Z" fill="${col}"/>`
      + `<line x1="${x}" y1="157" x2="${X}" y2="${big ? 181 : 184}" stroke="${col}" stroke-width="${big ? 2.5 : 2}"/>`
      + (it.cls === "unsure" ? `<circle cx="${X}" cy="192" r="8" fill="${C.panel}" stroke="${col}" stroke-width="3"/>`
        : `<circle cx="${X}" cy="192" r="${big ? 11 : 8}" fill="${col}" stroke="${C.panel}" stroke-width="2"/>`)
      + svgText(X, 222, it.l1, { anchor: "middle", size: 13, weight: big ? 700 : 600, fill: col })
      + svgText(X, 240, it.l2, { anchor: "middle", size: 12 });
  });
  // the roll between the two side faces, when it happened and there is room for the label
  const fi = items.findIndex((it) => it.f === "front"), bi = items.findIndex((it) => it.f === "back");
  if (rolled && fi >= 0 && bi >= 0 && Math.abs(lx[bi] - lx[fi]) > 260) {
    const a = lx[fi] + Math.sign(lx[bi] - lx[fi]) * 12, b = lx[bi] - Math.sign(lx[bi] - lx[fi]) * 14, m = (a + b) / 2;
    s += `<path d="M ${a} 197 Q ${m} 222 ${b} 198" fill="none" stroke="${C.ink2}" stroke-width="2" stroke-dasharray="5 4"/>`
      + svgText(m, 229, rollDeg != null ? `roll ${Math.round(rollDeg)}°` : "roll", { anchor: "middle", weight: 600, fill: C.ink });
  }
  return { svg: `<svg viewBox="0 0 ${W} 250" width="${W}" height="250" style="display:block" role="img" aria-label="Anomaly score axis from 0 to 1 with the unsure band around the threshold; earlier bricks as dots; the current brick's face readings below the axis.">${s}</svg>`, n: d.n };
}

// m: {brick, verdict (latest), faces, bricks (earlier, finished), row (this brick's finished row or null),
//     dec, rolled, rollDeg, oneLookFace}
export function renderDecision(m) {
  const $ = (id) => document.getElementById(id);
  const v = m.verdict;
  $("vlabel").textContent = m.brick ? `BRICK ${m.brick} · VERDICT` : "VERDICT";
  const word = v ? BIG[v.verdict] || v.verdict : m.brick ? "LOOKING" : "NO BRICK YET";
  $("vbig").textContent = word;
  // grey only when the brick is unsure; other interim steps (more faces needed, re-grasp) are neutral
  const unsure = v && (v.verdict === "RELOOK" || (v.verdict === "ROTATE" && /unsure/.test(v.reason || "")));
  $("vbig").style.color = !v ? C.dim : v.final ? verdictColor(v.verdict) : unsure ? C.grey : C.ink;
  if (v && v.verdict === "ROTATE") $("vbig").textContent = unsure ? "UNSURE" : "CHECKING";
  const chip = $("vchip");
  if (v && v.final) {
    chip.hidden = false;
    chip.className = "vchip " + (v.verdict === "DEFECTIVE" ? "defect" : v.verdict === "REVIEW" ? "review" : "good");
    chip.textContent = v.verdict === "DEFECTIVE" ? "to the defect bowl" : v.verdict === "REVIEW" ? "to the review bowl" : "to the good bowl";
  } else if (v && NEXT[v.verdict]) {
    chip.hidden = false; chip.className = "vchip"; chip.textContent = NEXT[v.verdict];
  } else chip.hidden = true;
  const why = reasonHTML(v, m.faces, m.dec, m.row, m.oneLookFace);
  $("vwhy").innerHTML = why || `<span style="color:${C.ink2}">${m.brick ? "Looking at the brick…" : "The verdict and the reason for it appear here."}</span>`;
  $("vwhy").title = v && v.reason ? `decide(): ${v.reason}` : "";
  const a = axis(m.dec, m.faces, m.bricks, m.rolled, m.rollDeg);
  $("axis").innerHTML = a.svg;
  $("axisnote").textContent = !a.n ? "" : m.totalEarlier > a.n ? `latest ${a.n} of ${m.totalEarlier} earlier` : `${a.n} earlier`;
}
