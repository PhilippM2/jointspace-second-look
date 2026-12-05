// "Faces checked": the brick unfolded. Seen faces show the latest image of that face, the median score
// and every reading (re-looks); faces no view inspects (the jaw faces, the bottom unless a bottom view
// is on) are hatched as never seen.
import { C, esc, f2, media, classify, clsColor, svgText } from "./ui.js";

const TW = 112, TH = 120, G = 10;
const at = (col, row) => [col * (TW + G), row * (TH + G)];
// Every face of the net; `seen` (from the run's views) decides which are inspected tiles and which hatched.
const NET = [
  { face: "studs", pos: at(1, 0), label: "STUDS", sub: "not looked at" },
  { face: "jawL", pos: at(0, 1), label: "SIDE", sub: "under a jaw" },
  { face: "front", pos: at(1, 1), label: "FRONT", sub: "not looked at" },
  { face: "jawR", pos: at(2, 1), label: "SIDE", sub: "under a jaw" },
  { face: "back", pos: at(3, 1), label: "BACK", sub: "not looked at" },
  { face: "bottom", pos: at(1, 2), label: "BOTTOM", sub: "faces away" },
];
export const DEFAULT_SEEN = ["studs", "front", "back"];
const WORD = { clean: "clean", unsure: "unsure", defect: "defect" };
const EDGE = { clean: C.blueEdge, unsure: C.greyEdge, defect: C.orange };

function seenTile(t, f, dec) {
  const [x, y] = t.pos;
  if (!f) {
    return `<div class="tile" style="left:${x}px;top:${y}px"><div class="noimg">not looked at yet</div>
      <div class="fl" style="color:${C.ink}">${t.label}</div>
      <div class="r1"><span class="s" style="color:${C.dim}">—</span><span class="w" style="color:${C.dim}">waiting</span></div></div>`;
  }
  const cls = f.median == null ? null : classify(f.median, dec);
  const col = cls ? clsColor(cls) : C.ink2;
  const src = media(f.image);
  const img = src ? `<img class="img" src="${src}" alt="${esc(t.face)} face, latest look">`
    : `<div class="noimg">${f.present === false ? "no brick in view" : "no image stored"}</div>`;
  const n = f.readings.length;
  const r2 = n > 1 ? `median of ${n} looks` : n === 1 ? "1 look" : "";
  const r3 = n > 1 ? f.readings.map(f2).join(" ") : "";
  return `<div class="tile" style="left:${x}px;top:${y}px;border:2px solid ${cls ? EDGE[cls] : C.line}">${img}
    <div class="fl" style="color:${C.ink}">${t.label}</div>
    <div class="r1"><span class="s" style="color:${col}">${f2(f.median)}</span><span class="w" style="color:${col}">${cls ? WORD[cls] : "no score"}</span></div>
    <div class="r2">${r2}</div>${r3 ? `<div class="r3" title="every reading of this face">${r3}</div>` : ""}</div>`;
}

function unseenTile(t) {
  const [x, y] = t.pos;
  return `<div class="tile unseen" style="left:${x}px;top:${y}px"><div class="u"><b>${t.label}</b><span>${t.sub}</span></div><span class="ns">not seen</span></div>`;
}

// faces: {face: {median, readings[], image, present}} for the current brick; seen: faces the views inspect.
export function renderFaces(el, faces, dec, rollDeg, seen = DEFAULT_SEEN) {
  const tiles = NET.map((t) => (seen.includes(t.face) ? seenTile(t, faces[t.face], dec) : unseenTile(t))).join("");
  const [fx] = at(1, 1), [bx] = at(3, 1), ty = at(0, 1)[1];
  // Arrow over the hidden side tile: the wrist roll that turns the back face to the camera (neutral colour).
  const a0 = fx + TW - 20, a1 = bx + 20, mid = (a0 + a1) / 2;
  const arrow = `<path d="M ${a0} ${ty - 6} C ${a0 + 36} ${ty - 56}, ${a1 - 36} ${ty - 56}, ${a1} ${ty - 8}" fill="none" stroke="${C.ink2}" stroke-width="2.5" stroke-linecap="round"/>`
    + `<path d="M${a1 - 2.2} ${ty - 19.8} L${a1} ${ty - 8} L${a1 - 10.6} ${ty - 13.6}" fill="none" stroke="${C.ink2}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>`
    + svgText(mid, ty - 58, rollDeg != null ? `roll ${Math.round(rollDeg)}°` : "roll", { anchor: "middle", size: 13, weight: 600, fill: C.ink });
  const notes = svgText(0, 40, "top camera,", { size: 13 }) + svgText(0, 58, "before the pick", { size: 13 })
    + `<path d="M98 48 L116 52" stroke="${C.dim}" stroke-width="1.5" fill="none"/>`
    + svgText(478, 312, "side camera,", { size: 13, anchor: "end" }) + svgText(478, 330, "brick held", { size: 13, anchor: "end" })
    + (seen.includes("bottom") ? svgText(478, 348, "bottom: wrist pitched", { size: 13, anchor: "end" }) : "");
  el.innerHTML = tiles + `<svg class="netsvg" width="478" height="380" viewBox="0 0 478 380" aria-hidden="true">${arrow}${notes}</svg>`;
}
