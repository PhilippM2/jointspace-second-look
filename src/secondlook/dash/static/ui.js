// Shared constants and helpers for the dashboard panels. Colours follow docs/design/dashboard_v5_reference.html.
// Colour means one thing: blue = good, orange = defect, grey = unsure. Everything else is neutral.
export const C = {
  bg: "#0A0D12", panel: "#11151C", line: "#232B36", ink: "#E8ECF1", ink2: "#9AA6B5", dim: "#5E6A7A",
  blue: "#5AA2F0", blueEdge: "#2B5F9A", orange: "#FF8A3D", orangeSoft: "#FFC79E", grey: "#A9B3C1",
  greyEdge: "#6B7686", track: "#161C25", bar: "#27303C", grid: "#19202A", hatchEdge: "#3A4553", red: "#B4232A",
};
export const SANS = "Inter, system-ui, sans-serif";
export const MONO = "'JetBrains Mono', 'Noto Sans Mono', 'DejaVu Sans Mono', ui-monospace, monospace";

export const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
export const f2 = (x) => (x == null || Number.isNaN(Number(x)) ? "—" : Number(x).toFixed(2));
export const media = (p) => (p ? `/media/${p}` : null);
export const NM = "not measured";

// Rough text widths (px) for label placement. Inter is about 0.55 em per character, monospace 0.6 em.
export const wSans = (s, px) => String(s).length * px * 0.56;
export const wMono = (s, px) => String(s).length * px * 0.6;

export function median(v) {
  const a = [...v].sort((x, y) => x - y), n = a.length;
  return n ? (n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2) : null;
}

// Same bands as core/decision.py: defect if >= T+M, unsure if strictly inside (T-M, T+M), else clean.
export function classify(score, dec) {
  if (score == null) return null;
  const hi = dec.threshold + dec.uncertain_margin, lo = dec.threshold - dec.uncertain_margin;
  return score >= hi ? "defect" : score > lo ? "unsure" : "clean";
}
export const clsColor = (c) => (c === "defect" ? C.orange : c === "clean" ? C.blue : C.grey);
export const verdictColor = (v) => (v === "DEFECTIVE" ? C.orange : v === "GOOD" ? C.blue : C.grey);

// Face names used by the cell (vision/cli.py capture --face): studs from the top view, front and back
// from the side view; the two jaw faces and the bottom are never seen.
export const FACE_NAME = { studs: "studs", front: "front", back: "back", jawL: "side", jawR: "side", bottom: "bottom" };

export function svgText(x, y, s, o = {}) {
  const a = [`x="${x}"`, `y="${y}"`, `font-family="${o.mono ? MONO : SANS}"`, `font-size="${o.size || 12}"`,
    `fill="${o.fill || C.ink2}"`];
  if (o.anchor) a.push(`text-anchor="${o.anchor}"`);
  if (o.weight) a.push(`font-weight="${o.weight}"`);
  if (o.ls) a.push(`letter-spacing="${o.ls}"`);
  return `<text ${a.join(" ")}>${esc(s)}</text>`;
}

// Greedy 1-D label placement: shift labels apart so none overlap, keep them inside [lo, hi].
// items: [{x, w}] with x the wanted centre. Returns the placed centres in input order.
export function spread(items, lo, hi, gap = 10) {
  const order = items.map((it, i) => ({ ...it, i })).sort((a, b) => a.x - b.x);
  const out = order.map((o) => Math.min(Math.max(o.x, lo + o.w / 2), hi - o.w / 2));
  for (let k = 1; k < out.length; k++) {
    const need = out[k - 1] + order[k - 1].w / 2 + gap + order[k].w / 2;
    if (out[k] < need) out[k] = need;
  }
  for (let k = out.length - 1; k >= 0; k--) {               // pushed past the right edge: pull back left
    const max = k === out.length - 1 ? hi - order[k].w / 2 : out[k + 1] - order[k + 1].w / 2 - gap - order[k].w / 2;
    if (out[k] > max) out[k] = max;
  }
  const res = new Array(items.length);
  order.forEach((o, k) => { res[o.i] = out[k]; });
  return res;
}
