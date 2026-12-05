// Opens every page at 1920x1080 and 1366x768; fails on script errors, overlapping or clipped text,
// and (at 1920x1080) on a page that scrolls. Usage: node check.mjs <base-url> <state> <out-dir> [pages]
import { chromium } from "playwright-core";
import { existsSync, writeFileSync } from "node:fs";

const [base, state, outDir, only] = process.argv.slice(2);
const PAGES = (only || "command,inspector,flow,twin,processors,alerts,analytics,training,history").split(",");
const SIZES = [[1920, 1080], [1366, 768]];
const exe = ["/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"].find(existsSync);
const browser = await chromium.launch({ executablePath: exe, headless: true, args: ["--no-sandbox"] });
let failed = 0;

// runs inside the page: text elements that are clipped or overlap a sibling's text
const inspect = () => {
  const problems = [];
  const leaves = [...document.querySelectorAll("body *")].filter((el) => {
    if (!(el instanceof HTMLElement) || el.closest("svg,canvas,[data-nocheck]")) return false;
    const own = [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent.trim().length > 0);
    const r = el.getBoundingClientRect(); const cs = getComputedStyle(el);
    return own && r.width > 0 && r.height > 0 && cs.visibility !== "hidden" && cs.opacity !== "0";
  });
  const name = (el) => `${el.tagName.toLowerCase()}${el.className && typeof el.className === "string" ? "." + el.className.split(" ")[0] : ""} "${el.textContent.trim().slice(0, 40)}"`;
  for (const el of leaves) {
    const cs = getComputedStyle(el);
    const ellipsis = cs.textOverflow === "ellipsis";
    // clipped: text wider/taller than its box without an ellipsis, or cut by a clipping ancestor
    if (!ellipsis && (el.scrollWidth > el.clientWidth + 2) && cs.overflowX !== "visible") problems.push(`clipped ${name(el)}`);
    const r = el.getBoundingClientRect();
    let a = el.parentElement, inScroll = false;
    while (a && a !== document.body) {
      const ac = getComputedStyle(a);
      if (ac.overflow !== "visible" || ac.overflowX !== "visible" || ac.overflowY !== "visible") {
        const ar = a.getBoundingClientRect();
        const scrolls = ac.overflowY === "auto" || ac.overflowY === "scroll" || ac.overflowX === "auto" || ac.overflowX === "scroll";
        if (!scrolls && !ellipsis && (r.right > ar.right + 2 || r.bottom > ar.bottom + 2 || r.left < ar.left - 2 || r.top < ar.top - 2)) {
          problems.push(`cut by container ${name(el)}`); break;
        }
        if (scrolls) { inScroll = true; break; }
      }
      a = a.parentElement;
    }
    if (!inScroll && (r.right > innerWidth + 1 || r.bottom > innerHeight + 1)) problems.push(`off screen ${name(el)}`);
  }
  // overlap between text leaves that are not nested
  // inside a scroll container only the visible part counts (rows scrolled out of view are hidden, not overlapping)
  const visible = (el) => {
    const r = el.getBoundingClientRect();
    let x0 = r.left, y0 = r.top, x1 = r.right, y1 = r.bottom;
    for (let a = el.parentElement; a && a !== document.body; a = a.parentElement) {
      const ac = getComputedStyle(a);
      if (["auto", "scroll", "hidden"].includes(ac.overflowY) || ["auto", "scroll", "hidden"].includes(ac.overflowX)) {
        const ar = a.getBoundingClientRect();
        x0 = Math.max(x0, ar.left); y0 = Math.max(y0, ar.top); x1 = Math.min(x1, ar.right); y1 = Math.min(y1, ar.bottom);
      }
    }
    return { left: x0, top: y0, right: x1, bottom: y1 };
  };
  const rects = leaves.map((el) => [el, visible(el)]).filter(([, r]) => r.right - r.left > 1 && r.bottom - r.top > 1);
  for (let i = 0; i < rects.length; i++) for (let j = i + 1; j < rects.length; j++) {
    const [a, ra] = rects[i], [b, rb] = rects[j];
    if (a.contains(b) || b.contains(a)) continue;
    const ox = Math.min(ra.right, rb.right) - Math.max(ra.left, rb.left), oy = Math.min(ra.bottom, rb.bottom) - Math.max(ra.top, rb.top);
    if (ox > 3 && oy > 3) problems.push(`overlap ${name(a)} / ${name(b)}`);
  }
  const main = document.querySelector("main");
  const scroll = document.documentElement.scrollHeight > innerHeight + 1 || document.documentElement.scrollWidth > innerWidth + 1;
  return { problems: [...new Set(problems)].slice(0, 30), pageScrolls: scroll, mainOverflow: main ? main.scrollHeight > main.clientHeight + 2 : false };
};

for (const [w, h] of SIZES) {
  const ctx = await browser.newContext({ viewport: { width: w, height: h } });
  for (const p of PAGES) {
    const page = await ctx.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(String(e)));
    page.on("console", (m) => { if (m.type() === "error" && !/WebSocket|favicon|Failed to load resource/.test(m.text())) errors.push(m.text()); });
    await page.goto(`${base}/${p}`, { waitUntil: "networkidle" });
    await page.waitForTimeout(900);
    const r = await page.evaluate(inspect);
    const shot = `${outDir}/${state}-${p}-${w}x${h}.png`;
    await page.screenshot({ path: shot });
    const bad = errors.length > 0 || r.problems.length > 0 || r.pageScrolls || (w === 1920 && r.mainOverflow);
    if (bad) failed++;
    const res = { state, page: p, size: `${w}x${h}`, ok: !bad, errors, ...r };
    writeFileSync(`${outDir}/${state}-${p}-${w}x${h}.json`, JSON.stringify(res, null, 1));
    console.log(`${bad ? "FAIL" : "ok  "} ${state.padEnd(8)} ${p.padEnd(11)} ${w}x${h}` + (bad ? `  ${[...errors, ...r.problems, r.pageScrolls ? "page scrolls" : "", w === 1920 && r.mainOverflow ? "main overflows" : ""].filter(Boolean).slice(0, 6).join(" | ")}` : ""));
    await page.close();
  }
  await ctx.close();
}
await browser.close();
process.exit(failed ? 1 : 0);
