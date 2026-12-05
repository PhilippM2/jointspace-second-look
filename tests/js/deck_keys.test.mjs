// The deck's own script, run against a minimal fake DOM: arrow keys move, F toggles full screen.
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const html = fs.readFileSync(process.argv[2], "utf8");
const js = html.slice(html.lastIndexOf("<script>") + 8, html.lastIndexOf("</script>"));
const ids = [...html.matchAll(/<section class="slide[^"]*" id="([^"]+)"/g)].map((m) => m[1]);
const slides = ids.map((id) => {
  const s = { id, on: false, style: {}, querySelectorAll: () => [] };
  s.classList = { toggle: (c, v) => { s.on = v; } };
  return s;
});
const handlers = {};
let fs_on = null, fullCalls = [];
const doc = {
  querySelectorAll: () => slides,
  getElementById: () => ({ textContent: "" }),
  documentElement: { requestFullscreen: () => { fullCalls.push("enter"); fs_on = {}; } },
  exitFullscreen: () => { fullCalls.push("exit"); fs_on = null; },
  get fullscreenElement() { return fs_on; },
};
const ctx = { document: doc, location: { hash: "" }, history: { replaceState() {} }, innerWidth: 1600, innerHeight: 900,
  addEventListener: (t, f) => { handlers[t] = f; } };
vm.runInNewContext(js, ctx);
const key = (k) => handlers.keydown({ key: k, preventDefault() {} });
const cur = () => slides.findIndex((s) => s.on);
assert.equal(cur(), 0);
key("ArrowRight"); key("ArrowRight");
assert.equal(cur(), 2);
key("ArrowLeft");
assert.equal(cur(), 1);
key("End");
assert.equal(cur(), slides.length - 1);
key("ArrowRight");
assert.equal(cur(), slides.length - 1);          // stays on the last slide
key("Home");
assert.equal(cur(), 0);
key("f"); key("F");
assert.deepEqual(fullCalls, ["enter", "exit"]);
console.log(`deck keys ok (${slides.length} slides)`);
