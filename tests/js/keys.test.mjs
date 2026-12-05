// Keyboard mapping and command sending of the dashboard (run by tests/test_dash.py through node).
import assert from "node:assert/strict";
import { keyAction, sendCommand } from "../../src/secondlook/dash/static/keys.js";

const body = { tagName: "BODY" }, input = { tagName: "INPUT" };
assert.equal(keyAction({ key: " ", code: "Space", target: body }), "stop");
assert.equal(keyAction({ key: "Escape", code: "Escape", target: body }), "stop");
assert.equal(keyAction({ key: "Escape", code: "Escape", target: input }), "stop");   // Esc stops even while typing
assert.equal(keyAction({ key: " ", code: "Space", target: input }), null);           // Space types a space in a field
assert.equal(keyAction({ key: "a", code: "KeyA", target: body }), null);
let seen;
const fakeFetch = async (url, opt) => { seen = { url, opt }; return { json: async () => ({ ok: true, state: "stopping" }) }; };
const r = await sendCommand("stop", null, fakeFetch);
assert.equal(seen.url, "/api/control/stop");
assert.equal(seen.opt.method, "POST");
assert.equal(r.state, "stopping");
await sendCommand("instruction", "pick the brick", fakeFetch);
assert.deepEqual(JSON.parse(seen.opt.body), { text: "pick the brick" });
console.log("keys ok");
