// Keyboard -> operator command. Pure function: unit-tested with node (tests/js/keys.test.mjs).
// Esc always stops. Space stops unless the operator is typing in a text field (then it types a space).
export function keyAction(e) {
  const tag = (e.target && e.target.tagName) || "";
  const typing = tag === "INPUT" || tag === "TEXTAREA" || (e.target && e.target.isContentEditable);
  if (e.key === "Escape" || e.code === "Escape") return "stop";
  if ((e.code === "Space" || e.key === " ") && !typing) return "stop";
  return null;
}

// Sends a command; resolves with the robot loop's reply. Separate so tests can inject fetch.
export async function sendCommand(cmd, text, fetchImpl) {
  const f = fetchImpl || fetch;
  const r = await f(`/api/control/${cmd}`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(text ? { text } : {}),
  });
  return r.json();
}
