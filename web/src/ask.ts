// Shared by the top-bar box and the Command Center card: send text to /api/ask, then act on the command.
import { control } from "./live";

export type Reply = { text: string; understood?: string; answer?: string; error?: string; via?: string; result?: string; brick?: number };

export async function ask(text: string, nav: (to: string) => void): Promise<Reply> {
  const out: Reply = { text };
  try {
    const r = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) }).then((x) => x.json());
    Object.assign(out, { understood: r.understood, error: r.error, via: r.via, answer: r.answer });
    const c = r.command;
    if (c) {
      if (c.command === "open_page") nav(`/${c.page}`);
      else if (c.command === "show_brick") nav(`/inspector?brick=${c.brick}`);
      else if (c.command === "explain_brick") out.brick = c.brick;
      else if (r.control) {
        const res = await control(c.command, { text: c.text, view: c.view });
        out.result = res?.ok === false ? `not done: ${res.error || res.message || "refused"}` : `sent: ${res?.message || res?.state || "ok"}`;
      }
    }
  } catch { out.error = "the dashboard server did not answer"; }
  return out;
}
