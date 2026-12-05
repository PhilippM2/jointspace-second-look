// Ask-or-command box: text (or speech) -> one command, matched on the server (fixed list first, Claude only
// for unmatched text when the server has a key). Control commands then go through /api/control like a button.
// Stop never goes through the language model: "stop" is matched locally and sent directly.
import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Mic, Search } from "lucide-react";
import { ask, type Reply } from "../ask";

const SR: any = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;

export default function CommandBox({ setToast }: { setToast: (t: string) => void }) {
  const [text, setText] = useState("");
  const [reply, setReply] = useState<Reply | null>(null);
  const [busy, setBusy] = useState(false);
  const [listening, setListening] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const rec = useRef<any>(null);
  const nav = useNavigate();

  useEffect(() => {
    const k = (e: KeyboardEvent) => { if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); input.current?.focus(); } };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, []);

  async function run(t: string) {
    if (!t.trim()) return;
    setBusy(true);
    const r = await ask(t, nav);
    if (r.understood === "stop()" && r.result) setToast(r.result);
    setReply(r); setBusy(false);
  }

  function talk() {
    if (!SR) return;
    if (listening) { rec.current?.stop(); return; }
    const r = new SR(); rec.current = r;
    r.lang = navigator.language || "en-US"; r.interimResults = false; r.maxAlternatives = 1;
    r.onresult = (e: any) => { const t = e.results[0][0].transcript; setText(t); run(t); };
    r.onend = () => setListening(false); r.onerror = () => setListening(false);
    setListening(true); r.start();
  }

  return (
    <div className="ask">
      <Search size={14} className="icon" />
      <input ref={input} value={text} placeholder="Ask or command · type or speak" aria-label="Ask or command"
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter") run(text); }}
        onBlur={() => setTimeout(() => setReply(null), 8000)} />
      {SR && <button className={`mic ${listening ? "on" : ""}`} onMouseDown={talk} onMouseUp={() => listening && rec.current?.stop()} title="Hold to talk" aria-label="Push to talk"><Mic size={14} /></button>}
      <span className="kbd">Ctrl K</span>
      {(reply || busy) && (
        <div className="ask-pop" onMouseDown={(e) => e.preventDefault()}>
          {busy ? <span className="muted">…</span> : reply && (<>
            {reply.answer && <div>{reply.answer}</div>}
            {reply.result && <div>{reply.result}</div>}
            {reply.error && <div className="warn">{reply.error}</div>}
            {!reply.answer && !reply.result && !reply.error && reply.understood && <div>done</div>}
            {reply.understood && <div className="und">understood: {reply.understood}{reply.via === "claude" ? " · via Claude" : ""}</div>}
          </>)}
        </div>
      )}
    </div>
  );
}
