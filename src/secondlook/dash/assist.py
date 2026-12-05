"""The website's command box: typed (or spoken) text -> exactly one command from a fixed list.

1. Local first: a fixed set of patterns, so it works with no internet.
2. Optional: when ANTHROPIC_API_KEY is set in the environment of the process running the server, text that
   matched nothing is sent to Claude, which must answer with one call of the `command` tool.

Safety (spec, job C):
- The key is read from the environment only. It is never written to a file, config, log, database or the
  repo, and never sent to the browser (nothing here returns it, and the SDK client is built per request).
- The language model never controls the arm. It returns a command; the browser then sends it through
  /api/control, the same path and the same checks (core/control.Operator) as a button.
- Stop is never routed through the model: "stop" is matched locally (and the Stop button / Space / Esc
  call /api/control/stop directly); a model answer naming stop is refused.
- Questions ("why was brick 23 rejected") are answered from the stored reason and looks, read-only.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

PAGES = {"command": "Command Center", "inspector": "Inspector", "flow": "Decision Flow", "twin": "Digital Twin",
         "processors": "Processors", "alerts": "Alerts", "analytics": "Analytics", "training": "Training",
         "history": "History"}
PAGE_WORDS = {"command center": "command", "command": "command", "home": "command", "inspector": "inspector",
              "inspect": "inspector", "decision flow": "flow", "flow": "flow", "digital twin": "twin", "twin": "twin",
              "arm": "twin", "processors": "processors", "processor": "processors", "devices": "processors",
              "alerts": "alerts", "alert": "alerts", "analytics": "analytics", "training": "training",
              "history": "history", "milestones": "history"}
# the command list (the model may only pick one of these; "stop" is deliberately absent)
MODEL_COMMANDS = ("start", "finish", "sort_one", "analyze", "reset", "show_brick", "explain_brick", "open_page",
                  "instruction")
CONTROL = {"start", "finish", "stop", "sort_one", "analyze", "reset", "instruction"}
MODEL = "claude-opus-5-5"          # current Opus (Anthropic docs, checked 2026-12-04)


def understood(cmd: dict) -> str:
    """What was understood, shown under the answer: e.g. explain(brick=23)."""
    args = ", ".join(f"{k}={json.dumps(v) if isinstance(v, str) else v}" for k, v in cmd.items()
                     if k != "command" and v is not None)
    return f"{cmd['command']}({args})"


def local_match(text: str) -> Optional[dict]:
    t = " ".join(text.lower().strip().split()).rstrip(".!?")
    if not t:
        return None
    if re.fullmatch(r"(stop|halt|e-?stop|emergency stop|stop now|stop the arm)", t):
        return {"command": "stop"}
    if re.fullmatch(r"(start|go|run|start (the )?(run|loop|sorting))", t):
        return {"command": "start"}
    if re.fullmatch(r"(finish|finish after (this |the )?brick|stop after (this |the )?brick|pause after (this |the )?brick)", t):
        return {"command": "finish"}
    if re.fullmatch(r"(sort one( brick)?|sort a brick|one brick|sort 1( brick)?)", t):
        return {"command": "sort_one"}
    m = re.fullmatch(r"(?:analy[sz]e|look|score)(?: now)?(?: (?:the )?(\w+)(?: view)?)?(?: now)?", t)
    if m:
        return {"command": "analyze", "view": m.group(1) if m.group(1) not in (None, "now") else None}
    if re.fullmatch(r"(reset|clear( the)? stop)", t):
        return {"command": "reset"}
    m = re.fullmatch(r"(?:show|open|inspect|go to) brick #?(\d+)", t)
    if m:
        return {"command": "show_brick", "brick": int(m.group(1))}
    m = re.fullmatch(r"(?:explain|why)(?: was| is| did)? brick #?(\d+)(?: .*)?", t) or \
        re.fullmatch(r"why (?:was|is|did) brick #?(\d+).*", t)
    if m:
        return {"command": "explain_brick", "brick": int(m.group(1))}
    m = re.fullmatch(r"(?:open|show|go to)(?: the)? (?:page )?([a-z ]+?)(?: page)?", t)
    if m and m.group(1) in PAGE_WORDS:
        return {"command": "open_page", "page": PAGE_WORDS[m.group(1)]}
    m = re.fullmatch(r'(?:run )?(?:policy )?instruction[: ]+"?(.+?)"?', text.strip(), flags=re.I)
    if m:
        return {"command": "instruction", "text": m.group(1).strip()}
    return None


def validate(cmd: Any, *, from_model: bool) -> tuple[Optional[dict], str]:
    """The same shape checks for local and model answers; the arm-side checks happen in Operator.handle."""
    if not isinstance(cmd, dict) or cmd.get("command") not in (MODEL_COMMANDS + ("stop",)):
        return None, "not one of the commands"
    c = cmd["command"]
    if c == "stop" and from_model:
        return None, "stop is never taken from the language model: press Stop or Space"
    out: dict = {"command": c}
    if c in ("show_brick", "explain_brick"):
        b = cmd.get("brick")
        if not isinstance(b, int) or isinstance(b, bool) or b < 0:
            return None, "needs a brick number"
        out["brick"] = b
    if c == "open_page":
        if cmd.get("page") not in PAGES:
            return None, f"unknown page (pages: {', '.join(PAGES)})"
        out["page"] = cmd["page"]
    if c == "analyze" and cmd.get("view"):
        if not isinstance(cmd["view"], str) or not re.fullmatch(r"[a-z0-9_]{1,32}", cmd["view"]):
            return None, "bad view name"
        out["view"] = cmd["view"]
    if c == "instruction":
        txt = cmd.get("text")
        if not isinstance(txt, str) or not txt.strip() or len(txt) > 200:
            return None, "needs an instruction text (at most 200 characters)"
        out["text"] = txt.strip()
    return out, ""


TOOL = {
    "name": "command",
    "description": ("Run exactly one command of the Second Look sorting cell's operator panel. "
                    "start: start or resume sorting. finish: finish after the current brick. sort_one: sort one "
                    "brick, then stop. analyze: score the brick in front of a camera now without sorting (view "
                    "optional). reset: clear a finished or stopped state. show_brick: open a brick in the "
                    "Inspector. explain_brick: explain why a brick got its verdict (read-only). open_page: open "
                    "a page. instruction: give the pick policy a language instruction (text)."),
    "strict": True,
    "input_schema": {
        "type": "object",
        "additionalProperties": False,
        "required": ["command", "brick", "page", "view", "text"],
        "properties": {
            "command": {"type": "string", "enum": list(MODEL_COMMANDS)},
            "brick": {"type": ["integer", "null"], "description": "brick number for show_brick / explain_brick"},
            "page": {"type": ["string", "null"], "enum": list(PAGES) + [None]},
            "view": {"type": ["string", "null"], "description": "camera view name for analyze, e.g. side"},
            "text": {"type": ["string", "null"], "description": "instruction text for instruction"},
        },
    },
}
SYSTEM = ("You turn an operator's typed or spoken request into exactly one call of the `command` tool for a "
          "robot sorting cell. Call the tool once, with the single closest command; set unused fields to null. "
          "There is no stop command here: if the operator wants to stop, do not call the tool and reply "
          "'Press Stop or Space.' If nothing fits, do not call the tool and reply in one short sentence.")


def model_available() -> bool:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def ask_model(text: str, timeout_s: float = 15.0) -> tuple[Optional[dict], str]:
    """One request, at most one tool call. Returns (raw tool input, note). The key stays in the environment."""
    import anthropic
    client = anthropic.Anthropic(timeout=timeout_s, max_retries=1)      # reads ANTHROPIC_API_KEY itself
    try:
        r = client.messages.create(
            model=MODEL, max_tokens=1024, system=SYSTEM, tools=[TOOL],
            tool_choice={"type": "auto", "disable_parallel_tool_use": True},   # forced choice is a 400 on this model
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": text[:500]}])
    except anthropic.AuthenticationError:
        return None, "the language model refused the key (check ANTHROPIC_API_KEY)"
    except anthropic.RateLimitError:
        return None, "the language model is rate limited; try again or use a fixed command"
    except anthropic.APIStatusError as e:
        return None, f"the language model returned an error ({e.status_code})"
    except anthropic.APIConnectionError:
        return None, "no connection to the language model (offline?); the fixed commands still work"
    if r.stop_reason == "refusal":
        return None, "the language model declined"
    calls = [b for b in r.content if b.type == "tool_use" and b.name == "command"]
    if not calls:
        said = " ".join(b.text for b in r.content if b.type == "text").strip()
        return None, said[:200] or "not understood"
    return dict(calls[0].input), ""


def explain(db: str, brick: int, live_bricks: list[dict]) -> dict:
    """Why a brick got its verdict, from the stored reason and looks (live state first, then the database)."""
    row = next((b for b in live_bricks if b.get("brick") == brick), None)
    looks = (row or {}).get("looks") or []
    if row is None and Path(db).is_file():
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
            con.row_factory = sqlite3.Row
            r = con.execute("SELECT * FROM bricks WHERE brick=? ORDER BY t_wall DESC LIMIT 1", (brick,)).fetchone()
            if r:
                row = dict(r)
                looks = [dict(x) for x in con.execute(
                    "SELECT idx AS 'index', view, face, present, score, latency_ms FROM looks WHERE run_id=? AND "
                    "brick=? ORDER BY idx", (r["run_id"], brick))]
            con.close()
        except sqlite3.Error:
            row = None
    if row is None:
        return {"found": False, "answer": f"No stored record of brick {brick}."}
    parts = [f"Brick {brick}: {row.get('verdict')}. {row.get('reason') or ''}".strip()]
    scored = [lk for lk in looks if lk.get("score") is not None]
    if scored:
        parts.append(f"{len(looks)} look(s): " + "; ".join(
            f"#{lk.get('index')} {lk.get('view')}/{lk.get('face') or '?'} {lk['score']:.3f}" for lk in scored[:8]))
    return {"found": True, "answer": " ".join(parts), "verdict": row.get("verdict"), "looks": len(looks)}


def handle(text: str, *, db: str, live_bricks: list[dict], use_model: bool = True) -> dict:
    """-> {understood, command, via, answer?, error?}. Never executes a control command itself."""
    cmd, via, note = local_match(text), "local", ""
    if cmd is None:
        if not (use_model and model_available()):
            return {"via": "none", "error": "not a known command. Try: start, finish after brick, stop, sort one "
                    "brick, analyze now, reset, show brick 12, explain brick 12, open page history, "
                    'instruction "pick up the red brick"', "model": False}
        raw, note = ask_model(text)
        if raw is None:
            return {"via": "claude", "error": note, "model": True}
        cmd, via = raw, "claude"
    ok, why = validate(cmd, from_model=(via == "claude"))
    if ok is None:
        return {"via": via, "error": why, "model": via == "claude"}
    out = {"via": via, "command": ok, "understood": understood(ok), "control": ok["command"] in CONTROL}
    if ok["command"] == "explain_brick":
        out.update(explain(db, ok["brick"], live_bricks))
    return out
