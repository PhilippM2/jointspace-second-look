"""RUNBOOK.md dry run: every `secondlook` / `scripts/start.sh` command in the runbook, in order.

For each command:
  1. it is parsed by the real argument parser: an unknown command or flag fails;
  2. every repo path it names (config/, scripts/, docs/, ...) must exist;
  3. it is executed against the mock arm (`--arm real` becomes `--arm mock`), with output and databases in a
     temp folder, unless it needs a person or hardware (drawing an ROI, recording waypoints, a real camera,
     training for minutes); those are listed as "parsed only" with the reason.
Placeholders such as <view> are filled with values that exist here.
Also checked: every other repo path the runbook mentions in backticks.
"""
from __future__ import annotations

import re
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
RUNBOOK = ROOT / "docs" / "RUNBOOK.md"
PLACEHOLDERS = {"<view>": "side", "<name>": "dryrun_wp", "<dataset dir>": "{dataset}", "<policy>": "work_sim/act_export",
                "<best run id>": "{run}", "...": ""}
PATH_RE = re.compile(r"^(config|scripts|docs|src|tests|sim)/[\w./-]+$")
# command -> why it is parsed only (first word, or first two for sub-actions)
PARSE_ONLY = {
    "cameras roi": "draws an ROI on a live camera (a person clicks)",
    "cameras lock": "locks a real camera's exposure (needs the camera)",
    "cameras reref": "re-references the real camera (needs the camera)",
    "waypoints record": "records a pose by hand on the real arm",
    "home": "real or sim arm only",
    "waypoints play": "real or sim arm only",
    "relax": "real or sim arm only",
    "capture": "reads a real camera",
    "inspect all": "trains for minutes (covered by tests/test_inspect_pipeline)",
    "recover": "retrains a view (minutes)",
    "inspect bench": "benchmarks for minutes (covered by tests/test_bench)",
    "up": "starts the dashboard server and the loop (covered by `run` below and tests/test_dash)",
    "replay": "streams a run to the dashboard until stopped",
    "dataset check": "needs Physical AI Studio's Python and a recorded dataset (covered by tests/test_dataset_check)",
    "eval policy": "needs a trained policy export (covered by tests/test_policy_eval)",
    "milestone add": "stores a snapshot in the real database (covered by tests/test_milestones)",
    "ctl": "talks to a running `up` loop (covered by tests/test_loop_commands)",
    "ladder apply": "edits config/cell.yaml in place (covered by tests/test_ladder)",
    "loadbench": "moves the arm for 4 timed cases and starts a browser (covered by tests/test_loop_timing)",
}


@dataclass
class Cmd:
    line: int
    text: str
    argv: list[str]
    paths: list[str] = field(default_factory=list)
    action: str = ""                      # run | parsed only: <why>
    result: str = ""


def extract(md: str) -> list[Cmd]:
    out = []
    for n, line in enumerate(md.splitlines(), 1):
        for span in re.findall(r"`([^`]+)`", line):
            for part in span.split("&&"):
                part = part.strip()
                m = re.search(r"(?:scripts/start\.sh|(?<![\w/.-])secondlook)\s+(.*)$", part)
                if not m or m.group(1).startswith("<cmd>"):
                    continue
                rest = m.group(1)
                for k, v in PLACEHOLDERS.items():
                    rest = rest.replace(k, v)
                out.append(Cmd(n, part, shlex.split(rest)))
    return out


def created_paths(md: str) -> set[str]:
    """Targets of `cp <src> <dst>` steps in the runbook: they exist once that step ran."""
    return {m.group(2) for m in re.finditer(r"`cp (?:-r )?(\S+) (\S+)`", md)}


def mentioned_paths(md: str) -> list[tuple[int, str]]:
    out = []
    for n, line in enumerate(md.splitlines(), 1):
        for span in re.findall(r"`([^`]+)`", line):
            for tok in span.split():
                tok = tok.strip(",;:()")
                if PATH_RE.match(tok) and "<" not in tok:
                    out.append((n, tok))
    return out


def key(argv: list[str]) -> str:
    two = " ".join(argv[:2])
    return two if two in PARSE_ONLY else (argv[0] if argv else "")


def mockify(argv: list[str], tmp: Path, db: str) -> list[str]:
    a = ["mock" if (x == "real" and i and argv[i - 1] == "--arm") else x for i, x in enumerate(argv)]
    if a[0] == "run" or (a[0] == "eval" and a[1:2] == ["sort"]):
        a += ["--no-publish", "--db", db]
        if "--bricks" not in a and a[0] == "run":
            a += ["--bricks", "3"]
    if a[0] == "startup-bench":                       # file cameras: the captured inspection images
        a = [x for x in a] + ["--db", db, "--frames", str(ROOT / "data" / "side" / "val" / "defect")]
        if "--views" not in a:                        # views with a trained model here (top is trained on site)
            a += ["--views", ",".join(v.parent.name for v in sorted((ROOT / "models").glob("*/model.xml"))
                                      if v.parent.name in ("top", "side", "bottom")) or "side"]
        if "--runs" in a:
            a[a.index("--runs") + 1] = "1"
    if a[0] in ("report",):
        a += ["--db", db]
        a = [str(tmp / "reports") if (i and a[i - 1] == "--out") else x for i, x in enumerate(a)]
        if "--out" not in a:
            a += ["--out", str(tmp / "reports")]
    if a[0] == "deck":
        a = [str(tmp / "reports") if (i and a[i - 1] == "--report") else
             str(tmp / "reports" / "deck.html") if (i and a[i - 1] == "--out") else
             str(tmp / "clips") if (i and a[i - 1] == "--clips") else x for i, x in enumerate(a)]
    if a[0] == "pack":
        a += ["--db", db, "--report", str(tmp / "reports"), "--out", str(tmp / "sub" / "s.zip")]
    return a


def dry_run(tmp: Path, timeout_s: float = 240.0, out=print) -> list[Cmd]:
    sys.path.insert(0, str(ROOT / "src"))
    from secondlook.cli import build_parser
    md = RUNBOOK.read_text()
    cmds = extract(md)
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "clips").mkdir(exist_ok=True)
    db = str(tmp / "dry.db")
    problems: list[str] = []
    made = created_paths(md)
    for ln, p in mentioned_paths(md):
        if not (ROOT / p).exists() and p not in made:
            problems.append(f"RUNBOOK.md:{ln}: path {p} does not exist")
    parser = build_parser()
    for c in cmds:
        c.argv = [x.replace("{dataset}", "tests").replace("{run}", "latest") for x in c.argv]
        c.paths = [x for x in c.argv if PATH_RE.match(x)]
        for p in c.paths:
            if not (ROOT / p).exists() and p not in made:
                problems.append(f"RUNBOOK.md:{c.line}: `{c.text}`: path {p} does not exist")
        c.argv = [str(tmp / "trial_plan.csv") if x in made and x.endswith("trial_plan.csv") else x for x in c.argv]
        if (tmp / "trial_plan.csv").exists() is False:
            (tmp / "trial_plan.csv").write_text((ROOT / "config" / "trial_plan.example.csv").read_text())
        try:
            import contextlib
            import io
            with contextlib.redirect_stderr(io.StringIO()) as err:
                parser.parse_args(c.argv)
        except SystemExit:
            problems.append(f"RUNBOOK.md:{c.line}: `{c.text}` does not parse: {err.getvalue().strip().splitlines()[-1]}")
            c.result = "PARSE ERROR"
            continue
        k = key(c.argv)
        if k in PARSE_ONLY:
            c.action, c.result = f"parsed only: {PARSE_ONLY[k]}", "ok"
            continue
        argv = mockify(c.argv, tmp, db)
        c.action = "run: secondlook " + " ".join(argv)
        r = subprocess.run([sys.executable, "-m", "secondlook", *argv], cwd=ROOT, capture_output=True, text=True,
                           timeout=timeout_s, env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home()),
                                                   "SECONDLOOK_OV_CACHE": str(tmp / "ov"), "PYTHONPATH": ""})
        c.result = "ok" if r.returncode == 0 else f"exit {r.returncode}: {(r.stderr or r.stdout).strip()[-300:]}"
        if r.returncode != 0:
            problems.append(f"RUNBOOK.md:{c.line}: `{c.text}` failed ({c.action}): {c.result}")
    for c in cmds:
        out(f"{c.line:4d}  {c.result[:60]:12s}  {c.text}\n        {c.action}")
    if problems:
        raise AssertionError("RUNBOOK dry run:\n" + "\n".join(problems))
    return cmds


if __name__ == "__main__":
    import tempfile
    dry_run(Path(tempfile.mkdtemp(prefix="runbook-dry-")))
