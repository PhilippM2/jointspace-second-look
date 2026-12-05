"""`secondlook pack`: the submission zip.

    secondlook pack --out submission.zip [--report reports] [--deck reports/deck.html] [--clips clips]

Contents: README.md, PREPARED.md, report/ (summary.md, every chart PNG and its JSON), deck.html, and db/
(the whole database as an SQL dump plus one CSV per table). The report and the deck are built first when the
folders do not have them yet. PREPARED.md lists, from the git history, what was committed before the cutoff
(default Friday 2026-12-04 22:00 local time: prepared before the event) and what after (built at the event),
and whether the working tree had uncommitted changes when the pack was made.
"""
from __future__ import annotations

import csv
import io
import sqlite3
import subprocess
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Optional

CUTOFF = "2026-12-04 22:00"


def git_log(repo: str = ".") -> list[dict]:
    fmt = "%H%x1f%h%x1f%aI%x1f%s"
    r = subprocess.run(["git", "-C", repo, "log", f"--format={fmt}", "--shortstat"], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git log failed: {r.stderr.strip()}")
    out: list[dict] = []
    for line in r.stdout.splitlines():
        if "\x1f" in line:
            h, short, date, subj = line.split("\x1f", 3)
            out.append({"hash": h, "short": short, "date": date, "subject": subj, "stat": ""})
        elif line.strip() and out:
            out[-1]["stat"] = line.strip()
    return out


def prepared_md(commits: list[dict], cutoff: str = CUTOFF, dirty: Optional[str] = None) -> str:
    cut = datetime.fromisoformat(cutoff)
    if cut.tzinfo is None:
        cut = cut.astimezone()                       # local time of the machine making the pack
    before = [c for c in commits if datetime.fromisoformat(c["date"]) < cut]
    after = [c for c in commits if datetime.fromisoformat(c["date"]) >= cut]

    def rows(cs: list[dict]) -> list[str]:
        if not cs:
            return ["None."]
        return ["| date | commit | what | size |", "|---|---|---|---|"] + [
            f"| {datetime.fromisoformat(c['date']).strftime('%a %d %b %H:%M')} | `{c['short']}` | "
            f"{c['subject'].replace('|', '/')} | {c['stat']} |" for c in reversed(cs)]
    md = ["# What was prepared and what was built at the event", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M %Z')} from `git log`. Cutoff: {cut.strftime('%a %d %b %Y %H:%M %Z')}.",
          "", f"- Committed before the cutoff (prepared): **{len(before)}** commits",
          f"- Committed after the cutoff (at the event): **{len(after)}** commits"]
    md += [f"- Uncommitted changes when this pack was made: {dirty}" if dirty else
           "- Uncommitted changes when this pack was made: none"]
    md += ["", "## After the cutoff (at the event)", ""] + rows(after)
    md += ["", "## Before the cutoff (prepared)", ""] + rows(before) + [""]
    return "\n".join(md)


def db_export(db: str) -> dict[str, bytes]:
    """{path in zip: bytes}: an SQL dump and one CSV per table."""
    con = sqlite3.connect(db)
    out = {"db/secondlook.sql": "\n".join(con.iterdump()).encode()}
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        cur = con.execute(f'SELECT * FROM "{t}"')
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow([d[0] for d in cur.description])
        w.writerows(cur)
        out[f"db/{t}.csv"] = buf.getvalue().encode()
    con.close()
    return out


def build_pack(cfg, out: str, report: str = "reports", deck: Optional[str] = None, clips: Optional[str] = None,
               db: Optional[str] = None, cutoff: str = CUTOFF, repo: str = ".", say=print) -> Path:
    db = db or cfg.logging.db
    rep = Path(report)
    if not (rep / "summary.md").is_file() or not (rep / "report_meta.json").is_file():
        from .report import build_report
        say(f"building the report into {rep}/")
        build_report(db, str(rep), None, cfg)
    deck_p = Path(deck) if deck else rep / "deck.html"
    if not deck_p.is_file():
        from .deck import build_deck
        say(f"building the deck {deck_p}")
        build_deck(str(rep), clips, str(deck_p))
    st = subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True, text=True).stdout
    dirty = f"{len(st.splitlines())} files (`git status`)" if st.strip() else None
    prep = prepared_md(git_log(repo), cutoff, dirty)
    outp = Path(out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    (outp.parent / "PREPARED.md").write_text(prep)
    with zipfile.ZipFile(outp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(Path(repo) / "README.md", "README.md")
        z.writestr("PREPARED.md", prep)
        for f in sorted(rep.iterdir()):
            if f.is_file() and f.suffix in (".png", ".json", ".md"):
                z.write(f, f"report/{f.name}")
        z.write(deck_p, "deck.html")
        for name, data in db_export(db).items():
            z.writestr(name, data)
    say(f"pack written to {outp} ({outp.stat().st_size / 1e6:.1f} MB); PREPARED.md next to it")
    return outp
