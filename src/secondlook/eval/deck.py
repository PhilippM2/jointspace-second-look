"""`secondlook deck`: one self-contained HTML deck from a report folder and a clips folder.

    secondlook deck --report reports --clips clips --out deck.html

Everything is embedded (charts as PNG data, clips as MP4 data), so the one file can be opened offline or
mailed. Arrow keys / Page keys / Space move between slides; F toggles full screen; Home/End jump.
Numbers come from the report's JSON (`secondlook report` writes them); a number the report does not have is
shown as "not measured". Slides built from mock data carry a MOCK DATA badge.

Clips: a file is shown on the slide whose key starts its name: title, problem, handling, second_look, live,
scenario, chips, data, limits, next (e.g. `live_run3.mp4`, `second_look.mov`); any other clip goes to "live".
HEVC clips are converted to H.264 with ffmpeg when it is installed (cached next to the output); without
ffmpeg they are embedded as they are, with a note that some browsers cannot play HEVC.
"""
from __future__ import annotations

import base64
import html
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

SLIDES = ["title", "problem", "handling", "second_look", "live", "scenario", "chips", "data", "limits", "next"]
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm"}


def _load(report: Path, name: str) -> Optional[Any]:
    p = report / name
    try:
        return json.loads(p.read_text()) if p.is_file() else None
    except ValueError:
        return None


def pct(r: Optional[dict]) -> str:
    """A Wilson rate dict as '83% (20/24)', or 'not measured'."""
    if not r or not r.get("n"):
        return "not measured"
    return f"{r['p']:.0%} ({r['k']}/{r['n']})"


def ci(r: Optional[dict]) -> str:
    if not r or not r.get("n"):
        return ""
    return f"95% CI {r['lo']:.0%}–{r['hi']:.0%}"


def _png(report: Path, name: str) -> Optional[str]:
    p = report / f"{name}.png"
    if not p.is_file():
        return None
    if "no_data" in (_load(report, f"{name}.json") or {}):
        return None                                   # a "not measured" placeholder: say it in text instead
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def codec(path: Path) -> Optional[str]:
    if not shutil.which("ffprobe"):
        return None
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name",
                        "-of", "default=nw=1:nk=1", str(path)], capture_output=True, text=True)
    return r.stdout.strip() or None


def prepare_clip(path: Path, cache: Path) -> tuple[Path, str]:
    """(file to embed, note). HEVC -> H.264 when ffmpeg exists."""
    c = codec(path)
    if c not in ("hevc", "h265"):
        return path, ""
    if not shutil.which("ffmpeg"):
        return path, "HEVC clip (ffmpeg not installed): some browsers cannot play it"
    cache.mkdir(parents=True, exist_ok=True)
    out = cache / (path.stem + ".h264.mp4")
    if not out.is_file() or out.stat().st_mtime < path.stat().st_mtime:
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-c:a", "aac", str(out)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            return path, f"HEVC clip; conversion failed: {r.stderr.strip()[-200:]}"
    return out, "converted from HEVC to H.264"


def clips_by_slide(clips: Optional[Path], cache: Path) -> dict[str, list[tuple[str, str, str]]]:
    """{slide: [(name, data URI, note)]}"""
    out: dict[str, list] = {}
    if not clips or not clips.is_dir():
        return out
    for f in sorted(clips.iterdir()):
        if f.suffix.lower() not in VIDEO_EXT:
            continue
        key = next((s for s in SLIDES if f.stem.lower().startswith(s)), "live")
        src, note = prepare_clip(f, cache)
        uri = "data:video/mp4;base64," + base64.b64encode(src.read_bytes()).decode()
        out.setdefault(key, []).append((f.name, uri, note))
    return out


# ------------------------------------------------------------------ html pieces
def esc(s: Any) -> str:
    return html.escape(str(s))


def stat(label: str, value: str, sub: str = "") -> str:
    cls = " nm" if value == "not measured" else ""
    return (f'<div class="stat"><div class="v{cls}">{esc(value)}</div><div class="l">{esc(label)}</div>'
            + (f'<div class="s">{esc(sub)}</div>' if sub else "") + "</div>")


def img(uri: Optional[str], alt: str, why: str = "not measured") -> str:
    if uri:
        return f'<figure><img src="{uri}" alt="{esc(alt)}"><figcaption>{esc(alt)}</figcaption></figure>'
    why = why.replace("not measured: ", "")
    return f'<figure class="empty"><div>{esc(alt)}<br><b>not measured</b><br><small>{esc(why)}</small></div></figure>'


def videos(items: list) -> str:
    return "".join(f'<figure class="clip"><video src="{u}" controls muted loop playsinline preload="metadata"></video>'
                   f'<figcaption>{esc(n)}{" · " + esc(note) if note else ""}</figcaption></figure>'
                   for n, u, note in items)


def slide(key: str, title: str, body: str, mock: bool = False, kicker: str = "") -> str:
    badge = '<span class="badge">MOCK DATA</span>' if mock else ""
    return (f'<section class="slide" id="{key}" data-key="{key}"><header><span class="k">{esc(kicker)}</span>'
            f'<h2>{esc(title)}</h2>{badge}</header><div class="body">{body}</div></section>')


CSS = """
:root{--bg:#0f1720;--panel:#16212c;--ink:#eef3f7;--ink2:#9fb0bf;--acc:#f2b134;--good:#4cc38a;--bad:#ef6b5b;--line:#263544}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:#000;color:var(--ink);
font-family:"Inter","Segoe UI",system-ui,sans-serif}
#stage{position:fixed;inset:0;display:flex;align-items:center;justify-content:center}
.slide{position:absolute;width:1600px;height:900px;background:var(--bg);display:none;flex-direction:column;
padding:56px 72px 48px;transform-origin:center center;overflow:hidden}
.slide.on{display:flex}
.slide header{display:flex;align-items:baseline;gap:18px;border-bottom:2px solid var(--line);padding-bottom:14px;margin-bottom:28px}
.slide header .k{color:var(--acc);font-weight:700;letter-spacing:.12em;text-transform:uppercase;font-size:18px;min-width:40px}
.slide h2{margin:0;font-size:46px;font-weight:700;letter-spacing:-.01em}
.badge{margin-left:auto;border:2px solid var(--acc);color:var(--acc);font-weight:800;padding:4px 12px;border-radius:6px;font-size:18px}
.body{flex:1;display:flex;gap:36px;min-height:0}
.col{flex:1;display:flex;flex-direction:column;gap:20px;min-width:0}
.stats{display:grid;grid-template-columns:repeat(2,1fr);gap:18px}
.stats.three{grid-template-columns:repeat(3,1fr)}
.stat{background:var(--panel);border-radius:14px;padding:20px 24px;border-left:6px solid var(--acc)}
.stat .v{font-size:44px;font-weight:800;line-height:1.1}.stat .v.nm{font-size:26px;color:var(--ink2);font-weight:600}
.stat .l{color:var(--ink2);font-size:20px;margin-top:6px}.stat .s{color:var(--ink2);font-size:15px;margin-top:2px}
p,li{font-size:26px;line-height:1.45;color:var(--ink)}ul{margin:0;padding-left:28px}li{margin:6px 0}
.muted{color:var(--ink2)}
figure{margin:0;display:flex;flex-direction:column;min-height:0;flex:1}
figure img{max-width:100%;max-height:100%;object-fit:contain;background:#fff;border-radius:10px}
figure.empty{border:2px dashed var(--line);border-radius:12px;align-items:center;justify-content:center;
text-align:center;color:var(--ink2);font-size:22px;padding:20px}
figcaption{color:var(--ink2);font-size:15px;margin-top:6px}
video{width:100%;max-height:560px;background:#000;border-radius:10px}
.flow{display:flex;gap:14px;align-items:stretch}
.step{flex:1;background:var(--panel);border-radius:14px;padding:18px;border-top:6px solid var(--acc)}
.step b{display:block;font-size:24px;margin-bottom:8px}.step span{color:var(--ink2);font-size:18px;line-height:1.35}
.step.good{border-top-color:var(--good)}.step.bad{border-top-color:var(--bad)}
table{border-collapse:collapse;width:100%;font-size:21px}th,td{text-align:left;padding:10px 12px;border-bottom:1px solid var(--line)}
th{color:var(--ink2);font-weight:600}td.nm{color:var(--ink2)}
.title{justify-content:center}.title h1{font-size:110px;margin:0;letter-spacing:-.03em}
.title .sub{font-size:36px;color:var(--ink2);margin-top:12px}.title .line{width:180px;height:8px;background:var(--acc);margin:36px 0}
#bar{position:fixed;bottom:10px;right:16px;color:#7d8b97;font:14px system-ui;z-index:9}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:20px;flex:1;min-height:0}
"""

JS = """
const S=[...document.querySelectorAll('.slide')];let i=0;
function fit(){const k=Math.min(innerWidth/1600,innerHeight/900);S.forEach(s=>s.style.transform=`scale(${k})`)}
function show(n){i=Math.max(0,Math.min(S.length-1,n));S.forEach((s,j)=>s.classList.toggle('on',j===i));
 document.getElementById('bar').textContent=`${i+1} / ${S.length}  ·  ←/→ move  ·  F full screen`;
 history.replaceState(null,'','#'+S[i].id);S.forEach((s,j)=>s.querySelectorAll('video').forEach(v=>{if(j!==i)v.pause()}))}
addEventListener('keydown',e=>{
 if(['ArrowRight','PageDown',' ','ArrowDown'].includes(e.key)){show(i+1);e.preventDefault()}
 else if(['ArrowLeft','PageUp','ArrowUp'].includes(e.key)){show(i-1);e.preventDefault()}
 else if(e.key==='Home')show(0);else if(e.key==='End')show(S.length-1);
 else if(e.key==='f'||e.key==='F'){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen()}});
addEventListener('resize',fit);fit();
const h=location.hash.slice(1);show(Math.max(0,S.findIndex(s=>s.id===h)));
"""


def build_deck(report: str, clips: Optional[str], out: str, title: str = "Second Look",
               subtitle: str = "A robot cell that inspects every brick twice") -> Path:
    rep = Path(report)
    meta = _load(rep, "report_meta.json") or {}
    acc = _load(rep, "01_sorting_accuracy.json") or {}
    two = _load(rep, "06_one_vs_second_look.json") or {}
    scen = _load(rep, "scenarios.json") or {"rows": []}
    ledger = _load(rep, "ledger.json") or []
    pick = _load(rep, "07_pick_vs_demos.json") or {}
    stages = (_load(rep, "09_time_per_stage.json") or {})
    nm = meta.get("not_measured") or {}
    mock = bool(meta.get("mock"))
    outp = Path(out)
    cl = clips_by_slide(Path(clips) if clips else None, outp.parent / (outp.stem + "_clips"))
    cyc = (meta.get("cycle_s") or {}).get("median")
    cyc_s = f"{cyc:.1f} s" if cyc is not None else "not measured"
    one, sec = two.get("one_look") or {}, two.get("second_look") or {}
    s = []
    # 1 title
    s.append(f'<section class="slide title" id="title" data-key="title"><div class="line"></div><h1>{esc(title)}</h1>'
             f'<div class="sub">{esc(subtitle)}</div><div class="line"></div>'
             f'<p class="muted">Run {esc(meta.get("run") or "not measured")} · {esc(meta.get("bricks", "not measured"))} '
             f'bricks · report {esc(meta.get("generated") or "")}{" · MOCK DATA" if mock else ""}</p>'
             f'{videos(cl.get("title", []))}</section>')
    # 2 problem
    s.append(slide("problem", "One look misses what it cannot see", (
        '<div class="col"><ul><li>A brick has six faces; a fixed camera sees one or two of them.</li>'
        '<li>A mark on the underside or the far side passes a single-view check.</li>'
        '<li>People re-checking by hand are slow, and they tire.</li>'
        '<li>Our cell picks the brick up and shows the camera every face that matters, then decides.</li></ul></div>'
        f'<div class="col"><div class="stats">{stat("defects caught with one look", pct(one.get("recall")), ci(one.get("recall")))}'
        f'{stat("escaped with one look", pct(one.get("escaped")), ci(one.get("escaped")))}</div>'
        f'{videos(cl.get("problem", []))}</div>'), mock, "01"))
    # 3 handling
    flow = "".join(f'<div class="step{c}"><b>{esc(a)}</b><span>{esc(b)}</span></div>' for a, b, c in [
        ("Top look", "studs face, before the pick", ""), ("Pick", "scripted or learned policy", ""),
        ("Grasp check", "gripper closed on something?", ""), ("Side looks", "wrist rolls 180° between faces", ""),
        ("Decide", "per face: median of its looks; unsure → look again", ""),
        ("Good bowl", "every required face clean", " good"), ("Reject bowl", "any face defective or unsure", " bad")])
    st = stages.get("stages") or {}
    pick_s = f"{st['pick']['median']:.1f} s" if st.get("pick") else "not measured"
    s.append(slide("handling", "How a brick is handled", (
        f'<div class="col"><div class="flow">{flow}</div><div class="stats three">'
        f'{stat("median cycle per brick", cyc_s)}'
        f'{stat("pick (median)", pick_s)}'
        f'{stat("bricks in this run", str(meta.get("bricks", "not measured")))}</div>'
        f'{videos(cl.get("handling", []))}</div>'), mock, "02"))
    # 4 second look
    s.append(slide("second_look", "The second look", (
        f'<div class="col"><div class="stats">{stat("defects caught, one look", pct(one.get("recall")), ci(one.get("recall")))}'
        f'{stat("defects caught, second look", pct(sec.get("recall")), ci(sec.get("recall")))}'
        f'{stat("false rejects, one look", pct(one.get("false_reject")))}'
        f'{stat("false rejects, second look", pct(sec.get("false_reject")))}</div>'
        f'<p class="muted">Same bricks, same run: the one-look verdict is what the cell would have said after its first look.</p>'
        f'{videos(cl.get("second_look", []))}</div>'
        f'<div class="col">{img(_png(rep, "06_one_vs_second_look"), "One look vs second look", nm.get("06_one_vs_second_look", ""))}</div>'),
        mock, "03"))
    # 5 live results
    s.append(slide("live", "Live results", (
        f'<div class="col"><div class="stats">{stat("sorting accuracy", pct(acc.get("accuracy")), ci(acc.get("accuracy")))}'
        f'{stat("defects caught", pct(acc.get("recall")), ci(acc.get("recall")))}'
        f'{stat("escaped defects", pct(acc.get("escaped")), ci(acc.get("escaped")))}'
        f'{stat("false rejects", pct(acc.get("false_reject")), ci(acc.get("false_reject")))}'
        f'{stat("median cycle", cyc_s)}{stat("energy per brick", meta.get("energy_per_brick") or "not measured")}</div></div>'
        f'<div class="col">{videos(cl.get("live", [])) or img(_png(rep, "01_sorting_accuracy"), "Sorting accuracy")}</div>'),
        mock, "04"))
    # 6 per scenario
    rows = "".join(f'<tr><td>{esc(r["scenario"])}</td><td class="{"nm" if not r["accuracy"] else ""}">{esc(pct(r["accuracy"]))}</td>'
                   f'<td class="{"nm" if not r["pick"] else ""}">{esc(pct(r["pick"]))}</td><td>{r["top_skipped"]}</td></tr>'
                   for r in scen.get("rows", []))
    table = (f'<table><tr><th>scenario</th><th>sorting accuracy</th><th>pick success</th><th>top look skipped</th></tr>{rows}</table>'
             if rows else '<p class="muted">Per scenario: not measured (no trial plan with a scenario column was run).</p>')
    s.append(slide("scenario", "Per scenario", f'<div class="col">{table}</div>'
                   + (f'<div class="col">{videos(cl["scenario"])}</div>' if cl.get("scenario") else ""),
                   bool(scen.get("mock")), "05"))
    # 7 chips
    s.append(slide("chips", "Which chip runs what", (
        '<div class="grid2">'
        + img(_png(rep, "10_device_precision"), "Latency per device and model", nm.get("10_device_precision", ""))
        + img(_png(rep, "11_latency_distribution"), "Latency distribution", nm.get("11_latency_distribution", ""))
        + img(_png(rep, "17_alone_vs_policy"), "Alone vs while the policy runs", nm.get("17_alone_vs_policy", ""))
        + img(_png(rep, "12_energy_per_inference"), "Energy per inference", nm.get("12_energy_per_inference", ""))
        + '</div>' + (f'<div class="col" style="flex:.6">{videos(cl["chips"])}</div>' if cl.get("chips") else "")),
        False, "06"))
    # 8 data and ledger
    def lrow(r: dict) -> str:
        mix = ", ".join(f"{k} {v}" for k, v in json.loads(r.get("scenario_mix") or "{}").items()) or "not measured"
        dur = f"{r['duration_s'] / 60:.0f} min" if r.get("duration_s") is not None else "not measured"
        loss = f"{r['final_loss']:.3f}" if r.get("final_loss") is not None else "not measured"
        succ = f"{r['success_k']}/{r['success_n']}" if r.get("success_n") else "not measured"
        return "<tr>" + "".join(f"<td>{esc(v)}</td>" for v in (r.get("policy"), r.get("episode_count"), mix, dur,
                                                                loss, succ)) + "</tr>"
    lrows = "".join(lrow(r) for r in ledger)
    ltable = (f'<table><tr><th>policy</th><th>demos</th><th>scenario mix</th><th>training</th><th>final loss</th>'
              f'<th>success</th></tr>{lrows}</table>' if lrows else
              '<p class="muted">Training ledger: no runs recorded (not measured).</p>')
    chart = _png(rep, "18_ledger_success_vs_demos") or _png(rep, "07_pick_vs_demos")
    s.append(slide("data", "Data and training", (
        f'<div class="col"><p>180 demos planned over seven scenarios, one third under dimmed light; every recording is '
        f'checked with <code>dataset check</code> before training.</p>{ltable}</div>'
        f'<div class="col">{img(chart, "Pick success against demos", nm.get("18_ledger_success_vs_demos", ""))}</div>'),
        bool(pick.get("source") == "mock" and not _png(rep, "18_ledger_success_vs_demos")), "07"))
    # 9 limits
    items = "".join(f"<li><b>{esc(k.split('_', 1)[1].replace('_', ' '))}</b>: {esc(v.replace('not measured: ', ''))}</li>"
                    for k, v in nm.items())
    s.append(slide("limits", "Limits", (
        '<div class="col"><ul><li>Defects in the evaluation are marker marks on real bricks; '
        'scratches finer than the camera resolves are not tested.</li>'
        '<li>Some numbers are not measured yet:</li></ul>'
        f'<ul class="muted" style="font-size:20px">{items or "<li>none</li>"}</ul></div>'), False, "08"))
    # 10 next
    s.append(slide("next", "What is next", (
        '<div class="col"><ul><li>More demos where the policy fails most (per-scenario table).</li>'
        '<li>Move inspection to the chip with the lowest latency while the policy runs.</li>'
        '<li>Detect-and-pick for bricks anywhere on the table.</li>'
        '<li>Calibrate the scene check thresholds on the event lighting over a full day.</li></ul>'
        f'{videos(cl.get("next", []))}</div>'), False, "09"))
    doc = ("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"><title>" + esc(title) + "</title>"
           "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><style>" + CSS + "</style></head>"
           "<body><div id=\"stage\">" + "".join(s) + "</div><div id=\"bar\"></div><script>" + JS + "</script></body></html>")
    outp.write_text(doc)
    return outp
