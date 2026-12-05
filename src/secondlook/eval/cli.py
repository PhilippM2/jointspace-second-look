"""`secondlook eval sort|policy` and `secondlook report`."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..cli import _load, add_run_args, apply_overrides, command, options_from


@command
def add_eval(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("eval", help="scored trials following a trial plan")
    es = p.add_subparsers(dest="eval_cmd", required=True, metavar="kind")
    s = es.add_parser("sort", help="full sorting cycle per trial, truth from the plan")
    add_run_args(s)
    s.add_argument("--plan", required=True)
    pp = es.add_parser("policy", help="pick-and-present success per policy checkpoint")
    pp.add_argument("--plan", required=True)
    pp.add_argument("--arm", choices=["mock", "sim", "real"], default="mock")
    pp.add_argument("--checkpoint", required=True, help="name of the policy checkpoint/export")
    pp.add_argument("--demos", required=True, help="demo count, or a comma list in mock mode (25,50,100)")
    pp.add_argument("--db")
    pp.add_argument("--seed", type=int, default=0)

    def run(a: argparse.Namespace) -> int:
        from .trials import eval_policy, eval_sort
        cfg = _load(a)
        if a.eval_cmd == "sort":
            cfg = apply_overrides(cfg, a)
            eval_sort(cfg, a.plan, options_from(a, kind="eval_sort"))
            return 0
        demos = [int(x) for x in a.demos.split(",")]
        if len(demos) > 1 and a.arm != "mock":
            raise SystemExit("one --demos value per real checkpoint")
        if a.arm != "mock" and a.checkpoint and cfg.pick.policy_export is None:
            raise SystemExit("set pick.policy_export in cell.yaml to the checkpoint's export directory")
        for d in demos:
            res = eval_policy(cfg, a.plan, a.arm, a.checkpoint if len(demos) == 1 else f"{a.checkpoint}-{d}", d,
                              a.db or cfg.logging.db, a.seed)
            ok = sum(r["success"] for r in res)
            if a.arm != "mock":
                from . import ledger
                rid = ledger.record_success(a.db or cfg.logging.db, cfg.pick.policy_export, a.checkpoint, res)
                print(f"training ledger: " + (f"#{rid} updated" if rid else "no matching run (export path or "
                                              f"model name {a.checkpoint!r}); success not stored in the ledger"))
            print(f"{a.checkpoint} ({d} demos): {ok}/{len(res)} presented"
                  + ("   [MOCK DATA: invented success model]" if a.arm == "mock" else ""))
        return 0
    p.set_defaults(func=run)


@command
def add_report(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("report", help="build every chart, JSON data and summary.md from the database")
    p.add_argument("--db")
    p.add_argument("--run", help="eval_sort run ID (default: the latest)")
    p.add_argument("--out", default="reports")

    def run(a: argparse.Namespace) -> int:
        from .report import build_report
        cfg = _load(a)
        out = build_report(a.db or cfg.logging.db, a.out, a.run, cfg)
        print(f"report written to {out}/ (summary.md, *.png, *.json)")
        return 0
    p.set_defaults(func=run)


@command
def add_startup_bench(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("startup-bench", help="start-to-first-action time, cold and with the model cache")
    p.add_argument("--arm", choices=["mock", "sim", "real"], default="mock",
                   help="real: each run does the reset procedure (the arm moves home)")
    p.add_argument("--inspect", choices=["mock", "model"], default="model")
    p.add_argument("--runs", type=int, default=3, help="runs per state (cold, cached)")
    p.add_argument("--views", help="comma-separated views (default: every enabled view)")
    p.add_argument("--frames", help="image folder to use as every view's camera (bench away from the cell)")
    p.add_argument("--db", help="where to store the results (default logging.db)")
    p.add_argument("--work", help="folder for the cold caches (default: a new temp folder)")

    def run(a: argparse.Namespace) -> int:
        from .startup import run_bench
        cfg = _load(a)
        print(f"start to first action: {a.runs} cold + {a.runs} cached runs, arm {a.arm}, inspect {a.inspect}")
        run_bench(a.config, a.arm, a.inspect, a.runs, a.views, a.frames, a.db or cfg.logging.db, a.work)
        return 0
    p.set_defaults(func=run)


@command
def add_deck(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("deck", help="one self-contained HTML slide deck from a report folder and a clips folder")
    p.add_argument("--report", default="reports", help="folder written by `secondlook report`")
    p.add_argument("--clips", help="folder of video clips (name starts with the slide key, see docs)")
    p.add_argument("--out", default="reports/deck.html")
    p.add_argument("--title", default="Second Look")

    def run(a: argparse.Namespace) -> int:
        from .deck import build_deck
        if not (Path(a.report) / "report_meta.json").is_file():
            raise SystemExit(f"{a.report}: no report_meta.json; run `secondlook report --out {a.report}` first")
        out = build_deck(a.report, a.clips, a.out, a.title)
        print(f"deck written to {out} ({out.stat().st_size / 1e6:.1f} MB); arrow keys move, F full screen")
        return 0
    p.set_defaults(func=run)


@command
def add_pack(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("pack", help="submission zip: report, charts, summary, DB export, deck, README, PREPARED.md")
    p.add_argument("--out", default="submission/secondlook_submission.zip")
    p.add_argument("--report", default="reports", help="report folder (built first if empty)")
    p.add_argument("--deck", help="deck HTML (default <report>/deck.html; built first if missing)")
    p.add_argument("--clips", help="clips folder for a deck that still has to be built")
    p.add_argument("--db")
    p.add_argument("--cutoff", default="2026-12-04 22:00", help="prepared before / built after (local time)")

    def run(a: argparse.Namespace) -> int:
        from .pack import build_pack
        build_pack(_load(a), a.out, a.report, a.deck, a.clips, a.db, a.cutoff)
        return 0
    p.set_defaults(func=run)


@command
def add_loadbench(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("loadbench", help="control-loop timing with the front end closed and open, models off and on")
    p.add_argument("--arm", choices=["sim", "real", "fake"], default="fake",
                   help="fake: in-process robot, no hardware (default); real moves the arm home <-> inspect")
    p.add_argument("--seconds", type=float, default=20.0, help="per case (default 20)")
    p.add_argument("--policy", help="policy export to time (default: pick.policy_export)")
    p.add_argument("--policy-device", help="device for the policy (default: pick.policy_device)")
    p.add_argument("--page", default="/", help="front-end page the headless browser shows (default /)")
    p.add_argument("--port", type=int, help="dashboard port for the open cases (default: dashboard.port)")
    p.add_argument("--db", help="store the four rows here (default: logging.db)")
    p.add_argument("--cases", default="all", help="all, or e.g. closed-off,open-on")
    p.add_argument("--case", help=argparse.SUPPRESS)          # internal: one case in this process
    p.add_argument("--json", help=argparse.SUPPRESS)

    def run(a: argparse.Namespace) -> int:
        import json
        import subprocess
        import sys
        import tempfile

        from .loadbench import CASES, FrontEnd, compare, run_case, store
        cfg = _load(a)
        if a.policy_device:
            cfg.pick.policy_device = a.policy_device
        if a.case:
            fe, m = a.case.split("-")
            out = run_case(cfg, a.arm, m, a.seconds, a.policy)
            out.update(front_end=fe, models=m, arm=a.arm, seconds=a.seconds)
            Path(a.json).write_text(json.dumps(out))
            return 0
        if a.arm == "real":
            print("REMINDER: the arm moves home <-> inspect for the whole bench. Keep a hand on the power switch.")
        want = CASES if a.cases == "all" else [tuple(c.split("-")) for c in a.cases.split(",")]
        port = a.port or cfg.dashboard.port
        db = a.db or cfg.logging.db
        results: dict = {}
        tmp = Path(tempfile.mkdtemp(prefix="loadbench-"))
        for fe in ("closed", "open"):
            cases = [c for c in want if c[0] == fe]
            if not cases:
                continue
            front = FrontEnd(a.config, port, a.page) if fe == "open" else None
            try:
                for _, m in cases:
                    j = tmp / f"{fe}-{m}.json"
                    print(f"case front end {fe}, models {m}: {a.seconds:.0f} s ...", flush=True)
                    cmd = [sys.executable, "-m", "secondlook", "--config", a.config, "loadbench", "--arm", a.arm,
                           "--seconds", str(a.seconds), "--case", f"{fe}-{m}", "--json", str(j)]
                    if a.policy:
                        cmd += ["--policy", a.policy]
                    if a.policy_device:
                        cmd += ["--policy-device", a.policy_device]
                    r = subprocess.run(cmd, timeout=a.seconds + 180)
                    if r.returncode != 0 or not j.exists():
                        print(f"  case failed (exit {r.returncode}): not measured")
                        continue
                    res = json.loads(j.read_text())
                    if front is not None:
                        res["front_end_detail"] = front.note
                    res["page"] = a.page if fe == "open" else None
                    results[(fe, m)] = res
                    store(db, f"front end {fe}, models {m}" + (f", page {a.page}" if fe == "open" else ""), res)
                    for n in res.get("notes") or []:
                        print(f"  note: {n}")
            finally:
                if front is not None:
                    front.close()
        print()
        print("\n".join(compare(results)))
        print(f"\nstored in {db} (table loop_timing, kind loadbench)")
        return 0
    p.set_defaults(func=run)


@command
def add_milestone(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("milestone", help="store or list snapshots of the measured numbers (before/after optimizations)")
    p.add_argument("action", choices=["add", "list"])
    p.add_argument("name", nargs="?", help="add: the milestone's name, e.g. \"baseline\"")
    p.add_argument("--db", help="database (default: logging.db)")
    p.add_argument("--json", action="store_true", help="list: print every snapshot as JSON")

    def run(a: argparse.Namespace) -> int:
        import json

        from . import milestones as M
        db = a.db or _load(a).logging.db
        if a.action == "add":
            if not a.name:
                print('milestone add: give a name, e.g. `secondlook milestone add "baseline"`')
                return 2
            snap = M.add(db, a.name)
            v = M.values(snap)
            print(f"milestone {a.name!r} stored in {db}")
            for key, label, _ in M.MEASURES:
                print(f"  {label:<46} {M._fmt(key, v[key])}")       # noqa: SLF001
            for k, why in snap["not_measured"].items():
                print(f"  not measured ({k}): {why}")
            return 0
        ms = M.rows(db)
        if a.json:
            print(json.dumps(ms, indent=1, default=float))
            return 0
        if not ms:
            print(f'no milestones in {db}: `secondlook milestone add "baseline"`')
            return 0
        print("\n".join(M.table(ms)))
        if len(ms) > 1:
            print()
            for key, label, _ in M.MEASURES:
                c = M.change(ms, key)
                if c["n"] >= 2:
                    print(f"{label}: {M._fmt(key, c['start'])} ({c['start_name']}) -> {M._fmt(key, c['latest'])} "  # noqa: SLF001
                          f"({c['latest_name']}), change {c['change']:+.2f}")
        return 0
    p.set_defaults(func=run)
