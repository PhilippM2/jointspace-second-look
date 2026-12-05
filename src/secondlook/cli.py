"""Single entry point: `secondlook <command>`.

Commands are registered by small `add_*` functions; each imports its heavy
modules only when it runs, so `secondlook --help` and `doctor` start fast.
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import Callable

COMMANDS: list[Callable[[argparse._SubParsersAction], None]] = []


def command(fn: Callable[[argparse._SubParsersAction], None]) -> Callable:
    COMMANDS.append(fn)
    return fn


def _load(args: argparse.Namespace):
    from .core.config import load_config
    return load_config(args.config)


# ----------------------------------------------------------------------------- doctor
@command
def add_doctor(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("doctor", help="preflight checks (pass/warn/fail with fixes)")
    p.add_argument("--arm", choices=["mock", "sim", "real"], default="mock")
    p.add_argument("--inspect", choices=["auto", "mock", "model"], default="auto")
    p.add_argument("--no-compile", action="store_true", help="skip compiling and warming the models")
    p.add_argument("--pick", choices=["policy", "scripted"], help="pick mode to check the sources for (default pick.mode)")

    def run(a: argparse.Namespace) -> int:
        from .core.doctor import diagnose
        doc = diagnose(a.config, a.arm, a.inspect, compile_models=not a.no_compile, pick=a.pick)
        doc.print(color=sys.stdout.isatty())
        return 1 if doc.failed else 0
    p.set_defaults(func=run)


# ----------------------------------------------------------------------------- run
def add_run_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--arm", choices=["mock", "sim", "real"], default="mock")
    p.add_argument("--pick", choices=["policy", "scripted"], default=None, help="default: pick.mode in cell.yaml")
    p.add_argument("--inspect", choices=["auto", "mock", "model"], default="auto",
                   help="auto = mock inspector with the mock arm, trained models otherwise")
    p.add_argument("--bricks", type=int, default=20)
    p.add_argument("--views", help="comma-separated view names to use, e.g. side or top,side (default: all)")
    p.add_argument("--max-looks", type=int, help="override decision.max_looks")
    p.add_argument("--require-faces", type=int, help="override decision.require_faces")
    p.add_argument("--margin", type=float, help="override decision.uncertain_margin")
    p.add_argument("--seed", type=int, help="override mock.seed")
    p.add_argument("--rule", choices=["per_face_median", "legacy_max"],
                   help="override decision.rule (legacy_max: the seed's max over all looks, BUILD_SPEC 4.2)")
    p.add_argument("--keep-going", action="store_true",
                   help="do not stop the run when a pick fails after the re-grasps (scenes.stop_on_failed_pick: "
                        "false); the seed regression runs this way")
    p.add_argument("--realtime", action="store_true", help="mock arm: moves take real time (live dashboard)")
    p.add_argument("--no-publish", action="store_true", help="do not publish events for the dashboard")
    p.add_argument("--db", help="override logging.db")
    p.add_argument("--notes", help="free text stored with the run")
    from .core.config import SCENARIOS
    p.add_argument("--scenario", choices=list(SCENARIOS),
                   help="scene of every brick (sim: the stand-in sets it up; container: the top look is skipped)")
    p.add_argument("--startup-only", action="store_true",
                   help="build everything, do the first arm action (reset), then stop (startup-bench)")


def apply_overrides(cfg, a: argparse.Namespace):
    from .core.config import _check
    if a.max_looks is not None:
        cfg.decision.max_looks = a.max_looks
    if a.require_faces is not None:
        cfg.decision.require_faces = a.require_faces
    if a.margin is not None:
        cfg.decision.uncertain_margin = a.margin
    if a.seed is not None:
        cfg.mock.seed = a.seed
    if getattr(a, "rule", None):
        cfg.decision.rule = a.rule
    if getattr(a, "keep_going", False):
        cfg.scenes.stop_on_failed_pick = False
    if a.views:
        names = [n.strip() for n in a.views.split(",") if n.strip()]
        cfg.views = [v for v in cfg.views if v.name in names] if names else cfg.views
        for v in cfg.views:                    # naming a view on the command line runs it even if disabled
            v.enabled = True
    _check(cfg)
    return cfg


def options_from(a: argparse.Namespace, kind: str = "run"):
    from .core.runner import RunOptions
    return RunOptions(arm=a.arm, pick=a.pick, inspect=a.inspect, bricks=a.bricks,
                      views=[n.strip() for n in a.views.split(",")] if a.views else None,
                      realtime=a.realtime, publish=not a.no_publish, db=a.db, kind=kind, notes=a.notes,
                      startup_only=getattr(a, "startup_only", False), scenario=getattr(a, "scenario", None))


@command
def add_run(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("run", help="the sorting loop")
    add_run_args(p)

    def run(a: argparse.Namespace) -> int:
        from .core.runner import run as run_cell
        cfg = apply_overrides(_load(a), a)
        run_cell(cfg, options_from(a))
        return 0
    p.set_defaults(func=run)


@command
def add_up(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("up", help="doctor, then the dashboard (separate process) and the robot loop")
    add_run_args(p)
    p.add_argument("--skip-doctor", action="store_true")
    p.add_argument("--no-dash", action="store_true")
    p.add_argument("--autostart", action="store_true", help="start the auto cycle at once (default: wait for Start)")

    def run(a: argparse.Namespace) -> int:
        import subprocess
        import time

        from .core.doctor import diagnose
        from .core.runner import run as run_cell
        if not a.skip_doctor:
            doc = diagnose(a.config, a.arm, a.inspect, compile_models=True, pick=a.pick)
            doc.print(color=sys.stdout.isatty())
            if doc.failed:
                print("doctor failed: fix the FAIL lines above (or pass --skip-doctor to override)")
                return 1
        cfg = apply_overrides(_load(a), a)
        dash = None
        if not a.no_dash:
            # Its own process: if the dashboard dies, the robot loop keeps running.
            dash = subprocess.Popen([sys.executable, "-m", "secondlook", "--config", a.config, "dash"])
            time.sleep(1.5)
            print(f"dashboard: http://{cfg.dashboard.host}:{cfg.dashboard.port}/")
        import signal

        def _term(*_: object) -> None:            # SIGTERM behaves like Ctrl+C: hold the arm, then exit
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, _term)
        opts = options_from(a)
        opts.interactive, opts.wait_start = True, not a.autostart
        if a.arm == "mock":
            opts.realtime = True                  # mock moves take real time so the dashboard can follow
        try:
            run_cell(cfg, opts)
        finally:
            if dash is not None and dash.poll() is None:   # `up` owns the dashboard it started: never orphan it
                dash.terminate()
                try:
                    dash.wait(5)
                except subprocess.TimeoutExpired:
                    dash.kill()
        return 0
    p.set_defaults(func=run)


@command
def add_ladder(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("ladder", help="switch-on ladder L0..L5: apply a level to cell.yaml, or show levels and passes")
    p.add_argument("action", choices=["apply", "status"])
    p.add_argument("level", nargs="?", help="L0..L5 (apply)")
    p.add_argument("--db", help="database with the passes (default: logging.db)")

    def run(a: argparse.Namespace) -> int:
        from .core import ladder
        if a.action == "apply":
            if not a.level:
                print("ladder apply: give a level, e.g. `secondlook ladder apply L0`")
                return 2
            lv = a.level.upper()
            try:
                changes = ladder.apply(a.config, lv)
            except (ladder.LadderError, ValueError, KeyError) as e:
                print(f"not applied: {e}")
                return 1
            print(f"{a.config}: level {lv} ({ladder.describe(lv, _load(a).flow)})")
            for c in changes or ["already at this level, nothing changed"]:
                print(f"  {c}")
            ps = ladder.passes(a.db or _load(a).logging.db)
            prev = ladder.LEVELS[ladder.LEVELS.index(lv) - 1] if lv != "L0" else None
            if prev and not any(p["level"] == prev and p["source"] == "real" for p in ps):
                print(f"WARNING: {prev} has not passed on the real arm. Do not move up a level before the current "
                      f"one has passed (RUNBOOK 'Switch-on ladder').")
            print(f"pass: {ladder.PASS_BRICKS} bricks in a row without error in one run at this level")
            return 0
        cfg = _load(a)
        print("\n".join(ladder.status_lines(cfg, a.db or cfg.logging.db)))
        return 0
    p.set_defaults(func=run)


@command
def add_ctl(sub: argparse._SubParsersAction) -> None:
    from .core.control import COMMANDS
    p = sub.add_parser("ctl", help="send one command to the running loop (same channel and checks as the buttons)")
    p.add_argument("cmd", choices=COMMANDS)
    p.add_argument("--view", help="analyze: the view to score (default: the inspection camera)")
    p.add_argument("--text", help="instruction: the task text")

    def run(a: argparse.Namespace) -> int:
        import json

        from .core.control import request
        cfg = _load(a)
        args = {k: v for k, v in (("view", a.view), ("text", a.text)) if v is not None}
        rep = request(cfg.transport.control, a.cmd, args)
        if rep is None:
            print(f"no robot loop answers on {cfg.transport.control} (is `up` running?)")
            return 1
        print(json.dumps(rep, indent=1))
        return 0 if rep.get("ok") else 1
    p.set_defaults(func=run)


# ----------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="secondlook", description="Second Look inspection cell (team Joint Space)")
    from .core.config import DEFAULT_CONFIG
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help="station config (default: config/cell.yaml, or $SECONDLOOK_CONFIG)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True, metavar="command")
    _register_late()
    for add in COMMANDS:
        add(sub)
    return p


def _register_late() -> None:
    """Import command modules that register themselves (cameras, inspect, arm, eval, dash...)."""
    import importlib
    for mod in ("secondlook.vision.cli", "secondlook.inspect_train.cli", "secondlook.arm.cli",
                "secondlook.eval.cli", "secondlook.dash.cli", "secondlook.studio", "secondlook.sim.cli",
                "secondlook.data.cli"):
        try:
            importlib.import_module(mod)
        except ModuleNotFoundError as e:
            if e.name != mod:
                raise


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from .core.config import ConfigError
    try:
        return int(args.func(args) or 0)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    except (ValueError, RuntimeError, OSError) as e:
        if args.verbose:
            raise
        print(f"error: {type(e).__name__}: {e}  (add -v for the traceback)", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
