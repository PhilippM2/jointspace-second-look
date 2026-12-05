"""`secondlook loadbench`: loop timing with the front end closed and open, models off and on (job B 2).

Four cases, each in its own process, each `--seconds` long:
    front end closed | open      open = the dashboard server plus a headless Chrome showing it (--page)
  x models off      | on        on   = every view's OpenVINO inspector back-to-back on its own camera, and
                                       the policy IR (pick.policy_export, else --policy) back-to-back
In every case the real control loop runs: RobotArm moves home <-> inspect at arm.control_hz (sim arm, or
`--arm fake`: an in-process robot that follows commands, so the loop runs with no hardware), telemetry and
camera frames are published to the front end exactly as in a run (ZeroMQ, FramePublisher), and the cameras
are read at the loop's look rate (every 0.25 s) when the models are off.

Reported per case (core/looptiming.py): control period median / p99 / max, frame age per camera, dropped
frames per camera, policy latency; and the change against front end closed, models off (control period) and
front end closed, models on (policy latency). Rows are stored in the loop_timing table (kind "loadbench").
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

CASES = [("closed", "off"), ("closed", "on"), ("open", "off"), ("open", "on")]


class FakeRobot:
    """In-process stand-in for the arm: follows each command with a first-order lag (no hardware)."""
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

    def __init__(self, q0: list[float]) -> None:
        self.q = np.asarray(q0, float)

    def connect(self) -> None: ...

    def disconnect(self) -> None: ...

    def is_connected(self) -> bool:
        return True

    def get_observation(self) -> Any:
        from types import SimpleNamespace
        return SimpleNamespace(joint_positions=self.q.copy())

    def send_action(self, action: Any, *, goal_time: float = 0.1) -> None:
        self.q = self.q + 0.6 * (np.asarray(action, float) - self.q)


def _policy_runner(cfg: Any, export: Optional[str]) -> tuple[Optional[Any], str]:
    """(infer() -> seconds, note). The policy IR with random inputs of its declared shapes."""
    path = export or cfg.pick.policy_export
    if not path:
        return None, "policy latency not measured: no policy export (pick.policy_export or --policy)"
    xml = next(iter(sorted(Path(path).glob("exports/openvino/*.xml"))), None) or \
        next(iter(sorted(Path(path).glob("*.xml"))), None)
    if xml is None:
        return None, f"policy latency not measured: no OpenVINO IR under {path}"
    import openvino as ov
    core = ov.Core()
    dev = (cfg.pick.policy_device or "CPU").upper()
    try:
        cm = core.compile_model(core.read_model(str(xml)), dev)
    except Exception as e:  # noqa: BLE001
        return None, f"policy latency not measured: {xml.name} does not compile on {dev}: {str(e).splitlines()[0][:120]}"
    req = cm.create_infer_request()
    rng = np.random.default_rng(0)
    feeds = {}
    for inp in cm.inputs:
        shape = [d if d > 0 else 1 for d in inp.get_partial_shape().get_min_shape()]
        feeds[inp.get_any_name()] = rng.random(shape, dtype=np.float32)

    def infer() -> float:
        t = time.perf_counter()
        req.infer(feeds)
        return time.perf_counter() - t
    return infer, f"policy {xml.name} on {dev}, random inputs of the declared shapes"


def run_case(cfg: Any, arm_mode: str, models: str, seconds: float, policy: Optional[str]) -> dict:
    """One case in this process. Returns the loop timing summary plus notes."""
    from ..arm.robot_arm import RobotArm
    from ..arm.waypoints import Waypoints
    from ..core.events import EventBus
    from ..core.frames_pub import FramePublisher
    from ..core.looptiming import REC
    from ..vision.factory import build_inspector, open_view_source
    from ..vision.base import InspectionResult

    notes: list[str] = []
    sinks: list[Any] = []
    from ..core.transport import ZmqPublisher
    try:
        sinks.append(ZmqPublisher(cfg.transport.events, cfg.transport.hwm))
    except Exception as e:  # noqa: BLE001 - e.g. a running loop holds the port
        notes.append(f"front end feed not published: {e}")
    bus = EventBus(f"loadbench-{int(time.time())}", sinks)
    closers: list[Any] = []
    hist = Path(tempfile.mkdtemp(prefix="loadbench-")) / "motion_history.json"
    if arm_mode == "fake":
        wp = Waypoints.load(cfg.arm.waypoints)
        if not all(n in wp.poses for n in ("home", "inspect")):
            from ..arm.mock import MOCK_POSES
            wp = Waypoints(hist.parent / "wp.yaml", wp.calibration_id or "fake", wp.unit or "normalized")
            for n in ("home", "inspect"):
                wp.set(n, MOCK_POSES[n], "loadbench fake arm: mock pose")
            notes.append(f"{cfg.arm.waypoints} has no home/inspect: the fake arm uses the mock poses")
        arm = RobotArm(FakeRobot(wp.get("home")), cfg, wp, bus, "sim", "scripted", confirm=lambda m: True,
                       history_path=str(hist))
        arm.connect()
    else:
        from ..arm.factory import build_arm
        arm = build_arm(cfg, arm_mode, "scripted", bus, closers, confirm=lambda m: True, place_sim_brick=False)
        arm.history_path = hist
    stop = threading.Event()
    pub = FramePublisher(bus)
    shared: dict = {}
    workers: list[threading.Thread] = []
    looks = {"n": 0}

    for v in cfg.active_views():
        try:
            if models == "on":
                insp = build_inspector(cfg, v, arm, closers, shared, "scripted")

                def work(insp: Any = insp, name: str = v.name) -> None:
                    i = 0
                    while not stop.is_set():
                        res = insp.inspect()
                        pub.submit(name, 0, i, None, res)
                        i += 1
                        looks["n"] += 1
            else:
                src = open_view_source(cfg, v, arm, closers, shared, "scripted")

                def work(src: Any = src, name: str = v.name) -> None:
                    i = 0
                    while not stop.is_set():
                        f = src.read()
                        pub.submit(name, 0, i, None, InspectionResult(True, None, 0.0, 0.0, None, frame=f))
                        i += 1
                        looks["n"] += 1
                        stop.wait(0.25)
        except Exception as e:  # noqa: BLE001
            notes.append(f"view {v.name}: {type(e).__name__}: {str(e).splitlines()[0][:140]}")
            continue
        workers.append(threading.Thread(target=work, name=f"load-{v.name}", daemon=True))

    if models == "on":
        infer, note = _policy_runner(cfg, policy)
        notes.append(note)
        if infer is not None:
            def pol() -> None:
                while not stop.is_set():
                    REC.policy_latency.append(infer())
            workers.append(threading.Thread(target=pol, name="load-policy", daemon=True))

    REC.reset()
    for w in workers:
        w.start()
    t_end = time.monotonic() + seconds
    moves = 0
    try:
        while time.monotonic() < t_end:                     # the control loop, on this (main) thread
            arm.go("inspect")
            arm.go("home")
            moves += 2
    finally:
        stop.set()
        for w in workers:
            w.join(5)
        out = REC.summary()
        pub.close()
        for c in reversed(closers):
            try:
                c()
            except Exception:  # noqa: BLE001
                pass
        for s in sinks:
            getattr(s, "close", lambda: None)()
    out.update(moves=moves, looks=looks["n"], frames_dropped_by_publisher=pub.dropped, notes=notes)
    return out


# ----------------------------------------------------------------------------- front end
def find_browser() -> Optional[str]:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        p = shutil.which(name)
        if p:
            return p
    for p in sorted(Path.home().glob(".cache/ms-playwright/chromium-*/chrome-linux64/chrome"), reverse=True):
        return str(p)
    return None


class FrontEnd:
    """The dashboard server (its own process, as `up` starts it) and a headless browser showing `page`."""

    def __init__(self, config: str, port: int, page: str = "/") -> None:
        self.procs: list[subprocess.Popen] = []
        self.url = f"http://127.0.0.1:{port}{page}"
        self.note = ""
        self.procs.append(subprocess.Popen([sys.executable, "-m", "secondlook", "--config", config, "dash",
                                            "--host", "127.0.0.1", "--port", str(port)],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        self._wait_http(f"http://127.0.0.1:{port}/api/state")
        browser = find_browser()
        if browser is None:
            raise RuntimeError("no Chrome or Chromium found: the open-front-end cases need a browser")
        self.profile = tempfile.mkdtemp(prefix="loadbench-chrome-")
        self.procs.append(subprocess.Popen(
            [browser, "--headless=new", f"--user-data-dir={self.profile}", "--no-first-run", "--mute-audio",
             "--window-size=1920,1080", "--remote-debugging-port=0", self.url],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        self.note = f"{Path(browser).name} headless at 1920x1080 on {self.url}"
        time.sleep(3.0)                                    # page loaded, scripts running

    @staticmethod
    def _wait_http(url: str, timeout: float = 20.0) -> None:
        import urllib.request
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                urllib.request.urlopen(url, timeout=1).read()
                return
            except Exception:  # noqa: BLE001
                time.sleep(0.2)
        raise RuntimeError(f"dashboard did not answer at {url}")

    def close(self) -> None:
        for p in reversed(self.procs):
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()
        shutil.rmtree(getattr(self, "profile", ""), ignore_errors=True)


# ----------------------------------------------------------------------------- report
def _delta(a: Optional[float], b: Optional[float]) -> str:
    if a is None or b is None:
        return "not measured"
    return f"{b - a:+.2f} ms"


def compare(results: dict[tuple[str, str], dict]) -> list[str]:
    base = results.get(("closed", "off")) or {}
    pol_base = (results.get(("closed", "on")) or {}).get("policy_latency")

    def ctl(r: dict) -> Optional[dict]:
        return (r.get("loops") or {}).get("scripted")
    b = ctl(base) or {}
    lines = ["| front end | models | control period median / p99 / max (ms) | change vs closed, off (median / p99 / max) "
             "| policy latency median / p99 (ms) | change vs closed, on | frame age median / p99 (ms) | dropped frames |",
             "|---|---|---|---|---|---|---|---|"]
    for (fe, m) in [c for c in CASES if c in results] or CASES:
        r = results.get((fe, m))
        if r is None:
            lines.append(f"| {fe} | {m} | not measured | | | | | |")
            continue
        c = ctl(r) or {}
        per = f"{c['median_ms']:.2f} / {c['p99_ms']:.2f} / {c['max_ms']:.2f}" if c.get("n") else "not measured"
        ch = " / ".join(_delta(b.get(k), c.get(k)) for k in ("median_ms", "p99_ms", "max_ms")) if c.get("n") else "-"
        pl = r.get("policy_latency")
        pls = f"{pl['median_ms']:.2f} / {pl['p99_ms']:.2f}" if pl else "not measured"
        pch = (_delta(pol_base["median_ms"], pl["median_ms"]) + " / " + _delta(pol_base["p99_ms"], pl["p99_ms"])
               if (pl and pol_base and fe == "open") else "-")
        ages = "; ".join(f"{k} {v['age']['median_ms']:.1f} / {v['age']['p99_ms']:.1f}"
                         for k, v in (r.get("cameras") or {}).items() if v.get("age")) or "not measured"
        drops = "; ".join(f"{k} {v['dropped'] if v['dropped'] is not None else 'not measured'}"
                          for k, v in (r.get("cameras") or {}).items()) or "not measured"
        lines.append(f"| {fe} | {m} | {per} | {ch} | {pls} | {pch} | {ages} | {drops} |")
    return lines


def store(db: str, label: str, result: dict) -> None:
    from ..logging.db import connect
    con = connect(db)                                        # creates the schema when new
    con.execute("INSERT INTO loop_timing (run_id, t_wall, kind, label, json) VALUES (?,?,?,?,?)",
                (None, time.time(), "loadbench", label, json.dumps(result)))
    con.commit()
    con.close()
