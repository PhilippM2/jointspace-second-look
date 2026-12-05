"""Job B 2: loop timing (control period, frame age, dropped frames, policy latency), stored per run, the
load bench, and live video to the front end encoded off the control thread at reduced size and rate."""
import json
import sqlite3
import threading
import time

import numpy as np

from secondlook.core.config import load_config
from secondlook.core.looptiming import CameraStats, Recorder, Ticker, stats_ms


def test_period_stats_and_pauses():
    t = Ticker(50)
    for k in range(101):
        t.tick(k * 0.02)
    t.tick(100.0)                     # a pause between moves is not a period
    t.tick(100.03)
    s = stats_ms(list(t.periods))
    assert s["n"] == 101 and abs(s["median_ms"] - 20) < 1e-6 and abs(s["max_ms"] - 30) < 1e-6
    t.pause()
    t.tick(200.0)
    assert len(t.periods) == 101


def test_dropped_frames_from_gaps():
    c = CameraStats(30)
    for t in (0.0, 1 / 30, 2 / 30, 5 / 30, 6 / 30):        # 3/30 and 4/30 never arrived
        c.received_at(t)
    assert c.received == 5 and c.dropped == 2
    assert CameraStats(None).dropped == 0


def test_summary_says_what_was_not_measured():
    r = Recorder()
    s = r.summary()
    assert any("control period not measured" in w for w in s["not_measured"])
    assert any("policy latency not measured" in w for w in s["not_measured"])
    r.loop("scripted", 50).tick(0.0)
    r.loop("scripted").tick(0.02)
    r.policy_latency.append(0.08)
    r.camera("side", 30).used(0.004)
    s = r.summary()
    assert s["loops"]["scripted"]["target_ms"] == 20.0 and s["policy_latency"]["median_ms"] == 80.0
    assert s["cameras"]["side"]["age"]["median_ms"] == 4.0 and s["not_measured"] == []
    r.reset()                                               # samples cleared, registrations kept
    assert "side" in r.cameras and not r.cameras["side"].ages and not r.policy_latency


def test_every_run_stores_its_loop_timing(tmp_path):
    from secondlook.core.runner import RunOptions, run
    cfg = load_config("tests/fixtures/cell.yaml")
    db = tmp_path / "r.db"
    run(cfg, RunOptions(arm="mock", bricks=2, publish=False, db=str(db), quiet=True, control=False))
    rows = sqlite3.connect(db).execute("SELECT kind, json FROM loop_timing").fetchall()
    assert len(rows) == 1 and rows[0][0] == "run"
    d = json.loads(rows[0][1])
    assert any("mock arm has none" in w for w in d["not_measured"])      # mock: honest "not measured"


def test_the_scripted_control_loop_is_timed(tmp_path):
    """The real RobotArm control loop against an in-process robot records its period at control_hz."""
    from secondlook.arm.robot_arm import RobotArm
    from secondlook.arm.waypoints import Waypoints
    from secondlook.core.looptiming import REC
    from secondlook.eval.loadbench import FakeRobot
    cfg = load_config("config/cell.sim.yaml")
    wp = Waypoints.load(cfg.arm.waypoints)
    arm = RobotArm(FakeRobot(wp.get("home")), cfg, wp, None, "sim", "scripted", confirm=lambda m: True,
                   history_path=str(tmp_path / "h.json"))
    arm.connect()
    REC.reset()
    arm.go("inspect")
    s = REC.summary()["loops"]["scripted"]
    assert s["n"] > 20 and s["target_ms"] == round(1000 / cfg.arm.control_hz, 3)
    assert 0.5 * s["target_ms"] < s["median_ms"] < 1.5 * s["target_ms"]


def test_policy_ticks_and_inference_latency_are_recorded():
    from types import SimpleNamespace
    from secondlook.arm.policy import SafetyCallback
    from secondlook.core.looptiming import REC
    REC.reset()
    arm = SimpleNamespace(measured=None, commanded=None, _telemetry_tick=lambda: None,
                          watchdog=SimpleNamespace(check=lambda *a: None))
    cb = SafetyCallback(arm, 30.0)
    for _ in range(3):
        cb.on_tick(SimpleNamespace(robot_state=SimpleNamespace(joint_positions=[0] * 6), action_sent=None))
        time.sleep(0.01)
    cb.on_inference(SimpleNamespace(latency_s=0.05))
    s = REC.summary()
    assert s["loops"]["policy"]["n"] == 2 and s["loops"]["policy"]["target_ms"] == round(1000 / 30, 3)
    assert s["policy_latency"]["median_ms"] == 50.0


def test_live_video_is_encoded_off_the_control_thread_smaller_and_never_blocks(monkeypatch):
    """Front-end frames: JPEG encoded on the publisher thread, at most 640 px wide, one per look, a queue of
    two that drops instead of blocking the caller."""
    import cv2
    from secondlook.core import frames_pub
    from secondlook.vision.base import InspectionResult
    seen, sent, gate = [], [], threading.Event()
    real = cv2.imencode

    def enc(ext, img, params):
        seen.append((threading.current_thread().name, img.shape[1]))
        gate.wait(5)
        return real(ext, img, params)
    monkeypatch.setattr(frames_pub.cv2, "imencode", enc)
    bus = type("B", (), {"emit": lambda self, *a, **k: sent.append(k["_blob"])})()
    pub = frames_pub.FramePublisher(bus)
    frame = np.zeros((1080, 1920, 3), np.uint8)
    t = time.perf_counter()
    for i in range(10):                                       # encoder is held: the caller must not wait
        pub.submit("side", 1, i, "front", InspectionResult(True, 0.3, frame=frame))
    assert time.perf_counter() - t < 0.05 and pub.dropped >= 7
    gate.set()
    pub.close()
    assert seen and all(name == "secondlook-frames" and w == 640 for name, w in seen)
    assert cv2.imdecode(np.frombuffer(sent[0], np.uint8), cv2.IMREAD_COLOR).shape[1] == 640


def test_loadbench_compares_against_closed_and_off():
    from secondlook.eval.loadbench import compare

    def case(med, p99, mx, pol=None):
        return {"loops": {"scripted": {"n": 100, "median_ms": med, "p99_ms": p99, "max_ms": mx, "target_ms": 20.0}},
                "policy_latency": pol, "cameras": {"side": {"age": {"median_ms": 4.0, "p99_ms": 9.0}, "dropped": 3}}}
    pol = {"median_ms": 80.0, "p99_ms": 120.0}
    lines = compare({("closed", "off"): case(20, 21, 22), ("closed", "on"): case(20, 23, 25, pol),
                     ("open", "off"): case(20, 21, 22.5), ("open", "on"): case(20.1, 24, 27, {"median_ms": 82.0, "p99_ms": 130.0})})
    row = next(x for x in lines if x.startswith("| open | on |"))
    assert "+0.10 ms / +3.00 ms / +5.00 ms" in row and "+2.00 ms / +10.00 ms" in row and "side 3" in row
    assert "not measured" in next(x for x in lines if x.startswith("| closed | off |"))   # no policy when off


def test_loadbench_one_case_runs_the_loop_with_no_hardware(tmp_path):
    import cv2
    from secondlook.eval.loadbench import run_case
    for i in range(3):
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((480, 640, 3), 90 + i, np.uint8))
    cfg = load_config("config/cell.sim.yaml")
    cfg.transport.events = "tcp://127.0.0.1:5596"
    for v in cfg.views:                                       # file cameras: no sim needed
        v.frame_source = f"folder:{tmp_path}"
    out = run_case(cfg, "fake", "off", 0.5, None)
    assert out["moves"] >= 2 and out["loops"]["scripted"]["n"] > 20 and out["looks"] >= 1
    assert out["policy_latency"] is None
