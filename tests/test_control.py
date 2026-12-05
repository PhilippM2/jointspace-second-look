"""M7: operator controls (Start, Finish after this brick, Stop now, Reset) over the control channel."""
import threading
import time

import numpy as np
import pytest

from secondlook.core.config import load_config
from secondlook.core.control import ControlServer, Operator, OperatorStop, request
from secondlook.core.runner import RunOptions, run
from tests.test_arm import FakeRobot, make_arm

ADDR = "tcp://127.0.0.1:55957"


def test_operator_state_rules():
    op = Operator()
    assert not op.handle("finish")["ok"]                         # nothing running
    assert op.handle("start")["state"] == "running"
    assert not op.handle("start")["ok"]                          # already running
    assert not op.handle("reset")["ok"]                          # reset only when idle/stopped
    assert op.handle("finish")["state"] == "finishing"
    r = op.handle("stop")
    assert r["ok"] and r["state"] == "stopping" and op.stop_event.is_set()
    op.set("stopped")
    assert op.handle("reset")["ok"] and op.pending.get_nowait() == ("reset", {})
    op.set("idle")
    assert not op.handle("instruction", {"text": "go"})["ok"]    # no policy loaded
    op.policy_available = True
    assert not op.handle("instruction", {"text": "go"})["ok"]    # a policy that reads no text (ACT)
    op.policy_takes_text = True
    assert not op.handle("instruction", {"text": ""})["ok"]
    assert op.handle("instruction", {"text": "present the brick"})["ok"]
    assert not op.handle("dance")["ok"]
    assert op.handle("status")["mode"] is None                   # reported only once the run sets it
    op.mode, before = "sim", op.state
    assert op.handle("status")["mode"] == "sim" and op.state == before  # reporting it changes nothing


def test_stop_reaches_a_moving_arm_within_100ms(tmp_path):
    robot = FakeRobot(gain=1.0)
    arm, _ = make_arm(tmp_path, robot)
    arm.sleep, arm.clock = time.sleep, time.monotonic               # real time for this test
    op = Operator(state="running")
    arm.stop_event = op.stop_event
    srv = ControlServer(ADDR, op)
    err = {}

    def move():
        try:
            arm.go("inspect", speed_scale=0.1)                    # a long, slow move
        except OperatorStop as e:
            err["t"] = time.perf_counter()
            err["e"] = e
    th = threading.Thread(target=move)
    th.start()
    time.sleep(0.5)
    t0 = time.perf_counter()
    rep = request(ADDR, "stop", timeout_s=2)
    th.join(2)
    srv.close()
    assert rep["ok"] and rep["state"] == "stopping"
    assert "e" in err and err["t"] - t0 < 0.1                    # stop -> motion loop aborted within 100 ms
    assert np.allclose(robot.sent[-1], robot.q)                  # holding the measured pose


def _interactive(tmp_path, bricks=0):
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.transport.control, cfg.transport.events = ADDR, "tcp://127.0.0.1:55958"
    cfg.mock.time_scale = 0.03                                    # a mock brick takes ~0.3 s
    recs = []
    opts = RunOptions(arm="mock", bricks=bricks, realtime=True, publish=False, db=str(tmp_path / "c.db"),
                      quiet=True, interactive=True, wait_start=True)
    th = threading.Thread(target=lambda: recs.extend(run(cfg, opts)), daemon=True)
    th.start()
    for _ in range(100):
        rep = request(ADDR, "status", timeout_s=0.2)
        if rep and rep["state"] == "idle":
            break
        time.sleep(0.05)
    return th, recs


def _wait(state, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end:
        rep = request(ADDR, "status", timeout_s=1)
        if rep and rep["state"] == state:
            return rep
        time.sleep(0.05)
    raise AssertionError(f"state {state!r} not reached; last {rep}")


def test_start_finish_stop_reset_in_an_interactive_run(tmp_path):
    th, recs = _interactive(tmp_path)
    st = request(ADDR, "status")
    assert st["state"] == "idle" and st["mode"] == "mock"         # waits for Start; reports its mode
    time.sleep(0.3)
    assert request(ADDR, "status")["brick"] == 0
    assert request(ADDR, "start")["ok"]
    time.sleep(2.0)                                                # each cycle also runs the scene check (~0.1 s)
    assert request(ADDR, "status")["brick"] >= 2                  # auto cycle running
    rep = request(ADDR, "finish")
    assert rep["ok"] and rep["state"] == "finishing"
    idle = _wait("idle")
    n = idle["brick"]
    assert idle["reason"] == f"finished after brick {n}: Finish after brick; press Start to go on"
    time.sleep(0.5)
    assert request(ADDR, "status")["brick"] == n                  # finished after that brick, no more
    assert request(ADDR, "start")["ok"]
    time.sleep(0.4)
    t0 = time.perf_counter()
    assert request(ADDR, "stop")["state"] == "stopping"
    _wait("stopped", timeout=2)
    assert time.perf_counter() - t0 < 1.0
    assert request(ADDR, "reset")["ok"]
    _wait("idle")
    assert not request(ADDR, "instruction", {"text": "x"})["ok"]   # mock: no policy
    with pytest.raises(AssertionError):
        _wait("running", timeout=0.3)
    # the loop is still alive and controllable; end it like Ctrl+C would (stop + thread is daemon)
    request(ADDR, "stop")
    assert th.is_alive()


def test_sort_one_pressed_during_startup_is_kept(tmp_path):
    """Sort one arrived while the run was still measuring the idle baseline: it used to be overwritten by
    'waiting for Start' and nothing was sorted. It must sort exactly one brick, then go idle."""
    z = tmp_path / "powercap" / "intel-rapl:0"
    z.mkdir(parents=True)
    (z / "name").write_text("package-0\n")
    (z / "energy_uj").write_text("1000\n")
    cfg = load_config("tests/fixtures/cell.yaml")
    A = "tcp://127.0.0.1:55977"                                    # own port: earlier loops still listen
    cfg.transport.control, cfg.transport.events = A, "tcp://127.0.0.1:55978"
    cfg.mock.time_scale = 0.03
    cfg.energy.zone, cfg.energy.baseline_s = str(z), 2.0            # a slow startup: 2 s idle baseline
    recs = []
    opts = RunOptions(arm="mock", bricks=0, realtime=True, publish=False, db=str(tmp_path / "c.db"),
                      quiet=True, interactive=True, wait_start=True)
    th = threading.Thread(target=lambda: recs.extend(run(cfg, opts)), daemon=True)
    th.start()
    rep = None
    for _ in range(100):                                          # the control channel answers during startup
        rep = request(A, "status", timeout_s=0.2)
        if rep:
            break
        time.sleep(0.02)
    assert rep and rep["brick"] == 0
    assert request(A, "sort_one")["state"] == "finishing"
    end = time.time() + 15
    while time.time() < end:
        st = request(A, "status", timeout_s=1)
        if st and st["state"] == "idle" and st["brick"] >= 1:
            break
        time.sleep(0.05)
    assert st["brick"] == 1 and "finished after brick 1" in st["reason"]
    assert "press Start to keep sorting" in st["reason"]                # says why it stopped and how to go on
    time.sleep(0.5)
    assert request(A, "status")["brick"] == 1                  # one brick only
    request(A, "stop")
