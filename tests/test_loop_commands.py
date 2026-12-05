"""Job B 4: two loop commands on the control channel.
  sort_one  one full cycle (pick, look, decide, place, home), then idle
  analyze   score what the inspection camera sees now, without moving the arm; only while the arm is idle
"""
import threading
import time

from secondlook.core.config import load_config
from secondlook.core.control import COMMANDS, Operator, request
from secondlook.core.events import ListSink
from secondlook.core.runner import RunOptions, run
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)

ADDR = "tcp://127.0.0.1:55967"


def test_operator_rules_for_the_two_commands():
    assert {"sort_one", "analyze"} <= set(COMMANDS)
    op = Operator()
    r = op.handle("sort_one")
    assert r["ok"] and op.state == "finishing" and r["reason"] == "sort one brick"
    assert not op.handle("sort_one")["ok"]                       # already sorting
    assert not op.handle("analyze")["ok"]                        # the arm is not idle
    op.set("stopped")
    assert not op.handle("analyze")["ok"]                        # holding after a stop is not idle
    assert op.handle("sort_one")["ok"]                           # sort one is allowed from stopped
    op.set("idle")
    r = op.handle("analyze", {"view": "side"})
    assert r["ok"] and op.state == "analyzing" and op.pending.get_nowait() == ("analyze", {"view": "side"})
    assert not op.handle("analyze")["ok"] and not op.handle("start")["ok"]   # busy until the loop answers
    op.set("idle")
    assert not op.handle("analyze", {"view": 3})["ok"]


def _interactive(tmp_path, sink):
    cfg = load_config(CELL)
    cfg.transport.control, cfg.transport.events = ADDR, "tcp://127.0.0.1:55968"
    cfg.mock.time_scale = 0.03
    cfg.mock.pick_fail_rate = 0.0
    recs = []
    opts = RunOptions(arm="mock", realtime=True, publish=False, db=str(tmp_path / "c.db"), quiet=True,
                      interactive=True, wait_start=True)
    th = threading.Thread(target=lambda: recs.extend(run(cfg, opts, extra_sinks=[sink])), daemon=True)
    th.start()
    _wait("idle")
    return th, recs


def _wait(state, timeout=10.0):
    end, rep = time.time() + timeout, None
    while time.time() < end:
        rep = request(ADDR, "status", timeout_s=1)
        if rep and rep["state"] == state:
            return rep
        time.sleep(0.03)
    raise AssertionError(f"state {state!r} not reached; last {rep}")


def test_sort_one_and_analyze_in_a_running_loop(tmp_path):
    sink = ListSink()
    th, recs = _interactive(tmp_path, sink)
    try:
        # analyze: scored, nothing moves, nothing sorted
        n_before = len(sink.events)
        rep = request(ADDR, "analyze")
        assert rep["ok"] and rep["state"] == "analyzing"
        idle = _wait("idle")
        assert idle["reason"] == "analyze done" and idle["brick"] == 0
        new = sink.events[n_before:]
        an = [e for e in new if e.type == "analysis"]
        assert len(an) == 1 and an[0].data["view"] == "side" and an[0].data["sorted"] is False
        assert "says" in an[0].data and an[0].data["threshold"] == 0.5
        assert not [e for e in new if e.type in ("stage_started", "stage_finished", "brick_finished")]   # the arm did not move
        assert request(ADDR, "analyze", {"view": "nope"})["ok"]  # the loop checks the view name
        assert _wait("idle")["reason"] == "analyze failed: no active view 'nope' (have: top, side)"

        # sort one: exactly one brick, then idle
        rep = request(ADDR, "sort_one")
        assert rep["ok"] and rep["state"] == "finishing"
        idle = _wait("idle")
        time.sleep(0.6)                                          # no second brick follows
        done = [e for e in sink.events if e.type == "brick_finished"]
        assert len(done) == 1 and request(ADDR, "status")["brick"] == 1
        assert idle["reason"].startswith("finished after brick 1")
        stages = [e.data.get("stage") for e in sink.events if e.type == "stage_started" and e.brick == 1]
        assert "pick" in stages and "place" in stages              # a full cycle

        # analyze is refused while a cycle runs
        assert request(ADDR, "start")["ok"]
        time.sleep(0.1)
        assert not request(ADDR, "analyze")["ok"]
        request(ADDR, "stop")
        _wait("stopped")
        assert not request(ADDR, "analyze")["ok"]                 # stopped (holding) is not idle
    finally:
        request(ADDR, "stop")
