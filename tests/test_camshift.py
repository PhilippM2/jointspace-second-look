"""Camera-moved check: background-only comparison with the stored reference, pause, re-reference, recover."""
import json
import threading
import time

import cv2
import numpy as np
import pytest

from secondlook.core.config import load_config
from secondlook.core.control import request
from secondlook.core.events import ListSink
from secondlook.core.runner import RunOptions, run
from secondlook.vision.camshift import CameraCheck, MockSceneSource, background_mask, measure
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)

ROI = [160, 80, 320, 320]


@pytest.mark.parametrize("shift,moved", [((0, 0), False), ((1, 1), False), ((6, 0), True), ((0, -9), True),
                                         ((40, 25), True)])
def test_measured_shift_matches_the_applied_shift(shift, moved):
    src = MockSceneSource()
    ref = src.read()
    src.shift = shift
    r = measure(ref, src.read(), background_mask(480, 640, ROI, 20), "side", 4.0)
    assert r.measurable and r.moved is moved
    assert abs(r.shift_px - np.hypot(*shift)) < 1.0


def test_a_brick_in_the_roi_is_not_a_camera_move():
    src = MockSceneSource()
    ref = src.read()
    cur = ref.copy()
    cv2.rectangle(cur, (200, 120), (440, 360), (30, 40, 200), -1)    # a big brick inside the ROI
    r = measure(ref, cur, background_mask(480, 640, ROI, 20), "side", 4.0)
    assert not r.moved and r.shift_px < 0.5


def test_textureless_background_is_not_measured_and_does_not_pause():
    flat = np.full((480, 640, 3), 120, np.uint8)
    r = measure(flat, flat, background_mask(480, 640, ROI, 20), "side", 4.0)
    assert not r.measurable and not r.moved and "not measured" in r.message


def test_references_are_stored_and_reloaded(tmp_path):
    src = MockSceneSource()
    chk = CameraCheck([("side", src, ROI)], tmp_path / "ref", 4.0)
    assert chk.missing() == ["side"] and not chk.check()[0].measurable        # no reference yet
    chk.recapture("test")
    meta = json.loads((tmp_path / "ref" / "side.json").read_text())
    assert meta["roi"] == ROI and (tmp_path / "ref" / "side.png").is_file()
    again = CameraCheck([("side", src, ROI)], tmp_path / "ref", 4.0)          # a new process loads it
    assert not again.check()[0].moved


def _cfg(tmp_path, port):
    cfg = load_config(CELL)
    cfg.transport.control, cfg.transport.events = f"tcp://127.0.0.1:{port}", f"tcp://127.0.0.1:{port + 1}"
    cfg.logging.db, cfg.logging.media_dir = str(tmp_path / "c.db"), str(tmp_path / "media")
    cfg.mock.camera_shift_px, cfg.mock.camera_shift_after = [7.0, -3.0], 2
    return cfg


def test_mock_run_pauses_when_the_frames_shift(tmp_path):
    cfg = _cfg(tmp_path, 55970)
    sink = ListSink()
    recs = run(cfg, RunOptions(arm="mock", bricks=6, publish=False, db=cfg.logging.db, quiet=True, control=False),
               extra_sinks=[sink])
    assert len(recs) == 2                                              # paused before the third cycle
    moved = [e for e in sink.events if e.type == "alert" and e.data.get("kind") == "camera_moved"]
    assert len(moved) == 1 and moved[0].data["message"].startswith("Camera moved, re-reference")
    checks = [e.data for e in sink.events if e.type == "camera_check" and e.data["view"] == "side"]
    assert [c["moved"] for c in checks] == [False, False, True]
    assert {e.data["view"] for e in sink.events if e.type == "camera_check"} == {"top", "side"}   # every camera
    assert abs(checks[-1]["shift_px"] - np.hypot(7, 3)) < 1.0
    ops = [e.data for e in sink.events if e.type == "alert" and e.data.get("kind") == "operator"]
    assert ops[-1]["state"] == "idle" and ops[-1]["message"] == "Camera moved, re-reference"


def test_interactive_pause_reref_and_continue(tmp_path):
    cfg = _cfg(tmp_path, 55972)
    cfg.mock.time_scale = 0.03
    addr = cfg.transport.control
    sink = ListSink()
    recs = []
    opts = RunOptions(arm="mock", bricks=5, realtime=True, publish=False, db=cfg.logging.db, quiet=True,
                      interactive=True, wait_start=True)
    th = threading.Thread(target=lambda: recs.extend(run(cfg, opts, extra_sinks=[sink])), daemon=True)
    th.start()

    def wait(pred, timeout=10):
        end = time.time() + timeout
        while time.time() < end:
            r = request(addr, "status", timeout_s=0.5)
            if r and pred(r):
                return r
            time.sleep(0.05)
        raise AssertionError("timeout")

    wait(lambda r: r["state"] == "idle")
    assert request(addr, "start")["ok"]
    wait(lambda r: r["state"] == "idle" and r["brick"] >= 2)                  # paused: camera moved
    assert len(recs) == 0 and sum(1 for e in sink.events if e.type == "brick_finished") == 2
    assert request(addr, "start")["ok"]                                       # Start alone: still moved
    time.sleep(0.4)
    assert sum(1 for e in sink.events if e.type == "brick_finished") == 2
    assert request(addr, "reref")["ok"]                                       # re-reference at the new pose
    end = time.time() + 10                                                    # calibration capture: wait for it
    while time.time() < end and not any(e.type == "alert" and e.data.get("kind") == "camera_ok" for e in sink.events):
        time.sleep(0.05)
    wait(lambda r: r["state"] == "idle")
    assert request(addr, "start")["ok"]
    wait(lambda r: r["state"] == "idle" and sum(1 for e in sink.events if e.type == "brick_finished") >= 5)
    kinds = [e.data.get("kind") for e in sink.events if e.type == "alert"]
    assert "camera_moved" in kinds and "camera_ok" in kinds
    request(addr, "stop")


def test_reref_cli_writes_references_without_a_loop(tmp_path):
    from secondlook.vision.cli import reref
    cfg = _cfg(tmp_path, 55974)
    cfg.camera_check.ref_dir = str(tmp_path / "ref")
    folder = tmp_path / "frames"
    folder.mkdir()
    cv2.imwrite(str(folder / "a.png"), MockSceneSource().read())
    lines = []
    where = reref(cfg, ["side"], f"folder:{folder}", out=lines.append)
    assert (tmp_path / "ref" / "side.png").is_file() and "side" in where and "reference for view side" in lines[0]


def test_recover_runs_recapture_retrain_recalibrate_in_order_and_prints_total(tmp_path, monkeypatch):
    import secondlook.inspect_train.pipeline as P
    import secondlook.vision.cli as VC
    from secondlook.inspect_train.cli import recover
    calls = []

    class FakePipeline:
        def __init__(self, cfg, view, data, work, py):
            calls.append("init")

        def train(self):
            calls.append("train"); time.sleep(0.05); return {"n_train": 90}

        def export(self):
            calls.append("export"); return {"outputs": ["score"]}

        def calibrate_and_test(self, prec):
            calls.append("calibrate"); return {"threshold": 0.4, "margin_norm": 0.08}, {}

        def write(self, cal, tst):
            calls.append("write")

        def quantize(self, devices):
            calls.append(f"quantize {devices}"); return {"verdict": "keep INT8"}

    monkeypatch.setattr(P, "Pipeline", FakePipeline)
    monkeypatch.setattr(VC, "reref", lambda cfg, views, source=None, out=print: calls.append(f"reref {views}") or {"side": "x"})
    cfg = _cfg(tmp_path, 55976)
    lines = []
    rows = recover(cfg, "side", out=lines.append)
    assert [r[0] for r in rows] == ["recapture", "retrain", "export", "recalibrate", "quantize"]   # side is INT8
    assert calls == ["reref ['side']", "init", "train", "export", "calibrate", "write", "quantize ['CPU']"]
    assert all(r[2] for r in rows) and rows[1][1] >= 0.05
    assert lines[-1].startswith("recover side: total ") and lines[-1].endswith(" s")


def test_recover_stops_at_a_failing_step(tmp_path, monkeypatch):
    import secondlook.vision.cli as VC
    from secondlook.inspect_train.cli import recover

    def boom(*a, **k):
        raise RuntimeError("camera busy")
    monkeypatch.setattr(VC, "reref", boom)
    lines = []
    rows = recover(_cfg(tmp_path, 55978), "side", out=lines.append)
    assert len(rows) == 1 and not rows[0][2] and "camera busy" in rows[0][3]
    assert "stopped at recapture" in lines[-1]
