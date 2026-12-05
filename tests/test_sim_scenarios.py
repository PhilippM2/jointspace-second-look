"""Simulator case per scenario.

Offline (always): each generated scene compiles in MuJoCo, the brick settles on the mark (inside the tray,
on the mat), the props are where the scenario says; the stand-in sets each brick up.
Live (SECONDLOOK_SIM_SCENARIOS=1 and physicalai-mujoco installed): for each scenario a simulator is started
on port 18090 with that scene and one full scripted cycle runs (multi: until the top view is empty).
"""
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from secondlook.sim.scenes import MARK, SCENE_SCENARIOS, StandIn, scene_xml

mujoco = pytest.importorskip("mujoco")


def _settle(xml):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(500):                                 # 1 s
        mujoco.mj_step(m, d)
    return m, d


def _pos(m, d, body):
    return d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)]


@pytest.mark.parametrize("scenario", SCENE_SCENARIOS)
def test_scene_compiles_and_the_brick_rests_on_the_mark(scenario):
    m, d = _settle(scene_xml(scenario))
    p = _pos(m, d, "block1")
    if scenario == "tilted":                             # resting on the slope, still tilted
        from secondlook.sim.scenes import TILT_BRICK
        q = d.xquat[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "block1")]
        assert np.linalg.norm(p - np.array(TILT_BRICK)) < 0.006 and abs(2 * np.degrees(np.arcsin(abs(q[1]))) - 10) < 2
    else:
        assert np.hypot(p[0] - MARK[0], p[1] - MARK[1]) < 0.005 and 0.015 < p[2] < 0.03
    geoms = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(m.ngeom)}
    assert ("tray_n" in geoms) == (scenario == "container") and ("mat" in geoms) == (scenario == "surface")
    assert ("wedge" in geoms) == (scenario == "tilted") and ("cover" in geoms) == (scenario == "occluded")
    b1 = m.body_geomadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "block1")]
    kind = int(m.geom_type[b1])
    assert kind == (int(mujoco.mjtGeom.mjGEOM_CYLINDER) if scenario == "foreign_item" else int(mujoco.mjtGeom.mjGEOM_BOX))
    nblocks = sum(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"block{k}") >= 0 for k in (1, 2, 3))
    assert nblocks == {"multi": 3, "distractor": 2}.get(scenario, 1)


def test_stand_in_feeds_multi_one_by_one_then_nothing():
    moves = []
    si = StandIn("u", "multi", post=lambda url, j, pos, *a: moves.append(j) or True,
                 known=lambda url: {"block1:joint": 0, "block2:joint": 0, "block3:joint": 0})
    for _ in range(5):
        si()
    assert moves == ["block1:joint", "block2:joint", "block3:joint"]
    moves.clear()
    StandIn("u", "distractor", post=lambda url, j, pos, *a: moves.append((j, pos)) or True)()
    assert moves[0] == ("block1:joint", MARK) and moves[1][0] == "block2:joint"


SIM = shutil.which("physicalai-mujoco") or "/home/aryan/physical-ai-hackathon/envs/sim/bin/physicalai-mujoco"
live = pytest.mark.skipif(os.environ.get("SECONDLOOK_SIM_SCENARIOS") != "1" or not Path(SIM).exists()
                          or not Path("models/sim_side/metadata.json").is_file(),
                          reason="live sim scenarios: set SECONDLOOK_SIM_SCENARIOS=1 (starts a simulator per scenario)")
PORT = 18090


def _up(port, timeout=40):
    end = time.time() + timeout
    while time.time() < end:
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.5).close()
            import urllib.request
            from secondlook.sim.scenes import objects
            if objects(f"http://127.0.0.1:{port}") and urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/cameras/overview/frame.jpg", timeout=2).status == 200:
                time.sleep(2.0)                          # first frames rendered
                return True
        except OSError:
            pass
        time.sleep(0.5)
    return False


@live
@pytest.mark.parametrize("scenario", SCENE_SCENARIOS)
def test_live_cycle_per_scenario(tmp_path, scenario):
    from secondlook.core.config import load_config
    from secondlook.core.events import ListSink
    from secondlook.core.runner import RunOptions, run
    xml = tmp_path / f"{scenario}.xml"
    xml.write_text(scene_xml(scenario))
    log = open(tmp_path / "sim.log", "w")
    proc = subprocess.Popen([SIM, "start", "--profile", "so101", "--model", str(xml), "--no-gui", "--seed", "0", "--http-port", str(PORT), "--name", f"mujoco-sl-{PORT}"],
                            stdout=log, stderr=subprocess.STDOUT)
    try:
        assert _up(PORT), (tmp_path / "sim.log").read_text()[-800:]
        cfg = load_config("config/cell.sim.yaml")
        cfg.arm.sim_http = f"http://127.0.0.1:{PORT}"
        cfg.arm.sim_robot_name = f"mujoco-sl-{PORT}"
        for v in cfg.views:
            v.frame_source = v.frame_source.replace(":18080/", f":{PORT}/")
        cfg.logging.media_dir = str(tmp_path / "m")
        sink = ListSink()
        n = 0 if scenario == "multi" else 1
        recs = run(cfg, RunOptions(arm="sim", bricks=n, publish=False, db=str(tmp_path / "s.db"), quiet=True,
                                   control=False, scenario=scenario), extra_sinks=[sink])
        out = [(r.verdict, r.reason, r.top_skipped, r.faces_required) for r in recs]
        print(scenario, out)
        if scenario == "tilted" and recs and recs[0].verdict == "ABORTED":    # allowed: tried, then asked for help
            assert recs[0].reason.startswith("Could not pick, operator needed"), out
            return
        assert recs and all(r.verdict in ("GOOD", "DEFECTIVE", "REVIEW") for r in recs), out
        if scenario in ("container", "occluded"):
            assert recs[0].top_skipped and recs[0].faces_required == 2
        if scenario == "multi":
            assert len(recs) == 3 and any(e.data.get("kind") == "top_empty" for e in sink.events if e.type == "alert")
        if scenario == "foreign_item":
            assert recs[0].verdict in ("DEFECTIVE", "REVIEW"), out          # never the good bin (bins: 3)
    finally:
        proc.terminate()
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            proc.kill()
