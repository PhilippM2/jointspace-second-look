"""Full sorting cycle against the running MuJoCo sim (skipped when no sim is reachable).

Start it first:
  physicalai-mujoco start --profile so101 --scene single_pick_place --no-gui --seed 0 --http-port 18080
and have models/sim_top, models/sim_side (scripts/dev/sim_capture.py + secondlook inspect all).
"""
import json
import urllib.request
from pathlib import Path

import pytest

from secondlook.core.config import load_config
from secondlook.core.runner import RunOptions, run


def _sim_up(url):
    try:
        return json.loads(urllib.request.urlopen(f"{url}/objects", timeout=1).read())
    except (OSError, ValueError):
        return None


CFG = load_config("config/cell.sim.yaml")
pytestmark = pytest.mark.skipif(
    _sim_up(CFG.arm.sim_http) is None or not Path("models/sim_side/metadata.json").is_file(),
    reason="MuJoCo sim not running on the cell.sim.yaml port, or sim models missing")


def test_one_full_cycle_places_the_cube_in_a_bowl(tmp_path):
    recs = run(CFG, RunOptions(arm="sim", bricks=1, publish=False, db=str(tmp_path / "s.db"), quiet=True))
    assert len(recs) == 1 and recs[0].verdict in ("GOOD", "DEFECTIVE", "REVIEW")
    stages = [s for s, _ in recs[0].stages]
    assert stages[:2] == ["look_top", "pick"] and "place" in stages and stages[-1] == "home"
    x, y, z = _sim_up(CFG.arm.sim_http)[0]["position"]
    bx, by = {"GOOD": (0.22, -0.28), "DEFECTIVE": (0.22, 0.28), "REVIEW": (0.12, 0.20)}[recs[0].verdict]
    assert abs(y - by) < 0.06 and abs(x - bx) < 0.06 and z < 0.05             # cube landed in the right place
