"""Staged flow: pick -> set down at the staging mark -> top look at the mark -> scripted pick from the mark."""
import json
import urllib.request
from pathlib import Path

import pytest
import yaml

from secondlook.arm.waypoints import STAGED
from secondlook.core.config import ConfigError, load_config, parse_config, roi_key
from secondlook.core.runner import RunOptions, run
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)


def _cfg_dict(path=CELL):
    return yaml.safe_load(Path(path).read_text())


def test_flow_defaults_to_direct_and_staged_needs_the_mark_roi(tmp_path):
    assert load_config(CELL).flow == "direct" and load_config("config/cell.sim.yaml").flow == "direct"
    d = _cfg_dict()
    d["flow"] = "staged"
    with pytest.raises(ConfigError, match="staged_roi is not set"):
        parse_config(d, "t.yaml")
    top = next(v for v in d["views"] if v["when"] == "before_pick")
    table = top.get("roi")
    top["staged_roi"], top["staged_model"] = [10, 20, 90, 80], "models/top_staged"
    cfg = parse_config(d, "t.yaml")
    v = cfg.view(top["name"])
    assert v.roi == [10, 20, 90, 80] and v.model == "models/top_staged" and v.table_roi == table
    assert roi_key(cfg, v) == "staged_roi" and roi_key(cfg, cfg.view("side")) == "roi"
    assert roi_key(load_config(CELL), v) == "roi"
    assert STAGED == ("above_mark", "mark", "pick_mark")


def _run(flow, tmp_path, bricks=12):
    cfg = load_config(CELL)
    cfg.flow = flow
    cfg.camera_check.enabled = False
    cfg.logging.media_dir = str(tmp_path / "m")
    return run(cfg, RunOptions(arm="mock", bricks=bricks, publish=False, db=str(tmp_path / f"{flow}.db"), quiet=True,
                               control=False))


def test_mock_staged_order_same_verdicts_and_the_added_time(tmp_path):
    direct, staged = _run("direct", tmp_path), _run("staged", tmp_path)
    assert [r.verdict for r in direct] == [r.verdict for r in staged]           # same bricks, same looks
    for d, s in zip(direct, staged):
        names = [n for n, _ in s.stages]
        assert names[:3] == ["stage", "look_top", "pick"] and "stage" not in [n for n, _ in d.stages]
        if not s.regrasps:
            assert s.cycle_s - d.cycle_s == pytest.approx(6.0 + 3.5 - 4.0)    # mock: stage + pick from mark - pick
    assert any(r.regrasps for r in staged)                                      # re-grasps pick from the mark again


def test_staged_flow_does_not_end_on_an_empty_mark(tmp_path):
    recs = _run("staged", tmp_path, bricks=3)
    assert len(recs) == 3                     # the mark is empty before every brick: no "top view empty" stop


def _sim_up(url):
    try:
        return json.loads(urllib.request.urlopen(f"{url}/objects", timeout=1).read())
    except (OSError, ValueError):
        return None


SIM = load_config("config/cell.sim.yaml")


@pytest.mark.skipif(_sim_up(SIM.arm.sim_http) is None or not Path("models/sim_top_staged/metadata.json").is_file()
                    or not Path("models/sim_side/metadata.json").is_file(),
                    reason="MuJoCo sim not running on :18080, or models/sim_top_staged missing "
                           "(scripts/dev/sim_capture.py --staged; inspect all --view top on a staged config)")
@pytest.mark.xfail(strict=False, reason="KNOWN FLAKY: in the sim the pick from the staging mark misses three times "
                   "in a row ('Could not pick, operator needed') in 10 of 25 measured runs (40%); the set-down is "
                   "repeatable (0.26, -0.105, yaw -24 deg); matching the wrist roll to the yaw cut re-grasps but still "
                   "aborted 1 of 5 per sign. ONSITE_TODO #30")
def test_sim_staged_cycle_sets_down_at_the_mark_and_picks_from_there(tmp_path):
    d = _cfg_dict("config/cell.sim.yaml")
    d["flow"] = "staged"
    cfg = parse_config(d, "config/cell.sim.yaml")
    cfg.logging.media_dir = str(tmp_path / "m")
    recs = run(cfg, RunOptions(arm="sim", bricks=1, publish=False, db=str(tmp_path / "s.db"), quiet=True, control=False))
    r = recs[0]
    names = [n for n, _ in r.stages]
    assert names[:3] == ["stage", "look_top", "pick"] and r.verdict in ("GOOD", "DEFECTIVE")
    top = r.looks[0]
    assert top.view == "top" and top.present and top.score is not None
    x, y, z = _sim_up(SIM.arm.sim_http)[0]["position"]
    assert abs(abs(y) - 0.28) < 0.06 and z < 0.05                              # ended in a bowl
