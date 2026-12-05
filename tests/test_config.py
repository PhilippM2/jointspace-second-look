import copy

import pytest
import yaml

from secondlook.core.config import ConfigError, load_config, parse_config
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)

BASE = yaml.safe_load(open(CELL))


def mutated(fn):
    d = copy.deepcopy(BASE)
    fn(d)
    return d


def test_live_config_is_valid():
    """The live config/cell.yaml, whatever was edited on site, must load and validate."""
    assert load_config("config/cell.yaml").views


def test_repo_config_is_valid():
    cfg = load_config("tests/fixtures/cell.yaml")                    # frozen shipped copy, ladder level L0
    assert [v.name for v in cfg.views] == ["top", "side", "bottom"]
    assert [v.name for v in cfg.active_views()] == ["side"]
    assert cfg.decision.require_faces == 2 and cfg.decision.max_looks == 2
    l2 = load_config(CELL)                                                   # after `ladder apply L2`
    assert [v.name for v in l2.active_views()] == ["top", "side"]          # bottom look is off until L4
    assert l2.decision.require_faces == 3 and l2.decision.max_looks == 4


@pytest.mark.parametrize("change,needle", [
    (lambda d: d["views"][1].__setitem__("when", "holding"), "views[1].when: got 'holding', expected one of: before_pick, held"),
    (lambda d: d.__setitem__("camera_setup", "four"), "camera_setup: got 'four'"),
    (lambda d: d["decision"].__setitem__("max_lookz", 3), "decision.max_lookz: unknown key"),
    (lambda d: d["decision"].__setitem__("require_faces", 9), "decision.require_faces: got 9, expected 1..max_looks"),
    (lambda d: d["views"][1].__setitem__("frame_source", "camera:nope"), "views[1].frame_source: camera 'nope' is neither under cameras"),
    (lambda d: d["views"][1].__setitem__("frame_source", "usb:3"), "views[1].frame_source: got 'usb:3'"),
    (lambda d: d["views"][1].__setitem__("roi", [0, 0, 10]), "views[1].roi"),
    (lambda d: d["views"][0].__setitem__("faces", ["front"]), "views[0].faces: a before_pick view"),
    (lambda d: d["views"][1].__setitem__("faces", ["side"]), "views[1].faces[0]: got 'side'"),
    (lambda d: d["arm"]["safety"].__setitem__("max_step", [1, 2]), "arm.safety.max_step"),
    (lambda d: d["arm"].__setitem__("control_hz", "fast"), "arm.control_hz: got 'fast', expected a number"),
    (lambda d: d["cameras"]["inspect"].pop("device"), "cameras.inspect.device: missing"),
    (lambda d: d["pick"].__setitem__("mode", "policy"), "pick.policy_export: missing"),
    (lambda d: d.__setitem__("views", [d["views"][0]]), "at least one enabled view with when: held"),
    (lambda d: d.__setitem__("views", [d["views"][1]]), "only see 2 distinct face(s)"),
])
def test_bad_values_name_the_key(change, needle):
    with pytest.raises(ConfigError) as e:
        parse_config(mutated(change), "cell.yaml")
    assert needle in str(e.value)
    assert str(e.value).startswith("cell.yaml: ")


def test_missing_file_message(tmp_path):
    with pytest.raises(ConfigError, match="file not found"):
        load_config(tmp_path / "nope.yaml")
