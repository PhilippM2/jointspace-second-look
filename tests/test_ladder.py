"""Job B 3: switch-on ladder. One command applies a level; the level is read back from the config; ten bricks in
a row without error pass it, stored with its time; L5 is refused because two of its parts were not built."""
import shutil
import sqlite3

import pytest
import yaml

from secondlook.core import ladder
from secondlook.core.config import load_config
from secondlook.core.runner import RunOptions, run


@pytest.fixture
def cell(tmp_path):
    p = tmp_path / "cell.yaml"
    shutil.copy("tests/fixtures/cell.yaml", p)
    return p


def test_each_level_applies_and_reads_back_cumulatively(cell):
    for lv in ("L0", "L1", "L2"):
        ladder.apply(cell, lv)
        cfg = load_config(str(cell))
        assert ladder.detect(cfg) == lv and ladder.holds(cfg, lv) == []
    cfg = load_config(str(cell))
    assert cfg.pick.mode == "scripted" and cfg.view("top").enabled and cfg.decision.max_relooks_per_face == 2
    ladder.apply(cell, "L0")
    cfg = load_config(str(cell))
    assert not cfg.view("top").enabled and cfg.decision.max_relooks_per_face == 0 and cfg.decision.max_regrasps == 0
    assert [v.name for v in cfg.active_views()] == ["side"]
    text = cell.read_text()                                   # comments and layout kept
    assert "# an unsure face is looked at again" in text and "# to turn on: record waypoint inspect_bottom" in text


def test_policy_levels_need_an_export_and_l4_turns_on_staged_bottom_and_brick_roi(cell):
    with pytest.raises(Exception, match="policy_export"):
        ladder.apply(cell, "L3")
    d = yaml.safe_load(cell.read_text())
    assert d["pick"]["mode"] == "scripted"                    # a refused level changes nothing
    from secondlook.core.yaml_edit import set_section_key, set_view_key
    cell.write_text(set_section_key(cell.read_text(), "pick", "policy_export", "exports/act"))
    with pytest.raises(Exception, match="staged_roi is not set"):          # drawn on site first
        ladder.apply(cell, "L4")
    cell.write_text(set_view_key(cell.read_text(), "top", "staged_roi", [100, 100, 200, 200]))
    ladder.apply(cell, "L4")
    cfg = load_config(str(cell))
    assert ladder.detect(cfg) == "L4" and cfg.flow == "staged" and cfg.pick.mode == "policy"
    assert cfg.view("bottom").enabled and cfg.view("side").roi_mode == "brick" and cfg.decision.require_faces == 4


def test_l5_is_refused_because_parts_are_not_built(cell):
    before = cell.read_text()
    with pytest.raises(ladder.LadderError, match="detect-and-pick .* shadow twin"):
        ladder.apply(cell, "L5")
    assert cell.read_text() == before


def test_a_config_outside_the_ladder_has_no_level(cell):
    cfg = load_config(str(cell))
    cfg.decision.max_looks = 7
    assert ladder.detect(cfg) is None


def test_streak_resets_on_error_and_fires_once():
    s = ladder.Streak("L1", need=3)
    assert [s.brick(v) for v in ("GOOD", "DEFECTIVE", "ABORTED", "GOOD", "REVIEW")] == [False] * 5
    assert s.brick("GOOD") is True and s.brick("GOOD") is False
    s2 = ladder.Streak("L1", need=2)
    s2.brick("GOOD")
    s2.error()                                                # operator stop / camera moved
    assert s2.brick("GOOD") is False and s2.brick("GOOD") is True
    assert ladder.Streak(None, need=1).brick("GOOD") is False # no level: never passes


def test_ten_bricks_without_error_store_the_pass(cell, tmp_path):
    ladder.apply(cell, "L0")
    cfg = load_config(str(cell))
    cfg.mock.pick_fail_rate = 0.0
    db = tmp_path / "r.db"
    run(cfg, RunOptions(arm="mock", bricks=12, publish=False, db=str(db), quiet=True, control=False))
    rows = sqlite3.connect(db).execute("SELECT level, source, bricks, t_wall FROM ladder_passes").fetchall()
    assert len(rows) == 1 and rows[0][:3] == ("L0", "mock", 10) and rows[0][3] > 0
    st = ladder.status_lines(cfg, str(db))
    assert any(line.startswith("> L0") and "(mock, run" in line for line in st)
    assert st[-1].startswith("highest level passed on the real arm: none")     # mock passes do not count


def test_nine_bricks_do_not_pass(cell, tmp_path):
    ladder.apply(cell, "L0")
    cfg = load_config(str(cell))
    cfg.mock.pick_fail_rate = 0.0
    db = tmp_path / "r.db"
    run(cfg, RunOptions(arm="mock", bricks=9, publish=False, db=str(db), quiet=True, control=False))
    assert sqlite3.connect(db).execute("SELECT count(*) FROM ladder_passes").fetchone()[0] == 0


def test_highest_passed_goes_level_by_level():
    ps = [{"level": "L0", "source": "real"}, {"level": "L2", "source": "real"}, {"level": "L1", "source": "sim"}]
    assert ladder.highest_passed(ps, "real") == "L0"          # L1 not passed on the real arm: L2 does not count
    ps.append({"level": "L1", "source": "real"})
    assert ladder.highest_passed(ps, "real") == "L2"


def test_cli_apply_and_status(cell, tmp_path, capsys):
    from secondlook.cli import build_parser
    a = build_parser().parse_args(["--config", str(cell), "ladder", "apply", "l1", "--db", str(tmp_path / "x.db")])
    assert a.func(a) == 0
    out = capsys.readouterr().out
    assert "level L1" in out and "WARNING: L0 has not passed on the real arm" in out
    a = build_parser().parse_args(["--config", str(cell), "ladder", "apply", "L5"])
    assert a.func(a) == 1 and "not built" in capsys.readouterr().out


def test_shown_level_never_above_highest_passed_plus_one():
    ps = [{"level": "L0", "source": "real"}, {"level": "L0", "source": "mock"}, {"level": "L1", "source": "mock"}]
    assert ladder.shown("L2", [], "real") == {"current": "L0", "config": "L2", "capped": True,
                                               "highest_passed": None, "cap": "L0", "source": "real"}
    assert ladder.shown("L2", ps, "real")["current"] == "L1"           # L0 passed on the real arm
    assert ladder.shown("L2", ps, "mock")["current"] == "L2" and not ladder.shown("L2", ps, "mock")["capped"]
    assert ladder.shown("L0", [], None)["current"] == "L0" and ladder.shown(None, [], None)["current"] is None


def test_shipped_cell_yaml_is_at_l0():
    assert ladder.detect(load_config("tests/fixtures/cell.yaml")) == "L0"
