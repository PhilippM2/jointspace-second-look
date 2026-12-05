"""flow: station: the brick is inspected lying on the pick station (arm parked), then picked and sorted.
Second look (ladder L1): unsure after look 1 -> pick, turn 90 deg, set down, park, look again."""
import sqlite3

import numpy as np
import pytest

from secondlook.core import ladder
from secondlook.core.clock import SimClock
from secondlook.core.config import ConfigError, load_config, parse_config
from secondlook.core.state_machine import Cell
from secondlook.vision.base import InspectionResult

STATION = "tests/fixtures/cell_station.yaml"

from secondlook.core.mock_world import MockWorld as runner_world  # noqa: E402


def cfg(max_looks=1, **dec):
    c = load_config(STATION)
    c.decision.max_looks = max_looks
    for k, v in dec.items():
        setattr(c.decision, k, v)
    return c


class Insp:
    """Scores in order; None = nothing on the station."""
    view = "side"

    def __init__(self, scores):
        self.scores, self.calls = list(scores), 0

    def inspect(self):
        self.calls += 1
        s = self.scores.pop(0)
        return InspectionResult(False, None, 1.0, 1.0) if s is None else InspectionResult(True, s, 5.0, 8.0, threshold=0.5)


class Arm:
    def __init__(self, grasps=()):
        self.calls, self.grasps = [], list(grasps)

    def __getattr__(self, name):
        def f(*a):
            self.calls.append((name, *a))
            if name == "grasp_check":
                return self.grasps.pop(0) if self.grasps else "ok"
        return f


def cell(c, scores, grasps=()):
    arm, insp = Arm(grasps), Insp(scores)
    v = c.view("side")
    return Cell(arm, [(v, insp)], c.decision, SimClock(), flow="station", bins=c.bins,
                grasp_retries=c.pick_station.grasp_retries), arm, insp


def names(arm):
    return [c[0] for c in arm.calls]


def test_clean_first_look_is_good_and_picked_once():
    c, arm, insp = cell(cfg(max_looks=2), [0.30])
    r = c.sort_one(1)
    assert r.verdict == "GOOD" and r.looks_used == 1 and insp.calls == 1
    assert names(arm) == ["park", "station_pick", "grasp_check", "station_lift", "place", "park"]
    assert ("place", "good") in arm.calls and r.looks[0].face == "front"


def test_clear_defect_goes_to_the_bad_bin_without_a_second_look():
    c, arm, _ = cell(cfg(max_looks=2), [0.80])
    r = c.sort_one(1)
    assert r.verdict == "DEFECTIVE" and r.looks_used == 1 and ("place", "defect") in arm.calls
    assert "station_turn" not in names(arm)


def test_unsure_at_l0_is_one_look_to_review():
    c, arm, _ = cell(cfg(max_looks=1), [0.53])
    r = c.sort_one(1)
    assert r.verdict == "REVIEW" and r.looks_used == 1 and "station_turn" not in names(arm)


def test_unsure_at_l1_turns_the_brick_and_looks_at_the_side():
    c, arm, insp = cell(cfg(max_looks=2), [0.53, 0.80])
    r = c.sort_one(1)
    assert names(arm) == ["park", "station_pick", "grasp_check", "station_turn", "park",
                          "station_pick", "grasp_check", "station_lift", "place", "park"]
    assert ("station_turn", 90.0) in arm.calls
    assert [lk.face for lk in r.looks] == ["front", "side"] and insp.calls == 2
    assert r.verdict == "DEFECTIVE" and "side" in r.reason                  # clear defect on the side: bad bin


def test_second_look_combines_with_the_per_face_rule():
    """per_face_median: brick score = worst face median. A clean side does not clear an unsure front."""
    c, _, _ = cell(cfg(max_looks=2), [0.53, 0.30])
    r = c.sort_one(1)
    assert r.looks_used == 2 and r.verdict == "REVIEW"
    assert set(r.face_scores) == {"front", "side"}


def test_missed_grasp_retries_once_then_places():
    c, arm, _ = cell(cfg(), [0.30], grasps=["empty", "ok"])
    r = c.sort_one(1)
    assert r.verdict == "GOOD" and r.regrasps == 1
    assert names(arm)[:6] == ["park", "station_pick", "grasp_check", "station_release", "station_pick", "grasp_check"]


def test_missed_twice_is_missed_pick_and_nothing_is_placed():
    c, arm, _ = cell(cfg(), [0.30], grasps=["empty", "empty"])
    r = c.sort_one(1)
    assert r.verdict == "ABORTED" and r.reason.startswith("MISSED PICK")
    assert "place" not in names(arm) and names(arm)[-1] == "park"


def test_station_empty_check_is_reused_as_the_first_look():
    c, arm, insp = cell(cfg(), [None, 0.30])
    assert c.station_empty() == "Station empty: put a brick on the pick station"
    assert c.station_empty() is None                                       # brick placed: the look is kept ...
    r = c.sort_one(1)
    assert insp.calls == 2 and r.verdict == "GOOD"                          # ... and used: no second capture
    assert names(arm)[0] == "station_pick"                                  # already parked for the check


def test_brick_gone_after_the_turn_is_lost():
    c, arm, _ = cell(cfg(max_looks=2), [0.53, None])
    r = c.sort_one(1)
    assert r.verdict == "LOST" and "place" not in names(arm)


# ---------------------------------------------------------------- config and ladder
def test_station_config_is_l0_and_l1_only_adds_the_second_look(tmp_path):
    assert ladder.detect(load_config(STATION)) == "L0"
    p = tmp_path / "cell.yaml"
    p.write_text(open(STATION).read())
    ch = ladder.apply(p, "L1")
    assert ch == ["decision.max_looks: 1 -> 2"]
    c = load_config(p)
    assert ladder.detect(c) == "L1" and c.decision.max_looks == 2
    with pytest.raises(ladder.LadderError, match="not defined for flow: station"):
        ladder.apply(p, "L2")
    assert "second look" in ladder.describe("L1", "station")


def test_station_config_checks():
    import yaml
    d = yaml.safe_load(open(STATION))
    d["views"][0]["enabled"] = True                                         # top view on as well
    with pytest.raises(ConfigError, match="exactly one enabled view"):
        parse_config(d)
    d = yaml.safe_load(open(STATION))
    d["views"][1]["faces"] = ["front", "studs"]
    with pytest.raises(ConfigError, match="names the brick's sides"):
        parse_config(d)
    d = yaml.safe_load(open("tests/fixtures/cell.yaml"))
    d["views"][1]["faces"] = ["front", "side"]                             # "side" only in the station flow
    with pytest.raises(ConfigError, match="faces"):
        parse_config(d)


def test_station_waypoints_need_no_inspect_pose_but_the_park_pose(tmp_path):
    from secondlook.arm.waypoints import Waypoints
    wp = Waypoints(tmp_path / "w.yaml", "x")
    for n in ("home", "above_pick", "pick", "above_good", "drop_good", "above_bad", "drop_bad",
              "above_review", "drop_review"):
        wp.set(n, [0] * 6)
    assert wp.missing("scripted", 3, "review", "station", "home") == []
    assert wp.missing("scripted", 3, "review", "station", "clear") == ["clear"]
    assert "inspect" in wp.missing("scripted", 3, "review", "direct")


# ---------------------------------------------------------------- the whole loop on the mock arm
def test_mock_run_station_flow_logs_bricks_and_missed_pick(tmp_path):
    from secondlook.core.runner import RunOptions, run
    c = cfg(max_looks=2)
    c.mock.pick_fail_rate = 0.5
    c.mock.seed = 1
    c.camera_check.enabled = False                                          # slow per brick; not under test
    db = str(tmp_path / "r.db")
    recs = run(c, RunOptions(arm="mock", publish=False, db=db, quiet=True, bricks=30))
    assert recs and all(r.verdict in ("GOOD", "DEFECTIVE", "REVIEW", "ABORTED") for r in recs)
    assert recs[-1].verdict == "ABORTED" and recs[-1].reason.startswith("MISSED PICK")   # stops the run
    con = sqlite3.connect(db)
    kinds = [k for (k,) in con.execute("SELECT json_extract(json, '$.data.kind') FROM events WHERE type='alert'")]
    assert "missed_pick" in kinds and "grasp_missed" in kinds
    assert all(r.looks[0].view == "side" and r.looks[0].face == "front" for r in recs)


def test_mock_run_ends_when_the_station_stays_empty(tmp_path, monkeypatch):
    from secondlook.core import mock_world, runner
    from secondlook.core.runner import RunOptions, run
    monkeypatch.setattr(mock_world, "MockWorld", lambda n, *a: runner_world(3, *a))
    c = cfg()
    c.mock.pick_fail_rate = 0.0
    c.camera_check.enabled = False
    db = str(tmp_path / "r.db")
    recs = run(c, RunOptions(arm="mock", publish=False, db=db, quiet=True, bricks=0))      # no brick limit
    assert len(recs) == 3 and "EMPTY" not in {r.verdict for r in recs}
    con = sqlite3.connect(db)
    msgs = [m for (m,) in con.execute("SELECT json_extract(json, '$.data.message') FROM events WHERE type='alert' "
                                      "AND json_extract(json, '$.data.kind') = 'station_empty'")]
    assert msgs == ["Station empty: put a brick on the pick station"]          # then the run ends


# ---------------------------------------------------------------- RobotArm station moves (fake robot)
def test_robot_turn_sets_the_brick_down_turned_then_opens(tmp_path):
    from tests.test_arm import FakeRobot, make_arm
    robot = FakeRobot(q0=[0, 10, 20, 60, 0, 10], gain=1.0)
    arm, _ = make_arm(tmp_path, robot, flow="station")
    arm.station_turn(90)
    sent = np.array(robot.sent)
    pick = np.array(arm.wp.get("pick"))
    du = 90 * arm.roll_units_per_degree
    low = [q for q in sent if np.allclose(q[:4], pick[:4], atol=0.5)]
    assert any(abs(abs(q[4] - pick[4]) - du) < 1.0 and q[5] < 30 for q in low)  # at pick height, turned, closed
    assert robot.q[5] == pytest.approx(arm.cfg.arm.gripper.open, abs=0.5)        # released
    assert np.allclose(robot.q[:5], arm.wp.get("above_pick")[:5], atol=0.5)      # and back up


def test_robot_park_does_not_move_when_parked(tmp_path):
    from tests.test_arm import FakeRobot, make_arm
    robot = FakeRobot(gain=1.0)
    arm, _ = make_arm(tmp_path, robot)
    arm.park()
    n = len(robot.sent)
    arm.park()
    assert len(robot.sent) == n
