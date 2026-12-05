"""docs/CAPTURE_CHECKLIST.md: every capture command parses with the real CLI, and the counts match DATA_PLAN.md."""
import shlex
from collections import Counter
from pathlib import Path

from secondlook.cli import build_parser

DOC = Path(__file__).resolve().parents[1] / "docs" / "CAPTURE_CHECKLIST.md"


def _commands():
    return [ln for ln in DOC.read_text().splitlines() if ln.startswith("scripts/start.sh capture")]


def test_every_capture_command_parses():
    p = build_parser()
    for ln in _commands():
        a = p.parse_args(shlex.split(ln)[1:])                    # parse only: nothing is captured
        assert a.view in ("side", "top") and a.session


def test_counts_match_the_data_plan():
    n = Counter()
    p = build_parser()
    for ln in _commands():
        a = p.parse_args(shlex.split(ln)[1:])
        n[(a.view, a.split, a.label)] += a.count
    assert n[("side", "train", "good")] == 240 and n[("side", "train", "empty")] == 30
    for split in ("val", "test"):
        assert n[("side", split, "good")] == 40 and n[("side", split, "defect")] == 60 and n[("side", split, "empty")] == 15
    assert n[("top", "train", "good")] == 240 and n[("top", "train", "empty")] == 40
    assert n[("top", "val", "good")] == 40 and n[("top", "test", "good")] == 40


def test_no_command_moves_the_arm_and_side_faces_are_station_sides():
    """flow: station: the brick lies on the pick station, the arm stays parked; sides are front and side."""
    p = build_parser()
    for ln in _commands():
        a = p.parse_args(shlex.split(ln)[1:])
        assert a.arm is None, ln
        if a.view == "side" and a.face:
            assert a.face in ("front", "side"), ln


def test_splits_are_separate_sessions_and_bricks_do_not_leak():
    p = build_parser()
    sessions, bricks = {}, {}
    for ln in _commands():
        a = p.parse_args(shlex.split(ln)[1:])
        sessions.setdefault(a.session, set()).add(a.split)
        if a.brick_id:
            bricks.setdefault(a.brick_id, set()).add(a.split)
    assert all(len(s) == 1 for s in sessions.values())         # one session = one split
    assert all(len(s) == 1 for s in bricks.values())           # a brick is in exactly one split
