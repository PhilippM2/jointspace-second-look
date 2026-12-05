"""`secondlook deck`: one self-contained HTML deck; missing numbers say "not measured"; HEVC -> H.264."""
import re
import shutil
import subprocess

import pytest

from secondlook.core.config import load_config
from secondlook.core.runner import RunOptions
from secondlook.eval.deck import SLIDES, build_deck, codec
from secondlook.eval.report import build_report
from secondlook.eval.trials import eval_sort
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("deck")
    db = str(tmp / "d.db")
    cfg = load_config(CELL)
    cfg.camera_check.enabled = False
    eval_sort(cfg, "config/trial_plan.scenarios.csv", RunOptions(arm="mock", publish=False, db=db, quiet=True))
    return build_report(db, str(tmp / "rep"), cfg=cfg), tmp


def test_deck_has_every_slide_in_order_and_is_self_contained(report):
    rep, tmp = report
    out = build_deck(str(rep), None, str(tmp / "deck.html"))
    html = out.read_text()
    ids = re.findall(r'<section class="slide[^"]*" id="([^"]+)"', html)
    assert ids == SLIDES
    assert not re.search(r'(src|href)="(https?:)?//', html)                 # nothing loaded from anywhere
    assert html.count("data:image/png;base64,") >= 1                     # one look vs second look at least
    assert "not measured" in html and "MOCK DATA" in html
    assert ">plain<" in html and ">foreign_item<" in html                   # per-scenario table
    if shutil.which("node"):
        r = subprocess.run(["node", "tests/js/deck_keys.test.mjs", str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_hevc_clip_is_converted_to_h264_and_placed_by_name(report):
    rep, tmp = report
    clips = tmp / "clips"
    clips.mkdir()
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10", "-t", "1",
                        "-c:v", "libx265", "-tag:v", "hvc1", str(clips / "second_look_a.mp4")], capture_output=True)
    if r.returncode != 0:
        pytest.skip("ffmpeg has no libx265")
    shutil.copy(clips / "second_look_a.mp4", clips / "zzz_other.mp4")
    out = build_deck(str(rep), str(clips), str(tmp / "deck2.html"))
    conv = tmp / "deck2_clips" / "second_look_a.h264.mp4"
    assert codec(clips / "second_look_a.mp4") == "hevc" and codec(conv) == "h264"
    html = out.read_text()
    sec = html[html.index('id="second_look"'):html.index('id="live"')]
    live = html[html.index('id="live"'):html.index('id="scenario"')]
    assert "second_look_a.mp4" in sec and "converted from HEVC to H.264" in sec
    assert "zzz_other.mp4" in live                                            # unknown names go to live


def test_cli_refuses_a_folder_without_report_data(tmp_path):
    from secondlook.cli import main
    with pytest.raises(SystemExit, match="report_meta.json"):
        main(["--config", CELL, "deck", "--report", str(tmp_path), "--out", str(tmp_path / "d.html")])
