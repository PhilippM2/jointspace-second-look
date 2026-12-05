"""`secondlook dataset check`: keep/drop per episode with the reason, nothing deleted."""
import hashlib
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from secondlook.data.dscheck import DEFAULT_STUDIO_PY, check, order_problems, run_check

INFO = {"fps": 15, "cameras": ["observation.images.wrist", "observation.images.overview"],
        "joint_names": ["a", "b", "c", "d", "e", "gripper"], "dataset": "d"}


def _ep(i, n=200, grip=(0, 60), move=True, frozen=None, missing=0, task="pick", swap=False):
    rng = np.random.default_rng(i)
    t = np.linspace(0, 1, n)
    state = [[50 * np.sin(3 * x) * move, 40 * x * move, 0, 0, 0, grip[0] if x > 0.5 else grip[1]] for x in t]
    w, o = rng.normal(0, 1, 768) + np.linspace(0, 50, 768), rng.normal(0, 1, 768) + np.r_[np.full(384, 80), np.zeros(384)]
    cams = {}
    for k, first in (("observation.images.wrist", o if swap else w), ("observation.images.overview", w if swap else o)):
        diffs = [None] + [0.0 if frozen == k else 1.0 + (j % 5 == 0) for j in range(n - 1)]
        cams[k] = {"n": n, "missing": missing if k.endswith("overview") else 0, "diffs": diffs, "first": list(first)}
    return {"episode": i, "length": n, "meta_length": n, "task": task, "state": state, "action": state, "cameras": cams}


def test_each_rule_drops_its_episode_and_keeps_the_rest():
    eps = [_ep(i) for i in range(10)] + [_ep(10, n=60), _ep(11, grip=(60, 60)), _ep(12, move=False),
                                         _ep(13, frozen="observation.images.wrist"), _ep(14, missing=9),
                                         _ep(15, task="  "), _ep(16, swap=True), _ep(17, n=500)]
    v = {x.episode: x for x in check(INFO, eps, "d")}
    assert all(v[i].keep for i in range(10))
    want = {10: "too short", 11: "gripper never closes", 12: "arm barely moves", 13: "camera wrist: frozen",
            14: "camera overview: 9 of 200 frames missing", 15: "missing task text",
            16: "cameras in a different order", 17: "too long"}
    for i, text in want.items():
        assert not v[i].keep and len(v[i].reasons) == 1 and v[i].reasons[0].startswith(text), (i, v[i].reasons)


def test_gripper_that_closes_only_half_way_counts_as_never_closing():
    eps = [_ep(i) for i in range(6)] + [_ep(6, grip=(45, 60))]          # close level is 30
    v = check(INFO, eps)[-1]
    assert v.reasons == ["gripper never closes: lowest 45, the dataset closes below 30"]


def test_camera_list_must_match_across_datasets():
    a, b = dict(INFO, dataset="a"), dict(INFO, dataset="b", cameras=list(reversed(INFO["cameras"])))
    assert order_problems([a, dict(INFO, dataset="c")]) == []
    assert order_problems([a, b])[0].startswith("b: cameras")


STUDIO = Path(os.path.expanduser(os.environ.get("SECONDLOOK_STUDIO_PYTHON", DEFAULT_STUDIO_PY)))
DEMOS = Path("work_sim/demos")
needs_studio = pytest.mark.skipif(not (STUDIO.is_file() and (DEMOS / "meta" / "info.json").is_file()),
                                  reason="needs Physical AI Studio's Python and the sim demos (work_sim/demos)")


def _digest(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.md5(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@needs_studio
def test_the_25_sim_demos_are_all_kept_and_nothing_is_touched():
    before = _digest(DEMOS)
    v = run_check([str(DEMOS)], str(STUDIO), "0:25", out=lambda s: None)
    assert len(v) == 25 and all(x.keep for x in v), [(x.episode, x.reasons) for x in v if not x.keep]
    assert _digest(DEMOS) == before


@needs_studio
@pytest.mark.parametrize("fmt", ["images", "video"])
def test_broken_copies_are_dropped_with_their_reason(tmp_path, fmt):
    bad = tmp_path / "broken"
    subprocess.run([str(STUDIO), "tests/ds_break.py", str(DEMOS), str(bad)] + (["--video"] if fmt == "video" else []),
                   check=True, capture_output=True)
    before = _digest(bad)
    lines = []
    v = {x.episode: x for x in run_check([str(bad)], str(STUDIO), out=lines.append, json_out=str(tmp_path / "v.json"))}
    want = {3: "too short", 5: "gripper never closes", 7: "arm barely moves", 9: "camera wrist: frozen",
            11: "camera overview: 102 of 203 frames missing", 13: "missing task text",
            15: "cameras in a different order: wrist looks like overview"}
    assert {i for i, x in v.items() if not x.keep} == set(want)
    for i, text in want.items():
        assert any(r.startswith(text) for r in v[i].reasons), (i, v[i].reasons)
    assert lines[-1] == "keep 18, drop 7 of 25 episodes (nothing was deleted)"
    assert _digest(bad) == before and (tmp_path / "v.json").is_file()


@needs_studio
def test_a_second_dataset_with_the_cameras_the_other_way_round(tmp_path):
    other = tmp_path / "reordered"
    subprocess.run([str(STUDIO), "tests/ds_break.py", str(DEMOS), str(other), "--reorder"], check=True,
                   capture_output=True)
    lines = []
    v = run_check([str(DEMOS), str(other)], str(STUDIO), "0:25", out=lines.append)
    assert all(x.keep for x in v if x.dataset == str(DEMOS))
    assert all(not x.keep and "different order than the first dataset" in x.reasons[-1]
               for x in v if x.dataset == str(other))
    assert any(line.startswith("  !! ") for line in lines)
