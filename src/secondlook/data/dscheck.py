"""`secondlook dataset check <dir> [<dir> ...]`: list bad episodes of a recorded demo dataset before training.

Reads only, deletes nothing. For every episode: keep, or drop with each reason found:
  length        much shorter (< SHORT_FRAC x median) or longer (> LONG_FRAC x median) than the dataset median
  gripper       the gripper action never goes below the dataset's close level (midpoint of the median
                per-episode open and closed values), or barely changes at all (< GRIP_MIN_SPAN units)
  arm           total range of the arm joints (state, gripper excluded) < MOVE_FRAC x the dataset median
  camera        frames missing or undecodable; or frozen: a run of identical frames longer than both
                FROZEN_S seconds and FROZEN_K x that camera's median longest run in the dataset
  task          no task text
  camera order  an episode's camera looks like another camera (first frame closer to the other camera's
                median first frame), or (several datasets) the camera list differs from the first dataset's
Thresholds are relative to the dataset itself, so a sim dataset and a real one are judged by their own norm.
The reading runs in Physical AI Studio's Python (pyarrow; see dsread.py); the rules run here.
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

SHORT_FRAC, LONG_FRAC = 0.5, 2.0
MOVE_FRAC = 0.25
GRIP_MIN_SPAN = 5.0
FROZEN_S, FROZEN_K = 2.0, 3.0
DEFAULT_STUDIO_PY = "~/physical-ai-hackathon/physical-ai-studio/application/backend/.venv/bin/python"


@dataclass
class Verdict:
    dataset: str
    episode: int
    length: int
    reasons: list[str] = field(default_factory=list)

    @property
    def keep(self) -> bool:
        return not self.reasons


def read(root: str, python: Optional[str] = None, episodes: Optional[str] = None) -> tuple[dict, list[dict]]:
    """Run the reader worker; returns (dataset info, episode summaries)."""
    py = os.path.expanduser(python or os.environ.get("SECONDLOOK_STUDIO_PYTHON") or DEFAULT_STUDIO_PY)
    if not Path(py).is_file():
        raise FileNotFoundError(f"{py}: Physical AI Studio's Python not found (it reads the parquet files); "
                                "pass --python or set studio.python in cell.yaml")
    src = str(Path(__file__).resolve().parents[2])
    cmd = [py, "-m", "secondlook.data.dsread", root] + (["--episodes", episodes] if episodes else [])
    env = dict(os.environ, PYTHONPATH=src + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"reading {root} failed: {r.stderr.strip()[-600:]}")
    lines = [json.loads(x) for x in r.stdout.splitlines() if x.strip().startswith("{")]
    info = next((x for x in lines if "dataset" in x), {})
    return info, [x for x in lines if "episode" in x]


def _longest_identical(diffs: list) -> int:
    best = cur = 0
    for d in diffs:
        if d is not None and d == 0.0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best + 1 if best else 0               # n identical differences = n + 1 identical frames


def _median(v: list[float]) -> float:
    return statistics.median(v) if v else 0.0


def _first(ep: dict, cam: str) -> Optional[np.ndarray]:
    f = (ep["cameras"].get(cam) or {}).get("first")
    if f is None:
        return None
    a = np.asarray(f, np.float32)
    a = a - a.mean()
    return a / (np.linalg.norm(a) or 1.0)


def check(info: dict, eps: list[dict], name: str = "") -> list[Verdict]:
    fps = float(info.get("fps") or 30)
    cams = info.get("cameras") or []
    names = info.get("joint_names") or []
    gi = names.index("gripper") if "gripper" in names else -1
    out = []
    lengths = [e["length"] for e in eps]
    med_len = _median(lengths)
    grip = {e["episode"]: [a[gi] for a in e["action"]] for e in eps if e["action"]}
    g_open = _median([max(v) for v in grip.values() if v])
    g_closed = _median([min(v) for v in grip.values() if v])
    close_level = (g_open + g_closed) / 2
    travel = {}
    for e in eps:
        st = np.asarray(e["state"], np.float32) if e["state"] else None
        if st is not None and st.ndim == 2 and len(st):
            arm = [j for j in range(st.shape[1]) if j != (gi % st.shape[1])]
            travel[e["episode"]] = float(sum(st[:, j].max() - st[:, j].min() for j in arm))
    med_travel = _median(list(travel.values()))
    runs = {c: _median([_longest_identical(e["cameras"][c]["diffs"]) for e in eps if c in e["cameras"]])
            for c in cams}
    ref = {}
    for c in cams:                                   # each camera's typical first frame
        fs = [f for f in (_first(e, c) for e in eps) if f is not None]
        if fs:
            m = np.median(np.stack(fs), axis=0)
            m = m - m.mean()
            ref[c] = m / (np.linalg.norm(m) or 1.0)
    for e in eps:
        v = Verdict(name, e["episode"], e["length"])
        n = e["length"]
        if med_len and n < SHORT_FRAC * med_len:
            v.reasons.append(f"too short: {n} frames, median {med_len:.0f}")
        elif med_len and n > LONG_FRAC * med_len:
            v.reasons.append(f"too long: {n} frames, median {med_len:.0f}")
        if e.get("meta_length") is not None and e["meta_length"] != n:
            v.reasons.append(f"episode table says {e['meta_length']} frames, the data has {n}")
        g = grip.get(e["episode"])
        if not g:
            v.reasons.append("no action data")
        elif max(g) - min(g) < GRIP_MIN_SPAN:
            v.reasons.append(f"gripper never closes: action stays {min(g):.0f}..{max(g):.0f}")
        elif min(g) > close_level and g_open - g_closed >= GRIP_MIN_SPAN:
            v.reasons.append(f"gripper never closes: lowest {min(g):.0f}, the dataset closes below {close_level:.0f}")
        t = travel.get(e["episode"])
        if t is None:
            v.reasons.append("no state data")
        elif med_travel and t < MOVE_FRAC * med_travel:
            v.reasons.append(f"arm barely moves: joint range {t:.0f} in total, median {med_travel:.0f}")
        for c in cams:
            s = e["cameras"].get(c)
            short = c.rsplit(".", 1)[-1]
            if s is None:
                v.reasons.append(f"camera {short}: missing")
                continue
            if s["missing"]:
                v.reasons.append(f"camera {short}: {s['missing']} of {s['n']} frames missing or unreadable")
            run = _longest_identical(s["diffs"])
            if run > FROZEN_S * fps and run > FROZEN_K * runs.get(c, 0):
                v.reasons.append(f"camera {short}: frozen for {run} frames ({run / fps:.1f} s; "
                                 f"dataset median longest repeat {runs.get(c, 0):.0f})")
        if not (e.get("task") or "").strip():
            v.reasons.append("missing task text")
        if len(ref) >= 2:
            for c in cams:
                f = _first(e, c)
                if f is None or c not in ref:
                    continue
                own = float(f @ ref[c])
                other = max(((float(f @ ref[o]), o) for o in ref if o != c), default=(None, None))
                if other[0] is not None and other[0] > own:
                    v.reasons.append(f"cameras in a different order: {c.rsplit('.', 1)[-1]} looks like "
                                     f"{other[1].rsplit('.', 1)[-1]}")
                    break
        out.append(v)
    return out


def order_problems(infos: list[dict]) -> list[str]:
    """Several datasets meant to be trained together: their camera lists must match the first one's."""
    if len(infos) < 2:
        return []
    first = infos[0].get("cameras") or []
    return [f"{i['dataset']}: cameras {i.get('cameras')} differ from {infos[0]['dataset']}: {first}"
            for i in infos[1:] if (i.get("cameras") or []) != first]


def run_check(roots: list[str], python: Optional[str] = None, episodes: Optional[str] = None,
              out=print, json_out: Optional[str] = None) -> list[Verdict]:
    infos, verdicts = [], []
    for root in roots:
        info, eps = read(root, python, episodes)
        infos.append(info)
        verdicts += check(info, eps, root)
    probs = order_problems(infos)
    bad_sets = {p.split(":", 1)[0] for p in probs}
    for v in verdicts:
        if v.dataset in bad_sets:
            v.reasons.append("cameras in a different order than the first dataset")
    for root in roots:
        out(f"{root}")
        out(f"  {'episode':>7}  {'frames':>6}  verdict  reason")
        for v in (x for x in verdicts if x.dataset == root):
            out(f"  {v.episode:>7}  {v.length:>6}  {'keep' if v.keep else 'DROP':7}  {'; '.join(v.reasons)}")
    for p in probs:
        out(f"  !! {p}")
    k = sum(v.keep for v in verdicts)
    out(f"keep {k}, drop {len(verdicts) - k} of {len(verdicts)} episodes (nothing was deleted)")
    if json_out:
        Path(json_out).write_text(json.dumps([{"dataset": v.dataset, "episode": v.episode, "length": v.length,
                                               "keep": v.keep, "reasons": v.reasons} for v in verdicts], indent=1))
    return verdicts
