"""Worker: read a LeRobot v3 dataset and print one compact JSON line per episode (then one for the dataset).

Runs in Physical AI Studio's Python (it has pyarrow; our runtime env does not):
    <studio python> -m secondlook.data.dsread <dataset dir> [--episodes 0:25]
Only reads. Images stored in the parquet (dtype image) and MP4 videos (dtype video, decoded with PyAV) are
both supported. Per camera and frame it keeps a 32x24 grey thumbnail difference to the previous frame, the
count of missing or undecodable frames, and the first frame's thumbnail (for the camera-order check).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

THUMB = (32, 24)


def _thumb_from_bytes(b) -> "np.ndarray | None":
    if not b:
        return None
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(b)).convert("L").resize(THUMB)
    except Exception:  # noqa: BLE001 - an undecodable frame counts as missing
        return None
    return np.asarray(im, np.float32)


def _thumb_from_array(a) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.fromarray(a).convert("L").resize(THUMB), np.float32)


def _camera_summary(thumbs: list) -> dict:
    missing = sum(t is None for t in thumbs)
    diffs, prev = [], None
    for t in thumbs:
        if t is None:
            diffs.append(None)
            continue
        diffs.append(None if prev is None else round(float(np.abs(t - prev).mean()), 3))
        prev = t
    first = next((t for t in thumbs if t is not None), None)
    return {"n": len(thumbs), "missing": missing, "diffs": diffs,
            "first": None if first is None else [round(float(v), 1) for v in first.ravel()]}


def _video_thumbs(root: Path, info: dict, key: str, ep: dict, n: int) -> list:
    import av
    tpl = info.get("video_path") or "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    path = root / tpl.format(video_key=key, chunk_index=int(ep.get(f"videos/{key}/chunk_index", 0)),
                             file_index=int(ep.get(f"videos/{key}/file_index", 0)))
    t0 = float(ep.get(f"videos/{key}/from_timestamp", 0.0))
    t1 = float(ep.get(f"videos/{key}/to_timestamp", t0 + n / info["fps"]))
    out: list = []
    if not path.is_file():
        return [None] * n
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        c.seek(int(t0 / s.time_base), stream=s, backward=True)
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            if t < t0 - 0.5 / info["fps"]:
                continue
            if t >= t1 - 0.5 / info["fps"] or len(out) >= n:
                break
            out.append(_thumb_from_array(f.to_ndarray(format="rgb24")))
    return out + [None] * (n - len(out))


def main(argv=None) -> int:
    import pyarrow.parquet as pq
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--episodes", help="a:b range of episode indices")
    a = p.parse_args(argv)
    root = Path(a.root)
    info = json.loads((root / "meta" / "info.json").read_text())
    feats = info["features"]
    cams = [k for k, v in feats.items() if v.get("dtype") in ("image", "video")]
    tasks: dict[int, str] = {}
    tp = root / "meta" / "tasks.parquet"
    if tp.is_file():
        tt = pq.read_table(tp).to_pandas()
        if "task" in tt.columns:
            tasks = {int(i): t for i, t in zip(tt["task_index"], tt["task"])}
        else:                                           # LeRobot writes the task text as the index
            tasks = {int(i): str(t) for t, i in zip(tt.index, tt["task_index"])}
    eps_meta: dict[int, dict] = {}
    for f in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            eps_meta[int(r["episode_index"])] = r
    lo, hi = (int(x) for x in a.episodes.split(":")) if a.episodes else (0, 10 ** 9)
    files = sorted((root / "data").rglob("*.parquet"))
    import pandas as pd
    df = pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)
    names = feats.get("action", {}).get("names") or []
    for ep, g in df.groupby("episode_index", sort=True):
        ep = int(ep)
        if not lo <= ep < hi:
            continue
        g = g.sort_values("frame_index")
        n = len(g)
        ti = g["task_index"].iloc[0] if "task_index" in g else None
        task = tasks.get(int(ti)) if ti is not None and not pd.isna(ti) else None
        cam = {}
        for k in cams:
            if feats[k]["dtype"] == "image":
                col = g[k] if k in g else [None] * n
                cam[k] = _camera_summary([_thumb_from_bytes(v.get("bytes") if isinstance(v, dict) else None)
                                          for v in col])
            else:
                cam[k] = _camera_summary(_video_thumbs(root, info, k, eps_meta.get(ep, {}), n))
        row = {"episode": ep, "length": n, "meta_length": (eps_meta.get(ep) or {}).get("length"), "task": task,
               "state": [list(map(float, v)) for v in g["observation.state"]] if "observation.state" in g else [],
               "action": [list(map(float, v)) for v in g["action"]] if "action" in g else [],
               "cameras": cam}
        print(json.dumps(row), flush=True)
    print(json.dumps({"dataset": str(root), "fps": info.get("fps"), "cameras": cams, "joint_names": names,
                      "total_episodes": info.get("total_episodes"), "codebase_version": info.get("codebase_version")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
