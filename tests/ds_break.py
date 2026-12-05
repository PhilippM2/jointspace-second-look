"""Test helper, run with Studio's Python: copy the first 25 sim demos and break chosen episodes.

    <studio python> tests/ds_break.py <src dataset> <out dataset> [--reorder]
Broken: 3 short (40 frames), 5 gripper never closes, 7 arm barely moves, 9 wrist frozen, 11 overview half
missing, 13 empty task text, 15 wrist and overview swapped. --reorder: also list the cameras the other way
round in info.json (a second recording set up differently).
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

src, out = Path(sys.argv[1]), Path(sys.argv[2])
reorder = "--reorder" in sys.argv
video = "--video" in sys.argv
if out.exists():
    shutil.rmtree(out)
(out / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
(out / "data" / "chunk-000").mkdir(parents=True)
W, O = "observation.images.wrist", "observation.images.overview"
t = pq.read_table(src / "data" / "chunk-000" / "file-000.parquet")
df = t.to_pandas()
df = df[df.episode_index < 25].copy()
if not reorder:
    df = df[~((df.episode_index == 3) & (df.frame_index >= 40))]
    m = df.episode_index == 5
    df.loc[m, "action"] = df.loc[m, "action"].apply(lambda a: np.r_[a[:5], 60.0].astype(np.float32))
    m = df.episode_index == 7
    s0, a0 = df.loc[m, "observation.state"].iloc[0], df.loc[m, "action"].iloc[0]
    df.loc[m, "observation.state"] = df.loc[m, "observation.state"].apply(lambda s: np.r_[s0[:5], s[5]].astype(np.float32))
    df.loc[m, "action"] = df.loc[m, "action"].apply(lambda a: np.r_[a0[:5], a[5]].astype(np.float32))
    m = df.episode_index == 9
    first = df.loc[m, W].iloc[0]
    df.loc[m, W] = [first] * int(m.sum())
    m = df.index[df.episode_index == 11]
    for i in m[::2]:
        df.at[i, O] = {"bytes": None, "path": None}
    df.loc[df.episode_index == 13, "task_index"] = 1   # task 1 has empty text (added below)
    m = df.episode_index == 15
    df.loc[m, [W, O]] = df.loc[m, [O, W]].values
df = df.reset_index(drop=True)
e = pq.read_table(src / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
e = e.filter(pa.compute.less(e["episode_index"], 25))
info = json.loads((src / "meta" / "info.json").read_text())
if video:
    import io
    import av
    from PIL import Image
    fps = info["fps"]
    cols = {}
    for key in (W, O):
        path = out / "videos" / key / "chunk-000" / "file-000.mp4"
        path.parent.mkdir(parents=True)
        h, w = info["features"][key]["shape"][:2]
        t0s, t1s, t = [], [], 0.0
        with av.open(str(path), "w") as c:
            st = c.add_stream("libx264", rate=fps)
            st.width, st.height, st.pix_fmt = w, h, "yuv420p"
            for ep, g in df.groupby("episode_index", sort=True):
                t0s.append(t)
                for v in g[key]:
                    b = v.get("bytes") if isinstance(v, dict) else None
                    if not b:                # a lost frame: the video simply has fewer frames
                        continue
                    img = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
                    for pk in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                        c.mux(pk)
                    t += 1.0 / fps
                t1s.append(t)
            for pk in st.encode():
                c.mux(pk)
        cols[key] = (t0s, t1s)
        info["features"][key]["dtype"] = "video"
    info["video_path"] = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    df = df.drop(columns=[W, O])
    for key, (t0s, t1s) in cols.items():
        e = e.append_column(f"videos/{key}/chunk_index", pa.array([0] * e.num_rows))
        e = e.append_column(f"videos/{key}/file_index", pa.array([0] * e.num_rows))
        e = e.append_column(f"videos/{key}/from_timestamp", pa.array(t0s))
        e = e.append_column(f"videos/{key}/to_timestamp", pa.array(t1s))
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out / "data" / "chunk-000" / "file-000.parquet")
else:
    pq.write_table(pa.Table.from_pandas(df, schema=t.schema, preserve_index=False),
                   out / "data" / "chunk-000" / "file-000.parquet")
pq.write_table(e, out / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
tasks = pq.read_table(src / "meta" / "tasks.parquet").to_pandas()
if "task" not in tasks.columns:                    # LeRobot keeps the task text as the pandas index
    tasks = tasks.reset_index().rename(columns={tasks.index.name or "index": "task"})
tasks = pd.concat([tasks, pd.DataFrame({"task_index": [1], "task": [""]})], ignore_index=True)
pq.write_table(pa.Table.from_pandas(tasks, preserve_index=False), out / "meta" / "tasks.parquet")
info["total_episodes"] = 25
if reorder:
    f = info["features"]
    info["features"] = {k: f[k] for k in [O, W] + [k for k in f if k not in (O, W)]}
(out / "meta" / "info.json").write_text(json.dumps(info, indent=4))
print("ok")
