"""M3: calibration rules, presence, the OpenVINO inspector and benchmark on a tiny stand-in IR,
and (when a model was trained) that the training-env export loads in this runtime env."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from secondlook.inspect_train import calibrate as C
from secondlook.inspect_train.dataset import build, brick_id
from secondlook.vision.ov_inspector import OpenVINOInspector, OVModel, preprocess, presence_stat


def make_ir(path: Path) -> Path:
    """IR with Anomalib's output names: pred_score = mean brightness * 100, anomaly_map = channel mean."""
    import openvino as ov
    import openvino.opset13 as ops
    x = ops.parameter([-1, 3, 256, 256], np.float32, name="input")
    amap = ops.reduce_mean(x, np.array([1], np.int64), keep_dims=True)
    score = ops.multiply(ops.reduce_mean(x, np.array([1, 2, 3], np.int64), keep_dims=False), np.float32(100.0))
    score.output(0).set_names({"pred_score"})
    amap.output(0).set_names({"anomaly_map"})
    ov.save_model(ov.Model([score, amap], [x], "standin"), str(path / "model.xml"))
    return path / "model.xml"


def test_threshold_rules():
    t, how = C.choose_threshold([1, 2, 3], [5, 6])
    assert t == 4 and "zero missed" in how
    t, how = C.choose_threshold([1, 2, 3, 5.5, 7, 8], [5, 6])          # zero-miss would reject 50% of goods
    assert "F1-optimal" in how
    t, how = C.choose_threshold([1, 2], [])
    assert "UNVALIDATED" in how


def test_margin_covers_val_errors_and_is_clamped():
    m, n = C.choose_margin([1, 2, 4.4], [5, 6, 3.9], 4.0)               # errors 4.4 (good) and 3.9 (defect)
    assert n == 2 and m == pytest.approx(0.05, abs=1e-5)                # |0.5*4.4/4 - 0.5| = 0.05
    assert C.choose_margin([1], [9], 4.0) == (0.03, 0)
    assert C.choose_margin([1, 9], [5], 4.0)[0] == 0.15                 # clamped


def test_brick_id_from_filename():
    assert brick_id(Path("s1_003_B12_front.png")) == "B12"
    assert brick_id(Path("s1_003.png")) is None


def _dataset(root: Path):
    rng = np.random.default_rng(0)
    for split, n in (("train", 6), ("val", 5), ("test", 5)):
        for label, base in (("good", 60), ("defect", 160), ("empty", 20)):
            if split == "train" and label == "defect":
                continue
            d = root / "data" / "side" / split / label
            d.mkdir(parents=True)
            for i in range(n):
                img = np.clip(rng.normal(base, 5, (120, 160, 3)), 0, 255).astype(np.uint8)
                cv2.imwrite(str(d / f"{split}{label}_{i:03d}_B{i % 3}.jpg"), img)


def test_calibrate_test_presence_and_inspector(tmp_path):
    _dataset(tmp_path)
    cs = build(tmp_path / "data", "side", [10, 10, 100, 100], tmp_path / "work")
    mdir = tmp_path / "models" / "side"
    mdir.mkdir(parents=True)
    make_ir(mdir)
    cal = C.calibrate(mdir, cs)
    assert cal["val"]["auroc"] == 1.0 and "zero missed" in cal["method"]
    tst = C.test(mdir, cs, cal)
    assert tst["at_threshold"]["tp"] == 5 and tst["at_threshold"]["fp"] == 0
    assert "per_brick_false_reject" in tst
    pres = C.presence(cs, mdir)
    assert pres and "separates" in pres["note"] and (mdir / "presence_ref.png").is_file()
    C.write_metadata(mdir, "side", cs, cal, tst, pres)

    class Src:
        def __init__(self, v):
            self.v = v

        def read(self):
            return np.full((120, 160, 3), self.v, np.uint8)

        def close(self):
            pass
    good = OpenVINOInspector("side", mdir, Src(60), [10, 10, 100, 100])
    r = good.inspect()
    assert r.present and r.score < 0.5 - 0.08 and r.heatmap.shape == (256, 256) and r.raw_score is not None
    bad = OpenVINOInspector("side", mdir, Src(160), [10, 10, 100, 100]).inspect()
    assert bad.present and bad.score >= 0.5 + 0.08
    empty = OpenVINOInspector("side", mdir, Src(20), [10, 10, 100, 100]).inspect()
    assert not empty.present and empty.score is None and empty.presence_stat is not None
    meta = json.loads((mdir / "metadata.json").read_text())
    assert meta["frame_size"] == [160, 120] and "median" in meta["presence"]["statistic"]

    class WrongSize(Src):
        def read(self):
            return np.full((240, 320, 3), 60, np.uint8)
    from secondlook.vision.frames import FrameError
    with pytest.raises(FrameError, match="trained on 160x120"):
        OpenVINOInspector("side", mdir, WrongSize(60), [10, 10, 100, 100])


def test_bench_rows(tmp_path):
    from secondlook.inspect_train.bench import recommend, run_bench, store
    mdir = tmp_path / "m"
    mdir.mkdir()
    make_ir(mdir)
    d = tmp_path / "crops"
    d.mkdir()
    cv2.imwrite(str(d / "a.png"), np.zeros((50, 50, 3), np.uint8))
    rows = run_bench("side", mdir, [d], ["CPU"], ["FP16", "INT8"], n_iter=20)
    assert len(rows) == 1 and rows[0].p95_ms is not None and rows[0].cold_compile_s is not None
    assert rows[0].energy_note in ("not measured",) or rows[0].energy_j is not None
    store(rows, str(tmp_path / "b.db"))
    assert recommend(rows, "FP16").device == "CPU"


def test_preprocess_and_presence_shapes():
    x = preprocess(np.zeros((40, 70, 3), np.uint8))
    assert x.shape == (1, 3, 256, 256) and x.dtype == np.float32
    assert presence_stat(np.zeros((10, 10, 3), np.uint8), np.full((20, 20, 3), 10, np.uint8)) == 0.0   # noise-level change
    half = np.zeros((40, 40, 3), np.uint8)
    half[:, 20:] = 200
    assert presence_stat(half, np.zeros((40, 40, 3), np.uint8)) == pytest.approx(0.5, abs=0.05)   # fraction changed


TRAINED = Path("models/side/model.xml")


@pytest.mark.skipif(not TRAINED.is_file(), reason="no trained side model (run secondlook inspect all --view side)")
def test_training_env_export_loads_in_runtime_env():
    m = OVModel(TRAINED, "CPU", cache_dir="")
    score, amap, ms = m(preprocess(np.zeros((300, 300, 3), np.uint8)))
    assert np.isfinite(score) and amap.shape == (256, 256)
    meta = json.loads((TRAINED.parent / "metadata.json").read_text())
    assert meta["calibration"]["threshold"] > 0
    assert meta["train_info"]["versions"]["anomalib"] == "2.6.0"


def test_bench_sustained_mode_and_duty_cycle(tmp_path):
    from secondlook.inspect_train.bench import package_temp_c, run_bench, store
    mdir = tmp_path / "m"
    mdir.mkdir()
    make_ir(mdir)
    d = tmp_path / "crops"
    d.mkdir()
    cv2.imwrite(str(d / "a.png"), np.zeros((50, 50, 3), np.uint8))
    rows = run_bench("side", mdir, [d], ["CPU"], ["FP16"], n_iter=20, sustained_s=2.0, control_hz=50)
    single, sus = rows
    assert single.mode == "single" and single.p99_ms >= single.p95_ms
    assert single.duty_cycle == pytest.approx(single.p99_ms / 20.0)
    assert sus.mode == "sustained" and sus.duration_s >= 2.0 and sus.throughput_start > 0
    assert sus.throughput_change is not None
    temp, src = package_temp_c()
    assert (temp is None) == ("no package sensor" in src)
    store(rows, str(tmp_path / "b.db"))


def test_db_migrates_old_benchmark_table(tmp_path):
    import sqlite3

    from secondlook.logging.db import connect
    p = tmp_path / "old.db"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE benchmarks (id INTEGER PRIMARY KEY, median_ms REAL)")
    con.commit()
    con.close()
    cols = {r[1] for r in connect(p).execute("PRAGMA table_info(benchmarks)")}
    assert {"p99_ms", "duty_cycle", "peak_temp_c"} <= cols


@pytest.mark.parametrize("wiggle_level,expect", [(60, "PASS"), (155, "FAIL"), (None, "NO DATA")])
def test_wiggle_check_reports_scores_at_wiggle_poses(tmp_path, wiggle_level, expect):
    _dataset(tmp_path)
    if wiggle_level is not None:
        for split in ("val", "test"):
            d = tmp_path / "data" / "side" / split / "good"
            for i in range(3):
                for pose in ("w+8", "w-8"):
                    cv2.imwrite(str(d / f"{split}wig_{i:03d}_pose-{pose}.jpg"),
                                np.full((120, 160, 3), wiggle_level, np.uint8))
    cs = build(tmp_path / "data", "side", [10, 10, 100, 100], tmp_path / "work")
    mdir = tmp_path / "models" / "side"
    mdir.mkdir(parents=True)
    make_ir(mdir)
    cal = C.calibrate(mdir, cs)        # threshold from base-pose val goods (60) vs defects (160)
    C.write_metadata(mdir, "side", cs, cal, C.test(mdir, cs, cal), None)
    wc = C.wiggle_check(mdir, cs)
    assert wc["verdict"].startswith(expect), wc
    if wiggle_level is not None:
        assert set(wc["poses"]) == {"base", "w+8", "w-8"} and wc["poses"]["w+8"]["n"] == 6


@pytest.mark.parametrize("seed", range(12))
def test_bench_sustained_timing_holds_under_any_load(tmp_path, monkeypatch, seed):
    """The sustained run's numbers come from its own clock, so they hold however busy the machine is.
    A fake perf_counter jumps by random amounts (1 ms to 0.6 s per call, like a loaded machine pre-empting the
    loop anywhere, including between the last inference and the loop's clock check)."""
    import random
    import time as _time

    from secondlook.inspect_train import bench as B
    mdir = tmp_path / "m"
    mdir.mkdir()
    make_ir(mdir)
    crops = [np.zeros((50, 50, 3), np.uint8)]
    rng = random.Random(seed)
    now = [1000.0]

    def fake_clock():
        now[0] += rng.choice([0.001, 0.002, 0.005, 0.05, 0.6])
        return now[0]
    monkeypatch.setattr(_time, "perf_counter", fake_clock)
    row = B.bench_one("side", mdir / "model.xml", "FP16", "CPU", crops, 0, mode="sustained", control_hz=50,
                      sustained_s=2.0)
    assert row.notes in (None, ""), row.notes
    assert row.duration_s >= 2.0                                   # the loop ran at least as long as asked
    assert row.n_iter >= 1 and row.throughput_start > 0 and row.throughput_end > 0
    # under 10 s both windows hold every inference, counted over the span the timestamps cover (<= duration)
    assert row.throughput_start >= row.n_iter / row.duration_s - 1e-9
    assert row.throughput_change == pytest.approx(0.0)
    assert row.duty_cycle == pytest.approx(row.p99_ms / 20.0)
