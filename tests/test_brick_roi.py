"""roi_mode: brick - find the brick against the backdrop, mask, crop; same function in training and run."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from secondlook.inspect_train import calibrate as C
from secondlook.inspect_train.dataset import build
from secondlook.vision.brickroi import FILL, backdrop_of, brick_crop
from secondlook.vision.ov_inspector import OpenVINOInspector

ROI = [20, 10, 200, 160]


def _scene(rng, brick_at=None, colour=(200, 120, 40), mark=False):
    img = np.full((200, 260, 3), 70, np.uint8)
    for k in range(0, 260, 20):                                 # stripes: a backdrop with texture
        img[:, k:k + 6] = 95
    img = np.clip(img.astype(np.int16) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    if brick_at is not None:
        x, y = brick_at
        cv2.rectangle(img, (x, y), (x + 50, y + 40), colour, -1)
        if mark:
            cv2.circle(img, (x + 25, y + 20), 8, (20, 20, 220), -1)
    return img


def _crop(img):
    x, y, w, h = ROI
    return img[y:y + h, x:x + w]


def test_finds_the_brick_masks_and_squares_it():
    rng = np.random.default_rng(0)
    bd = backdrop_of([_crop(_scene(rng)) for _ in range(5)])
    r = brick_crop(_crop(_scene(rng, (90, 70))), bd)
    assert r.found and r.box[2] == r.box[3] and r.crop.shape[:2] == (r.box[3], r.box[2])
    bx, by, side, _ = r.box
    assert abs(bx + side / 2 - (90 - 20 + 25)) <= 2 and abs(by + side / 2 - (70 - 10 + 20)) <= 2   # centred
    assert 60 <= side <= 68                                         # 51 px brick + 15% margin each side
    corner = r.crop[:3, :3].reshape(-1, 3)
    assert (corner == FILL).all()                                   # background masked
    assert not brick_crop(_crop(_scene(rng)), bd).found             # empty view: nothing found


def test_border_fallback_without_a_backdrop():
    r = brick_crop(_crop(_scene(np.random.default_rng(1), (60, 50))), None)
    assert r.found and 60 <= r.box[2] <= 68


def _dataset(root: Path):
    rng = np.random.default_rng(0)
    for split, n in (("train", 6), ("val", 5), ("test", 5)):
        for label in ("good", "defect", "empty"):
            if split == "train" and label == "defect":
                continue
            d = root / "data" / "side" / split / label
            d.mkdir(parents=True)
            for i in range(n):
                at = None if label == "empty" else (60 + 7 * i, 50 + 5 * i)   # the brick moves around the ROI
                cv2.imwrite(str(d / f"{split}{label}_{i:03d}_B{i % 3}.png".replace(".png", ".jpg")),
                            _scene(rng, at, mark=label == "defect"))


def test_build_writes_brick_crops_fixed_crops_and_backdrop(tmp_path):
    _dataset(tmp_path)
    cs = build(tmp_path / "data", "side", ROI, tmp_path / "work", roi_mode="brick")
    assert cs.backdrop and cs.fixed_root.is_dir()
    assert cs.brick_found == {k: [n, n] for k, n in (("train/good", 6), ("val/good", 5), ("val/defect", 5),
                                                     ("test/good", 5), ("test/defect", 5))}
    b = cv2.imread(str(cs.files("val", "good")[0]))
    f = cv2.imread(str(cs.fixed_files("val", "good")[0]))
    assert b.shape[0] == b.shape[1] < 80 and f.shape[:2] == (ROI[3], ROI[2])
    assert cs.files("train", "empty") and cv2.imread(str(cs.files("train", "empty")[0])).shape[:2] == (ROI[3], ROI[2])
    info = json.loads((cs.root / "info.json").read_text())
    assert info["roi_mode"] == "brick"
    fixed = build(tmp_path / "data", "side", ROI, tmp_path / "work2")      # default: unchanged behaviour
    assert fixed.roi_mode == "fixed" and fixed.fixed_root is None and not fixed.backdrop


def test_run_uses_the_same_crop_and_refuses_a_mode_mismatch(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_inspection import make_ir
    _dataset(tmp_path)
    cs = build(tmp_path / "data", "side", ROI, tmp_path / "work", roi_mode="brick")
    mdir = tmp_path / "m"
    mdir.mkdir()
    make_ir(mdir)
    cal = C.calibrate(mdir, cs)
    tst = C.test(mdir, cs, cal)
    pres = C.presence(cs, mdir)                                    # presence on the fixed crops
    assert pres and "separates" in pres["note"]
    C.write_metadata(mdir, "side", cs, cal, tst, pres)
    meta = json.loads((mdir / "metadata.json").read_text())
    assert meta["roi_mode"] == "brick" and (mdir / "backdrop.png").is_file()

    class Src:
        def __init__(self, img):
            self.img = img

        def read(self):
            return self.img

        def close(self):
            pass
    rng = np.random.default_rng(5)
    frame = _scene(rng, (100, 80))
    insp = OpenVINOInspector("side", mdir, Src(frame), ROI, roi_mode="brick")
    r = insp.inspect()
    expect = brick_crop(_crop(frame), cv2.imread(str(mdir / "backdrop.png")))   # what training did
    assert r.present and np.array_equal(r.crop, expect.crop)
    assert r.roi == [ROI[0] + expect.box[0], ROI[1] + expect.box[1], expect.box[2], expect.box[3]]
    empty = OpenVINOInspector("side", mdir, Src(_scene(rng)), ROI, roi_mode="brick").inspect()
    assert not empty.present
    with pytest.raises(ValueError, match="trained with 'brick'"):
        OpenVINOInspector("side", mdir, Src(frame), ROI)                      # config says fixed


def test_roi_mode_in_config_defaults_to_fixed():
    from secondlook.core.config import load_config
    assert all(v.roi_mode == "fixed" for v in load_config("tests/fixtures/cell.yaml").views)
