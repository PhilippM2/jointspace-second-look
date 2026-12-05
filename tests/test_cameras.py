"""M2: camera controls parsing/locking plan, comment-preserving config edits, capture, ROI page."""
import json

import cv2
import numpy as np
import pytest
import yaml

from secondlook.core import yaml_edit
from secondlook.core.config import ConfigError, load_config
from secondlook.vision import camctl
from secondlook.vision.capture import capture, read_manifest, summary
from secondlook.vision.frames import FolderSource, FrameError, crop

# Output of `v4l2-ctl --list-ctrls-menus` on the HP TrueVision webcam (dev laptop).
NEW_NAMES = """
User Controls

                     brightness 0x00980900 (int)    : min=-64 max=64 step=1 default=0 value=0 flags=0x00001000
        white_balance_automatic 0x0098090c (bool)   : default=1 value=1
                           gain 0x00980913 (int)    : min=0 max=128 step=1 default=0 value=0 flags=0x00001000
      white_balance_temperature 0x0098091a (int)    : min=2800 max=6500 step=10 default=4600 value=4600 flags=inactive, 0x00001000

Camera Controls

                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=3 (Aperture Priority Mode)
				1: Manual Mode
				3: Aperture Priority Mode
         exposure_time_absolute 0x009a0902 (int)    : min=10 max=2500 step=1 default=400 value=312 flags=inactive, 0x00001000
     exposure_dynamic_framerate 0x009a0903 (bool)   : default=0 value=1
"""
# Older kernels / other cameras (e.g. RealSense colour node) use these names.
OLD_NAMES = """
                  exposure_auto 0x009a0901 (menu)   : min=0 max=3 default=3 value=3
				1: Manual Mode
				3: Aperture Priority Mode
              exposure_absolute 0x009a0902 (int)    : min=1 max=10000 step=1 default=166 value=166
 white_balance_temperature_auto 0x0098090c (bool)   : default=1 value=1
      white_balance_temperature 0x0098091a (int)    : min=2800 max=6500 step=1 default=4600 value=5000
                           gain 0x00980913 (int)    : min=0 max=128 step=1 default=64 value=64
                     focus_auto 0x009a090c (bool)   : default=1 value=1
                 focus_absolute 0x009a090a (int)    : min=0 max=250 step=5 default=0 value=30
"""


def test_parse_controls_and_menu():
    c = camctl.parse_controls(NEW_NAMES)
    assert c["auto_exposure"].value == 3 and c["auto_exposure"].menu == {1: "Manual Mode", 3: "Aperture Priority Mode"}
    assert c["exposure_time_absolute"].inactive and c["exposure_time_absolute"].value == 312
    assert c["white_balance_temperature"].min == 2800


def test_lock_plan_new_names_freezes_current_values_autos_first():
    plan, missing = camctl.plan_lock(camctl.parse_controls(NEW_NAMES), {})
    assert list(plan)[:3] == ["auto_exposure", "exposure_dynamic_framerate", "white_balance_automatic"]
    assert plan == {"auto_exposure": 1, "exposure_dynamic_framerate": 0, "white_balance_automatic": 0,
                    "exposure_time_absolute": 312, "gain": 0, "white_balance_temperature": 4600}
    assert missing == ["focus"]


def test_lock_plan_old_names_and_clamping():
    plan, missing = camctl.plan_lock(camctl.parse_controls(OLD_NAMES), {"exposure": 99999, "focus": 40})
    assert plan["exposure_auto"] == 1 and plan["white_balance_temperature_auto"] == 0 and plan["focus_auto"] == 0
    assert plan["exposure_absolute"] == 10000          # clamped to max
    assert plan["focus_absolute"] == 40 and plan["white_balance_temperature"] == 5000
    assert missing == []


CELL = open("tests/fixtures/cell.yaml").read()


def test_yaml_edit_keeps_comments_and_validates():
    new = yaml_edit.set_view_key(CELL, "side", "roi", [1, 2, 30, 40])
    new = yaml_edit.set_camera_key(new, "inspect", "controls", {"auto_exposure": 1, "gain": 5})
    assert "# Second Look station config" in new and "# one per look, 180 degree roll" in new
    d = yaml.safe_load(new)
    assert d["views"][1]["roi"] == [1, 2, 30, 40] and d["views"][0]["roi"] is None
    assert d["cameras"]["inspect"]["controls"] == {"auto_exposure": 1, "gain": 5}
    assert len(new.splitlines()) == len(CELL.splitlines())
    yaml_edit.validate_cell_yaml(new)


def test_yaml_edit_inserts_missing_key_and_refuses_invalid(tmp_path):
    p = tmp_path / "cell.yaml"
    p.write_text(CELL.replace("    roi: null\n    model: models/side", "    model: models/side"))
    yaml_edit.update_file(p, lambda t: yaml_edit.set_view_key(t, "side", "roi", [5, 5, 10, 10]),
                          yaml_edit.validate_cell_yaml)
    assert load_config(p).view("side").roi == [5, 5, 10, 10]
    before = p.read_text()
    with pytest.raises(ConfigError):
        yaml_edit.update_file(p, lambda t: yaml_edit.set_view_key(t, "side", "roi", [0, 0, -1, 3]),
                              yaml_edit.validate_cell_yaml)
    assert p.read_text() == before


def _folder(tmp_path, n=5):
    d = tmp_path / "src"
    d.mkdir()
    for i in range(n):
        cv2.imwrite(str(d / f"{i}.png"), np.full((48, 64, 3), i * 20, np.uint8))
    return d


def test_capture_splits_and_manifest(tmp_path):
    src = FolderSource(_folder(tmp_path))
    root = tmp_path / "data"
    s = capture(src.read, root, "side", "train", "good", n=4, interval_s=0, session="A", brick_id="B7", face="front")
    assert len(s.files) == 4 and s.files[0].endswith("A_000_B7_front.jpg")
    capture(src.read, root, "side", "val", "defect", n=3, interval_s=0, session="B")
    assert summary(root, "side") == {"train": {"good": 4}, "val": {"defect": 3}}
    with pytest.raises(ValueError, match="one split"):
        capture(src.read, root, "side", "test", "good", n=1, interval_s=0, session="A")
    m = read_manifest(root, "side")
    assert [x["session"] for x in m] == ["A", "B"] and json.dumps(m)


def test_crop_and_folder_source(tmp_path):
    f = np.zeros((100, 200, 3), np.uint8)
    assert crop(f, [10, 20, 30, 40]).shape == (40, 30, 3)
    with pytest.raises(FrameError, match="outside"):
        crop(f, [190, 0, 20, 10])
    src = FolderSource(_folder(tmp_path, 2), loop=False)
    src.read(), src.read()
    with pytest.raises(FrameError):
        src.read()


def test_roi_page_saves_valid_roi_only():
    from fastapi.testclient import TestClient

    from secondlook.vision.web import LatestFrame, make_app
    saved = {}
    latest = LatestFrame(lambda: np.zeros((480, 640, 3), np.uint8), fps=50)
    import time
    for _ in range(100):
        if latest.jpeg:
            break
        time.sleep(0.01)
    app = make_app("side", "test", latest, lambda: saved.get("roi"), lambda r: saved.__setitem__("roi", r))
    c = TestClient(app)
    assert "Second Look: camera side" in c.get("/").text
    assert c.get("/frame.jpg").headers["content-type"] == "image/jpeg"
    assert c.post("/roi", json={"roi": [600, 0, 100, 10]}).status_code == 400
    assert c.post("/roi", json={"roi": [10, 10, 100, 100]}).json() == {"roi": [10, 10, 100, 100]}
    assert c.get("/roi").json()["roi"] == [10, 10, 100, 100]
    latest.stop()
