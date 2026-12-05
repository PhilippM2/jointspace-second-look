"""Job A 1+2: a view's frame source is chosen from the pick mode; the policy owns only top and wrist.

  policy pick   top  -> the policy runtime's "top" camera;   side -> opened by the loop
  scripted pick top  -> opened by the loop (cameras.top);    side -> opened by the loop
in direct and staged flow; doctor fails with a clear message when a view has no working source, and when a
policy export's camera list differs from pick.policy_cameras.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from secondlook.core.config import parse_config
from secondlook.vision import frames as F
from secondlook.vision.factory import open_view_source
from tests.cell_l2 import CELL  # tests/fixtures/cell.yaml at ladder level L2 (the shipped file starts at L0)


def cfg_for(flow="direct", pick="scripted", drop_top_camera=False, spelled="camera", policy_cams=("top", "wrist")):
    d = yaml.safe_load(open(CELL))
    d["flow"] = flow
    d["pick"]["mode"] = pick
    d["pick"]["policy_cameras"] = list(policy_cams)
    d["pick"]["policy_export"] = "exports/some-policy" if pick == "policy" else None
    for v in d["views"]:
        if v["name"] == "top":
            v["frame_source"] = f"{spelled}:top"
            v["staged_roi"] = [100, 100, 200, 200]
    if drop_top_camera:
        d["cameras"].pop("top")
    return parse_config(d, CELL)


class FakeV4L2:
    opened: list = []

    def __init__(self, device, *a, name="", **k):
        self.device, self.name = device, name
        FakeV4L2.opened.append(device)

    def read(self):
        return np.zeros((480, 640, 3), np.uint8)

    def close(self):
        pass


@pytest.fixture(autouse=True)
def fake_cameras(monkeypatch):
    FakeV4L2.opened = []
    monkeypatch.setattr(F, "V4L2Source", FakeV4L2)


def policy_arm():
    cam = SimpleNamespace(read_latest=lambda: SimpleNamespace(data=np.zeros((480, 640, 3), np.uint8)))
    return SimpleNamespace(runtime_cameras=lambda: {"top": cam, "wrist": cam})


@pytest.mark.parametrize("flow", ["direct", "staged"])
@pytest.mark.parametrize("spelled", ["camera", "runtime"])          # old configs say runtime:top: same result
def test_scripted_pick_opens_the_top_camera_directly(flow, spelled):
    cfg = cfg_for(flow, "scripted", spelled=spelled)
    src = open_view_source(cfg, cfg.view("top"), SimpleNamespace(runtime_cameras=lambda: {}), [], {}, "scripted")
    assert isinstance(src, FakeV4L2) and src.device == cfg.cameras["top"].device
    if flow == "staged":
        assert cfg.view("top").roi == [100, 100, 200, 200]          # staged ROI applied, source unchanged


@pytest.mark.parametrize("flow", ["direct", "staged"])
def test_policy_pick_reads_top_through_the_runtime_and_opens_side_itself(flow):
    cfg = cfg_for(flow, "policy")
    closers, shared = [], {}
    top = open_view_source(cfg, cfg.view("top"), policy_arm(), closers, shared, "policy")
    side = open_view_source(cfg, cfg.view("side"), policy_arm(), closers, shared, "policy")
    assert isinstance(top, F.RuntimeSource) and top.read().shape == (480, 640, 3)
    assert isinstance(side, FakeV4L2) and FakeV4L2.opened == [cfg.cameras["inspect"].device]   # top not opened


def test_one_source_per_camera_even_with_two_views():
    cfg = cfg_for()
    shared = {}
    a = open_view_source(cfg, cfg.view("side"), None, [], shared, "scripted")
    b = open_view_source(cfg, cfg.view("bottom"), None, [], shared, "scripted")
    assert a is b and len(FakeV4L2.opened) == 1


@pytest.mark.parametrize("pick", ["scripted", "policy"])
def test_a_camera_nobody_provides_is_refused_when_the_config_loads(pick):
    from secondlook.core.config import ConfigError
    with pytest.raises(ConfigError, match=r"camera 'top' is neither under cameras .* nor in pick.policy_cameras"):
        cfg_for(pick=pick, drop_top_camera=True, policy_cams=("wrist",))


def test_runtime_has_top_but_scripted_mode_does_not_need_it():
    cfg = cfg_for(pick="scripted", drop_top_camera=True)            # top only exists as a policy camera
    with pytest.raises(F.FrameError, match="scripted pick mode"):
        F.resolve_source("camera:top", cfg, "scripted", "top")
    assert F.resolve_source("camera:top", cfg, "policy", "top") == "runtime:top"


def _doctor(tmp_path, cfg_dict, pick):
    from secondlook.core.doctor import diagnose
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(cfg_dict))
    return {c.name: (c.status, c.detail) for c in diagnose(str(p), "mock", "model", compile_models=False, pick=pick).checks}


def test_doctor_names_a_view_without_a_source(tmp_path):
    d = yaml.safe_load(open(CELL))
    d["cameras"].pop("top")
    rows = _doctor(tmp_path, d, "scripted")
    assert rows["view top source"][0] == "FAIL" and "add cameras.top" in rows["view top source"][1]
    assert rows["view side source"][0] == "PASS"


def _export(tmp_path, cams):
    root = tmp_path / "exp"
    (root / "exports" / "openvino").mkdir(parents=True)
    (root / "exports" / "openvino" / "act.xml").write_text("<net/>")
    (root / "exports" / "openvino" / "act.bin").write_bytes(b"0")
    (root / "exports" / "openvino" / "manifest.json").write_text('{"policy": {"name": "act"}}')
    rt = {"class_path": "physicalai.runtime.RobotRuntime", "init_args": {
        "robot": {"class_path": "physicalai.robot.SO101", "init_args": {}},
        "cameras": {c: {"class_path": "physicalai.capture.UVCCamera", "init_args": {}} for c in cams},
        "fps": 30, "action_source": {"class_path": "physicalai.runtime.PolicySource", "init_args": {
            "model": {"class_path": "physicalai.inference.InferenceModel",
                      "init_args": {"export_dir": "./exports/openvino"}}}}}}
    (root / "runtime.yaml").write_text(yaml.safe_dump(rt))
    return root


@pytest.mark.parametrize("cams,ok,needle", [
    (["top", "wrist"], True, ""),
    (["top", "wrist", "inspect"], False, "['inspect'] is the inspection camera"),
    (["overview", "wrist"], False, "cell.yaml lists ['top'] that the export lacks"),
])
def test_doctor_checks_the_policy_export_cameras(tmp_path, cams, ok, needle):
    from secondlook.arm.export import validate
    from secondlook.arm.factory import policy_camera_problem
    exp = _export(tmp_path, cams)
    info = validate(exp, into=tmp_path / "copies")
    cfg = cfg_for(pick="policy")
    problem = policy_camera_problem(list(info.cameras), cfg)
    assert (problem is None) == ok and needle in (problem or "")


def test_doctor_fails_on_an_export_with_the_inspection_camera(tmp_path):
    d = yaml.safe_load(open(CELL))
    d["pick"]["mode"] = "policy"
    d["pick"]["policy_export"] = str(_export(tmp_path, ["top", "wrist", "inspect"]))
    rows = _doctor(tmp_path, d, None)
    st, detail = rows["policy export cameras"]
    assert st == "FAIL" and "inspect" in detail and "top and wrist only" in detail
    assert rows["view top source"] == ("PASS", "runtime:top (through the policy runtime, policy pick)")
    d["pick"]["policy_export"] = str(_export(tmp_path / "ok", ["top", "wrist"]))
    assert _doctor(tmp_path, d, None)["policy export cameras"][0] == "PASS"
