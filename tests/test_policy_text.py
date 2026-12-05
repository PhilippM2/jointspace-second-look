"""Policy runner: any Studio export (ACT, SmolVLA, Pi0.5) loads through one code path; the task text from
cell.yaml reaches only policies that read text; otherwise the instruction box is off, with the reason.

The SmolVLA and Pi0.5 manifests are built from physicalai 0.4's registered preprocessor names, not from real
Studio exports (none here): see ONSITE_TODO."""
import json
import sys
import types

import pytest
import yaml

from secondlook.arm import export as X
from secondlook.core.control import Operator
from tests.test_studio_export import RUNTIME

MANIFESTS = {
    "act": {"policy": {"name": "act", "source": {"class_path": "physicalai.policies.act.policy.ACT"}},
            "model": {"preprocessors": [{"type": "to_float_tensor"}, {"type": "resize"}]}},
    "smolvla": {"policy": {"name": "smolvla", "source": {"class_path": "physicalai.policies.smolvla.SmolVLA"}},
                "model": {"preprocessors": [{"type": "normalize"}, {"type": "smolvla_resize"}, {"type": "new_line"},
                                            {"type": "hf_tokenizer", "tokenizer_name": "x", "revision": "y"}]}},
    "pi05": {"policy": {"name": "pi05", "source": {"class_path": "physicalai.policies.pi05.Pi05"}},
             "model": {"preprocessors": [{"type": "normalize"},
                                         {"class_path": "physicalai.inference.preprocessors.Pi05Preprocessor"},
                                         {"type": "ov_tokenizer"}]}},
}


def make(tmp_path, name):
    d = tmp_path / name
    (d / "exports" / "openvino").mkdir(parents=True)
    (d / "runtime.yaml").write_text(yaml.safe_dump(RUNTIME))
    for part in ("model",) if name == "act" else ("vision", "llm", "action_expert"):   # VLAs export several IRs
        (d / f"exports/openvino/{part}.xml").write_text("<net/>")
        (d / f"exports/openvino/{part}.bin").write_bytes(b"\0")
    (d / "exports/openvino/manifest.json").write_text(json.dumps(MANIFESTS[name]))
    return d


@pytest.mark.parametrize("name,text", [("act", False), ("smolvla", True), ("pi05", True)])
def test_every_export_validates_and_says_whether_it_reads_text(tmp_path, name, text):
    info = X.validate(make(tmp_path, name))
    assert info.policy == name and info.takes_text is text
    if not text:
        assert "takes no text" in info.text_reason and "ACT" in info.text_reason


@pytest.fixture
def fake_physicalai(monkeypatch):
    """physicalai.config.instantiate stand-in: records what would be built (physicalai is not in this env)."""
    built = []

    def instantiate(cfg):
        built.append(cfg)
        return types.SimpleNamespace(cfg=cfg)
    mod = types.ModuleType("physicalai.config")
    mod.instantiate = instantiate
    monkeypatch.setitem(sys.modules, "physicalai", types.ModuleType("physicalai"))
    monkeypatch.setitem(sys.modules, "physicalai.config", mod)
    return built


@pytest.mark.parametrize("name,text", [("act", False), ("smolvla", True), ("pi05", True)])
def test_one_loader_for_all_and_task_only_for_text_policies(tmp_path, fake_physicalai, name, text):
    from secondlook.arm.policy import load_runtime_parts
    source, cams, fps = load_runtime_parts(make(tmp_path, name), "GPU", task="pick the brick and present it")
    src_cfg = fake_physicalai[-1]
    assert src_cfg["class_path"] == "physicalai.runtime.PolicySource"            # as runtime.yaml says
    model = src_cfg["init_args"]["model"]["init_args"]
    assert model["device"] == "GPU" and model["export_dir"].endswith("exports/openvino")
    assert src_cfg["init_args"].get("task") == ("pick the brick and present it" if text else None)
    assert set(cams) == {"top"} and fps == 30.0


def test_instruction_refused_with_the_reason_when_the_policy_takes_no_text():
    op = Operator()
    r = op.handle("status")
    assert r["instruction"] == {"enabled": False, "why": "no policy loaded (pick mode is not policy)"}
    op.policy_available, op.instruction_why = True, X.takes_text(MANIFESTS["act"])[2]
    r = op.handle("instruction", {"text": "pick the brick"})
    assert not r["ok"] and "ACT policy takes no text" in r["message"] and op.state == "idle"
    assert op.handle("status")["instruction"]["enabled"] is False
    op.policy_takes_text = True
    assert op.handle("status")["instruction"] == {"enabled": True, "why": ""}
    assert op.handle("instruction", {"text": "pick the brick"})["ok"]


def test_mock_run_reports_why_the_instruction_box_is_off(tmp_path):
    from secondlook.core.config import load_config
    from secondlook.core.runner import RunOptions, Session
    cfg = load_config("tests/fixtures/cell.yaml")
    with Session(cfg, RunOptions(arm="mock", publish=False, db=str(tmp_path / "p.db"), control=False)) as s:
        assert s.op.handle("status")["instruction"] == {"enabled": False, "why": "no policy loaded: mock arm"}
