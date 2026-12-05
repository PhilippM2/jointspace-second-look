"""1f: the inspection model is a cell.yaml setting (inspection.model, default patchcore)."""
import subprocess
from pathlib import Path

import pytest
import yaml

from secondlook.core.config import ConfigError, load_config, parse_config

TRAIN_PY = Path(".venv-train/bin/python")


def _cfg(**insp):
    d = yaml.safe_load(open("tests/fixtures/cell.yaml"))
    if insp:
        d["inspection"] = insp
    return parse_config(d, "tests/fixtures/cell.yaml")


def test_default_is_patchcore_and_known_models_pass():
    assert load_config("tests/fixtures/cell.yaml").inspection.model == "patchcore"
    assert _cfg(model="anomaly_dino").inspection.model == "anomaly_dino"


@pytest.mark.parametrize("name,msg", [("dinomaly", "392"), ("fastflow", "choose one of"), ("patchcor", "choose one of")])
def test_unsupported_models_are_refused_with_the_reason(name, msg):
    with pytest.raises(ConfigError, match=msg):
        _cfg(model=name)


def test_pipeline_passes_the_model_to_the_training_worker(monkeypatch, tmp_path):
    from secondlook.inspect_train import pipeline as P
    seen = []
    monkeypatch.setattr(P, "worker", lambda cmd, crops, out, py, extra=None: seen.append((cmd, extra)) or {})
    cfg = _cfg(model="anomaly_dino", max_epochs=2)
    pl = P.Pipeline(cfg, "side", str(tmp_path), str(tmp_path / "w"))
    monkeypatch.setattr(P.Pipeline, "crops", property(lambda self: type("C", (), {"root": tmp_path})()))
    pl.train()
    cmd, extra = seen[0]
    assert cmd == "train" and extra[:4] == ["--model", "anomaly_dino", "--max-epochs", "2"]


def test_models_step_lists_the_choices():
    r = subprocess.run([".venv/bin/python", "-m", "secondlook", "--config", "tests/fixtures/cell.yaml", "inspect", "models"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "patchcore" in r.stdout and "(in use)" in r.stdout and "dinomaly" in r.stdout


@pytest.mark.skipif(not TRAIN_PY.is_file(), reason="needs the training env")
def test_worker_resolves_cell_yaml_names_to_anomalib_classes():
    code = ("from secondlook.inspect_train.train_worker import model_class as m;"
            "print(m('anomaly_dino').__name__, m('efficient_ad').__name__, m('Patchcore').__name__)")
    r = subprocess.run([str(TRAIN_PY), "-c", code], capture_output=True, text=True,
                       env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"})
    assert r.stdout.split() == ["AnomalyDINO", "EfficientAd", "Patchcore"], r.stderr[-500:]
