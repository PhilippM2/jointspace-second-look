"""Job A 3: when quantization fails, `inspect` keeps the FP16 model, marks INT8 failed, warns, and exits 0."""
import json
import shutil
from pathlib import Path

import pytest
import yaml

from secondlook.cli import main

SIM_MODEL = Path("models/sim_side")


@pytest.mark.skipif(not (SIM_MODEL / "metadata.json").is_file() or not Path("data_sim").is_dir(),
                    reason="needs the sim side model and data_sim")
def test_failed_quantization_is_a_warning_and_is_reported(tmp_path, capsys, monkeypatch):
    model = tmp_path / "m"
    model.mkdir()
    for f in ("metadata.json", "model.xml", "model.bin"):
        shutil.copy(SIM_MODEL / f, model / f)
    (model / "model_int8.xml").write_text("stale")                      # from an earlier run: must go
    d = yaml.safe_load(open("config/cell.sim.yaml"))
    for v in d["views"]:
        if v["name"] == "side":
            v["model"], v["precision"] = str(model), "INT8"
    cfgp = tmp_path / "c.yaml"
    cfgp.write_text(yaml.safe_dump(d))
    fake = tmp_path / "train_py"
    fake.write_text("#!/bin/sh\necho 'nncf.errors.UnsupportedModelError: op Foo is not supported' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("SECONDLOOK_TRAIN_PY", str(fake))
    rc = main(["--config", str(cfgp), "inspect", "quantize", "--view", "side", "--data", "data_sim",
               "--work", str(tmp_path / "w"), "--devices", "CPU"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "WARNING: quantization failed" in out and "precision is INT8 but there is no INT8 model" in out
    meta = json.loads((model / "metadata.json").read_text())
    assert meta["int8"]["status"] == "failed" and "UnsupportedModelError" in meta["int8"]["error"]
    assert not list(model.glob("model_int8.*"))
    assert "quantization FAILED, FP16 kept" in out

    from secondlook.core.config import load_config
    from secondlook.eval.report import models_section
    rows = "\n".join(models_section(load_config(str(cfgp))))
    assert "| side |" in rows and "quantization FAILED, FP16 used" in rows
