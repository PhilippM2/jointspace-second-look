"""M8: the tiny sim ACT export (scripts/dev/sim_record_demos.py + config/dev/act_sim_smoke.yaml) loads and predicts."""
from pathlib import Path

import numpy as np
import pytest

EXPORT = Path("work_sim/act_export")
pytestmark = pytest.mark.skipif(not (EXPORT / "exports/openvino/act.xml").is_file(), reason="no sim ACT export")


def test_export_validates_and_predicts_a_chunk():
    pytest.importorskip("physicalai.inference")
    from physicalai.inference import InferenceModel

    from secondlook.arm.export import validate
    info = validate(EXPORT)
    assert info.backend == "openvino" and set(info.cameras) == {"wrist", "overview"}
    m = InferenceModel(str(EXPORT / "exports/openvino"), backend="openvino", device="CPU")
    obs = {"state": np.zeros((1, 6), np.float32), "images.wrist": np.zeros((1, 96, 128, 3), np.uint8),
           "images.overview": np.zeros((1, 96, 128, 3), np.uint8)}
    chunk = m.predict_action_chunk(obs)
    assert chunk.shape == (15, 6) and np.all(np.isfinite(chunk))
