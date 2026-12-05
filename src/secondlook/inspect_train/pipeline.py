"""Per-view inspection pipeline: dataset -> train -> export -> calibrate -> test -> quantize -> bench.

Training, export and quantization run in the training env as subprocesses;
everything that measures runs here, in the runtime env, through the code the
robot loop uses.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

from ..core.config import CellConfig
from . import calibrate as C
from .dataset import CropSet, build

INT8_MAX_AUROC_DROP = 0.01


def train_python(explicit: Optional[str] = None) -> str:
    cand = explicit or os.environ.get("SECONDLOOK_TRAIN_PY") or str(Path(".venv-train/bin/python"))
    if not Path(cand).exists() and "/" in cand:
        raise FileNotFoundError(f"training Python {cand} not found: create .venv-train (see README) "
                                "or pass --train-python / set SECONDLOOK_TRAIN_PY")
    return cand


def worker(cmd: str, crops: Path, out: Path, train_py: str, extra: Optional[list[str]] = None) -> dict:
    env = {**os.environ, "TQDM_DISABLE": "1"}
    # only our own source on the path (no foreign ROS/site paths): any Python with the training packages
    # (SECONDLOOK_TRAIN_PY) works without installing secondlook into it
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    r = subprocess.run([train_py, "-m", "secondlook.inspect_train.train_worker", cmd, "--crops", str(crops),
                        "--out", str(out)] + (extra or []), capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-4000:])
        tail = [ln for ln in r.stderr.strip().splitlines() if ln.strip()][-3:]
        raise RuntimeError(f"training env step '{cmd}' failed (exit {r.returncode}): " + " | ".join(tail))
    last = [ln for ln in r.stdout.strip().splitlines() if ln.startswith("{")]
    return json.loads(last[-1]) if last else {}


class Pipeline:
    def __init__(self, cfg: CellConfig, view: str, data: str = "data", work: str = "work",
                 train_py: Optional[str] = None) -> None:
        v = cfg.view(view)
        if v is None:
            raise ValueError(f"no view {view!r} in {cfg.path}")
        if not v.model:
            raise ValueError(f"views[{view}].model is not set in {cfg.path}")
        self.cfg, self.view, self.v = cfg, view, v
        self.data, self.work = data, work
        self.model_dir = Path(v.model)
        self.train_py = train_py
        self._cs: Optional[CropSet] = None
        ic = cfg.inspection
        self.model_args = ["--model", ic.model, "--max-epochs", str(ic.max_epochs or 0), "--accelerator", ic.accelerator]

    @property
    def crops(self) -> CropSet:
        if self._cs is None:
            self._cs = build(self.data, self.view, self.v.roi, self.work, self.v.roi_mode)
        return self._cs

    def train(self) -> dict:
        self._cs = None
        info = worker("train", self.crops.root, self.model_dir, train_python(self.train_py), self.model_args)
        return info

    def export(self) -> dict:
        return worker("export", self.crops.root, self.model_dir, train_python(self.train_py), self.model_args)

    def calibrate_and_test(self, precision: str = "FP16") -> tuple[dict, dict]:
        cal = C.calibrate(self.model_dir, self.crops, precision)
        tst = C.test(self.model_dir, self.crops, cal, precision)
        return cal, tst

    def write(self, cal: dict, tst: dict) -> dict:
        pres = C.presence(self.crops, self.model_dir)
        extra = {}
        for name in ("train_info.json", "export_info.json"):
            p = self.model_dir / name
            if p.is_file():
                extra[name.removesuffix(".json")] = json.loads(p.read_text())
        return C.write_metadata(self.model_dir, self.view, self.crops, cal, tst, pres, extra)

    def quantize(self, devices: list[str]) -> dict:
        """NNCF INT8. A failed quantization is recorded (metadata int8.status = failed, stale INT8 files removed),
        not raised: the FP16 model stays usable and `inspect all` continues."""
        fp_meta = json.loads((self.model_dir / "metadata.json").read_text())
        try:
            info = worker("quantize", self.crops.root, self.model_dir, train_python(self.train_py), self.model_args)
        except Exception as e:  # noqa: BLE001 - e.g. NNCF failing on a model it does not support
            for f in self.model_dir.glob("model_int8.*"):
                f.unlink()
            result = {"status": "failed", "error": f"{type(e).__name__}: {str(e)[-600:]}", "keep_int8": False,
                      "verdict": "keep FP16: quantization failed"}
            fp_meta["int8"] = result
            (self.model_dir / "metadata.json").write_text(json.dumps(fp_meta, indent=2))
            return result
        result: dict = {"status": "ok", "quantize": info, "devices": {}}
        try:
            cal, tst = self.calibrate_and_test("INT8")
            result["calibration"] = {k: cal[k] for k in ("threshold", "margin", "margin_norm", "method",
                                                         "heat_lo", "heat_hi")}
            result["validation"], result["test"] = cal["val"], tst
        except Exception as e:  # noqa: BLE001
            result["error"] = f"{type(e).__name__}: {e}"
        from ..vision.ov_inspector import OVModel
        for d in devices:
            try:
                OVModel(self.model_dir / "model_int8.xml", d, cache_dir=self.model_dir.parent / ".ov_cache").warm(1)
                result["devices"][d] = "ok"
            except Exception as e:  # noqa: BLE001
                result["devices"][d] = f"FAILED: {type(e).__name__}: {str(e)[:200]}"
        fp_auc = (fp_meta.get("test") or {}).get("auroc")
        q_auc = (result.get("test") or {}).get("auroc")
        drop = None if fp_auc is None or q_auc is None else fp_auc - q_auc
        failed = [d for d, s in result["devices"].items() if s != "ok"]
        keep = drop is not None and drop <= INT8_MAX_AUROC_DROP and not failed and "error" not in result
        result.update({"test_auroc_fp16": fp_auc, "test_auroc_int8": q_auc, "auroc_drop": drop,
                       "keep_int8": keep,
                       "verdict": ("use INT8" if keep else
                                   "keep FP16: " + ("INT8 failed on " + ", ".join(failed) if failed else
                                                    f"AUROC drop {drop} > {INT8_MAX_AUROC_DROP}" if drop is not None
                                                    else result.get("error", "no test AUROC")))})
        fp_meta["int8"] = result
        (self.model_dir / "metadata.json").write_text(json.dumps(fp_meta, indent=2))
        return result
