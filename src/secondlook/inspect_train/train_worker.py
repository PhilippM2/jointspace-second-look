"""Runs INSIDE the training env (.venv-train): Anomalib 2.7.0 training, export, NNCF quantization.

Called by `secondlook inspect ...` from the runtime env as a subprocess:
    .venv-train/bin/python -m secondlook.inspect_train.train_worker train --crops ... --out ...

Reference settings (spec 4.3): PatchCore, WideResNet-50, layers 2 and 3, coreset 0.1, 256x256.
The post-processor is disabled: the export returns raw scores, and the threshold and
unsure margin are calibrated by us on the val split only.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path


def _versions() -> dict:
    import anomalib
    import openvino
    import torch
    out = {"anomalib": anomalib.__version__, "torch": torch.__version__, "openvino": openvino.__version__,
           "python": sys.version.split()[0]}
    try:
        import nncf
        out["nncf"] = nncf.__version__
    except ImportError:
        pass
    return out


def model_class(name: str):
    """The Anomalib model class for a cell.yaml name (case and '_' ignored: patchcore, anomaly_dino, Dinomaly...)."""
    import anomalib.models as M
    want = name.replace("_", "").lower()
    for k in dir(M):
        obj = getattr(M, k)
        if isinstance(obj, type) and issubclass(obj, M.AnomalibModule) and k.lower() == want:
            return obj
    raise SystemExit(f"no Anomalib model {name!r}; see `secondlook inspect models`")


def _model(a: argparse.Namespace):
    from anomalib.models import Patchcore
    common = dict(post_processor=False, evaluator=False, visualizer=False)
    if a.model.replace("_", "").lower() == "patchcore":
        return Patchcore(backbone=a.backbone, layers=tuple(a.layers.split(",")), coreset_sampling_ratio=a.coreset,
                         num_neighbors=9, pre_processor=Patchcore.configure_pre_processor(image_size=(a.size, a.size)),
                         **common)
    cls = model_class(a.model)
    return cls(pre_processor=cls.configure_pre_processor(image_size=(a.size, a.size)), **common)


def _ckpt(a: argparse.Namespace) -> str:
    return "patchcore.ckpt" if a.model.replace("_", "").lower() == "patchcore" else f"{a.model.lower()}.ckpt"


def cmd_train(a: argparse.Namespace) -> None:
    from anomalib.data import Folder
    from anomalib.engine import Engine
    crops = Path(a.crops)
    if not list((crops / "train" / "good").glob("*.png")):
        raise SystemExit(f"{crops}/train/good has no images")
    dm = Folder(name="secondlook", root=crops, normal_dir="train/good",
                normal_test_dir="val/good" if (crops / "val" / "good").is_dir() else None,
                abnormal_dir="val/defect" if (crops / "val" / "defect").is_dir() else None,
                extensions=(".png",), train_batch_size=1 if "efficient" in a.model.lower() else 8, eval_batch_size=8, num_workers=0,
                test_split_mode="from_dir", val_split_mode="same_as_test", seed=0)
    model = _model(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    extra = {"max_epochs": a.max_epochs} if a.max_epochs else {}
    engine = Engine(default_root_dir=str(out / "engine"), accelerator=a.accelerator, devices=1, logger=False,
                    enable_progress_bar=False, **extra)
    t = time.perf_counter()
    engine.fit(model=model, datamodule=dm)
    dt = time.perf_counter() - t
    ckpt = engine.trainer.checkpoint_callback.best_model_path or engine.trainer.checkpoint_callback.last_model_path
    if not ckpt:
        ckpt = str(out / _ckpt(a))
        engine.trainer.save_checkpoint(ckpt)
    if Path(ckpt).resolve() != (out / _ckpt(a)).resolve():
        shutil.copy(ckpt, out / _ckpt(a))
    info = {"train_s": dt, "n_train": len(list((crops / "train" / "good").glob("*.png"))), "model": a.model,
            "backbone": a.backbone, "layers": a.layers, "coreset": a.coreset, "size": a.size,
            "max_epochs": a.max_epochs, "versions": _versions(), "checkpoint": str(out / _ckpt(a))}
    (out / "train_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


def cmd_export(a: argparse.Namespace) -> None:
    import torch
    from anomalib.deploy import ExportType
    from anomalib.engine import Engine
    out = Path(a.out)
    model = _model(a)
    state = torch.load(out / _ckpt(a), map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"], strict=False)
    model.eval()
    engine = Engine(default_root_dir=str(out / "engine"), accelerator="cpu", devices=1, logger=False)
    exp_root = out / "export"
    if exp_root.exists():
        shutil.rmtree(exp_root)
    t = time.perf_counter()
    # Anomalib 2.7 exports with the dynamo ONNX exporter and a dynamic batch axis. PatchCore's graph does not
    # keep the batch symbolic, so the IR came out fixed at the example batch of 2 and could not be reshaped to
    # 1 (quantize and the runtime inspector failed). No dynamic axes -> example batch 1 -> static [1,3,H,W],
    # which is what the runtime and the NPU need anyway.
    engine.export(model=model, export_type=ExportType.OPENVINO, export_root=str(exp_root),
                  input_size=(a.size, a.size), onnx_kwargs={"dynamic_axes": None})
    xmls = sorted(exp_root.rglob("*.xml"))
    if not xmls:
        raise SystemExit(f"export produced no .xml under {exp_root}")
    import openvino as ov
    # Anomalib writes FP32 weights. Store FP16-compressed weights (what "FP16" means in our tables):
    # half the file size, and what the iGPU and NPU run best. Execution precision is chosen per device.
    m = ov.Core().read_model(str(xmls[0]))
    ov.save_model(m, str(out / "model.xml"), compress_to_fp16=True)
    m = ov.Core().read_model(str(out / "model.xml"))
    weight_types = sorted({str(n.get_element_type()) for n in m.get_ops() if n.get_type_name() == "Constant"})
    info = {"export_s": time.perf_counter() - t, "source_xml": str(xmls[0]), "model": a.model,
            "inputs": [list(i.get_names()) + [str(i.get_partial_shape())] for i in m.inputs],
            "outputs": [sorted(o.get_names()) for o in m.outputs], "weight_types": weight_types,
            "versions": _versions()}
    (out / "export_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


def cmd_quantize(a: argparse.Namespace) -> None:
    """NNCF post-training INT8 quantization of the FP IR, calibrated on real crops."""
    import cv2
    import nncf
    import openvino as ov

    from secondlook.vision.ov_inspector import preprocess
    out = Path(a.out)
    crops = Path(a.crops)
    files = sorted((crops / "train" / "good").glob("*.png")) + sorted((crops / "val" / "good").glob("*.png"))
    if not files:
        raise SystemExit("no calibration crops")
    data = [preprocess(cv2.imread(str(f)), a.size) for f in files]
    core = ov.Core()
    model = core.read_model(str(out / "model.xml"))
    model.reshape({model.inputs[0]: [1, 3, a.size, a.size]})
    t = time.perf_counter()
    q = nncf.quantize(model, nncf.Dataset(data), subset_size=min(300, len(data)))
    ov.save_model(q, str(out / "model_int8.xml"), compress_to_fp16=False)
    info = {"quantize_s": time.perf_counter() - t, "calibration_images": len(data), "versions": _versions(),
            "method": "nncf.quantize (post-training, default preset)"}
    (out / "quantize_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "export", "quantize", "versions"])
    p.add_argument("--crops")
    p.add_argument("--out")
    p.add_argument("--model", default="patchcore", help="Anomalib model name (cell.yaml inspection.model)")
    p.add_argument("--max-epochs", type=int, default=0, help="0: the model's own default")
    p.add_argument("--accelerator", default="cpu")
    p.add_argument("--backbone", default="wide_resnet50_2")
    p.add_argument("--layers", default="layer2,layer3")
    p.add_argument("--coreset", type=float, default=0.1)
    p.add_argument("--size", type=int, default=256)
    a = p.parse_args(argv)
    if a.cmd == "versions":
        print(json.dumps(_versions()))
        return
    {"train": cmd_train, "export": cmd_export, "quantize": cmd_quantize}[a.cmd](a)


if __name__ == "__main__":
    main()
