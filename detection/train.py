"""Train one Anomalib model per camera and export it to OpenVINO IR.

    python -m detection.train --config configs/anomaly_detection.yaml
    python -m detection.train --cameras wrist --model patchcore

Expects images from `detection.capture`:
    <data_root>/<cam>/good/*.png     (required, ~30+ recommended)
    <data_root>/<cam>/defect/*.png   (optional, used for test metrics + threshold)
If there are no defect images, Anomalib's synthetic anomalies are used for validation.

Writes:
    <weights_root>/<cam>/model.xml + model.bin   (OpenVINO IR, static input = image_size)
    <weights_root>/<cam>/metadata.json           (model, metrics, counts, timings)
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from datetime import datetime
from pathlib import Path

from detection.config import camera_names, data_dir, load_config, model_path, repo_path

log = logging.getLogger("train")


def build_model(name: str, image_size: tuple[int, int], backbone: str | None, pretrained: bool = True):
    from anomalib.models import Padim, Patchcore

    name = name.lower()
    if name == "padim":
        kw = {"pre_trained": pretrained, **({"backbone": backbone} if backbone else {})}
        return Padim(pre_processor=Padim.configure_pre_processor(image_size=image_size), **kw)
    if name == "patchcore":
        kw = {"pre_trained": pretrained, **({"backbone": backbone} if backbone else {})}
        return Patchcore(pre_processor=Patchcore.configure_pre_processor(image_size=image_size), **kw)
    raise ValueError(f"Unknown model {name!r} (padim | patchcore)")


def n_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})


def train_camera(cfg: dict, cam: str, model_name: str) -> dict:
    from anomalib.data import Folder
    from anomalib.deploy import CompressionType, ExportType
    from anomalib.engine import Engine

    tcfg = cfg["training"]
    image_size = tuple(cfg["image_size"])
    root = data_dir(cfg, cam)
    n_good, n_defect = n_images(root / "good"), n_images(root / "defect")
    if n_good < 5:
        raise RuntimeError(f"[{cam}] only {n_good} good images in {root / 'good'} – capture more first")
    has_defects = n_defect > 0
    log.info("[%s] good=%d defect=%d model=%s size=%s", cam, n_good, n_defect, model_name, image_size)

    datamodule = Folder(
        name=cam,
        root=root,
        normal_dir="good",
        abnormal_dir="defect" if has_defects else None,
        normal_split_ratio=0.2,
        train_batch_size=int(tcfg.get("train_batch_size", 16)),
        eval_batch_size=int(tcfg.get("eval_batch_size", 16)),
        num_workers=int(tcfg.get("num_workers", 0)),
        test_split_mode="from_dir" if has_defects else "synthetic",
        val_split_mode="from_test" if has_defects else "synthetic",
        val_split_ratio=0.5,
        seed=42,
    )
    model = build_model(model_name, image_size, tcfg.get("backbone"), bool(tcfg.get("pretrained", True)))
    work_dir = repo_path("results/anomaly") / cam
    engine = Engine(default_root_dir=work_dir, accelerator=tcfg.get("accelerator", "auto"),
                    devices=1, logger=False)

    t0 = time.perf_counter()
    engine.fit(model=model, datamodule=datamodule)
    fit_s = time.perf_counter() - t0
    metrics = {}
    try:
        res = engine.test(model=model, datamodule=datamodule)
        metrics = {k: float(v) for k, v in (res[0] if res else {}).items()}
    except Exception as e:  # metrics are nice-to-have, export is what matters
        log.warning("[%s] test step failed: %s", cam, e)

    comp = str(tcfg.get("compression", "FP16")).upper()
    compression = None if comp == "FP32" else CompressionType[comp]
    exported = engine.export(
        model=model,
        export_type=ExportType.OPENVINO,
        export_root=work_dir / "export",
        input_size=image_size,
        compression_type=compression,
        datamodule=datamodule if comp.startswith("INT8") else None,
        onnx_kwargs={"dynamic_shapes": None},  # fully static [1,3,H,W] graph (NPU-friendly)
    )
    exported = Path(exported)
    dst = model_path(cfg, cam)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported.with_suffix(".xml"), dst)
    shutil.copy2(exported.with_suffix(".bin"), dst.with_suffix(".bin"))

    meta = {
        "camera": cam, "model": model_name, "image_size": list(image_size),
        "compression": comp, "n_good": n_good, "n_defect": n_defect,
        "synthetic_validation": not has_defects, "fit_seconds": round(fit_s, 2),
        "test_metrics": metrics, "roi": cfg["cameras"][cam].get("roi"),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    (dst.parent / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("[%s] exported -> %s  (fit %.1fs, metrics %s)", cam, dst, fit_s, metrics)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cameras", nargs="*", help="subset of camera names (default: training.cameras or all)")
    ap.add_argument("--model", choices=["padim", "patchcore"], help="override training.model")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = load_config(args.config)
    names = camera_names(cfg, args.cameras or cfg["training"].get("cameras"))
    model_name = args.model or cfg["training"].get("model", "padim")
    summary = {}
    for cam in names:
        try:
            summary[cam] = train_camera(cfg, cam, model_name)
        except Exception as e:
            log.error("[%s] FAILED: %s", cam, e)
            summary[cam] = {"error": str(e)}
    print(json.dumps({c: {k: v for k, v in m.items() if k in ("error", "test_metrics", "fit_seconds")}
                      for c, m in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
