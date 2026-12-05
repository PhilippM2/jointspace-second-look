"""Latency benchmark: every camera model on every OpenVINO device -> CSV.

    python -m benchmarks.anomaly_latency --config configs/anomaly_detection.yaml
    python -m benchmarks.anomaly_latency --devices CPU NPU --iterations 200
    python -m benchmarks.anomaly_latency --model weights/anomaly/wrist/model.xml

Per (camera, device) it measures compile time, first inference, and steady-state
pre-process / inference / end-to-end latency (mean, p50, p95, p99) + throughput,
and appends one row to benchmark.out_csv (default benchmarks/results/anomaly_latency.csv).
Input is a real captured image of that camera if available, else random noise
(latency of these models does not depend on image content).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import socket
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from detection.config import camera_names, data_dir, load_config, model_path, repo_path
from detection.detector import OVAnomalyModel

FIELDS = ["timestamp", "host", "cpu", "camera", "model_file", "model", "compression", "device",
          "device_name", "input_hw", "compile_ms", "first_infer_ms", "iterations",
          "pre_mean_ms", "infer_mean_ms", "infer_p50_ms", "infer_p95_ms", "infer_p99_ms",
          "e2e_mean_ms", "e2e_p95_ms", "fps", "ov_version", "error"]


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else float("nan")


def sample_image(cfg, cam: str | None) -> np.ndarray:
    if cam:
        files = sorted((data_dir(cfg, cam) / "good").glob("*.png"))
        if files:
            img = cv2.imread(str(files[0]))
            if img is not None:
                return img
    return np.random.default_rng(0).integers(0, 255, (480, 640, 3), dtype=np.uint8)


def bench_one(core, xml: Path, device: str, img: np.ndarray, warmup: int, iters: int) -> dict:
    import openvino as ov

    row: dict = {"model_file": str(xml), "device": device, "ov_version": ov.get_version()}
    meta_p = xml.parent / "metadata.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        row.update(model=meta.get("model"), compression=meta.get("compression"))
    if device not in core.available_devices and not any(d.startswith(device + ".") for d in core.available_devices):
        row["error"] = f"device not available ({core.available_devices})"
        return row
    try:
        row["device_name"] = core.get_property(device, "FULL_DEVICE_NAME")
    except Exception:
        row["device_name"] = device
    try:
        m = OVAnomalyModel(xml, device, core=core)  # no cache -> honest compile time
        row["compile_ms"] = round(m.compile_ms, 1)
        row["input_hw"] = f"{m.h}x{m.w}"
        x = m.preprocess(img)
        t = time.perf_counter()
        m.infer_tensor(x)
        row["first_infer_ms"] = round((time.perf_counter() - t) * 1e3, 2)
        for _ in range(warmup):
            m.infer_tensor(x)
        pre, inf, e2e = [], [], []
        for _ in range(iters):
            t0 = time.perf_counter()
            x = m.preprocess(img)
            t1 = time.perf_counter()
            m.infer_tensor(x)
            t2 = time.perf_counter()
            pre.append((t1 - t0) * 1e3)
            inf.append((t2 - t1) * 1e3)
            e2e.append((t2 - t0) * 1e3)
        row.update(iterations=iters,
                   pre_mean_ms=round(statistics.mean(pre), 3),
                   infer_mean_ms=round(statistics.mean(inf), 3),
                   infer_p50_ms=round(pct(inf, 50), 3), infer_p95_ms=round(pct(inf, 95), 3),
                   infer_p99_ms=round(pct(inf, 99), 3),
                   e2e_mean_ms=round(statistics.mean(e2e), 3), e2e_p95_ms=round(pct(e2e, 95), 3),
                   fps=round(1000.0 / statistics.mean(e2e), 1))
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}".replace("\n", " ")[:300]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--model", help="benchmark a single model.xml instead of the per-camera models")
    ap.add_argument("--devices", nargs="*", help="default: benchmark.devices from config")
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--out", help="CSV path (default: benchmark.out_csv)")
    args = ap.parse_args()

    import openvino as ov

    cfg = load_config(args.config)
    bcfg = cfg["benchmark"]
    devices = [d.upper() for d in (args.devices or bcfg.get("devices", ["CPU", "GPU", "NPU"]))]
    warmup = args.warmup if args.warmup is not None else int(bcfg.get("warmup", 10))
    iters = args.iterations or int(bcfg.get("iterations", 100))
    out = repo_path(args.out or bcfg.get("out_csv", "benchmarks/results/anomaly_latency.csv"))

    if args.model:
        targets = [(None, repo_path(args.model))]
    else:
        targets = [(c, model_path(cfg, c)) for c in camera_names(cfg, args.cameras)]
    targets = [(c, p) for c, p in targets if p.exists() or print(f"skip {c}: no model at {p}")]
    if not targets:
        raise SystemExit("No models found – run `python -m detection.train` first.")

    core = ov.Core()
    print(f"OpenVINO {ov.get_version()}  available devices: {core.available_devices}")
    common = {"timestamp": datetime.now().isoformat(timespec="seconds"), "host": socket.gethostname(),
              "cpu": platform.processor() or platform.machine()}
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        print(f"{'camera':<10} {'device':<6} {'compile':>9} {'infer p50':>10} {'p95':>8} {'e2e':>8} {'fps':>7}")
        for cam, xml in targets:
            img = sample_image(cfg, cam)
            for dev in devices:
                row = {**common, "camera": cam or xml.parent.name,
                       **bench_one(core, xml, dev, img, warmup, iters)}
                w.writerow(row)
                f.flush()
                if row.get("error"):
                    print(f"{row['camera']:<10} {dev:<6} ERROR {row['error']}")
                else:
                    print(f"{row['camera']:<10} {dev:<6} {row['compile_ms']:>7.0f}ms {row['infer_p50_ms']:>8.2f}ms "
                          f"{row['infer_p95_ms']:>6.2f}ms {row['e2e_mean_ms']:>6.2f}ms {row['fps']:>7.1f}")
    print(f"\nappended results -> {out}")


if __name__ == "__main__":
    main()
