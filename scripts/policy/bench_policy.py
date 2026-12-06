"""Latency benchmark of an exported ACT policy (OpenVINO IR) on CPU / GPU / NPU.

Usage (Studio venv):
  ~/physical-ai-studio/application/backend/.venv/bin/python scripts/policy/bench_policy.py <export_dir/act.xml> [CPU GPU NPU] [--n 200]
Writes <export_dir>/bench.json. Inputs are random tensors of the exported static shapes, so this measures
pure inference time per call (one call = one 60-step action chunk), not camera or preprocessing time.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import openvino as ov

args = [a for a in sys.argv[1:] if not a.startswith("--")]
n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 200
xml = Path(args[0])
devices = [a for a in args[1:] if not a.isdigit()] or ["CPU", "GPU", "NPU"]

core = ov.Core()
model = core.read_model(xml)
rng = np.random.default_rng(0)
feed = {}
for i in model.inputs:
    shape = [d.get_length() for d in i.partial_shape]
    if i.element_type == ov.Type.i64:
        feed[i.any_name] = np.zeros(shape, dtype=np.int64)
    else:
        feed[i.any_name] = rng.random(shape, dtype=np.float32)

results = {}
for dev in devices:
    if dev not in core.available_devices:
        results[dev] = {"error": "device not available"}
        continue
    try:
        t0 = time.perf_counter()
        cm = core.compile_model(model, dev, {"PERFORMANCE_HINT": "LATENCY"})
        compile_s = time.perf_counter() - t0
        req = cm.create_infer_request()
        for _ in range(20):
            req.infer(feed)
        ts = []
        for _ in range(n):
            t = time.perf_counter()
            req.infer(feed)
            ts.append((time.perf_counter() - t) * 1000)
        ts = np.array(ts)
        prec = cm.get_property("INFERENCE_PRECISION_HINT") if dev != "NPU" else "n/a"
        results[dev] = {"median_ms": round(float(np.median(ts)), 2), "p95_ms": round(float(np.percentile(ts, 95)), 2),
                        "p99_ms": round(float(np.percentile(ts, 99)), 2), "compile_s": round(compile_s, 1),
                        "n": n, "precision": str(prec)}
    except Exception as e:  # noqa: BLE001 - report and continue with the next device
        results[dev] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    print(dev, results[dev], flush=True)

out = xml.parent / "bench.json"
prev = json.loads(out.read_text()) if out.exists() else {}
prev.update(results)
out.write_text(json.dumps(prev, indent=1))
print("written", out)
