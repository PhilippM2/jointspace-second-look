"""Benchmark per model, precision and device (spec 7.4).

Cold and cached compile time, first inference, and median/p95 latency over at
least 200 iterations with real preprocessing on real crops. Package energy per
inference from RAPL when readable, otherwise recorded as "not measured".
Concurrent mode measures inspection latency while a policy model runs at the
control rate on its own device.
"""
from __future__ import annotations

import glob
import os
import socket
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..eval.stats import timing
from ..vision.ov_inspector import preprocess


@dataclass
class BenchRow:
    view: str
    model_path: str
    precision: str
    device: str
    device_name: str = ""
    mode: str = "single"
    cold_compile_s: Optional[float] = None
    cached_compile_s: Optional[float] = None
    first_infer_ms: Optional[float] = None
    median_ms: Optional[float] = None          # preprocessing + inference
    p95_ms: Optional[float] = None
    infer_median_ms: Optional[float] = None    # inference only
    p99_ms: Optional[float] = None
    duty_cycle: Optional[float] = None         # p99 latency / control period (share of one control tick)
    n_iter: int = 0
    duration_s: Optional[float] = None         # sustained mode: wall time of the run
    throughput_start: Optional[float] = None   # sustained mode: inferences/s over the first 10 s
    throughput_end: Optional[float] = None     # ... and over the last 10 s
    throughput_change: Optional[float] = None  # end / start - 1
    peak_temp_c: Optional[float] = None
    ir_weights: str = ""                       # weight element types stored in the IR (e.g. f16, i8)
    exec_precision: str = ""                   # what the device actually computes in (INFERENCE_PRECISION_HINT)
    energy_j: Optional[float] = None
    power_w: Optional[float] = None            # package power over the timed loop (RAPL)
    samples_ms: list = field(default_factory=list)   # every timed latency (preprocessing + inference), ms
    energy_note: str = "not measured"
    notes: str = ""
    extra: dict = field(default_factory=dict)


def _rapl_files() -> list[str]:
    return [p for p in sorted(glob.glob("/sys/class/powercap/intel-rapl:*/energy_uj"))
            if p.count(":") == 1 and os.access(p, os.R_OK)]          # package zones only


def _read_energy(files: list[str]) -> Optional[float]:
    try:
        return sum(int(Path(f).read_text()) for f in files) / 1e6
    except OSError:
        return None


def package_temp_c() -> tuple[Optional[float], str]:
    """Package temperature without root: Intel coretemp 'Package id 0' / x86_pkg_temp, AMD k10temp Tctl."""
    best: Optional[tuple[float, str]] = None
    for h in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            name = Path(h, "name").read_text().strip()
        except OSError:
            continue
        for inp in sorted(glob.glob(f"{h}/temp*_input")):
            label_p = Path(inp.replace("_input", "_label"))
            label = label_p.read_text().strip() if label_p.is_file() else ""
            if (name == "coretemp" and label.startswith("Package")) or (name == "k10temp" and label in ("Tctl", "Tdie")):
                try:
                    return int(Path(inp).read_text()) / 1000.0, f"{name} {label}"
                except OSError:
                    pass
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        try:
            if Path(z, "type").read_text().strip() == "x86_pkg_temp":
                return int(Path(z, "temp").read_text()) / 1000.0, "x86_pkg_temp"
        except OSError:
            continue
    return (best[0], best[1]) if best else (None, "no package sensor readable")


def ir_weight_types(model) -> str:
    """Element types of the IR's weight constants that matter for precision: f32, f16, i8, u8."""
    kept = {"f32", "f16", "i8", "u8"}
    types = {n.get_element_type().get_type_name() for n in model.get_ops() if n.get_type_name() == "Constant"}
    return ",".join(sorted(t for t in types if t in kept))


def load_crops(crop_dirs: list[Path], limit: int = 64) -> list[np.ndarray]:
    files: list[Path] = []
    for d in crop_dirs:
        files += sorted(d.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"no crops in {[str(d) for d in crop_dirs]}")
    return [cv2.imread(str(f)) for f in files[:limit]]


class PolicyLoad:
    """Runs a policy IR at a fixed rate on a device in a background thread (concurrent mode)."""

    def __init__(self, xml: Path, device: str, hz: float) -> None:
        import openvino as ov
        core = ov.Core()
        m = core.read_model(str(xml))
        shapes = {}
        for i in m.inputs:
            ps = i.get_partial_shape()
            shapes[i.get_any_name()] = [d.get_length() if d.is_static else 1 for d in ps]
        m.reshape(shapes)
        self.cm = core.compile_model(m, device)
        self.req = self.cm.create_infer_request()
        self.inputs = {k: np.zeros(v, dtype=np.float32) for k, v in shapes.items()}
        self.period, self.stop_flag, self.ticks, self.late = 1.0 / hz, False, 0, 0
        self.t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        nxt = time.perf_counter()
        while not self.stop_flag:
            self.req.infer(self.inputs)
            self.ticks += 1
            nxt += self.period
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            else:
                self.late += 1
                nxt = time.perf_counter()

    def __enter__(self) -> "PolicyLoad":
        self.t.start()
        return self

    def __exit__(self, *a: object) -> None:
        self.stop_flag = True
        self.t.join(2)


def bench_one(view: str, xml: Path, precision: str, device: str, crops: list[np.ndarray], n_iter: int = 200,
              size: int = 256, mode: str = "single", control_hz: float = 30.0, sustained_s: float = 0.0) -> BenchRow:
    import openvino as ov
    row = BenchRow(view, str(xml), precision, device, mode=mode)
    try:
        core0 = ov.Core()
        row.device_name = core0.get_property(device, "FULL_DEVICE_NAME").strip()
        with tempfile.TemporaryDirectory(prefix="ovcache-") as cache:
            def compile_once():
                core = ov.Core()
                core.set_property({"CACHE_DIR": cache})
                m = core.read_model(str(xml))
                m.reshape({m.inputs[0]: [1, 3, size, size]})
                t = time.perf_counter()
                cm = core.compile_model(m, device)
                return cm, time.perf_counter() - t
            _, row.cold_compile_s = compile_once()
            cm, row.cached_compile_s = compile_once()
        try:
            row.exec_precision = str(cm.get_property("INFERENCE_PRECISION_HINT")).replace("<Type: '", "").rstrip("'>")
        except Exception:  # noqa: BLE001
            row.exec_precision = "unknown"
        row.ir_weights = ir_weight_types(core0.read_model(str(xml)))
        req = cm.create_infer_request()
        x = preprocess(crops[0], size)
        t = time.perf_counter()
        req.infer({0: x})
        row.first_infer_ms = (time.perf_counter() - t) * 1000
        for c in crops[:5]:
            req.infer({0: preprocess(c, size)})
        rapl = _rapl_files()
        e0 = _read_energy(rapl) if rapl else None
        tot, inf, stamps = [], [], []
        peak = None
        t_start = time.perf_counter()
        i = 0
        while i < n_iter or (sustained_s > 0 and time.perf_counter() - t_start < sustained_s):
            t0 = time.perf_counter()
            x = preprocess(crops[i % len(crops)], size)
            t1 = time.perf_counter()
            req.infer({0: x})
            t2 = time.perf_counter()
            tot.append((t2 - t0) * 1000)
            inf.append((t2 - t1) * 1000)
            stamps.append(t2 - t_start)
            if sustained_s > 0 and i % 20 == 0:
                c, _ = package_temp_c()
                if c is not None:
                    peak = c if peak is None else max(peak, c)
            i += 1
        e1 = _read_energy(rapl) if rapl else None
        loop_s = time.perf_counter() - t_start
        row.samples_ms = [round(v, 3) for v in tot[:5000]]
        tt, ti = timing(tot), timing(inf)
        n = len(tot)
        row.median_ms, row.p95_ms, row.infer_median_ms, row.n_iter = tt["median"], tt["p95"], ti["median"], n
        row.p99_ms = float(np.percentile(tot, 99))
        row.duty_cycle = row.p99_ms / (1000.0 / control_hz)
        if sustained_s > 0:
            st = np.asarray(stamps)
            row.duration_s = float(loop_s)                 # the loop stops on a clock check after the last stamp
            first, last = st <= 10.0, st >= st[-1] - 10.0
            row.throughput_start = float(first.sum() / min(10.0, st[-1]))
            row.throughput_end = float(last.sum() / min(10.0, st[-1]))
            row.throughput_change = row.throughput_end / row.throughput_start - 1.0
            row.peak_temp_c = peak
        if e0 is not None and e1 is not None and e1 >= e0:
            row.energy_j = (e1 - e0) / n
            row.power_w = (e1 - e0) / loop_s if loop_s > 0 else None
            row.energy_note = "RAPL package energy (whole package, includes idle and other load)"
    except Exception as e:  # noqa: BLE001 - a failing device is a result, not a crash
        row.notes = f"FAILED: {type(e).__name__}: {e}"
    return row


def run_bench(view: str, model_dir: Path, crop_dirs: list[Path], devices: list[str],
              precisions: list[str], n_iter: int = 200, policy_xml: Optional[Path] = None,
              policy_device: str = "GPU", policy_hz: float = 30.0, sustained_s: float = 0.0,
              control_hz: float = 30.0) -> list[BenchRow]:
    crops = load_crops(crop_dirs)
    rows = []
    for prec in precisions:
        xml = model_dir / ("model_int8.xml" if prec == "INT8" else "model.xml")
        if not xml.is_file():
            continue
        for dev in devices:
            rows.append(bench_one(view, xml, prec, dev, crops, n_iter, control_hz=control_hz))
            if sustained_s > 0:
                rows.append(bench_one(view, xml, prec, dev, crops, 0, mode="sustained", control_hz=control_hz,
                                      sustained_s=sustained_s))
            if policy_xml is not None:
                try:
                    with PolicyLoad(policy_xml, policy_device, policy_hz) as load:
                        r = bench_one(view, xml, prec, dev, crops, n_iter, mode="concurrent", control_hz=control_hz)
                    r.extra = {"policy": str(policy_xml), "policy_device": policy_device, "policy_hz": policy_hz,
                               "policy_ticks": load.ticks, "policy_late_ticks": load.late}
                except Exception as e:  # noqa: BLE001
                    r = BenchRow(view, str(xml), prec, dev, mode="concurrent", notes=f"FAILED: {e}")
                rows.append(r)
    return rows


def store(rows: list[BenchRow], db_path: str) -> str:
    import json
    import uuid

    from ..logging.db import connect
    con = connect(db_path)
    host = socket.gethostname()
    session = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    for r in rows:
        con.execute(
            "INSERT INTO benchmarks (t_wall, host, view, model_path, precision, device, device_name, mode, "
            "cold_compile_s, cached_compile_s, first_infer_ms, median_ms, p95_ms, n_iter, energy_j, energy_note, "
            "source, notes, p99_ms, duty_cycle, duration_s, throughput_start, throughput_end, throughput_change, "
            "peak_temp_c, ir_weights, exec_precision, session, power_w, samples_json) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), host, r.view, r.model_path, r.precision, r.device, r.device_name, r.mode,
             r.cold_compile_s, r.cached_compile_s, r.first_infer_ms, r.median_ms, r.p95_ms, r.n_iter,
             r.energy_j, r.energy_note, "measured", (r.notes + (" " + json.dumps(r.extra) if r.extra else "")).strip(),
             r.p99_ms, r.duty_cycle, r.duration_s, r.throughput_start, r.throughput_end, r.throughput_change,
             r.peak_temp_c, r.ir_weights, r.exec_precision, session, r.power_w,
             json.dumps(r.samples_ms) if r.samples_ms else None))
    con.commit()
    con.close()
    return session


LATEST_SESSION_SQL = ("SELECT * FROM benchmarks b WHERE session = (SELECT session FROM benchmarks b2 "
                      "WHERE b2.view = b.view AND b2.session IS NOT NULL ORDER BY b2.t_wall DESC LIMIT 1) "
                      "ORDER BY view, mode, precision, device")


def recommend(rows: list[BenchRow], precision: str) -> Optional[BenchRow]:
    ok = [r for r in rows if r.precision == precision and r.p95_ms is not None and not r.notes.startswith("FAILED")
          and r.mode != "sustained"]
    conc = [r for r in ok if r.mode == "concurrent"]
    pool = conc or ok
    return min(pool, key=lambda r: r.p95_ms) if pool else None


def table(rows: list[BenchRow]) -> str:
    hdr = (f"{'prec':5} {'device':6} {'mode':10} {'cold s':>7} {'cached s':>8} {'first ms':>8} {'med ms':>7} "
           f"{'p95 ms':>7} {'p99 ms':>7} {'duty':>5} {'J/inf':>7}  device name / notes")
    lines = [hdr, "-" * len(hdr)]
    for r in rows:
        f = lambda v, p=2: "-" if v is None else f"{v:.{p}f}"  # noqa: E731
        lines.append(f"{r.precision:5} {r.device:6} {r.mode:10} {f(r.cold_compile_s):>7} {f(r.cached_compile_s):>8} "
                     f"{f(r.first_infer_ms, 1):>8} {f(r.median_ms, 1):>7} {f(r.p95_ms, 1):>7} {f(r.p99_ms, 1):>7} "
                     f"{f(r.duty_cycle, 2):>5} {f(r.energy_j, 3) if r.energy_j is not None else 'n/m':>7}  "
                     f"{r.device_name} [weights {r.ir_weights}, computes {r.exec_precision}] {r.notes}")
        if r.mode == "sustained" and r.throughput_start:
            lines.append(f"{'':24}sustained {r.duration_s:.0f}s: {r.throughput_start:.1f} -> {r.throughput_end:.1f} "
                         f"inf/s ({r.throughput_change:+.0%}), peak package {f(r.peak_temp_c, 1)} C")
    return "\n".join(lines)


__all__ = ["BenchRow", "run_bench", "store", "recommend", "table", "asdict"]
