"""`secondlook inspect train|export|calibrate|test|quantize|bench|all --view <view>`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..cli import _load, command


def _fmt_rate(d: dict) -> str:
    if not d or not d.get("n"):
        return "n/a"
    return f"{d['p']:.1%} [{d['lo']:.1%}, {d['hi']:.1%}] ({d['k']}/{d['n']})"


def summary_table(meta: dict) -> str:
    rows = []
    syn = meta.get("synthetic_defects")
    rows.append(f"view {meta['view']}   roi {meta.get('roi')}   data {meta['data']['counts']}")
    if syn:
        rows.append("!! SYNTHETIC DEFECTS in val/test: these metrics only prove the pipeline runs, "
                    "not that it finds real defects !!")
    c = meta["calibration"]
    rows.append(f"threshold {c['threshold']:.4g} (raw)  margin {c['margin_norm']:.3f} (normalised)  method: {c['method']}")
    for name, key in (("validation", "validation"), ("test", "test")):
        m = meta.get(key) or {}
        if not m.get("at_threshold"):
            rows.append(f"{name:10s} n/a")
            continue
        a = m["at_threshold"]
        rows.append(f"{name:10s} AUROC {m['auroc'] if m['auroc'] is None else round(m['auroc'], 4)}   "
                    f"recall {_fmt_rate(a['recall'])}   precision {_fmt_rate(a['precision'])}")
        rows.append(f"{'':10s} escaped defects {_fmt_rate(a['escaped'])}   false rejects {_fmt_rate(a['false_reject'])}"
                    f"   unsure-band images {m['unsure_band_count']}")
        if m.get("per_brick_false_reject"):
            rows.append(f"{'':10s} per-brick false reject (max over looks) {_fmt_rate(m['per_brick_false_reject'])}")
    q = meta.get("int8")
    if q and q.get("status") == "failed":
        rows.append(f"INT8       quantization FAILED, FP16 kept: {q.get('error', '')[-200:]}")
    elif q:
        rows.append(f"INT8       test AUROC {q.get('test_auroc_int8')} vs FP16 {q.get('test_auroc_fp16')}  "
                    f"drop {q.get('auroc_drop')}  devices {q.get('devices')}  -> {q.get('verdict')}")
    wc = meta.get("wiggle_check")
    if wc:
        rows.append(f"wiggle     {wc['verdict']}")
    pres = meta.get("presence")
    rows.append("presence   " + (f"threshold {pres['threshold']:.2f} ({pres['note']})" if pres
                                 else "DISABLED: no train/empty images captured (capture --label empty)"))
    return "\n".join(rows)


@command
def add_inspect(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("inspect", help="inspection pipeline per view")
    p.add_argument("step", choices=["train", "export", "calibrate", "test", "quantize", "bench", "all", "show",
                                    "wiggle-check", "models"])
    p.add_argument("--view", help="required for every step but `models`")
    p.add_argument("--data", default="data")
    p.add_argument("--work", default="work")
    p.add_argument("--train-python", help="python of the training env (default .venv-train/bin/python)")
    p.add_argument("--devices", help="comma list for quantize check and bench (default: all available)")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--policy-xml", help="policy IR for the concurrent benchmark")
    p.add_argument("--policy-device", default="GPU")
    p.add_argument("--policy-hz", type=float, default=30.0)
    p.add_argument("--db", help="benchmark database (default logging.db)")
    p.add_argument("--sustained-s", type=float, default=0.0,
                   help="also run each device this long (>= 100 s per spec) for throughput change and peak temperature")

    def run(a: argparse.Namespace) -> int:
        import openvino as ov

        from . import bench as B
        from .pipeline import Pipeline
        cfg = _load(a)
        if a.step == "models":
            from ..core.config import INSPECTION_MODELS, REFUSED_MODELS
            for k, v in INSPECTION_MODELS.items():
                print(f"  {k:14} {'(in use) ' if k == cfg.inspection.model else ''}{v}")
            for k, v in REFUSED_MODELS.items():
                print(f"  {k:14} not supported: {v}")
            print("measured results: docs/INSPECTION_MODELS.md; set inspection.model in cell.yaml")
            return 0
        if not a.view:
            raise SystemExit("--view is required for this step")
        print(f"   inspection model: {cfg.inspection.model}", flush=True)
        pl = Pipeline(cfg, a.view, a.data, a.work, a.train_python)
        devices = a.devices.split(",") if a.devices else [d for d in ov.Core().available_devices]
        meta_p = pl.model_dir / "metadata.json"
        steps = ["train", "export", "calibrate", "quantize", "wiggle-check", "bench"] if a.step == "all" else [a.step]
        rc = 0
        warnings: list[str] = []
        st = None
        if a.step == "all":                       # the dashboard's training card reads this file
            from .status import StatusFile, status_path
            st = StatusFile(status_path(cfg.logging.db), a.view, steps)   # next to the dashboard's db
        try:
            for i, step in enumerate(steps):
                if st:
                    st.step(step, i)
                print(f"== {step} ({a.view})", flush=True)
                if step == "train":
                    info = pl.train()
                    print(f"   trained on {info.get('n_train')} images in {info.get('train_s', 0):.1f}s  {info.get('versions')}")
                elif step == "export":
                    info = pl.export()
                    print(f"   exported in {info.get('export_s', 0):.1f}s  outputs {info.get('outputs')}")
                elif step in ("calibrate", "test"):
                    cal, tst = pl.calibrate_and_test("FP16")
                    pl.write(cal, tst)
                    print(f"   threshold {cal['threshold']:.4g}  margin {cal['margin_norm']:.3f}  ({cal['method']})")
                elif step == "quantize":
                    q = pl.quantize(devices)
                    print(f"   {q['verdict']}")
                    if q.get("status") == "failed":
                        warnings.append(f"quantization failed for view {a.view}: {q['error'][-300:]}")
                        print(f"   WARNING: quantization failed; continuing with the FP16 model "
                              f"({q['error'].splitlines()[-1][:200] if q['error'] else ''})", flush=True)
                        if cfg.view(a.view).precision == "INT8":
                            warnings.append(f"views[{a.view}].precision is INT8 but there is no INT8 model: "
                                            "set it to FP16 in cell.yaml")
                elif step == "bench":
                    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
                    precs = ["FP16"] + (["INT8"] if (pl.model_dir / "model_int8.xml").is_file() else [])
                    cs = pl.crops
                    dirs = [cs.root / "test" / "good", cs.root / "test" / "defect", cs.root / "val" / "good"]
                    policy = Path(a.policy_xml) if a.policy_xml else _policy_xml(cfg)
                    if policy is None:
                        print("   concurrent mode: not measured (no policy export; pass --policy-xml)")
                    rows = B.run_bench(a.view, pl.model_dir, [d for d in dirs if d.is_dir()], devices, precs,
                                       a.iters, policy, a.policy_device, a.policy_hz, a.sustained_s, cfg.arm.control_hz)
                    B.store(rows, a.db or cfg.logging.db)
                    print(B.table(rows))
                    use = "INT8" if (meta.get("int8") or {}).get("keep_int8") else "FP16"
                    best = B.recommend(rows, use)
                    if best:
                        print(f"   placement recommendation for view {a.view}: {use} on {best.device} "
                              f"({best.device_name}, p95 {best.p95_ms:.1f} ms, {best.mode}); set views[{a.view}].device "
                              f"and .precision in {cfg.path}")
                elif step == "wiggle-check" and getattr(pl.v, "when", None) == "before_pick":
                    meta = json.loads(meta_p.read_text())    # the brick lies still on the station: no re-look wiggle
                    meta["wiggle_check"] = {"verdict": "NOT USED: the view looks at the brick lying still "
                                                       "(before_pick); there is no wrist wiggle"}
                    meta_p.write_text(json.dumps(meta, indent=2))
                    print(f"   {meta['wiggle_check']['verdict']}")
                elif step == "wiggle-check":
                    from .calibrate import wiggle_check
                    prec = pl.v.precision if (pl.v.precision != "INT8" or
                                              (pl.model_dir / "model_int8.xml").is_file()) else "FP16"
                    wc = wiggle_check(pl.model_dir, pl.crops, cfg.decision.threshold, cfg.decision.uncertain_margin,
                                      prec)
                    meta = json.loads(meta_p.read_text())
                    meta["wiggle_check"] = wc
                    meta_p.write_text(json.dumps(meta, indent=2))
                    print(f"   unsure band starts at {wc['band_lower_edge']:.2f} (decision scale), {wc['precision']}")
                    for pose, v in wc["poses"].items():
                        print(f"   pose {pose:8s} n={v['n']:3d}  median {v['median']:.2f}  p95 {v['p95']:.2f}  "
                              f"max {v['max']:.2f}  at/above band {v['at_or_above_band']}")
                    print(f"   {wc['verdict']}")
                    if wc["verdict"].startswith("FAIL"):
                        rc = 3
                elif step == "show":
                    pass
        except BaseException as e:                # Ctrl-C included: the card must not say running
            if st:
                st.fail(e)
            raise
        if meta_p.is_file():
            print("\n" + summary_table(json.loads(meta_p.read_text())))
        for w in warnings:                    # warnings, not errors: the FP16 model is complete and usable
            print(f"WARNING: {w}")
        if st:
            st.finish(rc, meta_p, warnings)
        return rc
    p.set_defaults(func=run)


def _policy_xml(cfg) -> Path | None:
    if not cfg.pick.policy_export:
        return None
    xs = sorted(Path(cfg.pick.policy_export).glob("exports/openvino/*.xml"))
    return xs[0] if xs else None


@command
def add_recover(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("recover", help="after a camera move: re-reference, retrain and recalibrate one view, timed")
    p.add_argument("--view", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--work", default="work")
    p.add_argument("--train-python", help="python of the training env (default .venv-train/bin/python)")

    def run(a: argparse.Namespace) -> int:
        cfg = _load(a)
        rows = recover(cfg, a.view, a.data, a.work, a.train_python)
        return 0 if all(ok for _, _, ok, _ in rows) else 1
    p.set_defaults(func=run)


def recover(cfg, view: str, data: str = "data", work: str = "work", train_python=None, out=print) -> list:
    """Recapture the reference, retrain (train + export) and recalibrate, in that order; print each step's
    time and the total. Stops at the first failing step. Returns [(step, seconds, ok, note)]."""
    import time

    from ..vision.cli import reref
    from .pipeline import Pipeline
    pl = None

    def train():
        nonlocal pl
        pl = Pipeline(cfg, view, data, work, train_python)
        info = pl.train()
        return f"{info.get('n_train')} images"

    def export():
        info = pl.export()
        return f"outputs {info.get('outputs')}"

    def calibrate():
        cal, tst = pl.calibrate_and_test("FP16")
        pl.write(cal, tst)
        return f"threshold {cal['threshold']:.4g}, margin {cal['margin_norm']:.3f}"

    def quantize():
        q = pl.quantize([cfg.view(view).device])
        return q.get("verdict", "")

    steps = [("recapture", lambda: ", ".join(f"{k}: {v}" for k, v in reref(cfg, [view], out=lambda *_: None).items())),
             ("retrain", train), ("export", export), ("recalibrate", calibrate)]
    v = cfg.view(view)
    if v is None:
        raise SystemExit(f"no view {view!r} in {cfg.path}")
    if v.precision == "INT8":                      # the INT8 model and its calibration follow the new model
        steps.append(("quantize", quantize))
    rows = []
    t_all = time.perf_counter()
    for name, fn in steps:
        out(f"== {name} ({view})")
        t = time.perf_counter()
        try:
            note, ok = fn(), True
        except Exception as e:  # noqa: BLE001 - report the step that failed, then stop
            note, ok = f"FAILED: {type(e).__name__}: {e}", False
        dt = time.perf_counter() - t
        rows.append((name, dt, ok, note))
        out(f"   {dt:7.1f} s  {note}")
        if not ok:
            break
    total = time.perf_counter() - t_all
    out(f"recover {view}: total {total:.1f} s" + ("" if all(r[2] for r in rows) else f" (stopped at {rows[-1][0]})"))
    return rows

