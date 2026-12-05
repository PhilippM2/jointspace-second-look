"""Calibrate on val only, test on test only, presence reference from empty-scene crops.

Runs in the runtime env through the same preprocessing and OpenVINO model the
robot loop uses, so the numbers describe what runs on site.

Threshold (spec 7.3.4): the threshold with zero missed validation defects if
one exists with a false-reject rate under 10%, otherwise the F1-optimal one.
Margin: the smallest half-width whose band around the threshold contains every
validation error, measured on the normalised scale (threshold = 0.5) and
clamped to [0.03, 0.15].
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..eval.stats import auroc, confusion, timing
from ..vision.ov_inspector import OVModel, preprocess, presence_stat
from .dataset import CropSet, brick_id, pose_of

MARGIN_MIN, MARGIN_MAX = 0.03, 0.15
FRR_LIMIT = 0.10


@dataclass
class Scored:
    path: Path
    label: str
    raw: float
    amap: Optional[np.ndarray]


def score_split(model: OVModel, cs: CropSet, split: str) -> list[Scored]:
    out = []
    for label in ("good", "defect"):
        for f in cs.files(split, label):
            raw, amap, _ = model(preprocess(cv2.imread(str(f)), model.size))
            out.append(Scored(f, label, raw, amap))
    return out


def to_norm(raw: float, t: float) -> float:
    """Normalised scale used for margins and plots: threshold maps to 0.5, zero to zero."""
    return 0.5 * raw / t if t > 0 else raw


def choose_threshold(goods: list[float], defects: list[float]) -> tuple[float, str]:
    if not defects:
        # No validation defects: flag anything above the highest validation good, with 10% headroom.
        return (max(goods) * 1.10 if goods else 1.0), "no val defects: 1.10 x max val good (UNVALIDATED)"
    dmin = min(defects)
    below = [g for g in goods if g < dmin]
    t0 = (dmin + max(below)) / 2 if below else dmin
    frr = sum(g >= t0 for g in goods) / max(len(goods), 1)
    if frr < FRR_LIMIT:
        return t0, f"zero missed val defects, val false-reject {frr:.1%} < {FRR_LIMIT:.0%}"
    cands = sorted(set(goods) | set(defects))
    best, best_f1 = cands[0], -1.0
    for t in cands:
        tp = sum(d >= t for d in defects)
        fp = sum(g >= t for g in goods)
        fn = len(defects) - tp
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 > best_f1:
            best, best_f1 = t, f1
    return best, f"F1-optimal (F1 {best_f1:.3f}); zero-miss threshold would reject {frr:.1%} of val goods"


def choose_margin(goods: list[float], defects: list[float], t: float) -> tuple[float, int]:
    errs = [g for g in goods if g >= t] + [d for d in defects if d < t]
    if not errs:
        return MARGIN_MIN, 0
    need = max(abs(to_norm(e, t) - 0.5) for e in errs) + 1e-6
    return float(min(max(need, MARGIN_MIN), MARGIN_MAX)), len(errs)


def metrics_at(scored: list[Scored], t: float, m_norm: float) -> dict:
    goods = [s for s in scored if s.label == "good"]
    defects = [s for s in scored if s.label == "defect"]
    truth = [s.label == "defect" for s in scored]
    pred = [s.raw >= t for s in scored]
    cm = confusion(truth, pred)
    unsure = sum(abs(to_norm(s.raw, t) - 0.5) < m_norm for s in scored)
    out = {"n_good": len(goods), "n_defect": len(defects),
           "auroc": auroc([s.raw for s in goods], [s.raw for s in defects]),
           "at_threshold": cm.as_dict(), "unsure_band_count": unsure,
           "reject_if_unsure": confusion(truth, [s.raw >= t or abs(to_norm(s.raw, t) - 0.5) < m_norm
                                                 for s in scored]).as_dict(),
           "good_scores_norm": timing([to_norm(s.raw, t) for s in goods]),
           "defect_scores_norm": timing([to_norm(s.raw, t) for s in defects])}
    per_brick: dict[str, float] = {}
    for s in goods:
        b = brick_id(s.path)
        if b:
            per_brick[b] = max(per_brick.get(b, -1e9), s.raw)
    if per_brick:
        k = sum(v >= t for v in per_brick.values())
        from ..eval.stats import wilson
        out["per_brick_false_reject"] = wilson(k, len(per_brick)).as_dict()
    return out


def presence(cs: CropSet, out_dir: Path) -> Optional[dict]:
    """Empty-scene reference from train/empty; threshold separates val empty from val brick crops."""
    empties = cs.fixed_files("train", "empty")
    if not empties:
        return None
    imgs = [cv2.imread(str(f)) for f in empties]
    h, w = imgs[0].shape[:2]
    ref = np.median(np.stack([cv2.resize(i, (w, h)) for i in imgs]), axis=0).astype(np.uint8)   # median empty image
    cv2.imwrite(str(out_dir / "presence_ref.png"), ref)
    ev = cs.fixed_files("val", "empty") or empties
    bricks = cs.fixed_files("val", "good") + cs.fixed_files("val", "defect") or cs.fixed_files("train", "good")
    se = [presence_stat(cv2.imread(str(f)), ref) for f in ev]
    sb = [presence_stat(cv2.imread(str(f)), ref) for f in bricks]
    if max(se) < min(sb):
        thr, note = (max(se) + min(sb)) / 2, "separates val empty and brick crops"
    else:
        cands = sorted(se + sb)
        thr = min(cands, key=lambda t: sum(x >= t for x in se) + sum(x < t for x in sb))
        note = "OVERLAP between empty and brick statistics: check lighting and ROI"
    return {"reference": "presence_ref.png", "threshold": float(thr), "note": note,
            "statistic": "fraction of pixels changed vs the median empty image",
            "empty_stat": timing(se), "brick_stat": timing(sb),
            "source": "val" if cs.fixed_files("val", "empty") else "train (no val/empty captured)"}


def calibrate(model_dir: Path, cs: CropSet, precision: str = "FP16", device: str = "CPU") -> dict:
    xml = model_dir / ("model_int8.xml" if precision == "INT8" else "model.xml")
    model = OVModel(xml, device, cache_dir=model_dir.parent / ".ov_cache")
    val = score_split(model, cs, "val")
    goods = [s.raw for s in val if s.label == "good"]
    defects = [s.raw for s in val if s.label == "defect"]
    if not goods:
        raise ValueError("val/good is empty: capture a separate validation session")
    t, method = choose_threshold(goods, defects)
    m_norm, n_err = choose_margin(goods, defects, t)
    maps_g = [s.amap for s in val if s.label == "good" and s.amap is not None]
    maps_d = [s.amap for s in val if s.label == "defect" and s.amap is not None]
    heat_lo = float(np.median([np.median(a) for a in maps_g])) if maps_g else 0.0
    heat_hi = float(np.percentile(np.concatenate([a.ravel() for a in maps_d]), 99.5)) if maps_d else \
        (float(max(a.max() for a in maps_g)) * 1.2 if maps_g else 1.0)
    return {"threshold": float(t), "margin_norm": m_norm, "margin": float(m_norm * t / 0.5), "method": method,
            "val_errors_in_band": n_err, "heat_lo": heat_lo, "heat_hi": max(heat_hi, heat_lo + 1e-6),
            "val": metrics_at(val, t, m_norm), "device": device, "precision": precision}


def test(model_dir: Path, cs: CropSet, cal: dict, precision: str = "FP16", device: str = "CPU") -> dict:
    xml = model_dir / ("model_int8.xml" if precision == "INT8" else "model.xml")
    model = OVModel(xml, device, cache_dir=model_dir.parent / ".ov_cache")
    scored = score_split(model, cs, "test")
    if not scored:
        return {"note": "no test images"}
    return metrics_at(scored, cal["threshold"], cal["margin_norm"])


def write_metadata(model_dir: Path, view: str, cs: CropSet, cal: dict, test_metrics: dict,
                   pres: Optional[dict], extra: Optional[dict] = None) -> dict:
    p = model_dir / "metadata.json"
    old = json.loads(p.read_text()) if p.is_file() else {}
    meta = {**old, "view": view, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "roi": cs.roi,
            "frame_size": cs.frame_size,
            "data": {"counts": cs.counts, "sessions": cs.sessions},
            "synthetic_defects": cs.synthetic_defects,
            "calibration": {k: cal[k] for k in ("threshold", "margin", "margin_norm", "method",
                                                "val_errors_in_band", "heat_lo", "heat_hi", "device")},
            "validation": cal["val"], "test": test_metrics, "presence": pres,
            "score_semantics": "raw PatchCore pred_score; defect if >= threshold; unsure if |0.5*raw/threshold - 0.5| < margin_norm",
            "roi_mode": cs.roi_mode, "brick_found": cs.brick_found or None,
            "backdrop": "backdrop.png" if cs.backdrop else None}
    if cs.backdrop:                                    # the run compares against the same backdrop
        import shutil
        shutil.copyfile(cs.backdrop, model_dir / "backdrop.png")
    meta.update(extra or {})
    p.write_text(json.dumps(meta, indent=2))
    return meta


def wiggle_check(model_dir: Path, cs: CropSet, decision_threshold: float = 0.5, decision_margin: float = 0.08,
                 precision: str = "FP16", device: str = "CPU") -> dict:
    """Do good bricks stay below the unsure band at the re-look wiggle poses?

    Scores every val and test GOOD crop on the decision scale (the same mapping the inspector uses) and
    groups them by wrist pose. PASS when no good crop at a wiggle pose reaches the band's lower edge.
    """
    meta = json.loads((model_dir / "metadata.json").read_text())
    c = meta["calibration"]
    if precision == "INT8":
        c = (meta.get("int8") or {}).get("calibration") or c
    t, m_norm = c["threshold"], c["margin_norm"]
    m_raw = m_norm * t / 0.5
    xml = model_dir / ("model_int8.xml" if precision == "INT8" else "model.xml")
    model = OVModel(xml, device, cache_dir=model_dir.parent / ".ov_cache")
    lo = decision_threshold - decision_margin
    by_pose: dict[str, list[float]] = {}
    for split in ("val", "test"):
        for f in cs.files(split, "good"):
            raw, _, _ = model(preprocess(cv2.imread(str(f)), model.size))
            s = decision_threshold + (raw - t) * (decision_margin / max(m_raw, 1e-9))
            by_pose.setdefault(pose_of(f), []).append(min(max(s, 0.0), 1.0))
    poses = {p: {"n": len(v), "max": max(v), "p95": float(np.percentile(v, 95)), "median": float(np.median(v)),
                 "at_or_above_band": sum(x >= lo for x in v)} for p, v in sorted(by_pose.items())}
    wiggles = {p: v for p, v in poses.items() if p != "base"}
    if not wiggles:
        verdict = "NO DATA: no good val/test images at wiggle poses (capture with --arm ... to include them)"
    elif any(v["at_or_above_band"] for v in wiggles.values()):
        verdict = "FAIL: good bricks reach the unsure band at a wiggle pose; add wiggle poses to train and retrain"
    else:
        verdict = "PASS: good bricks stay below the unsure band at every wiggle pose"
    return {"band_lower_edge": lo, "poses": poses, "verdict": verdict, "precision": precision}
