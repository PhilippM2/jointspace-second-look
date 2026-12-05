"""Build the per-view crop dataset from captured frames, using the view's current ROI.

data/<view>/<split>/<label>/*.jpg  ->  work/<view>/crops/<split>/<label>/*.png

Only OpenCV and numpy: runs in either environment.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..vision.capture import LABELS, SPLITS, read_manifest
from ..vision.frames import crop as roi_crop

BRICK_RE = re.compile(r"_(B[\w-]+?)(?:_(studs|front|back|jawL|jawR|bottom))?(?:_pose-[\w+.-]+)?$")
POSE_RE = re.compile(r"_pose-([\w+.-]+)$")


@dataclass
class CropSet:
    root: Path
    counts: dict[str, dict[str, int]] = field(default_factory=dict)
    roi: Optional[list[int]] = None
    frame_size: Optional[list[int]] = None     # [width, height] of the captured frames (ROI is in these pixels)
    synthetic_defects: bool = False
    sessions: dict[str, list[str]] = field(default_factory=dict)
    roi_mode: str = "fixed"
    fixed_root: Optional[Path] = None          # brick mode: the plain ROI crops (presence works on these)
    brick_found: dict[str, list[int]] = field(default_factory=dict)   # brick mode: {split/label: [found, total]}

    def files(self, split: str, label: str) -> list[Path]:
        d = self.root / split / label
        return sorted(d.glob("*.png")) if d.is_dir() else []

    def fixed_files(self, split: str, label: str) -> list[Path]:
        """The plain ROI crops (same as files() in fixed mode)."""
        d = (self.fixed_root or self.root) / split / label
        return sorted(d.glob("*.png")) if d.is_dir() else []

    @property
    def backdrop(self) -> Optional[Path]:
        p = self.root / "backdrop.png"
        return p if p.is_file() else None


def brick_id(path: Path) -> Optional[str]:
    m = BRICK_RE.search(path.stem)
    return m.group(1) if m else None


def pose_of(path: Path) -> str:
    """Wrist pose tag from the file name ("base", "w+8", "w-8"); untagged frames count as "base"."""
    m = POSE_RE.search(path.stem)
    return m.group(1) if m else "base"


def build(data_root: str | Path, view: str, roi: Optional[list[int]], work: str | Path,
          roi_mode: str = "fixed") -> CropSet:
    src = Path(data_root) / view
    if not src.is_dir():
        raise FileNotFoundError(f"{src}: no captured data (secondlook capture --view {view} ...)")
    out = Path(work) / view / "crops"
    fixed = Path(work) / view / "crops_fixed"
    for d in (out, fixed):
        if d.exists():
            shutil.rmtree(d)
    cs = CropSet(out, roi=roi, roi_mode=roi_mode, fixed_root=fixed if roi_mode == "brick" else None)
    manifest = read_manifest(Path(data_root), view)
    for s in manifest:
        cs.sessions.setdefault(s["split"], []).append(s["session"])
        if "SYNTHETIC" in (s.get("notes") or ""):
            cs.synthetic_defects = True
    for split in SPLITS:
        for label in LABELS:
            files = sorted((src / split / label).glob("*.jpg")) if (src / split / label).is_dir() else []
            if not files:
                continue
            d = out / split / label
            d.mkdir(parents=True, exist_ok=True)
            for f in files:
                img = cv2.imread(str(f))
                if img is None:
                    raise OSError(f"cannot read {f}")
                size = [img.shape[1], img.shape[0]]
                if cs.frame_size is None:
                    cs.frame_size = size
                elif size != cs.frame_size:
                    raise ValueError(f"{f} is {size[0]}x{size[1]}, other frames are {cs.frame_size[0]}x"
                                     f"{cs.frame_size[1]}: one view must be captured at one resolution")
                cv2.imwrite(str(d / (f.stem + ".png")), roi_crop(img, roi))
            cs.counts.setdefault(split, {})[label] = len(files)
    if roi_mode == "brick":
        _brick_crops(cs)
    (out / "info.json").write_text(json.dumps({"roi": roi, "roi_mode": roi_mode, "frame_size": cs.frame_size,
                                               "counts": cs.counts, "sessions": cs.sessions,
                                               "synthetic_defects": cs.synthetic_defects,
                                               "brick_found": cs.brick_found}, indent=2))
    return cs


def _brick_crops(cs: CropSet) -> None:
    """Brick mode: the ROI crops move to crops_fixed/; crops/ gets brick_crop() of each, against the backdrop
    (median of train/empty, written as crops/backdrop.png). Empty-label crops stay plain (presence only)."""
    from ..vision.brickroi import backdrop_of, brick_crop
    shutil.move(str(cs.root), str(cs.fixed_root))
    cs.root.mkdir(parents=True)
    bd = backdrop_of([cv2.imread(str(f)) for f in cs.fixed_files("train", "empty")])
    if bd is not None:
        cv2.imwrite(str(cs.root / "backdrop.png"), bd)
    for split in SPLITS:
        for label in LABELS:
            files = cs.fixed_files(split, label)
            if not files:
                continue
            d = cs.root / split / label
            d.mkdir(parents=True, exist_ok=True)
            found = 0
            for f in files:
                img = cv2.imread(str(f))
                if label == "empty":
                    cv2.imwrite(str(d / f.name), img)
                    continue
                r = brick_crop(img, bd)
                found += r.found
                cv2.imwrite(str(d / f.name), r.crop)
            if label != "empty":
                cs.brick_found[f"{split}/{label}"] = [found, len(files)]


def synth_defects(data_root: str | Path, view: str, split: str, roi: Optional[list[int]], n: int,
                  seed: int = 0) -> list[Path]:
    """DEV ONLY: draw marker-like strokes and blobs on copies of the split's good images.

    Written to <split>/defect under a session named '<session>-synth' whose manifest
    notes say SYNTHETIC, so every metric built from them is labelled. Never use
    for the event model: draw real defects on real bricks with a marker.
    """
    if split == "train":
        raise ValueError("synthetic defects only for val/test (training uses good images only)")
    import time
    rng = np.random.default_rng(seed)
    root = Path(data_root)
    goods = sorted((root / view / split / "good").glob("*.jpg"))
    if not goods:
        raise FileNotFoundError(f"no {split}/good images for view {view}")
    out = root / view / split / "defect"
    out.mkdir(parents=True, exist_ok=True)
    made = []
    files_by_session: dict[str, list[str]] = {}
    for i in range(n):
        g = goods[i % len(goods)]
        img = cv2.imread(str(g))
        H, W = img.shape[:2]
        x0, y0, w, h = roi or [0, 0, W, H]
        for _ in range(int(rng.integers(1, 3))):
            cx, cy = int(x0 + rng.uniform(0.2, 0.8) * w), int(y0 + rng.uniform(0.2, 0.8) * h)
            colour = tuple(int(c) for c in rng.integers(0, 256, 3))
            if rng.random() < 0.5:
                pts = np.cumsum(rng.normal(0, 0.06 * min(w, h), (6, 2)), axis=0).astype(np.int32) + [cx, cy]
                cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, colour, int(rng.integers(3, 8)))
            else:
                cv2.circle(img, (cx, cy), int(rng.uniform(0.03, 0.08) * min(w, h)), colour, -1)
        session = g.stem.split("_")[0] + "-synth"
        p = out / f"{session}_{i:03d}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        made.append(p)
        files_by_session.setdefault(session, []).append(str(p.relative_to(root)))
    with (root / view / "manifest.jsonl").open("a") as f:
        for session, files in files_by_session.items():
            f.write(json.dumps({"session": session, "view": view, "split": split, "label": "defect",
                                "t_wall": time.time(), "files": files, "roi": roi, "source": "synthetic",
                                "controls": {}, "brick_id": None, "face": None,
                                "notes": "SYNTHETIC defects drawn on good images (dev pipeline test only)"}) + "\n")
    return made
