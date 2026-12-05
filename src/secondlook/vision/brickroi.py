"""Brick-only inspection (`roi_mode: brick`): find the brick inside the view's ROI, mask the background and crop
a square around the brick.

One function, `brick_crop`, is the only place this happens. Every path calls it the same way:
  capture      stores full frames (no crop), so the crop is always derived from them later
  training     dataset.build writes brick crops (crops/) and keeps the fixed crops for presence (crops_fixed/)
  calibration, test, quantize, bench   read crops/ (brick crops)
  run          OpenVINOInspector crops the ROI, checks presence on it, then scores brick_crop() of it
The backdrop is the median of the train/empty ROI crops (the view with no brick), stored as backdrop.png next to
the crops and copied into the model directory, so training and run compare against the same picture. With no
empty frames captured, the backdrop colour is taken from the ROI border instead (weaker: the gripper is in it).

Foreground = colour distance (Lab) to the backdrop above a threshold: Otsu on the distance image, never below
MIN_DELTA. Opening and closing clean it; the largest component is the brick. No component of at least
MIN_AREA_FRAC of the ROI: "not found", and the fixed crop is used unchanged (found=False is reported).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

MIN_DELTA = 18.0          # Lab distance below which a pixel is always background
MIN_AREA_FRAC = 0.01      # smallest brick, as a share of the ROI area
PAD_FRAC = 0.15           # margin around the brick box, as a share of its longer side
FILL = (128, 128, 128)    # what masked background becomes (neutral grey: no texture for the model)
MASK_GROW_PX = 3          # the mask is grown a little so the brick's edge stays in


@dataclass
class BrickCrop:
    crop: np.ndarray                      # what the model sees
    found: bool
    box: Optional[list[int]] = None       # [x, y, w, h] of the square crop inside the ROI crop
    mask_frac: float = 0.0                # foreground share of the ROI


def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)


def foreground(roi_crop: np.ndarray, backdrop: Optional[np.ndarray]) -> np.ndarray:
    """uint8 mask (255 = differs from the backdrop) of the ROI crop."""
    lab = _lab(cv2.GaussianBlur(roi_crop, (5, 5), 0))
    if backdrop is not None:
        b = backdrop if backdrop.shape == roi_crop.shape else cv2.resize(backdrop, roi_crop.shape[1::-1])
        ref = _lab(cv2.GaussianBlur(b, (5, 5), 0))
        dist = np.linalg.norm(lab - ref, axis=2)
    else:                                              # no empty frames: the ROI border's median colour
        border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
        dist = np.linalg.norm(lab - np.median(border, axis=0), axis=2)
    d8 = np.clip(dist * 2.0, 0, 255).astype(np.uint8)  # 0.5 Lab units per grey level, saturates at 127.5
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(otsu / 2.0, MIN_DELTA)
    m = (dist > thr).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)


def brick_crop(roi_crop: np.ndarray, backdrop: Optional[np.ndarray] = None) -> BrickCrop:
    """The brick-only crop of a ROI crop; the ROI crop itself when no brick is found."""
    H, W = roi_crop.shape[:2]
    m = foreground(roi_crop, backdrop)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return BrickCrop(roi_crop, False)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[i, cv2.CC_STAT_AREA])
    if area < MIN_AREA_FRAC * H * W:
        return BrickCrop(roi_crop, False, mask_frac=area / (H * W))
    x, y, w, h = (int(stats[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH,
                                             cv2.CC_STAT_HEIGHT))
    keep = (lab == i).astype(np.uint8) * 255
    keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MASK_GROW_PX + 1,) * 2))
    masked = roi_crop.copy()
    masked[keep == 0] = FILL
    side = int(round(max(w, h) * (1 + 2 * PAD_FRAC)))
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    out = np.full((side, side, 3), FILL, np.uint8)     # square; parts outside the ROI stay grey
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, W), min(y0 + side, H)
    out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = masked[sy0:sy1, sx0:sx1]
    return BrickCrop(out, True, [x0, y0, side, side], area / (H * W))


def backdrop_of(empty_crops: list[np.ndarray]) -> Optional[np.ndarray]:
    """Median of the empty-view ROI crops (all the same size), or None."""
    if not empty_crops:
        return None
    h, w = empty_crops[0].shape[:2]
    return np.median(np.stack([cv2.resize(c, (w, h)) for c in empty_crops]), axis=0).astype(np.uint8)
