"""Scene check before each cycle: compare every camera's view with its stored reference.

For each camera, in this order (the first that applies is reported):
  frozen    no new frame arrives, or two frames taken 0.1 s apart are identical although the calibration
            capture showed sensor noise between consecutive frames
  blocked   the frame is near-uniform: its background contrast fell below BLOCKED_FRAC of the reference's
  moved     the whole image shifted: ORB features of the background, RANSAC rotation + translation;
            more than camera_check.max_shift_px, or the background no longer matches at all
  lighting  the brightness or colour of the background patches changed: the median patch change is above
            the tolerance from the calibration capture
  bowl      only the bowl regions changed (camera_check.bowls), the rest of the background is as calibrated
Only background is compared: every view's ROI on that camera (where a brick appears) is masked out, with
a margin, and the bowl regions are left out of the lighting test.

Thresholds come from the calibration capture taken with each reference (`secondlook cameras reref`):
CALIB_FRAMES frames over about a second. Noise there sets the lighting and bowl tolerances (K times the
p95 noise, with a floor) and the frozen test (consecutive frames must differ by FROZEN_FRAC of the smallest
difference seen). A reference without calibration (older ones) gets the camera-moved test only.

References are PNG files, one per view, in camera_check.ref_dir (default models/camref), with a JSON
sidecar saying when and from which source they were taken, and the calibration.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

MIN_REF_FEATURES = 40        # fewer than this in the reference: the check cannot work (textureless background)
MIN_INLIERS = 12             # fewer matches than this although the reference has features: moved
CALIB_FRAMES, CALIB_GAP_S = 12, 0.08
GRID = (8, 6)                # background patches (columns, rows) for the lighting test
LIGHT_K, LIGHT_FLOOR = 4.0, 3.0      # lighting tolerance = max(floor, K x p95 patch noise), grey levels
BOWL_K, BOWL_FLOOR = 4.0, 4.0        # bowl tolerance = max(floor, K x p95 bowl-region noise)
FROZEN_FRAC = 0.25           # consecutive frames differing less than this x the calibrated minimum: frozen
BLOCKED_FRAC = 0.3           # background contrast below this x the reference's: blocked
FROZEN_GAP_S = 0.1

# kind -> (pause message, the command or action that fixes it)
KINDS = {
    "moved": ("Camera moved, re-reference",
              "put the camera back, or `secondlook cameras reref` (dashboard: Controls > Re-reference camera); "
              "if the ROI no longer fits, `secondlook recover --view <view>`"),
    "lighting": ("Lighting changed, check the light",
                 "restore the light; if the new light stays, `secondlook cameras reref`, then "
                 "`secondlook inspect test --view <view>` (re-calibrate with `secondlook recover --view <view>` if it fails)"),
    "blocked": ("Camera blocked, clear the view", "remove what covers the camera, then press Start"),
    "frozen": ("Camera frozen, replug the camera",
               "replug it, check it with `secondlook cameras list`, then press Start"),
    "bowl": ("Bowl moved, put it back", "put the bowl back on its mark; if it stays where it is, re-record "
             "`secondlook waypoints record drop_good` / `drop_bad` and run `secondlook cameras reref`"),
}


@dataclass
class ShiftResult:
    view: str
    shift_px: Optional[float]          # movement of the image centre; None if not measurable
    rotation_deg: Optional[float]
    inliers: int
    ref_features: int
    moved: bool
    measurable: bool
    message: str
    kind: str = "ok"                   # ok | moved | lighting | blocked | frozen | bowl | not_measured
    fix: str = ""                      # what fixes it (command or action)
    stats: Optional[dict] = None       # the numbers the classification used

    @property
    def problem(self) -> bool:
        return self.kind in KINDS

    def to_dict(self) -> dict:
        d = asdict(self)
        d["problem"] = self.problem
        return d


def _rois(roi: Any) -> list:
    """One ROI [x, y, w, h], or a list of them (all views on one camera), or None."""
    if not roi:
        return []
    return [list(r) for r in roi] if isinstance(roi[0], (list, tuple)) else [list(roi)]


def background_mask(h: int, w: int, roi: Any, margin: int) -> np.ndarray:
    """255 where the background is compared; 0 over each ROI (+ margin) and a thin border."""
    m = np.full((h, w), 255, np.uint8)
    b = max(4, margin // 2)
    m[:b, :] = m[-b:, :] = 0
    m[:, :b] = m[:, -b:] = 0
    for x, y, rw, rh in _rois(roi):
        m[max(0, y - margin):min(h, y + rh + margin), max(0, x - margin):min(w, x + rw + margin)] = 0
    return m


def region_mask(h: int, w: int, regions: list) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for x, y, rw, rh in regions or []:
        m[max(0, y):min(h, y + rh), max(0, x):min(w, x + rw)] = 255
    return m


def patch_means(img: np.ndarray, mask: np.ndarray, grid: tuple[int, int] = GRID) -> np.ndarray:
    """Mean BGR of each grid patch that lies mostly (>70%) in the mask: (n, 3); patch order is fixed."""
    h, w = mask.shape
    out = []
    for j in range(grid[1]):
        for i in range(grid[0]):
            ys, ye = j * h // grid[1], (j + 1) * h // grid[1]
            xs, xe = i * w // grid[0], (i + 1) * w // grid[0]
            mk = mask[ys:ye, xs:xe] > 0
            if mk.mean() > 0.7:
                out.append(img[ys:ye, xs:xe][mk].reshape(-1, img.shape[2] if img.ndim == 3 else 1).mean(0))
            else:
                out.append(np.full(img.shape[2] if img.ndim == 3 else 1, np.nan))
    return np.array(out, float)


def _mad(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Mean absolute grey difference inside the mask."""
    d = np.abs(_gray(a).astype(np.float32) - _gray(b).astype(np.float32))
    return float(d[mask > 0].mean()) if (mask > 0).any() else 0.0


def calibrate(frames: list[np.ndarray], mask: np.ndarray, bowl_mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Reference (median frame) and noise statistics from a short capture of the empty scene."""
    stack = np.stack(frames).astype(np.float32)
    ref = np.median(stack, axis=0).astype(np.uint8)
    light_mask = cv2.bitwise_and(mask, cv2.bitwise_not(bowl_mask))
    pref = patch_means(ref, light_mask)
    pd = [np.nanmedian(np.abs(patch_means(f, light_mask) - pref).mean(1)) for f in frames]
    diffs = [_mad(frames[i], frames[i + 1], mask) for i in range(len(frames) - 1)]
    bowl = [_mad(f, ref, bowl_mask) for f in frames] if (bowl_mask > 0).any() else []
    g = _gray(ref)[mask > 0]
    light_p95 = float(np.percentile(pd, 95)) if pd else 0.0
    bowl_p95 = float(np.percentile(bowl, 95)) if bowl else 0.0
    return ref, {
        "frames": len(frames), "ref_contrast": float(g.std()) if g.size else 0.0,
        "light_noise_p95": round(light_p95, 3), "light_tol": round(max(LIGHT_FLOOR, LIGHT_K * light_p95), 3),
        "bowl_noise_p95": round(bowl_p95, 3), "bowl_tol": round(max(BOWL_FLOOR, BOWL_K * bowl_p95), 3),
        "frame_diff_min": round(float(min(diffs)) if diffs else 0.0, 4),
    }


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def measure(ref: np.ndarray, cur: np.ndarray, mask: np.ndarray, view: str, max_shift_px: float) -> ShiftResult:
    if ref.shape[:2] != cur.shape[:2]:
        return ShiftResult(view, None, None, 0, 0, True, True,
                           f"resolution changed ({ref.shape[1]}x{ref.shape[0]} -> {cur.shape[1]}x{cur.shape[0]})",
                           kind="moved", fix=KINDS["moved"][1])
    orb = cv2.ORB_create(nfeatures=800, fastThreshold=10)
    k1, d1 = orb.detectAndCompute(_gray(ref), mask)
    k2, d2 = orb.detectAndCompute(_gray(cur), mask)
    nref = len(k1)
    if nref < MIN_REF_FEATURES or d1 is None:
        return ShiftResult(view, None, None, 0, nref, False, False,
                           f"camera check not measured: reference background has only {nref} features",
                           kind="not_measured")
    if d2 is None or len(k2) < 4:
        return ShiftResult(view, None, None, 0, nref, True, True, "background no longer matches the reference",
                           kind="moved", fix=KINDS["moved"][1])
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < 4:
        return ShiftResult(view, None, None, len(matches), nref, True, True,
                           "background no longer matches the reference", kind="moved", fix=KINDS["moved"][1])
    p1 = np.float32([k1[m.queryIdx].pt for m in matches])
    p2 = np.float32([k2[m.trainIdx].pt for m in matches])
    A, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    n_in = int(inl.sum()) if inl is not None else 0
    if A is None or n_in < MIN_INLIERS:
        return ShiftResult(view, None, None, n_in, nref, True, True,
                           f"background no longer matches the reference ({n_in} matching features)",
                           kind="moved", fix=KINDS["moved"][1])
    h, w = ref.shape[:2]
    c = np.array([w / 2, h / 2, 1.0])
    moved_c = A @ c
    shift = float(np.hypot(moved_c[0] - c[0], moved_c[1] - c[1]))
    rot = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    # rotation moves the corners further than the centre: count the worst corner too
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], float)
    worst = float(max(np.hypot(*(A @ p - p[:2])) for p in corners))
    moved = max(shift, worst) > max_shift_px
    msg = (f"shift {shift:.1f} px, rotation {rot:.2f} deg ({n_in} features)"
           + (f" > {max_shift_px:g} px: camera moved, re-reference" if moved else ""))
    return ShiftResult(view, round(shift, 2), round(rot, 3), n_in, nref, moved, True, msg,
                       kind="moved" if moved else "ok", fix=KINDS["moved"][1] if moved else "")


class CameraCheck:
    """Holds one reference (and its calibration) per checked camera and classifies new frames against it."""

    def __init__(self, views: list, ref_dir: str | Path, max_shift_px: float = 3.0, margin_px: int = 20,
                 persist: bool = True, bowls: Optional[dict] = None, sleep=time.sleep) -> None:
        # views: (name, frame source with .read(), roi or [rois]); bowls: {name: [[x, y, w, h], ...]}
        self.views = views
        self.ref_dir = Path(ref_dir)
        self.max_shift_px, self.margin_px, self.persist = max_shift_px, margin_px, persist
        self.bowls = dict(bowls or {})
        self.sleep = sleep
        self.refs: dict[str, np.ndarray] = {}
        self.calib: dict[str, dict] = {}
        self._mtimes: dict[str, float] = {}
        self.load()

    def path(self, view: str) -> Path:
        return self.ref_dir / f"{view}.png"

    def load(self) -> None:
        """(Re)load references from disk if they changed (a `cameras reref` from another process)."""
        if not self.persist:
            return
        for name, _, _ in self.views:
            p = self.path(name)
            if p.is_file() and self._mtimes.get(name) != p.stat().st_mtime:
                img = cv2.imread(str(p))
                if img is not None:
                    self.refs[name] = img
                    self._mtimes[name] = p.stat().st_mtime
                    try:
                        cal = json.loads(p.with_suffix(".json").read_text()).get("calibration")
                    except (OSError, ValueError):
                        cal = None
                    if cal:
                        self.calib[name] = cal
                    else:
                        self.calib.pop(name, None)

    def missing(self) -> list[str]:
        return [n for n, _, _ in self.views if n not in self.refs]

    def _masks(self, name: str, roi: Any, shape: tuple) -> tuple[np.ndarray, np.ndarray]:
        h, w = shape[:2]
        return background_mask(h, w, roi, self.margin_px), region_mask(h, w, self.bowls.get(name, []))

    def recapture(self, note: str = "") -> dict[str, str]:
        """New reference per camera from a short calibration capture of the empty scene (arm home)."""
        out = {}
        for name, src, roi in self.views:
            frames = []
            for k in range(CALIB_FRAMES):
                frames.append(src.read())
                if k + 1 < CALIB_FRAMES:
                    self.sleep(CALIB_GAP_S)
            mask, bowl = self._masks(name, roi, frames[0].shape)
            img, cal = calibrate(frames, mask, bowl)
            self.refs[name], self.calib[name] = img, cal
            if self.persist:
                self.ref_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(self.path(name)), img)
                self._mtimes[name] = self.path(name).stat().st_mtime
                self.path(name).with_suffix(".json").write_text(json.dumps(
                    {"view": name, "taken": time.strftime("%Y-%m-%d %H:%M:%S"), "roi": roi,
                     "shape": list(img.shape), "note": note, "bowls": self.bowls.get(name, []),
                     "calibration": cal}, indent=2))
                out[name] = str(self.path(name))
            else:
                out[name] = "(in memory)"
        return out

    def _classify(self, name: str, src: Any, roi: Any) -> ShiftResult:
        ref, cal = self.refs[name], self.calib.get(name)
        try:
            cur = src.read()
        except Exception as e:  # noqa: BLE001 - FrameError "no fresh frame" and the like
            return ShiftResult(name, None, None, 0, 0, False, True, f"no frame: {e}", kind="frozen",
                               fix=KINDS["frozen"][1])
        if ref.shape[:2] != cur.shape[:2]:
            return measure(ref, cur, background_mask(*ref.shape[:2], roi, self.margin_px), name, self.max_shift_px)
        mask, bowl = self._masks(name, roi, ref.shape)
        stats: dict = {}
        if cal:
            if cal.get("frame_diff_min", 0) > 0:          # a camera with sensor noise: identical frames = frozen
                self.sleep(FROZEN_GAP_S)
                try:
                    nxt = getattr(src, "read_new", src.read)()
                except Exception as e:  # noqa: BLE001
                    return ShiftResult(name, None, None, 0, 0, False, True, f"no new frame: {e}", kind="frozen",
                                       fix=KINDS["frozen"][1])
                d = _mad(cur, nxt, mask)
                stats["frame_diff"] = round(d, 4)
                if d < FROZEN_FRAC * cal["frame_diff_min"]:
                    return ShiftResult(name, None, None, 0, 0, False, True,
                                       f"two frames {FROZEN_GAP_S:g} s apart differ by {d:.3f} grey levels "
                                       f"(calibrated minimum {cal['frame_diff_min']:.3f})", kind="frozen",
                                       fix=KINDS["frozen"][1], stats=stats)
            g = _gray(cur)[mask > 0]
            contrast = float(g.std()) if g.size else 0.0
            stats["contrast"] = round(contrast, 2)
            if contrast < BLOCKED_FRAC * cal["ref_contrast"]:
                return ShiftResult(name, None, None, 0, 0, False, True,
                                   f"near-uniform frame: background contrast {contrast:.1f} "
                                   f"(reference {cal['ref_contrast']:.1f})", kind="blocked",
                                   fix=KINDS["blocked"][1], stats=stats)
        r = measure(ref, cur, mask, name, self.max_shift_px)
        if r.problem or not r.measurable or not cal:
            if r.measurable and not cal and not r.problem:
                r.message += "; lighting, blocked, frozen and bowl not measured (reference has no calibration: re-reference)"
            r.stats = stats or None
            return r
        light_mask = cv2.bitwise_and(mask, cv2.bitwise_not(bowl))
        dl = float(np.nanmedian(np.abs(patch_means(cur, light_mask) - patch_means(ref, light_mask)).mean(1)))
        stats["light_change"] = round(dl, 3)
        if dl > cal["light_tol"]:
            r.kind, r.fix = "lighting", KINDS["lighting"][1]
            r.message = (f"background brightness/colour changed by {dl:.1f} grey levels "
                         f"(tolerance {cal['light_tol']:.1f} from calibration)")
        elif (bowl > 0).any():
            db = _mad(cur, ref, bowl)
            stats["bowl_change"] = round(db, 3)
            if db > cal["bowl_tol"]:
                r.kind, r.fix = "bowl", KINDS["bowl"][1]
                r.message = (f"bowl regions changed by {db:.1f} grey levels (tolerance {cal['bowl_tol']:.1f}), "
                             "the rest of the background did not")
        r.stats = stats
        return r

    def check(self) -> list[ShiftResult]:
        self.load()
        res = []
        for name, src, roi in self.views:
            if self.refs.get(name) is None:
                res.append(ShiftResult(name, None, None, 0, 0, False, False,
                                       f"camera check not measured: no reference for view {name} "
                                       "(run `secondlook cameras reref`)", kind="not_measured"))
                continue
            res.append(self._classify(name, src, roi))
        return res


def one_per_camera(views: list) -> list[str]:
    """View names to check: the first view of each frame source (side and bottom share one camera)."""
    out, seen = [], set()
    for v in views:
        if v.frame_source not in seen:
            seen.add(v.frame_source)
            out.append(v.name)
    return out


def camera_rois(views: list, name: str) -> list:
    """Every ROI on the camera of view `name` (masked out of the comparison: bricks appear there)."""
    src = next((v.frame_source for v in views if v.name == name), None)
    return [list(v.roi) for v in views if v.frame_source == src and v.roi]


def mock_scene(w: int = 640, h: int = 480, seed: int = 7) -> np.ndarray:
    """A textured synthetic bench (mock runs): blurred noise plus random boxes and lines."""
    rng = np.random.default_rng(seed)
    img = (rng.random((h, w, 3)) * 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    for _ in range(60):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        col = tuple(int(c) for c in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(10, 60)), y + int(rng.integers(10, 60))), col, -1)
        else:
            cv2.line(img, (x, y), (int(rng.integers(0, w)), int(rng.integers(0, h))), col, 2)
    return img


MOCK_BOWLS = [[20, 370, 110, 90], [510, 370, 110, 90]]    # where the mock bench's bowls are


class MockSceneSource:
    """Frame source for the scene check in mock runs: a fixed scene with sensor noise, and faults to inject
    (tests, demos): shift (camera moved), gain/offset (lighting), blocked, frozen, bowl_shift."""

    def __init__(self, seed: int = 7, noise: float = 1.5) -> None:
        self.base = mock_scene(seed=seed)
        for x, y, w, h in MOCK_BOWLS:                       # two bowls: plain discs on the bench
            cv2.ellipse(self.base, (x + w // 2, y + h // 2), (w // 2 - 6, h // 2 - 8), 0, 0, 360, (40, 160, 230), -1)
        self.shift = (0.0, 0.0)
        self.gain, self.offset = 1.0, 0.0
        self.blocked = self.frozen = False
        self.bowl_shift = 0
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        # a few precomputed noise frames, picked at random per read (generating noise per read is slow)
        self._noise = [self.rng.normal(0, noise, self.base.shape).astype(np.float32) for _ in range(8)] if noise else []
        self._last: Optional[np.ndarray] = None

    def read(self) -> np.ndarray:
        if self.frozen and self._last is not None:
            return self._last.copy()
        img = self.base.copy()
        if self.bowl_shift:                                 # one bowl pushed sideways
            x, y, w, h = MOCK_BOWLS[0]
            patch = img[y:y + h, x:x + w].copy()
            img[y:y + h, x:x + w] = cv2.GaussianBlur(self.base[y:y + h, x:x + w], (0, 0), 6)
            dx = int(self.bowl_shift)
            img[y:y + h, x + dx:x + w] = patch[:, :w - dx]
        dx, dy = self.shift
        if dx or dy:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
        f = img.astype(np.float32) * self.gain + self.offset
        if self.blocked:                                    # a hand / cloth over the lens
            f = np.full_like(f, 35.0)
        if self._noise:                                     # never the same noise frame twice in a row
            self._ni = (getattr(self, "_ni", 0) + 1 + int(self.rng.integers(len(self._noise) - 1))) % len(self._noise)
            f += self._noise[self._ni]
        out = np.clip(f, 0, 255).astype(np.uint8)
        self._last = out
        return out

    def close(self) -> None:
        pass
