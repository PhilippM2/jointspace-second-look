"""Small camera abstraction: OpenCV / RealSense / replay / mock behind one interface.

Every camera returns BGR uint8 frames (OpenCV convention). `ThreadedCamera` keeps
only the latest frame so that a "synchronized set" is simply the newest frame of
each camera taken at the same moment (no stale buffered frames).
"""

from __future__ import annotations

import logging
import platform
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from detection.config import repo_path

log = logging.getLogger(__name__)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


class Camera:
    """Minimal interface: open(), read() -> (ok, frame_bgr), close()."""

    name: str

    def open(self) -> None: ...

    def read(self) -> tuple[bool, np.ndarray | None]:
        raise NotImplementedError

    def close(self) -> None: ...


# ---------------------------------------------------------------------------
# OpenCV (USB webcams, SO-101 wrist cam, RealSense RGB as UVC device)
# ---------------------------------------------------------------------------
class OpenCVCamera(Camera):
    def __init__(self, name: str, cfg: dict[str, Any]):
        self.name = name
        self.cfg = cfg
        self.cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        src = self.cfg.get("source", 0)
        system = platform.system()
        if isinstance(src, int) and system == "Windows":
            self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)  # DSHOW honours exposure props
        elif system == "Linux":
            self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
        else:
            self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"[{self.name}] cannot open OpenCV source {src!r}")

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        for prop, key in ((cv2.CAP_PROP_FRAME_WIDTH, "width"),
                          (cv2.CAP_PROP_FRAME_HEIGHT, "height"),
                          (cv2.CAP_PROP_FPS, "fps")):
            if self.cfg.get(key):
                self.cap.set(prop, self.cfg[key])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        # let auto-exposure settle once, then lock it
        for _ in range(10):
            self.cap.read()
        self._lock_image_settings()

    def _set(self, prop: int, value: float, label: str) -> None:
        ok = self.cap.set(prop, value)
        log.info("[%s] %s=%s -> %s (read back %s)", self.name, label, value,
                 "ok" if ok else "NOT supported", self.cap.get(prop))

    def _lock_image_settings(self) -> None:
        backend = self.cap.getBackendName()
        exp = self.cfg.get("exposure") or {}
        if exp.get("auto") is False:
            # Manual-exposure magic values differ per backend.
            manual = 1 if backend == "V4L2" else 0.25
            self._set(cv2.CAP_PROP_AUTO_EXPOSURE, manual, "auto_exposure(manual)")
            if exp.get("value") is not None:
                self._set(cv2.CAP_PROP_EXPOSURE, exp["value"], "exposure")
        wb = self.cfg.get("white_balance") or {}
        if wb.get("auto") is False:
            self._set(cv2.CAP_PROP_AUTO_WB, 0, "auto_wb")
            if wb.get("temperature") is not None:
                self._set(cv2.CAP_PROP_WB_TEMPERATURE, wb["temperature"], "wb_temperature")
        foc = self.cfg.get("focus") or {}
        if foc.get("auto") is False:
            self._set(cv2.CAP_PROP_AUTOFOCUS, 0, "autofocus")
            if foc.get("value") is not None:
                self._set(cv2.CAP_PROP_FOCUS, foc["value"], "focus")

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self.cap.read()

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


# ---------------------------------------------------------------------------
# RealSense via pyrealsense2 (optional; use when OpenCV can't pick the RGB node)
# ---------------------------------------------------------------------------
class RealSenseCamera(Camera):
    def __init__(self, name: str, cfg: dict[str, Any]):
        self.name = name
        self.cfg = cfg
        self.pipe = None

    def open(self) -> None:
        import pyrealsense2 as rs  # optional dependency

        self.pipe = rs.pipeline()
        rcfg = rs.config()
        if self.cfg.get("source") not in (None, ""):
            rcfg.enable_device(str(self.cfg["source"]))
        rcfg.enable_stream(rs.stream.color, int(self.cfg.get("width", 1280)),
                           int(self.cfg.get("height", 720)), rs.format.bgr8,
                           int(self.cfg.get("fps", 30)))
        profile = self.pipe.start(rcfg)
        for _ in range(15):
            self.pipe.wait_for_frames()
        sensor = profile.get_device().first_color_sensor()
        exp = self.cfg.get("exposure") or {}
        wb = self.cfg.get("white_balance") or {}
        if exp.get("auto") is False:
            sensor.set_option(rs.option.enable_auto_exposure, 0)
            if exp.get("value") is not None and exp["value"] > 0:
                sensor.set_option(rs.option.exposure, float(exp["value"]))
        if wb.get("auto") is False:
            sensor.set_option(rs.option.enable_auto_white_balance, 0)
            if wb.get("temperature") is not None:
                sensor.set_option(rs.option.white_balance, float(wb["temperature"]))

    def read(self) -> tuple[bool, np.ndarray | None]:
        frames = self.pipe.wait_for_frames()
        color = frames.get_color_frame()
        if not color:
            return False, None
        return True, np.asanyarray(color.get_data()).copy()

    def close(self) -> None:
        if self.pipe is not None:
            self.pipe.stop()


# ---------------------------------------------------------------------------
# Replay / mock for development without hardware
# ---------------------------------------------------------------------------
class ReplayCamera(Camera):
    """Loops over images in a folder (sorted by name)."""

    def __init__(self, name: str, cfg: dict[str, Any]):
        self.name = name
        self.folder = repo_path(cfg["source"])
        self.fps = float(cfg.get("fps", 10))
        self.files: list[Path] = []
        self.i = 0

    def open(self) -> None:
        self.files = sorted(p for p in self.folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        if not self.files:
            raise RuntimeError(f"[{self.name}] no images in {self.folder}")

    def read(self) -> tuple[bool, np.ndarray | None]:
        time.sleep(1.0 / self.fps)
        img = cv2.imread(str(self.files[self.i % len(self.files)]))
        self.i += 1
        return img is not None, img


class MockCamera(Camera):
    """Synthetic frames: a 'brick' on a plate, optionally with a defect.

    Set `mock_defect_prob` in the camera config to control how often a defect appears.
    """

    def __init__(self, name: str, cfg: dict[str, Any]):
        self.name = name
        self.w = int(cfg.get("width", 640))
        self.h = int(cfg.get("height", 480))
        self.fps = float(cfg.get("fps", 15))
        self.p_defect = float(cfg.get("mock_defect_prob", 0.0))
        self.rng = np.random.default_rng(abs(hash(name)) % 2**32)

    def read(self) -> tuple[bool, np.ndarray | None]:
        time.sleep(1.0 / self.fps)
        return True, synthetic_brick(self.w, self.h, self.rng, defect=self.rng.random() < self.p_defect)


def synthetic_brick(w: int, h: int, rng: np.random.Generator, defect: bool = False) -> np.ndarray:
    img = np.full((h, w, 3), (200, 200, 205), np.uint8)
    cx, cy = w // 2 + int(rng.integers(-4, 5)), h // 2 + int(rng.integers(-4, 5))
    bw, bh = w // 4, h // 5
    cv2.rectangle(img, (cx - bw, cy - bh), (cx + bw, cy + bh), (40, 60, 210), -1)  # red brick
    for k in range(4):  # studs
        sx = cx - bw + (2 * k + 1) * bw // 4
        cv2.circle(img, (sx, cy - bh // 3), max(3, bh // 4), (50, 75, 225), -1)
    if defect:
        dx = cx + int(rng.integers(-bw // 2, bw // 2))
        dy = cy + int(rng.integers(-bh // 2, bh // 2))
        cv2.circle(img, (dx, dy), max(4, bh // 3), (30, 30, 30), -1)  # dark chip / scratch
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
BACKENDS = {"opencv": OpenCVCamera, "realsense": RealSenseCamera,
            "replay": ReplayCamera, "mock": MockCamera}


def make_camera(name: str, cfg: dict[str, Any], force_backend: str | None = None) -> Camera:
    backend = force_backend or cfg.get("backend", "opencv")
    if backend not in BACKENDS:
        raise ValueError(f"[{name}] unknown backend {backend!r}; choose from {list(BACKENDS)}")
    if backend == "replay" and force_backend:
        cfg = {**cfg, "source": cfg.get("replay_source") or cfg.get("source")}
    return BACKENDS[backend](name, cfg)


class ThreadedCamera:
    """Reads a camera in a background thread and keeps only the newest frame."""

    def __init__(self, cam: Camera):
        self.cam = cam
        self.name = cam.name
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> ThreadedCamera:
        self.cam.open()
        self._thread = threading.Thread(target=self._loop, name=f"cam-{self.name}", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.cam.read()
            if ok and frame is not None:
                with self._lock:
                    self._frame, self._t = frame, time.time()
            else:
                time.sleep(0.01)

    def latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            return (None if self._frame is None else self._frame.copy()), self._t

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self.cam.close()


def open_cameras(cfg: dict[str, Any], names: list[str], force_backend: str | None = None,
                 timeout_s: float = 10.0) -> dict[str, ThreadedCamera]:
    cams: dict[str, ThreadedCamera] = {}
    try:
        for n in names:
            cams[n] = ThreadedCamera(make_camera(n, cfg["cameras"][n], force_backend)).start()
        t0 = time.time()
        while any(c.latest()[0] is None for c in cams.values()):
            if time.time() - t0 > timeout_s:
                missing = [n for n, c in cams.items() if c.latest()[0] is None]
                raise RuntimeError(f"No frames from {missing} after {timeout_s}s")
            time.sleep(0.05)
    except Exception:
        for c in cams.values():
            c.stop()
        raise
    return cams


def grab_set(cams: dict[str, ThreadedCamera]) -> tuple[dict[str, np.ndarray], float]:
    """Newest frame of every camera + time skew (s) between oldest and newest."""
    frames, ts = {}, []
    for n, c in cams.items():
        f, t = c.latest()
        frames[n] = f
        ts.append(t)
    return frames, (max(ts) - min(ts)) if ts else 0.0


def crop_roi(frame: np.ndarray, roi: list[int] | None) -> np.ndarray:
    if not roi:
        return frame
    x, y, w, h = (int(v) for v in roi)
    H, W = frame.shape[:2]
    x, y = max(0, x), max(0, y)
    return frame[y:min(H, y + h), x:min(W, x + w)]
