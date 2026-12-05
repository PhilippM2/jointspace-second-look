"""Frame sources: one interface, several implementations.

- V4L2Source      a device opened by us (OpenCV V4L2 backend; decodes MJPEG itself)
- RuntimeSource   a frame from the policy runtime's camera object (never opens a device)
- HttpSnapshotSource  the simulator's camera endpoint (/cameras/<name>/frame.jpg) or any JPEG URL
- FolderSource    a folder of images (tests, replay, offline scoring)

All return BGR uint8 frames.
"""
from __future__ import annotations

import logging
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

import cv2
import numpy as np

from . import camctl

log = logging.getLogger(__name__)
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")


class FrameSource(Protocol):
    name: str

    def read(self) -> np.ndarray: ...
    def close(self) -> None: ...


class FrameError(RuntimeError):
    pass


def crop(frame: np.ndarray, roi: Optional[list[int]]) -> np.ndarray:
    if not roi:
        return frame
    x, y, w, h = roi
    H, W = frame.shape[:2]
    if x + w > W or y + h > H:
        raise FrameError(f"ROI {roi} lies outside the {W}x{H} frame; re-pick it with `secondlook cameras roi`")
    return frame[y:y + h, x:x + w]


class V4L2Source:
    """Opens a V4L2 device in a background grabber thread so read() returns the newest frame."""

    def __init__(self, device: str, width: int = 640, height: int = 480, fps: int = 30,
                 pixel_format: str = "yuyv", controls: Optional[dict[str, int]] = None,
                 name: str = "camera", strict: bool = False) -> None:
        self.name, self.device = name, device
        self.cap = cv2.VideoCapture(device if not device.isdigit() else int(device), cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise FrameError(f"cannot open {device} (busy? another process holds it; see TROUBLESHOOTING 'camera busy')")
        fourcc = "YUYV" if pixel_format == "yuyv" else "MJPG"
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, frame = self.cap.read()
        if not ok:
            self.cap.release()
            raise FrameError(f"{device}: opened but no frame arrived")
        self.size = (frame.shape[1], frame.shape[0])
        if self.size != (width, height):
            if strict:
                self.cap.release()
                raise FrameError(f"{device}: configured {width}x{height}, camera delivers {self.size[0]}x{self.size[1]} "
                                 "(the ROI is in pixels; fix cameras.*.width/height or the camera mode)")
            log.warning("%s: asked for %dx%d, camera gives %dx%d", device, width, height, *self.size)
        self.control_mismatch: dict[str, Any] = {}
        if controls:
            # Controls reset when a camera is unplugged, and some reset on stream start: apply after the first frame.
            try:
                self.control_mismatch = camctl.apply(device, controls)
                if self.control_mismatch:
                    log.warning("%s: controls not applied as stored: %s", device, self.control_mismatch)
            except camctl.V4L2Error as e:
                log.warning("%s: could not apply locked controls: %s", device, e)
                self.control_mismatch = {"error": str(e)}
        from ..core.looptiming import REC
        self._stats = REC.camera(name, float(fps))
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = frame
        self._t = time.monotonic()
        self._seq = 0
        self._stop = False
        self._thread = threading.Thread(target=self._grab, name=f"grab-{name}", daemon=True)
        self._thread.start()

    def _grab(self) -> None:
        fails = 0
        while not self._stop:
            ok, frame = self.cap.read()
            if not ok:
                fails += 1
                time.sleep(0.01)
                continue
            fails = 0
            t = time.monotonic()
            self._stats.received_at(t)
            with self._lock:
                self._frame, self._t, self._seq = frame, t, self._seq + 1

    def read(self, max_age_s: float = 1.0) -> np.ndarray:
        with self._lock:
            frame, t = self._frame, self._t
        if frame is None or time.monotonic() - t > max_age_s:
            raise FrameError(f"{self.device}: no fresh frame for {time.monotonic() - t:.1f}s")
        self._stats.used(time.monotonic() - t)
        return frame.copy()

    def read_new(self, timeout: float = 2.0) -> np.ndarray:
        """Wait for a frame captured after this call (avoids a stale buffered frame after a move)."""
        with self._lock:
            seq0 = self._seq
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._lock:
                if self._seq > seq0 + 1 and self._frame is not None:   # +1: skip one frame exposed during the call
                    self._stats.used(time.monotonic() - self._t)
                    return self._frame.copy()
            time.sleep(0.003)
        raise FrameError(f"{self.device}: no new frame within {timeout}s")

    def close(self) -> None:
        self._stop = True
        self._thread.join(1.0)
        self.cap.release()


class RuntimeSource:
    """Frames from a camera the policy runtime already holds (physicalai Camera with read_latest())."""

    def __init__(self, getter: Callable[[], Any], name: str = "runtime") -> None:
        self.getter, self.name = getter, name

    def read(self) -> np.ndarray:
        f = self.getter()
        ts = getattr(f, "timestamp", None)                    # physicalai Frame: time.monotonic() at acquisition
        if isinstance(ts, (int, float)):
            from ..core.looptiming import REC
            REC.camera(self.name).used(time.monotonic() - float(ts))
        data = getattr(f, "data", f)
        arr = np.asarray(data)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)       # physicalai frames are RGB
        return arr

    read_new = read

    def close(self) -> None:
        pass


class HttpSnapshotSource:
    """JPEG snapshots over HTTP, e.g. the MuJoCo sim's /cameras/<name>/frame.jpg."""

    def __init__(self, url: str, name: str = "http", timeout: float = 2.0) -> None:
        if url.endswith("/mjpeg"):
            url = url[: -len("mjpeg")] + "frame.jpg"
        self.url, self.name, self.timeout = url, name, timeout

    def read(self, retry_s: float = 2.0) -> np.ndarray:
        t0 = time.monotonic()
        end = t0 + retry_s
        while True:
            try:
                with urllib.request.urlopen(self.url, timeout=self.timeout) as r:
                    buf = np.frombuffer(r.read(), np.uint8)
                break
            except urllib.error.HTTPError as e:     # the sim answers 503 "no frame rendered yet" for a moment
                if e.code != 503 or time.monotonic() > end:
                    raise FrameError(f"{self.url}: {e}") from e
                time.sleep(0.1)
            except OSError as e:
                raise FrameError(f"{self.url}: {e}") from e
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise FrameError(f"{self.url}: response is not an image")
        from ..core.looptiming import REC
        REC.camera(self.name).used(time.monotonic() - t0)      # rendered on request: age = request time
        return img

    read_new = read

    def close(self) -> None:
        pass


class FolderSource:
    def __init__(self, folder: str | Path, name: str = "folder", loop: bool = True) -> None:
        self.folder = Path(folder)
        self.files = sorted(p for p in self.folder.rglob("*") if p.suffix.lower() in IMAGE_EXT)
        if not self.files:
            raise FrameError(f"no images in {self.folder}")
        self.name, self.loop, self.i = name, loop, 0
        self.last_path: Optional[Path] = None

    def read(self) -> np.ndarray:
        if self.i >= len(self.files):
            if not self.loop:
                raise FrameError(f"{self.folder}: no more images")
            self.i = 0
        p = self.files[self.i]
        self.i += 1
        img = cv2.imread(str(p))
        if img is None:
            raise FrameError(f"cannot read {p}")
        self.last_path = p
        return img

    read_new = read

    def close(self) -> None:
        pass


def resolve_source(spec: str, cfg: Any, pick_mode: str = "scripted", view: Optional[str] = None) -> str:
    """The source a view actually uses, chosen from the pick mode (camera:<n> and runtime:<n> mean the same).

    policy pick, <n> in pick.policy_cameras  -> runtime:<n>  (the policy runtime holds that camera)
    otherwise, <n> in cameras                -> camera:<n>   (the loop opens it; scripted pick, tools, held views)
    mjpeg:, folder:, device:, mock are used as written."""
    kind, _, target = spec.partition(":")
    if kind not in ("camera", "runtime"):
        return spec
    pol = list(getattr(getattr(cfg, "pick", None), "policy_cameras", []) or [])
    who = f"views[{view}]" if view else spec
    if pick_mode == "policy" and target in pol:
        return f"runtime:{target}"
    if target in cfg.cameras:
        return f"camera:{target}"
    if pick_mode == "policy":
        raise FrameError(f"{who}: camera {target!r} is neither a policy camera (pick.policy_cameras: {pol}) nor in "
                         f"cameras: ({', '.join(cfg.cameras) or 'none'}); add cameras.{target} with its "
                         "/dev/v4l/by-id path")
    raise FrameError(f"{who}: camera {target!r} has no working source in {pick_mode} pick mode: no policy runtime "
                     f"runs, so the loop opens it itself; add cameras.{target} (its /dev/v4l/by-id path) to cell.yaml "
                     f"(have: {', '.join(cfg.cameras) or 'none'})")


def open_source(spec: str, cfg: Any, runtime_cameras: Optional[dict[str, Any]] = None,
                name: Optional[str] = None, pick_mode: str = "scripted") -> FrameSource:
    """Build a FrameSource from a view's frame_source string.

    camera:<name>  -> cameras.<name> in cell.yaml, opened by us with its locked controls
    device:<path>  -> a device opened by us with default settings (tools only)
    runtime:<cam>  -> the policy runtime's camera object (runtime_cameras must be given)
    mjpeg:<url>    -> HTTP JPEG snapshots
    folder:<dir>   -> images on disk
    """
    spec = resolve_source(spec, cfg, pick_mode, name)
    kind, _, target = spec.partition(":")
    if kind == "camera":
        cam = cfg.cameras[target]
        return V4L2Source(cam.device, cam.width, cam.height, cam.fps, cam.pixel_format, cam.controls,
                          name=target, strict=True)          # named by camera: loop timing is per camera
    if kind == "device":
        return V4L2Source(target, name=name or target)
    if kind == "runtime":
        if not runtime_cameras or target not in runtime_cameras:
            raise FrameError(f"frame_source {spec!r}: the policy runtime has no camera {target!r} "
                             f"(it has: {', '.join(runtime_cameras or {}) or 'no runtime running'}). "
                             "For tools, pass --source camera:<name> or device:/dev/v4l/by-id/...")
        cam = runtime_cameras[target]
        return RuntimeSource(cam.read_latest, name=target)
    if kind == "mjpeg":
        m = re.search(r"/cameras/([^/]+)/", target)
        return HttpSnapshotSource(target, name=m.group(1) if m else (name or "http"))
    if kind == "folder":
        return FolderSource(target, name=name or "folder")
    raise FrameError(f"unknown frame source {spec!r}")
