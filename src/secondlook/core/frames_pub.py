"""Publishes the inspection image of each look as a JPEG "frame" event, off the control thread.

The image is the full camera frame (downscaled to 640 px wide) with the ROI drawn and the
anomaly heatmap blended inside it. Mock looks have no camera image: a plain placeholder with
a MOCK label is drawn instead. A queue of two drops frames rather than ever blocking.
"""
from __future__ import annotations

import logging
import queue
import threading
from typing import Any, Optional

import cv2
import numpy as np

from .events import EventBus

log = logging.getLogger(__name__)


def compose(res: Any, view: str, face: Optional[str]) -> np.ndarray:
    if res.frame is not None:
        img = res.frame.copy()
        if res.roi and res.heatmap is not None:
            x, y, w, h = res.roi
            heat = cv2.applyColorMap((np.clip(res.heatmap, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heat = cv2.resize(heat, (w, h))
            img[y:y + h, x:x + w] = cv2.addWeighted(img[y:y + h, x:x + w], 0.55, heat, 0.45, 0)
        if res.roi:
            x, y, w, h = res.roi
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 157, 91), 2)
    elif res.crop is not None:
        img = res.crop.copy()
    else:                                              # mock: no camera image exists
        img = np.full((330, 640, 3), (38, 31, 26), np.uint8)
        s = res.score if res.score is not None else 0.0
        col = (77, 154, 255) if s >= 0.5 else (255, 157, 91)
        cv2.rectangle(img, (232, 110), (408, 260), col, -1)
        cv2.putText(img, f"MOCK {view} {face or ''} score {s:.2f}" if res.present else f"MOCK {view}: no brick",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 237, 243), 2)
    if img.shape[1] > 640:
        img = cv2.resize(img, (640, int(img.shape[0] * 640 / img.shape[1])))
    return img


class FramePublisher:
    def __init__(self, bus: EventBus, quality: int = 75) -> None:
        self.bus, self.quality = bus, quality
        self.q: queue.Queue = queue.Queue(maxsize=2)
        self.dropped = 0
        self._t = threading.Thread(target=self._loop, name="secondlook-frames", daemon=True)
        self._t.start()

    def submit(self, view: str, brick: int, index: int, face: Optional[str], res: Any) -> None:
        try:
            self.q.put_nowait((view, brick, index, face, res))
        except queue.Full:
            self.dropped += 1

    def _loop(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                return
            view, brick, index, face, res = item
            try:
                ok, buf = cv2.imencode(".jpg", compose(res, view, face), [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                if ok:
                    self.bus.emit("frame", brick, _blob=buf.tobytes(), view=view, index=index, face=face,
                                  score=res.score, present=res.present, mock=res.frame is None and res.crop is None)
            except Exception:  # noqa: BLE001
                log.exception("frame publish failed")

    def close(self) -> None:
        self.q.put(None)
        self._t.join(1.0)
