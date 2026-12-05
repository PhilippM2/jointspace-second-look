"""Burst capture into data/<view>/<split>/<label>/.

Splits are separate capture sessions, never a random split of one session:
burst frames are near-duplicates and would leak between train and test. Every
session is recorded in data/<view>/manifest.jsonl, and a session ID can only
ever belong to one split.

Full frames are saved; the ROI is applied when a dataset is built, so a
re-picked ROI does not invalidate captured data. The ROI in force at capture
time is recorded in the manifest.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2

SPLITS = ("train", "val", "test")
LABELS = ("good", "defect", "empty")


@dataclass
class Session:
    session: str
    view: str
    split: str
    label: str
    t_wall: float
    files: list[str] = field(default_factory=list)
    roi: Optional[list[int]] = None
    source: str = ""
    controls: dict = field(default_factory=dict)
    brick_id: Optional[str] = None
    face: Optional[str] = None
    notes: Optional[str] = None
    poses: list[str] = field(default_factory=list)      # wrist wiggle pose per file, when captured with --arm


def manifest_path(data_root: Path, view: str) -> Path:
    return Path(data_root) / view / "manifest.jsonl"


def read_manifest(data_root: Path, view: str) -> list[dict]:
    p = manifest_path(data_root, view)
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def check_session(data_root: Path, view: str, session: str, split: str) -> None:
    for s in read_manifest(data_root, view):
        if s["session"] == session and s["split"] != split:
            raise ValueError(f"session {session!r} already holds {s['split']} images for view {view!r}; "
                             "a session may only belong to one split (burst frames would leak)")


def capture(read: Callable[[], "cv2.Mat"], data_root: str | Path, view: str, split: str, label: str,
            n: int = 30, interval_s: float = 0.2, session: Optional[str] = None,
            brick_id: Optional[str] = None, face: Optional[str] = None, roi: Optional[list[int]] = None,
            source: str = "", controls: Optional[dict] = None, notes: Optional[str] = None,
            on_frame: Optional[Callable[[int, Path], None]] = None,
            pose_for: Optional[Callable[[int], Optional[str]]] = None,
            wait: Optional[Callable[[float, int], None]] = None) -> Session:
    """pose_for(i) may move the arm before frame i and return a pose tag (e.g. "w+8") for its name.
    wait(seconds, next_index) replaces the sleep between frames (the CLI counts down: "turn the brick now")."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}, got {label!r}")
    root = Path(data_root)
    session = session or time.strftime("s%Y%m%d-%H%M%S")
    check_session(root, view, session, split)
    out = root / view / split / label
    out.mkdir(parents=True, exist_ok=True)
    tag = "".join(f"_{x}" for x in (brick_id, face) if x)
    sess = Session(session, view, split, label, time.time(), roi=roi, source=source,
                   controls=dict(controls or {}), brick_id=brick_id, face=face, notes=notes)
    existing = len(list(out.glob(f"{session}_*")))
    for i in range(n):
        pose = pose_for(i) if pose_for else None
        t = time.monotonic()
        frame = read()
        p = out / f"{session}_{existing + i:03d}{tag}{'_pose-' + pose if pose else ''}.jpg"
        if not cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"could not write {p}")
        sess.files.append(str(p.relative_to(root)))
        if pose:
            sess.poses.append(pose)
        if on_frame:
            on_frame(i, p)
        rest = interval_s - (time.monotonic() - t)
        if rest > 0 and i < n - 1:
            (wait or (lambda s, k: time.sleep(s)))(rest, i + 1)
    mp = manifest_path(root, view)
    with mp.open("a") as f:
        f.write(json.dumps(asdict(sess)) + "\n")
    return sess


TURN_COUNTDOWN_S = 1.0            # --interval at or above this: the CLI counts down while the brick is turned


def countdown(seconds: float, next_index: int, total: int, out: Callable[[str], None],
              sleep: Callable[[float], None] = time.sleep, tick: float = 0.5) -> None:
    """Between frames: "turn the brick now" with the seconds left, then "hold still" just before the frame."""
    left = seconds
    while left > 1e-6:
        out(f"\r  >> TURN THE BRICK NOW: frame {next_index + 1}/{total} in {left:3.1f} s   ")
        d = min(tick, left)
        sleep(d)
        left -= d
    out(f"\r  >> hold still: frame {next_index + 1}/{total}               ")


def summary(data_root: str | Path, view: str) -> dict[str, dict[str, int]]:
    root = Path(data_root) / view
    out: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        for label in LABELS:
            d = root / split / label
            n = len(list(d.glob("*.jpg"))) if d.is_dir() else 0
            if n:
                out.setdefault(split, {})[label] = n
    return out
