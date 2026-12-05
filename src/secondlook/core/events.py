"""Events published by the robot loop.

Every event carries the run ID, the brick number, monotonic and wall-clock time.
The robot loop hands events to an EventBus, which fans them out to sinks (the
SQLite writer queue, the ZeroMQ publisher). No sink may block the caller.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

log = logging.getLogger(__name__)

EVENT_TYPES = (
    "run_started", "stage_started", "stage_finished", "look", "verdict", "brick_finished",
    "telemetry", "frame", "alert", "run_finished", "camera_check", "loop_timing", "ladder_pass", "analysis", "loop_health",
    "energy_baseline", "startup",
)


@dataclass
class Event:
    type: str
    run_id: str
    brick: Optional[int]
    t_mono: float
    t_wall: float
    data: dict[str, Any] = field(default_factory=dict)
    blob: Optional[bytes] = None          # JPEG bytes for "frame" events; never JSON-encoded

    def header(self) -> dict[str, Any]:
        return {"type": self.type, "run_id": self.run_id, "brick": self.brick,
                "t_mono": self.t_mono, "t_wall": self.t_wall, "data": self.data}

    def to_json(self) -> str:
        return json.dumps(self.header(), default=_json_default, separators=(",", ":"))

    @staticmethod
    def from_header(h: dict[str, Any], blob: Optional[bytes] = None) -> "Event":
        return Event(h["type"], h["run_id"], h.get("brick"), h["t_mono"], h["t_wall"], h.get("data") or {}, blob)


def _json_default(o: Any) -> Any:
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    return str(o)


class Sink(Protocol):
    def put(self, event: Event) -> None: ...


class EventBus:
    """Creates events with consistent timestamps and passes them to every sink.

    A sink that raises is logged once and skipped; the control loop never sees it.
    """

    def __init__(self, run_id: str, sinks: Optional[list[Sink]] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.run_id = run_id
        self.sinks: list[Sink] = list(sinks or [])
        self.clock = clock
        self._broken: set[int] = set()
        self._lock = threading.Lock()

    def emit(self, type_: str, brick: Optional[int] = None, /, *, _blob: Optional[bytes] = None,
             **data: Any) -> Event:
        """Publish one event. `data` may contain any key (including "brick")."""
        if type_ not in EVENT_TYPES:
            raise ValueError(f"unknown event type {type_!r}")
        ev = Event(type_, self.run_id, brick, self.clock(), time.time(), data, _blob)
        with self._lock:
            for s in self.sinks:
                try:
                    s.put(ev)
                except Exception:  # noqa: BLE001 - a sink must never stop the robot
                    if id(s) not in self._broken:
                        self._broken.add(id(s))
                        log.exception("event sink %r failed; further errors suppressed", s)
        return ev


class ListSink:
    """Keeps events in memory (tests, report building)."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def put(self, event: Event) -> None:
        self.events.append(event)

    def of(self, type_: str) -> list[Event]:
        return [e for e in self.events if e.type == type_]
