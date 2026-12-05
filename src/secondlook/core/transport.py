"""ZeroMQ PUB/SUB between the robot loop and the dashboard.

The publisher uses a small send high-water mark and non-blocking sends: when a
subscriber is slow or absent, messages are dropped, never queued without bound
and never waited on. Messages are multipart: [topic, json header, optional blob].
"""
from __future__ import annotations

import json
import logging
from typing import Iterator, Optional

import zmq

from .events import Event

log = logging.getLogger(__name__)


class ZmqPublisher:
    def __init__(self, address: str, hwm: int = 50) -> None:
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.PUB)
        self.sock.setsockopt(zmq.SNDHWM, hwm)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.bind(address)
        self.address = address
        self.dropped = 0
        self.sent = 0

    def put(self, event: Event) -> None:
        parts = [event.type.encode(), event.to_json().encode()]
        if event.blob is not None:
            parts.append(event.blob)
        try:
            self.sock.send_multipart(parts, flags=zmq.NOBLOCK, copy=False)
            self.sent += 1
        except zmq.Again:
            self.dropped += 1

    def close(self) -> None:
        self.sock.close(0)


class ZmqSubscriber:
    def __init__(self, address: str, topics: Optional[list[str]] = None, hwm: int = 200) -> None:
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.RCVHWM, hwm)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.connect(address)
        for t in topics or [""]:
            self.sock.setsockopt(zmq.SUBSCRIBE, t.encode())

    def recv(self, timeout_ms: int = 100) -> Optional[Event]:
        if not self.sock.poll(timeout_ms):
            return None
        parts = self.sock.recv_multipart()
        header = json.loads(parts[1])
        return Event.from_header(header, parts[2] if len(parts) > 2 else None)

    def __iter__(self) -> Iterator[Event]:
        while True:
            ev = self.recv(1000)
            if ev is not None:
                yield ev

    def close(self) -> None:
        self.sock.close(0)
