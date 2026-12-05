"""Operator control channel (spec v2, 12): dashboard -> robot loop requests on localhost.

The robot loop owns a ZeroMQ REP socket on `transport.control`. A thread answers requests
immediately; it only sets flags. The robot loop's main thread executes motions (it is the only
owner of the arm). "stop" sets a shared Event that every motion loop checks each control tick,
so the arm holds its measured pose within one tick of the request arriving.

States: idle -> running -> (finishing ->) idle;  any -> stopped (holding);  idle/stopped -> resetting -> idle
"""
from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import zmq

log = logging.getLogger(__name__)
COMMANDS = ("start", "finish", "stop", "reset", "instruction", "status", "reref", "sort_one", "analyze")


class OperatorStop(RuntimeError):
    """Raised inside motion loops when the operator pressed Stop."""


@dataclass
class Operator:
    """Operator state shared between the control thread and the robot loop."""
    state: str = "idle"
    stop_event: threading.Event = field(default_factory=threading.Event)
    pending: "queue.Queue[tuple[str, dict]]" = field(default_factory=queue.Queue)
    brick: int = 0
    policy_available: bool = False
    mode: Optional[str] = None               # what the loop drives: "real", "sim" or "mock" (reported, never acted on)
    policy_takes_text: bool = False          # the loaded policy reads a task instruction (SmolVLA, Pi0.5; not ACT)
    instruction_why: str = "no policy loaded (pick mode is not policy)"   # why the instruction box is off
    last_change: float = field(default_factory=time.monotonic)
    on_change: Optional[Callable[[str, str], None]] = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def _set(self, new: str, why: str = "") -> None:
        old, self.state = self.state, new
        self.reason = why                            # why the loop is in this state (reported in every reply)
        self.last_change = time.monotonic()
        if self.on_change and old != new:
            try:
                self.on_change(new, why)
            except Exception:  # noqa: BLE001
                log.exception("operator state callback failed")

    def set(self, new: str, why: str = "") -> None:
        with self.lock:
            self._set(new, why)

    def handle(self, cmd: str, args: Optional[dict] = None) -> dict:
        """Validate a request against the current state. Called on the control thread."""
        args = args or {}
        with self.lock:
            s = self.state
            if cmd == "status":
                return self._reply(True, "status")
            if cmd == "stop":
                self.stop_event.set()                  # motion loops see this within one control tick
                if s in ("running", "finishing", "resetting", "instruction"):
                    self._set("stopping", "operator stop")
                    return self._reply(True, "stopping: the arm holds its measured pose")
                return self._reply(True, f"already not moving ({s})")
            if cmd == "start":
                if s in ("idle", "stopped"):
                    self.stop_event.clear()
                    self._set("running", "operator start")
                    return self._reply(True, "auto cycle started")
                return self._reply(False, f"cannot start while {s}")
            if cmd == "sort_one":                      # one full cycle, then idle (the "finishing" state)
                if s in ("idle", "stopped"):
                    self.stop_event.clear()
                    self._set("finishing", "sort one brick")
                    return self._reply(True, "sorting one brick, then stopping")
                return self._reply(False, f"sort one brick only when idle or stopped (now {s})")
            if cmd == "analyze":                       # score what the inspection camera sees; the arm does not move
                if s != "idle":
                    return self._reply(False, f"analyze only while the arm is idle (now {s})")
                view = args.get("view")
                if view is not None and not isinstance(view, str):
                    return self._reply(False, "view must be a view name")
                self._set("analyzing", "analyze now")
                self.pending.put(("analyze", {"view": view}))
                return self._reply(True, "analyzing what the inspection camera sees (the arm does not move)")
            if cmd == "finish":
                if s == "running":
                    self._set("finishing", "finish after this brick")
                    return self._reply(True, "will stop after the current brick")
                return self._reply(False, f"nothing to finish while {s}")
            if cmd == "reset":
                if s in ("idle", "stopped"):
                    self.stop_event.clear()
                    self._set("resetting", "operator reset")
                    self.pending.put(("reset", {}))
                    return self._reply(True, "moving home with the reset procedure")
                return self._reply(False, f"reset only when idle or stopped (now {s})")
            if cmd == "reref":                         # recapture the camera-moved references (no motion)
                if s in ("idle", "stopped"):
                    self.pending.put(("reref", {}))
                    return self._reply(True, "recapturing the camera reference")
                return self._reply(False, f"re-reference only when idle or stopped (now {s})")
            if cmd == "instruction":
                text = str(args.get("text", "")).strip()
                if not self.policy_available:
                    return self._reply(False, "no policy loaded (pick mode is not policy)")
                if not self.policy_takes_text:
                    return self._reply(False, self.instruction_why)
                if not text:
                    return self._reply(False, "empty instruction")
                if s in ("idle", "stopped"):
                    self.stop_event.clear()
                    self._set("instruction", f"policy: {text}")
                    self.pending.put(("instruction", {"text": text}))
                    return self._reply(True, f"running policy instruction: {text}")
                return self._reply(False, f"instruction only when idle or stopped (now {s})")
            return self._reply(False, f"unknown command {cmd!r}; valid: {', '.join(COMMANDS)}")

    def _reply(self, ok: bool, message: str) -> dict:
        return {"ok": ok, "message": message, "state": self.state, "reason": getattr(self, "reason", ""),
                "brick": self.brick, "pid": os.getpid(),
                "mode": self.mode, "t": time.time(),
                "instruction": {"enabled": self.policy_available and self.policy_takes_text,
                                "why": "" if self.policy_available and self.policy_takes_text else self.instruction_why}}

    def check_stop(self) -> None:
        if self.stop_event.is_set():
            raise OperatorStop("operator stop")


class ControlServer:
    def __init__(self, address: str, operator: Operator) -> None:
        self.ctx = zmq.Context.instance()
        self.sock = self.ctx.socket(zmq.REP)
        self.sock.setsockopt(zmq.LINGER, 0)
        self.sock.bind(address)
        self.address, self.op = address, operator
        self._stop = False
        self.t = threading.Thread(target=self._loop, name="secondlook-control", daemon=True)
        self.t.start()

    def _loop(self) -> None:
        while not self._stop:
            if not self.sock.poll(50):
                continue
            try:
                req = json.loads(self.sock.recv())
                rep = self.op.handle(str(req.get("cmd")), req.get("args") or {})
            except Exception as e:  # noqa: BLE001
                rep = {"ok": False, "message": f"bad request: {e}"}
            self.sock.send(json.dumps(rep).encode())

    def close(self) -> None:
        self._stop = True
        self.t.join(1.0)
        self.sock.close(0)


def request(address: str, cmd: str, args: Optional[dict] = None, timeout_s: float = 5.0) -> Optional[dict]:
    """Send one request; None when the robot loop does not answer within timeout_s."""
    ctx = zmq.Context.instance()
    s = ctx.socket(zmq.REQ)
    s.setsockopt(zmq.LINGER, 0)
    s.connect(address)
    try:
        s.send(json.dumps({"cmd": cmd, "args": args or {}}).encode())
        if not s.poll(int(timeout_s * 1000)):
            return None
        return json.loads(s.recv())
    finally:
        s.close(0)
