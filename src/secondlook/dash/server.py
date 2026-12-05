"""`secondlook dash`: the dashboard server (FastAPI). Never opens the serial port or a camera.

- subscribes to the robot loop's events (ZeroMQ SUB) and keeps a live state
- pushes state changes to browsers over a WebSocket; serves frames as JPEG/MJPEG
- forwards operator requests to the robot loop's control channel (localhost REQ/REP)
- reads the database only for benchmark rows and the media of stored looks
If this process dies, the robot loop keeps running (it never waits for a subscriber).
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import signal
import sqlite3
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..core import control
from ..core.config import FACES, CellConfig
from ..core.events import Event
from ..eval.stats import timing, wilson

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
WEB = Path(__file__).parent / "web_dist"              # built website (web/, `npm run build`), committed
WEB_PAGES = {"command", "inspector", "flow", "twin", "processors", "alerts", "analytics", "training", "history"}


class DashState:
    """Everything the page shows, rebuilt from events. Thread-safe snapshot()."""

    def __init__(self, cfg: CellConfig, twin: Any = None) -> None:
        self.cfg, self.twin = cfg, twin
        self.lock = threading.Lock()
        self.sampler: Any = None              # DeviceSampler (live device activity), set by make_app
        self.devices: dict = {}
        self.reset_run()
        self.frames: dict[str, bytes] = {}
        self.frame_meta: dict[str, dict] = {}
        self.robot_pid: Optional[int] = None
        self.last_event_wall = 0.0
        self.energy_why = energy_status()       # why energy is not measured before any run says so

    def reset_run(self) -> None:
        self.run: dict[str, Any] = {}
        self.badge = "LIVE"
        self.operator = {"state": "unknown", "message": ""}
        self.bricks: deque = deque(maxlen=200)
        self.current: dict[str, Any] = {"brick": None, "stage": None, "stages": [], "looks": [], "verdict": None}
        self.twin_frame: Optional[dict] = None
        self.scores: list[dict] = []
        self.alerts: deque = deque(maxlen=200)
        self.loop_health: Optional[dict] = None
        self.analysis: Optional[dict] = None
        self.ladder_passes: list[dict] = []

    # ------------------------------------------------------------------ event intake
    def _adopt_run(self, ev: Event, replay: bool) -> None:
        """An event from a run we missed the start of (dashboard started later): load it from the DB."""
        self.reset_run()
        row = None
        try:
            con = sqlite3.connect(self.cfg.logging.db, timeout=2)
            con.row_factory = sqlite3.Row
            row = con.execute("SELECT * FROM runs WHERE run_id=?", (ev.run_id,)).fetchone()
        except sqlite3.Error:
            pass
        cfgsnap = json.loads(row["config_json"]) if row and row["config_json"] else {}
        self.run = {"run_id": ev.run_id, "source": row["source"] if row else None,
                    "arm": row["arm_mode"] if row else None, "pick": row["pick_mode"] if row else None,
                    "started": row["started_wall"] if row else ev.t_wall,
                    "models": json.loads(row["models_json"]) if row and row["models_json"] else None,
                    "decision": cfgsnap.get("decision", {}), "adopted": True}
        # faces per view: the run's own config, else this dashboard's config (the same file on the station)
        vs = cfgsnap.get("views") or [dataclasses.asdict(v) for v in self.cfg.views]
        on = [v for v in vs if v.get("enabled", True)]
        self.run["view_faces"] = {v["name"]: v.get("faces", []) for v in on}
        self.run["view_sources"] = {v["name"]: v.get("frame_source") for v in on}
        if row is not None and "energy_note" in row.keys() and (row["energy_note"] or row["energy_baseline_w"]):
            self.run["energy"] = {"baseline_w": row["energy_baseline_w"], "why": row["energy_note"] or "",
                                  "measured": row["energy_baseline_w"] is not None}
        if self.sampler is not None and not replay:
            self.sampler.set_devices({(m or {}).get("device") for m in (self.run.get("models") or {}).values()})
        seen = [f for f in FACES if not f.startswith("jaw") and any(f in v.get("faces", []) for v in on)]
        self.run["faces_visible"] = f"{len(seen)} of {len(FACES)} faces ({', '.join(seen)})"
        src = self.run["source"]
        self.badge = (("REPLAY · MOCK DATA" if src == "mock" else "REPLAY") if replay else
                      ("MOCK DATA" if src == "mock" else "LIVE" if src else "UNKNOWN SOURCE"))

    def apply(self, ev: Event) -> Optional[dict]:
        """Update the state; return a small message for the browsers (or None)."""
        d = ev.data
        replay = bool(d.get("_replay"))
        with self.lock:
            self.last_event_wall = time.time()
            if ev.type != "run_started" and ev.run_id != self.run.get("run_id"):
                self._adopt_run(ev, replay)
                adopted = {"type": "run", "state": self.snapshot_unlocked()}
            else:
                adopted = None
            msg = self._apply(ev, d, replay)
        return msg if adopted is None else {"type": "multi", "messages": [adopted] + ([msg] if msg else [])}

    def _apply(self, ev: Event, d: dict, replay: bool) -> Optional[dict]:
        if ev.type == "run_started":
            self.reset_run()
            self.run = {"run_id": ev.run_id, "source": d.get("source"), "arm": d.get("arm_mode"),
                        "pick": d.get("pick_mode"), "inspect": d.get("inspect_mode"), "models": d.get("models"),
                        "views": d.get("views"), "started": ev.t_wall, "interactive": d.get("interactive"),
                        "decision": (d.get("config") or {}).get("decision", {}),
                        "faces_visible": d.get("faces_visible"), "level": d.get("level"),
                        "control_hz": d.get("control_hz"), "control_hz_source": d.get("control_hz_source"),
                        "bins": ((d.get("config") or {}).get("bins")),
                        "station": ((d.get("config") or {}).get("station")),
                        "flow": ((d.get("config") or {}).get("flow")),
                        "view_faces": {v["name"]: v.get("faces", []) for v in (d.get("config") or {}).get("views", [])
                                       if v.get("enabled", True) and v.get("name") in (d.get("views") or [])},
                        "view_sources": {v["name"]: v.get("frame_source") for v in (d.get("config") or {}).get("views", [])
                                         if v.get("enabled", True)}}
            self.robot_pid = d.get("pid") if not replay else self.robot_pid
            if self.sampler is not None and not replay:
                self.sampler.set_robot_pid(self.robot_pid)
            self.badge = ("REPLAY · MOCK DATA" if d.get("source") == "mock" else "REPLAY") if replay else \
                ("MOCK DATA" if d.get("source") == "mock" else "LIVE")
            if self.sampler is not None and not replay:
                self.sampler.set_devices({(m or {}).get("device") for m in (d.get("models") or {}).values()})
            return {"type": "run", "state": self.snapshot_unlocked()}
        if ev.type == "alert":
            if d.get("kind") == "operator":
                self.operator = {"state": d.get("state"), "message": d.get("message", "")}
                return {"type": "operator", "operator": self.operator}
            a = {"level": d.get("level"), "message": d.get("message"), "t": ev.t_wall, "kind": d.get("kind"),
                 "brick": ev.brick, "id": f"{ev.run_id}:{ev.t_mono:.6f}"}
            self.alerts.appendleft(a)
            return {"type": "alert", "alert": a}
        if ev.type == "energy_baseline":
            self.run["energy"] = {k: d.get(k) for k in ("baseline_w", "baseline_sd_w", "window_s", "measured", "why")}
            return {"type": "run", "state": self.snapshot_unlocked()}
        if ev.type == "stage_started":
            if ev.brick != self.current["brick"]:
                self.current = {"brick": ev.brick, "stage": None, "stages": [], "looks": [], "verdict": None}
            self.current["stage"] = d.get("stage")
            return {"type": "stage", "brick": ev.brick, "stage": d.get("stage"), "stages": self.current["stages"]}
        if ev.type == "stage_finished":
            if ev.brick == self.current["brick"]:
                self.current["stages"].append([d.get("stage"), d.get("duration_s")])
            return None
        if ev.type == "look" and self.sampler is not None and not replay:
            dev = ((self.run.get("models") or {}).get(d.get("view")) or {}).get("device")
            if dev and d.get("latency_ms"):
                self.sampler.note_inference(dev, d["latency_ms"])
        if ev.type == "look":
            look = {k: d.get(k) for k in ("index", "view", "face", "present", "score", "raw_score", "latency_ms",
                                          "crop_path", "heatmap_path", "skipped")}
            if ev.brick is not None and ev.brick != self.current["brick"]:   # a skipped look comes before any stage
                self.current = {"brick": ev.brick, "stage": None, "stages": [], "looks": [], "verdict": None}
            if ev.brick == self.current["brick"]:
                self.current["looks"].append(look)
            return {"type": "look", "brick": ev.brick, "look": look}
        if ev.type == "loop_health":                   # per brick: control period, frame age, drops, ladder streak
            self.loop_health = {**d, "t_wall": ev.t_wall}
            return {"type": "loop_health", "loop_health": self.loop_health}
        if ev.type == "ladder_pass":
            p = {**d, "t_wall": ev.t_wall, "run_id": ev.run_id}
            self.ladder_passes.append(p)
            return {"type": "ladder_pass", "pass": p}
        if ev.type == "analysis":                      # "analyze now": scored, nothing sorted
            self.analysis = {**d, "t_wall": ev.t_wall}
            return {"type": "analysis", "analysis": self.analysis}
        if ev.type == "verdict":
            v = {"verdict": d.get("verdict"), "reason": d.get("reason"), "max_score": d.get("max_score"),
                 "final": d.get("final"), "looks_used": d.get("looks_used")}
            if ev.brick == self.current["brick"]:
                self.current["verdict"] = v
            return {"type": "verdict", "brick": ev.brick, "verdict": v}
        if ev.type == "brick_finished":
            row = {k: d.get(k) for k in ("brick", "verdict", "reason", "looks_used", "regrasps", "max_score",
                                         "cycle_s", "truth_defective", "truth_face", "one_look_verdict",
                                         "energy_j", "energy_net_j", "energy_noise_j", "stages", "face_scores",
                                         "relooks", "faces_required", "scenario", "top_skipped", "infer_ms_total")}
            row["looks"] = [{k: lk.get(k) for k in ("index", "view", "face", "score", "present", "crop_path",
                                                     "heatmap_path", "latency_ms", "total_ms", "raw_score",
                                                     "threshold", "skipped")} for lk in d.get("looks", [])]
            defect_look = max((lk for lk in d.get("looks", []) if lk.get("score") is not None),
                              key=lambda lk: lk["score"], default=None)
            row["defect_face"] = defect_look.get("face") if (defect_look and d.get("verdict") in ("DEFECTIVE", "REVIEW")) else None
            self.bricks.appendleft(row)
            for lk in d.get("looks", []):
                if lk.get("present") and lk.get("score") is not None:
                    self.scores.append({"score": lk["score"], "truth": d.get("truth_defective"),
                                        "on_defect_face": bool(lk.get("face") and lk.get("face") == d.get("truth_face"))})
            self.scores = self.scores[-2000:]
            return {"type": "brick", "row": row, "kpis": self.kpis_unlocked()}
        if ev.type == "telemetry" and d.get("positions"):
            if self.twin is not None:
                try:
                    self.twin_frame = self.twin.frame(d["positions"], d.get("effort"), d.get("temperature"))
                    self.twin_frame["source"] = d.get("source")
                except Exception as e:  # noqa: BLE001
                    self.twin_frame = {"error": str(e)}
            return {"type": "twin", "twin": self.twin_frame}
        if ev.type == "frame" and ev.blob:
            view = d.get("view", "side")
            self.frames[view] = ev.blob
            self.frame_meta[view] = {k: d.get(k) for k in ("index", "face", "score", "present", "mock")} | {
                "brick": ev.brick, "t": ev.t_wall}
            return {"type": "frame", "view": view, "meta": self.frame_meta[view]}
        if ev.type == "run_finished":
            self.operator = {"state": "finished" if not replay else "replay finished",
                             "message": d.get("status", "")}
            return {"type": "operator", "operator": self.operator}
        return None

    # ------------------------------------------------------------------ derived values
    def kpis_unlocked(self) -> dict[str, Any]:
        b = [r for r in self.bricks if r["verdict"] not in ("ABORTED", "LOST")]
        known = [r for r in b if r.get("truth_defective") is not None]
        cyc = timing([r["cycle_s"] for r in b])
        out: dict[str, Any] = {"bricks": len(self.bricks), "sorted": len(b), "cycle": cyc,
                               "throughput_h": (3600 / cyc["median"]) if cyc["median"] else None,
                               "second_look_catches": sum(1 for r in b if r["verdict"] in ("DEFECTIVE", "REVIEW")
                                                         and r.get("one_look_verdict") == "GOOD")}
        from ..core.energy import summarize
        e = (self.run or {}).get("energy") or {}
        es = summarize(list(b))                 # median total, net (None + net_below_noise when in the noise)
        out["energy"] = {**es, "baseline_w": e.get("baseline_w"), "baseline_sd_w": e.get("baseline_sd_w"),
                         "why": e.get("why") or ("" if es["n_gross"] else self.energy_idle_why())}
        out["review"] = sum(r["verdict"] == "REVIEW" for r in b)
        if known:
            from ..core.bins import flagged, outcomes
            o = outcomes(known)
            ok = sum(flagged(r["verdict"]) == bool(r["truth_defective"]) for r in known)
            out.update(correct=wilson(ok, len(known)).as_dict(), caught=o["caught"].as_dict(),
                       escaped=o["escaped"].k, false_rejects=o["false_reject"].as_dict(),
                       escaped_rate=o["escaped"].as_dict(), review_rate=o["review"].as_dict())
        return out

    def energy_idle_why(self) -> str:
        """The reason energy is 'not measured' when the run says nothing: the counter itself (root-only,
        missing), else that no run is loaded, else that the run has no energy readings yet."""
        if self.energy_why:
            return self.energy_why
        return "no run loaded" if not (self.run or {}).get("run_id") else ""

    def loop_status(self, rep: Optional[dict]) -> Optional[dict]:
        """Operator state from a control reply (None: the loop did not answer). Returns the message to
        broadcast when it changed. A finished run or a replay keeps its own state."""
        with self.lock:
            if self.badge.startswith("REPLAY"):
                return None
            if rep and rep.get("state"):
                new = {"state": rep["state"], "message": rep.get("reason") or ""}
                if rep.get("pid"):
                    self.robot_pid = rep["pid"]
                    if self.sampler is not None:
                        self.sampler.set_robot_pid(self.robot_pid)
            elif self.operator.get("state") == "finished":
                return None
            else:
                new = {"state": "no loop", "message": "the robot loop does not answer on the control channel"}
            if new == self.operator:
                return None
            self.operator = new
            return {"type": "operator", "operator": new}

    def snapshot_unlocked(self) -> dict[str, Any]:
        # every kept brick (<= 200), so a page opened mid-run shows every earlier brick
        return {"run": self.run, "badge": self.badge, "operator": self.operator, "current": self.current,
                "bricks": list(self.bricks), "kpis": self.kpis_unlocked(), "twin": self.twin_frame,
                "scores": self.scores[-1000:], "alerts": list(self.alerts),
                "frames": self.frame_meta, "robot_pid": self.robot_pid, "devices": self.devices,
                "analysis": self.analysis, "loop_health": self.loop_health,
                "ladder_passes": self.ladder_passes,
                "faces_note": f"the views see {(self.run or {}).get('faces_visible') or '3 of 6 faces (studs, front, back)'}; "
                              "the jaw faces are never seen"}

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return self.snapshot_unlocked()


def energy_status() -> str:
    """'' when the RAPL package counter is readable by this user, else why not (same check as the loop)."""
    try:
        from ..core.energy import EnergyMeter
        return EnergyMeter().why
    except Exception as e:  # noqa: BLE001 - a probe must never stop the dashboard
        return f"energy counter check failed: {e}"


def bench_rows(db: str) -> list[dict]:
    if not Path(db).is_file():
        return []
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    from ..inspect_train.bench import LATEST_SESSION_SQL
    try:
        rows = con.execute(LATEST_SESSION_SQL).fetchall()
    except sqlite3.Error:
        return []
    return [dict(r) for r in rows if r["median_ms"] is not None]


def strict_json(obj: Any) -> str:
    """JSON the browser can parse: NaN and infinities become null (Python's json writes bare NaN)."""
    import math

    def clean(o: Any) -> Any:
        if isinstance(o, float):
            return o if math.isfinite(o) else None
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o
    return json.dumps(clean(obj), default=str, allow_nan=False)


class Hub:
    """Fan-out of messages to connected WebSockets (asyncio side)."""

    def __init__(self) -> None:
        self.clients: set[asyncio.Queue] = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    def publish(self, msg: dict) -> None:
        if self.loop is None:
            return
        for q in list(self.clients):
            self.loop.call_soon_threadsafe(_offer, q, msg)


# Messages a newer one replaces (live pictures and gauges). Only these are dropped for a slow browser:
# a lost brick, verdict, operator or loop_health message would leave the counters wrong until a reload.
REPLACEABLE = frozenset({"twin", "devices", "frame", "stage"})


def _offer(q: asyncio.Queue, msg: dict) -> None:
    if q.full():
        items = []
        while not q.empty():
            items.append(q.get_nowait())
        i = next((k for k, m in enumerate(items) if m.get("type") in REPLACEABLE), 0)
        del items[i]                                    # the oldest replaceable one (else the oldest)
        for m in items:
            q.put_nowait(m)
    q.put_nowait(msg)


class ControlBody(BaseModel):
    text: Optional[str] = None
    view: Optional[str] = None


class KillBody(BaseModel):
    pid: int


def make_app(cfg: CellConfig, subscribe: bool = True, control_timeout_s: float = 5.0) -> FastAPI:
    twin = None
    try:
        from ..twin.feed import TwinFeed
        mapping = "calibration_midpoint" if (cfg.arm.calibration and Path(cfg.arm.calibration).is_file()) else "range"
        twin = TwinFeed(mapping, cfg.arm.calibration if mapping != "range" else None)
    except Exception as e:  # noqa: BLE001
        log.warning("twin disabled: %s", e)
    state = DashState(cfg, twin)
    from .devices import DeviceSampler
    state.sampler = DeviceSampler()
    hub = Hub()
    app = FastAPI(title="Second Look dashboard")
    app.state.dash, app.state.hub = state, hub
    media_root = Path(cfg.logging.media_dir).resolve()

    def ingest(ev: Event) -> None:
        msg = state.apply(ev)
        if msg is not None:
            hub.publish(msg)
    app.state.ingest = ingest

    @app.on_event("startup")
    async def _startup() -> None:
        hub.loop = asyncio.get_running_loop()
        if subscribe:
            def sub_loop() -> None:
                from ..core.transport import ZmqSubscriber
                s = ZmqSubscriber(cfg.transport.events)
                while True:
                    ev = s.recv(200)
                    if ev is not None:
                        ingest(ev)
            threading.Thread(target=sub_loop, name="dash-sub", daemon=True).start()

            def status_loop() -> None:                 # the loop's state, also for a dashboard started late
                while True:
                    rep = control.request(cfg.transport.control, "status", None, timeout_s=0.5)
                    msg = state.loop_status(rep)
                    if msg is not None:
                        hub.publish(msg)
                    time.sleep(2.0)
            threading.Thread(target=status_loop, name="dash-status", daemon=True).start()

        def device_loop() -> None:                     # live device activity, once a second
            while True:
                try:
                    s = state.sampler.sample()
                    with state.lock:
                        state.devices = s
                        # the page checks these against what it has and reloads /api/state on a mismatch
                        sync = {"run_id": state.run.get("run_id"), "bricks": len(state.bricks),
                                "loop_health_t": (state.loop_health or {}).get("t_wall")}
                    hub.publish({"type": "devices", "devices": s, "sync": sync})
                except Exception:  # noqa: BLE001 - never let a counter kill the dashboard
                    log.exception("device sample failed")
                time.sleep(1.0)
        threading.Thread(target=device_loop, name="dash-devices", daemon=True).start()

    from .webapi import router as web_router
    app.include_router(web_router(cfg))

    class AskBody(BaseModel):
        text: str

    @app.post("/api/ask")
    def ask(body: AskBody) -> dict:
        """Command box: text -> one command (dash/assist.py). Executes nothing; the page sends controls itself."""
        from . import assist
        with state.lock:
            live = list(state.bricks)
        return assist.handle(body.text[:500], db=cfg.logging.db, live_bricks=live)

    @app.get("/api/ask/info")
    def ask_info() -> dict:
        from . import assist
        return {"model": assist.model_available(), "model_name": assist.MODEL if assist.model_available() else None}

    @app.get("/")
    def index() -> FileResponse:
        site = WEB / "index.html"                      # the website (web/, built); else the classic page
        return FileResponse(site if site.is_file() else STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/classic")
    def classic() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/state")
    def api_state() -> Response:
        return Response(strict_json(state.snapshot()), media_type="application/json")

    @app.get("/api/bench")
    def api_bench() -> dict:
        return {"rows": bench_rows(cfg.logging.db), "views": {v.name: {"device": v.device, "precision": v.precision}
                                                             for v in cfg.views},
                "policy_device": cfg.pick.policy_device if cfg.pick.mode == "policy" else None}

    @app.get("/frame/{view}.jpg")
    def frame(view: str) -> Response:
        b = state.frames.get(view)
        if b is None:
            raise HTTPException(404, "no frame yet")
        return Response(b, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/stream/{view}")
    def stream(view: str) -> StreamingResponse:
        def gen():
            last = None
            while True:
                b = state.frames.get(view)
                if b is not None and b is not last:
                    last = b
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + b + b"\r\n"
                time.sleep(0.05)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/media/{path:path}")
    def media(path: str) -> FileResponse:
        p = (Path(path) if path.startswith("runs/") else media_root / path).resolve()
        if media_root not in p.parents or not p.is_file():
            raise HTTPException(404, "not found")
        return FileResponse(p)

    @app.post("/api/control/{cmd}")
    def api_control(cmd: str, body: ControlBody) -> dict:
        if cmd not in control.COMMANDS:
            raise HTTPException(400, f"unknown command {cmd}")
        if state.badge.startswith("REPLAY"):
            return {"ok": False, "message": "replay: no robot loop to control"}
        t = time.perf_counter()
        args = {k: v for k, v in (("text", body.text), ("view", body.view)) if v}
        rep = control.request(cfg.transport.control, cmd, args, timeout_s=control_timeout_s)
        if rep is None:
            pidf = Path("runs/robot_loop.pid")
            if state.robot_pid is None and pidf.is_file():
                state.robot_pid = int(pidf.read_text())
            return {"ok": False, "timeout": True, "pid": state.robot_pid,
                    "message": f"robot loop did not answer within {control_timeout_s:.0f}s; force-kill is available"}
        rep["round_trip_ms"] = (time.perf_counter() - t) * 1000
        msg = state.loop_status(rep)
        if msg is not None:
            hub.publish(msg)
        if rep.get("pid"):
            state.robot_pid = rep["pid"]
        return rep

    @app.post("/api/force-kill")
    def force_kill(body: KillBody) -> dict:
        if state.robot_pid is None or body.pid != state.robot_pid:
            raise HTTPException(400, "pid does not match the robot loop that announced itself")
        try:
            os.kill(body.pid, signal.SIGKILL)
        except ProcessLookupError:
            return {"ok": True, "message": "process already gone"}
        return {"ok": True, "message": f"killed {body.pid}. Servos keep their last goal with torque on; "
                                       "power-cycle the arm if it must go limp"}

    @app.websocket("/ws")
    async def ws(sock: WebSocket) -> None:
        await sock.accept()
        q: asyncio.Queue = asyncio.Queue(maxsize=200)
        hub.clients.add(q)
        try:
            await sock.send_text(strict_json({"type": "snapshot", "state": state.snapshot()}))
            while True:
                msg = await q.get()
                await sock.send_text(strict_json(msg))
        except WebSocketDisconnect:
            pass
        finally:
            hub.clients.discard(q)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    if (WEB / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="assets")

    @app.get("/{page}")
    def site_page(page: str) -> FileResponse:          # client-side routes of the website
        if page not in WEB_PAGES or not (WEB / "index.html").is_file():
            raise HTTPException(404, "not found")
        return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})
    return app
