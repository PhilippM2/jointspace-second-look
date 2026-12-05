"""`secondlook doctor`: preflight. One PASS / WARN / FAIL line per check, with the fix for each failure."""
from __future__ import annotations

import ctypes.util
import glob
import grp
import importlib
import os
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .config import CellConfig, ConfigError, load_config


@dataclass
class Check:
    status: str          # PASS | WARN | FAIL
    name: str
    detail: str
    fix: str = ""


class Doctor:
    def __init__(self) -> None:
        self.checks: list[Check] = []

    def add(self, status: str, name: str, detail: str, fix: str = "") -> None:
        self.checks.append(Check(status, name, detail, fix))

    def run(self, name: str, fn: Callable[[], Optional[str]], fail_fix: str = "", warn_only: bool = False) -> None:
        try:
            detail = fn()
            self.add("PASS", name, detail or "ok")
        except Exception as e:  # noqa: BLE001
            self.add("WARN" if warn_only else "FAIL", name, f"{type(e).__name__}: {e}", fail_fix)

    @property
    def failed(self) -> int:
        return sum(c.status == "FAIL" for c in self.checks)

    def print(self, color: bool = True) -> None:
        col = {"PASS": "\033[1;32m", "WARN": "\033[1;33m", "FAIL": "\033[1;31m"} if color else {}
        reset = "\033[0m" if color else ""
        for c in self.checks:
            print(f"{col.get(c.status, '')}{c.status:4s}{reset}  {c.name}: {c.detail}")
            if c.fix and c.status != "PASS":
                print(f"      fix: {c.fix}")
        n = {s: sum(c.status == s for c in self.checks) for s in ("PASS", "WARN", "FAIL")}
        print(f"\n{n['PASS']} passed, {n['WARN']} warnings, {n['FAIL']} failed")


def _version(mod: str) -> str:
    m = importlib.import_module(mod)
    return str(getattr(m, "__version__", "installed"))


def diagnose(config_path: str, arm: str = "mock", inspect: str = "auto", compile_models: bool = True,
             pick: Optional[str] = None) -> Doctor:
    doc = Doctor()
    inspect = inspect if inspect != "auto" else ("mock" if arm == "mock" else "model")

    # ---- Python and packages
    v = sys.version_info
    if (v.major, v.minor) == (3, 11):
        doc.add("PASS", "python", sys.version.split()[0])
    else:
        doc.add("WARN", "python", f"{sys.version.split()[0]} (the event env is expected to be 3.11)")
    foreign = [p for p in os.environ.get("PYTHONPATH", "").split(":") if "site-packages" in p or "/opt/ros" in p]
    if foreign:
        doc.add("WARN", "PYTHONPATH", f"foreign package paths {foreign[:2]}... can shadow this env",
                "unset PYTHONPATH before running secondlook (scripts/start.sh does this)")
    for mod in ("numpy", "cv2", "openvino", "zmq", "yaml", "fastapi", "uvicorn", "matplotlib", "mujoco"):
        doc.run(f"package {mod}", lambda m=mod: _version(m), f"pip install -e . (missing {mod})")
    need_pa = arm in ("sim", "real")
    doc.run("package physicalai", lambda: _version("physicalai") if importlib.import_module("physicalai") else "",
            "pip install -e '.[sim]'  (or '.[robot]' for the real arm)", warn_only=not need_pa)
    if arm == "real" or arm == "mock":
        doc.run("package physicalai_so101_plugin", lambda: _version("physicalai_so101_plugin"),
                "pip install -e '.[robot]' (needs Python >= 3.12, see docs/DECISIONS.md #1)",
                warn_only=arm != "real")

    # ---- OpenVINO devices
    devices: list[str] = []
    try:
        import openvino as ov
        core = ov.Core()
        devices = list(core.available_devices)
        names = ", ".join(f"{d}={core.get_property(d, 'FULL_DEVICE_NAME').strip()}" for d in devices)
        doc.add("PASS", "openvino devices", names)
        if "NPU" not in devices:
            doc.add("WARN", "openvino NPU", "not available on this machine")
    except Exception as e:  # noqa: BLE001
        doc.add("FAIL", "openvino devices", str(e), "check the OpenVINO install and GPU/NPU drivers")

    # ---- groups
    try:
        mine = {grp.getgrgid(g).gr_name for g in os.getgroups()}
    except KeyError:
        mine = set()
    for g in ("dialout", "video", "render"):
        if g in mine:
            doc.add("PASS", f"group {g}", "member")
        else:
            doc.add("WARN" if arm != "real" or g != "dialout" else "FAIL", f"group {g}", "not a member",
                    f"sudo usermod -aG {g} $USER, then log out and in (ask before running sudo)")

    # ---- config
    cfg: Optional[CellConfig] = None
    try:
        cfg = load_config(config_path)
        doc.add("PASS", "config", f"{config_path} valid ({len(cfg.views)} views, camera_setup {cfg.camera_setup})")
    except ConfigError as e:
        doc.add("FAIL", "config", str(e), "edit config/cell.yaml as the message says")

    # ---- serial ports
    ports = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    if cfg is not None and arm == "real":
        if Path(cfg.arm.serial_port).exists():
            doc.add("PASS", "serial port", f"{cfg.arm.serial_port} present (all: {ports})")
        else:
            doc.add("FAIL", "serial port", f"{cfg.arm.serial_port} missing (present: {ports or 'none'})",
                    "plug in the arm's USB and power; set arm.serial_port (prefer /dev/serial/by-id/...)")
        if cfg.arm.calibration and Path(cfg.arm.calibration).is_file():
            doc.add("PASS", "arm calibration", cfg.arm.calibration)
        else:
            doc.add("FAIL", "arm calibration", f"{cfg.arm.calibration!r} not found",
                    "copy the follower's LeRobot calibration JSON and set arm.calibration")
    else:
        doc.add("PASS" if ports else "WARN", "serial ports", ", ".join(ports) or "none (fine without the arm)")

    # ---- cameras
    doc.add("PASS" if shutil.which("v4l2-ctl") else "WARN", "v4l2-ctl",
            shutil.which("v4l2-ctl") or "missing", "sudo apt install v4l-utils (ask first)")
    by_id = sorted(glob.glob("/dev/v4l/by-id/*"))
    doc.add("PASS" if by_id else "WARN", "cameras by-id", ", ".join(Path(p).name for p in by_id) or "none")
    if cfg is not None:
        for name, cam in cfg.cameras.items():
            dev = cam.device if not cam.device.isdigit() else f"/dev/video{cam.device}"
            ok = Path(dev).exists()
            st = "PASS" if ok else ("WARN" if inspect == "mock" else "FAIL")
            doc.add(st, f"camera {name}", f"{dev} {'present' if ok else 'missing'}",
                    "plug the camera in or fix cameras.<name>.device (see `secondlook cameras list`)")
            if cam.pixel_format == "mjpeg" and not ctypes.util.find_library("turbojpeg"):
                doc.add("WARN", f"camera {name} mjpeg", "libturbojpeg not found; physicalai cameras cannot decode MJPEG",
                        "use pixel_format: yuyv, or sudo apt install libturbojpeg (ask first)")

    # ---- frame source per view, for the pick mode the loop will run with
    if cfg is not None:
        _check_sources(doc, cfg, pick or cfg.pick.mode, inspect)

    # ---- models
    if cfg is not None:
        for i, view in enumerate(cfg.views):
            if not view.enabled:                         # e.g. the optional bottom look, off by default
                continue
            if view.device not in devices and devices:
                st = "FAIL" if inspect == "model" else "WARN"
                doc.add(st, f"view {view.name} device", f"{view.device} not available (have {devices})",
                        f"set views[{i}].device to one of {devices}")
            mdir = Path(view.model) if view.model else None
            xml = (mdir / ("model_int8.xml" if view.precision == "INT8" else "model.xml")) if mdir else None
            if xml is None or not xml.is_file():
                doc.add("FAIL" if inspect == "model" else "WARN", f"view {view.name} model",
                        f"{xml or 'no model configured'} missing",
                        f"secondlook inspect all --view {view.name}")
                continue
            meta = mdir / "metadata.json"
            doc.add("PASS" if meta.is_file() else "FAIL", f"view {view.name} metadata",
                    str(meta) if meta.is_file() else f"{meta} missing (threshold not calibrated)",
                    f"secondlook inspect calibrate --view {view.name}")
            if cfg.flow == "station" and meta.is_file():
                import json as _json
                pres = (_json.loads(meta.read_text()).get("presence") or {})
                doc.add("PASS" if pres.get("threshold") is not None else "WARN", "station empty check",
                        f"presence threshold {pres['threshold']:.3f} ({pres.get('note', '')})"
                        if pres.get("threshold") is not None else
                        "off: no empty-station images in the model, so an empty station looks like a brick",
                        f"capture --view {view.name} --label empty (station clear, arm parked), then retrain")
            if compile_models and view.device in devices:
                doc.run(f"view {view.name} compile+warm", lambda x=xml, d=view.device: _compile_warm(x, d),
                        "see docs/TROUBLESHOOTING.md (NPU compile failure)")

    # ---- flow: station waypoints (the brick is inspected on the station, the arm parks out of view)
    if cfg is not None and cfg.flow == "station":
        from ..arm.waypoints import Waypoints
        try:
            wp = Waypoints.load(cfg.arm.waypoints)
            miss = wp.missing("scripted", cfg.bins, cfg.bowls.get("review", "review"), "station", cfg.pick_station.park)
            doc.add("PASS" if not miss else ("FAIL" if arm == "real" else "WARN"), "station waypoints",
                    "all recorded (park: " + cfg.pick_station.park + ")" if not miss else f"missing: {', '.join(miss)}",
                    "secondlook waypoints teach --arm real")
        except Exception as e:  # noqa: BLE001
            doc.add("WARN", "station waypoints", str(e))

    # ---- training env (only needed to train or retrain inspection models)
    _check_train_env(doc)

    # ---- energy measurement and disk
    rapl = sorted(glob.glob("/sys/class/powercap/intel-rapl:*/energy_uj"))
    readable = [p for p in rapl if os.access(p, os.R_OK)]
    doc.add("PASS" if readable else "WARN", "RAPL energy", f"{len(readable)}/{len(rapl)} zones readable",
            "benchmarks record energy as 'not measured' (making it readable needs sudo; ask first)")
    free = shutil.disk_usage(".").free / 1e9
    doc.add("PASS" if free > 10 else "WARN", "disk", f"{free:.0f} GB free")
    return doc


def _check_sources(doc: Doctor, cfg: CellConfig, pick: str, inspect: str) -> None:
    """Every enabled view needs a working source in this pick mode; a policy export must have the cameras
    cell.yaml expects (pick.policy_cameras), and never the inspection camera."""
    from ..vision.frames import FrameError, resolve_source
    sev = "FAIL" if inspect == "model" else "WARN"       # mock inspection opens no camera
    for v in cfg.active_views():
        try:
            spec = resolve_source(v.frame_source, cfg, pick, v.name)
        except FrameError as e:
            doc.add(sev, f"view {v.name} source", str(e), f"add cameras.{v.frame_source.partition(':')[2]} or "
                    "change the view's frame_source")
            continue
        kind, _, target = spec.partition(":")
        if v.when == "held" and kind == "runtime":
            doc.add("FAIL", f"view {v.name} source", f"{spec}: the inspection camera is given to the policy",
                    f"remove {target!r} from pick.policy_cameras; the loop opens the inspection camera itself")
            continue
        how = {"runtime": "through the policy runtime", "camera": "opened by the loop"}.get(kind, "as written")
        doc.add("PASS", f"view {v.name} source", f"{spec} ({how}, {pick} pick)")
    if pick == "policy":
        if not cfg.pick.policy_export:
            doc.add("FAIL", "policy export", "pick.mode is policy but pick.policy_export is not set",
                    "set pick.policy_export to the Studio export directory")
            return
        try:
            from ..arm.export import validate
            from ..arm.factory import policy_camera_problem
            info = validate(cfg.pick.policy_export)
        except Exception as e:  # noqa: BLE001
            doc.add("FAIL", "policy export", f"{cfg.pick.policy_export}: {e}", "see POLICY_PIPELINE.md")
            return
        problem = policy_camera_problem(list(info.cameras), cfg)
        doc.add("FAIL" if problem else "PASS", "policy export cameras",
                problem or f"{sorted(info.cameras)} = pick.policy_cameras",
                "re-record with the cell.yaml cameras or fix pick.policy_cameras" if problem else "")


TRAIN_PACKAGES = {"anomalib": "2.6.0", "torch": None, "torchvision": None, "openvino": None, "nncf": None,
                  "cv2": None, "yaml": None, "lightning": None, "timm": None}


def _check_train_env(doc: Doctor) -> None:
    import subprocess

    from ..inspect_train.pipeline import train_python
    try:
        py = train_python()
    except FileNotFoundError as e:
        doc.add("WARN", "training env", str(e), "RUNBOOK 0c: install_train.sh from the training bundle")
        return
    code = ("import importlib, json; out = {}\n"
            f"for m in {list(TRAIN_PACKAGES)!r}:\n"
            "    try: out[m] = getattr(importlib.import_module(m), '__version__', 'ok')\n"
            "    except Exception as e: out[m] = None\n"
            "print(json.dumps(out))")
    try:
        r = subprocess.run([py, "-c", code], capture_output=True, text=True, timeout=120,
                           env={"PATH": os.environ.get("PATH", ""), "HOME": os.environ.get("HOME", "")})
        got = __import__("json").loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:  # noqa: BLE001
        doc.add("WARN", "training env", f"{py}: could not run ({e})", "RUNBOOK 0c")
        return
    missing = [m for m, v in got.items() if v is None]
    wrong = [f"{m} {got[m]} (want {want})" for m, want in TRAIN_PACKAGES.items() if want and got.get(m) not in (None, want)]
    if missing or wrong:
        doc.add("WARN", "training env", f"{py}: missing {missing or 'none'}; {', '.join(wrong) or ''}".rstrip("; "),
                "install the training bundle (RUNBOOK 0c) or point SECONDLOOK_TRAIN_PY at a Python with these")
    else:
        doc.add("PASS", "training env", f"{py}: anomalib {got['anomalib']}, torch {got['torch']}, "
                                        f"openvino {got['openvino']}, nncf {got['nncf']}")


def _compile_warm(xml: Path, device: str) -> str:
    import numpy as np
    import openvino as ov
    core = ov.Core()
    core.set_property({"CACHE_DIR": str(Path(".ov_cache").resolve())})
    model = core.read_model(str(xml))
    model.reshape({model.inputs[0]: [1, 3, 256, 256]})
    t = time.perf_counter()
    cm = core.compile_model(model, device)
    tc = time.perf_counter() - t
    x = np.zeros((1, 3, 256, 256), np.float32)
    t = time.perf_counter()
    cm(x)
    return f"compiled in {tc:.2f}s, first inference {(time.perf_counter() - t) * 1000:.1f} ms on {device}"
