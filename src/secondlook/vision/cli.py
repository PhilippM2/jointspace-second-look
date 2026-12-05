"""`secondlook cameras list|preview|lock|roi` and `secondlook capture`.

These tools open a camera themselves, so they must not run while the robot loop
holds the same camera (the open fails with 'busy'; see TROUBLESHOOTING.md).
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import Optional

from ..cli import _load, command


def tool_source_spec(cfg, view_name: Optional[str], source: Optional[str]) -> str:
    """Which frame source a tool should open for a view (never 'runtime:' - no runtime runs here)."""
    if source:
        return source
    if view_name is None:
        if len(cfg.cameras) == 1:
            return f"camera:{next(iter(cfg.cameras))}"
        raise SystemExit("give --view or --source (camera:<name>, device:/dev/..., mjpeg:<url>, folder:<dir>)")
    v = cfg.view(view_name)
    if v is None:
        raise SystemExit(f"no view {view_name!r} in {cfg.path} (have: {', '.join(x.name for x in cfg.views)})")
    kind, _, target = v.frame_source.partition(":")
    if kind in ("runtime", "camera"):                 # tools never run the policy: the camera is opened directly
        if target in cfg.cameras:
            return f"camera:{target}"
        raise SystemExit(f"view {view_name!r} uses camera {target!r}, which is not in cameras: of {cfg.path}; "
                         "add it, or pass --source camera:<name> or device:/dev/v4l/by-id/...")
    if kind == "mock":
        raise SystemExit(f"view {view_name!r} uses the mock source; pass --source")
    return v.frame_source


def _controls_for(cfg, spec: str) -> dict:
    kind, _, target = spec.partition(":")
    return dict(cfg.cameras[target].controls) if kind == "camera" and target in cfg.cameras else {}


@command
def add_cameras(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("cameras", help="find cameras, preview, lock controls, pick the ROI")
    cs = p.add_subparsers(dest="cam_cmd", required=True, metavar="action")

    pl = cs.add_parser("list", help="list cameras by stable id, with formats and config use")
    pl.set_defaults(func=cmd_list)

    for name, helptext in (("preview", "live preview page (also draws the ROI)"),
                           ("roi", "pick the ROI on a page, or set it with --roi x,y,w,h")):
        pp = cs.add_parser(name, help=helptext)
        pp.add_argument("--view", default="side")
        pp.add_argument("--source", help="override: camera:<name> | device:/dev/... | mjpeg:<url> | folder:<dir>")
        pp.add_argument("--port", type=int, default=8001)
        pp.add_argument("--host", default="127.0.0.1")
        if name == "roi":
            pp.add_argument("--roi", help="x,y,w,h in camera pixels (no page), or 'none' to clear")
        pp.set_defaults(func=cmd_preview)

    lk = cs.add_parser("lock", help="lock exposure/gain/WB/focus by reproducing the auto image; verify; store in cell.yaml")
    lk.add_argument("--camera", required=True, help="camera name under `cameras:` in cell.yaml")
    lk.add_argument("--view", help="use this view's ROI for the comparison (default: the first view on this camera)")
    lk.add_argument("--method", choices=["reference", "values"], default="reference",
                    help="reference: let auto settle, then search fixed values that reproduce its image (default); "
                         "values: set the given/current values directly")
    lk.add_argument("--exposure-cap-ms", type=float, default=33.0, help="longest exposure (keeps 30 fps, limits blur)")
    lk.add_argument("--settle", type=float, default=3.0, help="seconds to let auto modes settle")
    lk.add_argument("--exposure", type=int)
    lk.add_argument("--gain", type=int)
    lk.add_argument("--white-balance", type=int)
    lk.add_argument("--focus", type=int)
    lk.add_argument("--no-save", action="store_true", help="lock and verify only, do not write cell.yaml")
    lk.set_defaults(func=cmd_lock)

    rr = cs.add_parser("reref", help="recapture the camera-moved reference (empty views, arm at home)")
    rr.add_argument("--view", action="append", help="view to re-reference (default: camera_check.views or every held view)")
    rr.add_argument("--source", help="override the frame source (only with one --view)")
    rr.set_defaults(func=cmd_reref)


def reref(cfg, views: Optional[list[str]] = None, source: Optional[str] = None,
          out=print) -> dict[str, str]:
    """Recapture the camera-moved references. A running robot loop holds the cameras, so ask it
    (control command `reref`, only when idle or stopped); otherwise open the cameras here."""
    from ..core.control import request
    rep = request(cfg.transport.control, "status", timeout_s=1.0)
    if rep and rep.get("state") is not None:
        r = request(cfg.transport.control, "reref", timeout_s=5.0) or {}
        if not r.get("ok"):
            raise RuntimeError(f"the robot loop refused: {r.get('message', 'no answer')}")
        out(f"robot loop (pid {r.get('pid')}): {r.get('message')}")
        import time
        for _ in range(100):                                   # the loop recaptures between cycles
            st = request(cfg.transport.control, "status", timeout_s=1.0) or {}
            if st.get("state") in ("idle", "stopped"):
                break
            time.sleep(0.1)
        return {"loop": str(r.get("message"))}
    from .camshift import CameraCheck
    from .frames import open_source
    cc = cfg.camera_check
    from .camshift import one_per_camera
    names = views or cc.views or one_per_camera(cfg.active_views())
    if source and len(names) != 1:
        raise SystemExit("--source needs exactly one --view")
    srcs = []
    try:
        for n in names:
            v = cfg.view(n)
            if v is None:
                raise SystemExit(f"no view {n!r} in {cfg.path}")
            from .camshift import camera_rois
            srcs.append((n, open_source(tool_source_spec(cfg, n, source), cfg, name=n), camera_rois(cfg.active_views(), n)))
        where = CameraCheck(srcs, cc.ref_dir, cc.max_shift_px, cc.margin_px,
                            bowls=cc.bowls).recapture("secondlook cameras reref")
    finally:
        for _, s, _ in srcs:
            s.close()
    for n, p in where.items():
        out(f"reference for view {n}: {p}")
    return where


def cmd_reref(a: argparse.Namespace) -> int:
    reref(_load(a), a.view, a.source)
    return 0


def cmd_list(a: argparse.Namespace) -> int:
    from . import camctl
    cfg = _load(a)
    used = {str(Path(c.device).resolve()) if c.device.startswith("/") else c.device: n for n, c in cfg.cameras.items()}
    devs = sorted(glob.glob("/dev/v4l/by-id/*")) or sorted(glob.glob("/dev/video*"))
    if not devs:
        print("no cameras found")
        return 1
    for d in devs:
        real = str(Path(d).resolve())
        try:
            info = camctl.device_info(d)
            fmts = camctl.list_formats(d)
        except camctl.V4L2Error as e:
            print(f"{d}\n   -> {real}   error: {e}")
            continue
        if not fmts:
            print(f"{d}\n   -> {real}   (metadata node, not a capture device)")
            continue
        best: dict[str, tuple[int, int]] = {}
        for f, w, h in fmts:
            if w * h > best.get(f, (0, 0))[0] * best.get(f, (0, 0))[1]:
                best[f] = (w, h)
        sizes = ", ".join(f"{f} up to {w}x{h}" for f, (w, h) in best.items())
        role = used.get(real) or used.get(d)
        print(f"{d}\n   -> {real}   {info.get('Card type', '?')}   {sizes}"
              + (f"   [cell.yaml cameras.{role}]" if role else ""))
    return 0


def cmd_lock(a: argparse.Namespace) -> int:
    from pathlib import Path as P

    from ..core import yaml_edit
    from . import camctl
    cfg = _load(a)
    if a.camera not in cfg.cameras:
        raise SystemExit(f"no camera {a.camera!r} under cameras: in {cfg.path}")
    cam = cfg.cameras[a.camera]
    dev = cam.device
    print(f"camera {a.camera} ({dev})")
    if a.method == "values":
        wanted = {"exposure": a.exposure, "gain": a.gain, "white_balance": a.white_balance, "focus": a.focus}
        res = camctl.lock(dev, wanted)
        for k, v in res.applied.items():
            got = res.verified.get(k)
            print(f"  {'BAD' if k in res.mismatched else 'ok '} {k} = {v}   (read back {got})")
        for m in res.missing:
            print(f"  --  {m}: this camera has no such control (skipped)")
        ok, controls = res.ok, res.applied
    else:
        from .camlock import lock_camera
        from .frames import V4L2Source
        view = cfg.view(a.view) if a.view else next(
            (v for v in cfg.views if v.frame_source == f"camera:{a.camera}"), None)
        roi = view.roi if view else None
        P("runs/camera_refs").mkdir(parents=True, exist_ok=True)
        ref = f"runs/camera_refs/{a.camera}.png"
        print(f"  place a brick at the inspection spot; auto modes settle for {a.settle:.0f}s (ROI {roi})")
        src = V4L2Source(dev, cam.width, cam.height, cam.fps, cam.pixel_format, None, name=a.camera)
        try:
            out = lock_camera(dev, src.read_new, roi, a.settle, a.exposure_cap_ms, ref)
        finally:
            src.close()
        r, l = out.reference, out.locked
        print(f"  reference (auto): brightness {r.brightness:.1f}  blue/red {r.br_ratio:.3f}   saved {ref}")
        print(f"  locked          : brightness {l.brightness:.1f}  blue/red {l.br_ratio:.3f}")
        for k, v in out.controls.items():
            print(f"      {k} = {v}")
        for n in out.notes:
            print(f"  note: {n}")
        got = camctl.get_controls(dev, list(out.controls))
        ctrls = camctl.list_controls(dev)
        bad = {k: (v, got.get(k)) for k, v in out.controls.items() if not camctl.matches(ctrls.get(k), v, got.get(k))}
        if bad:
            print(f"  read-back mismatch: {bad}")
        ok, controls = out.ok and not bad, out.controls
    if not ok:
        print("FAILED: the locked image does not reproduce the reference (or read-back differs). Not saved.")
        return 1
    if not a.no_save:
        yaml_edit.update_file(cfg.path, lambda t: yaml_edit.set_camera_key(t, a.camera, "controls", controls),
                              yaml_edit.validate_cell_yaml)
        print(f"saved to {cfg.path}: cameras.{a.camera}.controls (re-applied on every open)")
    return 0


def cmd_preview(a: argparse.Namespace) -> int:
    from ..core import yaml_edit
    from ..core.config import load_config
    cfg = _load(a)
    if getattr(a, "roi", None):
        roi = None if a.roi.lower() == "none" else [int(v) for v in a.roi.split(",")]
        if roi is not None and len(roi) != 4:
            raise SystemExit("--roi needs x,y,w,h")
        from ..core.config import roi_key
        key = roi_key(cfg, cfg.view(a.view)) if cfg.view(a.view) else "roi"
        yaml_edit.update_file(cfg.path, lambda t: yaml_edit.set_view_key(t, a.view, key, roi),
                              yaml_edit.validate_cell_yaml)
        print(f"views[{a.view}].{key} = {roi} saved to {cfg.path}")
        return 0
    import uvicorn

    from .frames import open_source
    from .web import LatestFrame, make_app
    spec = tool_source_spec(cfg, a.view, a.source)
    src = open_source(spec, cfg)
    latest = LatestFrame(src.read)

    def get_roi():
        v = load_config(cfg.path).view(a.view)
        return v.roi if v else None

    def save_roi(roi):
        from ..core.config import roi_key
        key = roi_key(cfg, cfg.view(a.view)) if cfg.view(a.view) else "roi"
        yaml_edit.update_file(cfg.path, lambda t: yaml_edit.set_view_key(t, a.view, key, roi),
                              yaml_edit.validate_cell_yaml)

    app = make_app(a.view, spec, latest, get_roi, save_roi)
    print(f"preview of view {a.view!r} from {spec}: open http://{a.host}:{a.port}/  (Ctrl+C to stop)")
    try:
        uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
    finally:
        latest.stop()
        src.close()
    return 0


@command
def add_capture(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("capture", help="burst-capture images for a view into data/<view>/<split>/<label>/")
    p.add_argument("--view", required=True)
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--label", required=True, choices=["good", "defect", "empty"])
    p.add_argument("-n", "--count", type=int, default=30)
    p.add_argument("--interval", type=float, default=0.2,
                   help="seconds between frames; >= 1 s counts down 'turn the brick now' between frames")
    p.add_argument("--session", help="session ID (default: timestamp). One session = one split, always")
    p.add_argument("--brick-id")
    p.add_argument("--face", choices=["studs", "front", "back", "jawL", "jawR", "bottom", "side"],
                   help="side: the station's 90-degree-turned side (flow: station)")
    p.add_argument("--source", help="override the view's frame source")
    p.add_argument("--data", default="data")
    p.add_argument("--notes")
    p.add_argument("--arm", choices=["sim", "real"],
                   help="also drive the wrist through the re-look wiggle poses (the arm must hold the brick at inspect)")
    p.add_argument("--wiggle-deg", type=float, help="wiggle angle (default decision.relook_wiggle_deg)")

    def run(a: argparse.Namespace) -> int:
        run_capture(a, _load(a))
        return 0
    p.set_defaults(func=run)


def run_capture(a: argparse.Namespace, cfg, arm=None):
    """The body of `secondlook capture`. With `arm` (already connected, e.g. by capture-cycle) and a.arm set,
    the wrist poses use that arm and it stays connected; without it, --arm connects and disconnects its own."""
    from .capture import TURN_COUNTDOWN_S, capture, countdown, summary
    from .frames import open_source
    spec = tool_source_spec(cfg, a.view, a.source)
    v = cfg.view(a.view)
    wiggle = a.wiggle_deg if a.wiggle_deg is not None else cfg.decision.relook_wiggle_deg
    pose_for, own_arm = None, arm is None
    if a.arm and v is not None and v.when == "before_pick":
        raise SystemExit(f"capture: --arm drives the wrist for a held view; views[{a.view}] is {v.when} "
                         "(the brick lies on the station, the arm stays parked): leave --arm out")
    if v is not None and v.when == "held" and a.label == "good" and a.split in ("train", "val") and not a.arm:
        print(f"GUIDANCE: re-looks roll the wrist by +/-{wiggle:g} deg before looking again. Good-brick "
              f"{a.split} captures must include those poses, or a re-look of a good face may score unsure. "
              f"Use --arm real (or sim) to step through base, +{wiggle:g} and -{wiggle:g} deg automatically.")
    if a.arm:
        if own_arm:
            from ..arm.cli import _arm
            arm, _ = _arm(cfg, a.arm)
            arm.connect()
        base = arm.commanded.copy()
        poses = [0.0, wiggle, -wiggle]

        def pose_for(i: int) -> str:
            d = poses[i % len(poses)]
            q = base.copy()
            q[4] = base[4] + d * arm.roll_units_per_degree
            arm.move_to(q, f"capture pose {d:+g}", settle_s=0.4)
            return "base" if d == 0 else f"w{d:+g}"
        print(f"capturing at wrist poses {', '.join(f'{d:+g} deg' for d in poses)} (cycled)")
    wait = None
    if a.interval >= TURN_COUNTDOWN_S and a.count > 1:
        print(f"{a.count} frames, {a.interval:g} s apart: turn the brick on the station when told, then hold still")

        def wait(seconds: float, k: int) -> None:
            countdown(seconds, k, a.count, lambda s: print(s, end="", flush=True))
            print()
    src = open_source(spec, cfg)
    try:
        sess = capture(src.read_new if hasattr(src, "read_new") else src.read, a.data, a.view, a.split,
                       a.label, a.count, a.interval, a.session, a.brick_id, a.face, v.roi if v else None,
                       spec, _controls_for(cfg, spec), a.notes,
                       on_frame=lambda i, p: print(f"\r{i + 1}/{a.count} {p.name}", end="", flush=True),
                       pose_for=pose_for, wait=wait)
    finally:
        src.close()
        if a.arm and arm is not None:
            arm.move_to(base, "capture back to base", settle_s=0.3)
            arm.hold()
            if own_arm:
                arm.robot.disconnect()
    print(f"\nsession {sess.session}: {len(sess.files)} images -> {Path(a.data) / a.view / a.split / a.label}")
    for split, labels in summary(a.data, a.view).items():
        print(f"  {split:5s} " + "  ".join(f"{k}={n}" for k, n in labels.items()))
    return sess

