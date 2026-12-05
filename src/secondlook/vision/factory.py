"""Build the inspector for a view from cell.yaml (used by `secondlook run`)."""
from __future__ import annotations

from typing import Any, Callable, Optional

from ..core.config import CellConfig, ViewConfig
from .frames import open_source, resolve_source
from .ov_inspector import OpenVINOInspector


def open_view_source(cfg: CellConfig, view: ViewConfig, arm: Any, closers: list[Callable[[], None]],
                     shared: Optional[dict], pick_mode: str) -> Any:
    """The view's frame source, chosen from the pick mode; one source per camera (shared by spec)."""
    spec = resolve_source(view.frame_source, cfg, pick_mode, view.name)
    src = shared.get(spec) if shared is not None else None
    if src is None:
        runtime_cams = getattr(arm, "runtime_cameras", None)
        src = open_source(spec, cfg, runtime_cams() if callable(runtime_cams) else runtime_cams, name=view.name,
                          pick_mode=pick_mode)
        closers.append(src.close)
        if shared is not None:
            shared[spec] = src
    return src


def build_inspector(cfg: CellConfig, view: ViewConfig, arm: Any, closers: list[Callable[[], None]],
                    shared: Optional[dict] = None, pick_mode: Optional[str] = None) -> OpenVINOInspector:
    """shared: frame sources by frame_source spec, so two views on one camera (side and bottom) open it once."""
    if not view.model:
        raise ValueError(f"views[{view.name}].model is not set; train one with `secondlook inspect all --view {view.name}`")
    src = open_view_source(cfg, view, arm, closers, shared, pick_mode or cfg.pick.mode)
    return OpenVINOInspector(view.name, view.model, src, view.roi, view.device, cfg.decision.threshold,
                             cfg.decision.uncertain_margin, view.presence_threshold, view.precision,
                             roi_mode=view.roi_mode)
