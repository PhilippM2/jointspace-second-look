"""YAML config loading. All relative paths resolve against the repo root."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "anomaly_detection.yaml"


def repo_path(p: str | Path) -> Path:
    """Resolve a path relative to the repo root (absolute paths stay as they are)."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = repo_path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("data_root", "data/anomaly")
    cfg.setdefault("weights_root", "weights/anomaly")
    cfg.setdefault("image_size", [256, 256])
    cfg.setdefault("training", {})
    cfg.setdefault("inference", {})
    cfg.setdefault("benchmark", {})
    return cfg


def camera_names(cfg: dict[str, Any], only: list[str] | None = None) -> list[str]:
    names = list(cfg["cameras"].keys())
    if only:
        unknown = set(only) - set(names)
        if unknown:
            raise ValueError(f"Unknown camera(s) {sorted(unknown)}; configured: {names}")
        names = [n for n in names if n in only]
    return names


def data_dir(cfg: dict[str, Any], cam: str) -> Path:
    return repo_path(cfg["data_root"]) / cam


def model_path(cfg: dict[str, Any], cam: str) -> Path:
    return repo_path(cfg["weights_root"]) / cam / "model.xml"
