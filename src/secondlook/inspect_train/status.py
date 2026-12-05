"""Status file of `secondlook inspect all`, for the dashboard's training card.

`inspect all` writes <logging.db dir>/inspect_status.json at its start, before each step, and at its end:
  running: view, steps, the current step and its index, start time, pid
  done:    the same plus the final metrics read from the model's metadata.json (never invented: a metric
           the metadata does not have is null), the exit code and any warnings
  failed:  the same plus the error
The dashboard reads it (read_status); a "running" file whose process is gone reads as "stopped".
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

NAME = "inspect_status.json"


def status_path(db: str) -> Path:
    return Path(db).parent / NAME


def _write(path: Path, d: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, indent=2))
    tmp.replace(path)                                   # atomic: the dashboard never reads half a file


def metrics_from_metadata(meta: dict) -> dict:
    """The final numbers worth showing, straight from metadata.json; null where it has none."""
    ti, cal = meta.get("train_info") or {}, meta.get("calibration") or {}
    val = meta.get("validation") or {}
    at = val.get("at_threshold") or {}
    int8, wc = meta.get("int8") or {}, meta.get("wiggle_check") or {}
    return {"n_train": ti.get("n_train"), "train_s": ti.get("train_s"), "threshold": cal.get("threshold"),
            "margin_norm": cal.get("margin_norm"), "auroc": val.get("auroc"), "missed": at.get("fn"),
            "false_rejects": at.get("fp"), "n_good": val.get("n_good"), "n_defect": val.get("n_defect"),
            "synthetic_defects": bool(meta.get("synthetic_defects")), "int8": int8.get("verdict"),
            "wiggle_check": wc.get("verdict")}


class StatusFile:
    def __init__(self, path: Path, view: str, steps: list[str], clock: Callable[[], float] = time.time) -> None:
        self.path, self.clock = Path(path), clock
        self.d: dict[str, Any] = {"state": "running", "view": view, "steps": list(steps), "step": None,
                                  "step_index": None, "started_wall": clock(), "updated_wall": clock(),
                                  "finished_wall": None, "pid": os.getpid(), "metrics": None, "rc": None,
                                  "warnings": [], "error": None}
        _write(self.path, self.d)

    def step(self, name: str, index: int) -> None:
        self.d.update(step=name, step_index=index, updated_wall=self.clock())
        _write(self.path, self.d)

    def finish(self, rc: int, meta_path: Path, warnings: list[str]) -> None:
        meta: dict = {}
        if Path(meta_path).is_file():
            try:
                meta = json.loads(Path(meta_path).read_text())
            except ValueError:
                meta = {}
        now = self.clock()
        self.d.update(state="done", rc=rc, finished_wall=now, updated_wall=now, warnings=list(warnings),
                      metrics=metrics_from_metadata(meta) if meta else None)
        _write(self.path, self.d)

    def fail(self, err: BaseException) -> None:
        now = self.clock()
        self.d.update(state="failed", finished_wall=now, updated_wall=now,
                      error=f"{type(err).__name__}: {str(err)[-400:]}")
        _write(self.path, self.d)


def _alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def read_status(db: str, now: Optional[float] = None, alive: Callable[[Optional[int]], bool] = _alive) -> dict:
    """The status for the dashboard, with elapsed_s. {"state": "none"} when inspect all never ran here."""
    p = status_path(db)
    if not p.is_file():
        return {"state": "none", "path": str(p)}
    try:
        d = json.loads(p.read_text())
    except ValueError:
        return {"state": "none", "path": str(p), "error": "unreadable status file"}
    now = time.time() if now is None else now
    if d.get("state") == "running" and not alive(d.get("pid")):
        d["state"] = "stopped"                             # killed or crashed without writing its end
        d["error"] = d.get("error") or "the inspect process is gone (killed or crashed)"
    end = d.get("finished_wall") or (d.get("updated_wall") if d["state"] == "stopped" else now)
    d["elapsed_s"] = round(max(0.0, end - d["started_wall"]), 1) if d.get("started_wall") else None
    d["path"] = str(p)
    return d
