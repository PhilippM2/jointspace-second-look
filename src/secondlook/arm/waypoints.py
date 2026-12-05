"""Recorded arm poses, stored with the calibration identity they were recorded under.

config/waypoints.yaml:
    calibration_id: sha256:3f2a...   (hash of the follower calibration JSON, or "sim:so101")
    unit: normalized
    poses:
      home:    {q: [...6 values...], recorded: "2026-12-04 22:31", note: ""}

Playing waypoints recorded under a different calibration is refused: the same
numbers would put the arm somewhere else.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml

REQUIRED = ("home", "inspect", "above_good", "drop_good", "above_bad", "drop_bad")
SCRIPTED = ("above_pick", "pick")
STAGED = ("above_mark", "mark", "pick_mark")    # flow: staged (set down at mark; pick from pick_mark, jaws straddling)


class WaypointError(RuntimeError):
    pass


def calibration_id(path: Optional[str]) -> str:
    if path is None:
        return "uncalibrated"
    if path.startswith("sim:"):
        return path
    data = json.loads(Path(path).read_text())
    canon = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return "sha256:" + hashlib.sha256(canon).hexdigest()[:16]


@dataclass
class Waypoints:
    path: Path
    calibration_id: str
    unit: str = "normalized"
    poses: dict[str, dict] = field(default_factory=dict)

    @staticmethod
    def load(path: str | Path, expected_calibration: Optional[str] = None, unit: str = "normalized") -> "Waypoints":
        p = Path(path)
        if not p.is_file():
            return Waypoints(p, expected_calibration or "uncalibrated", unit)
        d = yaml.safe_load(p.read_text()) or {}
        wp = Waypoints(p, d.get("calibration_id", "uncalibrated"), d.get("unit", unit), d.get("poses") or {})
        if expected_calibration is not None and wp.poses and wp.calibration_id != expected_calibration:
            raise WaypointError(
                f"{p} was recorded under calibration {wp.calibration_id}, but the arm now uses "
                f"{expected_calibration}. Re-record the waypoints (secondlook waypoints record ...) "
                "or restore the matching calibration file.")
        if wp.unit != unit:
            raise WaypointError(f"{p} stores {wp.unit} units, the arm uses {unit}")
        return wp

    def get(self, name: str) -> list[float]:
        if name not in self.poses:
            raise WaypointError(f"waypoint {name!r} not recorded in {self.path} "
                                f"(have: {', '.join(self.poses) or 'none'}); secondlook waypoints record {name}")
        q = self.poses[name]["q"]
        if len(q) != 6:
            raise WaypointError(f"waypoint {name!r} has {len(q)} values, expected 6")
        return [float(v) for v in q]

    def set(self, name: str, q: list[float], note: str = "") -> None:
        self.poses[name] = {"q": [round(float(v), 3) for v in q], "recorded": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "note": note}

    def missing(self, mode: str, bins: int = 2, review: str = "review", flow: str = "direct",
                park: str = "home") -> list[str]:
        bins_wp = ((f"above_{review}", f"drop_{review}") if bins == 3 else ())
        if flow == "station":                      # no inspect pose: the brick is looked at on the station
            need = ("home", park) + SCRIPTED + ("above_good", "drop_good", "above_bad", "drop_bad") + bins_wp
            return list(dict.fromkeys(n for n in need if n not in self.poses))
        need = REQUIRED + (SCRIPTED if mode == "scripted" else ()) + bins_wp
        return [n for n in need if n not in self.poses]

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump({"calibration_id": self.calibration_id, "unit": self.unit, "poses": self.poses},
                              sort_keys=False, default_flow_style=None)
        self.path.write_text("# Recorded by `secondlook waypoints record`. Values in robot units.\n" + text)
