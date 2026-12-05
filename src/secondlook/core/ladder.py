"""Switch-on ladder (job B 3): config presets L0..L5, each adding to the one before.

  L0  scripted pick, side view with roll, one look per face (no re-look, no re-grasp)
  L1  + the top view
  L2  + the second look: re-look an unsure face, re-grasp a failed pick
  L3  + the policy for the pick
  L4  + staged flow, bottom look, brick-only inspection (roi_mode brick on the held views)
  L5  + detect-and-pick, an alternative inspection model, the shadow twin

`secondlook ladder apply Lk` writes the level's settings into cell.yaml (comments kept; validated before it is
saved). The level of a run is read from the loaded config, never from a label: the highest level whose settings
all hold. A level is passed when ten bricks in a row run without error in one run (no ABORTED or LOST brick,
no operator stop, no camera-moved stop); the pass is stored with its time, run and source (table ladder_passes).
Demo at the highest level passed on the real arm.

L5 cannot be applied: detect-and-pick and the shadow twin were not built (ONSITE_TODO #37, #38).

flow: station has its own two levels (the brick is inspected lying on the pick station, docs/STATION.md):
  L0  one look of the brick on the station, arm parked
  L1  + the second look: still unsure after look 1 -> pick, turn 90 degrees, set down, park, look again
`ladder apply` reads the flow from the file it edits, so `secondlook ladder apply L1` on a station config
turns the second look on (decision.max_looks: 1 -> 2) and nothing else.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

LEVELS = ["L0", "L1", "L2", "L3", "L4", "L5"]
WHAT = {
    "L0": "scripted pick, side view with roll, one look per face",
    "L1": "adds the top view",
    "L2": "adds the second look (re-look and re-grasp)",
    "L3": "uses the policy for the pick",
    "L4": "adds staged flow, bottom look and brick-only inspection",
    "L5": "adds detect-and-pick, an alternative inspection model and the shadow twin",
}
# settings each level adds (later levels override earlier ones); views.<name>.<key> for one view
ADDS: dict[str, dict[str, Any]] = {
    "L0": {"pick.mode": "scripted", "flow": "direct", "views.top.enabled": False, "views.side.enabled": True,
           "views.bottom.enabled": False, "views.side.roi_mode": "fixed", "decision.max_relooks_per_face": 0,
           "decision.max_regrasps": 0, "inspection.model": "patchcore",
           "decision.require_faces": 2, "decision.max_looks": 2},           # front, back: one look each
    "L1": {"views.top.enabled": True, "decision.require_faces": 3, "decision.max_looks": 3},   # + studs
    "L2": {"decision.max_relooks_per_face": 2, "decision.max_regrasps": 2, "decision.max_looks": 4},
    "L3": {"pick.mode": "policy"},
    "L4": {"flow": "staged", "views.bottom.enabled": True, "views.side.roi_mode": "brick",
           "views.bottom.roi_mode": "brick", "decision.require_faces": 4, "decision.max_looks": 5},
    "L5": {"inspection.model": "anomaly_dino"},
}
NOT_BUILT = {"L5": ["detect-and-pick (ONSITE_TODO #37)", "shadow twin (ONSITE_TODO #38)"]}
STATION_WHAT = {
    "L0": "station: one look of the brick on the pick station, arm parked",
    "L1": "station: + second look when unsure (pick, turn 90 deg, set down, look again)",
}
STATION_ADDS: dict[str, dict[str, Any]] = {
    "L0": {"flow": "station", "pick.mode": "scripted", "views.top.enabled": False, "views.side.enabled": True,
           "views.bottom.enabled": False, "views.side.when": "before_pick", "views.side.roi_mode": "fixed",
           "decision.max_looks": 1, "decision.require_faces": 1, "decision.max_relooks_per_face": 0,
           "decision.max_regrasps": 0, "decision.roll_deg": 90.0, "inspection.model": "patchcore"},
    "L1": {"decision.max_looks": 2},
}


def describe(level: str, flow: str = "direct") -> str:
    if flow == "station":
        return STATION_WHAT.get(level, f"not defined for flow: station (levels {', '.join(STATION_ADDS)})")
    return WHAT[level]


def not_built(level: str, flow: str = "direct") -> Optional[list[str]]:
    if flow == "station":
        return None if level in STATION_ADDS else [f"not defined for flow: station"]
    return NOT_BUILT.get(level)
PASS_BRICKS = 10


class LadderError(ValueError):
    pass


def settings(level: str, flow: str = "direct") -> dict[str, Any]:
    if level not in LEVELS:
        raise LadderError(f"unknown level {level!r}; levels: {', '.join(LEVELS)}")
    adds = STATION_ADDS if flow == "station" else ADDS
    if level not in adds:
        raise LadderError(f"{level} is not defined for flow: station; its levels are {', '.join(adds)} "
                          "(L1 = second look)")
    out: dict[str, Any] = {}
    for lv in LEVELS[: LEVELS.index(level) + 1]:
        out.update(adds[lv])
    return out


def _get(cfg: Any, path: str) -> tuple[bool, Any]:
    """(exists, value) of a dotted path in a loaded CellConfig."""
    parts = path.split(".")
    if parts[0] == "views":
        v = next((x for x in cfg.views if x.name == parts[1]), None)
        return (False, None) if v is None else (True, getattr(v, parts[2]))
    obj = cfg
    for p in parts:
        obj = getattr(obj, p)
    return True, obj


def holds(cfg: Any, level: str) -> list[str]:
    """Settings of `level` the config does not have (empty: the config is at least at this level).
    A view the config does not have counts as disabled."""
    if cfg.flow == "station" and level not in STATION_ADDS:
        return [f"{level}: not defined for flow: station"]
    if cfg.flow != "station" and level in NOT_BUILT:
        return [f"{x}: not built" for x in NOT_BUILT[level]]
    bad = []
    for path, want in settings(level, cfg.flow).items():
        ok, have = _get(cfg, path)
        if not ok:
            if path.endswith(".enabled") and want is False:
                continue
            bad.append(f"{path}: the config has no such view")
        elif have != want:
            bad.append(f"{path}: {have!r}, level needs {want!r}")
    return bad


def detect(cfg: Any) -> Optional[str]:
    """Highest level whose settings all hold, or None (a config outside the ladder)."""
    best = None
    for lv in LEVELS:                     # each level's settings are cumulative: check every level on its own
        if not holds(cfg, lv):
            best = lv
    return best


def edit_text(text: str, level: str) -> tuple[str, list[str]]:
    from .yaml_edit import set_section_key, set_top_key, set_view_key
    import yaml
    from .config import parse_config
    doc = yaml.safe_load(text) or {}
    cur = parse_config(doc, "<cell.yaml>")             # effective values, defaults included
    if cur.flow != "station" and level in NOT_BUILT:
        raise LadderError(f"{level} cannot be applied: not built: {', '.join(NOT_BUILT[level])}. "
                          f"The highest level that can be applied is {LEVELS[LEVELS.index(level) - 1]}.")
    names = {v.get("name") for v in doc.get("views") or []}
    changes = []
    for path, want in settings(level, cur.flow).items():
        parts = path.split(".")
        if parts[0] == "views" and parts[1] not in names:
            if parts[2] == "enabled" and want is False:
                continue
            raise LadderError(f"{level} needs views.{parts[1]} ({parts[2]}: {want!r}), and this cell.yaml has no "
                              f"view {parts[1]!r}")
        have = _get(cur, path)[1]
        if have == want:
            continue
        if parts[0] == "views":
            text = set_view_key(text, parts[1], parts[2], want)
        elif len(parts) == 1:
            text = set_top_key(text, parts[0], want)
        else:
            text = set_section_key(text, parts[0], parts[1], want)
        changes.append(f"{path}: {have!r} -> {want!r}")
    return text, changes


def apply(config_path: str | Path, level: str) -> list[str]:
    """Write the level into the file; validated before saving. Returns the changes made."""
    from .config import load_config
    from .yaml_edit import update_file
    p = Path(config_path)
    changes: list[str] = []

    def edit(text: str) -> str:
        new, ch = edit_text(text, level)
        changes.extend(ch)
        return new

    def validate(text: str) -> None:
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", dir=p.parent, delete=False) as f:
            f.write(text)
        try:
            cfg = load_config(f.name)
            missing = holds(cfg, level)
            if missing:
                raise LadderError(f"after the edit the config is still not at {level}: {'; '.join(missing)}")
        finally:
            Path(f.name).unlink(missing_ok=True)
    update_file(p, edit, validate)
    return changes


# ----------------------------------------------------------------------------- passes
class Streak:
    """Counts bricks in a row without error during one run; fires once at PASS_BRICKS."""

    def __init__(self, level: Optional[str], need: int = PASS_BRICKS) -> None:
        self.level, self.need = level, need
        self.n = 0
        self.passed = False

    def brick(self, verdict: str) -> bool:
        """True exactly once: when this brick completes the pass."""
        if verdict in ("ABORTED", "LOST"):
            self.n = 0
            return False
        self.n += 1
        if self.level is not None and not self.passed and self.n >= self.need:
            self.passed = True
            return True
        return False

    def error(self) -> None:
        self.n = 0


def passes(db: str) -> list[dict]:
    import sqlite3
    if not Path(db).exists():
        return []
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM ladder_passes ORDER BY t_wall")]
    except sqlite3.OperationalError:
        return []
    finally:
        con.close()


def status_lines(cfg: Any, db: str) -> list[str]:
    cur = detect(cfg)
    ps = passes(db)
    out = [f"config {cfg.path}: level {cur or 'none (outside the ladder)'}", ""]
    for lv in LEVELS:
        mine = [p for p in ps if p["level"] == lv]
        real = [p for p in mine if p["source"] == "real"]
        last = (real or mine)[-1] if mine else None
        when = (time.strftime("%Y-%m-%d %H:%M", time.localtime(last["t_wall"])) + f" ({last['source']}, run "
                f"{last['run_id']})") if last else "not passed"
        nbl = not_built(lv, cfg.flow)
        nb = f"  NOT BUILT: {', '.join(nbl)}" if nbl else ""
        out.append(f"{'>' if lv == cur else ' '} {lv}  {describe(lv, cfg.flow):<62} {when}{nb}")
    top = highest_passed(ps, "real")
    out += ["", f"highest level passed on the real arm: {top or 'none'}  (demo at this level)"]
    return out


def highest_passed(ps: list[dict], source: str = "real") -> Optional[str]:
    got = {p["level"] for p in ps if p["source"] == source}
    best = None
    for lv in LEVELS:
        if lv not in got:
            break
        best = lv
    return best


def shown(level: Optional[str], ps: list[dict], source: Optional[str]) -> dict:
    """The level to show as current: the config's level, but never above the highest level passed (on this
    source: real, sim or mock; any source when none is given) plus one. `capped` says the config asks for more."""
    srcs = {source} if source else {p["source"] for p in ps}
    best = None
    for s in srcs:
        h = highest_passed(ps, s)
        if h is not None and (best is None or LEVELS.index(h) > LEVELS.index(best)):
            best = h
    cap = LEVELS[0] if best is None else LEVELS[min(LEVELS.index(best) + 1, len(LEVELS) - 1)]
    cur = None if level is None else (level if LEVELS.index(level) <= LEVELS.index(cap) else cap)
    return {"current": cur, "config": level, "capped": cur != level, "highest_passed": best, "cap": cap,
            "source": source}
