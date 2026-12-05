"""Trial plans: which brick goes where, with ground truth.

CSV columns: trial, brick_id, truth (good|defective), defect_face (blank for good), cell, seen (yes|no),
and optionally:
  scenario   plain | container | multi | distractor | surface | foreign_item | tilted | occluded (blank = plain)
  note       what exactly is on the table (e.g. "M3 screw next to the brick", "blue felt mat")
`seen` marks table cells that were used while recording demonstrations.
A foreign_item row is not a brick: truth defective (it must end in the reject bowl), defect_face blank.
Older plans with a `distractor` column still load: a non-empty distractor becomes scenario distractor.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..core.config import FACES, SCENARIOS


@dataclass
class Trial:
    trial: int
    brick_id: str
    defective: bool
    defect_face: Optional[str]
    cell: str
    seen: bool
    scenario: str = "plain"
    note: Optional[str] = None


def load_plan(path: str | Path) -> list[Trial]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"trial plan {p} not found")
    out = []
    with p.open(newline="") as f:
        rows = list(csv.DictReader(f))
    need = {"trial", "brick_id", "truth", "defect_face", "cell", "seen"}
    if not rows or not need <= set(rows[0]):
        raise ValueError(f"{p}: columns must be {', '.join(sorted(need))} (+ optional scenario, note)")
    for i, r in enumerate(rows, start=2):
        scen = (r.get("scenario") or "").strip().lower() or "plain"
        note = (r.get("note") or "").strip() or None
        dis = (r.get("distractor") or "").strip()
        if dis and dis.lower() != "none" and scen == "plain":        # legacy column
            scen, note = "distractor", note or dis
        if scen not in SCENARIOS:
            raise ValueError(f"{p}:{i}: scenario must be one of {', '.join(SCENARIOS)}, got {scen!r}")
        truth = r["truth"].strip().lower()
        if truth not in ("good", "defective"):
            raise ValueError(f"{p}:{i}: truth must be good or defective, got {r['truth']!r}")
        face = r["defect_face"].strip() or None
        if scen == "foreign_item":
            if truth != "defective" or face:
                raise ValueError(f"{p}:{i}: a foreign_item is not a brick: truth defective, defect_face blank")
        elif truth == "defective" and face not in FACES:
            raise ValueError(f"{p}:{i}: defect_face must be one of {', '.join(FACES)} for a defective brick")
        if truth == "good" and face:
            raise ValueError(f"{p}:{i}: a good brick has no defect_face")
        seen = r["seen"].strip().lower()
        if seen not in ("yes", "no"):
            raise ValueError(f"{p}:{i}: seen must be yes or no")
        out.append(Trial(int(r["trial"]), r["brick_id"].strip(), truth == "defective", face, r["cell"].strip(),
                         seen == "yes", scen, note))
    return out
