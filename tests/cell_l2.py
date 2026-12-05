"""The spec-default cell for tests written against it: tests/fixtures/cell.yaml raised to ladder level L2 (top and
side views, re-looks, re-grasps). The shipped tests/fixtures/cell.yaml starts at L0 (switch-on ladder, RUNBOOK 4d);
tests of the L2 behaviour use this copy, made with the same `ladder apply` edit as the CLI."""
import tempfile
from pathlib import Path

from secondlook.core import ladder

_text, _ = ladder.edit_text(Path("tests/fixtures/cell.yaml").read_text(), "L2")
CELL = str(Path(tempfile.mkdtemp(prefix="cell_l2_")) / "cell.yaml")
Path(CELL).write_text(_text)
