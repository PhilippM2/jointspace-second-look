"""Item 7: RUNBOOK.md dry run (every command parsed, paths checked, unattended ones run on the mock arm)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from runbook_dry import dry_run  # noqa: E402


def test_runbook_dry_run(tmp_path):
    lines = []
    cmds = dry_run(tmp_path, out=lines.append)
    ran = [c for c in cmds if c.action.startswith("run:")]
    assert len(cmds) >= 40 and len(ran) >= 10, "\n".join(lines)
