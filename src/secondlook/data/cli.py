"""`secondlook dataset check`."""
from __future__ import annotations

import argparse

from ..cli import command


@command
def add_dataset(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("dataset", help="demo dataset tools (check before training)")
    ds = p.add_subparsers(dest="ds_cmd", required=True)
    c = ds.add_parser("check", help="list bad episodes (keep/drop with the reason); deletes nothing")
    c.add_argument("roots", nargs="+", help="LeRobot dataset directories (with meta/info.json)")
    c.add_argument("--episodes", help="a:b range of episode indices (default: all)")
    c.add_argument("--python", help="Physical AI Studio's Python (reads parquet; default studio.python)")
    c.add_argument("--json", help="also write the verdicts here (default: dataset_check.json next to the "
                                  "database, which the website's Training page reads)")

    def run(a: argparse.Namespace) -> int:
        from ..core.config import load_config
        from .dscheck import run_check
        from pathlib import Path
        py, out = a.python, a.json
        try:
            cfg = load_config(a.config)
            py = py or cfg.studio.python
            if not out and Path(cfg.logging.db).parent.is_dir():
                out = str(Path(cfg.logging.db).parent / "dataset_check.json")
        except Exception:  # noqa: BLE001 - no config: the default path, no saved copy
            pass
        verdicts = run_check(a.roots, py, a.episodes, json_out=out)
        return 0 if verdicts else 1
    c.set_defaults(func=run)
