"""`secondlook sim scene <scenario>`: write a simulator scene for a trial-plan scenario."""
from __future__ import annotations

import argparse
from pathlib import Path

from ..cli import command


@command
def add_sim(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("sim", help="simulator helpers (dev only)")
    s = p.add_subparsers(dest="sim_cmd", required=True)
    sc = s.add_parser("scene", help="write the MuJoCo scene of one scenario and print the start command")
    from .scenes import SCENE_SCENARIOS
    sc.add_argument("scenario", choices=SCENE_SCENARIOS)
    sc.add_argument("--out", help="file to write (default runs/sim_<scenario>.xml)")
    sc.add_argument("--port", type=int, default=18080)

    def run(a: argparse.Namespace) -> int:
        from .scenes import scene_xml, start_command
        out = Path(a.out or f"runs/sim_{a.scenario}.xml")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(scene_xml(a.scenario))
        print(f"wrote {out}\nstart the simulator with:\n  {start_command(str(out.resolve()), a.port)}\n"
              f"then: scripts/start.sh --config config/cell.sim.yaml run --arm sim --scenario {a.scenario}")
        return 0
    sc.set_defaults(func=run)
