"""`eval sort` and `eval policy`: scored trials that follow a trial plan.

eval sort   : the full cycle per trial; the operator places the named brick on the named cell,
              ground truth from the plan is stored with the result.
eval policy : pick-and-present only, per policy checkpoint (with its demo count); success means the
              side view saw the brick for present_seen_s and the grasp check did not report empty.

With --arm mock both are simulated and every record carries source = "mock". The mock
policy success model (MOCK_POLICY) is a placeholder that exists only so the report and
dashboard can be exercised; its numbers are invented and are always labelled MOCK DATA.
"""
from __future__ import annotations

import random
import sqlite3
import time
from typing import Callable, Optional

from ..core.config import CellConfig
from ..core.runner import RunOptions, new_run_id, run
from .plan import Trial, load_plan

# MOCK ONLY: invented success probabilities per demo count, and a penalty for unseen cells.
# invented per-scenario factors (mock only, labelled MOCK DATA)
MOCK_POLICY = {"base": {25: 0.55, 50: 0.75, 100: 0.88}, "unseen_factor": 0.8,
               "scenario_factor": {"plain": 1.0, "container": 0.7, "multi": 0.9, "distractor": 0.85,
                                   "surface": 0.9, "foreign_item": 0.8, "tilted": 0.75, "occluded": 0.7},
               "seconds": (6.0, 14.0)}


def operator_prompt(t: Trial) -> None:
    input(f"Trial {t.trial}: place brick {t.brick_id} ({'defective, ' + t.defect_face if t.defective else 'good'}) "
          f"on cell {t.cell}" + ("" if t.scenario == "plain" else f", scenario {t.scenario}")
          + (f" ({t.note})" if t.note else "") + ", then press Enter ")


def eval_sort(cfg: CellConfig, plan_path: str, opts: RunOptions,
              prompt: Optional[Callable[[Trial], None]] = None) -> list:
    plan = load_plan(plan_path)
    opts.kind, opts.bricks = "eval_sort", len(plan)
    if opts.arm == "mock":
        opts.plan_faces = [t.defect_face if t.defective else None for t in plan]
        opts.plan_scenarios = [t.scenario for t in plan]
        prompt = prompt or (lambda t: None)
    else:
        prompt = prompt or operator_prompt
    opts.notes = (opts.notes or "") + f" plan={plan_path}"

    def info(i: int) -> dict:
        t = plan[i]
        prompt(t)
        return {"brick_id": t.brick_id, "position_cell": t.cell, "seen_position": t.seen,
                "truth_defective": t.defective, "truth_face": t.defect_face, "scenario": t.scenario,
                "scene_note": t.note}
    return run(cfg, opts, brick_info=info)


def eval_policy(cfg: CellConfig, plan_path: str, arm_mode: str, checkpoint: str, demo_count: int,
                db: str, seed: int = 0, prompt: Optional[Callable[[Trial], None]] = None) -> list[dict]:
    from ..logging.db import connect
    plan = load_plan(plan_path)
    run_id = new_run_id()
    source = "mock" if arm_mode == "mock" else arm_mode
    con = connect(db)
    import socket
    con.execute("INSERT INTO runs (run_id, started_wall, source, arm_mode, pick_mode, policy_checkpoint, demo_count,"
                " kind, status, notes, host) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (run_id, time.time(), source, arm_mode, "policy", checkpoint, demo_count, "eval_policy", "running",
                 f"plan={plan_path}", socket.gethostname()))
    con.commit()
    results = []
    arm = None
    closers: list = []
    try:
        if arm_mode == "mock":
            rng = random.Random(seed * 1000 + demo_count)
            base = MOCK_POLICY["base"].get(demo_count)
            if base is None:
                raise ValueError(f"mock policy has rates only for demo counts {sorted(MOCK_POLICY['base'])}")
        else:
            from ..arm.factory import build_arm
            cfg.pick.mode = "policy"
            arm = build_arm(cfg, arm_mode, "policy", None, closers)
            prompt = prompt or operator_prompt
        for t in plan:
            if arm_mode == "mock":
                p = base * (1.0 if t.seen else MOCK_POLICY["unseen_factor"]) \
                    * MOCK_POLICY["scenario_factor"].get(t.scenario, 1.0)
                ok = rng.random() < p
                dur = rng.uniform(*MOCK_POLICY["seconds"])
                failure = None if ok else "mock failure"
            else:
                prompt(t)
                t0 = time.monotonic()
                failure = None
                try:
                    arm.home()
                    arm.policy.run_until_presented(arm)
                    grasp = arm.grasp_check()
                    ok = arm.policy.presence.reached and grasp != "empty"
                    if not arm.policy.presence.reached:
                        failure = "not presented in time"
                    elif grasp == "empty":
                        failure = "empty grasp"
                except Exception as e:  # noqa: BLE001 - one failed trial is a result
                    ok, failure = False, f"{type(e).__name__}: {e}"
                    arm.hold()
                dur = time.monotonic() - t0
                arm.gripper(cfg.arm.gripper.open, "release")
                arm.home()
            rec = {"trial": t.trial, "brick_id": t.brick_id, "cell": t.cell, "seen": t.seen, "success": ok,
                   "duration_s": dur, "failure": failure, "scenario": t.scenario, "note": t.note}
            results.append(rec)
            con.execute("INSERT OR REPLACE INTO policy_trials (run_id, trial, brick_id, checkpoint, demo_count, cell, "
                        "seen, success, duration_s, failure, source, t_wall, scenario, scene_note) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (run_id, t.trial, t.brick_id, checkpoint, demo_count, t.cell, int(t.seen), int(ok), dur,
                         failure, source, time.time(), t.scenario, t.note))
            con.commit()
        con.execute("UPDATE runs SET finished_wall=?, status='finished' WHERE run_id=?", (time.time(), run_id))
    finally:
        con.commit()
        con.close()
        for c in closers:
            c()
    return results


def latest_runs(db: str, kind: str) -> list[sqlite3.Row]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    return con.execute("SELECT * FROM runs WHERE kind=? ORDER BY started_wall DESC", (kind,)).fetchall()
