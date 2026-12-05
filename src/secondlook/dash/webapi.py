"""Read-only endpoints for the website (web/), next to the live state in server.py.

Nothing here moves the arm or changes a file: every handler reads the config, the database or files on disk.
Controls go through /api/control (server.py), the same channel and checks as the buttons.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter

from ..core.config import CellConfig


def _con(db: str) -> Optional[sqlite3.Connection]:
    if not Path(db).is_file():
        return None
    con = sqlite3.connect(db, timeout=2)
    con.row_factory = sqlite3.Row
    return con


def _q(con: Optional[sqlite3.Connection], sql: str, args: tuple = ()) -> list[dict]:
    if con is None:
        return []
    try:
        return [dict(r) for r in con.execute(sql, args)]
    except sqlite3.Error:
        return []


def router(cfg: CellConfig) -> APIRouter:
    r = APIRouter(prefix="/api")
    db = cfg.logging.db

    @r.get("/meta")
    def meta() -> dict:
        from ..core import ladder
        from ..core.control import COMMANDS
        views = [{"name": v.name, "when": v.when, "enabled": v.enabled, "faces": v.faces, "device": v.device,
                  "precision": v.precision, "model": v.model, "roi_mode": v.roi_mode} for v in cfg.views]
        d = cfg.decision
        hz, hz_src = cfg.arm.control_hz, "arm.control_hz"
        if cfg.pick.mode == "policy" and cfg.pick.policy_export:
            try:                                       # the loop runs at the export's fps when the policy loads
                from ..arm.export import validate
                fps = validate(cfg.pick.policy_export).fps
                hz, hz_src = float(fps or 30.0), "policy export"     # same default as arm/policy.py
            except Exception:  # noqa: BLE001 - export missing or invalid: the loop would refuse it anyway
                pass
        return {"station": cfg.station, "cell": f"Joint Space · {cfg.station}", "views": views,
                "decision": {"threshold": d.threshold, "margin": d.uncertain_margin, "max_looks": d.max_looks,
                             "require_faces": d.require_faces, "max_relooks_per_face": d.max_relooks_per_face,
                             "max_regrasps": d.max_regrasps, "rule": d.rule},
                "bins": cfg.bins, "flow": cfg.flow, "pick": {"mode": cfg.pick.mode, "device": cfg.pick.policy_device},
                "inspection_model": cfg.inspection.model, "control_hz": hz, "control_hz_source": hz_src,
                "level": ladder.detect(cfg), "commands": list(COMMANDS)}

    @r.get("/ladder")
    def ladder_state(source: Optional[str] = None, level: Optional[str] = None) -> dict:
        """level: the running config's level (from the run); default this server's config."""
        from ..core import ladder
        ps = ladder.passes(db)
        lv = level if level in ladder.LEVELS else ladder.detect(cfg)
        return {"level": lv, "shown": ladder.shown(lv, ps, source), "levels": [
            {"level": lv, "what": ladder.describe(lv, cfg.flow), "not_built": ladder.not_built(lv, cfg.flow),
             "passes": [p for p in ps if p["level"] == lv]} for lv in ladder.LEVELS],
            "highest_real": ladder.highest_passed(ps, "real"), "need": ladder.PASS_BRICKS}

    @r.get("/history")
    def history() -> dict:
        from ..eval import milestones as M
        ms = M.rows(db)
        return {"measures": [{"key": k, "label": lab, "unit": u, **M.change(ms, k)} for k, lab, u in M.MEASURES],
                "milestones": [{"name": m["name"], "t_wall": m["t_wall"], "git_commit": m["git_commit"],
                                "host": m["host"], "values": m["values"],
                                "busy": m["snapshot"].get("busy") or {},
                                "source": (m["snapshot"].get("run") or {}).get("source"),
                                "not_measured": m["snapshot"].get("not_measured") or {}} for m in ms]}

    @r.get("/runs")
    def runs() -> dict:
        con = _con(db)
        rows = _q(con, "SELECT run_id, started_wall, source, kind, status, arm_mode, pick_mode FROM runs "
                       "ORDER BY started_wall DESC LIMIT 50")
        if con:
            con.close()
        return {"runs": rows}

    @r.get("/bricks")
    def bricks(run_id: Optional[str] = None) -> dict:
        """Bricks of one run (default: the latest run that has bricks), oldest first."""
        con = _con(db)
        if run_id is None:
            last = _q(con, "SELECT run_id FROM bricks ORDER BY t_wall DESC LIMIT 1")
            run_id = last[0]["run_id"] if last else None
        rows = _q(con, "SELECT brick, verdict, max_score, cycle_s FROM bricks WHERE run_id=? ORDER BY brick", (run_id,))
        src = _q(con, "SELECT source FROM runs WHERE run_id=?", (run_id,))
        if con:
            con.close()
        return {"run_id": run_id, "source": src[0]["source"] if src else None, "bricks": rows}

    @r.get("/brick/{n}")
    def brick(n: int, run_id: Optional[str] = None) -> dict:
        """One stored brick: its row, every look, and the time per stage."""
        con = _con(db)
        if run_id is None:
            last = _q(con, "SELECT run_id FROM bricks WHERE brick=? ORDER BY t_wall DESC LIMIT 1", (n,))
            run_id = last[0]["run_id"] if last else None
        row = _q(con, "SELECT * FROM bricks WHERE run_id=? AND brick=?", (run_id, n))
        looks = _q(con, "SELECT idx AS 'index', view, face, present, score, raw_score, threshold, latency_ms, total_ms, "
                        "crop_path, heatmap_path, grasp FROM looks WHERE run_id=? AND brick=? ORDER BY idx", (run_id, n))
        st = _q(con, "SELECT stage, duration_s FROM stage_timings WHERE run_id=? AND brick=? ORDER BY seq", (run_id, n))
        src = _q(con, "SELECT source FROM runs WHERE run_id=?", (run_id,))
        if con:
            con.close()
        if not row:
            return {"found": False, "run_id": run_id, "brick": n}
        b = row[0]
        if b.get("face_scores"):
            try:
                b["face_scores"] = json.loads(b["face_scores"])
            except ValueError:
                b["face_scores"] = None
        for lk in looks:
            lk["present"] = bool(lk["present"]) if lk["present"] is not None else None
        b.update(found=True, looks=looks, stages=[[x["stage"], x["duration_s"]] for x in st],
                 source=src[0]["source"] if src else None)     # mock / sim / real: the page labels mock data
        return b

    @r.get("/models")
    def models() -> dict:
        """Inspection model per enabled view, from its metadata.json (what was trained, how it was set)."""
        out = []
        for v in cfg.views:
            if not v.enabled:
                continue
            d = Path(v.model) if v.model else Path("models") / v.name
            md: dict = {}
            if (d / "metadata.json").is_file():
                try:
                    md = json.loads((d / "metadata.json").read_text())
                except ValueError:
                    md = {}
            ti, cal, val = md.get("train_info") or {}, md.get("calibration") or {}, md.get("validation") or {}
            at = val.get("at_threshold") or {}
            out.append({"view": v.name, "dir": str(d), "found": bool(md), "device": v.device, "precision": v.precision,
                        "kind": cfg.inspection.model, "backbone": ti.get("backbone"), "size": ti.get("size"),
                        "roi_mode": md.get("roi_mode") or v.roi_mode, "n_train": ti.get("n_train"),
                        "threshold_raw": cal.get("threshold"), "margin_norm": cal.get("margin_norm"),
                        "calibration": cal.get("method"), "synthetic_defects": md.get("synthetic_defects"),
                        "created": md.get("created"),
                        "validation": {"n_good": val.get("n_good"), "n_defect": val.get("n_defect"),
                                       "missed": at.get("fn"), "false_rejects": at.get("fp"),
                                       "auroc": val.get("auroc")} if val else None,
                        "data": (md.get("data") or {}).get("counts")})
        return {"models": out}

    @r.get("/placement")
    def placement() -> dict:
        """Placement advice per view from the latest benchmark session (same rule as `inspect bench`:
        the lowest p95 among non-sustained rows of the model's precision, concurrent rows first)."""
        from .server import bench_rows
        rows = bench_rows(db)
        out = []
        for v in cfg.views:
            if not v.enabled:
                continue
            vr = [x for x in rows if x["view"] == v.name]
            if not vr:
                out.append({"view": v.name, "device": v.device, "precision": v.precision, "rows": [],
                            "advice": None, "why": "no benchmark for this view (`secondlook inspect bench`)"})
                continue
            ok = [x for x in vr if x["precision"] == v.precision and x["p95_ms"] is not None and x["mode"] != "sustained"
                  and not (x.get("notes") or "").startswith("FAILED")]
            pool = [x for x in ok if x["mode"] == "concurrent"] or ok
            best = min(pool, key=lambda x: x["p95_ms"]) if pool else None
            cur = next((x for x in pool if x["device"] == v.device), None)
            keep = best is not None and best["device"] == v.device
            out.append({"view": v.name, "device": v.device, "precision": v.precision, "session": vr[0].get("session"),
                        "rows": [{k: x.get(k) for k in ("device", "device_name", "precision", "mode", "median_ms",
                                                         "p95_ms", "p99_ms", "energy_j", "peak_temp_c")} for x in vr],
                        "best": {k: best.get(k) for k in ("device", "device_name", "mode", "median_ms", "p95_ms")} if best else None,
                        "current": {k: cur.get(k) for k in ("device", "mode", "median_ms", "p95_ms")} if cur else None,
                        "advice": None if best is None else ("keep" if keep else "move")})
        return {"views": out}

    @r.get("/loadbench")
    def loadbench() -> dict:
        """Loop timing under load (`secondlook loadbench`): the latest result per case label."""
        con = _con(db)
        rows = _q(con, "SELECT label, t_wall, json FROM loop_timing WHERE kind='loadbench' ORDER BY t_wall DESC LIMIT 40")
        runs_ = _q(con, "SELECT run_id, t_wall, json FROM loop_timing WHERE kind='run' ORDER BY t_wall DESC LIMIT 1")
        if con:
            con.close()
        seen: dict = {}
        for x in rows:
            if x["label"] not in seen:
                try:
                    seen[x["label"]] = {"label": x["label"], "t_wall": x["t_wall"], **json.loads(x["json"])}
                except ValueError:
                    pass
        last_run = None
        if runs_:
            try:
                last_run = {"run_id": runs_[0]["run_id"], "t_wall": runs_[0]["t_wall"], **json.loads(runs_[0]["json"])}
            except ValueError:
                last_run = None
        return {"cases": sorted(seen.values(), key=lambda c: c["t_wall"]), "last_run": last_run}

    @r.get("/analytics")
    def analytics() -> dict:
        """Sorting accuracy per run (bricks with ground truth, Wilson 95 %), the latest run with ground truth
        (for truth against bin), and pick success per scenario from the latest policy evaluation."""
        from ..core.bins import flagged, outcomes
        from ..eval.stats import wilson
        con = _con(db)
        runs_ = _q(con, "SELECT run_id, started_wall, source, kind FROM runs ORDER BY started_wall")
        per = []
        for ru in runs_:
            bs = _q(con, "SELECT brick, verdict, truth_defective, truth_face, scenario FROM bricks WHERE run_id=? AND "
                         "truth_defective IS NOT NULL AND verdict IN ('GOOD','DEFECTIVE','REVIEW')", (ru["run_id"],))
            if not bs:
                continue
            ok = sum(flagged(b["verdict"]) == bool(b["truth_defective"]) for b in bs)
            o = outcomes([{**b, "truth_defective": bool(b["truth_defective"])} for b in bs])
            per.append({**ru, "accuracy": wilson(ok, len(bs)).as_dict(), "escaped": o["escaped"].as_dict(),
                        "false_reject": o["false_reject"].as_dict(), "review": o["review"].as_dict()})
        last = per[-1]["run_id"] if per else None
        last_bricks = _q(con, "SELECT brick, verdict, truth_defective, truth_face, scenario, max_score FROM bricks "
                              "WHERE run_id=? AND truth_defective IS NOT NULL", (last,)) if last else []
        prow = _q(con, "SELECT p.scenario, p.success, p.source FROM policy_trials p WHERE p.run_id IN (SELECT run_id "
                       "FROM runs r WHERE r.kind='eval_policy' AND r.started_wall = (SELECT MAX(started_wall) FROM runs r2 "
                       "WHERE r2.kind='eval_policy' AND r2.demo_count = r.demo_count AND "
                       "r2.policy_checkpoint = r.policy_checkpoint))")
        if con:
            con.close()
        scen: dict = {}
        for p_ in prow:
            k = p_["scenario"] or "plain"
            scen.setdefault(k, [0, 0])
            scen[k][0] += bool(p_["success"])
            scen[k][1] += 1
        return {"runs": per[-12:], "last_truth_run": last,
                "last_truth_bricks": [{**b, "truth_defective": bool(b["truth_defective"])} for b in last_bricks],
                "pick": [{"scenario": k, **wilson(v[0], v[1]).as_dict()} for k, v in scen.items()],
                "pick_mock": any(p_["source"] == "mock" for p_ in prow)}

    @r.get("/inspect_status")
    def inspect_status() -> dict:
        """`inspect all`: running / done / failed / stopped, view, step, elapsed time, final metrics."""
        from ..inspect_train.status import read_status
        return read_status(db)

    @r.get("/training")
    def training() -> dict:
        """Training ledger (`studio train` .. `eval policy`), the datasets it used, the last `dataset check`
        verdicts (dataset_check.json next to the database), and policy success against demo count."""
        from ..eval import ledger
        from ..eval.stats import wilson
        led = ledger.rows(db)
        con0 = _con(db)
        for x in led:
            x.pop("payload_json", None)
            ev = _q(con0, "SELECT source FROM runs WHERE run_id=?", (x.get("eval_run_id"),)) if x.get("eval_run_id") else []
            x["eval_source"] = ev[0]["source"] if ev else None      # success measured on a mock run is labelled
            try:
                x["scenario_mix"] = json.loads(x["scenario_mix"]) if x.get("scenario_mix") else None
            except ValueError:
                pass
        if con0:
            con0.close()
        chk_path = Path(db).parent / "dataset_check.json"
        check, check_t = None, None
        if chk_path.is_file():
            try:
                check, check_t = json.loads(chk_path.read_text()), chk_path.stat().st_mtime
            except ValueError:
                check = None
        datasets: dict = {}
        for v in check or []:
            d = datasets.setdefault(v["dataset"], {"dataset": v["dataset"], "episodes": 0, "kept": 0, "dropped": 0})
            d["episodes"] += 1
            d["kept" if v["keep"] else "dropped"] += 1
        con = _con(db)
        trials = _q(con, "SELECT r.demo_count, r.policy_checkpoint, r.started_wall, p.success, p.source FROM policy_trials p "
                         "JOIN runs r ON r.run_id = p.run_id WHERE r.kind='eval_policy'")
        if con:
            con.close()
        by: dict = {}
        for t in trials:
            k = (t["policy_checkpoint"], t["demo_count"])
            by.setdefault(k, [0, 0, t["source"]])
            by[k][0] += bool(t["success"])
            by[k][1] += 1
        curve = [{"checkpoint": k[0], "demos": k[1], "source": v[2], **wilson(v[0], v[1]).as_dict()}
                 for k, v in sorted(by.items(), key=lambda kv: (kv[0][1] or 0))]
        return {"ledger": led, "check": check, "check_t": check_t, "check_path": str(chk_path),
                "datasets": list(datasets.values()), "curve": curve}

    _ = Any
    return r
