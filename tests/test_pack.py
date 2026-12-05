"""`secondlook pack`: the submission zip and PREPARED.md from git history."""
import zipfile

from secondlook.core.config import load_config
from secondlook.core.runner import RunOptions
from secondlook.eval.pack import build_pack, git_log, prepared_md
from secondlook.eval.trials import eval_sort

COMMITS = [{"short": "c3", "date": "2026-12-05T09:00:00+01:00", "subject": "fix at the event | bowl", "stat": "1 file"},
           {"short": "c2", "date": "2026-12-04T22:00:00+01:00", "subject": "on the cutoff", "stat": ""},
           {"short": "c1", "date": "2026-12-04T21:59:00+01:00", "subject": "prepared", "stat": "9 files"}]


def test_prepared_splits_at_the_cutoff():
    md = prepared_md(COMMITS, "2026-12-04 22:00+01:00", "3 files (`git status`)")
    after, before = md.split("## After the cutoff")[1].split("## Before the cutoff")
    assert "`c3`" in after and "`c2`" in after and "`c1`" not in after          # at 22:00 counts as after
    assert "`c1`" in before and "**1** commits" in md and "**2** commits" in md
    assert "fix at the event / bowl" in after and "3 files" in md


def test_git_log_reads_this_repo():
    log = git_log(".")
    assert log and all(c["date"] and c["short"] for c in log)


def test_pack_builds_missing_report_and_deck_and_zips_everything(tmp_path):
    db = str(tmp_path / "p.db")
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.camera_check.enabled = False
    eval_sort(cfg, "config/trial_plan.clutter.csv", RunOptions(arm="mock", publish=False, db=db, quiet=True))
    out = build_pack(cfg, str(tmp_path / "sub" / "s.zip"), str(tmp_path / "rep"), db=db, say=lambda s: None)
    names = zipfile.ZipFile(out).namelist()
    for want in ("README.md", "PREPARED.md", "deck.html", "report/summary.md", "report/01_sorting_accuracy.png",
                 "report/report_meta.json", "db/secondlook.sql", "db/bricks.csv", "db/runs.csv"):
        assert want in names, want
    assert (tmp_path / "sub" / "PREPARED.md").is_file()
    csv_head = zipfile.ZipFile(out).read("db/bricks.csv").decode().splitlines()
    assert csv_head[0].startswith("run_id,brick") and len(csv_head) == 6           # 5 clutter trials
