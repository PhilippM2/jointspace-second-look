"""--rule and --keep-going map onto decision.rule and scenes.stop_on_failed_pick."""
import argparse

from secondlook.cli import apply_overrides, build_parser
from secondlook.core.config import load_config


def test_rule_and_keep_going_flags():
    a = build_parser().parse_args(["run", "--arm", "mock", "--rule", "legacy_max", "--keep-going"])
    cfg = load_config("tests/fixtures/cell.yaml")
    apply_overrides(cfg, a)
    assert cfg.decision.rule == "legacy_max" and cfg.scenes.stop_on_failed_pick is False
    b = build_parser().parse_args(["run", "--arm", "mock"])
    cfg2 = load_config("tests/fixtures/cell.yaml")
    apply_overrides(cfg2, b)
    assert cfg2.decision.rule == "per_face_median" and cfg2.scenes.stop_on_failed_pick is True
    assert isinstance(a, argparse.Namespace)
