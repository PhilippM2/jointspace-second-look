"""Shared test setup."""
import os

# Tests read a frozen copy of the shipped config, never the live config/cell.yaml: legitimate on-site edits
# (camera size, ROI, gripper calibration, ladder level) must not break them. Set before secondlook is imported;
# subprocesses (`python -m secondlook ...`) inherit it.
os.environ["SECONDLOOK_CONFIG"] = "tests/fixtures/cell.yaml"

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _no_host_rapl(monkeypatch):
    """Tests never read this laptop's RAPL counter. Once it is readable (scripts/udev/60-secondlook-rapl.rules),
    every real-time mock run would first measure a 30 s idle baseline and the interactive tests would time out.
    A test that wants energy passes its own fake zone (cfg.energy.zone / EnergyMeter(zone))."""
    from secondlook.core import energy
    real = energy.find_package
    monkeypatch.setattr(energy, "find_package", lambda root=None: None if root is None else real(root))
