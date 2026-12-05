"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _no_host_rapl(monkeypatch):
    """Tests never read this laptop's RAPL counter. Once it is readable (scripts/udev/60-secondlook-rapl.rules),
    every real-time mock run would first measure a 30 s idle baseline and the interactive tests would time out.
    A test that wants energy passes its own fake zone (cfg.energy.zone / EnergyMeter(zone))."""
    from secondlook.core import energy
    real = energy.find_package
    monkeypatch.setattr(energy, "find_package", lambda root=None: None if root is None else real(root))
