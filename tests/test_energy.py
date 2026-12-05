"""Energy per brick: RAPL package counter, idle baseline before the run, net per brick, "not measured" otherwise."""
import os
import sqlite3
import threading
import time

import pytest

from secondlook.core.config import load_config
from secondlook.core.energy import BrickEnergy, EnergyMeter, find_package
from secondlook.core.events import ListSink
from secondlook.core.runner import RunOptions, run


def zone(tmp_path, uj=1000, max_uj=2**32):
    z = tmp_path / "powercap" / "intel-rapl:0"
    z.mkdir(parents=True)
    (z / "name").write_text("package-0\n")
    (z / "energy_uj").write_text(str(uj))
    (z / "max_energy_range_uj").write_text(str(max_uj))
    (tmp_path / "powercap" / "intel-rapl:0:0").mkdir()          # a subzone (core): not the package
    return z


def test_finds_the_package_zone(tmp_path):
    z = zone(tmp_path)
    assert find_package(tmp_path / "powercap") == z
    assert find_package(tmp_path / "nothing") is None


def test_wraparound_and_unreadable(tmp_path):
    z = zone(tmp_path, max_uj=1_000_000)
    m = EnergyMeter(z)
    assert m.readable and m.delta_j(900_000, 100_000) == pytest.approx(0.2)    # wrapped once
    os.chmod(z / "energy_uj", 0)
    try:
        m2 = EnergyMeter(z)
        assert not m2.readable and "root only" in m2.why
        be = BrickEnergy(m2, None)
        be.start()
        assert be.stop() == (None, None)
    finally:
        os.chmod(z / "energy_uj", 0o644)


def test_net_subtracts_the_baseline(tmp_path):
    z = zone(tmp_path, uj=0)
    t = [0.0]
    m = EnergyMeter(z, clock=lambda: t[0])

    def idle(s):                                   # 8 W for the baseline window
        t[0] += s
        (z / "energy_uj").write_text(str(int(8e6 * t[0])))
    base = m.baseline_w(30, sleep=idle)
    assert base == pytest.approx(8.0)
    be = BrickEnergy(m, base)
    be.start()
    t[0] += 5.0                                    # a 5 s cycle at 20 W
    (z / "energy_uj").write_text(str(int(8e6 * 30 + 20e6 * 5)))
    gross, net = be.stop()
    assert gross == pytest.approx(100.0) and net == pytest.approx(60.0)


class PowerSim:
    """Writes energy_uj like a package drawing `idle_w`, then `busy_w` once the baseline was taken."""

    def __init__(self, z, idle_w=10.0, busy_w=25.0):
        self.z, self.w, self.busy_w, self.e, self.stop = z, idle_w, busy_w, 0.0, False
        self.t = time.monotonic()
        self.th = threading.Thread(target=self.loop, daemon=True)
        self.th.start()

    def loop(self):
        while not self.stop:
            now = time.monotonic()
            self.e += self.w * (now - self.t) * 1e6
            self.t = now
            tmp = self.z / "energy_uj.tmp"                  # atomic, like the kernel's counter: no half-written file
            tmp.write_text(str(int(self.e)))
            tmp.replace(self.z / "energy_uj")
            time.sleep(0.005)

    def put(self, ev):                              # event sink: switch to busy after the baseline
        if ev.type == "energy_baseline":
            self.w = self.busy_w


def test_realtime_run_stores_energy_per_brick_and_the_report_shows_the_median(tmp_path):
    z = zone(tmp_path, uj=0)
    cfg = load_config("config/cell.yaml")
    cfg.logging.db, cfg.logging.media_dir = str(tmp_path / "e.db"), str(tmp_path / "m")
    cfg.energy.zone, cfg.energy.baseline_s = str(z), 0.6
    cfg.mock.time_scale = 0.05
    cfg.camera_check.enabled = False
    sim = PowerSim(z)
    sink = ListSink()
    try:
        recs = run(cfg, RunOptions(arm="mock", bricks=3, realtime=True, publish=False, db=cfg.logging.db,
                                   quiet=True, control=False), extra_sinks=[sink, sim])
    finally:
        sim.stop = True
    base = next(e.data for e in sink.events if e.type == "energy_baseline")
    assert base["measured"] and base["baseline_w"] == pytest.approx(10.0, rel=0.15)
    for r in recs:
        assert r.energy_j is not None and r.energy_net_j == pytest.approx(r.energy_j * 15 / 25, rel=0.25)
    con = sqlite3.connect(cfg.logging.db)
    rows = con.execute("SELECT energy_j, energy_net_j FROM bricks").fetchall()
    assert len(rows) == 3 and all(a is not None and b is not None for a, b in rows)
    assert con.execute("SELECT energy_baseline_w FROM runs").fetchone()[0] == pytest.approx(10.0, rel=0.15)
    from secondlook.eval.report import energy_summary
    con.row_factory = sqlite3.Row
    line = energy_summary([dict(b) for b in con.execute("SELECT * FROM bricks")], con.execute("SELECT * FROM runs").fetchone())
    assert line.startswith("median ") and "idle baseline" in line


def test_simulated_time_is_not_measured(tmp_path):
    z = zone(tmp_path)
    cfg = load_config("config/cell.yaml")
    cfg.logging.db, cfg.logging.media_dir = str(tmp_path / "s.db"), str(tmp_path / "m")
    cfg.energy.zone = str(z)
    sink = ListSink()
    t0 = time.monotonic()
    recs = run(cfg, RunOptions(arm="mock", bricks=2, publish=False, db=cfg.logging.db, quiet=True, control=False),
               extra_sinks=[sink])
    assert time.monotonic() - t0 < 10                        # no 30 s baseline for a simulated-time run
    base = next(e.data for e in sink.events if e.type == "energy_baseline")
    assert not base["measured"] and "simulated time" in base["why"]
    assert all(r.energy_j is None and r.energy_net_j is None for r in recs)
    from secondlook.dash.server import make_app
    app = make_app(cfg, subscribe=False)
    for ev in sink.events:
        app.state.ingest(ev)
    k = app.state.dash.snapshot()["kpis"]["energy"]
    assert k["median_net_j"] is None and "simulated time" in k["why"]


# ---- dashboard: the reason "not measured" before any run, and the udev rule that fixes the root-only counter

def _state(monkeypatch, why):
    from secondlook.core.config import load_config
    from secondlook.dash import server
    monkeypatch.setattr(server, "energy_status", lambda: why)
    return server.DashState(load_config("config/cell.sim.yaml"))


def test_dashboard_says_why_energy_is_not_measured_before_any_run(monkeypatch):
    st = _state(monkeypatch, "/sys/class/powercap/intel-rapl:0/energy_uj is readable by root only (one-time fix)")
    e = st.kpis_unlocked()["energy"]
    assert e["median_net_j"] is None and "root only" in e["why"]


def test_dashboard_says_no_run_loaded_when_the_counter_is_readable(monkeypatch):
    e = _state(monkeypatch, "").kpis_unlocked()["energy"]
    assert e["why"] == "no run loaded"


def test_a_run_with_energy_readings_has_no_reason(monkeypatch):
    st = _state(monkeypatch, "root only")
    st.run = {"run_id": "r1", "energy": {"baseline_w": 4.0, "why": ""}}
    st.bricks.append({"verdict": "GOOD", "cycle_s": 9.0, "energy_j": 50.0, "energy_net_j": 14.0})
    e = st.kpis_unlocked()["energy"]
    assert e["median_net_j"] == 14.0 and e["why"] == ""


def test_the_runs_own_reason_wins(monkeypatch):
    st = _state(monkeypatch, "")
    st.run = {"run_id": "r1", "energy": {"why": "simulated time: energy not measured"}}
    assert st.kpis_unlocked()["energy"]["why"].startswith("simulated time")


def test_energy_status_reports_the_real_meter(monkeypatch):
    from secondlook.core import energy
    from secondlook.dash import server
    monkeypatch.setattr(energy, "find_package", lambda: None)
    assert server.energy_status() == "no RAPL powercap zone on this machine"


def test_udev_rule_opens_only_energy_uj_of_every_rapl_zone():
    rule = [ln for ln in open("scripts/udev/60-secondlook-rapl.rules") if ln.strip() and not ln.startswith("#")]
    assert len(rule) == 1
    r = rule[0]
    assert 'SUBSYSTEM=="powercap"' in r and 'KERNEL=="intel-rapl*"' in r and 'ACTION=="add"' in r
    assert 'RUN+="/bin/chmod 0444 /sys%p/energy_uj"' in r
    assert "sudo" not in r
