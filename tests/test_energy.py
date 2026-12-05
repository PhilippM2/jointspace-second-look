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
        assert be.stop() == (None, None, None)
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
    gross, net, noise = be.stop()
    assert gross == pytest.approx(100.0) and net == pytest.approx(60.0)
    assert noise is None                          # perfectly steady idle: no spread to measure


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
    cfg = load_config("tests/fixtures/cell.yaml")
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
    cfg = load_config("tests/fixtures/cell.yaml")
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
    assert 'SUBSYSTEM=="powercap"' in r and 'KERNEL=="intel-rapl*:*"' in r and 'ACTION=="add"' in r
    assert 'RUN+="/bin/chmod 0444 /sys%p/energy_uj"' in r
    assert "sudo" not in r



# ---- idle noise: a net that is negative or inside the idle noise is never shown as a number

def test_baseline_measures_the_spread_of_idle_power(tmp_path):
    z = zone(tmp_path, uj=0)
    t, e = [0.0], [0.0]
    m = EnergyMeter(z, clock=lambda: t[0])
    watts = iter([4.0, 6.0] * 15)                   # idle wanders 4..6 W, one value per second

    def idle(s):
        t[0] += s
        e[0] += next(watts) * s * 1e6
        (z / "energy_uj").write_text(str(int(e[0])))
    mean, sd = m.baseline(30, sleep=idle)
    assert mean == pytest.approx(5.0) and sd == pytest.approx(1.017, abs=0.01)


def test_brick_below_idle_noise_keeps_the_raw_net_and_reports_the_noise(tmp_path):
    z = zone(tmp_path, uj=0)
    t = [0.0]
    m = EnergyMeter(z, clock=lambda: t[0])
    be = BrickEnergy(m, 4.8, "", baseline_sd_w=1.0)
    be.start()
    t[0] += 9.7                                     # 9.7 s at 3.77 W: below the 4.8 W baseline
    (z / "energy_uj").write_text(str(int(36.6e6)))
    gross, net, noise = be.stop()
    assert gross == pytest.approx(36.6) and net == pytest.approx(-9.96, abs=0.01) and noise == pytest.approx(19.4)
    from secondlook.core.energy import net_shown
    assert net_shown(net, noise) == (None, True)


@pytest.mark.parametrize("net,noise,want", [
    (-10.0, None, (None, True)),                   # older rows without noise: negative is still not shown
    (-10.0, 5.0, (None, True)),
    (3.0, 5.0, (None, True)),
    (5.0, 5.0, (5.0, False)),
    (40.0, None, (40.0, False)),
    (None, 5.0, (None, False)),                    # not measured is not "below noise"
])
def test_net_shown(net, noise, want):
    from secondlook.core.energy import net_shown
    assert net_shown(net, noise) == want


def test_summarize_shows_total_and_never_a_negative_median():
    from secondlook.core.energy import summarize
    one = summarize([{"verdict": "GOOD", "energy_j": 36.6, "energy_net_j": -10.0}])
    assert one["median_gross_j"] == 36.6 and one["median_net_j"] is None and one["net_below_noise"]
    assert one["n_below_noise"] == 1
    ok = summarize([{"verdict": "GOOD", "energy_j": 90.0, "energy_net_j": 45.0, "energy_noise_j": 10.0},
                    {"verdict": "GOOD", "energy_j": 80.0, "energy_net_j": 35.0, "energy_noise_j": 10.0},
                    {"verdict": "ABORTED", "energy_j": 999.0, "energy_net_j": -50.0}])
    assert ok["median_gross_j"] == 85.0 and ok["median_net_j"] == 40.0 and not ok["net_below_noise"]
    assert ok["n_below_noise"] == 0


def test_report_line_says_below_idle_noise_with_the_total():
    from secondlook.eval.report import energy_summary
    run = {"energy_note": None, "energy_baseline_w": 4.8}
    line = energy_summary([{"verdict": "GOOD", "energy_j": 36.6, "energy_net_j": -10.0, "energy_noise_j": 19.4}], run)
    assert "total 37 J" in line and "below idle noise" in line and "-10" not in line
    line = energy_summary([{"verdict": "GOOD", "energy_j": 90.0, "energy_net_j": 45.0, "energy_noise_j": 10.0}], run)
    assert "total 90 J" in line and "45 J net of the 4.8 W idle baseline" in line


def test_dashboard_kpi_never_negative(monkeypatch):
    st = _state(monkeypatch, "")
    st.run = {"run_id": "r1", "energy": {"baseline_w": 4.8, "why": ""}}
    st.bricks.append({"verdict": "GOOD", "cycle_s": 9.7, "energy_j": 36.6, "energy_net_j": -10.0})
    e = st.kpis_unlocked()["energy"]
    assert e["median_gross_j"] == 36.6 and e["median_net_j"] is None and e["net_below_noise"] and e["why"] == ""


def test_milestone_energy_below_noise_is_not_a_number(tmp_path):
    from secondlook.eval import milestones as M
    from secondlook.logging.db import connect
    db = str(tmp_path / "m.db")
    con = connect(db)
    con.execute("INSERT INTO runs (run_id, started_wall, source, kind, status) VALUES ('r1', 1, 'mock', 'run', 'done')")
    con.execute("INSERT INTO bricks (run_id, brick, t_wall, verdict, cycle_s, energy_j, energy_net_j) "
                "VALUES ('r1', 1, 1, 'GOOD', 9.7, 36.6, -10.0)")
    con.commit()
    snap = M.snapshot(db)
    assert snap["energy"] is None and "below idle noise" in snap["not_measured"]["energy"]
    assert "total 37 J" in snap["not_measured"]["energy"]


def test_udev_pattern_matches_zones_not_the_control_types():
    """udev KERNEL matching is shell-glob style: check it against this kind of machine's powercap names."""
    import fnmatch
    import re
    rule = next(ln for ln in open("scripts/udev/60-secondlook-rapl.rules") if ln.startswith("ACTION"))
    pat = re.search(r'KERNEL=="([^"]+)"', rule).group(1)
    zones = ["intel-rapl:0", "intel-rapl:0:0", "intel-rapl:0:1", "intel-rapl:0:2", "intel-rapl:1",
             "intel-rapl-mmio:0", "intel-rapl-mmio:0:0"]
    assert all(fnmatch.fnmatchcase(z, pat) for z in zones)
    assert not any(fnmatch.fnmatchcase(c, pat) for c in ("intel-rapl", "intel-rapl-mmio"))
