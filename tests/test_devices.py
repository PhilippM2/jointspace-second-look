"""Live device activity: system counters where readable without root, else our own inference time ("ours")."""
import os

from secondlook.dash.devices import DeviceSampler


def fake_sys(tmp, igpu="amdgpu", npu=True):
    s = tmp / "sys"
    h = s / "class" / "hwmon"
    for i, (name, mdeg) in enumerate([("k10temp", 61250), ("amdgpu", 48000), ("nvme", 30000)]):
        (h / f"hwmon{i}").mkdir(parents=True)
        (h / f"hwmon{i}" / "name").write_text(name + "\n")
        (h / f"hwmon{i}" / "temp1_input").write_text(f"{mdeg}\n")
    card = s / "class" / "drm" / "card1"
    (card / "device").mkdir(parents=True)
    drv = tmp / "drivers" / igpu
    drv.mkdir(parents=True)
    os.symlink(drv, card / "device" / "driver")
    if igpu == "amdgpu":
        (card / "device" / "gpu_busy_percent").write_text("37\n")
    (s / "class" / "drm" / "card1-eDP-1").mkdir()
    if npu:
        (s / "class" / "accel" / "accel0" / "device").mkdir(parents=True)
        (s / "class" / "accel" / "accel0" / "device" / "npu_busy_time_us").write_text("0\n")
    stat = tmp / "stat"
    stat.write_text("cpu  100 0 100 800 0 0 0 0 0 0\n")
    return s, stat


def test_system_counters_amd_igpu_and_npu(tmp_path):
    s, stat = fake_sys(tmp_path)
    t = [0.0]
    ds = DeviceSampler(s, stat, clock=lambda: t[0])
    first = ds.sample()
    assert first["CPU"]["busy"] is None and first["CPU"]["temp_c"] == 61.2          # busy needs two samples
    stat.write_text("cpu  250 0 250 900 0 0 0 0 0 0\n")                              # 300 busy of 400 ticks
    (s / "class/accel/accel0/device/npu_busy_time_us").write_text("250000\n")        # 0.25 s busy in 1 s
    t[0] = 1.0
    d = ds.sample()
    cpu = {k: v for k, v in d["CPU"].items() if k not in ("ours", "other")}
    assert cpu == {"busy": 0.75, "busy_src": "system", "busy_why": "", "temp_c": 61.2, "temp_why": "", "temp_src": "sensor"}
    assert 0 <= d["CPU"]["ours"] <= 0.75 and d["CPU"]["other"] == round(0.75 - d["CPU"]["ours"], 3)
    assert d["GPU"]["ours"] == 0.0 and d["GPU"]["other"] == 0.37          # nothing of ours on the iGPU: all other programs
    assert d["GPU"]["busy"] == 0.37 and d["GPU"]["busy_src"] == "system" and d["GPU"]["temp_c"] == 48.0
    assert d["NPU"]["busy"] == 0.25 and d["NPU"]["busy_src"] == "system"
    assert d["NPU"]["temp_c"] is None and d["NPU"]["temp_why"] == "no NPU sensor"


def test_intel_igpu_falls_back_to_our_inference_and_says_so(tmp_path):
    s, stat = fake_sys(tmp_path, igpu="i915", npu=False)
    t = [10.0]
    ds = DeviceSampler(s, stat, window_s=5.0, clock=lambda: t[0])
    ds.set_devices({"GPU", "CPU"})
    for k in range(10):                               # ten 100 ms looks on the GPU in the last 5 s
        ds.note_inference("GPU", 100.0, t=6.0 + k * 0.4)
    ds.note_inference("GPU", 900.0, t=1.0)            # older than the window: not counted
    d = ds.sample()
    g = d["GPU"]
    assert g["busy"] == 0.2 and g["busy_src"] == "ours" and "perf PMU, root" in g["busy_why"]
    assert g["temp_c"] == 61.2 and g["temp_src"] == "CPU package (shared with iGPU)"   # k10temp in the fake
    assert d["NPU"]["busy"] is None and d["NPU"]["busy_src"] == "none"              # nothing of ours runs there


def test_dashboard_feeds_look_latency_to_the_sampler(tmp_path):
    from secondlook.core.config import load_config
    from secondlook.core.events import ListSink
    from secondlook.core.runner import RunOptions, run
    from secondlook.dash.server import make_app
    cfg = load_config("config/cell.yaml")
    cfg.logging.db, cfg.logging.media_dir = str(tmp_path / "d.db"), str(tmp_path / "m")
    sink = ListSink()
    run(cfg, RunOptions(arm="mock", bricks=2, publish=False, db=cfg.logging.db, quiet=True, control=False),
        extra_sinks=[sink])
    app = make_app(cfg, subscribe=False)
    s, stat = fake_sys(tmp_path, igpu="i915", npu=False)
    app.state.dash.sampler = DeviceSampler(s, stat)
    for ev in sink.events:
        app.state.ingest(ev)
    smp = app.state.dash.sampler
    assert smp.used == {"CPU"} and len(smp.ours["CPU"]) >= 4                        # mock looks run "on CPU"
    assert "devices" in app.state.dash.snapshot()


def test_split_ours_and_other_programs(tmp_path):
    """The busy share splits into our inference share and the rest (other programs)."""
    t = [100.0]
    gpu = tmp_path / "class/drm/card0/device"
    gpu.mkdir(parents=True)
    (gpu / "gpu_busy_percent").write_text("90")
    drv = tmp_path / "drivers/amdgpu"
    drv.mkdir(parents=True)
    (gpu / "driver").symlink_to(drv)
    s = DeviceSampler(sys_root=tmp_path, proc_stat=tmp_path / "none", clock=lambda: t[0])
    s.set_devices({"GPU"})
    s.note_inference("GPU", 1000.0, t=99.0)                  # 1 s of our inference in the 5 s window: 20 %
    d = s.sample()["GPU"]
    assert d["busy"] == 0.9 and d["ours"] == 0.2 and d["other"] == 0.7


def _xe_gt(card, gt, name, ms):
    g = card / "device" / "tile0" / gt / "gtidle"
    g.mkdir(parents=True, exist_ok=True)
    (g / "name").write_text(name + "\n")
    (g / "idle_residency_ms").write_text(f"{ms}\n")
    return g / "idle_residency_ms"


def test_intel_xe_igpu_busy_from_idle_residency_without_root(tmp_path):
    s, stat = fake_sys(tmp_path, igpu="xe", npu=False)
    card = s / "class" / "drm" / "card1"
    rc = _xe_gt(card, "gt0", "gt0-rc", 1000)
    mc = _xe_gt(card, "gt1", "gt1-mc", 5000)                 # media GT: not used for inference
    t = [10.0]
    ds = DeviceSampler(s, stat, window_s=5.0, clock=lambda: t[0])
    assert ds.gpu_idle == [rc]
    g = ds.sample()["GPU"]
    assert g["busy"] is None and g["busy_src"] == "pending"   # first sample: no delta yet
    t[0] = 11.0                                              # 1 s later, idle 750 ms -> 25 % busy
    rc.write_text("1750\n")
    mc.write_text("5000\n")
    g = ds.sample()["GPU"]
    assert g["busy"] == 0.25 and g["busy_src"] == "system" and g["busy_why"] == ""
    assert "idle (RC6) residency" in g["busy_how"] and g["other"] == 0.25
    assert "perf PMU" not in str(g)


def test_intel_xe_idle_longer_than_wall_time_clamps_to_zero(tmp_path):
    s, stat = fake_sys(tmp_path, igpu="xe", npu=False)
    rc = _xe_gt(s / "class" / "drm" / "card1", "gt0", "gt0-rc", 0)
    t = [10.0]
    ds = DeviceSampler(s, stat, clock=lambda: t[0])
    ds.sample()
    t[0], _ = 11.0, rc.write_text("1003\n")
    assert ds.sample()["GPU"]["busy"] == 0.0


def test_intel_i915_busy_from_rc6_residency(tmp_path):
    s, stat = fake_sys(tmp_path, igpu="i915", npu=False)
    gt = s / "class" / "drm" / "card1" / "gt" / "gt0"
    gt.mkdir(parents=True)
    (gt / "rc6_residency_ms").write_text("0\n")
    t = [10.0]
    ds = DeviceSampler(s, stat, clock=lambda: t[0])
    ds.sample()
    t[0], _ = 12.0, (gt / "rc6_residency_ms").write_text("500\n")   # idle 0.5 s of 2 s -> 75 %
    g = ds.sample()["GPU"]
    assert g["busy"] == 0.75 and g["busy_src"] == "system"


def test_intel_igpu_temperature_is_the_cpu_package_labelled_shared(tmp_path):
    s, stat = fake_sys(tmp_path, igpu="xe", npu=False)
    d = DeviceSampler(s, stat).sample()
    assert d["CPU"]["temp_c"] == 61.2 and d["CPU"]["temp_src"] == "sensor"
    assert d["GPU"]["temp_c"] == 61.2 and d["GPU"]["temp_src"] == "CPU package (shared with iGPU)"
    assert d["GPU"]["temp_why"] == ""


def test_intel_igpu_without_cpu_sensor_stays_not_measured(tmp_path):
    s, stat = fake_sys(tmp_path, igpu="xe", npu=False)
    for h in (s / "class" / "hwmon").iterdir():
        (h / "temp1_input").unlink()
    g = DeviceSampler(s, stat).sample()["GPU"]
    assert g["temp_c"] is None and g["temp_src"] == "" and "no own sensor" in g["temp_why"]


def test_amd_igpu_keeps_its_own_sensor(tmp_path):
    s, stat = fake_sys(tmp_path, igpu="amdgpu")
    g = DeviceSampler(s, stat).sample()["GPU"]
    assert g["temp_c"] == 48.0 and g["temp_src"] == "sensor"
