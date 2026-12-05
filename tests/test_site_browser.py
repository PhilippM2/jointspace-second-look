"""What a person sees on the website, in a real (headless) browser against a dashboard in a known state.
Skipped where node, playwright-core (web/node_modules) or Chrome are missing."""
import json
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from secondlook.core.config import load_config
from secondlook.core.events import Event
from secondlook.dash.server import make_app

ROOT = Path(__file__).resolve().parents[1]
CHROME = next((p for p in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser")
               if Path(p).exists()), None)
pytestmark = pytest.mark.skipif(not (shutil.which("node") and CHROME and
                                     (ROOT / "web/node_modules/playwright-core").is_dir()),
                                reason="needs node, Chrome and web/node_modules (npm ci in web/)")


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture
def site(tmp_path):
    """A dashboard on a free port (no robot loop); yields (app, base_url)."""
    cfg = load_config("tests/fixtures/cell.yaml")
    cfg.logging.db = str(tmp_path / "b.db")
    cfg.logging.media_dir = str(tmp_path / "media")
    app = make_app(cfg, subscribe=False)
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield app, f"http://127.0.0.1:{port}"
    srv.should_exit = True
    th.join(5)


def see(url, wait_ms=2500):
    r = subprocess.run(["node", str(ROOT / "web/scripts/page_text.mjs"), url, str(wait_ms)], capture_output=True,
                       text=True, timeout=60, cwd=ROOT / "web")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def mock_run(app, run_id="r1", source="mock"):
    app.state.ingest(Event("run_started", run_id, None, 1.0, time.time(), {"source": source, "arm_mode": source}))


def test_command_center_has_start_and_says_why_the_loop_stopped(site):
    app, url = site
    mock_run(app)
    st = app.state.dash
    st.operator = {"state": "idle", "message": "finished after brick 1: Sort one brick sorts one brick only; "
                                                "press Start to keep sorting"}
    page = see(f"{url}/command")
    start = next(b for b in page["buttons"] if b["text"] == "Start")
    assert not start["disabled"]
    assert "Sort one brick sorts one brick only; press Start to keep sorting" in page["text"]


def test_no_reason_banner_before_the_first_start(site):
    app, url = site
    mock_run(app)
    app.state.dash.operator = {"state": "idle", "message": "waiting for Start"}
    page = see(f"{url}/command")
    assert "waiting for Start" not in page["text"]


def test_every_page_shows_the_same_labelled_cpu_temperature(site):
    app, url = site
    st = app.state.dash
    dev = {"busy": 0.1, "busy_src": "system", "busy_why": "", "ours": 0.0, "other": 0.1, "temp_c": 49.0,
           "temp_why": "", "temp_src": "sensor", "temp_label": "CPU package (coretemp Package id 0)",
           "temp_max_60s": 96.0}
    st.sampler.sample = lambda: {"CPU": dev, "GPU": {**dev, "temp_label": "CPU package (shared with iGPU)",
                                                    "temp_src": "CPU package (shared with iGPU)"},
                                 "NPU": {**dev, "temp_c": None, "temp_label": "", "temp_max_60s": None},
                                 "gpu_driver": "xe", "window_s": 5.0}
    time.sleep(1.5)                                               # the device loop publishes once a second
    cc, pr = see(f"{url}/command", 3500)["text"], see(f"{url}/processors", 3500)["text"]
    for page in (cc, pr):
        assert "49 °C" in page and "max 96 °C in 60 s" in page and "CPU package (coretemp Package id 0)" in page


def _stored_mock_brick(db, n=21, verdict="ABORTED", source="mock"):
    from secondlook.logging.db import connect
    con = connect(db)
    con.execute("INSERT INTO runs (run_id, started_wall, source, kind, status) VALUES ('old', 1, ?, 'run', 'stopped')",
                (source,))
    con.execute("INSERT INTO bricks (run_id, brick, t_wall, verdict, reason, cycle_s) VALUES ('old', ?, 2, ?, 'x', 3.0)",
                (n, verdict))
    con.commit()
    con.close()


def test_inspector_labels_a_stored_mock_brick_with_no_live_run(site):
    app, url = site
    _stored_mock_brick(app.state.dash.cfg.logging.db)
    page = see(f"{url}/inspector?brick=21")["text"]
    assert "Brick 21" in page and "MOCK DATA" in page


def test_inspector_shows_no_mock_label_for_real_data(site):
    app, url = site
    _stored_mock_brick(app.state.dash.cfg.logging.db, source="real")
    page = see(f"{url}/inspector?brick=21")["text"]
    assert "Brick 21" in page and "MOCK DATA" not in page


@pytest.mark.parametrize("path", ["command", "flow", "twin", "processors", "alerts", "analytics"])   # inspector: above
def test_every_live_page_labels_a_mock_run(site, path):
    app, url = site
    mock_run(app)
    assert "MOCK DATA" in see(f"{url}/{path}")["text"]
