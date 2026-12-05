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
    cfg = load_config("config/cell.yaml")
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
