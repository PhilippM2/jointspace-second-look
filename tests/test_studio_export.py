"""Spec v2: Studio export validation, SharedCamera rewrite, Studio REST client (against a fake server)."""
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import yaml

from secondlook.arm import export as X
from secondlook.studio import Studio, StudioError, build_payload, confirm_train, tasks_summary

RUNTIME = {"class_path": "physicalai.runtime.RobotRuntime", "init_args": {
    "robot": {"class_path": "physicalai.robot.SharedRobot", "init_args": {"name": "r"}},
    "cameras": {"top": {"class_path": "physicalai.capture.SharedCamera", "init_args": {
        "camera": {"class_path": "physicalai.capture.UVCCamera", "init_args": {"device": 0}}}}},
    "fps": 30.0,
    "action_source": {"class_path": "physicalai.runtime.PolicySource", "init_args": {
        "model": {"class_path": "physicalai.inference.InferenceModel",
                  "init_args": {"export_dir": "./exports/openvino", "backend": "openvino", "device": "CPU"}}}}}}


def make_export(d, bin_=True):
    (d / "exports" / "openvino").mkdir(parents=True)
    (d / "runtime.yaml").write_text(yaml.safe_dump(RUNTIME))
    (d / "exports/openvino/act.xml").write_text("<net/>")
    if bin_:
        (d / "exports/openvino/act.bin").write_bytes(b"\0")
    (d / "exports/openvino/manifest.json").write_text('{"policy": {"name": "act"}}')
    return d


def test_validate_folder_and_wrapped_zip(tmp_path):
    info = X.validate(make_export(tmp_path / "e"))
    assert info.backend == "openvino" and info.model_xml.name == "act.xml" and info.shared_cameras == ["top"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for p in (tmp_path / "e").rglob("*"):
            if p.is_file():
                z.write(p, "wrapper/" + str(p.relative_to(tmp_path / "e")))
    (tmp_path / "e.zip").write_bytes(buf.getvalue())
    info2 = X.validate(tmp_path / "e.zip", into=tmp_path / "unz")
    assert info2.root.name == "wrapper" and info2.manifest["policy"]["name"] == "act"


def test_validate_refuses_broken_exports(tmp_path):
    with pytest.raises(X.ExportError, match=r"\.bin missing"):
        X.validate(make_export(tmp_path / "nobin", bin_=False))
    (tmp_path / "empty").mkdir()
    with pytest.raises(X.ExportError, match="runtime.yaml missing"):
        X.validate(tmp_path / "empty")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.txt", "x")
    (tmp_path / "evil.zip").write_bytes(buf.getvalue())
    with pytest.raises(X.ExportError, match="unsafe path"):
        X.validate(tmp_path / "evil.zip", into=tmp_path / "unz")


def test_fix_cameras_rewrites_with_backup(tmp_path):
    d = make_export(tmp_path / "e")
    assert X.fix_cameras(d) == ["top"]
    doc = yaml.safe_load((d / "runtime.yaml").read_text())
    assert doc["init_args"]["cameras"]["top"]["class_path"] == "physicalai.capture.UVCCamera"
    assert "SharedCamera" in (d / "runtime.yaml.bak").read_text()
    assert X.fix_cameras(d) == []


# ---------------------------------------------------------------- Studio REST client
class Fake(BaseHTTPRequestHandler):
    state = {}

    def log_message(self, *a):
        pass

    def _send(self, obj, code=200, raw=None):
        body = raw if raw is not None else json.dumps(obj).encode()
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        s = self.state
        if self.path == "/api/projects":
            return self._send([{"id": "p1", "name": "cell"}])
        if self.path == "/api/projects/p1":
            return self._send({"id": "p1", "datasets": [{"id": "d1", "name": "present"}]})
        if self.path.startswith("/api/dataset/") and self.path.endswith("/episodes"):
            ds = self.path.split("/")[3]
            return self._send([{"episode_index": i, "tasks": ["present"]} for i in s["eps"][ds]])
        if self.path == "/api/dataset/d1/download":
            return self._send(None, raw=b"ZIPDATA")
        if self.path.startswith("/api/jobs/"):
            s["polls"] += 1
            done = s.get("finalized")
            return self._send({"id": "j1", "status": "completed" if done else "running",
                               "payload": {"step": "awaiting_finalize", "result_dataset_id": "d2" if done else None}})
        return self._send({"detail": "nf"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        if self.path.endswith("imports/datasets:prepare"):
            self.state["prepare"] = body.decode()
            return self._send({"id": "j1"}, 202)
        if self.path.endswith(":finalize"):
            self.state["finalized"] = json.loads(body)
            self.state["eps"]["d2"] = list(range(100))
            return self._send({"id": "j1"}, 202)
        if self.path == "/api/jobs:train":
            self.state["train"] = json.loads(body)
            return self._send({"id": "t1", "status": "pending"})
        return self._send({}, 404)

    def do_PUT(self):
        n = int(self.headers.get("Content-Length", 0))
        self.state["upload"] = b"ZIPDATA" in self.rfile.read(n)
        return self._send({"id": "j1"})

    def do_DELETE(self):
        n = int(self.headers.get("Content-Length", 0))
        idx = json.loads(self.rfile.read(n))
        ds = self.path.split("/")[3]
        self.state["eps"][ds] = [i for i in self.state["eps"][ds] if i not in idx]
        return self._send(None, raw=b"")


@pytest.fixture
def studio():
    Fake.state = {"eps": {"d1": list(range(100))}, "polls": 0}
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield Studio(f"http://127.0.0.1:{srv.server_port}"), Fake.state
    srv.shutdown()


def test_subset_flow_copies_then_cuts_the_copy(studio):
    st, state = studio
    new = st.import_dataset("p1", st.download_dataset("d1"), "present-25", "env1", poll_s=0.01)
    assert new == "d2" and state["upload"] and "dataset_name=present-25" in state["prepare"]
    assert state["finalized"] == {"environment_id": "env1", "default_task": ""}
    st.delete_episodes("d2", list(range(25, 100)))
    assert len(st.episodes("d2")) == 25 and len(st.episodes("d1")) == 100      # original untouched
    assert tasks_summary(st.episodes("d2")) == {"present": 25}


def test_train_needs_typed_confirmation_and_remote_needs_REMOTE(studio):
    st, state = studio
    p = build_payload({"policy": "act", "max_steps": 10}, project_id="p1", dataset_id="d1", model_name="act-25")
    assert p["export_backends"] == ["openvino"]
    assert not confirm_train(p, ask=lambda q: "yes")
    assert confirm_train(p, ask=lambda q: "act-25")
    r = dict(p, training_target="remote", remote_trainer_id="rt")
    assert not confirm_train(r, ask=lambda q: "act-25")             # REMOTE not typed
    answers = iter(["REMOTE", "act-25"])
    assert confirm_train(r, ask=lambda q: next(answers))
    with pytest.raises(StudioError, match="remote_trainer_id"):
        build_payload({"policy": "act", "training_target": "remote"}, project_id="p", dataset_id="d", model_name="m")
    assert "train" not in state
    st.submit_train(p)
    assert state["train"]["model_name"] == "act-25"


def test_unreachable_studio_message():
    with pytest.raises(StudioError, match="not reachable"):
        Studio("http://127.0.0.1:9", timeout=1).projects()
