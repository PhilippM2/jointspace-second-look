"""Physical AI Studio REST API client and `secondlook studio ...` commands (spec v2, RECON Q11).

Endpoints are the ones in docs/studio_openapi.json (Studio 0.3.0). Training jobs cannot take an
episode list, so 25/50/100-demo trainings use one dataset per subset: `studio subset` downloads
the dataset, re-imports it under a new name, and deletes the tail episodes from the COPY through
Studio's own endpoint. `studio train` prints the full payload and requires typing the job name;
a remote job (paid GPU time) additionally requires typing REMOTE.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Optional

from .cli import _load, command


class StudioError(RuntimeError):
    pass


class Studio:
    def __init__(self, url: str = "http://127.0.0.1:7860", timeout: float = 30.0) -> None:
        self.url, self.timeout = url.rstrip("/"), timeout

    def _req(self, method: str, path: str, body: Any = None, form: Optional[dict] = None,
             files: Optional[dict] = None, raw: bool = False) -> Any:
        headers: dict[str, str] = {}
        data = None
        if files is not None:
            boundary = uuid.uuid4().hex
            parts = []
            for k, (fname, content) in files.items():
                parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{fname}\"\r\n"
                             "Content-Type: application/octet-stream\r\n\r\n".encode() + content + b"\r\n")
            data = b"".join(parts) + f"--{boundary}--\r\n".encode()
            headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        elif form is not None:
            data = urllib.parse.urlencode(form).encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        elif body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.url + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                payload = r.read()
        except urllib.error.HTTPError as e:
            raise StudioError(f"{method} {path}: HTTP {e.code}: {e.read()[:500].decode(errors='replace')}") from None
        except OSError as e:
            raise StudioError(f"{method} {path}: Studio not reachable at {self.url} ({e}); start bin/start-studio.sh") from None
        if raw:
            return payload
        return json.loads(payload) if payload else None

    # ------------------------------------------------------------------ reads
    def health(self) -> dict:
        return self._req("GET", "/api/health")

    def projects(self) -> list[dict]:
        return self._req("GET", "/api/projects")

    def project(self, pid: str) -> dict:
        return self._req("GET", f"/api/projects/{pid}")

    def episodes(self, dataset_id: str) -> list[dict]:
        return self._req("GET", f"/api/dataset/{dataset_id}/episodes")

    def models(self, pid: str) -> list[dict]:
        return self._req("GET", f"/api/projects/{pid}/models")

    def model_metrics(self, model_id: str, quiet_s: float = 2.0, max_s: float = 30.0) -> list[dict]:
        """The model's training metrics rows (Studio streams metrics.csv as server-sent events and keeps
        the stream open: read until it is quiet for `quiet_s`)."""
        import socket as _s
        req = urllib.request.Request(f"{self.url}/api/models/{model_id}/metrics",
                                     headers={"Accept": "text/event-stream"})
        rows: list[dict] = []
        t_end = time.time() + max_s
        try:
            with urllib.request.urlopen(req, timeout=quiet_s) as r:
                while time.time() < t_end:
                    try:
                        line = r.readline()
                    except (_s.timeout, TimeoutError):
                        break
                    if not line:
                        break
                    line = line.decode(errors="replace").strip()
                    if line.startswith("data:"):
                        try:
                            v = json.loads(line[5:].strip())
                        except ValueError:
                            continue
                        if isinstance(v, dict):
                            rows.append(v)
        except urllib.error.HTTPError as e:
            raise StudioError(f"GET metrics: HTTP {e.code}") from None
        except (_s.timeout, TimeoutError):
            pass
        return rows

    def jobs(self) -> list[dict]:
        return self._req("GET", "/api/jobs")

    def job(self, job_id: str) -> dict:
        return self._req("GET", f"/api/jobs/{job_id}")

    # ------------------------------------------------------------------ writes
    def submit_train(self, payload: dict) -> dict:
        return self._req("POST", "/api/jobs:train", payload)

    def download_dataset(self, dataset_id: str) -> bytes:
        return self._req("GET", f"/api/dataset/{dataset_id}/download", raw=True)

    def download_export(self, model_id: str, backend: str, environment_id: str, device: str,
                        task: Optional[str] = None) -> bytes:
        q = urllib.parse.urlencode({k: v for k, v in {"environment_id": environment_id, "device": device,
                                                        "task": task}.items() if v})
        return self._req("GET", f"/api/models/{model_id}/exports/{backend}/download?{q}", raw=True)

    def import_dataset(self, pid: str, archive: bytes, name: str, environment_id: str, default_task: str = "",
                       poll_s: float = 1.0, timeout_s: float = 1800.0) -> str:
        job = self._req("POST", f"/api/projects/{pid}/imports/datasets:prepare", form={"dataset_name": name,
                                                                                     "format_hint": "auto"})
        jid = job["id"]
        self._req("PUT", f"/api/projects/{pid}/imports/datasets/{jid}:upload", files={"archive": (f"{name}.zip", archive)})
        deadline = time.monotonic() + timeout_s
        while True:                                    # wait until the archive is validated, then finalize
            j = self.job(jid)
            step = ((j.get("payload") or {}).get("step") or "")
            if j.get("status") in ("failed", "canceled", "cancelled"):
                raise StudioError(f"dataset import failed: {j.get('message')}")
            if "finaliz" in step or "awaiting_finalize" in step or j.get("status") == "completed":
                break
            if time.monotonic() > deadline:
                raise StudioError("dataset import did not get ready for finalize in time")
            time.sleep(poll_s)
        self._req("POST", f"/api/projects/{pid}/imports/datasets/{jid}:finalize",
                  {"environment_id": environment_id, "default_task": default_task})
        while True:
            j = self.job(jid)
            new_id = (j.get("payload") or {}).get("result_dataset_id")
            if j.get("status") == "completed" and new_id:
                return new_id
            if j.get("status") in ("failed", "canceled", "cancelled"):
                raise StudioError(f"dataset import failed: {j.get('message')}")
            if time.monotonic() > deadline:
                raise StudioError("dataset import did not finish in time")
            time.sleep(poll_s)

    def delete_episodes(self, dataset_id: str, indices: list[int]) -> Any:
        return self._req("DELETE", f"/api/dataset/{dataset_id}/episodes", indices)



def tasks_summary(eps: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for e in eps:
        for t in e.get("tasks") or ["(none)"]:
            out[t] = out.get(t, 0) + 1
    return out


def build_payload(template: dict, **overrides: Any) -> dict:
    p = {**template, **{k: v for k, v in overrides.items() if v is not None}}
    p.setdefault("export_backends", ["openvino"])
    for k in ("project_id", "dataset_id", "policy", "model_name"):
        if not p.get(k):
            raise StudioError(f"training payload needs {k} (template or --{k.replace('_', '-')})")
    if p.get("training_target") == "remote" and not p.get("remote_trainer_id"):
        raise StudioError("a remote training job needs remote_trainer_id")
    return p


def confirm_train(payload: dict, ask: Callable[[str], str] = input) -> bool:
    print(json.dumps(payload, indent=2))
    if payload.get("training_target") == "remote":
        print("\n!! REMOTE training starts paid GPU time as soon as it is submitted.")
        if ask("Type REMOTE to accept the cost: ").strip() != "REMOTE":
            return False
    return ask(f"Type the model name ({payload['model_name']}) to submit: ").strip() == payload["model_name"]


@command
def add_studio(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("studio", help="Physical AI Studio REST API: datasets, models, train, jobs, export, subset")
    p.add_argument("--url", help="Studio URL (default studio.url in cell.yaml)")
    ss = p.add_subparsers(dest="studio_cmd", required=True, metavar="action")
    ss.add_parser("datasets", help="projects and datasets with episodes per task")
    ss.add_parser("models", help="trained models and their export backends")
    j = ss.add_parser("jobs", help="list jobs, or follow one")
    j.add_argument("--follow")
    t = ss.add_parser("train", help="submit a training job from a payload template (asks for confirmation)")
    t.add_argument("--template", default="config/studio_train_act.json")
    t.add_argument("--project-id")
    t.add_argument("--dataset-id")
    t.add_argument("--model-name")
    t.add_argument("--max-steps", type=int)
    t.add_argument("--remote-trainer-id")
    t.add_argument("--yes-i-typed", action="store_true", help=argparse.SUPPRESS)
    sb = ss.add_parser("subset", help="copy a dataset keeping only its first N episodes (one dataset per subset)")
    sb.add_argument("--project-id", required=True)
    sb.add_argument("--dataset-id", required=True)
    sb.add_argument("--episodes", type=int, required=True)
    sb.add_argument("--name", required=True)
    sb.add_argument("--environment-id", required=True)
    e = ss.add_parser("export", help="download a model's export with runtime.yaml and validate it")
    e.add_argument("--model-id", required=True)
    e.add_argument("--environment-id", required=True)
    e.add_argument("--device", default="GPU")
    e.add_argument("--backend", default="openvino")
    e.add_argument("--task")
    e.add_argument("--out", required=True, help="directory, e.g. exports/act-25")
    ss.add_parser("ledger", help="training ledger: refresh unfinished runs from Studio and print all runs")
    f = ss.add_parser("fix-cameras", help="rewrite SharedCamera wrappers in an export's runtime.yaml (keeps a backup)")
    f.add_argument("export")

    def run(a: argparse.Namespace) -> int:
        from .arm import export as X
        if a.studio_cmd == "fix-cameras":
            info = X.validate(a.export)
            changed = X.fix_cameras(info.root)
            print(f"{info.root}: rewrote {changed or 'nothing'} (backup runtime.yaml.bak)")
            return 0
        cfg = _load(a)
        st = Studio(a.url or cfg.studio.url)
        if a.studio_cmd == "datasets":
            for pr in st.projects():
                print(f"project {pr['name']}  id {pr['id']}")
                for d in st.project(pr["id"]).get("datasets", []):
                    eps = st.episodes(d["id"])
                    print(f"  dataset {d['name']}  id {d['id']}  env {d.get('environment_id')}  episodes {len(eps)}")
                    for task, n in tasks_summary(eps).items():
                        print(f"    {n:4d}  {task}")
            return 0
        if a.studio_cmd == "models":
            for pr in st.projects():
                for m in st.models(pr["id"]):
                    print(f"{m['name']}  id {m['id']}  policy {m.get('policy')}  dataset {m.get('dataset_id')}  "
                          f"backends {m.get('available_backends')}")
            return 0
        if a.studio_cmd == "jobs":
            if a.follow:
                while True:
                    jb = st.job(a.follow)
                    print(f"{jb.get('status')} {jb.get('progress')}% {jb.get('message')}")
                    if jb.get("status") in ("completed", "failed", "canceled", "cancelled"):
                        from .eval import ledger
                        ledger.refresh(cfg.logging.db, st)
                        return 0 if jb.get("status") == "completed" else 1
                    time.sleep(5)
            for jb in st.jobs():
                print(f"{jb.get('id')}  {jb.get('type')}  {jb.get('status')}  {jb.get('progress')}%  {jb.get('message')}")
            return 0
        if a.studio_cmd == "train":
            tmpl = json.loads(Path(a.template).read_text())
            payload = build_payload(tmpl, project_id=a.project_id, dataset_id=a.dataset_id, model_name=a.model_name,
                                    max_steps=a.max_steps, remote_trainer_id=a.remote_trainer_id)
            if not confirm_train(payload):
                print("not submitted")
                return 1
            jb = st.submit_train(payload)
            from .eval import ledger
            name = next((d["name"] for pr in [st.project(payload["project_id"])] for d in pr.get("datasets", [])
                         if d["id"] == payload["dataset_id"]), None)
            rid = ledger.record_submit(cfg.logging.db, jb, payload, st.episodes(payload["dataset_id"]), name)
            print(f"submitted job {jb.get('id')} (training ledger #{rid}); follow with: "
                  f"secondlook studio jobs --follow {jb.get('id')}")
            return 0
        if a.studio_cmd == "ledger":
            from .eval import ledger
            rs = ledger.refresh(cfg.logging.db, st)
            print("\n".join(ledger.table(rs)) if rs else "no training runs recorded yet (start one with `studio train`)")
            return 0
        if a.studio_cmd == "subset":
            eps = st.episodes(a.dataset_id)
            if a.episodes >= len(eps):
                raise StudioError(f"dataset has {len(eps)} episodes; nothing to cut for --episodes {a.episodes}")
            print(f"downloading dataset {a.dataset_id} ({len(eps)} episodes)")
            archive = st.download_dataset(a.dataset_id)
            new_id = st.import_dataset(a.project_id, archive, a.name, a.environment_id)
            tail = sorted(e["episode_index"] for e in st.episodes(new_id))[a.episodes:]
            st.delete_episodes(new_id, tail)
            left = len(st.episodes(new_id))
            print(f"dataset {a.name} id {new_id}: {left} episodes (first {a.episodes} of the original)")
            return 0 if left == a.episodes else 1
        if a.studio_cmd == "export":
            out = Path(a.out)
            out.mkdir(parents=True, exist_ok=True)
            z = out.with_suffix(".zip")
            z.write_bytes(st.download_export(a.model_id, a.backend, a.environment_id, a.device, a.task))
            info = X.validate(z, into=out.parent)
            from .eval import ledger
            ledger.record_export(cfg.logging.db, a.model_id, str(info.root))
            print(f"export OK: {info.root}  model {info.model_xml.name}  device {info.device}  cameras {info.cameras}")
            if info.shared_cameras:
                print(f"  SharedCamera wrappers: {info.shared_cameras}. secondlook unwraps them at run time; "
                      f"`secondlook studio fix-cameras {info.root}` rewrites the file for `physicalai run`")
            return 0
        return 1
    p.set_defaults(func=run)
