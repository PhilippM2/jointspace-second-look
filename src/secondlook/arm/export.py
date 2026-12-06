"""Studio policy exports: validate before any motion, and rewrite SharedCamera wrappers.

An export is a folder or a zip, possibly wrapped in one top-level folder. It must contain
runtime.yaml and exports/<backend>/ with an IR (.xml + .bin) and manifest.json.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


class ExportError(ValueError):
    pass


@dataclass
class ExportInfo:
    root: Path
    backend: str
    model_xml: Path
    manifest: dict
    cameras: dict[str, str]                       # name -> class_path (outer)
    shared_cameras: list[str] = field(default_factory=list)
    fps: Optional[float] = None
    device: Optional[str] = None
    policy: str = ""                              # manifest policy name, e.g. act, smolvla, pi05
    takes_text: bool = False                      # does the policy read a task instruction?
    text_reason: str = ""                         # why (shown on the dashboard when it does not)


# physicalai preprocessors that read the "task" text (registry names and class names), physicalai 0.4
TEXT_PREPROCESSORS = {"hf_tokenizer", "ov_tokenizer", "new_line", "pi05", "molmoact2", "molmoact2_pre", "xr0",
                      "rldx1", "HFTokenizer", "OVTokenizer", "NewLinePreprocessor", "Pi05Preprocessor",
                      "MolmoAct2Preprocessor", "XR0Preprocessor", "Rldx1Preprocessor",
                      # multi-task ACT: no language model, but the task text selects a learned task embedding
                      "task_index", "TaskIndexPreprocessor"}


def takes_text(manifest: dict) -> tuple[bool, str, str]:
    """(takes text, policy name, reason) from an export's manifest.json: a policy takes a task
    instruction when one of its preprocessors reads the task text (a tokenizer or a VLA prompt builder)."""
    pol = manifest.get("policy") or {}
    name = str(pol.get("name") or (pol.get("source") or {}).get("class_path", "").split(".")[-1] or "policy")
    pres = (manifest.get("model") or {}).get("preprocessors") or []
    kinds = [str(p.get("type") or str(p.get("class_path", "")).split(".")[-1]) for p in pres if isinstance(p, dict)]
    hits = [k for k in kinds if k in TEXT_PREPROCESSORS]
    if hits:
        return True, name, f"{name} reads the task text ({', '.join(hits)})"
    return False, name, (f"the {name.upper()} policy takes no text (its preprocessing, "
                         f"{', '.join(kinds) or 'none'}, reads images and joints only), so an instruction "
                         "would be ignored")


def _single_child(d: Path) -> Path:
    kids = [p for p in d.iterdir() if not p.name.startswith((".", "__MACOSX"))]
    return kids[0] if len(kids) == 1 and kids[0].is_dir() else d


def unpack(src: str | Path, into: str | Path = "runs/exports") -> Path:
    """Folder -> itself (descending into a single wrapper folder); zip -> extracted copy."""
    p = Path(src)
    if p.is_dir():
        return _single_child(p) if not (p / "runtime.yaml").is_file() else p
    if p.is_file() and zipfile.is_zipfile(p):
        out = Path(into) / p.stem
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        with zipfile.ZipFile(p) as z:
            for m in z.namelist():                   # refuse path traversal in the archive
                if m.startswith("/") or ".." in Path(m).parts:
                    raise ExportError(f"{p}: unsafe path in zip: {m}")
            z.extractall(out)
        return _single_child(out) if not (out / "runtime.yaml").is_file() else out
    raise ExportError(f"{p}: not a directory or zip file")


def _runtime_args(doc: dict) -> dict:
    args = doc.get("init_args", doc.get("runtime", {})) or {}
    return args.get("init_args", args)


def validate(src: str | Path, into: str | Path = "runs/exports") -> ExportInfo:
    root = unpack(src, into)
    rt = root / "runtime.yaml"
    if not rt.is_file():
        raise ExportError(f"{root}: runtime.yaml missing (download the export WITH an environment from Studio)")
    try:
        doc = yaml.safe_load(rt.read_text())
    except yaml.YAMLError as e:
        raise ExportError(f"{rt}: not valid YAML: {e}") from None
    args = _runtime_args(doc)
    src_cfg = args.get("action_source") or {}
    if "PolicySource" not in str(src_cfg.get("class_path", "")):
        raise ExportError(f"{rt}: action_source is not a PolicySource ({src_cfg.get('class_path')})")
    model = (src_cfg.get("init_args") or {}).get("model", {}).get("init_args", {})
    export_dir = root / model.get("export_dir", "exports/openvino")
    backend = model.get("backend") or export_dir.name
    if not export_dir.is_dir():
        raise ExportError(f"{root}: {export_dir.relative_to(root)} missing")
    xmls = sorted(export_dir.glob("*.xml"))
    if not xmls:
        raise ExportError(f"{export_dir}: no .xml model")
    if not xmls[0].with_suffix(".bin").is_file():
        raise ExportError(f"{xmls[0]}: matching .bin missing")
    mf = export_dir / "manifest.json"
    if not mf.is_file():
        raise ExportError(f"{export_dir}: manifest.json missing")
    manifest = json.loads(mf.read_text())
    cams = {n: str(c.get("class_path", "")) for n, c in (args.get("cameras") or {}).items()}
    shared = [n for n, cp in cams.items() if cp.endswith("SharedCamera")]
    txt, name, why = takes_text(manifest)
    return ExportInfo(root, str(backend), xmls[0], manifest, cams, shared, args.get("fps"), model.get("device"),
                      name, txt, why)


def fix_cameras(root: str | Path) -> list[str]:
    """Rewrite SharedCamera wrappers in runtime.yaml to their inner camera; keeps runtime.yaml.bak."""
    rt = Path(root) / "runtime.yaml"
    doc = yaml.safe_load(rt.read_text())
    args = _runtime_args(doc)
    changed = []
    for name, c in (args.get("cameras") or {}).items():
        if str(c.get("class_path", "")).endswith("SharedCamera"):
            inner = (c.get("init_args") or {}).get("camera")
            if not inner:
                raise ExportError(f"camera {name}: SharedCamera without an inner camera config")
            args["cameras"][name] = inner
            changed.append(name)
    if changed:
        bak = rt.with_suffix(".yaml.bak")
        if not bak.exists():
            shutil.copy(rt, bak)
        rt.write_text(yaml.safe_dump(doc, sort_keys=False))
    return changed
