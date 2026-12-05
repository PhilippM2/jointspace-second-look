"""Small in-place edits of cell.yaml that keep its comments and layout.

Only two kinds of edit are needed by the tools: a key inside `cameras.<name>`
and a key inside the `views` list item with a given name. The new value is
written in YAML flow style on one line. The result is validated before it is
written; an invalid result is never saved.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable

import yaml


def _flow(value: Any) -> str:
    if value is None:
        return "null"
    return yaml.safe_dump(value, default_flow_style=True, sort_keys=False, width=10**9).strip().removesuffix("\n...").strip()


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _block_end(lines: list[str], start: int, parent_indent: int) -> int:
    """First line index after `start` whose indent is <= parent_indent (ignoring blanks/comments)."""
    i = start + 1
    while i < len(lines):
        s = lines[i].strip()
        if s and not s.startswith("#") and _indent(lines[i]) <= parent_indent:
            return i
        i += 1
    return i


def _set_in_block(lines: list[str], start: int, end: int, key_indent: int, key: str, value: Any) -> list[str]:
    pat = re.compile(rf"^ {{{key_indent}}}{re.escape(key)}:(\s|$)")
    new = f"{' ' * key_indent}{key}: {_flow(value)}"
    for i in range(start, end):
        if pat.match(lines[i]):
            inline = re.sub(r"\s+#.*$", "", lines[i].split(":", 1)[1]).strip()
            # an inline scalar has no block under it: lines below (comments) are not part of it
            j = i + 1 if inline else _block_end(lines, i, key_indent)     # drop a block-style value under the key
            while j - 1 > i and not lines[j - 1].strip():  # keep blank lines that follow the block
                j -= 1
            comment = ""
            m = re.search(r"\s+#.*$", lines[i])
            if m and j == i + 1 and "{" not in lines[i] and "[" not in lines[i]:
                comment = m.group(0)
            return lines[:i] + [new + comment] + lines[j:]
    insert_at = end
    while insert_at > start and not lines[insert_at - 1].strip():
        insert_at -= 1
    return lines[:insert_at] + [new] + lines[insert_at:]


def _top_key(lines: list[str], key: str) -> int:
    for i, line in enumerate(lines):
        if re.match(rf"^{re.escape(key)}:(\s|$)", line):
            return i
    raise KeyError(f"top-level key {key!r} not found")


def set_camera_key(text: str, camera: str, key: str, value: Any) -> str:
    lines = text.splitlines()
    top = _top_key(lines, "cameras")
    end = _block_end(lines, top, 0)
    for i in range(top + 1, end):
        m = re.match(rf"^( +){re.escape(camera)}:(\s|$)", lines[i])
        if m:
            ind = len(m.group(1))
            cend = _block_end(lines, i, ind)
            return "\n".join(_set_in_block(lines, i + 1, cend, ind + 2, key, value)) + "\n"
    raise KeyError(f"cameras.{camera} not found")


def set_view_key(text: str, view: str, key: str, value: Any) -> str:
    lines = text.splitlines()
    top = _top_key(lines, "views")
    end = _block_end(lines, top, 0)
    for i in range(top + 1, end):
        m = re.match(rf"^( *)- name: *['\"]?{re.escape(view)}['\"]?\s*(#.*)?$", lines[i])
        if m:
            dash = len(m.group(1))
            j = i + 1
            while j < end:
                s = lines[j].strip()
                if s and not s.startswith("#") and (_indent(lines[j]) <= dash):
                    break
                j += 1
            return "\n".join(_set_in_block(lines, i + 1, j, dash + 2, key, value)) + "\n"
    raise KeyError(f"views item with name {view!r} not found")


def set_top_key(text: str, key: str, value: Any) -> str:
    """A top-level scalar (e.g. `flow: direct`); appended at the end when missing. Its comment is kept."""
    lines = text.splitlines()
    try:
        i = _top_key(lines, key)
    except KeyError:
        return "\n".join(lines + [f"{key}: {_flow(value)}"]) + "\n"
    return "\n".join(_set_in_block(lines, i, i + 1, 0, key, value)) + "\n"


def set_section_key(text: str, section: str, key: str, value: Any) -> str:
    """`section.key` (e.g. decision.max_regrasps); the section is appended when missing."""
    lines = text.splitlines()
    try:
        top = _top_key(lines, section)
    except KeyError:
        return "\n".join(lines + [f"{section}:", f"  {key}: {_flow(value)}"]) + "\n"
    if re.match(rf"^{re.escape(section)}:\s*\{{", lines[top]):
        raise KeyError(f"{section} is written in flow style; edit it by hand")
    end = _block_end(lines, top, 0)
    ind = next((_indent(lines[i]) for i in range(top + 1, end)
                if lines[i].strip() and not lines[i].strip().startswith("#")), 2)
    return "\n".join(_set_in_block(lines, top + 1, end, ind, key, value)) + "\n"


def update_file(path: str | Path, edit: Callable[[str], str], validate: Callable[[str], None]) -> None:
    p = Path(path)
    new = edit(p.read_text(encoding="utf-8"))
    validate(new)
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=p.name, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(new)
    os.replace(tmp, p)


def validate_cell_yaml(text: str) -> None:
    from .config import parse_config
    parse_config(yaml.safe_load(text), "edited cell.yaml")
