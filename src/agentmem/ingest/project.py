"""Find a project's name from its manifest files (F-19, ADR-0013)."""

import json
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path

MAX_FILE_BYTES = 64 * 1024
_README_NAMES = ("README.md", "README", "README.rst")
_CANDIDATES = ("pyproject.toml", "package.json", "Cargo.toml", *_README_NAMES)
_RST_UNDERLINE = re.compile(r"^([=\-~^\"#*+])\1{2,}\s*$")


def _name_from(files: Mapping[str, str], path: str, table: str | None) -> str | None:
    text = files.get(path)
    if text is None:
        return None
    try:
        data = tomllib.loads(text) if path.endswith(".toml") else json.loads(text)
    except (tomllib.TOMLDecodeError, json.JSONDecodeError, ValueError, RecursionError):
        return None
    if table is not None:
        data = data.get(table) if isinstance(data, dict) else None
    name = data.get("name") if isinstance(data, dict) else None
    return name.strip() if isinstance(name, str) and name.strip() else None


def _readme_title(text: str) -> str | None:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("# ") and stripped[2:].strip():
            return stripped[2:].strip().strip("#").strip() or None
        nxt = lines[index + 1] if index + 1 < len(lines) else ""
        if stripped and _RST_UNDERLINE.match(nxt.strip()) and not _RST_UNDERLINE.match(stripped):
            return stripped
        if stripped:
            # Only the first non-empty line can be an underlined title.
            continue
    return None


def project_name(files: Mapping[str, str]) -> str | None:
    """The project name from a path → text map. Bad TOML or JSON is ignored. No I/O."""
    for path, table in (
        ("pyproject.toml", "project"),
        ("package.json", None),
        ("Cargo.toml", "package"),
    ):
        name = _name_from(files, path, table)
        if name:
            return name
    for path in _README_NAMES:
        text = files.get(path)
        if text is not None:
            title = _readme_title(text)
            if title:
                return title
    return None


def project_for_root(root: Path) -> str | None:
    """Read the candidate files directly under ``root`` (at most 64 KiB each) and name it."""
    files: dict[str, str] = {}
    for name in _CANDIDATES:
        path = root / name
        try:
            if path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as handle:
                data = handle.read(MAX_FILE_BYTES)
        except OSError:
            continue
        files[name] = data.decode("utf-8", "replace")
    return project_name(files)
