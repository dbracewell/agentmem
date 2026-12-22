"""Find a project's name from its manifest files (F-19, ADR-0013)."""

import json
import os
import re
import stat
import tomllib
from collections.abc import Mapping
from pathlib import Path

from agentmem.extract.context import MAX_PROJECT_CHARS
from agentmem.extract.schema import clean_text

MAX_FILE_BYTES = 64 * 1024
_README_NAMES = ("README.md", "README", "README.rst")
_CANDIDATES = ("pyproject.toml", "package.json", "Cargo.toml", *_README_NAMES)
_RST_UNDERLINE = re.compile(r"^([=\-~^\"#*+])\1{2,}\s*$")


def _clean_name(name: str) -> str | None:
    """``name`` without control, format or separator characters, capped; ``None`` if empty."""
    # JSON escapes can produce lone surrogates, which cannot be stored or logged as UTF-8.
    name = name.encode("utf-8", "ignore").decode("utf-8")
    return clean_text(name)[:MAX_PROJECT_CHARS].strip() or None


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
    return _clean_name(name) if isinstance(name, str) else None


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
    """The cleaned project name from a path → text map. No I/O.

    Bad TOML or JSON, and names that are empty after cleaning, are ignored. The result has at most
    ``MAX_PROJECT_CHARS`` characters.
    """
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
            title = _clean_name(_readme_title(text) or "")
            if title:
                return title
    return None


def _read_head(path: Path) -> bytes | None:
    """The first 64 KiB of a regular file, or ``None``. Does not follow a link or block.

    The file can be swapped after the pre-check, so ``open`` refuses a link and the open descriptor
    is checked again, as in ``ingest.loaders``. Without ``O_NOFOLLOW`` the pre-check is all there is
    against a swapped link.
    """
    try:
        if path.is_symlink() or not path.is_file():
            return None
        # O_NONBLOCK so that a named pipe cannot hang the caller.
        flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        descriptor = os.open(path, flags | getattr(os, "O_NOFOLLOW", 0))
        try:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                return None
            with open(descriptor, "rb", closefd=False) as handle:
                return handle.read(MAX_FILE_BYTES)
        finally:
            os.close(descriptor)
    except OSError:
        return None


def project_for_root(root: Path) -> str | None:
    """Read the candidate files directly under ``root`` (at most 64 KiB each) and name it."""
    files: dict[str, str] = {}
    for name in _CANDIDATES:
        data = _read_head(root / name)
        if data is not None:
            files[name] = data.decode("utf-8", "replace")
    return project_name(files)
