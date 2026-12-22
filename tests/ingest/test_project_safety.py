"""S-027: manifests are opened safely and the project name is cleaned."""

import json
import os
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pytest

from agentmem.extract.context import MAX_PROJECT_CHARS
from agentmem.ingest.project import project_for_root, project_name

# Newline, NUL, escape, C1 NEL, bidi override, zero-width space, line and paragraph separators.
DIRTY = "a\nb\x00\x1b\x85\u202e\u200b\u2028\u2029c"


def _swap_after_check(monkeypatch: pytest.MonkeyPatch, swap: Callable[[Path], None]) -> None:
    """Run ``swap`` on ``pyproject.toml`` just after it passed the ``is_file`` pre-check."""
    real = Path.is_file

    def is_file(path: Path) -> bool:
        result = real(path)
        if result and path.name == "pyproject.toml":
            path.unlink()
            swap(path)
        return result

    monkeypatch.setattr(Path, "is_file", is_file)


def _root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "original"\n')
    (root / "README.md").write_text("# Fallback\n")
    return root


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs O_NOFOLLOW")
def test_symlink_swapped_in_after_the_check_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    secret = tmp_path / "secret.toml"
    secret.write_text('[project]\nname = "secret"\n')
    _swap_after_check(monkeypatch, lambda path: path.symlink_to(secret))
    assert project_for_root(root) == "Fallback"
    assert (root / "pyproject.toml").is_symlink()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_fifo_swapped_in_after_the_check_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    _swap_after_check(monkeypatch, os.mkfifo)
    assert project_for_root(root) == "Fallback"


def test_directory_swapped_in_after_the_check_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _root(tmp_path)
    _swap_after_check(monkeypatch, Path.mkdir)
    assert project_for_root(root) == "Fallback"


@pytest.mark.parametrize(
    "files",
    [
        {"pyproject.toml": f"[project]\nname = {json.dumps(DIRTY + 'x' * 200)}\n"},
        {"package.json": json.dumps({"name": DIRTY + "x" * 200})},
        {"Cargo.toml": f"[package]\nname = {json.dumps(DIRTY + 'x' * 200)}\n"},
        {"README.md": "# a\x00\x1b\u202e\u200bbc" + "x" * 200},
    ],
    ids=["pyproject", "package", "cargo", "readme"],
)
def test_name_is_cleaned_and_capped(files: dict[str, str]) -> None:
    name = project_name(files)
    assert name is not None
    assert name.startswith("a")
    assert len(name) == MAX_PROJECT_CHARS
    assert not {unicodedata.category(char) for char in name} & {"Cc", "Cf", "Zl", "Zp", "Cs"}


@pytest.mark.parametrize("empty", ["", "   ", "\x00\u200b\u202e\u2028", "\ud800"])
def test_name_empty_after_cleaning_uses_the_next_candidate(empty: str) -> None:
    files = {
        "package.json": json.dumps({"name": empty}),
        "README.md": "# \x00\u200b\n",
        "README": "# Next\n",
    }
    assert project_name(files) == "Next"
