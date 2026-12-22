"""S-027: independent tester acceptance tests for manifest safety and name cleaning."""

import json
import os
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pytest

from agentmem.extract.context import MAX_PROJECT_CHARS
from agentmem.ingest.project import project_for_root, project_name


def _swap_target_after_check(
    monkeypatch: pytest.MonkeyPatch, target_name: str, swap: Callable[[Path], None]
) -> None:
    """Replace ``target_name`` immediately after it passes ``Path.is_file``."""
    real = Path.is_file

    def is_file(path: Path) -> bool:
        result = real(path)
        if result and path.name == target_name:
            path.unlink()
            swap(path)
        return result

    monkeypatch.setattr(Path, "is_file", is_file)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_preexisting_fifo_is_skipped_without_blocking(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    os.mkfifo(root / "pyproject.toml")
    (root / "package.json").write_text('{"name": "after-fifo"}')
    assert project_for_root(root) == "after-fifo"


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs O_NOFOLLOW")
def test_swapped_symlink_without_fallback_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "original"\n')
    secret = tmp_path / "secret.toml"
    secret.write_text('[project]\nname = "secret"\n')
    _swap_target_after_check(monkeypatch, "pyproject.toml", lambda path: path.symlink_to(secret))
    assert project_for_root(root) is None


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_swapped_fifo_on_later_candidate_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "README.md").write_text("# Original\n")
    (root / "README.rst").write_text("Fallback\n========\n")
    _swap_target_after_check(monkeypatch, "README.md", os.mkfifo)
    assert project_for_root(root) == "Fallback"


@pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="needs O_NOFOLLOW")
def test_dangling_symlink_swapped_after_check_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "original"\n')
    missing = tmp_path / "does-not-exist.toml"
    _swap_target_after_check(monkeypatch, "pyproject.toml", lambda path: path.symlink_to(missing))
    assert project_for_root(root) is None


@pytest.mark.parametrize(
    "files",
    [
        {"README": "# a\x00\x1b\u200b\u202e\U000e0001\tb" + "x" * 150},
        {"README.rst": f"a\x00\x1b\u200b\u202e\U000e0001\tb{'x' * 150}\n{'=' * 160}\n"},
    ],
    ids=["readme-plain", "readme-rst"],
)
def test_readme_and_rst_titles_are_cleaned_and_capped(files: dict[str, str]) -> None:
    name = project_name(files)
    assert name is not None
    assert name.startswith("a")
    assert len(name) == MAX_PROJECT_CHARS
    assert not {unicodedata.category(char) for char in name} & {"Cc", "Cf", "Zl", "Zp", "Cs"}
    assert all(not 0xE0000 <= ord(char) < 0xE1000 for char in name)


def test_clean_happens_before_capping_and_trims_cut_whitespace() -> None:
    # Leading control/format/tag chars are stripped before the 100-char slice.
    dirty_prefix = "\x00\u200b\u202e\u2028\u2029\U000e0001" * 20
    assert project_name({"package.json": json.dumps({"name": dirty_prefix + "keep"})}) == "keep"

    # Spaces left at the end by the 100-char slice are stripped.
    padded = "a" * 95 + " " * 20 + "tail"
    result = project_name({"package.json": json.dumps({"name": padded})})
    assert result == "a" * 95

    # Valid text around a JSON lone surrogate survives.
    assert project_name({"package.json": '{"name": "\\ud800abc"}'}) == "abc"


def test_empty_after_cleaning_falls_through_all_candidates() -> None:
    files = {
        "pyproject.toml": '[project]\nname = "\\u0000\\u200b\\u202e"\n',
        "package.json": json.dumps({"name": "\u2028\u2029\x1b"}),
        "Cargo.toml": '[package]\nname = "\\u0007\\u200d"\n',
        "README.md": "# \x00\u200b\n",
        "README": "# \u202e\n",
        "README.rst": "\x00\u200b\n===\n",
    }
    assert project_name(files) is None

    files["README.rst"] = "Final\n=====\n"
    assert project_name(files) == "Final"


def test_project_for_root_skips_dirty_empty_manifest_and_cleans_next(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname = "\\u0000\\u200b\\u2028"\n')
    (root / "Cargo.toml").write_text(f'[package]\nname = "ok\\u0000\\u202e\\u200b\\n{"x" * 120}"\n')
    name = project_for_root(root)
    assert name is not None
    assert name.startswith("ok ")
    assert len(name) == MAX_PROJECT_CHARS
    assert not {unicodedata.category(char) for char in name} & {"Cc", "Cf", "Zl", "Zp", "Cs"}
