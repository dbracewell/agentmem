"""Fixtures for the command line tests."""

from pathlib import Path

import pytest

from agentmem.eval import selection


@pytest.fixture(autouse=True)
def _no_held_out_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run without ``eval/protocol/splits.toml``.

    These tests run fixture files under the names of guarded benchmarks, from the repository
    root. The guard has its own tests in ``tests/eval/test_selection.py``.
    """
    monkeypatch.setattr(selection, "SPLITS_PATH", tmp_path / "no-splits.toml")
