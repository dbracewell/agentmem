"""Fixtures for the benchmark tests."""

from collections.abc import Callable
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _unpinned_downloads(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Mocked downloads serve made-up bodies, so clear the real pins unless a module keeps them.

    A test module sets ``KEEP_PINS = True`` to test against the real pins.
    """
    if getattr(request.module, "KEEP_PINS", False):
        return
    from agentmem.eval.datasets import graphrag_bench, locomo, longmemeval

    monkeypatch.setattr(locomo, "SHA256", None)
    monkeypatch.setattr(longmemeval, "SHA256", {})
    monkeypatch.setattr(graphrag_bench, "SHA256", {})


@pytest.fixture
def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@pytest.fixture
def real_data(repo_root: Path) -> Callable[[str], Path]:
    """Resolve ``eval/data/<relative>`` from the repo root; skip when the file is missing."""

    def resolve(relative: str) -> Path:
        path = repo_root / "eval" / "data" / relative
        if not path.is_file():
            pytest.skip(f"real dataset not present: {path}")
        return path

    return resolve
