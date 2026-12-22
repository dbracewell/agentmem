"""Fixtures for the benchmark tests."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest


class _NoPins(dict[str, Any]):
    """A pin table that has every key, with no digest: the explicit opt-out from pinning."""

    def __contains__(self, key: object) -> bool:
        return True

    def __missing__(self, key: str) -> None:
        return None


@pytest.fixture(autouse=True)
def _unpinned_downloads(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear the real pins only for modules that opt out with ``UNPINNED_DOWNLOADS = True``.

    Mocked downloads that serve made-up bodies set it; every other test runs with real pins.
    """
    if not getattr(request.module, "UNPINNED_DOWNLOADS", False):
        return
    from agentmem.eval.datasets import graphrag_bench, locomo, longmemeval

    monkeypatch.setattr(locomo, "SHA256", None)
    monkeypatch.setattr(longmemeval, "SHA256", _NoPins())
    monkeypatch.setattr(graphrag_bench, "SHA256", _NoPins())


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
