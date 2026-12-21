"""Fixtures for the benchmark tests."""

from collections.abc import Callable
from pathlib import Path

import pytest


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
