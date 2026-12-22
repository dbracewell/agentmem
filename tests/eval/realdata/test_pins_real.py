"""Local real files hash to their pins (small files: realdata; ``s`` and ``m``: bench)."""

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest

from agentmem.eval.datasets import graphrag_bench, locomo, longmemeval

KEEP_PINS = True  # see tests/eval/conftest.py


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


@pytest.mark.realdata
def test_locomo_pin(real_data: Callable[[str], Path]) -> None:
    assert locomo.SHA256 == _sha256(real_data("locomo/locomo10.json"))


@pytest.mark.realdata
def test_longmemeval_oracle_pin(real_data: Callable[[str], Path]) -> None:
    path = real_data("longmemeval/longmemeval_oracle.json")
    assert longmemeval.SHA256["oracle"] == _sha256(path)


@pytest.mark.realdata
@pytest.mark.parametrize("name", sorted(graphrag_bench.SHA256))
def test_graphrag_pins(name: str, real_data: Callable[[str], Path]) -> None:
    assert graphrag_bench.SHA256[name] == _sha256(real_data(f"graphrag_bench/{name}"))


@pytest.mark.bench
@pytest.mark.parametrize("variant", ["s", "m"])
def test_longmemeval_large_pins(variant: str, real_data: Callable[[str], Path]) -> None:
    path = real_data(f"longmemeval/longmemeval_{variant}_cleaned.json")
    assert longmemeval.SHA256[variant] == _sha256(path)
