"""LoCoMo loader against the real local file (skips when ``eval/data/locomo`` is absent)."""

from collections.abc import Callable
from pathlib import Path

import pytest

from agentmem.eval.datasets import locomo

pytestmark = pytest.mark.realdata


def test_real_locomo_parses_fully(real_data: Callable[[str], Path]) -> None:
    items = list(locomo.load(real_data("locomo/locomo10.json")))

    assert len(items) > 0
    for item in items:
        assert item.inputs, item.item_id
        assert item.question.strip(), item.item_id
        assert item.gold_answer.strip(), item.item_id
        assert all(piece.text and piece.source for piece in item.inputs), item.item_id
    assert len({item.item_id for item in items}) == len(items)
