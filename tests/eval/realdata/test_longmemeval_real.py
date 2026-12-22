"""LongMemEval loader against the real, git-ignored files in eval/data/longmemeval/."""

import tracemalloc
from itertools import islice

import pytest

from agentmem.eval.datasets import longmemeval

pytestmark = pytest.mark.realdata

_PEAK_LIMIT = 256 * 1024**2


def test_oracle_parses_fully_and_every_question_type_is_mapped(real_data):
    path = real_data("longmemeval/longmemeval_oracle.json")

    items = list(longmemeval.load(path))

    assert items
    assert all(item.inputs and item.question and item.gold_answer for item in items)
    assert {item.query_type for item in items} <= set(longmemeval._QUERY_TYPES.values())
    assert {item.category for item in items} <= set(longmemeval._QUERY_TYPES)
    assert all(item.category and item.group is None for item in items)


@pytest.mark.parametrize("name", ["s_cleaned", "m_cleaned"])
def test_s_and_m_load_three_items(real_data, name):
    path = real_data(f"longmemeval/longmemeval_{name}.json")

    items = list(longmemeval.load(path, limit=3))

    assert len(items) == 3
    assert all(item.inputs for item in items)


def test_m_with_limit_one_stays_under_256_mib(real_data):
    path = real_data("longmemeval/longmemeval_m_cleaned.json")

    tracemalloc.start()
    try:
        items = list(islice(longmemeval.load(path, limit=1), 1))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(items) == 1
    assert peak < _PEAK_LIMIT
