from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import QueryType


def _input(text, day):
    return BenchInput(text=text, at=datetime(2025, 1, day, tzinfo=UTC))


def _item(*inputs):
    return BenchItem(
        item_id="i1",
        inputs=inputs,
        question="q",
        gold_answer="a",
        query_type=QueryType.FACTUAL,
    )


def test_bench_item_accepts_ordered_inputs_and_defaults():
    item = _item(_input("one", 1), _input("two", 1), _input("three", 2))
    assert [i.text for i in item.inputs] == ["one", "two", "three"]
    assert item.as_of is None
    assert item.tests_update is False


def test_bench_item_rejects_unordered_or_empty_inputs():
    with pytest.raises(ValidationError, match="ordered by time"):
        _item(_input("late", 5), _input("early", 1))
    with pytest.raises(ValidationError):
        _item()


def test_bench_input_rejects_empty_text():
    with pytest.raises(ValidationError):
        _input("", 1)


def test_verdict_values():
    assert {v.value for v in Verdict} == {"correct", "incorrect", "unparseable"}
