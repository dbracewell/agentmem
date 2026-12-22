"""GraphRAG-Bench loader against the real local files (skips when they are missing)."""

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import pytest

from agentmem.eval.datasets import graphrag_bench
from agentmem.models import QueryType

pytestmark = pytest.mark.realdata

FILES = (
    "Corpus/medical.json",
    "Corpus/novel.json",
    "Questions/medical_questions.json",
    "Questions/novel_questions.json",
)


@pytest.fixture
def directory(real_data: Callable[[str], Path]) -> Path:
    paths = [real_data(f"graphrag_bench/{name}") for name in FILES]
    return paths[0].parents[1]


def test_both_subsets_parse(directory: Path) -> None:
    items = list(graphrag_bench.load(directory))

    ids = [item.item_id for item in items]
    assert len(ids) == len(set(ids))
    assert any(i.startswith("Medical-") for i in ids)
    assert any(i.startswith("Novel-") for i in ids)
    for item in items:
        assert item.question
        assert item.gold_answer
        (corpus,) = item.inputs
        assert corpus.text
        assert corpus.source


def test_every_question_type_is_mapped(directory: Path) -> None:
    seen: Counter[str] = Counter()
    for subset in graphrag_bench.SUBSETS:
        path = directory / "Questions" / f"{subset}_questions.json"
        entries = json.loads(path.read_text("utf-8"))
        seen.update(entry["question_type"] for entry in entries)

    assert seen
    assert set(seen) <= set(graphrag_bench._QUERY_TYPES)
    items = list(graphrag_bench.load(directory))
    assert len(items) == sum(seen.values())
    assert {item.query_type for item in items} <= set(QueryType)
    assert Counter(item.category for item in items) == seen


def test_groups_name_the_subset_and_corpus(directory: Path) -> None:
    items = list(graphrag_bench.load(directory))

    inputs = {}
    for item in items:
        subset = "medical" if item.item_id.startswith("Medical-") else "novel"
        (corpus,) = item.inputs
        assert item.group == f"{subset}/{corpus.source}", item.item_id
        assert inputs.setdefault(item.group, item.inputs) == item.inputs, item.item_id
