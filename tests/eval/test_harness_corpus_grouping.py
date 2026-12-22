import json
from datetime import UTC, datetime

from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import QueryType


def item(item_id: str, corpus: str, group: str | None = None) -> BenchItem:
    return BenchItem(
        group=group,
        item_id=item_id,
        inputs=(BenchInput(text=corpus, at=datetime(2025, 1, 1, tzinfo=UTC), source=corpus),),
        question=f"question {item_id}",
        gold_answer=corpus,
        query_type=QueryType.FACTUAL,
    )


class FakeSystem:
    def __init__(self, fail_ingest: str | None = None) -> None:
        self.fail_ingest = fail_ingest
        self.resets = 0
        self.ingests: list[str] = []
        self.memory: list[str] = []

    def reset(self) -> None:
        self.resets += 1
        self.memory = []

    def ingest(self, items) -> None:
        texts = [i.text for i in items]
        self.ingests.extend(texts)
        if self.fail_ingest in texts:
            raise RuntimeError("ingest broke")
        self.memory.extend(texts)

    def answer(self, question, as_of=None) -> str:
        return self.memory[0]


class FakeJudge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction) -> Verdict:
        return Verdict.CORRECT if gold_answer == prediction else Verdict.INCORRECT


def run(tmp_path, benchmark, items, system, **kwargs):
    return harness.run_benchmark(
        benchmark, items, system, FakeJudge(), Settings(), tmp_path / "out", **kwargs
    )


def lines(tmp_path, benchmark):
    path = tmp_path / "out" / "results" / f"{benchmark}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_one_corpus_is_ingested_once(tmp_path):
    system = FakeSystem()
    items = [item(f"q{n}", "A", "A") for n in range(5)]
    result = run(tmp_path, "graphrag-bench", items, system)

    assert system.resets == 1
    assert system.ingests == ["A"]
    assert result.summary["resets"] == 1
    assert result.summary["ingests"] == 1
    assert result.summary["ingest_seconds"] >= 0
    assert result.summary["answered"] == 5


def test_only_consecutive_items_of_a_group_share_an_ingest(tmp_path):
    system = FakeSystem()
    items = [item("q1", "A", "A"), item("q2", "A", "A"), item("q3", "B", "B")]
    items.append(item("q4", "A", "A"))
    result = run(tmp_path, "graphrag-bench", items, system)

    assert system.ingests == ["A", "B", "A"]
    written = lines(tmp_path, "graphrag-bench")
    assert [line["item_id"] for line in written] == ["q1", "q2", "q3", "q4"]
    assert [line["prediction"] for line in written] == ["A", "A", "B", "A"]
    assert result.summary["judge_correct"] == 4


def test_limit_applies_before_grouping(tmp_path):
    system = FakeSystem()
    items = [item("q1", "A", "A"), item("q2", "B", "B"), item("q3", "B", "B")]
    result = run(tmp_path, "graphrag-bench", items, system, limit=2)

    assert system.ingests == ["A", "B"]
    assert result.summary["items"] == 2


def test_ingest_failure_is_recorded_for_that_corpus_only(tmp_path):
    system = FakeSystem(fail_ingest="A")
    items = [item("q1", "A", "A"), item("q2", "A", "A"), item("q3", "B", "B")]
    result = run(tmp_path, "graphrag-bench", items, system)

    written = lines(tmp_path, "graphrag-bench")
    assert [line["error"] is None for line in written] == [False, False, True]
    assert "ingest broke" in written[0]["error"]
    assert result.summary["errors"] == 2


def test_items_without_a_group_reset_and_ingest_per_item(tmp_path):
    system = FakeSystem()
    result = run(tmp_path, "longmemeval", [item(f"q{n}", "A") for n in range(3)], system)

    assert system.resets == 3
    assert system.ingests == ["A", "A", "A"]
    assert result.summary["resets"] == 3
    assert result.summary["ingests"] == 3
