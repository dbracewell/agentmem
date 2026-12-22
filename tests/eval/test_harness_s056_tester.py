"""Extra checks for GraphRAG-Bench corpus grouping in the eval harness (S-056)."""

import json
from datetime import UTC, datetime
from pathlib import Path

from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.datasets import graphrag_bench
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


class RecordingSystem:
    def __init__(
        self,
        *,
        fail_reset_on: int | None = None,
        fail_answer_on: str | None = None,
    ) -> None:
        self.fail_reset_on = fail_reset_on
        self.fail_answer_on = fail_answer_on
        self.resets = 0
        self.ingests: list[tuple[str, ...]] = []
        self.memory: list[str] = []

    def reset(self) -> None:
        self.resets += 1
        self.memory = []
        if self.fail_reset_on == self.resets:
            raise RuntimeError("reset broke")

    def ingest(self, items) -> None:
        texts = tuple(i.text for i in items)
        self.ingests.append(texts)
        self.memory.extend(texts)

    def answer(self, question, as_of=None) -> str:
        if self.fail_answer_on and self.fail_answer_on in question:
            raise RuntimeError("answer broke")
        return self.memory[0]


class FakeJudge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction) -> Verdict:
        return Verdict.CORRECT if gold_answer == prediction else Verdict.INCORRECT


def _write_subset(
    root: Path, subset: str, corpora: list[dict[str, str]], questions: list[dict[str, str]]
) -> None:
    (root / "Corpus").mkdir(parents=True, exist_ok=True)
    (root / "Questions").mkdir(parents=True, exist_ok=True)
    (root / "Corpus" / f"{subset}.json").write_text(json.dumps(corpora), encoding="utf-8")
    (root / "Questions" / f"{subset}_questions.json").write_text(
        json.dumps(questions), encoding="utf-8"
    )


def _run(tmp_path: Path, benchmark: str, items, system: RecordingSystem, **kwargs):
    return harness.run_benchmark(
        benchmark, items, system, FakeJudge(), Settings(), tmp_path / "out", **kwargs
    )


def _summary_file(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))


def _results(tmp_path: Path, benchmark: str) -> list[dict]:
    path = tmp_path / "out" / "results" / f"{benchmark}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_graphrag_bench_loader_one_corpus_five_questions_ingests_once(tmp_path):
    data = tmp_path / "data"
    _write_subset(
        data,
        "medical",
        [{"corpus_name": "med-1", "context": "Medical corpus text."}],
        [
            {
                "id": f"m{i}",
                "source": "med-1",
                "question": f"Medical question {i}?",
                "answer": "Medical corpus text.",
                "question_type": "Fact Retrieval",
            }
            for i in range(5)
        ],
    )
    system = RecordingSystem()
    result = _run(tmp_path, "graphrag-bench", graphrag_bench.load(data), system)

    assert system.resets == 1
    assert system.ingests == [("Medical corpus text.",)]
    summary = _summary_file(tmp_path)
    assert summary == result.summary
    assert summary["grouped_by_corpus"] is True
    assert summary["resets"] == 1
    assert summary["ingests"] == 1
    assert isinstance(summary["ingest_seconds"], float)
    assert summary["ingest_seconds"] >= 0
    assert summary["items"] == 5
    assert summary["answered"] == 5
    assert [row["item_id"] for row in _results(tmp_path, "graphrag-bench")] == [
        f"m{i}" for i in range(5)
    ]


def test_graphrag_bench_loader_two_subsets_preserves_order_and_corpora(tmp_path):
    data = tmp_path / "data"
    _write_subset(
        data,
        "medical",
        [
            {"corpus_name": "c1", "context": "Corpus one"},
            {"corpus_name": "c2", "context": "Corpus two"},
        ],
        [
            {
                "id": "q1",
                "source": "c1",
                "question": "Q1?",
                "answer": "Corpus one",
                "question_type": "Fact Retrieval",
            },
            {
                "id": "q2",
                "source": "c2",
                "question": "Q2?",
                "answer": "Corpus two",
                "question_type": "Complex Reasoning",
            },
            {
                "id": "q3",
                "source": "c1",
                "question": "Q3?",
                "answer": "Corpus one",
                "question_type": "Contextual Summarize",
            },
        ],
    )
    _write_subset(
        data,
        "novel",
        [{"corpus_name": "c1", "context": "Novel corpus one"}],
        [
            {
                "id": "n1",
                "source": "c1",
                "question": "N1?",
                "answer": "Novel corpus one",
                "question_type": "Fact Retrieval",
            },
        ],
    )
    system = RecordingSystem()
    _run(tmp_path, "graphrag-bench", graphrag_bench.load(data), system)

    assert system.resets == 4
    assert system.ingests == [
        ("Corpus one",),
        ("Corpus two",),
        ("Corpus one",),
        ("Novel corpus one",),
    ]
    rows = _results(tmp_path, "graphrag-bench")
    assert [row["item_id"] for row in rows] == ["q1", "q2", "q3", "n1"]
    assert [row["prediction"] for row in rows] == [
        "Corpus one",
        "Corpus two",
        "Corpus one",
        "Novel corpus one",
    ]
    summary = _summary_file(tmp_path)
    assert summary["resets"] == 4
    assert summary["ingests"] == 4
    assert summary["judge_correct"] == 4


def test_longmemeval_summary_records_ungrouped_per_item_counts(tmp_path):
    system = RecordingSystem()
    _run(tmp_path, "longmemeval", [item("l1", "A"), item("l2", "A")], system)

    summary = _summary_file(tmp_path)
    assert summary["grouped_by_corpus"] is False
    assert summary["resets"] == 2
    assert summary["ingests"] == 2
    assert isinstance(summary["ingest_seconds"], float)
    assert summary["ingest_seconds"] >= 0


def test_reset_failure_skips_ingest_for_that_corpus_only(tmp_path):
    system = RecordingSystem(fail_reset_on=1)
    items = [item("q1", "A", "A"), item("q2", "A", "A"), item("q3", "B", "B")]
    _run(tmp_path, "graphrag-bench", items, system)

    assert system.resets == 2
    assert system.ingests == [("B",)]
    rows = _results(tmp_path, "graphrag-bench")
    assert [row["error"] is None for row in rows] == [False, False, True]
    assert "reset broke" in rows[0]["error"]
    summary = _summary_file(tmp_path)
    assert summary["resets"] == 2
    assert summary["ingests"] == 1
    assert summary["errors"] == 2
    assert summary["answered"] == 1


def test_answer_failure_does_not_reingest_or_abort_corpus(tmp_path):
    system = RecordingSystem(fail_answer_on="q2")
    items = [item("q1", "A", "A"), item("q2", "A", "A"), item("q3", "A", "A")]
    _run(tmp_path, "graphrag-bench", items, system)

    assert system.resets == 1
    assert system.ingests == [("A",)]
    rows = _results(tmp_path, "graphrag-bench")
    assert [row["error"] is None for row in rows] == [True, False, True]
    assert "answer broke" in rows[1]["error"]


def test_limit_zero_on_graphrag_bench_does_not_reset_or_ingest(tmp_path):
    system = RecordingSystem()
    _run(tmp_path, "graphrag-bench", [item("q1", "A")], system, limit=0)

    assert system.resets == 0
    assert system.ingests == []
    assert _results(tmp_path, "graphrag-bench") == []
    summary = _summary_file(tmp_path)
    assert summary["grouped_by_corpus"] is False
    assert summary["resets"] == 0
    assert summary["ingests"] == 0
    assert summary["ingest_seconds"] == 0.0


def test_limit_stops_reading_stream_at_limit(tmp_path):
    seen = 0

    def stream():
        nonlocal seen
        for n in range(5):
            seen += 1
            yield item(f"q{n}", "A")
        raise AssertionError("read past limit")

    result = _run(tmp_path, "longmemeval", stream(), RecordingSystem(), limit=2)

    assert result.summary["items"] == 2
    assert seen == 2
