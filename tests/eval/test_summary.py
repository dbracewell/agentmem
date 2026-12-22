"""The summary by type and category, the compression ratio and model usage (S-042)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.runs import RunDir
from agentmem.eval.summary import summarize
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm.base import LLMError
from agentmem.llm.usage import Usage
from agentmem.models import GraphStats, QueryType


def item(
    n: int,
    query_type: QueryType = QueryType.FACTUAL,
    category: str | None = "a",
    group: str | None = None,
) -> BenchItem:
    return BenchItem(
        item_id=f"q{n}",
        inputs=(BenchInput(text=f"corpus {group or n}", at=datetime(2025, 1, 1, tzinfo=UTC)),),
        question=f"question {n}",
        gold_answer="gold",
        query_type=query_type,
        category=category,
        group=group,
    )


class Plain:
    """A system with none of the optional methods."""

    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        pass

    def answer(self, question, as_of=None) -> str:
        return "gold"


class Stub(Plain):
    """Graph stats and usage: each ingest makes 3 extraction calls, each answer 1 synthesis call."""

    def __init__(self, graphs: list[GraphStats] | None = None) -> None:
        self.graphs = graphs or []
        self.ingests = 0
        self.used = {"extraction": Usage(), "synthesis": Usage()}

    def ingest(self, items) -> None:
        self.ingests += 1
        self.used["extraction"] += Usage(calls=3, prompt_tokens=30, completion_tokens=6)

    def answer(self, question, as_of=None) -> str:
        self.used["synthesis"] += Usage(
            calls=1, prompt_tokens=10, completion_tokens=2, model_replies={"m": 1}
        )
        return "gold"

    def graph_stats(self) -> GraphStats:
        return self.graphs[self.ingests - 1] if self.graphs else GraphStats()

    def usage(self) -> dict[str, Usage]:
        return dict(self.used)


class Judge:
    model_id = "fake-judge"

    def __init__(self, verdicts: dict[str, Verdict | Exception] | None = None) -> None:
        self.verdicts = verdicts or {}

    def judge(self, question, gold_answer, prediction) -> Verdict:
        verdict = self.verdicts.get(question, Verdict.CORRECT)
        if isinstance(verdict, Exception):
            raise verdict
        return verdict


def run(out: Path, items, system, judge=None) -> dict:
    result = harness.run_benchmark("locomo", items, system, judge or Judge(), Settings(), out)
    assert summarize(RunDir(out)) == result.summary
    return result.summary


def jsonl(path: Path) -> list[dict]:
    return [json.loads(text) for text in path.read_text().split("\n")[:-1]]


def test_scores_by_query_type_and_category(tmp_path):
    class Failing(Plain):
        def answer(self, question, as_of=None) -> str:
            if question == "question 3":
                raise RuntimeError("no answer")
            return "gold" if question != "question 2" else "other"

    items = [
        item(1),
        item(2),
        item(3, category="b"),
        item(4, QueryType.TEMPORAL, "b"),
        item(5, QueryType.TEMPORAL, None),
    ]
    judge = Judge(
        {
            "question 2": Verdict.INCORRECT,
            "question 4": Verdict.UNPARSEABLE,
            "question 5": LLMError("judge down"),
        }
    )

    summary = run(tmp_path, items, Failing(), judge)

    assert summary["by_query_type"] == {
        str(QueryType.FACTUAL): {
            "items": 3,
            "answered": 2,
            "judged": 2,
            "unparseable": 0,
            "errors": 1,
            "judge_errors": 0,
            "judge_accuracy": 0.5,
            "token_f1": 0.5,
        },
        str(QueryType.TEMPORAL): {
            "items": 2,
            "answered": 1,
            "judged": 0,
            "unparseable": 1,
            "errors": 1,
            "judge_errors": 1,
            "judge_accuracy": None,
            "token_f1": 1.0,
        },
    }
    assert set(summary["by_category"]) == {"a", "b"}
    assert summary["by_category"]["b"] == {
        "items": 2,
        "answered": 1,
        "judged": 0,
        "unparseable": 1,
        "errors": 1,
        "judge_errors": 0,
        "judge_accuracy": None,
        "token_f1": 1.0,
    }
    assert summary["judge_errors"] == 1
    assert summary["unjudged"] == 0
    lines = jsonl(tmp_path / "results" / "locomo.jsonl")
    assert lines[4]["judge_error"] == "LLMError: judge down"
    assert [line["judge_error"] for line in lines[:4]] == [None] * 4


def test_answered_lines_without_a_verdict_are_unjudged(tmp_path):
    run(tmp_path, [item(1), item(2)], Plain())
    path = tmp_path / "results" / "locomo.jsonl"
    first, second = jsonl(path)
    second.update(verdict=None, judge_error="LLMError: down")
    path.write_text(f"{json.dumps(first)}\n{json.dumps(second)}\n")

    summary = summarize(RunDir(tmp_path))

    assert (summary["unjudged"], summary["judge_errors"], summary["judge_judged"]) == (1, 1, 1)
    assert summary["by_category"]["a"]["answered"] == 2
    assert summary["by_category"]["a"]["judged"] == 1


def test_latency_median(tmp_path):
    run(tmp_path, [item(1), item(2), item(3)], Plain())
    path = tmp_path / "results" / "locomo.jsonl"
    lines = jsonl(path)
    for line, seconds in zip(lines, (9.0, 1.0, 2.0), strict=True):
        line["latency_seconds"] = seconds
    path.write_text("".join(f"{json.dumps(line)}\n" for line in lines))

    assert summarize(RunDir(tmp_path))["latency_p50_seconds"] == 2.0


def test_extraction_failure_rate(tmp_path):
    class Counting(Plain):
        chunks = 0
        failed = 0

        def ingest(self, items) -> None:
            self.chunks += 4
            self.failed += 1

        def ingest_stats(self) -> dict[str, int]:
            return {"extraction_chunks": self.chunks, "extraction_failed": self.failed}

    assert run(tmp_path, [item(1), item(2)], Counting())["extraction_failure_rate"] == 0.25


def test_compression_ratio_sums_the_graphs_of_all_ingests(tmp_path):
    graphs = [
        GraphStats(entities=2, merged_entities=1, claims=5, active_claims=2, documents=7),
        GraphStats(entities=4, merged_entities=0, claims=2, active_claims=2),
    ]
    items = [item(1, group="g"), item(2, group="g"), item(3)]

    summary = run(tmp_path, items, Stub(graphs))

    assert summary["compression_ratio"] == pytest.approx((8 + 6) / (4 + 6))
    records = jsonl(tmp_path / "ingests.jsonl")
    assert [record["graph_stats"] for record in records] == [g.model_dump() for g in graphs]


def test_compression_ratio_of_an_empty_graph_is_null(tmp_path):
    assert run(tmp_path, [item(1)], Stub())["compression_ratio"] is None


def test_usage_per_line_ingest_phase_and_task(tmp_path):
    items = [item(1, group="g"), item(2, group="g"), item(3)]

    summary = run(tmp_path, items, Stub())

    one_answer = {
        "calls": 1,
        "failed_calls": 0,
        "prompt_tokens": 10,
        "completion_tokens": 2,
        "reasoning_tokens": 0,
        "cached_tokens": 0,
        "calls_without_usage": 0,
    }
    lines = jsonl(tmp_path / "results" / "locomo.jsonl")
    assert [line["usage"] for line in lines] == [{"synthesis": one_answer}] * 3
    records = jsonl(tmp_path / "ingests.jsonl")
    assert [record["usage"]["extraction"]["calls"] for record in records] == [3, 3]
    assert all(set(record["usage"]) == {"extraction"} for record in records)
    assert summary["usage"]["answer"] == {
        "synthesis": {**one_answer, "calls": 3, "prompt_tokens": 30, "completion_tokens": 6}
    }
    assert summary["usage"]["ingest"]["extraction"]["calls"] == 6
    assert summary["usage"]["ingest"]["extraction"]["prompt_tokens"] == 60
    assert set(summary["usage"]["ingest"]) == {"extraction"}


def test_failed_calls_are_counted_for_a_failed_ingest_and_answer(tmp_path):
    class Failing(Stub):
        def ingest(self, items) -> None:
            if items[0].text == "corpus 1":
                self.used["extraction"] += Usage(calls=1, failed_calls=1)
                raise LLMError("down")
            super().ingest(items)

        def answer(self, question, as_of=None) -> str:
            self.used["synthesis"] += Usage(calls=1, failed_calls=1)
            raise LLMError("down")

    summary = run(tmp_path, [item(1), item(2)], Failing())

    assert summary["usage"]["ingest"]["extraction"]["failed_calls"] == 1
    assert summary["usage"]["answer"]["synthesis"]["failed_calls"] == 1
    failed, succeeded = jsonl(tmp_path / "ingests.jsonl")
    assert "graph_stats" not in failed
    assert "graph_stats" in succeeded


def test_a_system_without_the_optional_methods_completes(tmp_path):
    summary = run(tmp_path, [item(1)], Plain())

    assert summary["answered"] == 1
    assert summary["compression_ratio"] is None
    assert summary["extraction_failure_rate"] is None
    assert summary["usage"] is None
    (record,) = jsonl(tmp_path / "ingests.jsonl")
    assert "usage" not in record and "graph_stats" not in record
    (line,) = jsonl(tmp_path / "results" / "locomo.jsonl")
    assert line["usage"] is None


def test_optional_methods_that_raise_do_not_fail_the_run(tmp_path):
    class Broken(Plain):
        def graph_stats(self) -> GraphStats:
            raise RuntimeError("no stats")

        def usage(self) -> dict[str, Usage]:
            raise RuntimeError("no usage")

    summary = run(tmp_path, [item(1)], Broken())

    assert (summary["answered"], summary["errors"]) == (1, 0)
    assert summary["compression_ratio"] is None
    assert summary["usage"] is None


def test_no_items(tmp_path):
    summary = run(tmp_path, [], Stub())

    assert summary["by_query_type"] == {} == summary["by_category"]
    assert summary["latency_p50_seconds"] is None
    assert summary["usage"] is None
