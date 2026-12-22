"""Additional tester checks for S-042: summary breakdowns, compression ratio and usage."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.baselines.base import MemorySystem
from agentmem.eval.runs import RunDir
from agentmem.eval.summary import summarize
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm.base import LLMError
from agentmem.llm.usage import Usage
from agentmem.models import GraphStats, QueryType

BREAKDOWN_KEYS = {
    "items",
    "answered",
    "judged",
    "unparseable",
    "errors",
    "judge_errors",
    "judge_accuracy",
    "token_f1",
}

USAGE_COUNT_KEYS = {
    "calls",
    "failed_calls",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "calls_without_usage",
}


def _item(
    n: int,
    query_type: QueryType = QueryType.FACTUAL,
    category: str | None = None,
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


class _Plain:
    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        pass

    def answer(self, question, as_of=None) -> str:
        return "gold"


class _Judge:
    model_id = "fake-judge"

    def __init__(self, verdict: Verdict | Exception = Verdict.CORRECT) -> None:
        self.verdict = verdict

    def judge(self, question, gold_answer, prediction) -> Verdict:
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict


def _run(out: Path, items, system, judge=None) -> dict:
    result = harness.run_benchmark("locomo", items, system, judge or _Judge(), Settings(), out)
    assert summarize(RunDir(out)) == result.summary
    return result.summary


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(text) for text in path.read_text().split("\n")[:-1]]


def test_memory_system_protocol_unchanged():
    assert not hasattr(MemorySystem, "graph_stats")
    assert not hasattr(MemorySystem, "usage")


def test_non_callable_graph_stats_and_usage_are_ignored(tmp_path):
    class AttrOnly(_Plain):
        graph_stats = GraphStats(entities=2, merged_entities=1, claims=3, active_claims=1)
        usage = {"extraction": Usage(calls=5, prompt_tokens=100)}

    summary = _run(tmp_path, [_item(1)], AttrOnly())

    assert (summary["answered"], summary["errors"]) == (1, 0)
    assert summary["compression_ratio"] is None
    assert summary["usage"] is None
    (record,) = _jsonl(tmp_path / "ingests.jsonl")
    assert "graph_stats" not in record
    assert "usage" not in record
    (line,) = _jsonl(tmp_path / "results" / "locomo.jsonl")
    assert line["usage"] is None


def test_only_graph_stats_or_only_usage(tmp_path):
    class OnlyGraph(_Plain):
        def graph_stats(self) -> GraphStats:
            return GraphStats(entities=3, merged_entities=1, claims=4, active_claims=2)

    class OnlyUsage(_Plain):
        def __init__(self) -> None:
            self._used = {"synthesis": Usage()}

        def answer(self, question, as_of=None) -> str:
            self._used["synthesis"] += Usage(calls=1, prompt_tokens=7, completion_tokens=3)
            return "gold"

        def usage(self) -> dict[str, Usage]:
            return dict(self._used)

    g_summary = _run(tmp_path / "graph", [_item(1)], OnlyGraph())
    assert g_summary["compression_ratio"] == pytest.approx((3 + 1 + 4) / (3 + 2))
    assert g_summary["usage"] is None

    u_summary = _run(tmp_path / "usage", [_item(1)], OnlyUsage())
    assert u_summary["compression_ratio"] is None
    assert u_summary["usage"] == {
        "ingest": {},
        "answer": {
            "synthesis": {
                "calls": 1,
                "failed_calls": 0,
                "prompt_tokens": 7,
                "completion_tokens": 3,
                "reasoning_tokens": 0,
                "cached_tokens": 0,
                "calls_without_usage": 0,
            }
        },
    }


def test_multi_task_usage_sums_all_token_fields_and_omits_zero_delta_tasks(tmp_path):
    class MultiTask(_Plain):
        def __init__(self) -> None:
            self._used = {
                "extraction": Usage(),
                "gardener": Usage(),
                "routing": Usage(),
                "synthesis": Usage(),
                "idle": Usage(),
            }

        def ingest(self, items) -> None:
            self._used["extraction"] += Usage(
                calls=2,
                failed_calls=1,
                prompt_tokens=20,
                completion_tokens=5,
                reasoning_tokens=3,
                cached_tokens=4,
                calls_without_usage=1,
                model_replies={"ext-model": 1},
            )
            self._used["gardener"] += Usage(
                calls=1,
                prompt_tokens=10,
                completion_tokens=2,
                model_replies={"grd-model": 1},
            )

        def answer(self, question, as_of=None) -> str:
            self._used["routing"] += Usage(calls=1, prompt_tokens=4, completion_tokens=1)
            self._used["synthesis"] += Usage(
                calls=1,
                prompt_tokens=12,
                completion_tokens=6,
                reasoning_tokens=2,
                cached_tokens=5,
                model_replies={"syn-model": 1},
            )
            return "gold"

        def usage(self) -> dict[str, Usage]:
            return dict(self._used)

    summary = _run(tmp_path, [_item(1, group="g"), _item(2, group="g"), _item(3)], MultiTask())

    assert set(summary["usage"]["ingest"]) == {"extraction", "gardener"}
    assert set(summary["usage"]["answer"]) == {"routing", "synthesis"}
    assert summary["usage"]["ingest"]["extraction"] == {
        "calls": 4,
        "failed_calls": 2,
        "prompt_tokens": 40,
        "completion_tokens": 10,
        "reasoning_tokens": 6,
        "cached_tokens": 8,
        "calls_without_usage": 2,
    }
    assert summary["usage"]["ingest"]["gardener"]["calls"] == 2
    assert summary["usage"]["answer"]["routing"]["prompt_tokens"] == 12
    assert summary["usage"]["answer"]["synthesis"] == {
        "calls": 3,
        "failed_calls": 0,
        "prompt_tokens": 36,
        "completion_tokens": 18,
        "reasoning_tokens": 6,
        "cached_tokens": 15,
        "calls_without_usage": 0,
    }
    for record in _jsonl(tmp_path / "ingests.jsonl"):
        assert set(record["usage"]) == {"extraction", "gardener"}
        for counts in record["usage"].values():
            assert set(counts) == USAGE_COUNT_KEYS
    for line in _jsonl(tmp_path / "results" / "locomo.jsonl"):
        assert set(line["usage"]) == {"routing", "synthesis"}
        for counts in line["usage"].values():
            assert set(counts) == USAGE_COUNT_KEYS


def test_usage_raising_after_answer_sets_line_usage_null_and_continues(tmp_path):
    class FlakyUsage(_Plain):
        calls = 0

        def usage(self) -> dict[str, Usage]:
            self.calls += 1
            if self.calls == 4:
                raise RuntimeError("usage broke after answer")
            return {"synthesis": Usage(calls=1)}

    summary = _run(tmp_path, [_item(1)], FlakyUsage())

    assert (summary["answered"], summary["errors"]) == (1, 0)
    (line,) = _jsonl(tmp_path / "results" / "locomo.jsonl")
    assert line["usage"] is None


def test_all_failed_ingests_give_null_compression_and_ingest_only_usage(tmp_path):
    class AlwaysFailIngest(_Plain):
        def __init__(self) -> None:
            self._used = {"extraction": Usage()}

        def ingest(self, items) -> None:
            self._used["extraction"] += Usage(calls=2, failed_calls=2)
            raise LLMError("endpoint down")

        def graph_stats(self) -> GraphStats:
            return GraphStats(entities=1, claims=1, active_claims=1)

        def usage(self) -> dict[str, Usage]:
            return dict(self._used)

    summary = _run(tmp_path, [_item(1), _item(2)], AlwaysFailIngest())

    assert summary["compression_ratio"] is None
    assert summary["answered"] == 0
    assert summary["errors"] == 2
    assert summary["usage"]["ingest"]["extraction"]["failed_calls"] == 4
    assert summary["usage"]["answer"] == {}
    assert all("graph_stats" not in r for r in _jsonl(tmp_path / "ingests.jsonl"))


def test_extraction_failure_rate_is_null_when_chunks_are_zero(tmp_path):
    class ZeroChunks(_Plain):
        def ingest_stats(self) -> dict[str, int]:
            return {"extraction_chunks": 0, "extraction_failed": 0}

    assert _run(tmp_path, [_item(1)], ZeroChunks())["extraction_failure_rate"] is None


def test_latency_p50_even_count_and_all_errors(tmp_path):
    _run(tmp_path / "even", [_item(1), _item(2), _item(3), _item(4)], _Plain())
    path = tmp_path / "even" / "results" / "locomo.jsonl"
    lines = _jsonl(path)
    for line, secs in zip(lines, (10.0, 1.0, 3.0, 2.0), strict=True):
        line["latency_seconds"] = secs
    path.write_text("".join(f"{json.dumps(line)}\n" for line in lines))
    assert summarize(RunDir(tmp_path / "even"))["latency_p50_seconds"] == pytest.approx(2.5)

    class AllError(_Plain):
        def answer(self, question, as_of=None) -> str:
            raise RuntimeError("boom")

    assert _run(tmp_path / "err", [_item(1)], AllError())["latency_p50_seconds"] is None


def test_unjudged_without_judge_error_and_empty_categories(tmp_path):
    items = [_item(1, QueryType.GLOBAL), _item(2, QueryType.FACTUAL)]
    _run(tmp_path, items, _Plain())
    path = tmp_path / "results" / "locomo.jsonl"
    first, second = _jsonl(path)
    second["verdict"] = None
    path.write_text(f"{json.dumps(first)}\n{json.dumps(second)}\n")

    summary = summarize(RunDir(tmp_path))

    assert summary["by_category"] == {}
    assert list(summary["by_query_type"]) == [str(QueryType.FACTUAL), str(QueryType.GLOBAL)]
    for bucket in summary["by_query_type"].values():
        assert set(bucket) == BREAKDOWN_KEYS
    assert (summary["unjudged"], summary["judge_errors"], summary["errors"]) == (1, 0, 0)
    assert summary["by_query_type"][str(QueryType.FACTUAL)] == {
        "items": 1,
        "answered": 1,
        "judged": 0,
        "unparseable": 0,
        "errors": 0,
        "judge_errors": 0,
        "judge_accuracy": None,
        "token_f1": 1.0,
    }


def test_judge_error_is_bounded_and_single_line(tmp_path):
    _run(tmp_path, [_item(1)], _Plain(), _Judge(LLMError("x" * 500 + "\nsecret\n" + "y" * 500)))
    (line,) = _jsonl(tmp_path / "results" / "locomo.jsonl")
    assert line["judge_error"].startswith("LLMError: ")
    assert len(line["judge_error"]) <= 300
    assert "\n" not in line["judge_error"]
