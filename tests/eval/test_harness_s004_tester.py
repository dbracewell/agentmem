"""Additional S-004 tests for ingest_stats in harness summaries and AgentMemSystem."""

import json
from datetime import UTC, datetime

import pytest

from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.baselines.agentmem_adapter import AgentMemSystem
from agentmem.eval.baselines.base import MemorySystem
from agentmem.eval.baselines.vector_rag import VectorRAG
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.ingest.pipeline import ExtractionFailed
from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import QueryType

OLD = datetime(2024, 1, 1, tzinfo=UTC)

LEGACY_SUMMARY_KEYS = {
    "benchmark",
    "system",
    "items",
    "answered",
    "errors",
    "judge_accuracy",
    "judge_correct",
    "judge_judged",
    "judge_unparseable",
    "contradiction_accuracy",
    "contradiction_judged",
    "token_f1",
    "exact_match",
    "latency_p95_seconds",
    "throughput_items_per_second",
    "vram_mib",
    "grouped_by_corpus",
    "resets",
    "ingests",
    "ingest_seconds",
    "latency_p50_seconds",
    "judge_errors",
    "unjudged",
    "by_query_type",
    "by_category",
    "extraction_failure_rate",
    "compression_ratio",
    "usage",
}


def _item(item_id: str, text: str = "Alice lives in Paris.") -> BenchItem:
    return BenchItem(
        item_id=item_id,
        inputs=(BenchInput(text=text, at=OLD),),
        question="Where does Alice live?",
        gold_answer="Paris",
        query_type=QueryType.FACTUAL,
    )


def _berlin() -> dict:
    return {
        "claims": [
            {
                "subject": "Alice",
                "subject_type": "person",
                "predicate": "lives_in",
                "object": "Berlin",
                "object_type": "place",
                "temporal_anchor": None,
                "confidence": 0.9,
                "quote": "Alice lives in Berlin.",
            }
        ]
    }


class _FakeJudge:
    model_id = "fake-judge"

    def judge(self, question: str, gold_answer: str, prediction: str) -> Verdict:
        return Verdict.CORRECT if gold_answer.lower() in prediction.lower() else Verdict.INCORRECT


class _BaseSystem:
    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        pass

    def answer(self, question: str, as_of=None) -> str:
        return "Paris"


class _WithCallableStats(_BaseSystem):
    chunks = 0

    def ingest(self, items) -> None:
        self.chunks += 5

    def ingest_stats(self) -> dict[str, int]:
        return {"extraction_chunks": self.chunks, "extraction_failed": self.chunks // 5 * 2}


class _WithNonCallableStats(_BaseSystem):
    ingest_stats = {"extraction_chunks": 99, "extraction_failed": 99}


def test_memory_system_protocol_has_no_ingest_stats():
    assert not hasattr(MemorySystem, "ingest_stats")


def test_vector_rag_summary_has_exact_legacy_keys(tmp_path, hashing_embedder):
    rag = VectorRAG(hashing_embedder, ScriptedLLM("Paris"))
    assert not hasattr(rag, "ingest_stats")
    result = harness.run_benchmark(
        "fake",
        [_item("q1")],
        rag,
        _FakeJudge(),
        Settings(eval={"system": "vector_rag"}),
        tmp_path / "out",
    )
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary == result.summary
    assert set(summary.keys()) == LEGACY_SUMMARY_KEYS
    assert "extraction_chunks" not in summary
    assert "extraction_failed" not in summary


def test_summary_merges_callable_ingest_stats_and_ignores_non_callable(tmp_path):
    res_with = harness.run_benchmark(
        "fake", [_item("q1")], _WithCallableStats(), _FakeJudge(), Settings(), tmp_path / "with"
    )
    summary_with = json.loads((tmp_path / "with" / "summary.json").read_text())
    assert summary_with == res_with.summary
    assert summary_with["extraction_chunks"] == 5
    assert summary_with["extraction_failed"] == 2

    res_non = harness.run_benchmark(
        "fake",
        [_item("q1")],
        _WithNonCallableStats(),
        _FakeJudge(),
        Settings(),
        tmp_path / "non",
    )
    summary_non = json.loads((tmp_path / "non" / "summary.json").read_text())
    assert summary_non == res_non.summary
    assert set(summary_non.keys()) == LEGACY_SUMMARY_KEYS


def test_agentmem_ingest_stats_accumulate_across_resets_and_partial_failure_keeps_fact(
    hashing_embedder,
):
    llm = ScriptedLLM(model_id="scripted-x")
    synth_llm = ScriptedLLM({"answer": "Alice lives in Berlin.", "claim_ids": []}, model_id="synth")
    router = ModelRouter(
        small={task: (synth_llm if task is TaskClass.SYNTHESIS else llm) for task in TaskClass}
    )
    settings = Settings(ingest={"chunk_max_chars": 30, "chunk_overlap_chars": 0})
    system = AgentMemSystem(settings, hashing_embedder, router)
    try:
        llm.queue(LLMError("model down"), _berlin(), "A summary.", "A summary.", "A summary.")
        system.ingest([BenchInput(text="Alice lives in Paris.\nAlice lives in Berlin.", at=OLD)])
        assert "Berlin" in system.answer("Where does Alice live?")
        assert "Berlin" in synth_llm.prompts[-1]
        assert system.ingest_stats() == {"extraction_chunks": 2, "extraction_failed": 1}

        system.reset()
        assert system.ingest_stats() == {"extraction_chunks": 2, "extraction_failed": 1}
        llm.queue("not json", "still not json", "bad json")
        with pytest.raises(ExtractionFailed, match="invalid model output"):
            system.ingest([BenchInput(text="Alice lives in Rome.", at=OLD)])
        assert system.ingest_stats() == {"extraction_chunks": 3, "extraction_failed": 2}
    finally:
        system.close()


def test_grouped_benchmark_reports_extraction_failed_and_per_item_errors(
    tmp_path, hashing_embedder
):
    llm = ScriptedLLM(LLMError("server down"), model_id="scripted-x")
    router = ModelRouter(small={task: llm for task in TaskClass})
    system = AgentMemSystem(Settings(), hashing_embedder, router)
    shared = (BenchInput(text="Alice lives in Paris.", at=OLD),)
    items = [
        BenchItem(
            item_id=f"g{n}",
            inputs=shared,
            question=f"Q{n}?",
            gold_answer="Paris",
            query_type=QueryType.FACTUAL,
            group="g",
        )
        for n in (1, 2)
    ]
    try:
        result = harness.run_benchmark(
            "graphrag-bench", items, system, _FakeJudge(), Settings(), tmp_path / "out"
        )
    finally:
        system.close()

    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary == result.summary
    assert summary["extraction_chunks"] == 1
    assert summary["extraction_failed"] == 1
    assert summary["errors"] == 2
    assert summary["answered"] == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "out" / "results" / "graphrag-bench.jsonl").read_text().splitlines()
    ]
    assert all("ExtractionFailed" in row["error"] for row in rows)
