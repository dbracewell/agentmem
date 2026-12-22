"""Additional S-045 verification tests for shared chunks, depth, budget, errors, and stats."""

import json
from datetime import UTC, datetime

import pytest

from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.baselines._chunks import chunk_input
from agentmem.eval.baselines.agentmem_adapter import NO_ANSWER, AgentMemSystem
from agentmem.eval.baselines.vector_rag import VectorRAG
from agentmem.eval.types import BenchInput
from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.llm.usage import Usage

OLD = datetime(2024, 1, 1, tzinfo=UTC)
NEW = datetime(2024, 6, 1, tzinfo=UTC)
EMPTY = {"claims": []}
OVERLAP_CHUNKS = {"chunk_max_chars": 80, "chunk_overlap_chars": 20}


class _CountingLLM:
    model_id = "counting"

    def __init__(self, reply_text: str, usage_value: Usage) -> None:
        self._reply = reply_text
        self._usage = usage_value
        self.calls = 0

    def complete(self, prompt: str, *, max_tokens: int | None = None) -> str:
        self.calls += 1
        return self._reply

    def complete_json(self, prompt: str, schema, *, max_tokens: int | None = None) -> dict:
        self.calls += 1
        if "claim_ids" not in schema.get("properties", {}):
            return EMPTY
        return {"answer": self._reply, "claim_ids": [], "passage_ids": []}

    def usage(self) -> Usage:
        return self._usage


class _Extractless:
    model_id = "extractless"

    def __init__(self) -> None:
        self.synthesis_prompts: list[str] = []

    def complete(self, prompt: str, *, max_tokens: int | None = None) -> str:
        return "A summary."

    def complete_json(self, prompt: str, schema, *, max_tokens: int | None = None) -> dict:
        if "claim_ids" not in schema.get("properties", {}):
            return EMPTY
        self.synthesis_prompts.append(prompt)
        lines = prompt.split("Source passages")[-1].splitlines()
        found = [json.loads(line)[0] for line in lines if line.startswith("[") and "cobalt" in line]
        return {"answer": "cobalt", "claim_ids": [], "passage_ids": found[:1]}


def _router(llm) -> ModelRouter:
    return ModelRouter(small={task: llm for task in TaskClass})


def test_chunk_input_with_overlap_and_markdown_matches_across_adapters(hashing_embedder):
    item = BenchInput(
        text="# Title\n\n"
        + " ".join(f"sentence{i} alpha beta" for i in range(18))
        + "\n\n## Second\n\n"
        + " ".join(f"detail{i} gamma delta" for i in range(18)),
        at=OLD,
        source="notes.md",
    )
    settings = Settings(ingest=OVERLAP_CHUNKS)
    expected = chunk_input(item, settings.ingest)
    assert len(expected) > 2

    rag = VectorRAG(hashing_embedder, ScriptedLLM(), ingest_settings=settings.ingest, top_k=100)
    rag.ingest([item])
    system = AgentMemSystem(settings, hashing_embedder, _router(_Extractless()))
    try:
        system.ingest([item])
        engine = system._open()
        documents = engine._store.list_current_documents()
        chunks = list(engine._store.iter_current_chunks())
        assert sorted(p.text for p in rag.retrieve("alpha gamma")) == sorted(expected)
        assert sorted(c.text for c in chunks) == sorted(expected)
        assert len(documents) == len(expected)
        assert {d.metadata["version"] for d in documents} == {f"notes.md@{OLD.isoformat()}"}
    finally:
        system.close()


def test_none_source_uses_benchmark_in_version_metadata(hashing_embedder):
    item = BenchInput(text="First paragraph.\n\nSecond paragraph.", at=OLD, source=None)
    settings = Settings(ingest={"chunk_max_chars": 20, "chunk_overlap_chars": 0})
    system = AgentMemSystem(settings, hashing_embedder, _router(_Extractless()))
    try:
        system.ingest([item])
        documents = system._open()._store.list_current_documents()
        assert len(documents) == 2
        assert {d.metadata["version"] for d in documents} == {f"benchmark@{OLD.isoformat()}"}
    finally:
        system.close()


def test_newer_session_version_replaces_older_version_in_fallback(hashing_embedder):
    old_session = BenchInput(
        text="\n\n".join(["The badge color is cobalt.", *(f"Old filler {i}." for i in range(10))]),
        at=OLD,
        source="session_1",
    )
    new_session = BenchInput(
        text="\n\n".join(["The badge color is crimson.", *(f"New filler {i}." for i in range(10))]),
        at=NEW,
        source="session_1",
    )
    llm = _Extractless()
    settings = Settings(ingest={"chunk_max_chars": 40, "chunk_overlap_chars": 0})
    system = AgentMemSystem(settings, hashing_embedder, _router(llm))
    try:
        system.ingest([old_session, new_session])
        system.answer("What is the badge color?")
    finally:
        system.close()
    assert llm.synthesis_prompts
    assert all("crimson" in p and "cobalt" not in p for p in llm.synthesis_prompts)


def test_eval_top_k_above_fifty_works_in_both_systems(monkeypatch, hashing_embedder):
    monkeypatch.setattr(harness, "create_embedder", lambda settings: hashing_embedder)
    monkeypatch.setattr(harness.ModelRouter, "from_settings", lambda s: _router(_Extractless()))
    monkeypatch.setattr(harness, "OpenAICompatibleClient", lambda model: ScriptedLLM("ok"))

    rag = harness.create_system(Settings(eval={"top_k": 80}))
    rag.ingest([BenchInput(text=f"apple item {n}", at=OLD) for n in range(90)])
    assert len(rag.retrieve("apple")) == 80

    system = harness.create_system(Settings(eval={"system": "agentmem", "top_k": 80}))
    try:
        engine = system._open()
        real, seen = engine.answer, []

        def spy(query, **kwargs):
            seen.append(kwargs["k"])
            return real(query, **kwargs)

        monkeypatch.setattr(engine, "answer", spy)
        system.answer("apple")
        assert seen == [80]
    finally:
        system.close()


def test_agentmem_makes_no_call_when_context_budget_fits_nothing(hashing_embedder):
    llm = _Extractless()
    settings = Settings(query={"context_max_chars": 5})
    system = AgentMemSystem(settings, hashing_embedder, _router(llm))
    try:
        system.ingest([BenchInput(text="The vault code is cobalt.", at=OLD, source="session_1")])
        assert system.answer("What is the vault code?") == NO_ANSWER
    finally:
        system.close()
    assert llm.synthesis_prompts == []


def test_agentmem_claims_and_passages_together_stay_within_context_budget(hashing_embedder):
    claim_reply = {
        "claims": [
            {
                "subject": "Alice",
                "subject_type": "person",
                "predicate": "lives_in",
                "object": "Paris",
                "object_type": "place",
                "temporal_anchor": None,
                "confidence": 0.9,
                "quote": "Alice lives in Paris.",
            }
        ]
    }
    extract_llm = ScriptedLLM(claim_reply, *(EMPTY for _ in range(10)), "A summary.")
    synth_llm = ScriptedLLM({"answer": "Paris", "claim_ids": [], "answerable": False})
    router = ModelRouter(
        small={t: synth_llm if t is TaskClass.SYNTHESIS else extract_llm for t in TaskClass}
    )
    settings = Settings(
        ingest={"chunk_max_chars": 60, "chunk_overlap_chars": 0},
        ablation={"source_fallback": "always"},
        query={"context_max_chars": 260},
    )
    system = AgentMemSystem(settings, hashing_embedder, router)
    try:
        system.ingest(
            [
                BenchInput(
                    text="\n\n".join(
                        ["Alice lives in Paris.", *(f"Extra weather note {i}." for i in range(10))]
                    ),
                    at=OLD,
                    source="session_1",
                )
            ]
        )
        system.answer("Where does Alice live?")
    finally:
        system.close()

    assert len(synth_llm.prompts) == 1
    prompt = synth_llm.prompts[0]
    claims_section = prompt.split("Claims (id, statement):\n")[1].split("\n\nPassages:\n")[0]
    claim_lines = [line for line in claims_section.splitlines() if line.startswith("[")]
    assert "Source passages" in prompt
    sources_section = prompt.split("Source passages")[-1]
    source_lines = [line for line in sources_section.splitlines() if line.startswith("[")]
    evidence = "\n".join(claim_lines + source_lines)
    assert claim_lines and source_lines
    assert len(evidence) <= 260


def test_agentmem_raises_when_second_synthesis_call_fails(hashing_embedder):
    claim_reply = {
        "claims": [
            {
                "subject": "Alice",
                "subject_type": "person",
                "predicate": "lives_in",
                "object": "Paris",
                "object_type": "place",
                "temporal_anchor": None,
                "confidence": 0.9,
                "quote": "Alice lives in Paris.",
            }
        ]
    }
    extract_llm = ScriptedLLM(claim_reply, "A summary.")
    # Force non-weak claim score so auto mode calls first pass, then fails on second pass.
    synth_llm = ScriptedLLM(
        {"answer": "unsure", "claim_ids": [], "answerable": False},
        LLMError("second pass failed"),
    )
    router = ModelRouter(
        small={t: synth_llm if t is TaskClass.SYNTHESIS else extract_llm for t in TaskClass}
    )
    settings = Settings(query={"fallback_min_claim_score": 0.0})
    system = AgentMemSystem(settings, hashing_embedder, router)
    try:
        system.ingest([BenchInput(text="Alice lives in Paris.", at=OLD, source="session_1")])
        with pytest.raises(LLMError, match="synthesis failed"):
            system.answer("Where does Alice live?")
    finally:
        system.close()
    assert len(synth_llm.calls) == 2


def test_usage_forwards_real_counts_and_graph_stats_resets(hashing_embedder):
    synth_usage = Usage(calls=2, prompt_tokens=30, completion_tokens=10)
    extract_usage = Usage(calls=3, prompt_tokens=50, completion_tokens=20)
    gardener_usage = Usage(calls=1, prompt_tokens=12, completion_tokens=4)

    rag = VectorRAG(hashing_embedder, _CountingLLM("ok", synth_usage))
    assert rag.usage() == {"synthesis": synth_usage}

    router = ModelRouter(
        small={
            TaskClass.EXTRACTION: _CountingLLM("ok", extract_usage),
            TaskClass.GARDENER: _CountingLLM("ok", gardener_usage),
            TaskClass.SYNTHESIS: _CountingLLM("ok", synth_usage),
        }
    )
    system = AgentMemSystem(Settings(), hashing_embedder, router)
    try:
        system.ingest([BenchInput(text="apple note", at=OLD)])
        assert system.usage() == {
            "extraction": extract_usage,
            "gardener": gardener_usage,
            "synthesis": synth_usage,
        }
        before = system.graph_stats()
        assert (before.documents, before.chunks) == (1, 1)

        system.reset()
        after = system.graph_stats()
        assert (after.documents, after.chunks) == (0, 0)
    finally:
        system.close()
