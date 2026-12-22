"""Same chunks, depth and evidence budget for both systems (ADR-0019), offline."""

import json
from datetime import UTC, datetime

import pytest

from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.baselines._chunks import chunk_input
from agentmem.eval.baselines.agentmem_adapter import AgentMemSystem
from agentmem.eval.baselines.vector_rag import VectorRAG
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.llm.usage import Usage
from agentmem.models import GraphStats, QueryType

AT = datetime(2024, 1, 1, tzinfo=UTC)
FACT = "The vault code is heliotrope."
LONG = BenchInput(
    text="\n\n".join([FACT, *(f"Filler paragraph number {n} about weather." for n in range(30))]),
    at=AT,
    source="session_1",
)
SMALL_CHUNKS = {"chunk_max_chars": 60, "chunk_overlap_chars": 0}
EMPTY = {"claims": []}


class Extractless:
    """Extracts nothing; answers citing the first shown passage that holds the fact."""

    model_id = "scripted"

    def __init__(self):
        self.synthesis_prompts = []

    def complete(self, prompt, *, max_tokens=None):
        return "A summary."

    def complete_json(self, prompt, schema, *, max_tokens=None):
        if "claim_ids" not in schema.get("properties", {}):
            return EMPTY
        self.synthesis_prompts.append(prompt)
        lines = prompt.split("Source passages")[-1].splitlines()
        found = [json.loads(x)[0] for x in lines if x.startswith("[") and "heliotrope" in x]
        return {"answer": "heliotrope", "claim_ids": [], "passage_ids": found[:1]}


class Judge:
    model_id = "judge"

    def judge(self, question, gold_answer, prediction):
        return Verdict.CORRECT


def router_for(llm):
    return ModelRouter(small={task: llm for task in TaskClass})


def agentmem(llm, embedder, **settings):
    return AgentMemSystem(Settings(**settings), embedder, router_for(llm))


def test_both_systems_hold_the_same_chunks(hashing_embedder):
    settings = Settings(ingest=SMALL_CHUNKS)
    expected = chunk_input(LONG, settings.ingest)
    assert len(expected) == 31
    rag = VectorRAG(hashing_embedder, ScriptedLLM(), ingest_settings=settings.ingest, top_k=100)
    rag.ingest([LONG])
    system = agentmem(Extractless(), hashing_embedder, ingest=SMALL_CHUNKS)
    system.ingest([LONG])
    try:
        engine = system._open()
        documents = engine._store.list_current_documents()
        chunks = list(engine._store.iter_current_chunks())
        assert sorted(p.text for p in rag.retrieve("weather")) == sorted(expected)
        assert sorted(c.text for c in chunks) == sorted(expected)
        assert len(documents) == len(expected)
        assert {d.metadata["version"] for d in documents} == {f"session_1@{AT.isoformat()}"}
        assert system.ingest_stats()["extraction_chunks"] == len(expected)
    finally:
        system.close()


def test_chunks_longer_than_the_observation_limit_are_not_split_again(hashing_embedder):
    system = agentmem(Extractless(), hashing_embedder, max_observation_chars=10)
    try:
        system.ingest([BenchInput(text="one two three four five", at=AT)])
        assert system.ingest_stats()["extraction_chunks"] == 1
    finally:
        system.close()


def test_a_fact_in_the_first_piece_of_a_long_session_can_be_cited(hashing_embedder):
    system = agentmem(Extractless(), hashing_embedder, ingest=SMALL_CHUNKS)
    try:
        system.ingest([LONG])
        result = system.answer_with_citations("What is the vault code?")
        assert result is not None
        assert len(result.cited_chunk_ids) == 1
        chunk = system._open()._store.get_chunk(result.cited_chunk_ids[0])
        assert chunk.text == FACT
    finally:
        system.close()


@pytest.mark.parametrize(("top_k", "rag_depth", "agent_depth"), [(None, 8, 10), (3, 3, 3)])
def test_eval_top_k_sets_both_depths(monkeypatch, hashing_embedder, top_k, rag_depth, agent_depth):
    monkeypatch.setattr(harness, "create_embedder", lambda settings: hashing_embedder)
    monkeypatch.setattr(harness.ModelRouter, "from_settings", lambda s: router_for(Extractless()))
    llm = ScriptedLLM("ok")
    monkeypatch.setattr(harness, "OpenAICompatibleClient", lambda model: llm)
    rag = harness.create_system(Settings(eval={"top_k": top_k}))
    rag.ingest([BenchInput(text=f"apple note {n}", at=AT) for n in range(20)])
    assert len(rag.retrieve("apple")) == rag_depth

    system = harness.create_system(Settings(eval={"system": "agentmem", "top_k": top_k}))
    try:
        engine = system._open()
        real, seen = engine.answer, []

        def spy(query, **kwargs):
            seen.append(kwargs["k"])
            return real(query, **kwargs)

        monkeypatch.setattr(engine, "answer", spy)
        system.answer("apple")
        assert seen == [agent_depth]
    finally:
        system.close()


@pytest.mark.parametrize("top_k", [0, 101])
def test_eval_top_k_is_bounded(top_k):
    with pytest.raises(ValueError):
        Settings(eval={"top_k": top_k})


def test_vector_rag_keeps_the_best_passages_that_fit_the_budget(monkeypatch, hashing_embedder):
    monkeypatch.setattr(harness, "create_embedder", lambda settings: hashing_embedder)
    llm = ScriptedLLM("ok")
    monkeypatch.setattr(harness, "OpenAICompatibleClient", lambda model: llm)
    rag = harness.create_system(Settings(query={"context_max_chars": 200}))
    rag.ingest([BenchInput(text=f"apple {'é' * n} note", at=AT) for n in range(20)])

    rag.answer("apple")

    data = json.loads(next(x for x in llm.prompts[0].splitlines() if x.startswith("{")))
    shown = ", ".join(json.dumps(p, ensure_ascii=False) for p in data["passages"])
    assert data["passages"]
    assert len(shown) <= 200
    assert shown in llm.prompts[0]


def test_vector_rag_makes_no_call_when_nothing_fits(hashing_embedder):
    llm = ScriptedLLM()
    rag = VectorRAG(hashing_embedder, llm, context_max_chars=10)
    rag.ingest([BenchInput(text="apple", at=AT)])
    assert rag.answer("apple") == "I don't know."
    assert llm.calls == []


def test_agentmem_evidence_stays_within_the_budget(hashing_embedder):
    llm = Extractless()
    system = agentmem(llm, hashing_embedder, ingest=SMALL_CHUNKS, query={"context_max_chars": 300})
    try:
        system.ingest([LONG])
        system.answer("What is the vault code?")
    finally:
        system.close()
    assert llm.synthesis_prompts
    for prompt in llm.synthesis_prompts:
        lines = prompt.split("Source passages")[-1].splitlines()
        evidence = "\n".join(x for x in lines if x.startswith("["))
        assert 0 < len(evidence) <= 300


@pytest.mark.parametrize("name", ["vector_rag", "agentmem"])
def test_a_failing_answer_model_gives_an_error_line(tmp_path, hashing_embedder, name):
    llm = ScriptedLLM(LLMError("down"))
    if name == "vector_rag":
        system = VectorRAG(hashing_embedder, llm)
    else:
        router = ModelRouter(
            small={t: llm if t is TaskClass.SYNTHESIS else Extractless() for t in TaskClass}
        )
        system = AgentMemSystem(Settings(), hashing_embedder, router)
    item = BenchItem(
        item_id="i1",
        inputs=(LONG,),
        question="What is the vault code?",
        gold_answer="heliotrope",
        query_type=QueryType.FACTUAL,
    )
    harness.run_benchmark("fake", [item], system, Judge(), Settings(), tmp_path / "out")
    line = json.loads((tmp_path / "out" / "results" / "fake.jsonl").read_text())
    assert line["error"].startswith("LLMError")
    assert line["prediction"] is None


def test_usage_and_graph_stats(hashing_embedder):
    rag = VectorRAG(hashing_embedder, ScriptedLLM())
    assert rag.usage() == {"synthesis": Usage()}
    system = agentmem(Extractless(), hashing_embedder)
    try:
        system.ingest([BenchInput(text="apple", at=AT)])
        assert system.usage() == {task.value: Usage() for task in TaskClass}
        stats = system.graph_stats()
        assert isinstance(stats, GraphStats)
        assert (stats.documents, stats.chunks) == (1, 1)
    finally:
        system.close()
