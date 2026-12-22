"""Additional S-078 verification tests for AgentMemSystem synthesis delegation."""

from datetime import UTC, datetime

import pytest

from agentmem.config import Settings
from agentmem.eval.baselines.agentmem_adapter import AgentMemSystem
from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import ClaimStatus, ClaimView, CommunitySummary, SearchResult, Snippet
from agentmem.query.synthesis import AnswerSynthesizer

OLD = datetime(2024, 1, 1, tzinfo=UTC)
AS_OF = datetime(2024, 3, 1, tzinfo=UTC)


def _sample_result() -> SearchResult:
    claim = ClaimView(
        claim_id="claim-1",
        version_id="ver-1",
        subject_id="ent-1",
        subject="Alice",
        predicate="lives_in",
        object="Paris",
        valid_from=OLD,
        tx_from=OLD,
        status=ClaimStatus.ACTIVE,
        confidence=0.9,
    )
    snippet = Snippet(path="notes.md", chunk_id="chunk-1", text="Alice moved to Berlin.", score=0.8)
    community = CommunitySummary(
        community_id="comm-1", summary="Alice now lives in Berlin.", score=0.7
    )
    return SearchResult(claims=[claim], snippets=[snippet], communities=[community])


def _router(synthesis_llm: ScriptedLLM, other_llm: ScriptedLLM | None = None) -> ModelRouter:
    fallback = other_llm or ScriptedLLM(model_id="other")
    return ModelRouter(
        small={
            task: (synthesis_llm if task is TaskClass.SYNTHESIS else fallback) for task in TaskClass
        }
    )


def test_answer_matches_direct_shared_synthesizer_call_on_synthesis_tier(
    hashing_embedder, monkeypatch
):
    result = _sample_result()
    expected_llm = ScriptedLLM({"answer": "Paris.", "claim_ids": ["claim-1"]})
    # The engine shows the model claims and summaries only (passages replace snippets).
    AnswerSynthesizer(expected_llm).synthesize(
        "Where does Alice live?", result.model_copy(update={"snippets": []})
    )

    synth_llm = ScriptedLLM({"answer": "Paris.", "claim_ids": ["claim-1"]}, model_id="synth")
    other_llm = ScriptedLLM(model_id="other")
    system = AgentMemSystem(Settings(), hashing_embedder, _router(synth_llm, other_llm))
    try:
        engine = system._open()
        monkeypatch.setattr(engine, "_search", lambda *args, **kwargs: result)
        answer = system.answer("Where does Alice live?")
    finally:
        system.close()

    assert answer == "Paris."
    assert other_llm.calls == []
    assert synth_llm.calls == expected_llm.calls


def test_as_of_strips_both_snippets_and_communities_before_synthesis(hashing_embedder, monkeypatch):
    result = _sample_result()
    synth_llm = ScriptedLLM(
        {"answer": "Berlin.", "claim_ids": ["claim-1"]},
        {"answer": "Paris.", "claim_ids": ["claim-1"]},
    )
    system = AgentMemSystem(Settings(), hashing_embedder, _router(synth_llm))
    try:
        engine = system._open()
        monkeypatch.setattr(engine, "_search", lambda *args, **kwargs: _sample_result())
        system.answer("Where does Alice live?")
        system.answer("Where did Alice live?", as_of=AS_OF)
    finally:
        system.close()

    current_prompt, as_of_prompt = synth_llm.prompts
    assert result.snippets  # snippets are never shown: passages replace them
    assert "Alice moved to Berlin." not in current_prompt
    assert "Alice now lives in Berlin." in current_prompt
    assert "Alice moved to Berlin." not in as_of_prompt
    assert "Alice now lives in Berlin." not in as_of_prompt
    assert "Paris" in as_of_prompt


def test_answer_with_citations_on_an_empty_store_and_a_failing_model(hashing_embedder, monkeypatch):
    synth_llm = ScriptedLLM(LLMError("down"))
    system = AgentMemSystem(Settings(), hashing_embedder, _router(synth_llm))
    try:
        assert system.answer_with_citations("anything") is None
        assert synth_llm.calls == []

        engine = system._open()
        monkeypatch.setattr(engine, "_search", lambda *args, **kwargs: _sample_result())
        with pytest.raises(LLMError):
            system.answer_with_citations("Where does Alice live?")
        assert len(synth_llm.calls) == 1

        synth_llm.queue(LLMError("still down"))
        with pytest.raises(LLMError):
            system.answer("Where does Alice live?")
    finally:
        system.close()
