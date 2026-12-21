"""MemoryEngine.search routes by query type (F-10)."""

from datetime import UTC, datetime

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine, _date_in
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import Community, QueryType

TEXT = "Alice lives in Paris."


def claim(obj, quote):
    return {
        "subject": "Alice",
        "subject_type": "person",
        "predicate": "lives_in",
        "object": obj,
        "object_type": "place",
        "temporal_anchor": None,
        "confidence": 0.9,
        "quote": quote,
    }


@pytest.fixture
def llm():
    return ScriptedLLM(model_id="scripted-x")


@pytest.fixture
def synth():
    return ScriptedLLM(model_id="synth")


def make_engine(fixed_clock, hashing_embedder, llm, synthesis_llm=None):
    router = ModelRouter(small={task: llm for task in TaskClass})
    return MemoryEngine.open(
        Settings(db_path=":memory:"),
        clock=fixed_clock,
        embedder=hashing_embedder,
        router=router,
        synthesis_llm=synthesis_llm,
    )


@pytest.fixture
def engine(fixed_clock, hashing_embedder, llm):
    with make_engine(fixed_clock, hashing_embedder, llm) as opened:
        llm.queue({"claims": [claim("Paris", TEXT)]})
        opened.add_observation(TEXT, observed_at=datetime(2023, 1, 1, tzinfo=UTC))
        llm.queue({"claims": [claim("Berlin", "Alice lives in Berlin.")]})
        opened.add_observation(
            "Alice lives in Berlin.", observed_at=datetime(2024, 6, 1, tzinfo=UTC)
        )
        yield opened


def add_community(engine, text):
    vec = [float(x) for x in engine._embedder.embed([text])[0]]
    engine._store.upsert_community(
        Community(
            member_ids=["e1"],
            summary=text,
            summary_model="m",
            member_hash="h",
            embedding=vec,
            updated_at=engine._clock.now(),
        )
    )


def test_factual_query_takes_the_factual_route(engine):
    result = engine.search("Where does Alice live?")
    assert (result.query_type, result.route, result.fell_back) == (
        QueryType.FACTUAL,
        "factual",
        False,
    )
    assert [c.object for c in result.claims] == ["Berlin"]


def test_temporal_query_with_a_date_uses_as_of(engine):
    result = engine.search("Where did Alice live in 2023?")
    assert (result.query_type, result.route) == (QueryType.TEMPORAL, "temporal")
    assert [c.object for c in result.claims] == ["Paris"]


def test_temporal_query_without_a_date_returns_the_timeline(engine):
    result = engine.search("How has Alice's home changed over time, Alice?")
    assert result.route == "temporal"
    assert [c.object for c in result.claims] == ["Paris", "Berlin"]


def test_global_query_searches_community_summaries(engine):
    add_community(engine, "main themes across my notes: Alice moved between European cities")
    result = engine.search("Summarize the main themes across my notes")
    assert (result.query_type, result.route, result.fell_back) == (
        QueryType.GLOBAL,
        "global",
        False,
    )
    assert result.communities and "European" in result.communities[0].summary


def test_empty_global_route_falls_back_to_hybrid(engine):
    result = engine.search("Give me an overview of Alice")
    assert result.query_type is QueryType.GLOBAL
    assert (result.route, result.fell_back) == ("hybrid", True)
    assert result.claims  # hybrid retrieval answered


def test_empty_temporal_route_falls_back_to_hybrid(engine):
    result = engine.search("What happened in 2020 with nobody known?")
    assert result.query_type is QueryType.TEMPORAL
    assert (result.route, result.fell_back) == ("hybrid", True)


def test_mode_hybrid_skips_routing(engine):
    result = engine.search("Where did Alice live in 2023?", mode="hybrid")
    assert (result.query_type, result.route, result.fell_back) == (
        QueryType.HYBRID,
        "hybrid",
        False,
    )


def test_no_synthesis_model_means_no_answer_and_no_call(engine, llm, synth):
    result = engine.search("Where does Alice live?")
    assert result.answer is None and result.cited_claim_ids == []
    assert synth.calls == []
    assert llm.calls and len(llm.calls) == 2  # only the two extraction calls


def test_synthesis_returns_the_answer_with_cited_claims(fixed_clock, hashing_embedder, llm, synth):
    with make_engine(fixed_clock, hashing_embedder, llm, synth) as engine:
        llm.queue({"claims": [claim("Paris", TEXT)]})
        engine.add_observation(TEXT)
        [view] = engine.current_state("Alice")
        synth.queue({"answer": "Alice lives in Paris.", "claim_ids": [view.claim_id, "invented"]})
        result = engine.search("Where does Alice live?")
    assert result.answer == "Alice lives in Paris."
    assert result.cited_claim_ids == [view.claim_id]
    assert len(synth.calls) == 1
    assert view.claim_id in synth.calls[0].prompt


def test_synthesis_failure_leaves_no_answer(fixed_clock, hashing_embedder, llm, synth):
    from agentmem.llm.base import LLMError

    with make_engine(fixed_clock, hashing_embedder, llm, synth) as engine:
        llm.queue({"claims": [claim("Paris", TEXT)]})
        engine.add_observation(TEXT)
        synth.queue(LLMError("down"))
        result = engine.search("Where does Alice live?")
    assert result.answer is None and result.claims


def test_k_is_validated(engine):
    with pytest.raises(ValueError):
        engine.search("Alice", k=0)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("in 2023", datetime(2023, 1, 1, tzinfo=UTC)),
        ("what held in March 2023?", datetime(2023, 3, 1, tzinfo=UTC)),
        ("as of 2023-05-04 where", datetime(2023, 5, 4, tzinfo=UTC)),
        ("no date here", None),
    ],
)
def test_date_in_query(query, expected):
    assert _date_in(query) == expected
