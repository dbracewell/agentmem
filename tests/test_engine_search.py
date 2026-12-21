"""MemoryEngine.search and add_observation (architecture §4.1)."""

from datetime import UTC, datetime

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import ClaimStatus

TEXT = "Alice lives in Paris."


def claim(obj, quote, anchor=None):
    return {
        "subject": "Alice",
        "subject_type": "person",
        "predicate": "lives_in",
        "object": obj,
        "object_type": "place",
        "temporal_anchor": anchor,
        "confidence": 0.9,
        "quote": quote,
    }


@pytest.fixture
def llm():
    return ScriptedLLM(model_id="scripted-x")


@pytest.fixture
def engine(fixed_clock, hashing_embedder, llm):
    router = ModelRouter(small={task: llm for task in TaskClass})
    settings = Settings(db_path=":memory:", max_observation_chars=100)
    with MemoryEngine.open(
        settings, clock=fixed_clock, embedder=hashing_embedder, router=router
    ) as opened:
        yield opened


def test_observation_with_observed_at_sets_valid_from_and_source(engine, llm):
    llm.queue({"claims": [claim("Paris", TEXT)]})
    when = datetime(2024, 3, 1, tzinfo=UTC)

    result = engine.add_observation(TEXT, observed_at=when)

    assert result.observation_id
    assert result.claims_added == 1
    assert result.entities_created == 2
    [view] = engine.current_state("Alice", "lives_in")
    assert view.object == "Paris"
    assert view.valid_from == when
    assert view.provenance[0].path.startswith("observation:")
    assert view.provenance[0].quote == TEXT
    sources = engine._store.list_sources()
    assert [(s.root_path, s.kind.value) for s in sources] == [("agent", "observation")]


def test_observation_without_observed_at_uses_now(engine, llm, fixed_clock):
    llm.queue({"claims": [claim("Paris", TEXT)]})
    engine.add_observation(TEXT)
    [view] = engine.current_state("Alice")
    assert view.valid_from == fixed_clock.now()


def test_an_explicit_anchor_beats_observed_at(engine, llm):
    llm.queue({"claims": [claim("Paris", TEXT, "2020-01-01")]})
    engine.add_observation(TEXT, observed_at=datetime(2024, 3, 1, tzinfo=UTC))
    [view] = engine.current_state("Alice")
    assert view.valid_from == datetime(2020, 1, 1, tzinfo=UTC)


def test_later_observation_supersedes_inline(engine, llm):
    llm.queue({"claims": [claim("Paris", TEXT)]})
    engine.add_observation(TEXT, observed_at=datetime(2024, 1, 1, tzinfo=UTC))
    llm.queue({"claims": [claim("Berlin", "Alice lives in Berlin.")]})
    result = engine.add_observation(
        "Alice lives in Berlin.", observed_at=datetime(2024, 6, 1, tzinfo=UTC), source="chat"
    )
    assert result.claims_superseded == 1
    assert [c.object for c in engine.current_state("Alice", "lives_in")] == ["Berlin"]
    statuses = [e.status for e in engine.timeline("Alice", "lives_in").entries]
    assert ClaimStatus.SUPERSEDED in statuses


def test_over_the_cap_raises_and_writes_nothing(engine, llm):
    before = engine.stats()
    with pytest.raises(ValueError, match="longer than 100"):
        engine.add_observation("x" * 101)
    assert engine.stats() == before
    assert engine._store.list_sources() == []


@pytest.mark.parametrize("text", ["", "   \n"])
def test_empty_observation_raises(engine, text):
    with pytest.raises(ValueError):
        engine.add_observation(text)


def test_naive_observed_at_raises(engine):
    with pytest.raises(ValueError, match="timezone"):
        engine.add_observation(TEXT, observed_at=datetime(2024, 1, 1))


def test_search_finds_observation(engine, llm):
    llm.queue({"claims": [claim("Paris", TEXT)]})
    engine.add_observation(TEXT)
    result = engine.search("where does Alice live")
    assert [c.object for c in result.claims] == ["Paris"]
    assert any(TEXT in s.text for s in result.snippets)


def test_search_as_of(engine, llm):
    llm.queue({"claims": [claim("Paris", TEXT)]})
    engine.add_observation(TEXT, observed_at=datetime(2024, 1, 1, tzinfo=UTC))
    early = engine.search("Alice", as_of=datetime(2023, 1, 1, tzinfo=UTC))
    assert early.claims == []
    late = engine.search("Alice", as_of=datetime(2024, 2, 1, tzinfo=UTC))
    assert [c.object for c in late.claims] == ["Paris"]


def test_search_clamps_k_to_the_server_maximum(engine, llm, monkeypatch):
    llm.queue({"claims": [claim("Paris", TEXT)]})
    engine.add_observation(TEXT)
    seen: list[int] = []
    real_retrieve = engine._retriever.retrieve

    def spy(query, k=10, as_of=None, known_at=None):
        seen.append(k)
        return real_retrieve(query, k=k, as_of=as_of, known_at=known_at)

    monkeypatch.setattr(engine._retriever, "retrieve", spy)
    assert engine.search("Alice", k=10**9, mode="hybrid") == engine.search(
        "Alice", k=100, mode="hybrid"
    )
    assert seen == [100, 100]


def test_search_forwards_clamped_k_to_every_route(engine, monkeypatch):
    seen: list[tuple[str, int]] = []
    real_retrieve = engine._retriever.retrieve
    real_temporal = engine._search_temporal
    real_global = engine._search_global

    def spy_retrieve(query, k=10, as_of=None, known_at=None):
        seen.append(("retrieve", k))
        return real_retrieve(query, k=k, as_of=as_of, known_at=known_at)

    def spy_temporal(query, k, as_of, known_at):
        seen.append(("temporal", k))
        return real_temporal(query, k, as_of, known_at)

    def spy_global(query, k):
        seen.append(("global", k))
        return real_global(query, k)

    monkeypatch.setattr(engine._retriever, "retrieve", spy_retrieve)
    monkeypatch.setattr(engine, "_search_temporal", spy_temporal)
    monkeypatch.setattr(engine, "_search_global", spy_global)

    engine.search("Alice", k=10**9, mode="hybrid")
    engine.search("Alice", k=101, mode="hybrid")
    engine.search("Alice", k=5, mode="hybrid")
    engine.search("When did Alice move to Paris?", k=10**9)
    engine.search("Summarize the main themes overall", k=10**9)

    assert ("retrieve", 100) in seen
    assert seen.count(("retrieve", 100)) >= 2
    assert ("retrieve", 5) in seen
    assert all(k <= 100 for _, k in seen)
    assert ("temporal", 100) in seen
    assert ("global", 100) in seen


def test_observation_source_is_stripped_and_capped(engine, llm):
    llm.queue({"claims": [claim("Paris", TEXT)]})
    engine.add_observation(TEXT, source="  " + "s" * 300 + "  ")
    assert [s.root_path for s in engine._store.list_sources()] == ["s" * 200]


def test_observation_source_normalization_details(engine, llm):
    from agentmem import engine as engine_mod
    from agentmem import mcp_server

    assert engine_mod.MAX_SOURCE_CHARS == mcp_server.MAX_SOURCE_CHARS == 200

    llm.queue({"claims": [claim("Paris", TEXT)]})
    first = engine.add_observation(TEXT, source="  " + "s" * 300 + "  ")
    doc = engine._store.get_current_document(f"observation:{first.observation_id}")
    assert doc is not None
    assert doc.metadata["source"] == "s" * 200

    # A padded source matching the same capped string reuses the existing source row.
    llm.queue({"claims": [claim("Paris", TEXT)]})
    engine.add_observation(TEXT, source=" " + "s" * 200 + " ")
    assert [s.root_path for s in engine._store.list_sources()] == ["s" * 200]

    # Stripping happens before capping, so heavy leading whitespace doesn't truncate the name.
    llm.queue({"claims": [claim("Paris", TEXT)]})
    second = engine.add_observation(TEXT, source=" " * 250 + "chat")
    doc2 = engine._store.get_current_document(f"observation:{second.observation_id}")
    assert doc2 is not None and doc2.metadata["source"] == "chat"
    assert sorted(s.root_path for s in engine._store.list_sources()) == ["chat", "s" * 200]

    # Whitespace-only source fails validation and writes nothing.
    before = engine.stats()
    with pytest.raises(ValueError, match="source must not be empty"):
        engine.add_observation(TEXT, source="   \t\n  ")
    assert engine.stats() == before


def test_search_validation(engine):
    with pytest.raises(ValueError):
        engine.search("x", as_of=datetime(2024, 1, 1))
    with pytest.raises(ValueError):
        engine.search("x", mode="nope")
    with pytest.raises(ValueError):
        engine.search("x", k=0)


def test_observation_without_router_stores_text_only(fixed_clock, hashing_embedder):
    with MemoryEngine.open(
        Settings(db_path=":memory:"), clock=fixed_clock, embedder=hashing_embedder
    ) as plain:
        result = plain.add_observation(TEXT)
        assert result.claims_added == 0
        assert plain.search("Alice Paris").snippets


def test_observation_source_row_is_reused(engine, llm):
    for obj in ("Paris", "Berlin"):
        text = f"Alice lives in {obj}."
        llm.queue({"claims": [claim(obj, text)]})
        engine.add_observation(text)
    assert [(s.root_path, s.kind.value) for s in engine._store.list_sources()] == [
        ("agent", "observation")
    ]
    llm.queue({"claims": [claim("Lyon", "Alice lives in Lyon.")]})
    engine.add_observation("Alice lives in Lyon.", source="chat")
    assert sorted(s.root_path for s in engine._store.list_sources()) == ["agent", "chat"]


def test_observation_document_records_the_source(engine, llm):
    llm.queue({"claims": [claim("Paris", TEXT)]})
    result = engine.add_observation(TEXT)
    document = engine._store.get_current_document(f"observation:{result.observation_id}")
    assert document is not None
    assert document.metadata["source"] == "agent"
