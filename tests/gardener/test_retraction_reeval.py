"""Retracting the claim that superseded another brings the older one back (S-054)."""

from datetime import UTC, datetime, timedelta

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import ClaimStatus

OLD = "Alice lives in Paris."
NEW = "Alice lives in Berlin."


def claim(predicate, obj, quote, anchor, object_type="place"):
    return {
        "subject": "Alice",
        "subject_type": "person",
        "predicate": predicate,
        "object": obj,
        "object_type": object_type,
        "temporal_anchor": anchor,
        "confidence": 0.9,
        "quote": quote,
    }


@pytest.fixture
def llm():
    return ScriptedLLM(model_id="scripted-x")


@pytest.fixture
def clock(fixed_clock):
    return fixed_clock


@pytest.fixture
def engine(clock, hashing_embedder, llm):
    router = ModelRouter(small={task: llm for task in TaskClass})
    with MemoryEngine.open(
        Settings(db_path=":memory:"), clock=clock, embedder=hashing_embedder, router=router
    ) as opened:
        yield opened


def ingest(engine, llm, clock, tmp_path, name, text, *claims):
    clock.advance(timedelta(minutes=1))
    note = tmp_path / name
    note.write_text(f"# Note\n\n{text}\n")
    llm.queue({"claims": list(claims)})
    assert engine.ingest_path(note).errors == []
    return note


def test_deleting_the_newer_note_restores_the_older_value(engine, llm, clock, tmp_path):
    ingest(
        engine, llm, clock, tmp_path, "old.md", OLD, claim("lives_in", "Paris", OLD, "2020-01-01")
    )
    new = ingest(
        engine, llm, clock, tmp_path, "new.md", NEW, claim("lives_in", "Berlin", NEW, "2023-06-01")
    )
    while_both = clock.now()
    assert [c.object for c in engine.current_state("Alice", "lives_in")] == ["Berlin"]

    clock.advance(timedelta(minutes=1))
    new.unlink()
    assert engine.delete_path(new).claims_retracted == 1

    state = engine.current_state("Alice", "lives_in")
    assert [c.object for c in state] == ["Paris"]
    assert state[0].valid_to is None
    assert state[0].status is ClaimStatus.ACTIVE
    assert state[0].superseded_by is None

    # What was known before the deletion is unchanged.
    known = engine.as_of("Alice", datetime(2024, 1, 1, tzinfo=UTC), "lives_in", known_at=while_both)
    assert [c.object for c in known] == ["Berlin"]

    # The stale SUPERSEDED_BY link is not shown, and the retracted claim is not active.
    entries = engine.timeline("Alice", "lives_in").entries
    paris = next(e for e in entries if e.object == "Paris")
    assert paris.status is ClaimStatus.ACTIVE
    assert paris.superseded_by is None


def test_timeline_never_shows_an_active_claim_as_superseded(engine, llm, clock, tmp_path):
    ingest(
        engine, llm, clock, tmp_path, "b.md", NEW, claim("lives_in", "Berlin", NEW, "2023-06-01")
    )
    # Arrives later but is older: the order of the chain changes.
    ingest(engine, llm, clock, tmp_path, "a.md", OLD, claim("lives_in", "Paris", OLD, "2020-01-01"))
    ingest(
        engine,
        llm,
        clock,
        tmp_path,
        "c.md",
        "Alice lives in Rome.",
        claim("lives_in", "Rome", "Alice lives in Rome.", "2021-01-01"),
    )

    entries = engine.timeline("Alice", "lives_in").entries
    assert entries
    for entry in entries:
        if entry.superseded_by is not None:
            assert entry.status is ClaimStatus.SUPERSEDED
    active = [e for e in entries if e.status is ClaimStatus.ACTIVE]
    assert [e.object for e in active] == ["Berlin"]
    assert all(e.superseded_by is None for e in active)


def test_retraction_on_a_multi_valued_predicate_triggers_no_resolution(
    engine, llm, clock, tmp_path, monkeypatch
):
    ingest(
        engine,
        llm,
        clock,
        tmp_path,
        "a.md",
        "Alice knows Bob.",
        claim("knows", "Bob", "Alice knows Bob.", "2020-01-01", "person"),
    )
    other = ingest(
        engine,
        llm,
        clock,
        tmp_path,
        "b.md",
        "Alice knows Carol.",
        claim("knows", "Carol", "Alice knows Carol.", "2023-01-01", "person"),
    )
    calls = []
    original = engine._store.list_claims
    monkeypatch.setattr(
        engine._store, "list_claims", lambda *a, **k: calls.append(a) or original(*a, **k)
    )

    other.unlink()
    assert engine.delete_path(other).claims_retracted == 1

    assert calls == []
    assert [c.object for c in engine.current_state("Alice", "knows")] == ["Bob"]
