"""Golden end-to-end test: two dated notes that contradict (architecture §6)."""

from datetime import UTC, datetime

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import ClaimStatus

OLD = "Alice lives in Paris."
NEW = "Alice lives in Berlin."


def claim(subject, predicate, obj, quote, anchor, object_type="place"):
    return {
        "subject": subject,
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
def engine(fixed_clock, hashing_embedder, llm):
    router = ModelRouter(small={task: llm for task in TaskClass})
    with MemoryEngine.open(
        Settings(db_path=":memory:"), clock=fixed_clock, embedder=hashing_embedder, router=router
    ) as opened:
        yield opened


def ingest(engine, llm, tmp_path, name, text, *claims):
    note = tmp_path / name
    note.write_text(f"# Note\n\n{text}\n")
    llm.queue({"claims": list(claims)})
    report = engine.ingest_path(note)
    assert report.errors == []
    return report


@pytest.fixture
def contradicting(engine, llm, tmp_path):
    ingest(
        engine, llm, tmp_path, "old.md", OLD, claim("Alice", "lives_in", "Paris", OLD, "2020-01-01")
    )
    ingest(
        engine,
        llm,
        tmp_path,
        "new.md",
        NEW,
        claim("Alice", "lives_in", "Berlin", NEW, "2023-06-01"),
    )
    return engine


def test_current_state_returns_only_the_newer_value(contradicting):
    state = contradicting.current_state("Alice", "lives_in")

    assert [c.object for c in state] == ["Berlin"]
    assert state[0].provenance


def test_current_state_without_predicate_and_by_alias(contradicting):
    assert [c.object for c in contradicting.current_state("alice")] == ["Berlin"]
    # Predicate synonyms are normalized.
    assert [c.object for c in contradicting.current_state("Alice", "resides_in")] == ["Berlin"]


def test_as_of_before_the_change_returns_the_older_value(contradicting):
    before = datetime(2022, 1, 1, tzinfo=UTC)
    after = datetime(2024, 1, 1, tzinfo=UTC)

    assert [c.object for c in contradicting.as_of("Alice", before, "lives_in")] == ["Paris"]
    assert [c.object for c in contradicting.as_of("Alice", after, "lives_in")] == ["Berlin"]


def test_timeline_lists_both_versions_with_the_superseded_by_link(contradicting):
    timeline = contradicting.timeline("Alice", "lives_in")

    assert timeline.canonical_name == "Alice"
    assert [e.object for e in timeline.entries] == ["Paris", "Berlin"]
    old, new = timeline.entries
    assert old.status is ClaimStatus.SUPERSEDED
    assert old.valid_to == new.valid_from
    assert old.superseded_by == new.claim_id
    assert new.status is ClaimStatus.ACTIVE
    assert new.superseded_by is None


def test_no_claim_version_is_deleted(contradicting):
    store = contradicting._store
    for entry in contradicting.timeline("Alice", "lives_in").entries:
        history = store.claim_history(entry.claim_id)
        assert len(history) >= 1
    old = contradicting.timeline("Alice", "lives_in").entries[0]
    # The original open version is still stored, closed in transaction time.
    assert len(store.claim_history(old.claim_id)) >= 2


def test_multi_valued_predicates_never_conflict(engine, llm, tmp_path):
    ingest(
        engine,
        llm,
        tmp_path,
        "a.md",
        "Alice knows Bob.",
        claim("Alice", "knows", "Bob", "Alice knows Bob.", "2020-01-01", "person"),
    )
    ingest(
        engine,
        llm,
        tmp_path,
        "b.md",
        "Alice knows Carol.",
        claim("Alice", "knows", "Carol", "Alice knows Carol.", "2023-01-01", "person"),
    )

    state = engine.current_state("Alice", "knows")

    assert sorted(c.object for c in state) == ["Bob", "Carol"]
    assert all(e.status is ClaimStatus.ACTIVE for e in engine.timeline("Alice", "knows").entries)


def test_unknown_subject_is_empty(engine):
    assert engine.current_state("Nobody") == []
    assert engine.timeline("Nobody").entries == []
