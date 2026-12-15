"""Tester's verification of S-020's acceptance criteria.

The golden test in ``test_engine_golden.py`` covers the happy path. These tests cover the
criteria it only touches lightly: that resolution never deletes a claim row (including the
path that folds a corroborated claim away), that the new queries read through
``canonical_id``, the transaction-time half of ``as_of``, and that an inline resolution
failure leaves the ingest intact and the keys for a later run.
"""

from datetime import UTC, datetime, timedelta

import pytest

from agentmem.clock import FixedClock
from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import Claim, ClaimStatus, Entity
from agentmem.names import normalize_name

OLD = "Alice lives in Paris."
NEW = "Alice lives in Berlin."

DAY1 = datetime(2025, 1, 1, tzinfo=UTC)


def _claim(subject, predicate, obj, quote, anchor, object_type="place"):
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
def clock():
    return FixedClock(DAY1)


@pytest.fixture
def llm():
    return ScriptedLLM(model_id="scripted-x")


@pytest.fixture
def engine(clock, hashing_embedder, llm):
    router = ModelRouter(small={task: llm for task in TaskClass})
    with MemoryEngine.open(
        Settings(db_path=":memory:"), clock=clock, embedder=hashing_embedder, router=router
    ) as opened:
        yield opened


def ingest(engine, llm, tmp_path, name, text, *claims):
    note = tmp_path / name
    note.write_text(f"# Note\n\n{text}\n")
    llm.queue({"claims": list(claims)})
    report = engine.ingest_path(note)
    assert report.errors == []
    return report


def versions(engine, subject="Alice", predicate=None):
    """Every claim version row of ``subject``, current and closed, as stored."""
    store = engine._store
    return [
        claim
        for entity in store.find_entities(subject)
        for claim in store.list_claims(entity.entity_id, predicate=predicate, include_history=True)
    ]


def test_no_claim_row_is_deleted_and_every_change_is_a_new_version(engine, llm, tmp_path):
    ingest(
        engine,
        llm,
        tmp_path,
        "old.md",
        OLD,
        _claim("Alice", "lives_in", "Paris", OLD, "2020-01-01"),
    )
    written = {claim.version_id for claim in versions(engine)}
    original = next(c for c in versions(engine) if c.predicate == "lives_in")
    assert original.status is ClaimStatus.ACTIVE and original.valid_to is None

    ingest(
        engine,
        llm,
        tmp_path,
        "new.md",
        NEW,
        _claim("Alice", "lives_in", "Berlin", NEW, "2023-06-01"),
    )

    after = versions(engine)
    stored = {claim.version_id for claim in after}
    assert written <= stored, "resolution deleted a claim version"
    assert stored > written, "resolution changed a claim without writing a new version"
    # The row that said "Paris, open-ended, active" is still there, unchanged.
    kept = next(c for c in after if c.version_id == original.version_id)
    assert (kept.status, kept.valid_to, kept.tx_to) == (ClaimStatus.ACTIVE, None, DAY1)
    # The claim is now read as a newer version of itself.
    current = engine._store.get_claim(original.claim_id)
    assert current is not None and current.version_id != original.version_id
    assert current.status is ClaimStatus.SUPERSEDED
    assert current.valid_to == datetime(2023, 6, 1, tzinfo=UTC)


def test_a_folded_corroborated_claim_is_archived_not_deleted(engine, llm, tmp_path):
    """The other destructive path: a claim folded into a corroborating one keeps its row."""
    ingest(
        engine,
        llm,
        tmp_path,
        "a.md",
        OLD,
        _claim("Alice", "lives_in", "Paris", OLD, "2020-01-01"),
    )
    ingest(
        engine,
        llm,
        tmp_path,
        "b.md",
        NEW,
        _claim("Alice", "lives_in", "Berlin", NEW, "2023-06-01"),
    )
    written = {claim.version_id for claim in versions(engine)}
    # A second, backdated source for the claim that has already been superseded: the resolver
    # folds it into the first one.
    ingest(
        engine,
        llm,
        tmp_path,
        "c.md",
        "Alice lived in Paris.",
        _claim("Alice", "lives_in", "Paris", "Alice lived in Paris.", "2020-06-01"),
    )

    after = versions(engine)
    assert written <= {claim.version_id for claim in after}
    assert [c.status for c in after if c.status is ClaimStatus.ARCHIVED], "nothing was folded"
    assert [c.object for c in engine.current_state("Alice", "lives_in")] == ["Berlin"]


def test_queries_read_through_canonical_id(engine, clock, llm, tmp_path):
    ingest(
        engine,
        llm,
        tmp_path,
        "old.md",
        OLD,
        _claim("Alice", "lives_in", "Paris", OLD, "2020-01-01"),
    )
    store = engine._store
    alice = store.find_entities("Alice")[0]
    twin = store.add_entity(
        Entity(
            name="Alice Liddell",
            norm_name=normalize_name("Alice Liddell"),
            type="person",
            created_at=clock.now(),
            updated_at=clock.now(),
        )
    )
    store.insert_claim(
        Claim(
            subject_id=twin.entity_id,
            predicate="works_at",
            object_literal="Oxford",
            object_norm=normalize_name("Oxford"),
            valid_from=datetime(2021, 1, 1, tzinfo=UTC),
            tx_from=clock.now(),
            confidence=0.8,
        )
    )
    store.set_canonical(twin.entity_id, alice.entity_id)

    assert sorted(c.object for c in engine.current_state("Alice")) == ["Oxford", "Paris"]
    # A subject argument that only the merged entity answers to still finds the canonical node.
    assert sorted(c.object for c in engine.current_state("Alice Liddell")) == ["Oxford", "Paris"]
    assert [c.object for c in engine.current_state("Alice", "works_at")] == ["Oxford"]
    assert [c.object for c in engine.timeline("Alice", "works_at").entries] == ["Oxford"]
    # Views name the canonical entity, not the merged one.
    assert {c.subject for c in engine.current_state("Alice")} == {"Alice"}


def test_as_of_with_known_at_shows_what_was_believed_then(engine, clock, llm, tmp_path):
    ingest(
        engine,
        llm,
        tmp_path,
        "old.md",
        OLD,
        _claim("Alice", "lives_in", "Paris", OLD, "2020-01-01"),
    )
    clock.advance(timedelta(days=10))
    ingest(
        engine,
        llm,
        tmp_path,
        "new.md",
        NEW,
        _claim("Alice", "lives_in", "Berlin", NEW, "2023-06-01"),
    )
    valid = datetime(2024, 1, 1, tzinfo=UTC)

    # Now that both notes are known, 2024 reads as Berlin.
    assert [c.object for c in engine.as_of("Alice", valid, "lives_in")] == ["Berlin"]
    # Before the second note arrived, the store held only Paris.
    believed = DAY1 + timedelta(days=1)
    as_believed = engine.as_of("Alice", valid, "lives_in", known_at=believed)
    assert [c.object for c in as_believed] == ["Paris"]
    # And a subject nobody has written about is empty at any time.
    assert engine.as_of("Nobody", valid) == []


def test_multi_valued_predicates_get_no_superseded_by_links(engine, llm, tmp_path):
    ingest(
        engine,
        llm,
        tmp_path,
        "a.md",
        "Alice knows Bob.",
        _claim("Alice", "knows", "Bob", "Alice knows Bob.", "2020-01-01", "person"),
    )
    ingest(
        engine,
        llm,
        tmp_path,
        "b.md",
        "Alice knows Carol.",
        _claim("Alice", "knows", "Carol", "Alice knows Carol.", "2023-01-01", "person"),
    )

    entries = engine.timeline("Alice", "knows").entries
    assert sorted(c.object for c in engine.current_state("Alice", "knows")) == ["Bob", "Carol"]
    assert len(entries) == 2
    assert all(e.status is ClaimStatus.ACTIVE and e.valid_to is None for e in entries)
    assert all(e.superseded_by is None for e in entries)
    for entry in entries:
        links = engine._store.get_claim_links(entry.claim_id)
        assert links == []


def test_an_unknown_predicate_is_empty_not_an_error(engine, llm, tmp_path):
    ingest(
        engine,
        llm,
        tmp_path,
        "old.md",
        OLD,
        _claim("Alice", "lives_in", "Paris", OLD, "2020-01-01"),
    )

    assert engine.current_state("Alice", "no_such_predicate") == []
    assert engine.timeline("Alice", "no_such_predicate").entries == []


def test_a_failed_resolution_leaves_the_ingest_and_the_keys(engine, llm, tmp_path, monkeypatch):
    store = engine._store
    real = store.list_unconsolidated_keys
    broken = [True]

    def boom(*args, **kwargs):
        if broken[0]:
            raise RuntimeError("the store is on fire")
        return real(*args, **kwargs)

    monkeypatch.setattr(store, "list_unconsolidated_keys", boom)
    ingest(
        engine,
        llm,
        tmp_path,
        "old.md",
        OLD,
        _claim("Alice", "lives_in", "Paris", OLD, "2020-01-01"),
    )
    ingest(
        engine,
        llm,
        tmp_path,
        "new.md",
        NEW,
        _claim("Alice", "lives_in", "Berlin", NEW, "2023-06-01"),
    )

    # Nothing was lost: both notes are stored, the key is simply still unconsolidated.
    unresolved = sorted(c.object for c in engine.current_state("Alice", "lives_in"))
    assert unresolved == ["Berlin", "Paris"]
    assert engine.timeline("Alice", "lives_in").entries[0].superseded_by is None
    broken[0] = False
    assert store.list_unconsolidated_keys()

    # The next ingest resolves what is pending; the file is unchanged, so no claim is rewritten.
    llm.queue({"claims": []})
    engine.ingest_path(tmp_path / "new.md")
    assert [c.object for c in engine.current_state("Alice", "lives_in")] == ["Berlin"]
