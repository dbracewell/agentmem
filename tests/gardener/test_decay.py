"""The decay Gardener job archives unreferenced claims (S-033, F-8)."""

from datetime import timedelta

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.gardener.decay import effective_confidence
from agentmem.models import Claim, ClaimStatus, Entity

DAY = timedelta(days=1)


def make_engine(clock, embedder, **decay):
    settings = Settings(db_path=":memory:", decay=decay)
    return MemoryEngine.open(settings, clock=clock, embedder=embedder)


@pytest.fixture
def decaying(fixed_clock, hashing_embedder):
    with make_engine(
        fixed_clock, hashing_embedder, enabled=True, half_life_days=10, archive_below=0.2
    ) as engine:
        yield engine


def add_claim(engine, clock, name, *, confidence=0.8, referenced=True) -> Claim:
    store = engine._store
    now = clock.now()
    entity = store.add_entity(
        Entity(name=name, norm_name=name.lower(), type="person", created_at=now, updated_at=now)
    )
    claim = Claim(
        subject_id=entity.entity_id,
        predicate="likes",
        object_literal="tea",
        object_norm="tea",
        valid_from=now,
        tx_from=now,
        confidence=confidence,
        last_referenced_at=now if referenced else None,
    )
    store.insert_claim(claim)
    return claim


def decay_stats(engine):
    (run,) = engine.run_gardener_once(["decay"]).runs
    assert run.error is None
    return run.stats


def test_effective_confidence_halves_per_half_life(fixed_clock):
    now = fixed_clock.now()
    claim = Claim(
        subject_id="e",
        predicate="p",
        object_literal="o",
        object_norm="o",
        valid_from=now,
        tx_from=now,
        confidence=0.8,
    )
    assert effective_confidence(claim, now + 10 * DAY, 10, now) == pytest.approx(0.4)
    assert effective_confidence(claim, now, 10, now) == pytest.approx(0.8)


def test_disabled_job_changes_nothing(fixed_clock, hashing_embedder):
    with make_engine(fixed_clock, hashing_embedder) as engine:
        claim = add_claim(engine, fixed_clock, "Alice")
        fixed_clock.advance(1000 * DAY)
        stats = decay_stats(engine)
        assert stats["archived"] == 0 and stats["enabled"] is False
        assert len(engine._store.claim_history(claim.claim_id)) == 1
        assert engine._store.get_claim(claim.claim_id).status is ClaimStatus.ACTIVE


def test_unreferenced_claim_is_archived_as_new_version(decaying, fixed_clock):
    store = decaying._store
    claim = add_claim(decaying, fixed_clock, "Alice")
    before = [c.version_id for c in store.claim_history(claim.claim_id)]
    fixed_clock.advance(50 * DAY)  # 5 half-lives: 0.8 / 32 < 0.2
    assert decay_stats(decaying)["archived"] == 1
    history = store.claim_history(claim.claim_id)
    assert [c.version_id for c in history[: len(before)]] == before  # nothing deleted
    assert len(history) == 2
    old, new = history
    assert old.tx_to is not None and old.status is ClaimStatus.ACTIVE
    assert new.tx_to is None and new.status is ClaimStatus.ARCHIVED
    assert new.cause == "decay" and new.confidence == claim.confidence


def test_recently_referenced_claim_is_kept(decaying, fixed_clock):
    claim = add_claim(decaying, fixed_clock, "Alice")
    fixed_clock.advance(50 * DAY)
    # A retrieval references the claim through the existing store path.
    current = decaying._store.get_claim(claim.claim_id)
    decaying._store.revise_claim(
        current.version_id,
        {"ref_count": current.ref_count + 1, "last_referenced_at": fixed_clock.now()},
    )
    fixed_clock.advance(1 * DAY)
    stats = decay_stats(decaying)
    assert stats["archived"] == 0 and stats["examined"] == 1
    assert decaying._store.get_claim(claim.claim_id).status is ClaimStatus.ACTIVE


def test_never_referenced_claim_ages_from_its_first_version(decaying, fixed_clock):
    claim = add_claim(decaying, fixed_clock, "Alice", referenced=False)
    fixed_clock.advance(50 * DAY)
    assert decay_stats(decaying)["archived"] == 1
    assert decaying._store.get_claim(claim.claim_id).status is ClaimStatus.ARCHIVED


def test_archived_claim_leaves_current_state_but_stays_in_the_past(decaying, fixed_clock):
    store = decaying._store
    claim = add_claim(decaying, fixed_clock, "Alice")
    known = fixed_clock.now() + 1 * DAY
    fixed_clock.advance(2 * DAY)
    fixed_clock.advance(50 * DAY)
    decay_stats(decaying)
    subject = claim.subject_id
    assert store.query_current(subject) == []
    assert [c.claim_id for c in store.query_current(subject, known_at=known)] == [claim.claim_id]
    valid_at = claim.valid_from + 1 * DAY
    assert store.query_as_of(subject, valid_at) == []
    assert [c.claim_id for c in store.query_as_of(subject, valid_at, known_at=known)] == [
        claim.claim_id
    ]


def test_second_run_archives_nothing_more_and_stats_are_logged(decaying, fixed_clock):
    add_claim(decaying, fixed_clock, "Alice")
    add_claim(decaying, fixed_clock, "Bob")
    fixed_clock.advance(50 * DAY)
    assert decay_stats(decaying)["archived"] == 2
    assert decay_stats(decaying)["archived"] == 0
    logged = [r for r in decaying._store.list_gardener_runs() if r.job == "decay"]
    assert sorted(r.stats["archived"] for r in logged) == [0, 2]


def test_batches_cover_every_claim(fixed_clock, hashing_embedder):
    settings = Settings(
        db_path=":memory:",
        decay={"enabled": True, "half_life_days": 10, "archive_below": 0.2},
        gardener={"batch_size": 2},
    )
    with MemoryEngine.open(settings, clock=fixed_clock, embedder=hashing_embedder) as engine:
        for name in "abcde":
            add_claim(engine, fixed_clock, name)
        fixed_clock.advance(50 * DAY)
        stats = decay_stats(engine)
        assert stats["examined"] == 5 and stats["archived"] == 5
