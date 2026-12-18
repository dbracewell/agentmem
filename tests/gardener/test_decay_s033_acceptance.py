"""Independent S-033 acceptance checks: decay archiving through the ``MemoryEngine`` facade.

The story's tests exercise the store directly; these drive the public facade used by the CLI
and MCP (``current_state``, ``as_of``, ``timeline``) and pin the config defaults.
"""

from datetime import timedelta

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.models import Claim, ClaimStatus, Entity

DAY = timedelta(days=1)


def make_engine(clock, embedder, **decay):
    settings = Settings.model_validate({"db_path": ":memory:", "decay": decay})
    return MemoryEngine.open(settings, clock=clock, embedder=embedder)


def add_claim(engine, clock, name, *, confidence=0.8) -> Claim:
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
        last_referenced_at=now,
    )
    store.insert_claim(claim)
    return claim


def run_decay(engine):
    (run,) = engine.run_gardener_once(["decay"]).runs
    assert run.error is None
    return run


def test_decay_is_disabled_by_default_even_without_a_config_section():
    settings = Settings.model_validate({"db_path": ":memory:"})
    assert settings.decay.enabled is False


def test_disabled_decay_keeps_the_claim_in_current_state(fixed_clock, hashing_embedder):
    with make_engine(fixed_clock, hashing_embedder) as engine:
        claim = add_claim(engine, fixed_clock, "Alice")
        fixed_clock.advance(1000 * DAY)
        run = run_decay(engine)
        assert run.stats["enabled"] is False and run.stats["archived"] == 0
        assert [c.claim_id for c in engine.current_state("Alice")] == [claim.claim_id]


def test_archived_claim_leaves_the_facade_current_state_and_returns_via_as_of(
    fixed_clock, hashing_embedder
):
    with make_engine(
        fixed_clock, hashing_embedder, enabled=True, half_life_days=10, archive_below=0.2
    ) as engine:
        claim = add_claim(engine, fixed_clock, "Alice")
        known = fixed_clock.now() + 1 * DAY  # before the run that archives the claim
        fixed_clock.advance(50 * DAY)
        assert run_decay(engine).stats["archived"] == 1

        assert engine.current_state("Alice") == []

        valid_at = claim.valid_from + 1 * DAY
        past = engine.as_of("Alice", valid_at, known_at=known)
        assert [c.claim_id for c in past] == [claim.claim_id]
        assert past[0].status is ClaimStatus.ACTIVE
        assert engine.as_of("Alice", valid_at) == []

        # Nothing was deleted: the claim history still shows the pre-decay version.
        history = engine._store.claim_history(claim.claim_id)
        assert len(history) == 2
        assert {c.status for c in history} == {ClaimStatus.ACTIVE, ClaimStatus.ARCHIVED}


def test_archived_count_is_logged_in_gardener_runs(fixed_clock, hashing_embedder):
    with make_engine(
        fixed_clock, hashing_embedder, enabled=True, half_life_days=10, archive_below=0.2
    ) as engine:
        add_claim(engine, fixed_clock, "Alice")
        add_claim(engine, fixed_clock, "Bob", confidence=0.9)
        fixed_clock.advance(50 * DAY)
        assert run_decay(engine).stats["archived"] == 2
        (row,) = [r for r in engine._store.list_gardener_runs() if r.job == "decay"]
        assert row.stats["archived"] == 2
        assert engine.current_state("Alice") == [] and engine.current_state("Bob") == []


def test_reference_refresh_through_revise_claim_delays_archival(fixed_clock, hashing_embedder):
    with make_engine(
        fixed_clock, hashing_embedder, enabled=True, half_life_days=10, archive_below=0.2
    ) as engine:
        claim = add_claim(engine, fixed_clock, "Alice")
        fixed_clock.advance(30 * DAY)  # 3 half-lives: 0.8 / 8 = 0.1 < 0.2
        assert run_decay(engine).stats["archived"] == 1

        store = engine._store
        archived = store.get_claim(claim.claim_id)
        assert archived.status is ClaimStatus.ARCHIVED
        # Re-activating with a fresh reference is what the retrieval path does via the
        # existing store path (revise_claim); the next run must keep it.
        store.revise_claim(
            archived.version_id,
            {
                "status": ClaimStatus.ACTIVE,
                "ref_count": archived.ref_count + 1,
                "last_referenced_at": fixed_clock.now(),
            },
        )
        fixed_clock.advance(1 * DAY)
        assert run_decay(engine).stats["archived"] == 0
        assert store.get_claim(claim.claim_id).status is ClaimStatus.ACTIVE
        assert [c.claim_id for c in engine.current_state("Alice")] == [claim.claim_id]


def test_unknown_decay_job_name_raises(fixed_clock, hashing_embedder):
    with make_engine(fixed_clock, hashing_embedder) as engine:
        with pytest.raises(ValueError, match="unknown gardener job"):
            engine.run_gardener_once(["no-such-job"])
