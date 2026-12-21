"""Tester verification for S-077: overwrite_only flows through dedup, job, and engine."""

from datetime import timedelta

import pytest

from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.engine import MemoryEngine
from agentmem.extract.predicates import PredicateRegistry
from agentmem.gardener import dedup
from agentmem.gardener.jobs import DEDUP, JobContext, run_jobs
from agentmem.models import Claim, ClaimStatus, Entity
from agentmem.store.duckdb_store import DuckDBStore

EMBEDDER = HashingEmbedder()


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id=EMBEDDER.model_id, embed_dim=EMBEDDER.dim
    ) as opened:
        yield opened


@pytest.fixture
def add_entity(store, fixed_clock):
    def add(name: str, type: str = "org") -> Entity:
        fixed_clock.advance(timedelta(seconds=1))
        now = fixed_clock.now()
        vec = [float(x) for x in EMBEDDER.embed([name])[0]]
        return store.add_entity(
            Entity(
                name=name,
                norm_name=name.lower(),
                type=type,
                embedding=vec,
                created_at=now,
                updated_at=now,
            )
        )

    return add


def _add_claim(store: DuckDBStore, fixed_clock, subject: Entity, obj: str) -> Claim:
    fixed_clock.advance(timedelta(hours=1))
    now = fixed_clock.now()
    claim = Claim(
        subject_id=subject.entity_id,
        predicate="lives_in",
        object_literal=obj,
        object_norm=obj.lower(),
        valid_from=now,
        tx_from=now,
        confidence=0.8,
    )
    store.insert_claim(claim)
    return claim


@pytest.mark.parametrize("flag,expected", [(True, True), (False, False)])
def test_dedup_job_passes_overwrite_only_to_resolve(store, add_entity, monkeypatch, flag, expected):
    add_entity("Acme Corporation Ltd")
    add_entity("Acme Corporation Ltd.")
    seen: list[bool] = []

    def spy_resolve(s, registry, keys, **kwargs):
        seen.append(kwargs.get("overwrite_only", False))

    monkeypatch.setattr(dedup, "resolve", spy_resolve)
    settings = Settings.model_validate({"ablation": {"overwrite_only": flag}})
    ctx = JobContext(store, settings, PredicateRegistry.load())
    report = run_jobs(ctx, [DEDUP])
    assert report.runs[0].stats["merges"] == 1
    assert seen == [expected]


@pytest.mark.parametrize("flag", [True, False])
def test_engine_undo_merge_passes_overwrite_only_to_resolve(fixed_clock, monkeypatch, flag):
    settings = Settings.model_validate(
        {"db_path": ":memory:", "ablation": {"overwrite_only": flag}}
    )
    seen: list[bool] = []

    def spy_resolve(s, registry, keys, **kwargs):
        seen.append(kwargs.get("overwrite_only", False))

    monkeypatch.setattr(dedup, "resolve", spy_resolve)
    with MemoryEngine.open(settings, clock=fixed_clock, embedder=EMBEDDER) as engine:
        now = fixed_clock.now()
        a = engine._store.add_entity(
            Entity(
                name="Ada Lovelace",
                norm_name="ada lovelace",
                type="person",
                created_at=now,
                updated_at=now,
            )
        )
        b = engine._store.add_entity(
            Entity(
                name="Ada Lovelace ",
                norm_name="ada lovelace ",
                type="person",
                created_at=now,
                updated_at=now,
            )
        )
        record = dedup.merge(engine._store, a.entity_id, [b.entity_id], "test", 1.0)
        seen.clear()
        engine.undo_merge(record.merge_id)
    assert seen == [flag]


def test_dedup_undo_default_passes_overwrite_only_false(store, add_entity, monkeypatch):
    a = add_entity("Ada Lovelace", "person")
    b = add_entity("Ada Lovelace ", "person")
    seen: list[bool] = []
    monkeypatch.setattr(
        dedup,
        "resolve",
        lambda s, registry, keys, **kwargs: seen.append(kwargs.get("overwrite_only", False)),
    )
    record = dedup.merge(store, a.entity_id, [b.entity_id], "test", 1.0)
    seen.clear()
    dedup.undo(store, record.merge_id)
    assert seen == [False]


def test_dedup_merge_end_to_end_overwrite_only_overwrites_in_place(store, fixed_clock, add_entity):
    a = add_entity("Ada Lovelace", "person")
    b = add_entity("Ada Lovelace ", "person")
    first = _add_claim(store, fixed_clock, a, "Paris")
    second = _add_claim(store, fixed_clock, b, "Berlin")

    dedup.merge(
        store,
        a.entity_id,
        [b.entity_id],
        "dup",
        1.0,
        registry=PredicateRegistry.load(),
        clock=fixed_clock,
        overwrite_only=True,
    )

    first_history = store.claim_history(first.claim_id)
    second_history = store.claim_history(second.claim_id)
    assert len(first_history) == 1
    assert first_history[0].object_literal == "Berlin"
    assert first_history[0].status is ClaimStatus.ACTIVE
    assert len(second_history) == 1
    assert second_history[0].status is ClaimStatus.ARCHIVED


def test_dedup_merge_end_to_end_default_keeps_history(store, fixed_clock, add_entity):
    a = add_entity("Ada Lovelace", "person")
    b = add_entity("Ada Lovelace ", "person")
    first = _add_claim(store, fixed_clock, a, "Paris")
    second = _add_claim(store, fixed_clock, b, "Berlin")

    dedup.merge(
        store,
        a.entity_id,
        [b.entity_id],
        "dup",
        1.0,
        registry=PredicateRegistry.load(),
        clock=fixed_clock,
    )

    first_history = store.claim_history(first.claim_id)
    second_history = store.claim_history(second.claim_id)
    assert first_history[-1].status is ClaimStatus.SUPERSEDED
    assert first_history[-1].object_literal == "Paris"
    assert second_history[-1].status is ClaimStatus.ACTIVE
    assert second_history[-1].object_literal == "Berlin"
