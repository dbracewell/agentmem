from datetime import timedelta

import pytest

from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.extract.predicates import PredicateRegistry
from agentmem.gardener import dedup
from agentmem.gardener.jobs import DEDUP, JobContext, job_names, run_jobs
from agentmem.models import Entity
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
    def add(name, type="person"):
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


def ctx(store, **overrides):
    settings = Settings.model_validate(overrides)
    return JobContext(store, settings, PredicateRegistry.load())


def test_job_is_registered():
    assert DEDUP in job_names()


def test_same_type_near_identical_names_merge(store, add_entity):
    first = add_entity("Acme Corporation Ltd", "org")
    second = add_entity("Acme Corporation Ltd.", "org")
    report = run_jobs(ctx(store), [DEDUP])
    run = report.runs[0]
    assert run.error is None
    assert run.stats["merges"] == 1 and run.stats["entities_merged"] == 1
    [record] = store.list_merges()
    assert record.winner_id == first.entity_id and record.loser_ids == [second.entity_id]
    assert store.get_canonical_entity(second.entity_id).entity_id == first.entity_id
    assert store.list_gardener_runs()


def test_different_types_do_not_merge(store, add_entity):
    add_entity("Acme Corporation Ltd", "org")
    add_entity("Acme Corporation Ltd", "person")
    run = run_jobs(ctx(store), [DEDUP]).runs[0]
    assert run.stats["merges"] == 0
    assert store.list_merges() == []


def test_below_threshold_never_merges(store, add_entity):
    add_entity("Alice Johnson")
    add_entity("Alice Smith")
    run = run_jobs(ctx(store, gardener={"dedup_threshold": 0.99}), [DEDUP]).runs[0]
    assert run.stats["merges"] == 0


def test_undone_merge_is_not_redone(store, add_entity):
    add_entity("Acme Corporation Ltd", "org")
    add_entity("Acme Corporation Ltd.", "org")
    run_jobs(ctx(store), [DEDUP])
    [record] = store.list_merges()
    dedup.undo(store, record.merge_id, registry=PredicateRegistry.load())
    run_jobs(ctx(store), [DEDUP])
    assert len(store.list_merges()) == 1


def test_disabled_gardener_runs_no_dedup(store, add_entity):
    add_entity("Acme Corporation Ltd", "org")
    add_entity("Acme Corporation Ltd.", "org")
    report = run_jobs(ctx(store, ablation={"disable_gardener": True}), [DEDUP])
    assert report.runs == [] and store.list_merges() == []
