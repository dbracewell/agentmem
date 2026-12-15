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


def test_embedding_gate_blocks_a_pair_that_passes_the_lexical_gate(store, add_entity):
    # "Alice Johnson"/"Alice Smith": embedding cosine 0.5, name similarity 0.3. With the
    # lexical threshold lowered below the name similarity, only the embedding gate can
    # block the pair, so this pins the embedding check on its own.
    add_entity("Alice Johnson")
    add_entity("Alice Smith")
    run = run_jobs(ctx(store, gardener={"dedup_lexical_threshold": 0.2}), [DEDUP]).runs[0]
    assert run.stats["merges"] == 0


def test_lexical_gate_blocks_a_pair_that_passes_the_embedding_gate(store, add_entity):
    # Same pair with the embedding threshold lowered below the cosine: only the lexical
    # gate can block it.
    add_entity("Alice Johnson")
    add_entity("Alice Smith")
    run = run_jobs(
        ctx(store, gardener={"dedup_threshold": 0.4, "dedup_lexical_threshold": 0.6}), [DEDUP]
    ).runs[0]
    assert run.stats["merges"] == 0


def test_run_row_records_the_merge_counts(store, add_entity):
    add_entity("Acme Corporation Ltd", "org")
    add_entity("Acme Corporation Ltd.", "org")
    report = run_jobs(ctx(store), [DEDUP])
    rows = [row for row in store.list_gardener_runs() if row.job == DEDUP]
    assert len(rows) == 1
    row = rows[0]
    assert row.run_id == report.runs[0].run_id and row.error is None
    assert row.stats["merges"] == 1
    assert row.stats["entities_merged"] == 1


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
