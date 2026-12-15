"""Tester follow-ups for S-022: persisted errors and sweep batching."""

from datetime import timedelta

import pytest

from agentmem.config import Settings
from agentmem.extract.predicates import PredicateRegistry
from agentmem.gardener import jobs
from agentmem.gardener.jobs import Job, JobContext, run_jobs
from agentmem.models import Chunk, Claim, Document, Entity, Provenance
from agentmem.store.duckdb_store import DuckDBStore


@pytest.fixture
def registry():
    saved = dict(jobs._REGISTRY)
    yield
    jobs._REGISTRY.clear()
    jobs._REGISTRY.update(saved)


@pytest.fixture
def parts(fixed_clock):
    store = DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3)
    settings = Settings(db_path=":memory:", gardener={"batch_size": 2})
    ctx = JobContext(store, settings, PredicateRegistry.load())
    yield store, ctx
    store.close()


def add_claim(store, clock, subject, obj, predicate="works_at"):
    clock.advance(timedelta(hours=1))
    now = clock.now()
    claim = Claim(
        subject_id=subject,
        predicate=predicate,
        object_literal=obj,
        object_norm=obj,
        valid_from=now,
        tx_from=now,
        confidence=0.6,
    )
    document = Document(
        source_id="src", path=claim.claim_id, content_hash=obj, mtime=now, tx_from=now
    )
    chunk = store.put_document(
        document, [Chunk(ord=0, text=obj, text_hash=obj, start_offset=0, end_offset=len(obj))]
    ).chunks[0]
    store.insert_claim(
        claim,
        [
            Provenance(
                claim_id=claim.claim_id,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                extractor_model="test",
                added_at=now,
            )
        ],
    )
    return claim


def test_error_text_is_persisted_in_gardener_runs(parts, registry):
    def boom(ctx):
        raise RuntimeError("kaput")

    jobs.register(Job("boom", boom))
    run_jobs(parts[1], ["boom"])
    rows = parts[0].list_gardener_runs("boom")
    assert len(rows) == 1
    row = rows[0]
    assert row.error == "RuntimeError: kaput"
    assert row.finished_at is not None
    assert row.stats.get("seconds") is not None


def test_sweep_batches_and_consolidates_everything(parts, fixed_clock):
    store, ctx = parts
    entities = []
    for name in ("ada", "bob", "cyd", "dee"):
        now = fixed_clock.now()
        entities.append(
            store.add_entity(
                Entity(name=name, norm_name=name, type="thing", created_at=now, updated_at=now)
            )
        )
    for entity in entities:
        add_claim(store, fixed_clock, entity.entity_id, f"corp-{entity.name}")
    assert len(store.list_unconsolidated_keys()) == 4

    report = run_jobs(ctx, [jobs.CONTRADICTION_SWEEP])
    stats = report.runs[0].stats
    assert stats["keys"] == 4
    assert stats["batches"] == 2  # batch_size is 2
    assert store.list_unconsolidated_keys() == []
    assert store.list_gardener_runs(jobs.CONTRADICTION_SWEEP)[0].error is None
