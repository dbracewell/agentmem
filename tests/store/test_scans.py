from collections.abc import Iterator
from datetime import timedelta

import pytest

from agentmem.models import Chunk, Claim, ClaimStatus, Document, Entity
from agentmem.names import normalize_name
from agentmem.store.duckdb_store import DuckDBStore


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3) as opened:
        yield opened


def put(store, fixed_clock, path, text):
    document = Document(
        source_id="src_1",
        path=path,
        content_hash=text,
        mtime=fixed_clock.now(),
        tx_from=fixed_clock.now(),
    )
    chunk = Chunk(
        ord=0, text=text, text_hash=text, start_offset=0, end_offset=len(text), embedding=[1, 0, 0]
    )
    return store.put_document(document, [chunk])


def test_list_current_claims_has_current_versions_of_any_status(store, fixed_clock):
    now = fixed_clock.now()
    entity = store.add_entity(
        Entity(
            name="Ada",
            norm_name=normalize_name("Ada"),
            type="person",
            created_at=now,
            updated_at=now,
        )
    )

    def claim(obj, **extra):
        return Claim(
            subject_id=entity.entity_id,
            predicate=f"p_{obj}",
            object_literal=obj,
            object_norm=obj,
            valid_from=now,
            tx_from=now,
            confidence=0.5,
            **extra,
        )

    active, old, gone = claim("a"), claim("b"), claim("c", status=ClaimStatus.RETRACTED)
    for c in (active, old, gone):
        store.insert_claim(c)
    fixed_clock.advance(timedelta(hours=1))
    store.close_version(old.version_id)
    assert {c.version_id for c in store.list_current_claims()} == {
        active.version_id,
        gone.version_id,
    }


def test_iter_current_chunks_skips_closed_documents(store, fixed_clock):
    put(store, fixed_clock, "a.md", "old text")
    fixed_clock.advance(timedelta(hours=1))
    put(store, fixed_clock, "a.md", "new text")
    put(store, fixed_clock, "b.md", "other")
    texts = [c.text for c in store.iter_current_chunks()]
    assert texts == ["new text", "other"]
    assert all(c.embedding is None for c in store.iter_current_chunks())


def test_list_current_claims_includes_all_statuses_and_orders_by_version_id(store, fixed_clock):
    now = fixed_clock.now()
    entity = store.add_entity(
        Entity(
            name="Ada",
            norm_name=normalize_name("Ada"),
            type="person",
            created_at=now,
            updated_at=now,
        )
    )
    claims = [
        Claim(
            subject_id=entity.entity_id,
            predicate=f"p_{status.value}",
            object_literal=status.value,
            object_norm=status.value,
            valid_from=now,
            tx_from=now,
            confidence=0.5,
            status=status,
        )
        for status in ClaimStatus
    ]
    closed = Claim(
        subject_id=entity.entity_id,
        predicate="p_closed",
        object_literal="closed",
        object_norm="closed",
        valid_from=now,
        tx_from=now,
        confidence=0.5,
    )
    for claim in (*claims, closed):
        store.insert_claim(claim)
    fixed_clock.advance(timedelta(hours=1))
    store.close_version(closed.version_id)

    result = store.list_current_claims()
    assert [c.version_id for c in result] == sorted(c.version_id for c in result)
    assert {c.version_id for c in result} == {c.version_id for c in claims}
    assert {c.status for c in result} == set(ClaimStatus)


def test_iter_current_chunks_orders_and_skips_deleted_documents(store, fixed_clock):
    def put_many(path, texts):
        document = Document(
            source_id="src_1",
            path=path,
            content_hash="|".join(texts),
            mtime=fixed_clock.now(),
            tx_from=fixed_clock.now(),
        )
        chunks = [
            Chunk(
                ord=i,
                text=text,
                text_hash=f"{path}:{i}:{text}",
                start_offset=0,
                end_offset=len(text),
                embedding=[1, 0, 0],
            )
            for i, text in enumerate(texts)
        ]
        return store.put_document(document, chunks)

    put_many("z.md", ["z0", "z1"])
    put_many("deleted.md", ["gone"])
    put_many("a.md", ["a0", "a1"])
    fixed_clock.advance(timedelta(hours=1))
    store.close_document("deleted.md")

    it = store.iter_current_chunks()
    assert isinstance(it, Iterator)
    assert [c.text for c in it] == ["a0", "a1", "z0", "z1"]
