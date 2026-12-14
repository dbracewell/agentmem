from datetime import timedelta

import numpy as np
import pytest

from agentmem.models import Chunk, Document, Entity
from agentmem.store.base import StoreError
from agentmem.store.duckdb_store import DuckDBStore


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(":memory:", clock=fixed_clock, embed_model_id="m", embed_dim=3) as opened:
        yield opened


@pytest.fixture
def add_document(store, fixed_clock):
    def add(path, *embeddings):
        """Store a version of ``path`` with one chunk per embedding, keyed by its text."""
        document = Document(
            source_id="src_1",
            path=path,
            content_hash="h",
            mtime=fixed_clock.now(),
            tx_from=fixed_clock.now(),
        )
        chunks = [
            Chunk(
                ord=i,
                text=text,
                text_hash=text,
                start_offset=0,
                end_offset=1,
                embedding=embedding,
            )
            for i, (text, embedding) in enumerate(embeddings)
        ]
        return store.put_document(document, chunks)

    return add


@pytest.fixture
def add_entity(store, fixed_clock):
    def add(name, embedding, **extra):
        return store.add_entity(
            Entity(
                name=name,
                norm_name=name,
                type="person",
                embedding=embedding,
                created_at=fixed_clock.now(),
                updated_at=fixed_clock.now(),
                **extra,
            )
        )

    return add


def texts(hits):
    return [hit.chunk.text for hit in hits]


def names(hits):
    return [hit.entity.name for hit in hits]


def test_chunks_are_ordered_by_cosine_similarity_and_limited(store, add_document):
    # "long" points further from the query than "near" but has the larger dot product.
    add_document("a.md", ("far", [0, 1, 0]), ("long", [10, 10, 0]), ("near", [1, 0.1, 0]))

    hits = store.search_chunks([2, 0, 0], 2)

    assert texts(hits) == ["near", "long"]
    assert [hit.score for hit in hits] == pytest.approx([0.99504, 0.70711], abs=1e-4)
    assert texts(store.search_chunks([2, 0, 0], 10)) == ["near", "long", "far"]
    assert store.search_chunks([2, 0, 0], 0) == []


def test_only_current_chunks_are_returned_by_default(store, fixed_clock, add_document):
    add_document("a.md", ("old", [1, 0, 0]))
    add_document("gone.md", ("deleted", [1, 0, 0]))
    fixed_clock.advance(timedelta(hours=1))
    add_document("a.md", ("new", [0, 1, 0]))
    store.close_document("gone.md")

    assert texts(store.search_chunks([1, 0, 0], 5)) == ["new"]
    everything = store.search_chunks([1, 0, 0], 5, include_history=True)
    assert sorted(texts(everything)) == ["deleted", "new", "old"]
    assert texts(everything)[-1] == "new"


def test_chunks_without_a_usable_embedding_are_skipped(store, add_document):
    add_document("a.md", ("none", None), ("zero", [0, 0, 0]), ("opposite", [-1, 0, 0]))

    assert texts(store.search_chunks([1, 0, 0], 5)) == ["opposite"]


def test_entities_resolve_to_canonical_entities_without_duplicates(store, add_entity):
    ada = add_entity("ada", [0, 1, 0])
    add_entity("countess", [1, 0, 0], canonical_id=ada.entity_id)
    add_entity("lovelace", [1, 0.2, 0], canonical_id=ada.entity_id)
    add_entity("bob", [1, 1, 0])

    hits = store.search_entities([1, 0, 0], 5)

    assert names(hits) == ["ada", "bob"]
    assert [hit.score for hit in hits] == pytest.approx([1.0, 0.70711], abs=1e-4)
    assert hits[0].entity == ada
    assert names(store.search_entities([1, 0, 0], 1)) == ["ada"]


def test_merged_member_can_match_for_a_canonical_without_embedding(store, add_entity):
    ada = add_entity("ada", None)
    add_entity("countess", [1, 0, 0], canonical_id=ada.entity_id)
    add_entity("nothing", None)
    add_entity("zero", [0, 0, 0])

    hits = store.search_entities([1, 0, 0], 5)

    assert names(hits) == ["ada"]
    assert hits[0].entity.embedding is None


@pytest.mark.parametrize("search", ["search_chunks", "search_entities"])
@pytest.mark.parametrize(
    ("vec", "message"),
    [
        ([1, 0], r"shape \(2,\), expected \(3,\)"),
        ([1, 0, 0, 0], r"shape \(4,\), expected \(3,\)"),
        ([], r"shape \(0,\), expected \(3,\)"),
        ([[1, 0, 0]], r"shape \(1, 3\), expected \(3,\)"),
        ([1, float("nan"), 0], "finite"),
        ([1, float("inf"), 0], "finite"),
        (["a", "b", "c"], "sequence of numbers"),
    ],
)
def test_bad_query_vectors_raise_a_clear_error(store, search, vec, message):
    with pytest.raises(StoreError, match=message):
        getattr(store, search)(vec, 3)


@pytest.mark.parametrize("search", ["search_chunks", "search_entities"])
def test_query_edge_cases(store, add_document, add_entity, search):
    add_document("a.md", ("one", [1, 0, 0]))
    add_entity("ada", [1, 0, 0])
    find = getattr(store, search)

    assert find([0, 0, 0], 3) == []
    for vec in (np.array([1, 0, 0], dtype=np.float32), [1e300, 0, 0], [1e-300, 0, 0]):
        assert [hit.score for hit in find(vec, 3)] == pytest.approx([1.0])
    with pytest.raises(ValueError, match="negative"):
        find([1, 0, 0], -1)
