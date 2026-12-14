from datetime import timedelta

import numpy as np
import pytest

from agentmem.embed.hashing import HashingEmbedder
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


def test_empty_store_returns_empty_and_still_validates_dimension(store):
    assert store.search_chunks([1, 0, 0], 5) == []
    assert store.search_entities([1, 0, 0], 5) == []
    for method in ("search_chunks", "search_entities"):
        with pytest.raises(StoreError, match=r"3-dimensional 'm'"):
            getattr(store, method)([1, 0], 0)


def test_carried_chunk_embeddings_do_not_duplicate_closed_versions(store, fixed_clock):
    first = Document(
        source_id="src_1",
        path="a.md",
        content_hash="h1",
        mtime=fixed_clock.now(),
        tx_from=fixed_clock.now(),
    )
    v1 = store.put_document(
        first,
        [
            Chunk(
                ord=0,
                text="same",
                text_hash="same",
                start_offset=0,
                end_offset=4,
                embedding=[1, 0, 0],
            ),
            Chunk(
                ord=1,
                text="removed",
                text_hash="removed",
                start_offset=5,
                end_offset=12,
                embedding=[1, 0, 0],
            ),
        ],
    )
    fixed_clock.advance(timedelta(hours=1))
    second = Document(
        source_id="src_1",
        path="a.md",
        content_hash="h2",
        mtime=fixed_clock.now(),
        tx_from=fixed_clock.now(),
    )
    # Embedding omitted on "same": put_document carries it forward from v1.
    v2 = store.put_document(
        second,
        [Chunk(ord=0, text="same", text_hash="same", start_offset=0, end_offset=4)],
    )

    current_hits = store.search_chunks([1, 0, 0], 5)
    assert [hit.chunk.chunk_id for hit in current_hits] == [v2.chunks[0].chunk_id]
    assert current_hits[0].chunk.tx_to is None

    # Closed chunks with higher similarity must not crowd out current chunks when k=1.
    fixed_clock.advance(timedelta(hours=1))
    third = Document(
        source_id="src_1",
        path="a.md",
        content_hash="h3",
        mtime=fixed_clock.now(),
        tx_from=fixed_clock.now(),
    )
    v3 = store.put_document(
        third,
        [
            Chunk(
                ord=0,
                text="current-lower",
                text_hash="current-lower",
                start_offset=0,
                end_offset=13,
                embedding=[0, 1, 0],
            )
        ],
    )
    top_one = store.search_chunks([1, 0, 0], 1)
    assert [hit.chunk.chunk_id for hit in top_one] == [v3.chunks[0].chunk_id]

    all_hits = store.search_chunks([1, 0, 0], 10, include_history=True)
    assert {hit.chunk.chunk_id for hit in all_hits} == {
        v1.chunks[0].chunk_id,
        v1.chunks[1].chunk_id,
        v2.chunks[0].chunk_id,
        v3.chunks[0].chunk_id,
    }


def test_entities_cosine_ordering_limits_and_tie_breaking(store, add_entity):
    # "long" has a larger dot product with [2, 0, 0] than "near", but a lower cosine similarity.
    add_entity("far", [-1, 0, 0])
    add_entity("long", [10, 10, 0])
    add_entity("near", [1, 0.1, 0])

    hits = store.search_entities([2, 0, 0], 2)
    assert names(hits) == ["near", "long"]
    assert [hit.score for hit in hits] == pytest.approx([0.99504, 0.70711], abs=1e-4)
    assert names(store.search_entities([2, 0, 0], 10)) == ["near", "long", "far"]
    assert store.search_entities([2, 0, 0], 0) == []


def test_entity_deduplication_precedes_limit_and_handles_chained_and_zero_members(
    store, add_entity
):
    ada = add_entity("ada", [0, 0, 0])
    countess = add_entity("countess", [0.8, 0.6, 0], canonical_id=ada.entity_id)
    # Chained merge flattens to ada and supplies the highest score for ada's group.
    add_entity("lovelace", [1, 0, 0], canonical_id=countess.entity_id)

    bob = add_entity("bob", [0.6, 0.8, 0])
    # A zero-vector merged member must not poison bob's group score with NaN.
    add_entity("bobby", [0, 0, 0], canonical_id=bob.entity_id)

    # With 5 entity rows across 2 canonical groups, k=2 must return both canonical entities.
    hits = store.search_entities([1, 0, 0], 2)
    assert names(hits) == ["ada", "bob"]
    assert [hit.entity.entity_id for hit in hits] == [ada.entity_id, bob.entity_id]
    assert [hit.score for hit in hits] == pytest.approx([1.0, 0.6], abs=1e-4)


def test_deterministic_tie_breaking_by_id(store, fixed_clock):
    document = Document(
        source_id="src_1",
        path="ties.md",
        content_hash="h",
        mtime=fixed_clock.now(),
        tx_from=fixed_clock.now(),
    )
    store.put_document(
        document,
        [
            Chunk(
                chunk_id="chk_b",
                ord=0,
                text="b",
                text_hash="b",
                start_offset=0,
                end_offset=1,
                embedding=[1, 0, 0],
            ),
            Chunk(
                chunk_id="chk_a",
                ord=1,
                text="a",
                text_hash="a",
                start_offset=1,
                end_offset=2,
                embedding=[1, 0, 0],
            ),
        ],
    )
    chunk_hits = store.search_chunks([1, 0, 0], 2)
    assert [hit.chunk.chunk_id for hit in chunk_hits] == ["chk_a", "chk_b"]

    for entity_id, name in (("ent_b", "b"), ("ent_a", "a")):
        store.add_entity(
            Entity(
                entity_id=entity_id,
                name=name,
                norm_name=name,
                type="person",
                embedding=[1, 0, 0],
                created_at=fixed_clock.now(),
                updated_at=fixed_clock.now(),
            )
        )
    entity_hits = store.search_entities([1, 0, 0], 2)
    assert [hit.entity.entity_id for hit in entity_hits] == ["ent_a", "ent_b"]


def test_vector_search_persists_with_hashing_embedder(tmp_path, fixed_clock):
    embedder = HashingEmbedder()
    db_path = tmp_path / "vectors.duckdb"
    chunk_texts = ["Ada Lovelace designed the Analytical Engine", "DuckDB stores local vectors"]
    chunk_vecs = embedder.embed(chunk_texts)
    entity_vecs = embedder.embed(["Analytical Engine", "DuckDB"])

    with DuckDBStore(
        db_path, clock=fixed_clock, embed_model_id=embedder.model_id, embed_dim=embedder.dim
    ) as store:
        document = Document(
            source_id="src_1",
            path="notes.md",
            content_hash="h",
            mtime=fixed_clock.now(),
            tx_from=fixed_clock.now(),
        )
        store.put_document(
            document,
            [
                Chunk(
                    ord=i,
                    text=text,
                    text_hash=text,
                    start_offset=0,
                    end_offset=len(text),
                    embedding=vec.tolist(),
                )
                for i, (text, vec) in enumerate(zip(chunk_texts, chunk_vecs, strict=True))
            ],
        )
        store.add_entity(
            Entity(
                name="Analytical Engine",
                norm_name="analytical engine",
                type="concept",
                embedding=entity_vecs[0].tolist(),
                created_at=fixed_clock.now(),
                updated_at=fixed_clock.now(),
            )
        )
        store.add_entity(
            Entity(
                name="DuckDB",
                norm_name="duckdb",
                type="software",
                embedding=entity_vecs[1].tolist(),
                created_at=fixed_clock.now(),
                updated_at=fixed_clock.now(),
            )
        )

    with DuckDBStore(db_path, clock=fixed_clock) as reopened:
        query = embedder.embed(["Analytical Engine"])[0]
        chunk_hits = reopened.search_chunks(query, 1)
        entity_hits = reopened.search_entities(query, 1)

        assert texts(chunk_hits) == ["Ada Lovelace designed the Analytical Engine"]
        assert chunk_hits[0].score > 0.4
        assert names(entity_hits) == ["Analytical Engine"]
        assert entity_hits[0].score == pytest.approx(1.0)
        with pytest.raises(StoreError, match=f"{embedder.dim}-dimensional"):
            reopened.search_chunks([1.0, 0.0, 0.0], 1)
