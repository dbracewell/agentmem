from datetime import UTC, datetime, timedelta

import pytest

from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.models import (
    Chunk,
    Claim,
    ClaimStatus,
    ClaimView,
    Document,
    Entity,
    Provenance,
)
from agentmem.names import normalize_name
from agentmem.query.fallback import SourceFallback
from agentmem.store.duckdb_store import DuckDBStore

T0 = datetime(2024, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)


@pytest.fixture
def embedder():
    return HashingEmbedder(dim=64)


@pytest.fixture
def store(fixed_clock, embedder):
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id=embedder.model_id, embed_dim=embedder.dim
    ) as opened:
        yield opened


def make(store, embedder, **query):
    settings = Settings.model_validate({"query": query})
    return SourceFallback(store, embedder, settings)


def vec(embedder, text):
    return [float(x) for x in embedder.embed([text])[0]]


def put(store, embedder, path, text, day, *, metadata=None, doc_path=None):
    document = Document(
        source_id="src_1",
        path=doc_path or path,
        content_hash=text,
        mtime=T0 + day * DAY,
        tx_from=T0 + day * DAY,
        metadata=metadata or {},
    )
    piece = Chunk(
        ord=0,
        text=text,
        text_hash=text,
        start_offset=0,
        end_offset=len(text),
        embedding=vec(embedder, text),
    )
    written = store.put_document(document, [piece])
    return written.document, written.chunks[0]


def claim_on(store, chunk, document, *, status=ClaimStatus.ACTIVE):
    entity = store.add_entity(
        Entity(
            name="Server",
            norm_name=normalize_name("Server"),
            type="thing",
            created_at=T0,
            updated_at=T0,
        )
    )
    claim = Claim(
        subject_id=entity.entity_id,
        predicate="port",
        object_literal="8710",
        object_norm="8710",
        valid_from=T0,
        tx_from=T0,
        confidence=0.9,
        status=status,
    )
    store.insert_claim(
        claim,
        [
            Provenance(
                claim_id=claim.claim_id,
                chunk_id=chunk.chunk_id,
                doc_id=document.doc_id,
                extractor_model="m",
                added_at=T0,
            )
        ],
    )
    return claim


def test_newest_version_per_path_only(store, embedder):
    put(store, embedder, "serve.py", "DEFAULT_PORT = 8710", 0)
    put(store, embedder, "serve.py", "DEFAULT_PORT = 9200", 5)
    found = make(store, embedder).passages("port", vec(embedder, "DEFAULT_PORT"), [])
    assert [p.text for p in found] == ["DEFAULT_PORT = 9200"]
    assert found[0].path == "serve.py" and found[0].at == T0 + 5 * DAY


def test_as_of_cuts_newer_versions(store, embedder):
    put(store, embedder, "serve.py", "DEFAULT_PORT = 8710", 0)
    put(store, embedder, "serve.py", "DEFAULT_PORT = 9200", 5)
    query_vec = vec(embedder, "DEFAULT_PORT")
    found = make(store, embedder).passages("p", query_vec, [], as_of=T0 + 2 * DAY)
    assert [p.text for p in found] == ["DEFAULT_PORT = 8710"]
    assert make(store, embedder).passages("p", query_vec, [], as_of=T0 - DAY) == []


def test_observations_share_a_source_path(store, embedder):
    meta = {"source": "repo/serve.py"}
    put(store, embedder, "x", "DEFAULT_PORT = 8710", 0, metadata=meta, doc_path="observation:1")
    put(store, embedder, "x", "DEFAULT_PORT = 9200", 3, metadata=meta, doc_path="observation:2")
    found = make(store, embedder).passages("p", vec(embedder, "DEFAULT_PORT"), [])
    assert [(p.path, p.text) for p in found] == [("repo/serve.py", "DEFAULT_PORT = 9200")]
    at_two = make(store, embedder).passages(
        "p", vec(embedder, "DEFAULT_PORT"), [], as_of=T0 + 2 * DAY
    )
    assert [p.text for p in at_two] == ["DEFAULT_PORT = 8710"]


def test_chunk_with_only_superseded_claims_is_dropped(store, embedder):
    old_doc, old_chunk = put(store, embedder, "a.md", "the port is 8710", 0)
    claim_on(store, old_chunk, old_doc, status=ClaimStatus.SUPERSEDED)
    live_doc, live_chunk = put(store, embedder, "b.md", "the port is 9200", 1)
    claim_on(store, live_chunk, live_doc)
    found = make(store, embedder).passages("port", vec(embedder, "the port is"), [])
    assert [p.path for p in found] == ["b.md"]


def test_provenance_chunks_of_claims_are_candidates(store, embedder):
    document, chunk = put(store, embedder, "a.md", "unrelated words entirely", 0)
    claim = claim_on(store, chunk, document)
    view = ClaimView(
        claim_id=claim.claim_id,
        version_id=claim.version_id,
        subject_id=claim.subject_id,
        subject="Server",
        predicate="port",
        object="8710",
        valid_from=T0,
        tx_from=T0,
        status=ClaimStatus.ACTIVE,
        confidence=0.9,
        provenance=[{"path": "a.md", "chunk_id": chunk.chunk_id}],
    )
    # The embedding search finds nothing close; the claim's own chunk is still offered.
    found = make(store, embedder).passages("zzz", vec(embedder, "zzz"), [view])
    assert [p.chunk_id for p in found] == [chunk.chunk_id]


def test_max_passages_is_respected(store, embedder):
    for i in range(6):
        put(store, embedder, f"n{i}.md", f"note about port {i}", i)
    query_vec = vec(embedder, "note about port")
    assert len(make(store, embedder).passages("p", query_vec, [])) == 5
    assert len(make(store, embedder, fallback_max_passages=2).passages("p", query_vec, [])) == 2


def test_best_claim_score(store, embedder):
    fallback = make(store, embedder)
    view = ClaimView(
        claim_id="c",
        version_id="v",
        subject_id="e",
        subject="Server",
        predicate="default_port",
        object="9200",
        valid_from=T0,
        tx_from=T0,
        status=ClaimStatus.ACTIVE,
        confidence=0.9,
    )
    other = view.model_copy(update={"subject": "Cat", "predicate": "eats", "object": "fish"})
    assert fallback.best_claim_score(vec(embedder, "q"), []) is None
    exact = fallback.best_claim_score(vec(embedder, "Server default_port 9200"), [other, view])
    assert exact == pytest.approx(1.0)
    far = fallback.best_claim_score(vec(embedder, "Server default_port 9200"), [other])
    assert far is not None and far < 0.5
