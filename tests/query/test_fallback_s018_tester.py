import asyncio
import math
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from agentmem.config import ConfigError, Settings, load_settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.llm.fake import ScriptedLLM
from agentmem.mcp_server import build_server
from agentmem.models import (
    Chunk,
    Claim,
    ClaimStatus,
    ClaimView,
    Document,
    Entity,
    Provenance,
    SearchResult,
    Snippet,
    SourcePassage,
)
from agentmem.names import normalize_name
from agentmem.query.fallback import SourceFallback
from agentmem.query.synthesis import MAX_PASSAGES, AnswerSynthesizer, Synthesis
from agentmem.store.duckdb_store import DuckDBStore

T0 = datetime(2024, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=64)


@pytest.fixture
def store(fixed_clock: Any, embedder: HashingEmbedder):
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id=embedder.model_id, embed_dim=embedder.dim
    ) as opened:
        yield opened


def make_fallback(store: DuckDBStore, embedder: HashingEmbedder, **query: Any) -> SourceFallback:
    settings = Settings.model_validate({"query": query})
    return SourceFallback(store, embedder, settings)


def embed_one(embedder: HashingEmbedder, text: str) -> list[float]:
    return [float(x) for x in embedder.embed([text])[0]]


def cosine(a: list[float], b: list[float]) -> float:
    denom = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / denom if denom > 0.0 else 0.0


def put_doc(
    store: DuckDBStore,
    embedder: HashingEmbedder,
    path: str,
    texts: list[str],
    day: int,
    *,
    embed: bool = True,
    metadata: dict[str, Any] | None = None,
) -> tuple[Document, list[Chunk]]:
    doc = Document(
        source_id="src_1",
        path=path,
        content_hash=f"{path}:{day}:{'|'.join(texts)}",
        mtime=T0 + day * DAY,
        tx_from=T0 + day * DAY,
        metadata=metadata or {},
    )
    chunks = [
        Chunk(
            ord=i,
            text=text,
            text_hash=f"{path}:{day}:{i}:{text}",
            start_offset=0,
            end_offset=len(text),
            embedding=embed_one(embedder, text) if embed else None,
        )
        for i, text in enumerate(texts)
    ]
    written = store.put_document(doc, chunks)
    return written.document, written.chunks


def add_claim_on(
    store: DuckDBStore,
    chunk: Chunk,
    doc: Document,
    *,
    predicate: str = "port",
    obj: str = "8710",
    status: ClaimStatus = ClaimStatus.ACTIVE,
) -> Claim:
    entity = store.add_entity(
        Entity(
            name=f"Server-{predicate}-{obj}",
            norm_name=normalize_name(f"Server-{predicate}-{obj}"),
            type="thing",
            created_at=T0,
            updated_at=T0,
        )
    )
    claim = Claim(
        subject_id=entity.entity_id,
        predicate=predicate,
        object_literal=obj,
        object_norm=obj,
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
                doc_id=doc.doc_id,
                extractor_model="m",
                added_at=T0,
            )
        ],
    )
    return claim


def make_claim_view(
    claim_id: str,
    subject: str,
    predicate: str,
    obj: str,
    *,
    provenance: list[dict[str, str]] | None = None,
) -> ClaimView:
    return ClaimView(
        claim_id=claim_id,
        version_id=f"v-{claim_id}",
        subject_id=f"e-{claim_id}",
        subject=subject,
        predicate=predicate,
        object=obj,
        valid_from=T0,
        tx_from=T0,
        status=ClaimStatus.ACTIVE,
        confidence=0.9,
        provenance=provenance or [],
    )


def test_chunk_with_mixed_active_and_superseded_claims_is_kept(store, embedder):
    doc, [chunk] = put_doc(store, embedder, "a.md", ["server port and host info"], 0)
    add_claim_on(store, chunk, doc, predicate="port", obj="8710", status=ClaimStatus.SUPERSEDED)
    add_claim_on(store, chunk, doc, predicate="host", obj="localhost", status=ClaimStatus.ACTIVE)

    found = make_fallback(store, embedder).passages(
        "server port", embed_one(embedder, "server port"), []
    )
    assert [p.chunk_id for p in found] == [chunk.chunk_id]


def test_chunk_with_only_retracted_claim_is_dropped(store, embedder):
    old_doc, [old_chunk] = put_doc(store, embedder, "old.md", ["server port is 8710"], 0)
    add_claim_on(store, old_chunk, old_doc, status=ClaimStatus.RETRACTED)
    _, [kept_chunk] = put_doc(store, embedder, "kept.md", ["server port is 9200"], 1)

    found = make_fallback(store, embedder).passages(
        "server port", embed_one(embedder, "server port"), []
    )
    assert [p.chunk_id for p in found] == [kept_chunk.chunk_id]


def test_chunk_without_any_claims_is_kept(store, embedder):
    _, [chunk] = put_doc(store, embedder, "notes.md", ["hidden deployment flag alpha"], 0)
    found = make_fallback(store, embedder).passages(
        "deployment flag", embed_one(embedder, "deployment flag"), []
    )
    assert [p.chunk_id for p in found] == [chunk.chunk_id]


def test_as_of_exact_mtime_is_included(store, embedder):
    put_doc(store, embedder, "serve.py", ["PORT = 8710"], 0)
    put_doc(store, embedder, "serve.py", ["PORT = 9200"], 5)
    qvec = embed_one(embedder, "PORT")
    fb = make_fallback(store, embedder)

    assert [p.text for p in fb.passages("port", qvec, [], as_of=T0)] == ["PORT = 8710"]
    assert [p.text for p in fb.passages("port", qvec, [], as_of=T0 + 5 * DAY)] == ["PORT = 9200"]


def test_deleted_document_is_dropped_without_as_of(store, embedder):
    doc, [chunk] = put_doc(store, embedder, "gone.md", ["unique deleted fact"], 0)
    claim = add_claim_on(store, chunk, doc)
    store.close_document("gone.md")
    view = make_claim_view(
        claim.claim_id,
        "Server",
        "port",
        "8710",
        provenance=[{"path": "gone.md", "chunk_id": chunk.chunk_id}],
    )

    found = make_fallback(store, embedder).passages("unique", embed_one(embedder, "unique"), [view])
    assert found == []


def test_stale_provenance_chunk_is_dropped_without_as_of(store, embedder):
    v1_doc, [v1_chunk] = put_doc(store, embedder, "serve.py", ["PORT = 8710"], 0)
    put_doc(store, embedder, "serve.py", ["PORT = 9200"], 2)
    claim = add_claim_on(store, v1_chunk, v1_doc)
    view = make_claim_view(
        claim.claim_id,
        "Server",
        "port",
        "8710",
        provenance=[{"path": "serve.py", "chunk_id": v1_chunk.chunk_id}],
    )

    found = make_fallback(store, embedder).passages("zzz", embed_one(embedder, "zzz"), [view])
    assert all(p.chunk_id != v1_chunk.chunk_id for p in found)
    assert [p.text for p in found] == ["PORT = 9200"]


def test_multiple_chunks_from_newest_version_and_descending_order(store, embedder):
    put_doc(store, embedder, "doc.md", ["old first chunk", "old second chunk"], 0)
    put_doc(store, embedder, "doc.md", ["alpha beta gamma", "completely unrelated zebra"], 3)
    qvec = embed_one(embedder, "alpha beta gamma")

    found = make_fallback(store, embedder, fallback_max_passages=2).passages("alpha", qvec, [])
    assert [p.text for p in found] == ["alpha beta gamma", "completely unrelated zebra"]
    assert found[0].score >= found[1].score


def test_provenance_chunk_without_embedding_is_scored(store, embedder):
    doc, [chunk] = put_doc(store, embedder, "raw.md", ["server binds port 9200"], 0, embed=False)
    claim = add_claim_on(store, chunk, doc)
    view = make_claim_view(
        claim.claim_id,
        "Server",
        "port",
        "9200",
        provenance=[{"path": "raw.md", "chunk_id": chunk.chunk_id}],
    )
    qvec = embed_one(embedder, "server binds port 9200")

    found = make_fallback(store, embedder).passages("port", qvec, [view])
    assert [p.chunk_id for p in found] == [chunk.chunk_id]
    assert found[0].score == pytest.approx(1.0)


def test_best_claim_score_matches_manual_max_cosine_and_zero_vec(store, embedder):
    fb = make_fallback(store, embedder)
    claims = [
        make_claim_view("c1", "Alice", "works_at", "Acme Corp"),
        make_claim_view("c2", "Bob", "lives_in", "Tokyo"),
        make_claim_view("c3", "Server", "port", "9200"),
    ]
    qvec = embed_one(embedder, "Alice Acme port")
    expected = max(
        cosine(qvec, embed_one(embedder, f"{c.subject} {c.predicate} {c.object}")) for c in claims
    )
    assert fb.best_claim_score(qvec, claims) == pytest.approx(expected)
    assert fb.best_claim_score([0.0] * embedder.dim, claims) == 0.0


def test_synthesis_passage_without_date_shows_unknown():
    passage = SourcePassage(
        chunk_id="k1", path="repo/a.py", at=None, text="TIMEOUT = 30", score=0.5
    )
    llm = ScriptedLLM({"answer": "30", "claim_ids": [], "passage_ids": ["k1"]})
    out = AnswerSynthesizer(llm).synthesize("timeout?", SearchResult(), [passage])
    assert out is not None
    assert out.cited_chunk_ids == ["k1"]
    assert out.answerable is True
    assert '["k1", "repo/a.py", "unknown", "TIMEOUT = 30"]' in llm.calls[0].prompt


def test_synthesis_drops_malformed_and_cross_kind_ids():
    claim = make_claim_view("c1", "Alice", "lives_in", "Paris")
    passage = SourcePassage(chunk_id="k1", path="a.md", at=T0, text="Paris office", score=0.6)
    llm = ScriptedLLM(
        {"answer": "Paris", "claim_ids": ["c1", "k1"], "passage_ids": ["c1", 123, None, "k1"]},
        {"answer": "Paris", "claim_ids": ["c1"], "passage_ids": "k1"},
        {"answer": "Paris", "claim_ids": ["c1"]},
    )
    synth = AnswerSynthesizer(llm)
    results = [
        synth.synthesize("where?", SearchResult(claims=[claim]), [passage]) for _ in range(3)
    ]
    assert results[0] == Synthesis("Paris", ["c1"], True, ["k1"])
    assert results[1] == Synthesis("Paris", ["c1"], True, [])
    assert results[2] == Synthesis("Paris", ["c1"], True, [])


def test_synthesis_caps_shown_passages_and_drops_unshown_ids():
    passages = [
        SourcePassage(
            chunk_id=f"k{i}", path=f"f{i}.md", at=T0, text=f"text {i}", score=1.0 - i / 50
        )
        for i in range(MAX_PASSAGES + 1)
    ]
    unshown_id = f"k{MAX_PASSAGES}"
    llm = ScriptedLLM({"answer": "ok", "claim_ids": [], "passage_ids": ["k0", unshown_id]})
    out = AnswerSynthesizer(llm).synthesize("q", SearchResult(), passages)
    assert out is not None
    assert out.cited_chunk_ids == ["k0"]
    assert f'"{unshown_id}"' not in llm.calls[0].prompt


@pytest.mark.parametrize("mode", ["auto", "always", "off"])
@pytest.mark.parametrize("min_score", [0.0, 0.6, 1.0])
@pytest.mark.parametrize("max_passages", [1, 5, 20])
def test_settings_accept_valid_source_fallback_and_bounds(mode, min_score, max_passages):
    settings = load_settings(
        env={},
        overrides={
            "ablation": {"source_fallback": mode},
            "query": {
                "fallback_min_claim_score": min_score,
                "fallback_max_passages": max_passages,
            },
        },
    )
    assert settings.ablation.source_fallback == mode
    assert settings.query.fallback_min_claim_score == min_score
    assert settings.query.fallback_max_passages == max_passages


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf")])
def test_settings_reject_non_finite_claim_score(bad_score):
    with pytest.raises(ConfigError):
        load_settings(env={}, overrides={"query": {"fallback_min_claim_score": bad_score}})


def test_search_result_fallback_fields_and_snippet_shape():
    passage = SourcePassage(chunk_id="k1", path="a.md", at=T0, text="fact", score=0.4)
    snippet = Snippet(path="a.md", chunk_id="k1", text="fact", score=0.4)
    assert set(Snippet.model_fields) == {"path", "chunk_id", "text", "score"}

    default_result = SearchResult()
    assert default_result.source_fallback is False
    assert default_result.best_claim_score is None
    assert default_result.cited_passages == []

    full = SearchResult(
        snippets=[snippet],
        source_fallback=True,
        best_claim_score=0.42,
        cited_passages=[passage],
    )
    assert SearchResult.model_validate_json(full.model_dump_json()) == full


def test_mcp_search_memory_shape_unchanged_with_fallback_fields():
    class FallbackEngine:
        def search(self, query: str, *, k: int = 10, as_of: datetime | None = None) -> SearchResult:
            return SearchResult(
                snippets=[Snippet(path="a.md", chunk_id="k1", text="fact", score=0.4)],
                source_fallback=True,
                best_claim_score=0.2,
                cited_passages=[
                    SourcePassage(chunk_id="k1", path="a.md", at=T0, text="fact", score=0.4)
                ],
            )

        def add_observation(
            self, text: str, *, source: str = "agent", observed_at: datetime | None = None
        ) -> Any:
            raise AssertionError("not called")

        def timeline(self, subject: str, predicate: str | None = None) -> Any:
            raise AssertionError("not called")

    async def call_search() -> Any:
        return await build_server(FallbackEngine()).call_tool("search_memory", {"query": "fact"})

    out = asyncio.run(call_search())
    if isinstance(out, tuple):
        out = out[1]
    assert set(out) == {"query_type", "claims", "entities", "snippets"}
    assert out["snippets"] == [{"path": "a.md", "text": "fact", "score": 0.4}]
