from datetime import timedelta

import pytest

from agentmem.embed.hashing import HashingEmbedder
from agentmem.models import (
    Chunk,
    Claim,
    ClaimLink,
    ClaimStatus,
    Document,
    Entity,
    EntityAlias,
    LinkKind,
    Provenance,
)
from agentmem.names import normalize_name
from agentmem.query.retrieval import HybridRetriever, rrf_fuse
from agentmem.store.duckdb_store import DuckDBStore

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


@pytest.fixture
def retriever(store, embedder):
    return HybridRetriever(store, embedder)


@pytest.fixture
def add_entity(store, embedder, fixed_clock):
    def add(name):
        return store.add_entity(
            Entity(
                name=name,
                norm_name=normalize_name(name),
                type="person",
                embedding=[float(x) for x in embedder.embed([name])[0]],
                created_at=fixed_clock.now(),
                updated_at=fixed_clock.now(),
            )
        )

    return add


@pytest.fixture
def add_document(store, embedder, fixed_clock):
    def add(path, text):
        document = Document(
            source_id="src_1",
            path=path,
            content_hash=text,
            mtime=fixed_clock.now(),
            tx_from=fixed_clock.now(),
        )
        vector = [float(x) for x in embedder.embed([text])[0]]
        piece = Chunk(
            ord=0, text=text, text_hash=text, start_offset=0, end_offset=len(text), embedding=vector
        )
        written = store.put_document(document, [piece])
        return written.document, written.chunks[0]

    return add


@pytest.fixture
def add_claim(store, fixed_clock):
    def add(subject, obj, *, chunk=None, document=None, valid_from=None, tx_from=None, **extra):
        claim = Claim(
            subject_id=subject.entity_id,
            predicate="works_at",
            object_literal=obj,
            object_norm=obj,
            valid_from=valid_from or fixed_clock.now(),
            tx_from=tx_from or fixed_clock.now(),
            confidence=0.9,
            **extra,
        )
        provenance = []
        if chunk is not None:
            provenance.append(
                Provenance(
                    claim_id=claim.claim_id,
                    chunk_id=chunk.chunk_id,
                    doc_id=document.doc_id,
                    quote=chunk.text,
                    extractor_model="m",
                    added_at=fixed_clock.now(),
                )
            )
        store.insert_claim(claim, provenance)
        return claim

    return add


def test_empty_store_returns_empty_result(retriever):
    result = retriever.retrieve("anything at all")
    assert result.claims == [] and result.entities == [] and result.snippets == []


def test_blank_query_and_bad_k(retriever):
    assert retriever.retrieve("   ").snippets == []
    with pytest.raises(ValueError):
        retriever.retrieve("x", k=0)


def test_query_matching_chunk_returns_snippet_with_path(retriever, add_document):
    add_document("notes/a.md", "The gardener merges duplicate entities")
    add_document("notes/b.md", "Cooking pasta needs salted water")
    result = retriever.retrieve("gardener merges duplicate entities")
    assert result.snippets[0].path == "notes/a.md"
    assert result.snippets[0].score > 0.8
    assert result.snippets[0].text.startswith("The gardener")


def test_entity_name_returns_current_claims_with_provenance(
    retriever, add_entity, add_document, add_claim
):
    ada = add_entity("Ada Lovelace")
    document, chunk = add_document("people.md", "Ada Lovelace works at Acme")
    add_claim(ada, "acme", chunk=chunk, document=document)
    result = retriever.retrieve("Where does Ada Lovelace work?")
    assert [e.name for e in result.entities][:1] == ["Ada Lovelace"]
    (claim,) = result.claims
    assert claim.subject == "Ada Lovelace" and claim.object == "acme"
    assert claim.provenance[0].path == "people.md"
    assert claim.provenance[0].chunk_id == chunk.chunk_id


def test_alias_matches(retriever, store, add_entity, add_claim, fixed_clock):
    ada = add_entity("Ada Lovelace")
    store.add_alias(
        EntityAlias(
            entity_id=ada.entity_id,
            alias="Countess",
            norm_alias="countess",
            added_at=fixed_clock.now(),
        )
    )
    add_claim(ada, "acme")
    result = retriever.retrieve("what did the Countess do")
    assert [c.subject for c in result.claims] == ["Ada Lovelace"]
    assert result.entities[0].aliases == ["Countess"]


def test_as_of_and_known_at(retriever, store, add_entity, add_claim, fixed_clock):
    ada = add_entity("Ada Lovelace")
    t0 = fixed_clock.now()
    old = add_claim(ada, "acme", valid_from=t0 - 10 * DAY)
    fixed_clock.advance(DAY)
    t1 = fixed_clock.now()
    store.revise_claim(old.version_id, {"valid_to": t0 - 2 * DAY, "status": ClaimStatus.SUPERSEDED})
    new = add_claim(ada, "initech", valid_from=t0 - 2 * DAY, tx_from=t1)
    store.add_claim_link(
        ClaimLink(
            from_claim_id=old.claim_id,
            to_claim_id=new.claim_id,
            kind=LinkKind.SUPERSEDED_BY,
            tx_from=t1,
        )
    )
    current = retriever.retrieve("Ada Lovelace")
    assert {c.object for c in current.claims} == {"initech"}
    earlier = retriever.retrieve("Ada Lovelace", as_of=t0 - 5 * DAY)
    assert {c.object for c in earlier.claims} == {"acme"}
    assert earlier.claims[0].superseded_by == new.claim_id
    # Before the revision was recorded, the old claim was still current.
    before = retriever.retrieve("Ada Lovelace", known_at=t0 + timedelta(hours=1))
    assert {c.object for c in before.claims} == {"acme"}


def test_multi_signal_result_ranks_first(retriever, add_entity, add_document, add_claim):
    ada = add_entity("Ada Lovelace")
    bob = add_entity("Ada Byron")
    document, chunk = add_document("people.md", "Ada Lovelace works at Acme")
    add_claim(ada, "acme", chunk=chunk, document=document)
    add_claim(bob, "acme")
    result = retriever.retrieve("Ada Lovelace works at Acme", k=5)
    assert result.claims[0].subject == "Ada Lovelace"
    assert result.entities[0].name == "Ada Lovelace"
    assert len(result.claims) == 2
    assert result.claims[0].score > result.claims[1].score


def test_deterministic(retriever, add_entity, add_document, add_claim):
    for name in ("Ada Lovelace", "Ada Byron", "Alan Turing"):
        entity = add_entity(name)
        document, chunk = add_document(f"{name}.md", f"{name} works at Acme")
        add_claim(entity, "acme", chunk=chunk, document=document)
    first = retriever.retrieve("Ada works at Acme")
    second = retriever.retrieve("Ada works at Acme")
    assert first == second


def test_rrf_fuse():
    fused = rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60)
    assert [item for item, _ in fused] == ["b", "a", "d", "c"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert rrf_fuse([]) == []
    assert rrf_fuse([["a", "a"]]) == [("a", pytest.approx(1 / 61))]


def test_empty_store_with_temporal_args_returns_empty_result(retriever, fixed_clock):
    now = fixed_clock.now()
    result = retriever.retrieve("anything", as_of=now - DAY, known_at=now)
    assert result.claims == [] and result.entities == [] and result.snippets == []


def test_merged_entity_and_object_entity_resolution(
    retriever, store, embedder, add_entity, add_document, add_claim, fixed_clock
):
    ada = add_entity("Ada Lovelace")
    merged = store.add_entity(
        Entity(
            name="Augusta King",
            norm_name=normalize_name("Augusta King"),
            type="person",
            canonical_id=ada.entity_id,
            merged_into=ada.entity_id,
            embedding=[float(x) for x in embedder.embed(["Augusta King"])[0]],
            created_at=fixed_clock.now(),
            updated_at=fixed_clock.now(),
        )
    )
    acme = add_entity("Acme Corp")
    document, chunk = add_document("bio.md", "Augusta King works at Acme Corp")
    claim = Claim(
        subject_id=merged.entity_id,
        predicate="works_at",
        object_entity_id=acme.entity_id,
        object_norm="acme corp",
        valid_from=fixed_clock.now(),
        tx_from=fixed_clock.now(),
        confidence=0.9,
    )
    store.insert_claim(
        claim,
        [
            Provenance(
                claim_id=claim.claim_id,
                chunk_id=chunk.chunk_id,
                doc_id=document.doc_id,
                quote=chunk.text,
                extractor_model="m",
                added_at=fixed_clock.now(),
            )
        ],
    )

    result = retriever.retrieve("Where does Augusta King work?")
    assert [e.entity_id for e in result.entities][:1] == [ada.entity_id]
    assert [e.name for e in result.entities][:1] == ["Ada Lovelace"]
    (found,) = result.claims
    assert found.subject == "Ada Lovelace"
    assert found.object_entity_id == acme.entity_id
    assert found.object == "Acme Corp"
    assert found.provenance[0].path == "bio.md"


def test_vector_only_entity_match_returns_claims(retriever, add_entity, add_claim):
    ada = add_entity("Ada Lovelace")
    add_claim(ada, "acme")
    # "Lovelace" is not the full entity name, so lexical name match does not fire,
    # while vector search via search_entities still matches "Ada Lovelace".
    result = retriever.retrieve("Lovelace")
    assert [e.name for e in result.entities] == ["Ada Lovelace"]
    assert [c.object for c in result.claims] == ["acme"]


def test_k_limits_all_result_lists(retriever, add_entity, add_document, add_claim):
    for i in range(5):
        entity = add_entity(f"Ada Team{i}")
        doc, chunk = add_document(f"doc{i}.md", f"Ada Team{i} builds widgets")
        add_claim(entity, f"widget{i}", chunk=chunk, document=doc)
    result = retriever.retrieve("Ada builds widgets", k=2)
    assert len(result.claims) == 2
    assert len(result.entities) == 2
    assert len(result.snippets) == 2


def test_bitemporal_as_of_and_known_at_combined(
    retriever, store, add_entity, add_claim, fixed_clock
):
    ada = add_entity("Ada Lovelace")
    t0 = fixed_clock.now()
    old = add_claim(ada, "acme", valid_from=t0 - 10 * DAY)
    fixed_clock.advance(DAY)
    t1 = fixed_clock.now()
    store.revise_claim(old.version_id, {"valid_to": t0 - 2 * DAY, "status": ClaimStatus.SUPERSEDED})
    add_claim(ada, "initech", valid_from=t0 - 2 * DAY, tx_from=t1)

    # At t0 + 1h, old was still open-ended so it was believed valid at t0 - 1 DAY.
    then = retriever.retrieve("Ada Lovelace", as_of=t0 - DAY, known_at=t0 + timedelta(hours=1))
    assert {c.object for c in then.claims} == {"acme"}
    # At t1 + 1h, the revision is known so initech is what was valid at t0 - 1 DAY.
    later = retriever.retrieve("Ada Lovelace", as_of=t0 - DAY, known_at=t1 + timedelta(hours=1))
    assert {c.object for c in later.claims} == {"initech"}


def test_known_at_does_not_leak_future_supersession_link(
    retriever, store, add_entity, add_claim, fixed_clock
):
    ada = add_entity("Ada Lovelace")
    t0 = fixed_clock.now()
    old = add_claim(ada, "acme", valid_from=t0 - 10 * DAY)

    fixed_clock.advance(DAY)
    t1 = fixed_clock.now()
    store.revise_claim(old.version_id, {"valid_to": t0 - 2 * DAY, "status": ClaimStatus.SUPERSEDED})
    new = add_claim(ada, "initech", valid_from=t0 - 2 * DAY, tx_from=t1)
    store.add_claim_link(
        ClaimLink(
            from_claim_id=old.claim_id,
            to_claim_id=new.claim_id,
            kind=LinkKind.SUPERSEDED_BY,
            tx_from=t1,
        )
    )

    before = retriever.retrieve("Ada Lovelace", known_at=t0 + timedelta(hours=1))
    (claim,) = before.claims
    assert claim.status is ClaimStatus.ACTIVE
    assert claim.superseded_by is None


def test_known_at_does_not_leak_future_provenance(
    retriever, store, add_entity, add_document, add_claim, fixed_clock
):
    ada = add_entity("Ada Lovelace")
    t0 = fixed_clock.now()
    doc0, chunk0 = add_document("initial.md", "Ada Lovelace works at acme")
    old = add_claim(ada, "acme", chunk=chunk0, document=doc0, valid_from=t0 - 10 * DAY)

    fixed_clock.advance(DAY)
    t1 = fixed_clock.now()
    doc1, chunk1 = add_document("later.md", "Additional confirmation recorded at t1")
    store.add_provenance(
        Provenance(
            claim_id=old.claim_id,
            chunk_id=chunk1.chunk_id,
            doc_id=doc1.doc_id,
            quote=chunk1.text,
            extractor_model="m",
            added_at=t1,
        )
    )

    before = retriever.retrieve("Ada Lovelace", known_at=t0 + timedelta(hours=1))
    (claim,) = before.claims
    assert [p.path for p in claim.provenance] == ["initial.md"]


def test_rrf_preserves_vector_entity_ranking_order(retriever, add_entity, add_document, add_claim):
    # Query "Gamma Delta":
    # - "Gamma Delta Extra" is NOT a lexical name match, is rank #1 in search_entities (0.8165),
    #   and its claim has live chunk support (rank #1 in by_support) -> RRF = 1/61 + 1/61 = 2/61.
    # - "Delta" IS a lexical name match (rank #1 in by_name), is rank #2 in search_entities
    #   (0.7071), and has no chunk support -> RRF = 1/61 + 1/62.
    higher_vec = add_entity("Gamma Delta Extra")
    named_only = add_entity("Delta")
    doc, chunk = add_document("rockets.md", "Gamma Delta Extra builds rockets")
    add_claim(higher_vec, "rockets", chunk=chunk, document=doc)
    add_claim(named_only, "boats")

    result = retriever.retrieve("Gamma Delta", k=5)
    assert [c.subject for c in result.claims] == ["Gamma Delta Extra", "Delta"]
    assert result.claims[0].score == pytest.approx(2 / 61)
    assert result.claims[1].score == pytest.approx(1 / 61 + 1 / 62)


def test_name_match_respects_word_boundaries_and_excludes_closed_chunks(
    retriever, store, add_entity, add_document, add_claim
):
    ada = add_entity("Ada")
    add_claim(ada, "acme")
    add_document("gone.md", "Canada maple syrup")
    store.close_document("gone.md")
    result = retriever.retrieve("Canada maple syrup")
    assert result.entities == []
    assert result.claims == []
    assert result.snippets == []
