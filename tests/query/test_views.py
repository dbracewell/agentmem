from datetime import timedelta

import pytest

from agentmem.embed.hashing import HashingEmbedder
from agentmem.models import (
    Chunk,
    Claim,
    ClaimLink,
    Document,
    Entity,
    LinkKind,
    Provenance,
)
from agentmem.names import normalize_name
from agentmem.query.views import build_claim_view
from agentmem.store.duckdb_store import DuckDBStore

DAY = timedelta(days=1)


@pytest.fixture
def store(fixed_clock):
    embedder = HashingEmbedder(dim=16)
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id=embedder.model_id, embed_dim=embedder.dim
    ) as opened:
        yield opened


def _entity(store, clock, name):
    return store.add_entity(
        Entity(
            name=name,
            norm_name=normalize_name(name),
            type="person",
            embedding=[0.0] * 16,
            created_at=clock.now(),
            updated_at=clock.now(),
        )
    )


def _claim(subject, obj, clock, **extra):
    return Claim(
        subject_id=subject.entity_id,
        predicate="works_at",
        object_literal=obj,
        object_norm=obj,
        valid_from=clock.now(),
        tx_from=clock.now(),
        confidence=0.9,
        **extra,
    )


def test_view_resolves_names_literals_and_provenance(store, fixed_clock):
    ada = _entity(store, fixed_clock, "Ada")
    acme = _entity(store, fixed_clock, "Acme")
    doc = Document(
        source_id="src_1",
        path="notes/a.md",
        content_hash="h",
        mtime=fixed_clock.now(),
        tx_from=fixed_clock.now(),
    )
    piece = Chunk(
        ord=0, text="Ada", text_hash="t", start_offset=0, end_offset=3, embedding=[0.0] * 16
    )
    written = store.put_document(doc, [piece])
    literal = _claim(ada, "Acme Corp", fixed_clock)
    linked = _claim(ada, "acme", fixed_clock, object_entity_id=acme.entity_id)
    record = Provenance(
        claim_id=literal.claim_id,
        chunk_id=written.chunks[0].chunk_id,
        doc_id=written.document.doc_id,
        quote="Ada works at Acme Corp",
        extractor_model="m",
        added_at=fixed_clock.now(),
    )
    store.insert_claim(literal, [record])
    store.insert_claim(linked, [])

    view = build_claim_view(store, literal, score=0.5)
    assert (view.subject, view.object, view.score) == ("Ada", "Acme Corp", 0.5)
    assert [(p.path, p.quote) for p in view.provenance] == [
        ("notes/a.md", "Ada works at Acme Corp")
    ]
    assert view.superseded_by is None

    assert build_claim_view(store, linked).object == "Acme"
    assert build_claim_view(store, linked).score is None


def test_known_at_filters_provenance_and_links(store, fixed_clock):
    ada = _entity(store, fixed_clock, "Ada")
    t0 = fixed_clock.now()
    old = _claim(ada, "Acme", fixed_clock)
    new = _claim(ada, "Initech", fixed_clock)
    doc = Document(source_id="src_1", path="a.md", content_hash="h", mtime=t0, tx_from=t0)
    piece = Chunk(
        ord=0, text="x", text_hash="t", start_offset=0, end_offset=1, embedding=[0.0] * 16
    )
    written = store.put_document(doc, [piece])
    late = Provenance(
        claim_id=old.claim_id,
        chunk_id=written.chunks[0].chunk_id,
        doc_id=written.document.doc_id,
        quote="late",
        extractor_model="m",
        added_at=t0 + 2 * DAY,
    )
    store.insert_claim(old, [late])
    store.insert_claim(new, [])
    link = ClaimLink(
        from_claim_id=old.claim_id,
        to_claim_id=new.claim_id,
        kind=LinkKind.SUPERSEDED_BY,
        tx_from=t0 + 2 * DAY,
    )
    store.add_claim_link(link)

    before = build_claim_view(store, old, known_at=t0 + DAY)
    assert before.provenance == []
    assert before.superseded_by is None

    after = build_claim_view(store, old, known_at=t0 + 3 * DAY)
    assert [p.quote for p in after.provenance] == ["late"]
    assert after.superseded_by == new.claim_id

    assert build_claim_view(store, old).superseded_by == new.claim_id
    assert build_claim_view(store, old, link_holds=lambda c, link: False).superseded_by is None
    assert build_claim_view(store, old, links=[]).superseded_by is None
