import pytest

from agentmem.config import Settings, TieringMode
from agentmem.embed.hashing import HashingEmbedder
from agentmem.engine import MemoryEngine
from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import ClaimStatus, TimePrecision

ALICE = "Alice lives in Paris."
BOB = "Bob works at Acme."


class RecordingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.embedded: list[str] = []

    def embed(self, texts):
        self.embedded.extend(texts)
        return super().embed(texts)


def claim(subject, predicate, obj, quote, *, object_type=None, anchor=None):
    return {
        "subject": subject,
        "subject_type": "person",
        "predicate": predicate,
        "object": obj,
        "object_type": object_type,
        "temporal_anchor": anchor,
        "confidence": 0.9,
        "quote": quote,
    }


def reply(*claims):
    return {"claims": list(claims)}


@pytest.fixture
def llm():
    return ScriptedLLM(model_id="scripted-x")


@pytest.fixture
def extracting(fixed_clock, hashing_embedder, llm):
    router = ModelRouter(small={task: llm for task in TaskClass})
    settings = Settings(db_path=":memory:")
    with MemoryEngine.open(
        settings, clock=fixed_clock, embedder=hashing_embedder, router=router
    ) as opened:
        yield opened


def write_note(tmp_path, alice=ALICE, bob=BOB):
    note = tmp_path / "note.md"
    note.write_text(f"# One\n\n{alice}\n\n# Two\n\n{bob}\n")
    return note


def ingest_two(extracting, llm, note):
    llm.queue(
        reply(claim("Alice", "lives_in", "Paris", ALICE, object_type="place")),
        reply(claim("Bob", "works_at", "Acme", BOB, object_type="organization")),
    )
    return extracting.ingest_path(note)


def test_claims_have_provenance_with_quote_and_offsets(extracting, llm, tmp_path):
    report = ingest_two(extracting, llm, write_note(tmp_path))

    assert report.errors == []
    assert report.claims_added == 2
    assert report.entities_created == 4
    store = extracting._store
    assert store.list_unsupported_claims() == []
    (document,) = store.list_current_documents()
    chunks = {c.chunk_id: c for c in store.get_chunks(document.doc_id)}
    seen = 0
    for chunk in chunks.values():
        for record in store.get_chunk_provenance(chunk.chunk_id, live_only=True):
            seen += 1
            assert record.doc_id == document.doc_id
            assert record.extractor_model == "scripted-x"
            assert chunk.text[record.start_offset : record.end_offset] == record.quote
    assert seen == 2


def test_unchanged_file_makes_no_llm_calls(extracting, llm, tmp_path):
    note = write_note(tmp_path)
    ingest_two(extracting, llm, note)
    calls = len(llm.calls)

    report = extracting.ingest_path(note)

    assert report.files_unchanged == 1
    assert len(llm.calls) == calls


def test_edit_reextracts_only_changed_chunk(extracting, llm, tmp_path):
    note = write_note(tmp_path)
    ingest_two(extracting, llm, note)
    calls = len(llm.calls)
    changed = "Bob works at Initech."
    llm.queue(reply(claim("Bob", "works_at", "Initech", changed, object_type="organization")))
    write_note(tmp_path, bob=changed)

    report = extracting.ingest_path(note)

    assert len(llm.calls) == calls + 1
    assert "Initech" in llm.prompts[-1] and "Alice" not in llm.prompts[-1]
    assert report.chunks_reused >= 1
    assert report.claims_added == 1


def test_llm_error_keeps_chunks_and_logs(extracting, llm, tmp_path):
    llm.queue(LLMError("down"), LLMError("down"))

    report = extracting.ingest_path(write_note(tmp_path))

    assert report.files_ingested == 1
    assert report.claims_added == 0
    assert extracting.stats().chunks == report.chunks_added > 0
    log = extracting._store.list_ingest_log()
    assert any(row.event == "extract" and row.status == "error" for row in log)


def test_invalid_json_after_retries_does_not_raise(extracting, llm, tmp_path):
    llm.queue(*["not json"] * 6)

    report = extracting.ingest_path(write_note(tmp_path))

    assert report.files_ingested == 1
    assert extracting.stats().chunks > 0
    assert any(row.event == "extract" for row in extracting._store.list_ingest_log())


def test_rejected_claim_is_logged(extracting, llm, tmp_path):
    bad = claim("Alice", "lives_in", "Paris", "text that is not in the chunk")
    llm.queue(reply(bad), reply(bad), reply(bad), reply())

    report = extracting.ingest_path(write_note(tmp_path))

    assert report.claims_rejected >= 1
    assert any(row.status == "rejected" for row in extracting._store.list_ingest_log())


def test_two_mentions_resolve_to_one_entity(extracting, llm, tmp_path):
    first = "Alice Smith lives in Paris."
    second = "Alice Smith works at Acme."
    llm.queue(
        reply(claim("Alice Smith", "lives_in", "Paris", first, object_type="place")),
        reply(claim("alice smith", "works_at", "Acme", second, object_type="organization")),
    )

    report = extracting.ingest_path(write_note(tmp_path, alice=first, bob=second))

    assert report.claims_added == 2
    names = [n for n in extracting._store.list_entity_names() if n.norm_name == "alice smith"]
    assert len({n.canonical_id for n in names}) == 1
    assert extracting.stats().entities == 3


def test_without_router_chunks_are_stored_and_nothing_extracted(engine, tmp_path):
    report = engine.ingest_path(write_note(tmp_path))

    assert report.claims_added == 0
    assert report.errors == []
    assert engine.stats().chunks > 0


def test_provenance_and_claim_fields_match_source_chunk(extracting, llm, tmp_path):
    note = tmp_path / "bio.md"
    note.write_text("# Bio\n\nAlice works for Acme since March 2023. She has 2 cats.\n")
    llm.queue(
        reply(
            claim(
                "Alice",
                "works for",
                "Acme",
                "Alice works for Acme since March 2023.",
                object_type="organization",
                anchor="March 2023",
            ),
            claim("Alice", "has_pets", "2 cats", "She has 2 cats."),
        )
    )

    report = extracting.ingest_path(note)

    assert report.errors == []
    assert report.claims_added == 2
    assert report.entities_created == 2
    store = extracting._store
    (document,) = store.list_current_documents()
    (chunk,) = store.get_chunks(document.doc_id)
    (alice,) = store.find_entities("Alice", type="person")
    (acme,) = store.find_entities("Acme", type="organization")

    claims = {c.predicate: c for c in store.list_claims(alice.entity_id)}
    assert set(claims) == {"works_at", "has_pets"}

    works = claims["works_at"]
    assert works.subject_id == alice.entity_id
    assert works.object_entity_id == acme.entity_id
    assert works.object_literal is None
    assert works.valid_from.year == 2023 and works.valid_from.month == 3
    assert works.valid_from_precision is TimePrecision.MONTH
    assert works.status is ClaimStatus.ACTIVE

    pets = claims["has_pets"]
    assert pets.object_entity_id is None
    assert pets.object_literal == "2 cats"
    assert pets.object_norm == "2 cats"
    assert pets.valid_from_precision is TimePrecision.UNKNOWN

    for stored in claims.values():
        (prov,) = store.get_provenance(stored.claim_id, live_only=True)
        assert prov.chunk_id == chunk.chunk_id
        assert prov.doc_id == document.doc_id
        assert prov.start_offset is not None and prov.end_offset is not None
        assert prov.start_offset < prov.end_offset
        assert chunk.text[prov.start_offset : prov.end_offset] == prov.quote
        assert prov.extractor_model == "scripted-x"


def test_engine_routes_extraction_tier_and_honors_max_retries(
    fixed_clock, hashing_embedder, tmp_path
):
    extraction_llm = ScriptedLLM(model_id="small-extract")
    gardener_llm = ScriptedLLM(model_id="small-gardener")
    synthesis_llm = ScriptedLLM(model_id="small-synthesis")
    frontier_llm = ScriptedLLM(model_id="frontier-big")

    note = tmp_path / "one.md"
    note.write_text(ALICE)

    # Tiered mode routes extraction to small[EXTRACTION], never gardener/synthesis/frontier.
    tiered_router = ModelRouter(
        TieringMode.TIERED,
        small={TaskClass.EXTRACTION: extraction_llm, TaskClass.GARDENER: gardener_llm},
        large=frontier_llm,
    )
    extraction_llm.queue(reply(claim("Alice", "lives_in", "Paris", ALICE, object_type="place")))
    with MemoryEngine.open(
        Settings(db_path=":memory:"),
        clock=fixed_clock,
        embedder=hashing_embedder,
        router=tiered_router,
    ) as eng:
        report = eng.ingest_path(note)
        assert report.claims_added == 1
        assert len(extraction_llm.calls) == 1
        assert len(gardener_llm.calls) == 0
        assert len(synthesis_llm.calls) == 0
        assert len(frontier_llm.calls) == 0

    # Frontier-only mode routes extraction to the large model and honors extraction.max_retries=0.
    frontier_llm.queue("not valid json")
    frontier_router = ModelRouter(TieringMode.FRONTIER_ONLY, large=frontier_llm)
    with MemoryEngine.open(
        Settings(db_path=":memory:", extraction={"max_retries": 0}),
        clock=fixed_clock,
        embedder=hashing_embedder,
        router=frontier_router,
    ) as eng:
        report = eng.ingest_path(note)
        assert len(frontier_llm.calls) == 1
        assert report.files_ingested == 1
        assert report.claims_added == 0
        assert eng.stats().chunks == 1
        log = eng._store.list_ingest_log()
        assert any(row.event == "extract" and row.status == "error" for row in log)


def test_edit_skips_reembedding_unchanged_chunk_and_updates_claims(fixed_clock, llm, tmp_path):
    embedder = RecordingEmbedder()
    router = ModelRouter(small={task: llm for task in TaskClass})
    with MemoryEngine.open(
        Settings(db_path=":memory:"), clock=fixed_clock, embedder=embedder, router=router
    ) as eng:
        note = write_note(tmp_path)
        ingest_two(eng, llm, note)
        embedder.embedded.clear()
        calls = len(llm.calls)

        changed = "Bob works at Initech."
        llm.queue(reply(claim("Bob", "works_at", "Initech", changed, object_type="organization")))
        write_note(tmp_path, bob=changed)

        report = eng.ingest_path(note)

        assert len(llm.calls) == calls + 1
        assert all("Alice" not in text for text in embedder.embedded)
        assert any("Initech" in text for text in embedder.embedded)
        assert report.chunks_reused == 1
        assert report.chunks_added == 1
        assert report.claims_added == 1
        assert report.claims_retracted == 1

        store = eng._store
        (doc,) = store.list_current_documents()
        chunks = {c.chunk_id: c for c in store.get_chunks(doc.doc_id)}

        (alice,) = store.find_entities("Alice", type="person")
        (alice_claim,) = store.list_claims(alice.entity_id)
        assert alice_claim.status is ClaimStatus.ACTIVE
        (alice_prov,) = store.get_provenance(alice_claim.claim_id, live_only=True)
        assert alice_prov.doc_id == doc.doc_id
        assert alice_prov.chunk_id in chunks
        assert (
            chunks[alice_prov.chunk_id].text[alice_prov.start_offset : alice_prov.end_offset]
            == ALICE
        )
        assert alice_prov.extractor_model == "scripted-x"

        (bob,) = store.find_entities("Bob", type="person")
        bob_claims = {
            store.get_entity(c.object_entity_id).name: c.status
            for c in store.list_claims(bob.entity_id)
            if c.object_entity_id is not None
        }
        assert bob_claims == {"Acme": ClaimStatus.RETRACTED, "Initech": ClaimStatus.ACTIVE}


def test_failed_chunk_recovers_on_reingest_without_reembedding_chunks(fixed_clock, llm, tmp_path):
    embedder = RecordingEmbedder()
    router = ModelRouter(small={task: llm for task in TaskClass})
    with MemoryEngine.open(
        Settings(db_path=":memory:"), clock=fixed_clock, embedder=embedder, router=router
    ) as eng:
        note = write_note(tmp_path)
        # First chunk succeeds, second chunk fails after invalid JSON retries.
        llm.queue(
            reply(claim("Alice", "lives_in", "Paris", ALICE, object_type="place")),
            "not json",
            "not json",
            "not json",
        )
        first = eng.ingest_path(note)
        assert first.files_ingested == 1
        assert first.claims_added == 1
        assert eng.stats().chunks == 2
        assert any(
            row.event == "extract" and row.status == "error" for row in eng._store.list_ingest_log()
        )

        # Next ingest of unchanged file retries only the failed chunk without re-embedding chunks.
        embedder.embedded.clear()
        calls_before_retry = len(llm.calls)
        llm.queue(reply(claim("Bob", "works_at", "Acme", BOB, object_type="organization")))
        second = eng.ingest_path(note)
        assert second.files_unchanged == 1
        assert second.claims_added == 1
        assert second.errors == []
        assert len(llm.calls) == calls_before_retry + 1
        assert all("# Two" not in text and "# One" not in text for text in embedder.embedded)

        # Third ingest makes zero LLM calls.
        calls_after_retry = len(llm.calls)
        third = eng.ingest_path(note)
        assert third.files_unchanged == 1
        assert len(llm.calls) == calls_after_retry


def test_resolver_gate_merges_lexical_variants_and_keeps_incompatible_types_separate(
    extracting, llm, tmp_path
):
    first = "Alice works at Acme Corp."
    second = "Acme Corp builds rockets. Apple makes phones. Apple is a fruit."
    llm.queue(
        reply(claim("Alice", "works_at", "Acme Corp.", first, object_type="organization")),
        reply(
            {
                "subject": "Acme Corp",
                "subject_type": "organization",
                "predicate": "builds",
                "object": "rockets",
                "object_type": None,
                "temporal_anchor": None,
                "confidence": 0.9,
                "quote": "Acme Corp builds rockets.",
            },
            {
                "subject": "Apple",
                "subject_type": "organization",
                "predicate": "makes",
                "object": "phones",
                "object_type": None,
                "temporal_anchor": None,
                "confidence": 0.9,
                "quote": "Apple makes phones.",
            },
            {
                "subject": "Apple",
                "subject_type": "fruit",
                "predicate": "is_a",
                "object": "fruit",
                "object_type": None,
                "temporal_anchor": None,
                "confidence": 0.9,
                "quote": "Apple is a fruit.",
            },
        ),
    )

    report = extracting.ingest_path(write_note(tmp_path, alice=first, bob=second))

    assert report.errors == []
    assert report.claims_added == 4
    store = extracting._store

    # "Acme Corp." (object) and "Acme Corp" (subject) resolved to one canonical entity.
    acme_matches = store.find_entities("Acme Corp", type="organization")
    assert len(acme_matches) == 1
    acme = acme_matches[0]
    (alice,) = store.find_entities("Alice", type="person")
    (works_claim,) = store.list_claims(alice.entity_id, predicate="works_at")
    (builds_claim,) = store.list_claims(acme.entity_id, predicate="builds")
    assert works_claim.object_entity_id == builds_claim.subject_id == acme.entity_id
    assert any(a.norm_alias == "acme corp" for a in store.list_aliases(acme.entity_id))

    # Same name with incompatible types stays two distinct entities.
    assert len(store.find_entities("Apple")) == 2
