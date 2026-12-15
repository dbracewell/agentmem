import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass

ALICE = "Alice lives in Paris."
BOB = "Bob works at Acme."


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
