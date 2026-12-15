from datetime import UTC, datetime, timedelta

import pytest

from agentmem.clock import FixedClock
from agentmem.config import IngestSettings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.ingest.pipeline import IngestPipeline
from agentmem.models import (
    Claim,
    ClaimStatus,
    Entity,
    IngestError,
    IngestReport,
    Provenance,
    Source,
    SourceKind,
)
from agentmem.store.duckdb_store import DuckDBStore

NOW = datetime(2026, 1, 1, tzinfo=UTC)
NOTE = "# One\n\nAlice works at Acme.\n\n# Two\n\nBob lives in Oslo.\n"


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__(dim=16)
        self.texts: list[str] = []
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        self.texts.extend(texts)
        return super().embed(texts)


class TickingClock(FixedClock):
    def now(self):
        self.advance(timedelta(seconds=1))
        return super().now()


class ClaimPerChunk:
    """An extraction step that claims the last word of each chunk about one subject."""

    def __init__(self, store, subject_id: str) -> None:
        self.store = store
        self.subject_id = subject_id
        self.texts: list[str] = []
        self.failing = False

    def __call__(self, document, chunk):
        self.texts.append(chunk.text)
        if self.failing:
            raise RuntimeError("model is down")
        word = chunk.text.split()[-1].strip(".")
        existing = [
            claim
            for claim in self.store.list_claims(self.subject_id)
            if claim.object_norm == word
        ]
        claim = (
            existing[0]
            if existing
            else Claim(
                subject_id=self.subject_id,
                predicate="mentions",
                object_literal=word,
                object_norm=word,
                valid_from=NOW,
                tx_from=self.store_clock.now(),
                confidence=0.9,
            )
        )
        record = Provenance(
            claim_id=claim.claim_id,
            chunk_id=chunk.chunk_id,
            doc_id=document.doc_id,
            extractor_model="test",
            added_at=NOW,
        )
        if existing:
            self.store.add_provenance(record)
            return None
        self.store.insert_claim(claim, [record])
        return IngestReport(claims_added=1)


@pytest.fixture
def clock():
    return TickingClock(NOW)


@pytest.fixture
def store(clock):
    with DuckDBStore(":memory:", clock=clock, embed_model_id="hash", embed_dim=16) as opened:
        yield opened


@pytest.fixture
def embedder():
    return CountingEmbedder()


@pytest.fixture
def step(store, clock):
    subject = store.add_entity(
        Entity(name="Note", norm_name="note", type="thing", created_at=NOW, updated_at=NOW)
    )
    extract = ClaimPerChunk(store, subject.entity_id)
    extract.store_clock = clock
    return extract


@pytest.fixture
def pipeline(store, embedder, clock, step):
    return IngestPipeline(store, embedder, clock=clock, extract=step)


@pytest.fixture
def note(tmp_path):
    path = tmp_path / "note.md"
    path.write_text(NOTE)
    return path


def statuses(store, step):
    return {c.object_norm: c.status for c in store.list_claims(step.subject_id)}


def test_new_file_is_stored_embedded_and_extracted(pipeline, store, embedder, step, note):
    report = pipeline.ingest_file(note)

    assert (report.files_ingested, report.chunks_added, report.claims_added) == (1, 2, 2)
    document = store.get_current_document(str(note))
    assert all(chunk.embedding for chunk in store.get_chunks(document.doc_id))
    assert len(embedder.texts) == len(step.texts) == 2
    assert store.get_source(document.source_id).root_path == str(note.parent)
    assert store.list_ingest_log(str(note))[0].status == "ok"


def test_unchanged_file_does_nothing(pipeline, store, embedder, step, note):
    pipeline.ingest_file(note)
    embedder.texts.clear()
    step.texts.clear()
    note.write_text(NOTE.replace("\n", "  \n"))  # only trailing whitespace

    report = pipeline.ingest_file(note)

    assert report == IngestReport(files_unchanged=1)
    assert len(store.document_history(str(note))) == 1
    assert embedder.texts == step.texts == []


def test_changed_section_only_processes_new_chunks(pipeline, store, embedder, step, note):
    pipeline.ingest_file(note)
    embedder.texts.clear()
    step.texts.clear()
    note.write_text(NOTE.replace("Oslo", "Rome"))

    report = pipeline.ingest_file(note)

    assert (report.chunks_added, report.chunks_reused, report.claims_retracted) == (1, 1, 1)
    assert embedder.texts == step.texts == ["# Two\n\nBob lives in Rome."]
    assert statuses(store, step) == {
        "Acme": ClaimStatus.ACTIVE,
        "Oslo": ClaimStatus.RETRACTED,
        "Rome": ClaimStatus.ACTIVE,
    }
    document = store.get_current_document(str(note))
    acme = next(c for c in store.list_claims(step.subject_id) if c.object_norm == "Acme")
    live = store.get_provenance(acme.claim_id, live_only=True)
    assert [record.doc_id for record in live] == [document.doc_id]


def test_claim_restated_in_an_edited_chunk_is_not_retracted(pipeline, store, step, note):
    pipeline.ingest_file(note)
    note.write_text(NOTE.replace("Bob lives", "Robert lives"))

    report = pipeline.ingest_file(note)

    assert report.claims_retracted == 0
    assert statuses(store, step)["Oslo"] is ClaimStatus.ACTIVE


def test_delete_retracts_only_claims_without_other_provenance(
    pipeline, store, step, note, tmp_path
):
    other = tmp_path / "other.md"
    other.write_text("# Three\n\nCarol also works at Acme.\n")
    pipeline.ingest_files([note, other])
    doc_id = store.get_current_document(str(note)).doc_id
    note.unlink()

    report = pipeline.delete_file(note)

    assert (report.files_deleted, report.claims_retracted) == (1, 1)
    assert store.get_current_document(str(note)) is None
    assert store.document_history(str(note))[0].tx_to is not None
    assert statuses(store, step) == {"Acme": ClaimStatus.ACTIVE, "Oslo": ClaimStatus.RETRACTED}
    for claim in store.list_claims(step.subject_id):
        assert all(r.doc_id != doc_id for r in store.get_provenance(claim.claim_id, live_only=True))
    oslo = next(c for c in store.list_claims(step.subject_id) if c.object_norm == "Oslo")
    assert [v.status for v in store.claim_history(oslo.claim_id)] == [
        ClaimStatus.ACTIVE,
        ClaimStatus.RETRACTED,
    ]
    assert pipeline.delete_file(note) == IngestReport()


def test_failing_files_are_logged_and_do_not_stop_others(pipeline, store, note, tmp_path):
    binary = tmp_path / "bad.md"
    binary.write_bytes(b"\0\0\0")

    report = pipeline.ingest_files([binary, tmp_path / "missing.md", note])

    assert (report.files_ingested, report.files_skipped, len(report.errors)) == (1, 2, 2)
    entry = store.list_ingest_log(str(binary))[0]
    assert (entry.status, entry.detail) == ("error", "binary content")


def test_embedder_failure_leaves_no_version(store, clock, note):
    class Broken(CountingEmbedder):
        def embed(self, texts):
            raise RuntimeError("no model\n" + "x" * 1000)

    report = IngestPipeline(store, Broken(), clock=clock).ingest_file(note)

    assert len(report.errors[0].message) == 500
    assert "\n" not in report.errors[0].message
    assert store.document_history(str(note)) == []
    assert store.list_ingest_log(str(note))[0].status == "error"


def test_failed_extraction_is_retried(pipeline, store, embedder, step, note):
    step.failing = True
    report = pipeline.ingest_file(note)
    assert (report.files_ingested, len(report.errors)) == (1, 2)
    assert store.list_ingest_log(str(note))[1].event == "extract"

    step.failing = False
    embedder.texts.clear()
    report = pipeline.ingest_file(note)

    assert (report.files_unchanged, report.claims_added) == (1, 2)
    assert embedder.texts == []
    step.texts.clear()
    pipeline.ingest_file(note)
    assert step.texts == []


def test_failed_chunk_stays_pending_across_versions(pipeline, step, note):
    step.failing = True
    pipeline.ingest_file(note)
    step.failing = False
    step.texts.clear()
    note.write_text(NOTE.replace("Oslo", "Rome"))

    pipeline.ingest_file(note)

    assert len(step.texts) == 2


def test_rejections_reported_by_the_step_are_logged(store, embedder, clock, note):
    def reject(document, chunk):
        return IngestReport(
            claims_rejected=1, errors=[IngestError(path=document.path, message="bad claim")]
        )

    report = IngestPipeline(store, embedder, clock=clock, extract=reject).ingest_file(note)

    assert report.claims_rejected == 2
    rejected = [e for e in store.list_ingest_log(str(note)) if e.status == "rejected"]
    assert len(rejected) == 2


def test_default_step_extracts_nothing(store, embedder, note):
    report = IngestPipeline(store, embedder, clock=TickingClock(NOW)).ingest_file(note)

    assert (report.files_ingested, report.claims_added, report.errors) == (1, 0, [])


def test_unchanged_file_makes_zero_embedder_calls_for_crlf_and_non_normalized_path(
    pipeline, store, embedder, step, note, tmp_path
):
    pipeline.ingest_file(note)
    log_count = len(store.list_ingest_log(str(note)))
    embedder.calls = 0
    embedder.texts.clear()
    step.texts.clear()

    # Exact re-ingest via a non-normalized path, then with CRLF line endings.
    alias_path = tmp_path / "sub" / ".." / note.name
    assert pipeline.ingest_file(alias_path) == IngestReport(files_unchanged=1)
    note.write_bytes(NOTE.replace("\n", "\r\n").encode("utf-8"))
    assert pipeline.ingest_file(note) == IngestReport(files_unchanged=1)

    assert embedder.calls == 0
    assert embedder.texts == step.texts == []
    assert len(store.document_history(str(note))) == 1
    assert len(store.list_ingest_log(str(note))) == log_count


def test_changed_section_versions_document_carries_embeddings_and_retires_old_provenance(
    pipeline, store, embedder, step, note
):
    pipeline.ingest_file(note)
    v1 = store.get_current_document(str(note))
    v1_chunks = store.get_chunks(v1.doc_id)
    embedder.calls = 0
    embedder.texts.clear()
    step.texts.clear()

    note.write_text(NOTE.replace("Oslo", "Rome"))
    report = pipeline.ingest_file(note)

    assert (report.files_ingested, report.chunks_added, report.chunks_reused) == (1, 1, 1)
    assert embedder.calls == 1
    assert embedder.texts == step.texts == ["# Two\n\nBob lives in Rome."]

    history = store.document_history(str(note))
    assert len(history) == 2
    closed_v1, v2 = history
    assert closed_v1.tx_to == v2.tx_from
    assert v2.tx_to is None
    assert all(chunk.tx_to == v2.tx_from for chunk in store.get_chunks(v1.doc_id))

    v2_chunks = store.get_chunks(v2.doc_id)
    assert all(chunk.tx_to is None for chunk in v2_chunks)
    assert v2_chunks[0].embedding == v1_chunks[0].embedding

    acme = next(c for c in store.list_claims(step.subject_id) if c.object_norm == "Acme")
    all_prov = store.get_provenance(acme.claim_id, live_only=False)
    assert [(p.doc_id, p.chunk_id, p.live) for p in all_prov] == [
        (v1.doc_id, v1_chunks[0].chunk_id, False),
        (v2.doc_id, v2_chunks[0].chunk_id, True),
    ]

    oslo = next(c for c in store.list_claims(step.subject_id) if c.object_norm == "Oslo")
    oslo_versions = store.claim_history(oslo.claim_id)
    assert [v.status for v in oslo_versions] == [ClaimStatus.ACTIVE, ClaimStatus.RETRACTED]
    assert oslo_versions[0].tx_to == oslo_versions[1].tx_from
    assert oslo_versions[1].cause == f"changed:{v2.doc_id}"


def test_reordered_removed_and_emptied_sections_skip_embedding_and_extraction(
    pipeline, store, embedder, step, note
):
    pipeline.ingest_file(note)
    embedder.calls = 0
    embedder.texts.clear()
    step.texts.clear()

    # Reorder the two sections: new file version, but both chunks are carried over.
    note.write_text("# Two\n\nBob lives in Oslo.\n\n# One\n\nAlice works at Acme.\n")
    reordered = pipeline.ingest_file(note)
    assert (reordered.files_ingested, reordered.chunks_added, reordered.chunks_reused) == (1, 0, 2)
    assert reordered.claims_retracted == 0
    assert embedder.calls == 0
    assert step.texts == []
    assert statuses(store, step) == {"Acme": ClaimStatus.ACTIVE, "Oslo": ClaimStatus.ACTIVE}

    # Drop the second section: carry the remaining section, retract the dropped claim.
    note.write_text("# One\n\nAlice works at Acme.\n")
    trimmed = pipeline.ingest_file(note)
    assert (trimmed.chunks_added, trimmed.chunks_reused, trimmed.claims_retracted) == (0, 1, 1)
    assert embedder.calls == 0
    assert step.texts == []
    assert statuses(store, step) == {"Acme": ClaimStatus.ACTIVE, "Oslo": ClaimStatus.RETRACTED}

    # Empty the file completely: 0 chunks, retract remaining claim.
    note.write_text("")
    emptied = pipeline.ingest_file(note)
    assert (emptied.files_ingested, emptied.chunks_added, emptied.claims_retracted) == (1, 0, 1)
    assert embedder.calls == 0
    assert step.texts == []
    assert statuses(store, step) == {"Acme": ClaimStatus.RETRACTED, "Oslo": ClaimStatus.RETRACTED}


def test_duplicate_chunks_carry_one_to_one_and_only_process_extra(
    pipeline, store, embedder, step, tmp_path
):
    path = tmp_path / "dup.md"
    section = "# Same\n\nAlice works at Acme.\n"
    path.write_text(section + "\n" + section)
    pipeline.ingest_file(path)
    embedder.calls = 0
    embedder.texts.clear()
    step.texts.clear()

    path.write_text(section + "\n" + section + "\n" + section)
    report = pipeline.ingest_file(path)

    assert (report.chunks_added, report.chunks_reused) == (1, 2)
    assert embedder.calls == 1
    assert len(embedder.texts) == len(step.texts) == 1


def test_delete_closes_chunks_preserves_history_logs_and_allows_reingest(
    pipeline, store, embedder, step, note
):
    pipeline.ingest_file(note)
    v1 = store.get_current_document(str(note))
    v1_chunks = store.get_chunks(v1.doc_id)

    report = pipeline.delete_file(note)

    assert (report.files_deleted, report.claims_retracted) == (1, 2)
    assert all(chunk.tx_to is not None for chunk in store.get_chunks(v1.doc_id))
    assert store.search_chunks(v1_chunks[0].embedding, 5, include_history=False) == []

    for claim in store.list_claims(step.subject_id):
        assert store.get_provenance(claim.claim_id, live_only=True) == []
        historical = store.get_provenance(claim.claim_id, live_only=False)
        assert len(historical) == 1 and historical[0].live is False
        versions = store.claim_history(claim.claim_id)
        assert versions[-1].status is ClaimStatus.RETRACTED
        assert versions[-1].cause == f"deleted:{v1.doc_id}"
        assert versions[0].tx_to == versions[1].tx_from

    log = store.list_ingest_log(str(note))[0]
    assert (log.event, log.status) == ("delete", "ok")

    # Re-ingesting a file at the same path later opens a new version.
    embedder.calls = 0
    embedder.texts.clear()
    step.texts.clear()
    reingested = pipeline.ingest_file(note)
    assert (reingested.files_ingested, reingested.chunks_added, reingested.chunks_reused) == (
        1,
        2,
        0,
    )
    assert len(store.document_history(str(note))) == 2
    assert embedder.calls == 1 and len(step.texts) == 2


def test_failing_files_of_multiple_kinds_are_logged_and_do_not_stop_others(
    store, clock, step, tmp_path
):
    class FlakyEmbedder(CountingEmbedder):
        def embed(self, texts):
            if any("BOOM" in text for text in texts):
                raise RuntimeError("embedder crashed")
            return super().embed(texts)

    pipeline = IngestPipeline(
        store,
        FlakyEmbedder(),
        settings=IngestSettings(max_file_bytes=64),
        clock=clock,
        extract=step,
    )
    unsupported = tmp_path / "photo.png"
    unsupported.write_bytes(b"\x89PNG\r\n")
    oversized = tmp_path / "big.md"
    oversized.write_text("a" * 100)
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf")
    boom = tmp_path / "boom.md"
    boom.write_text("# Fail\n\nBOOM.\n")
    good = tmp_path / "good.md"
    good.write_text("# Good\n\nAlice works at Acme.\n")

    report = pipeline.ingest_files([unsupported, oversized, bad_pdf, boom, good])

    assert (report.files_ingested, report.files_skipped, len(report.errors)) == (1, 3, 4)
    for bad in (unsupported, oversized, bad_pdf, boom):
        assert store.document_history(str(bad)) == []
        entries = store.list_ingest_log(str(bad))
        assert len(entries) == 1 and entries[0].status == "error"
    assert store.get_current_document(str(good)) is not None
    assert statuses(store, step) == {"Acme": ClaimStatus.ACTIVE}


def test_partial_chunk_extraction_failure_only_retries_failed_chunk(
    store, embedder, clock, step, note
):
    fail_acme = True

    def partial(document, chunk):
        if fail_acme and "Acme" in chunk.text:
            raise RuntimeError("transient error")
        return step(document, chunk)

    pipeline = IngestPipeline(store, embedder, clock=clock, extract=partial)
    first = pipeline.ingest_file(note)

    assert (first.files_ingested, first.claims_added, len(first.errors)) == (1, 1, 1)
    assert statuses(store, step) == {"Oslo": ClaimStatus.ACTIVE}

    fail_acme = False
    embedder.calls = 0
    step.texts.clear()
    retry = pipeline.ingest_file(note)

    assert (retry.files_unchanged, retry.claims_added, retry.errors) == (1, 1, [])
    assert embedder.calls == 0
    assert step.texts == ["# One\n\nAlice works at Acme."]
    assert statuses(store, step) == {"Acme": ClaimStatus.ACTIVE, "Oslo": ClaimStatus.ACTIVE}


def test_source_selection_reuses_matching_root_and_preserves_explicit_source_id(
    pipeline, store, tmp_path
):
    nested_dir = tmp_path / "notes" / "sub"
    nested_dir.mkdir(parents=True)
    root_source = Source(root_path=str(tmp_path / "notes"), kind=SourceKind.MARKDOWN, added_at=NOW)
    store.add_source(root_source)

    md_file = nested_dir / "a.md"
    md_file.write_text("# A\n\nHello.\n")
    py_file = nested_dir / "b.py"
    py_file.write_text("def f():\n    return 1\n")
    explicit_file = nested_dir / "c.md"
    explicit_file.write_text("# C\n\nFirst.\n")

    pipeline.ingest_file(md_file)
    pipeline.ingest_file(py_file)
    pipeline.ingest_file(explicit_file, source_id="src_custom")

    assert store.get_current_document(str(md_file)).source_id == root_source.source_id
    py_doc = store.get_current_document(str(py_file))
    assert py_doc.source_id != root_source.source_id
    assert store.get_source(py_doc.source_id).kind is SourceKind.CODE
    assert store.get_current_document(str(explicit_file)).source_id == "src_custom"

    # Editing without passing source_id preserves the previous version's source_id.
    explicit_file.write_text("# C\n\nSecond.\n")
    pipeline.ingest_file(explicit_file)
    assert store.get_current_document(str(explicit_file)).source_id == "src_custom"


def test_delete_failure_rolls_back_transaction_and_logs_error(pipeline, store, note, monkeypatch):
    pipeline.ingest_file(note)
    doc = store.get_current_document(str(note))

    def broken_revise(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(store, "revise_claim", broken_revise)
    report = pipeline.delete_file(note)

    assert report.files_deleted == 0
    assert len(report.errors) == 1
    assert "disk full" in report.errors[0].message
    assert store.get_current_document(str(note)) == doc
    log = store.list_ingest_log(str(note))[0]
    assert (log.event, log.status) == ("delete", "error")
