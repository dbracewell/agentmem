from datetime import UTC, datetime, timedelta

import pytest

from agentmem.clock import FixedClock
from agentmem.embed.hashing import HashingEmbedder
from agentmem.ingest.pipeline import IngestPipeline
from agentmem.models import (
    Claim,
    ClaimStatus,
    Entity,
    IngestError,
    IngestReport,
    Provenance,
)
from agentmem.store.duckdb_store import DuckDBStore

NOW = datetime(2026, 1, 1, tzinfo=UTC)
NOTE = "# One\n\nAlice works at Acme.\n\n# Two\n\nBob lives in Oslo.\n"


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__(dim=16)
        self.texts: list[str] = []

    def embed(self, texts):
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
