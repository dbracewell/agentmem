"""Additional S-004 tests for ExtractionFailed in ClaimExtractionStep, pipeline and engine."""

import json

import pytest

from agentmem.config import ResolverSettings, Settings
from agentmem.engine import MemoryEngine
from agentmem.extract.extractor import ClaimExtractor
from agentmem.extract.predicates import PredicateRegistry
from agentmem.extract.resolver import EntityResolver
from agentmem.ingest.pipeline import (
    _PENDING_KEY,
    ClaimExtractionStep,
    ExtractionFailed,
    IngestPipeline,
)
from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import Chunk, Document
from agentmem.store.duckdb_store import DuckDBStore

TEXT = "Alice lives in Paris."


def _paris_reply() -> dict:
    return {
        "claims": [
            {
                "subject": "Alice",
                "subject_type": "person",
                "predicate": "lives_in",
                "object": "Paris",
                "object_type": "place",
                "confidence": 0.9,
                "quote": TEXT,
            }
        ]
    }


def _make_step(store: DuckDBStore, llm: ScriptedLLM, embedder, clock) -> ClaimExtractionStep:
    return ClaimExtractionStep(
        store,
        ClaimExtractor(llm),
        EntityResolver(store, embedder, ResolverSettings(), clock=clock),
        PredicateRegistry.load(),
        clock=clock,
    )


def test_claim_extraction_step_raises_extraction_failed_on_llm_error(
    tmp_path, fixed_clock, hashing_embedder
):
    assert issubclass(ExtractionFailed, RuntimeError)
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id="h", embed_dim=hashing_embedder.dim
    ) as store:
        llm = ScriptedLLM(LLMError("server unavailable"))
        step = _make_step(store, llm, hashing_embedder, fixed_clock)
        pipeline = IngestPipeline(store, hashing_embedder, clock=fixed_clock, extract=step)
        note = tmp_path / "note.md"
        note.write_text(TEXT)
        doc_report = pipeline.ingest_file(note)
        assert len(doc_report.errors) == 1
        assert "ExtractionFailed" in doc_report.errors[0].message
        document = store.get_current_document(str(note))
        assert document is not None
        (chunk,) = store.get_chunks(document.doc_id)

        llm.queue(LLMError("still down"))
        with pytest.raises(ExtractionFailed, match="still down"):
            step(document, chunk)


def test_claim_extraction_step_raises_extraction_failed_on_invalid_output(
    fixed_clock, hashing_embedder
):
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id="h", embed_dim=hashing_embedder.dim
    ) as store:
        llm = ScriptedLLM("not json", "still not json", "nope")
        step = _make_step(store, llm, hashing_embedder, fixed_clock)
        doc = Document(
            source_id="src-1",
            path="/tmp/a.md",
            content_hash="h",
            mtime=fixed_clock.now(),
            tx_from=fixed_clock.now(),
        )
        chunk = Chunk(ord=0, text=TEXT, text_hash="t", start_offset=0, end_offset=len(TEXT))
        with pytest.raises(ExtractionFailed, match="invalid model output"):
            step(doc, chunk)


def test_pipeline_keeps_chunk_pending_on_extraction_failed_and_retries(
    tmp_path, fixed_clock, hashing_embedder
):
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id="h", embed_dim=hashing_embedder.dim
    ) as store:
        llm = ScriptedLLM(LLMError("model down"))
        step = _make_step(store, llm, hashing_embedder, fixed_clock)
        pipeline = IngestPipeline(store, hashing_embedder, clock=fixed_clock, extract=step)
        note = tmp_path / "note.md"
        note.write_text(TEXT)

        first = pipeline.ingest_file(note)
        assert first.files_ingested == 1
        assert first.claims_added == 0
        assert len(first.errors) == 1
        assert "ExtractionFailed" in first.errors[0].message

        document = store.get_current_document(str(note))
        assert document is not None
        (chunk,) = store.get_chunks(document.doc_id)
        pending = json.loads(store.get_meta(_PENDING_KEY + str(note)) or "[]")
        assert pending == [chunk.chunk_id]

        llm.queue(_paris_reply())
        second = pipeline.ingest_file(note)
        assert second.files_unchanged == 1
        assert second.claims_added == 1
        assert second.errors == []
        pending_after = json.loads(store.get_meta(_PENDING_KEY + str(note)) or "[]")
        assert pending_after == []


def test_add_observation_raises_extraction_failed_on_model_error(fixed_clock, hashing_embedder):
    llm = ScriptedLLM(LLMError("model down"), model_id="scripted-x")
    router = ModelRouter(small={task: llm for task in TaskClass})
    settings = Settings(db_path=":memory:", max_observation_chars=100)
    with MemoryEngine.open(
        settings, clock=fixed_clock, embedder=hashing_embedder, router=router
    ) as engine:
        with pytest.raises(ExtractionFailed, match="model down"):
            engine.add_observation(TEXT)
        assert engine.stats().claims == 0
