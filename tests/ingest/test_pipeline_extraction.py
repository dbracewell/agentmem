from agentmem.config import ResolverSettings
from agentmem.extract.extractor import ClaimExtractor
from agentmem.extract.predicates import PredicateRegistry
from agentmem.extract.resolver import EntityResolver
from agentmem.ingest.pipeline import ClaimExtractionStep, IngestPipeline
from agentmem.llm.fake import ScriptedLLM
from agentmem.models import ClaimStatus
from agentmem.store.duckdb_store import DuckDBStore

TEXT = "Alice lives in Paris."


def _reply():
    return {
        "claims": [
            {
                "subject": "Alice",
                "subject_type": "person",
                "predicate": "lives in",
                "object": "Paris",
                "confidence": 0.8,
                "quote": TEXT,
                "temporal_anchor": "March 2023",
            }
        ]
    }


def test_same_claim_in_two_files_gets_one_claim_and_two_provenance(
    tmp_path, fixed_clock, hashing_embedder
):
    store = DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id="h", embed_dim=hashing_embedder.dim
    )
    llm = ScriptedLLM(_reply(), _reply())
    step = ClaimExtractionStep(
        store,
        ClaimExtractor(llm),
        EntityResolver(store, hashing_embedder, ResolverSettings(), clock=fixed_clock),
        PredicateRegistry.load(),
        clock=fixed_clock,
    )
    pipeline = IngestPipeline(store, hashing_embedder, clock=fixed_clock, extract=step)
    for name in ("a.md", "b.md"):
        (tmp_path / name).write_text(TEXT)
    report = pipeline.ingest_files([tmp_path / "a.md", tmp_path / "b.md"])

    assert report.claims_added == 1
    (document,) = [d for d in store.list_current_documents() if d.path.endswith("a.md")]
    (chunk,) = store.get_chunks(document.doc_id)
    (record,) = store.get_chunk_provenance(chunk.chunk_id)
    claim = store.get_claim(record.claim_id)
    assert claim is not None
    assert claim.predicate == "lives_in"
    assert claim.valid_from.year == 2023
    assert len(store.get_provenance(claim.claim_id)) == 2
    store.close()


def test_partial_rejection_keeps_valid_claims_and_logs_rejected(
    tmp_path, fixed_clock, hashing_embedder
):
    store = DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id="h", embed_dim=hashing_embedder.dim
    )
    mixed = {
        "claims": [
            {
                "subject": "Alice",
                "subject_type": "person",
                "predicate": "lives_in",
                "object": "Paris",
                "confidence": 0.9,
                "quote": TEXT,
            },
            {
                "subject": "Alice",
                "subject_type": "person",
                "predicate": "likes",
                "object": "---",
                "object_type": "thing",
                "confidence": 0.9,
                "quote": TEXT,
            },
            {
                "subject": "Bob",
                "subject_type": "person",
                "predicate": "lives_in",
                "object": "Rome",
                "confidence": 0.9,
                "quote": "not in chunk",
            },
        ]
    }
    llm = ScriptedLLM(mixed, mixed, mixed)
    step = ClaimExtractionStep(
        store,
        ClaimExtractor(llm),
        EntityResolver(store, hashing_embedder, ResolverSettings(), clock=fixed_clock),
        PredicateRegistry.load(),
        clock=fixed_clock,
    )
    pipeline = IngestPipeline(store, hashing_embedder, clock=fixed_clock, extract=step)
    note = tmp_path / "mixed.md"
    note.write_text(TEXT)

    report = pipeline.ingest_file(note)

    assert report.claims_added == 1
    assert report.claims_rejected == 2
    rejected = [row for row in store.list_ingest_log(str(note)) if row.status == "rejected"]
    assert len(rejected) == 2
    assert store.graph_stats().active_claims == 1
    store.close()


def test_edited_chunk_restating_claim_adds_provenance_without_retracting(
    tmp_path, fixed_clock, hashing_embedder
):
    store = DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id="h", embed_dim=hashing_embedder.dim
    )
    updated_text = "Alice still lives in Paris."
    llm = ScriptedLLM(
        _reply(),
        {
            "claims": [
                {
                    "subject": "Alice",
                    "subject_type": "person",
                    "predicate": "lives_in",
                    "object": "Paris",
                    "confidence": 0.85,
                    "quote": updated_text,
                }
            ]
        },
    )
    step = ClaimExtractionStep(
        store,
        ClaimExtractor(llm),
        EntityResolver(store, hashing_embedder, ResolverSettings(), clock=fixed_clock),
        PredicateRegistry.load(),
        clock=fixed_clock,
    )
    pipeline = IngestPipeline(store, hashing_embedder, clock=fixed_clock, extract=step)
    note = tmp_path / "note.md"
    note.write_text(TEXT)
    first = pipeline.ingest_file(note)
    assert first.claims_added == 1

    note.write_text(updated_text)
    second = pipeline.ingest_file(note)

    assert second.claims_added == 0
    assert second.claims_retracted == 0
    (alice,) = store.find_entities("Alice", type="person")
    (stored,) = store.list_claims(alice.entity_id)
    assert stored.status is ClaimStatus.ACTIVE
    all_prov = store.get_provenance(stored.claim_id, live_only=False)
    live_prov = store.get_provenance(stored.claim_id, live_only=True)
    assert len(all_prov) == 2
    assert len(live_prov) == 1
    assert live_prov[0].quote == updated_text
    store.close()
