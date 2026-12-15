from agentmem.config import ResolverSettings
from agentmem.extract.extractor import ClaimExtractor
from agentmem.extract.predicates import PredicateRegistry
from agentmem.extract.resolver import EntityResolver
from agentmem.ingest.pipeline import ClaimExtractionStep, IngestPipeline
from agentmem.llm.fake import ScriptedLLM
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
