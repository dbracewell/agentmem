import pytest

from agentmem.clock import SystemClock
from agentmem.embed.hashing import HashingEmbedder
from agentmem.store import base
from agentmem.store.duckdb_store import DuckDBStore


def test_error_hierarchy():
    assert issubclass(base.EmbeddingMismatchError, base.StoreError)
    assert issubclass(base.StoreError, RuntimeError)


def test_claim_key_is_a_named_tuple():
    key = base.ClaimKey("e1", "works_at")
    assert (key.subject_id, key.predicate) == ("e1", "works_at")


def test_duckdb_store_satisfies_the_store_protocol_and_opens_empty():
    embedder = HashingEmbedder(8)
    with DuckDBStore(
        ":memory:", clock=SystemClock(), embed_model_id=embedder.model_id, embed_dim=8
    ) as store:
        stats = store.graph_stats()
        assert (stats.documents, stats.chunks, stats.entities, stats.claims) == (0, 0, 0, 0)
        assert store.get_meta("schema_version") is not None
        assert store.get_meta("missing-key") is None


def test_embedding_mismatch_is_reported(tmp_path):
    path = tmp_path / "m.duckdb"
    with DuckDBStore(path, clock=SystemClock(), embed_model_id="a", embed_dim=8):
        pass
    with pytest.raises(base.EmbeddingMismatchError):
        DuckDBStore(path, clock=SystemClock(), embed_model_id="b", embed_dim=8)
    with pytest.raises(base.EmbeddingMismatchError):
        DuckDBStore(path, clock=SystemClock(), embed_model_id="a", embed_dim=16)
