"""A failing router close during open() cleanup is logged sanitized (S-024)."""

import logging

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.store.duckdb_store import DuckDBStore


class SecretLLM(ScriptedLLM):
    def close(self) -> None:
        raise RuntimeError("secret-key")


def test_router_close_failure_logs_class_only(fixed_clock, hashing_embedder, monkeypatch, caplog):
    def failing_manifest(self, manifest):
        raise ValueError("manifest write failed")

    monkeypatch.setattr(DuckDBStore, "insert_run_manifest", failing_manifest)
    router = ModelRouter(small={task: SecretLLM(model_id="s") for task in TaskClass})
    with caplog.at_level(logging.ERROR, logger="agentmem.engine"):
        with pytest.raises(ValueError, match="manifest write failed"):
            MemoryEngine.open(
                Settings(db_path=":memory:"),
                clock=fixed_clock,
                embedder=hashing_embedder,
                router=router,
                own_router=True,
            )
    assert "closing the model router failed: RuntimeError" in caplog.text
    assert "secret-key" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
