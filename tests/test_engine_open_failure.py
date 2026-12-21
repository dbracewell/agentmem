"""A failing run manifest write releases both the router and the store (S-074)."""

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.store.duckdb_store import DuckDBStore


class ClosableLLM(ScriptedLLM):
    def __init__(self, closed: list[str]) -> None:
        super().__init__(model_id="closable")
        self._closed = closed

    def close(self) -> None:
        self._closed.append("router")


def test_manifest_failure_closes_router_and_store(fixed_clock, hashing_embedder, monkeypatch):
    closed: list[str] = []
    real_close = DuckDBStore.close

    def failing_manifest(self, manifest):
        raise RuntimeError("manifest write failed")

    def recording_close(self):
        closed.append("store")
        real_close(self)

    monkeypatch.setattr(DuckDBStore, "insert_run_manifest", failing_manifest)
    monkeypatch.setattr(DuckDBStore, "close", recording_close)
    router = ModelRouter(small={task: ClosableLLM(closed) for task in TaskClass})

    with pytest.raises(RuntimeError, match="manifest write failed"):
        MemoryEngine.open(
            Settings(db_path=":memory:"),
            clock=fixed_clock,
            embedder=hashing_embedder,
            router=router,
        )

    assert sorted(set(closed)) == ["router", "store"]
