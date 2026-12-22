"""Who closes what: the engine closes only the router it owns (ADR-0011)."""

import pytest

from agentmem.config import Settings
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass


class ClosableLLM(ScriptedLLM):
    def __init__(self) -> None:
        super().__init__(model_id="closable")
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def llm():
    return ClosableLLM()


@pytest.fixture
def router(llm):
    return ModelRouter(small={task: llm for task in TaskClass})


def open_engine(router, embedder, **kwargs):
    return MemoryEngine.open(
        Settings(db_path=":memory:"), embedder=embedder, router=router, **kwargs
    )


def test_an_injected_router_stays_open(router, llm, hashing_embedder):
    open_engine(router, hashing_embedder).close()
    assert llm.closed == 0


def test_an_owned_router_is_closed(router, llm, hashing_embedder):
    open_engine(router, hashing_embedder, own_router=True).close()
    assert llm.closed == 1


def test_a_failed_open_closes_only_an_owned_router(router, llm, hashing_embedder, monkeypatch):
    from agentmem.store.duckdb_store import DuckDBStore

    def boom(self, manifest):
        raise RuntimeError("manifest")

    monkeypatch.setattr(DuckDBStore, "insert_run_manifest", boom)
    with pytest.raises(RuntimeError):
        open_engine(router, hashing_embedder)
    assert llm.closed == 0
    with pytest.raises(RuntimeError):
        open_engine(router, hashing_embedder, own_router=True)
    assert llm.closed == 1
