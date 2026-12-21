"""Additional S-001 verification tests for router, embedder, judge and CLI resource closing."""

import numpy as np
import pytest

from agentmem import cli
from agentmem import engine as engine_mod
from agentmem.cli import main
from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.engine import MemoryEngine
from agentmem.eval import harness
from agentmem.eval.baselines.agentmem_adapter import AgentMemSystem
from agentmem.eval.judge import LLMJudge
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm import routing
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import QueryType
from agentmem.store.duckdb_store import DuckDBStore

MODEL_CFG = (
    'db_path = ":memory:"\n'
    '[embedding]\nprovider = "hashing"\ndim = 64\n'
    '[models.extraction]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "m"\n'
)


class ClosableLLM(ScriptedLLM):
    def __init__(self, *, fail_close: bool = False) -> None:
        super().__init__(model_id="closable")
        self.closed = 0
        self._fail_close = fail_close

    def close(self) -> None:
        self.closed += 1
        if self._fail_close:
            raise OSError("router close failed")


class ClosableEmbedder:
    def __init__(self, dim: int = 64) -> None:
        self._inner = HashingEmbedder(dim)
        self.model_id = self._inner.model_id
        self.dim = self._inner.dim
        self.closed = 0

    def embed(self, texts):
        return np.asarray(self._inner.embed(texts), dtype=np.float32)

    def close(self) -> None:
        self.closed += 1


class ClosableJudge:
    model_id = "closable-judge"

    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1

    def judge(self, question, gold_answer, prediction):
        return Verdict.CORRECT


class ClosableSystem:
    def __init__(self, *, fail_close: bool = False) -> None:
        self.closed = 0
        self._fail_close = fail_close

    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        pass

    def answer(self, question: str, as_of=None) -> str:
        return "Paris"

    def close(self) -> None:
        self.closed += 1
        if self._fail_close:
            raise RuntimeError("system close failed")


class NoCloseSystem:
    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        pass

    def answer(self, question: str, as_of=None) -> str:
        return "Paris"


def _router(llm: ScriptedLLM) -> ModelRouter:
    return ModelRouter(small={task: llm for task in TaskClass})


def _settings() -> Settings:
    return Settings(db_path=":memory:", embedding={"provider": "hashing", "dim": 64})


def _eval_config(tmp_path) -> str:
    cfg = tmp_path / "cfg.toml"
    cfg.write_text('[embedding]\nprovider = "hashing"\ndim = 64\n')
    return str(cfg)


def _items() -> list[BenchItem]:
    from datetime import UTC, datetime

    return [
        BenchItem(
            item_id="i1",
            inputs=(BenchInput(text="Alice lives in Paris.", at=datetime(2024, 1, 1, tzinfo=UTC)),),
            question="Where does Alice live?",
            gold_answer="Paris",
            query_type=QueryType.FACTUAL,
        )
    ]


def test_injected_embedder_stays_open_on_close_and_failed_open(monkeypatch):
    embedder = ClosableEmbedder()
    engine = MemoryEngine.open(_settings(), embedder=embedder)
    engine.close()
    assert embedder.closed == 0

    def boom(self, manifest):
        raise RuntimeError("manifest")

    monkeypatch.setattr(DuckDBStore, "insert_run_manifest", boom)
    with pytest.raises(RuntimeError, match="manifest"):
        MemoryEngine.open(_settings(), embedder=embedder)
    assert embedder.closed == 0


def test_lazy_embedder_is_closed_once_only_when_loaded(monkeypatch):
    created: list[ClosableEmbedder] = []

    def fake_create(settings):
        embedder = ClosableEmbedder()
        created.append(embedder)
        return embedder

    monkeypatch.setattr(engine_mod, "create_embedder", fake_create)

    # Never loaded: close() does not trigger loading.
    unloaded = MemoryEngine.open(_settings())
    unloaded.close()
    assert created == []

    # Loaded: close() closes the created embedder once even if called twice.
    loaded = MemoryEngine.open(_settings())
    loaded._embedder.embed(["hello"])
    assert len(created) == 1
    loaded.close()
    loaded.close()
    assert created[0].closed == 1


def test_owned_router_close_failure_still_closes_lazy_embedder_and_store(monkeypatch):
    embedder = ClosableEmbedder()
    store_closed = False
    real_store_close = DuckDBStore.close

    def recording_store_close(self):
        nonlocal store_closed
        store_closed = True
        real_store_close(self)

    monkeypatch.setattr(engine_mod, "create_embedder", lambda settings: embedder)
    monkeypatch.setattr(DuckDBStore, "close", recording_store_close)

    llm = ClosableLLM(fail_close=True)
    engine = MemoryEngine.open(_settings(), router=_router(llm), own_router=True)
    engine._embedder.embed(["hello"])
    with pytest.raises(OSError, match="router close failed"):
        engine.close()

    assert llm.closed == 1
    assert embedder.closed == 1
    assert store_closed


def test_adapter_close_closes_router_once_even_when_engine_close_raises(
    hashing_embedder, monkeypatch
):
    llm = ClosableLLM()
    system = AgentMemSystem(_settings(), hashing_embedder, _router(llm))
    engine = system._open()

    def boom():
        raise RuntimeError("engine close failed")

    monkeypatch.setattr(engine, "close", boom)
    with pytest.raises(RuntimeError, match="engine close failed"):
        system.close()
    assert llm.closed == 1

    # Second close does not close the router again.
    system.close()
    assert llm.closed == 1


def test_llm_judge_close_closes_client_if_closable():
    closable = ClosableLLM()
    LLMJudge(closable).close()
    assert closable.closed == 1

    # ScriptedLLM has no close(): must be a no-op.
    LLMJudge(ScriptedLLM()).close()


def _eval_args(tmp_path, system: str = "agentmem") -> list[str]:
    return [
        "eval",
        "fake",
        "--system",
        system,
        "--config",
        _eval_config(tmp_path),
        "--out",
        str(tmp_path / "out"),
    ]


def test_eval_closes_system_and_judge_once_on_success(monkeypatch, tmp_path):
    system = ClosableSystem()
    judge = ClosableJudge()
    monkeypatch.setitem(harness.BENCHMARKS, "fake", lambda path, limit: iter(_items()))
    monkeypatch.setattr(harness, "create_system", lambda settings: system)
    monkeypatch.setattr(harness, "create_judge", lambda settings: judge)

    code = main(_eval_args(tmp_path))
    assert code == 0
    assert system.closed == 1
    assert judge.closed == 1


def test_eval_closes_system_when_create_judge_raises(monkeypatch, tmp_path):
    system = ClosableSystem()
    monkeypatch.setitem(harness.BENCHMARKS, "fake", lambda path, limit: iter([]))
    monkeypatch.setattr(harness, "create_system", lambda settings: system)

    def boom(settings):
        raise RuntimeError("judge init failed")

    monkeypatch.setattr(harness, "create_judge", boom)
    code = main(_eval_args(tmp_path))
    assert code == 1
    assert system.closed == 1


def test_eval_handles_system_without_close_and_still_closes_judge(monkeypatch, tmp_path):
    judge = ClosableJudge()
    monkeypatch.setitem(harness.BENCHMARKS, "fake", lambda path, limit: iter(_items()))
    monkeypatch.setattr(harness, "create_system", lambda settings: NoCloseSystem())
    monkeypatch.setattr(harness, "create_judge", lambda settings: judge)

    code = main(_eval_args(tmp_path, system="vector_rag"))
    assert code == 0
    assert judge.closed == 1


def test_eval_closes_judge_even_when_system_close_raises(monkeypatch, tmp_path):
    system = ClosableSystem(fail_close=True)
    judge = ClosableJudge()
    monkeypatch.setitem(harness.BENCHMARKS, "fake", lambda path, limit: iter(_items()))
    monkeypatch.setattr(harness, "create_system", lambda settings: system)
    monkeypatch.setattr(harness, "create_judge", lambda settings: judge)

    code = main(_eval_args(tmp_path))
    assert code == 0
    assert system.closed == 1
    assert judge.closed == 1


@pytest.mark.parametrize(
    "command", [["garden", "--once"], ["query", "hello"], ["timeline", "nobody"]]
)
def test_cli_commands_pass_own_router_and_close_router_once(command, tmp_path, monkeypatch):
    cfg = tmp_path / "c.toml"
    cfg.write_text(MODEL_CFG)
    clients: list[ClosableLLM] = []
    seen_own_router: list[bool | None] = []
    real_open = MemoryEngine.open.__func__  # type: ignore[attr-defined]

    def spy_open(cls, settings, **kwargs):
        seen_own_router.append(kwargs.get("own_router"))
        return real_open(cls, settings, **kwargs)

    def make_client(model, **_):
        client = ClosableLLM()
        clients.append(client)
        return client

    monkeypatch.setattr(MemoryEngine, "open", classmethod(spy_open))
    monkeypatch.setattr(routing, "OpenAICompatibleClient", make_client)

    main(["--config", str(cfg), *command])

    assert seen_own_router == [True]
    assert clients
    assert all(client.closed == 1 for client in clients)


def test_open_engine_closes_router_when_store_open_fails(monkeypatch):
    llm = ClosableLLM()
    monkeypatch.setattr(cli, "build_router", lambda settings: _router(llm))

    def boom(*args, **kwargs):
        raise RuntimeError("db open failed")

    monkeypatch.setattr(engine_mod, "DuckDBStore", boom)

    with pytest.raises(RuntimeError, match="db open failed"):
        cli._open_engine(_settings())
    assert llm.closed == 1
