"""Every engine-using command opens the engine through ``_open_engine`` with a synthesis client."""

import pytest

from agentmem import cli
from agentmem.cli import main
from agentmem.engine import MemoryEngine
from agentmem.llm import routing
from agentmem.llm.fake import ScriptedLLM

BASE = 'db_path = ":memory:"\n[embedding]\nprovider = "hashing"\n'
MODEL = '[models.extraction]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "m"\n'


def _config(tmp_path, *, model):
    path = tmp_path / "c.toml"
    path.write_text(BASE + (MODEL if model else ""))
    return str(path)


@pytest.fixture
def opened(monkeypatch):
    calls = []
    real = MemoryEngine.open.__func__  # type: ignore[attr-defined]

    def spy(cls, settings, **kwargs):
        calls.append(kwargs)
        return real(cls, settings, **kwargs)

    monkeypatch.setattr(MemoryEngine, "open", classmethod(spy))
    monkeypatch.setattr(routing, "OpenAICompatibleClient", lambda model, **_: ScriptedLLM())
    return calls


@pytest.mark.parametrize(
    "command", [["garden", "--once"], ["query", "hello"], ["timeline", "nobody"]]
)
def test_commands_pass_router_and_synthesis_client(command, tmp_path, opened):
    main(["--config", _config(tmp_path, model=True), *command])
    assert len(opened) == 1
    assert opened[0]["router"] is not None
    assert opened[0]["synthesis_llm"] is not None


@pytest.mark.parametrize(
    "command", [["garden", "--once"], ["query", "hello"], ["timeline", "nobody"]]
)
def test_commands_without_a_model_pass_no_router(command, tmp_path, opened):
    main(["--config", _config(tmp_path, model=False), *command])
    assert opened[0]["router"] is None
    assert opened[0]["synthesis_llm"] is None


def test_serve_opens_engine_through_the_helper(tmp_path, monkeypatch):
    seen = []

    def fake(settings):
        seen.append(settings)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_open_engine", fake)
    with pytest.raises(KeyboardInterrupt):
        main(["--config", _config(tmp_path, model=False), "serve"])
    assert len(seen) == 1
