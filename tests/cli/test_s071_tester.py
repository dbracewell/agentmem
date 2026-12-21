"""Tester verification for S-071: router and synthesis client wiring across CLI commands."""

from datetime import UTC, datetime

import pytest

from agentmem.cli import main
from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.engine import MemoryEngine
from agentmem.gardener.scheduler import Gardener
from agentmem.llm import routing
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass

TEXT = "Alice lives in Paris."
BASE = '[embedding]\nprovider = "hashing"\n'


def _seeded_config(tmp_path, extra_toml=""):
    db = tmp_path / "m.duckdb"
    path = tmp_path / "c.toml"
    path.write_text(f'db_path = "{db}"\n{BASE}{extra_toml}')
    llm = ScriptedLLM(model_id="seed")
    llm.queue(
        {
            "claims": [
                {
                    "subject": "Alice",
                    "subject_type": "person",
                    "predicate": "lives_in",
                    "object": "Paris",
                    "object_type": "place",
                    "temporal_anchor": None,
                    "confidence": 0.9,
                    "quote": TEXT,
                }
            ]
        }
    )
    router = ModelRouter(small={task: llm for task in TaskClass})
    with MemoryEngine.open(
        Settings(db_path=str(db), embedding={"provider": "hashing"}),
        embedder=HashingEmbedder(),
        router=router,
    ) as engine:
        engine.add_observation(TEXT, observed_at=datetime(2024, 1, 1, tzinfo=UTC))
        [claim] = engine.current_state("Alice")
        claim_id = claim.claim_id
    return str(path), claim_id


def _fake_clients(monkeypatch, mapping):
    """Map model name -> ScriptedLLM when routing builds OpenAI-compatible clients."""
    built = []

    def factory(model, **_):
        built.append(model.model)
        return mapping[model.model]

    monkeypatch.setattr(routing, "OpenAICompatibleClient", factory)
    return built


def test_query_with_configured_model_returns_cited_answer(tmp_path, monkeypatch, capsys):
    synth = ScriptedLLM(model_id="synth-m")
    other = ScriptedLLM(model_id="other-m")
    config, claim_id = _seeded_config(
        tmp_path,
        '[models.extraction]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "ext"\n'
        '[models.gardener]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "gard"\n'
        '[models.synthesis]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "synth"\n',
    )
    synth.queue({"answer": "Alice lives in Paris.", "claim_ids": [claim_id, "bogus"]})
    _fake_clients(monkeypatch, {"ext": other, "gard": other, "synth": synth})

    assert main(["--config", config, "query", "Where does Alice live?"]) == 0
    out = capsys.readouterr().out
    assert "answer: Alice lives in Paris." in out
    assert f"cited claims: {claim_id}" in out
    assert "bogus" not in out
    assert len(synth.calls) == 1
    assert other.calls == []


def test_query_tiered_mode_uses_frontier_for_synthesis(tmp_path, monkeypatch, capsys):
    frontier = ScriptedLLM(model_id="big-m")
    other = ScriptedLLM(model_id="small-m")
    config, claim_id = _seeded_config(
        tmp_path,
        '[models.extraction]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "ext"\n'
        '[models.gardener]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "gard"\n'
        '[models.frontier]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "big"\n',
    )
    frontier.queue({"answer": "Paris.", "claim_ids": [claim_id]})
    _fake_clients(monkeypatch, {"ext": other, "gard": other, "big": frontier})

    assert (
        main(["--config", config, "--tiering-mode", "tiered", "query", "Where does Alice live?"])
        == 0
    )
    out = capsys.readouterr().out
    assert "answer: Paris." in out
    assert len(frontier.calls) == 1
    assert other.calls == []


def test_query_without_model_returns_no_answer(tmp_path, monkeypatch, capsys):
    config, _ = _seeded_config(tmp_path)
    monkeypatch.setattr(
        routing,
        "OpenAICompatibleClient",
        lambda model, **_: pytest.fail("no client should be constructed without a model"),
    )

    assert main(["--config", config, "query", "Where does Alice live?"]) == 0
    out = capsys.readouterr().out
    assert "answer:" not in out
    assert "Alice lives_in Paris" in out


def test_garden_communities_job_gets_gardener_router_client(tmp_path, monkeypatch, capsys):
    gard = ScriptedLLM(model_id="gard-m")
    other = ScriptedLLM(model_id="other-m")
    config, _ = _seeded_config(
        tmp_path,
        '[models.extraction]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "ext"\n'
        '[models.gardener]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "gard"\n'
        '[models.synthesis]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "synth"\n',
    )
    gard.queue({"summary": "Alice lives in Paris."})
    _fake_clients(monkeypatch, {"ext": other, "gard": gard, "synth": other})

    assert main(["--config", config, "garden", "--once", "--job", "communities"]) == 0
    out = capsys.readouterr().out
    assert "communities: ok" in out
    assert "skipped=1" not in out
    assert len(gard.calls) == 1
    assert other.calls == []


def test_serve_gardener_gets_router_client_and_embedder(tmp_path, monkeypatch):
    gard = ScriptedLLM(model_id="gard-m")
    other = ScriptedLLM(model_id="other-m")
    config = tmp_path / "c.toml"
    config.write_text(
        f'db_path = ":memory:"\n{BASE}'
        '[models.extraction]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "ext"\n'
        '[models.gardener]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "gard"\n'
        '[models.synthesis]\nbase_url = "http://127.0.0.1:1/v1"\nmodel = "synth"\n'
    )
    _fake_clients(monkeypatch, {"ext": other, "gard": gard, "synth": other})
    seen_contexts = []
    real_start = Gardener.start

    def spy_start(self):
        seen_contexts.append(self._ctx)
        return real_start(self)

    monkeypatch.setattr(Gardener, "start", spy_start)
    monkeypatch.setattr("mcp.server.fastmcp.FastMCP.run", lambda self, transport="stdio": None)

    assert main(["--config", str(config), "serve"]) == 0
    assert len(seen_contexts) == 1
    assert seen_contexts[0].llm is gard
    assert seen_contexts[0].embedder is not None


def test_serve_without_model_starts_gardener_without_llm(tmp_path, monkeypatch):
    config = tmp_path / "c.toml"
    config.write_text(f'db_path = ":memory:"\n{BASE}')
    monkeypatch.setattr(
        routing,
        "OpenAICompatibleClient",
        lambda model, **_: pytest.fail("no client should be constructed without a model"),
    )
    seen_contexts = []
    real_start = Gardener.start

    def spy_start(self):
        seen_contexts.append(self._ctx)
        return real_start(self)

    monkeypatch.setattr(Gardener, "start", spy_start)
    monkeypatch.setattr("mcp.server.fastmcp.FastMCP.run", lambda self, transport="stdio": None)

    assert main(["--config", str(config), "serve"]) == 0
    assert len(seen_contexts) == 1
    assert seen_contexts[0].llm is None
