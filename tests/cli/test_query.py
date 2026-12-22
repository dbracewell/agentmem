from datetime import UTC, datetime

import pytest

from agentmem.cli import main
from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass

TEXT = "Alice lives in Paris."


@pytest.fixture
def config(tmp_path):
    db = tmp_path / "m.duckdb"
    path = tmp_path / "c.toml"
    path.write_text(f'db_path = "{db}"\n[embedding]\nprovider = "hashing"\n')
    llm = ScriptedLLM(model_id="scripted-x")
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
    return str(path)


def test_query_prints_snippets_and_claims(config, capsys):
    assert main(["--config", config, "query", "where does Alice live"]) == 0
    out = capsys.readouterr().out
    assert "snippets:" in out and TEXT in out
    assert "claims:" in out and "Alice lives_in Paris" in out
    assert "query type" not in out


def test_query_debug_prints_query_type(config, capsys):
    assert main(["--config", config, "query", "Alice", "--debug"]) == 0
    assert "query type: hybrid" in capsys.readouterr().out


def test_query_debug_prints_class_and_route(config, capsys):
    assert main(["--config", config, "query", "Where does Alice live?", "--debug"]) == 0
    out = capsys.readouterr().out
    assert "query type: factual" in out and "route: factual" in out


def test_query_debug_shows_the_fallback(config, capsys):
    assert main(["--config", config, "query", "Overview of Alice", "--debug"]) == 0
    out = capsys.readouterr().out
    assert "query type: global" in out and "route: hybrid (fell back from global)" in out


def test_query_debug_prints_route_for_a_temporal_query(config, capsys):
    assert main(["--config", config, "query", "When did Alice live in Paris?", "--debug"]) == 0
    out = capsys.readouterr().out
    assert "query type: temporal" in out and "route: temporal" in out
    assert "claims:" in out and "Alice lives_in Paris" in out


def test_query_as_of_before_the_fact_has_no_claims(config, capsys):
    assert main(["--config", config, "query", "Alice", "--as-of", "2023-01-01"]) == 0
    assert "claims:" not in capsys.readouterr().out


def test_query_known_at_accepts_iso(config, capsys):
    assert main(["--config", config, "query", "Alice", "--known-at", "2000-01-01T00:00:00Z"]) == 0
    assert "claims:" not in capsys.readouterr().out


@pytest.mark.parametrize("flag", ["--as-of", "--known-at"])
def test_invalid_date_exits_2(config, capsys, flag):
    with pytest.raises(SystemExit) as exit_info:
        main(["--config", config, "query", "Alice", flag, "yesterday"])
    assert exit_info.value.code == 2
    assert "ISO 8601" in capsys.readouterr().err


def test_query_without_results_exits_0(config, capsys):
    assert main(["--config", config, "query", "zzzz qqqq"]) == 0


def test_query_prints_the_provenance_of_a_claim(config, capsys):
    assert main(["--config", config, "query", "where does Alice live"]) == 0
    out = capsys.readouterr().out
    assert "source: observation:" in out


def test_query_debug_prints_fallback_fields_without_synthesis(config, capsys):
    assert main(["--config", config, "query", "Alice", "--debug"]) == 0
    out = capsys.readouterr().out
    assert "source_fallback: false" in out
    assert "best_claim_score: none" in out


def test_query_debug_prints_fallback_fields_and_cited_sources_with_synthesis(
    tmp_path, monkeypatch, capsys
):
    from agentmem import cli

    db = tmp_path / "synth.duckdb"
    cfg = tmp_path / "synth.toml"
    cfg.write_text(f'db_path = "{db}"\n[embedding]\nprovider = "hashing"\n')
    extract = ScriptedLLM({"claims": []}, model_id="extract")
    router = ModelRouter(small={task: extract for task in TaskClass})
    with MemoryEngine.open(
        Settings(db_path=str(db), embedding={"provider": "hashing"}),
        embedder=HashingEmbedder(),
        router=router,
    ) as engine:
        engine.add_observation(
            "DEFAULT_PORT = 9200",
            source="repo/serve.py",
            observed_at=datetime(2025, 7, 8, tzinfo=UTC),
            metadata={"path": "repo/serve.py"},
        )

    class CitingLLM:
        model_id = "synth"

        def complete(self, prompt, *, max_tokens=None):
            return ""

        def complete_json(self, prompt, schema, *, max_tokens=None):
            import json

            for line in prompt.split("Source passages")[-1].splitlines():
                if line.startswith("[") and "9200" in line:
                    cid = json.loads(line)[0]
                    return {
                        "answer": "Port 9200.",
                        "claim_ids": [],
                        "answerable": True,
                        "passage_ids": [cid, cid],
                    }
            return {"answer": "unknown", "claim_ids": [], "answerable": False, "passage_ids": []}

        def close(self):
            pass

    monkeypatch.setattr(
        cli,
        "_open_engine",
        lambda settings: MemoryEngine.open(
            settings, embedder=HashingEmbedder(), synthesis_llm=CitingLLM()
        ),
    )
    assert main(["--config", str(cfg), "query", "default port", "--debug"]) == 0
    out = capsys.readouterr().out
    assert "source_fallback: true" in out
    assert "best_claim_score: none" in out
    assert "answer: Port 9200." in out
    assert "cited sources: repo/serve.py\n" in out
