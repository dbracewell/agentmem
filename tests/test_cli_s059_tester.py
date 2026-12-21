"""Tester verification for S-059: the CLI builds the router from settings.

Adds coverage for the acceptance criteria the story's own tests leave unasserted:
- AC3 "leaves chunks pending": the pipeline records chunks awaiting extraction in store
  meta under ``extract_pending:<path>`` (``IngestPipeline``); a model-less ingest must keep
  them there so a later ingest with a configured model extracts them.
- AC4 an unusable model config exits 2 with a clean message: ``api_key_env`` naming an
  unset variable, and a ``base_url`` with a query string (rejected when the client is built).
"""

import json
import os

import pytest

from agentmem.cli import main
from agentmem.config import load_settings
from agentmem.engine import MemoryEngine
from agentmem.store.duckdb_store import DuckDBStore


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A working directory with a config that needs no model."""
    monkeypatch.chdir(tmp_path)
    for name in list(os.environ):
        if name.startswith("AGENTMEM_"):
            monkeypatch.delenv(name)
    (tmp_path / "agentmem.toml").write_text('[embedding]\nprovider = "hashing"\n')
    return tmp_path


def _pending_chunk_ids(project, relpath):
    """The chunk ids the pipeline left waiting for extraction in ``relpath``."""
    key = "extract_pending:" + os.path.abspath(project / relpath)
    with DuckDBStore(project / ".agentmem" / "memory.duckdb") as store:
        return json.loads(store.get_meta(key) or "[]")


def _extracting_llm(monkeypatch, text):
    """A ScriptedLLM standing in for one configured extraction client."""
    from agentmem.llm import routing
    from agentmem.llm.fake import ScriptedLLM

    llm = ScriptedLLM(model_id="m-x")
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
                    "quote": text,
                }
            ]
        }
    )
    monkeypatch.setattr(routing, "OpenAICompatibleClient", lambda model, **_: llm)
    return llm


def test_ingest_without_a_model_exits_zero_and_leaves_chunks_pending(project):
    (project / "a.md").write_text("Alice lives in Paris.")
    assert main(["ingest", "a.md"]) == 0
    assert _pending_chunk_ids(project, "a.md"), "chunks should stay pending for later extraction"


def test_chunks_ingested_without_a_model_are_extracted_once_a_model_is_configured(
    project, monkeypatch, capsys
):
    text = "Alice lives in Paris."
    (project / "a.md").write_text(text)
    assert main(["ingest", "a.md"]) == 0  # no model configured yet
    capsys.readouterr()

    llm = _extracting_llm(monkeypatch, text)
    (project / "agentmem.toml").write_text(
        '[embedding]\nprovider = "hashing"\n'
        '[models.extraction]\nbase_url = "http://localhost:9/v1"\nmodel = "m-x"\n'
    )
    assert main(["--config", "agentmem.toml", "ingest", "a.md"]) == 0
    capsys.readouterr()

    assert llm.calls, "the chunk ingested without a model was never extracted"
    with MemoryEngine.open(load_settings("agentmem.toml", env={})) as engine:
        views = engine.current_state("Alice", "lives_in")
    assert [v.object for v in views] == ["Paris"]


@pytest.mark.parametrize("scheme", ["http", "https"])
@pytest.mark.parametrize("section", ["extraction", "gardener", "synthesis"])
@pytest.mark.parametrize("command", ["ingest", "watch"])
def test_non_loopback_model_without_a_key_exits_two(project, capsys, scheme, section, command):
    url = f"{scheme}://models.example.test/v1"
    extra = (
        ""
        if section == "extraction"
        else '[models.extraction]\nbase_url = "http://localhost:9/v1"\n'
    )
    (project / "agentmem.toml").write_text(
        '[embedding]\nprovider = "hashing"\n'
        + extra
        + f'[models.{section}]\nbase_url = "{url}"\nmodel = "m"\n'
    )
    with (project / "agentmem.toml").open("a") as config:
        config.write(f'[[sources]]\npath = "{project}"\n')
    (project / "a.md").write_text("x")
    argv = ["--config", "agentmem.toml", command] + (["a.md"] if command == "ingest" else [])
    assert main(argv) == 2
    error = capsys.readouterr().err
    assert "API key" in error
    assert "models.example.test" not in error


def test_implicit_remote_keyless_model_is_not_trusted(project, capsys):
    (project / "agentmem.toml").write_text(
        '[embedding]\nprovider = "hashing"\n'
        '[models.extraction]\nbase_url = "https://models.example.test/v1"\nmodel = "m"\n'
    )
    (project / "a.md").write_text("x")
    assert main(["ingest", "a.md"]) != 0
    assert "not trusted" in capsys.readouterr().err


def test_configured_api_key_env_unset_exits_two_with_clean_message(project, capsys, monkeypatch):
    fake_value = "sup3r-KEY-value"
    monkeypatch.setenv("TESTER_S059_KEY", fake_value)
    (project / "agentmem.toml").write_text(
        '[embedding]\nprovider = "hashing"\n'
        '[models.extraction]\nbase_url = "http://localhost:9/v1"\n'
        'api_key_env = "TESTER_S059_KEY_UNSET"\n'
    )
    (project / "a.md").write_text("x")
    assert main(["--config", "agentmem.toml", "ingest", "a.md"]) == 2
    error = capsys.readouterr().err
    assert "api_key_env" in error
    assert fake_value not in error


def test_base_url_with_a_query_string_exits_two_and_does_not_leak_it(project, capsys):
    (project / "agentmem.toml").write_text(
        '[embedding]\nprovider = "hashing"\n'
        '[models.extraction]\nbase_url = "http://localhost:9/v1?token=abc123"\n'
    )
    (project / "a.md").write_text("x")
    assert main(["--config", "agentmem.toml", "ingest", "a.md"]) == 2
    error = capsys.readouterr().err
    assert error
    assert "abc123" not in error


@pytest.mark.parametrize("mode", ["tiered", "frontier-only"])
def test_non_loopback_frontier_without_a_key_exits_two(project, capsys, mode):
    (project / "agentmem.toml").write_text(
        '[embedding]\nprovider = "hashing"\n'
        '[models.frontier]\nbase_url = "https://frontier.example.test/v1"\nmodel = "big"\n'
    )
    (project / "a.md").write_text("x")
    assert main(["--config", "agentmem.toml", "--tiering-mode", mode, "ingest", "a.md"]) == 2
    error = capsys.readouterr().err
    assert "models.frontier" in error
    assert "API key" in error
    assert "frontier.example.test" not in error


def test_non_loopback_extraction_with_whitespace_only_api_key_exits_two(project, capsys):
    (project / "agentmem.toml").write_text(
        '[embedding]\nprovider = "hashing"\n'
        '[models.extraction]\nbase_url = "https://models.example.test/v1"\napi_key = "   "\n'
    )
    (project / "a.md").write_text("x")
    assert main(["--config", "agentmem.toml", "ingest", "a.md"]) == 2
    error = capsys.readouterr().err
    assert "models.extraction" in error
    assert "API key" in error
    assert "models.example.test" not in error


def test_tiered_mode_ignores_keyless_remote_synthesis_model(project, monkeypatch):
    text = "Alice lives in Paris."
    _extracting_llm(monkeypatch, text)
    (project / "agentmem.toml").write_text(
        '[embedding]\nprovider = "hashing"\n'
        '[models.extraction]\nbase_url = "http://localhost:9/v1"\nmodel = "m-x"\n'
        '[models.synthesis]\nbase_url = "https://unused.example.test/v1"\nmodel = "s"\n'
        '[models.frontier]\nbase_url = "http://localhost:9/v1"\nmodel = "big"\n'
    )
    (project / "a.md").write_text(text)
    assert main(["--config", "agentmem.toml", "--tiering-mode", "tiered", "ingest", "a.md"]) == 0


def test_frontier_only_uses_frontier_model_and_ignores_keyless_remote_small_models(
    project, monkeypatch
):
    from agentmem.llm import routing
    from agentmem.llm.fake import ScriptedLLM

    text = "Alice lives in Paris."
    llm = ScriptedLLM(model_id="big")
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
                    "quote": text,
                }
            ]
        }
    )
    built = []

    def factory(model, **_):
        built.append(model)
        return llm

    monkeypatch.setattr(routing, "OpenAICompatibleClient", factory)
    (project / "agentmem.toml").write_text(
        '[embedding]\nprovider = "hashing"\n'
        '[models.extraction]\nbase_url = "https://unused.example.test/v1"\nmodel = "unused"\n'
        '[models.frontier]\nbase_url = "http://localhost:9/v1"\nmodel = "big"\n'
    )
    (project / "a.md").write_text(text)
    assert (
        main(["--config", "agentmem.toml", "--tiering-mode", "frontier-only", "ingest", "a.md"])
        == 0
    )
    assert [m.model for m in built] == ["big"]
    assert llm.calls
