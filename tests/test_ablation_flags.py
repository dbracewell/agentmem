"""The ablation flags: --disable-gardener, --overwrite-only and --tiering-mode (F-12)."""

import pytest

from agentmem.config import Settings, TieringMode, load_settings
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import ClaimStatus

OLD = "Alice lives in Paris."
NEW = "Alice lives in Berlin."


def claim(obj, quote, anchor):
    return {
        "subject": "Alice",
        "subject_type": "person",
        "predicate": "lives_in",
        "object": obj,
        "object_type": "place",
        "temporal_anchor": anchor,
        "confidence": 0.9,
        "quote": quote,
    }


def open_engine(fixed_clock, hashing_embedder, llm, **ablation):
    router = ModelRouter(small={task: llm for task in TaskClass})
    return MemoryEngine.open(
        Settings(db_path=":memory:", ablation=ablation),
        clock=fixed_clock,
        embedder=hashing_embedder,
        router=router,
    )


def ingest_contradiction(engine, llm, tmp_path):
    for name, text, obj, anchor in (
        ("old.md", OLD, "Paris", "2020-01-01"),
        ("new.md", NEW, "Berlin", "2023-06-01"),
    ):
        note = tmp_path / name
        note.write_text(f"# Note\n\n{text}\n")
        llm.queue({"claims": [claim(obj, text, anchor)]})
        assert engine.ingest_path(note).errors == []


def test_disable_gardener_keeps_both_claims_active(fixed_clock, hashing_embedder, tmp_path):
    llm = ScriptedLLM(model_id="s")
    with open_engine(fixed_clock, hashing_embedder, llm, disable_gardener=True) as engine:
        ingest_contradiction(engine, llm, tmp_path)
        entries = engine.timeline("Alice", "lives_in").entries
        assert sorted(e.object for e in entries) == ["Berlin", "Paris"]
        assert all(e.status is ClaimStatus.ACTIVE for e in entries)
        assert all(e.superseded_by is None for e in entries)
        assert engine.run_gardener_once().runs == []
        assert engine._store.list_gardener_runs() == []


def test_default_path_never_overwrites_in_place(
    fixed_clock, hashing_embedder, tmp_path, monkeypatch
):
    llm = ScriptedLLM(model_id="s")
    with open_engine(fixed_clock, hashing_embedder, llm) as engine:

        def forbidden(*args, **kwargs):
            raise AssertionError("overwrite_claim_in_place was called without --overwrite-only")

        monkeypatch.setattr(engine._store, "overwrite_claim_in_place", forbidden)
        ingest_contradiction(engine, llm, tmp_path)
        engine.run_gardener_once()
        assert [e.object for e in engine.current_state("Alice", "lives_in")] == ["Berlin"]
        old = engine.timeline("Alice", "lives_in").entries[0]
        assert len(engine._store.claim_history(old.claim_id)) >= 2


def test_overwrite_only_replaces_the_old_row_without_history(
    fixed_clock, hashing_embedder, tmp_path
):
    llm = ScriptedLLM(model_id="s")
    with open_engine(fixed_clock, hashing_embedder, llm, overwrite_only=True) as engine:
        store = engine._store
        first = tmp_path / "old.md"
        first.write_text(f"# Note\n\n{OLD}\n")
        llm.queue({"claims": [claim("Paris", OLD, "2020-01-01")]})
        engine.ingest_path(first)
        before = engine.current_state("Alice", "lives_in")[0]
        versions = len(store.claim_history(before.claim_id))

        second = tmp_path / "new.md"
        second.write_text(f"# Note\n\n{NEW}\n")
        llm.queue({"claims": [claim("Berlin", NEW, "2023-06-01")]})
        engine.ingest_path(second)

        state = engine.current_state("Alice", "lives_in")
        assert [c.object for c in state] == ["Berlin"]
        # The old row now holds the new value in place: same version, no new version.
        assert state[0].version_id == before.version_id
        assert len(store.claim_history(before.claim_id)) == versions
        assert all(e.superseded_by is None for e in engine.timeline("Alice", "lives_in").entries)
        assert "Paris" not in [e.object for e in engine.timeline("Alice", "lives_in").entries]


def test_tiering_mode_changes_the_client_per_task():
    small = {task: ScriptedLLM(model_id=f"small-{task}") for task in TaskClass}
    large = ScriptedLLM(model_id="large")
    all_small = ModelRouter(TieringMode.ALL_SMALL, small=small, large=large)
    tiered = ModelRouter(TieringMode.TIERED, small=small, large=large)
    frontier = ModelRouter(TieringMode.FRONTIER_ONLY, small=small, large=large)
    assert all_small.client(TaskClass.SYNTHESIS) is small[TaskClass.SYNTHESIS]
    assert tiered.client(TaskClass.SYNTHESIS) is large
    assert tiered.client(TaskClass.EXTRACTION) is small[TaskClass.EXTRACTION]
    assert all(frontier.client(task) is large for task in TaskClass)


def test_flags_come_from_toml_and_env_and_overrides_win(tmp_path):
    toml = tmp_path / "c.toml"
    toml.write_text('[ablation]\ntiering_mode = "tiered"\noverwrite_only = true\n')
    settings = load_settings(toml, env={})
    assert settings.ablation.tiering_mode is TieringMode.TIERED
    assert settings.ablation.overwrite_only

    env = {"AGENTMEM_ABLATION__TIERING_MODE": "frontier-only"}
    assert load_settings(toml, env=env).ablation.tiering_mode is TieringMode.FRONTIER_ONLY

    overrides = {"ablation": {"tiering_mode": "all-small"}}
    settings = load_settings(toml, env=env, overrides=overrides)
    assert settings.ablation.tiering_mode is TieringMode.ALL_SMALL


def test_invalid_tiering_mode_in_env_is_a_config_error(tmp_path):
    from agentmem.config import ConfigError

    with pytest.raises(ConfigError):
        load_settings(None, env={"AGENTMEM_ABLATION__TIERING_MODE": "huge"})
