import pytest

from agentmem.config import ConfigError, Settings, TieringMode
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass


def _small():
    return {task: ScriptedLLM(model_id=f"small-{task.value}") for task in TaskClass}


def test_all_small_uses_each_small_model():
    router = ModelRouter(TieringMode.ALL_SMALL, small=_small())
    assert router.mode == TieringMode.ALL_SMALL
    assert router.model_ids() == {
        "extraction": "small-extraction",
        "gardener": "small-gardener",
        "synthesis": "small-synthesis",
    }
    assert router.client(TaskClass.GARDENER).model_id == "small-gardener"


def test_tiered_sends_only_synthesis_to_the_large_model():
    router = ModelRouter(TieringMode.TIERED, small=_small(), large=ScriptedLLM(model_id="big"))
    ids = router.model_ids()
    assert ids["synthesis"] == "big"
    assert ids["extraction"] == "small-extraction"


def test_frontier_only_needs_no_small_models():
    router = ModelRouter(TieringMode.FRONTIER_ONLY, large=ScriptedLLM(model_id="big"))
    assert set(router.model_ids().values()) == {"big"}


def test_missing_models_raise_config_errors():
    with pytest.raises(ConfigError, match="large model"):
        ModelRouter(TieringMode.TIERED, small=_small())
    with pytest.raises(ConfigError, match="small model"):
        ModelRouter(TieringMode.ALL_SMALL)


def test_from_settings_builds_clients_and_frontier_is_required_for_tiered():
    with ModelRouter.from_settings(Settings(), env={}) as router:
        assert router.client(TaskClass.EXTRACTION).model_id == Settings().models.extraction.model
    tiered = Settings.model_validate({"ablation": {"tiering_mode": "tiered"}})
    with pytest.raises(ConfigError, match="frontier"):
        ModelRouter.from_settings(tiered, env={})
