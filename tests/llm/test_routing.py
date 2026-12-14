import json

import httpx
import pytest

from agentmem.config import ConfigError, TieringMode, load_settings
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass

MODELS = {
    task.value: {"model": f"small-{task}", "base_url": f"http://localhost:1/{task}"}
    for task in TaskClass
} | {"frontier": {"model": "large", "base_url": "http://localhost:1/frontier"}}

EXPECTED = {
    TieringMode.ALL_SMALL: {
        "extraction": "small-extraction",
        "gardener": "small-gardener",
        "synthesis": "small-synthesis",
    },
    TieringMode.TIERED: {
        "extraction": "small-extraction",
        "gardener": "small-gardener",
        "synthesis": "large",
    },
    TieringMode.FRONTIER_ONLY: dict.fromkeys(("extraction", "gardener", "synthesis"), "large"),
}


def settings_for(mode, models=MODELS):
    return load_settings(env={}, overrides={"models": models, "ablation": {"tiering_mode": mode}})


@pytest.fixture(autouse=True)
def _no_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("mode", list(TieringMode))
def test_each_class_calls_the_model_and_endpoint_of_the_mode(mode):
    seen = []

    def handler(request):
        seen.append((json.loads(request.content)["model"], request.url.path))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    with ModelRouter.from_settings(
        settings_for(mode), env={}, transport=httpx.MockTransport(handler)
    ) as router:
        for task in TaskClass:
            router.client(task).complete("hi")
        assert router.mode is mode
        assert router.model_ids() == EXPECTED[mode]

    paths = {model: f"/{model.removeprefix('small-')}/chat/completions" for model, _ in seen}
    paths["large"] = "/frontier/chat/completions"
    assert seen == [(model, paths[model]) for model in EXPECTED[mode].values()]


@pytest.mark.parametrize("mode", list(TieringMode))
def test_router_from_scripted_clients(mode):
    small = {task: ScriptedLLM("ok", model_id=f"small-{task}") for task in TaskClass}
    large = ScriptedLLM("ok", "ok", "ok", model_id="large")
    router = ModelRouter(mode, small=small, large=large)

    for task in TaskClass:
        router.client(task).complete(task.value)

    assert router.model_ids() == EXPECTED[mode]
    for task, client in small.items():
        assert client.prompts == ([task.value] if EXPECTED[mode][task] != "large" else [])
    assert large.prompts == [t.value for t in TaskClass if EXPECTED[mode][t] == "large"]


def test_all_small_ignores_a_broken_frontier_model():
    models = MODELS | {"frontier": {"model": "large", "api_key_env": "UNSET_KEY"}}
    with ModelRouter.from_settings(settings_for("all-small", models), env={}) as router:
        assert "large" not in router.model_ids().values()


def test_frontier_only_ignores_broken_small_models():
    models = MODELS | {"extraction": {"base_url": "not a url"}}
    with ModelRouter.from_settings(settings_for("frontier-only", models), env={}) as router:
        assert set(router.model_ids().values()) == {"large"}


@pytest.mark.parametrize("mode", ["tiered", "frontier-only"])
def test_mode_without_a_frontier_model_fails(mode):
    models = {name: value for name, value in MODELS.items() if name != "frontier"}
    with pytest.raises(ConfigError, match=rf"'{mode}'.*\[models\.frontier\]"):
        ModelRouter.from_settings(settings_for(mode, models), env={})
    small = {task: ScriptedLLM() for task in TaskClass}
    with pytest.raises(ConfigError, match=r"\[models\.frontier\]"):
        ModelRouter(TieringMode(mode), small=small)


def test_missing_small_client_fails():
    with pytest.raises(ConfigError, match=r"\[models\.gardener\]"):
        ModelRouter(small={TaskClass.EXTRACTION: ScriptedLLM()})


@pytest.mark.parametrize(
    ("mode", "section"), [("all-small", "gardener"), ("tiered", "frontier")]
)
def test_unusable_model_settings_name_the_section(mode, section):
    models = MODELS | {section: {"model": "m", "api_key_env": "UNSET_KEY"}}
    with pytest.raises(ConfigError, match=rf"models\.{section}: .*api_key_env"):
        ModelRouter.from_settings(settings_for(mode, models), env={})


def test_close_closes_a_shared_client_once():
    class Closable(ScriptedLLM):
        closed = 0

        def close(self):
            self.closed += 1

    large = Closable()
    ModelRouter(TieringMode.FRONTIER_ONLY, large=large).close()
    assert large.closed == 1
