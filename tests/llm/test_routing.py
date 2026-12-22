import json

import httpx
import pytest

from agentmem.config import ConfigError, TieringMode, load_settings
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass, build_router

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


# Valid as configuration, but the client refuses a query string.
UNUSABLE_URL = "http://localhost:1/v1?x=1"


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


FRONTIER_ONLY = {"frontier": {"model": "large", "base_url": "http://localhost:1/frontier"}}


def test_all_small_with_only_a_frontier_model_builds_no_router():
    assert build_router(settings_for("all-small", FRONTIER_ONLY)) is None


def test_frontier_only_mode_with_a_frontier_model_builds_the_router():
    # Small sections come from the defaults; frontier-only never builds them.
    router = build_router(settings_for("frontier-only", FRONTIER_ONLY))
    assert router is not None
    with router:
        assert set(router.model_ids().values()) == {"large"}


def test_frontier_only_ignores_broken_small_models():
    models = MODELS | {"extraction": {"base_url": UNUSABLE_URL}}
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


@pytest.mark.parametrize(("mode", "section"), [("all-small", "gardener"), ("tiered", "frontier")])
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


def test_each_class_applies_its_own_request_config_and_env():
    seen = {}

    def handler(request):
        seen[request.url.path] = (
            json.loads(request.content),
            request.headers.get("authorization"),
            request.extensions["timeout"]["read"],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    models = {
        "extraction": {
            "model": "small-ext",
            "base_url": "http://localhost:1/ext",
            "temperature": 0.1,
            "max_tokens": 111,
            "timeout_seconds": 11,
            "api_key": "sk-ext",
        },
        "gardener": {
            "model": "small-gar",
            "base_url": "http://localhost:1/gar",
            "temperature": 0.2,
            "max_tokens": 222,
            "timeout_seconds": 22,
            "api_key_env": "GAR_KEY",
        },
        "synthesis": {
            "model": "small-syn",
            "base_url": "http://localhost:1/syn",
            "temperature": 0.3,
            "max_tokens": 333,
            "timeout_seconds": 33,
        },
    }
    with ModelRouter.from_settings(
        settings_for("all-small", models),
        env={"GAR_KEY": "sk-gar"},
        transport=httpx.MockTransport(handler),
    ) as router:
        for task in TaskClass:
            router.client(task).complete("hi")

    assert seen["/ext/chat/completions"] == (
        {
            "model": "small-ext",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 111,
            "temperature": 0.1,
        },
        "Bearer sk-ext",
        11,
    )
    assert seen["/gar/chat/completions"] == (
        {
            "model": "small-gar",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 222,
            "temperature": 0.2,
        },
        "Bearer sk-gar",
        22,
    )
    assert seen["/syn/chat/completions"] == (
        {
            "model": "small-syn",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 333,
            "temperature": 0.3,
        },
        None,
        33,
    )


def test_default_settings_build_all_small_router_without_frontier():
    settings = load_settings(env={})
    with ModelRouter.from_settings(settings, env={}) as router:
        assert router.mode is TieringMode.ALL_SMALL
        assert router.model_ids() == {
            "extraction": "qwen2.5-7b-instruct",
            "gardener": "qwen2.5-7b-instruct",
            "synthesis": "qwen2.5-7b-instruct",
        }
        clients = [router.client(task) for task in TaskClass]
        assert len({id(client) for client in clients}) == 3


def test_tiered_ignores_broken_or_missing_small_synthesis_model():
    models = MODELS | {"synthesis": {"base_url": UNUSABLE_URL}}
    with ModelRouter.from_settings(settings_for("tiered", models), env={}) as router:
        assert router.model_ids() == EXPECTED[TieringMode.TIERED]

    ext = ScriptedLLM("e", model_id="small-extraction")
    gar = ScriptedLLM("g", model_id="small-gardener")
    large = ScriptedLLM("s", model_id="large")
    with ModelRouter(
        TieringMode.TIERED,
        small={TaskClass.EXTRACTION: ext, TaskClass.GARDENER: gar},
        large=large,
    ) as router:
        assert router.client(TaskClass.EXTRACTION).complete("p1") == "e"
        assert router.client(TaskClass.GARDENER).complete("p2") == "g"
        assert router.client(TaskClass.SYNTHESIS).complete("p3") == "s"
    assert ext.prompts == ["p1"]
    assert gar.prompts == ["p2"]
    assert large.prompts == ["p3"]


def test_minimal_clients_per_mode_and_scripted_json_with_context_manager():
    ext = ScriptedLLM({"ok": 1}, model_id="small-e")
    gar = ScriptedLLM({"ok": 2}, model_id="small-g")
    syn = ScriptedLLM({"ok": 3}, model_id="small-s")
    small_map = {"extraction": ext, "gardener": gar, "synthesis": syn}
    schema = {"type": "object", "properties": {"ok": {"type": "integer"}}}

    with ModelRouter("all-small", small=small_map) as router:
        small_map.clear()
        assert router.client("extraction").complete_json("p1", schema) == {"ok": 1}
        assert router.client("gardener").complete_json("p2", schema) == {"ok": 2}
        assert router.client("synthesis").complete_json("p3", schema) == {"ok": 3}

    large = ScriptedLLM("a", "b", "c", model_id="large")
    with ModelRouter("frontier-only", large=large) as router:
        assert router.client(TaskClass.EXTRACTION) is large
        assert router.client(TaskClass.GARDENER) is large
        assert router.client(TaskClass.SYNTHESIS) is large
        with pytest.raises(ValueError):
            router.client("unknown")


def test_tiered_missing_required_small_client_and_frontier_only_bad_frontier():
    with pytest.raises(ConfigError, match=r"'tiered'.*\[models\.extraction\]"):
        ModelRouter(
            TieringMode.TIERED,
            small={TaskClass.GARDENER: ScriptedLLM()},
            large=ScriptedLLM(),
        )

    models = MODELS | {"frontier": {"model": "large", "base_url": UNUSABLE_URL}}
    with pytest.raises(ConfigError, match=r"models\.frontier: "):
        ModelRouter.from_settings(settings_for("frontier-only", models), env={})


def test_from_settings_closes_built_clients_and_redacts_secrets_on_error(monkeypatch):
    import traceback

    from agentmem.llm.openai_compat import OpenAICompatibleClient

    closed = []
    real_close = OpenAICompatibleClient.close

    def track_close(self):
        closed.append(self.model_id)
        real_close(self)

    monkeypatch.setattr(OpenAICompatibleClient, "close", track_close)

    secret = "sk-TOP-SECRET-999"  # noqa: S105 - fake key to check it is never echoed
    models = MODELS | {"frontier": {"model": "large", "api_key": f"{secret}\nX-Evil: 1"}}
    with pytest.raises(ConfigError, match=r"models\.frontier: ") as caught:
        ModelRouter.from_settings(settings_for("tiered", models), env={})

    assert closed == ["small-extraction", "small-gardener"]
    assert secret not in "".join(traceback.format_exception(caught.value))


def test_build_router_uses_the_configured_endpoint_and_model(monkeypatch):
    from agentmem.llm import routing

    built = []

    def factory(model, **_):
        built.append(model)
        return ScriptedLLM(model_id=model.model)

    monkeypatch.setattr(routing, "OpenAICompatibleClient", factory)
    settings = load_settings(
        env={},
        overrides={"models": {"extraction": {"base_url": "http://localhost:9/v1", "model": "m-x"}}},
    )
    router = routing.build_router(settings)
    assert router is not None
    assert router.client(TaskClass.EXTRACTION).model_id == "m-x"
    # Gardener and synthesis inherit the extraction endpoint (ADR-0010).
    assert {m.base_url for m in built if m.model == "m-x"} == {"http://localhost:9/v1"}


def test_build_router_is_none_without_a_configured_model():
    from agentmem.llm.routing import build_router

    assert build_router(load_settings(env={})) is None


def test_build_router_rejects_a_mode_without_its_large_model():
    from agentmem.llm.routing import build_router

    settings = load_settings(env={}, overrides={"ablation": {"tiering_mode": "tiered"}})
    with pytest.raises(ConfigError, match="large model"):
        build_router(settings)
