import json
import logging
import traceback

import httpx
import pytest

from agentmem.config import ModelSettings, load_settings
from agentmem.llm.base import LLMClient, LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.openai_compat import OpenAICompatibleClient

KEY = "sk-test-SECRET-123"
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}}


def reply(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def client(handler, *, env=None, **settings):
    return OpenAICompatibleClient(
        ModelSettings(**settings), env=env or {}, transport=httpx.MockTransport(handler)
    )


def recording(response):
    seen = []

    def handler(request):
        seen.append(request)
        return response

    return seen, handler


def test_complete_sends_a_chat_request():
    seen, handler = recording(reply("hello"))
    llm = client(handler, base_url="http://localhost:9000/v1/", model="small", max_tokens=50)

    assert llm.complete("hi") == "hello"
    assert llm.model_id == "small"
    assert str(seen[0].url) == "http://localhost:9000/v1/chat/completions"
    assert seen[0].method == "POST"
    assert "authorization" not in seen[0].headers
    assert json.loads(seen[0].content) == {
        "model": "small",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 50,
        "temperature": 0.0,
    }


def test_complete_json_constrains_the_output_to_the_schema():
    seen, handler = recording(reply('{"a": 1}'))

    assert client(handler).complete_json("hi", SCHEMA, max_tokens=7) == {"a": 1}
    body = json.loads(seen[0].content)
    assert body["max_tokens"] == 7
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "response", "schema": SCHEMA},
    }


def test_timeout_from_settings_is_applied():
    seen, handler = recording(reply("ok"))
    client(handler, timeout_seconds=3).complete("hi")
    assert seen[0].extensions["timeout"]["read"] == 3


@pytest.mark.parametrize(
    ("settings", "env"),
    [
        ({"api_key": KEY}, {}),
        ({"api_key_env": "MY_KEY"}, {"MY_KEY": f"{KEY}\n"}),
        ({"api_key": KEY, "api_key_env": "MY_KEY"}, {"MY_KEY": "other"}),
    ],
)
def test_api_key_comes_from_config_or_env(settings, env):
    seen, handler = recording(reply("ok"))
    client(handler, env=env, **settings).complete("hi")
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"


def test_api_key_env_defaults_to_the_process_environment(monkeypatch):
    monkeypatch.setenv("MY_KEY", KEY)
    seen, handler = recording(reply("ok"))
    OpenAICompatibleClient(
        ModelSettings(api_key_env="MY_KEY"), transport=httpx.MockTransport(handler)
    ).complete("hi")
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"


@pytest.mark.parametrize(
    ("settings", "env"),
    [
        ({"api_key_env": "MISSING"}, {}),
        ({"api_key_env": "EMPTY"}, {"EMPTY": "  "}),
        ({"api_key_env": "BAD_VALUE"}, {"BAD_VALUE": f"{KEY}\nX-Other: 1"}),
        ({"api_key_env": KEY}, {}),  # the key pasted where the variable name belongs
        ({"api_key": f"{KEY}\nX-Other: 1"}, {}),
        ({"api_key": f"{KEY}é"}, {}),
        ({"api_key": KEY, "base_url": "ftp://host/v1"}, {}),
        ({"api_key": KEY, "base_url": "localhost:8080/v1"}, {}),
        ({"api_key": KEY, "base_url": "http://host:port/v1"}, {}),
        ({"base_url": f"http://user:{KEY}@host/v1"}, {}),
        ({"base_url": f"http://host/v1?key={KEY}"}, {}),
        ({"base_url": f"http://host/v1#{KEY}"}, {}),
    ],
)
def test_bad_endpoint_settings_raise_without_the_key(settings, env):
    with pytest.raises(LLMError) as caught:
        client(lambda request: reply("ok"), env=env, **settings)
    assert KEY not in "".join(traceback.format_exception(caught.value))


def test_identifier_shaped_key_pasted_in_api_key_env_is_not_echoed():
    pasted = "sk_test_SECRET_123"
    with pytest.raises(LLMError) as caught:
        client(lambda request: reply("ok"), api_key_env=pasted)
    assert pasted not in "".join(traceback.format_exception(caught.value))


def raising(error_type):
    def handler(request):
        # Underlying messages can quote headers, so none of this may reach the LLMError.
        raise error_type(f"failed with Bearer {KEY}", request=request)

    return handler


def responding(status, **kwargs):
    return lambda request: httpx.Response(status, **kwargs)


FAILURES = {
    "connect timeout": raising(httpx.ConnectTimeout),
    "read timeout": raising(httpx.ReadTimeout),
    "write timeout": raising(httpx.WriteTimeout),
    "pool timeout": raising(httpx.PoolTimeout),
    "connection refused": raising(httpx.ConnectError),
    "protocol error": raising(httpx.LocalProtocolError),
    "unauthorized": responding(401, text=f"bad key {KEY}"),
    "rate limited": responding(429, text="slow down"),
    "server error": responding(500, text="boom"),
    "service unavailable": responding(503, text="busy"),
    "redirect": responding(302, headers={"location": "http://elsewhere/"}),
    "html body": responding(200, text=f"<html>{KEY}</html>"),
    "invalid utf8 body": responding(200, content=b"\x80\x81"),
    "no choices": responding(200, json={"choices": []}),
    "wrong shape": responding(200, json=[1]),
    "null content": lambda request: reply(None),
    "dict content with key": lambda request: reply({"leaked": KEY}),
}


@pytest.mark.parametrize("handler", FAILURES.values(), ids=FAILURES.keys())
@pytest.mark.parametrize("call", ["complete", "complete_json"])
def test_failures_raise_llm_error_without_the_key(handler, call, caplog):
    caplog.set_level(logging.DEBUG)
    llm = client(handler, api_key=KEY)
    args = ("hi",) if call == "complete" else ("hi", SCHEMA)

    with pytest.raises(LLMError) as caught:
        getattr(llm, call)(*args)

    assert KEY not in "".join(traceback.format_exception(caught.value))
    assert KEY not in caplog.text


@pytest.mark.parametrize("content", ["not json", '{"a": ', "[1]", '"text"', "", "[" * 100_000])
def test_non_json_model_replies_raise_llm_error(content):
    with pytest.raises(LLMError):
        client(lambda request: reply(content)).complete_json("hi", SCHEMA)


def test_successful_calls_do_not_log_the_key(caplog):
    caplog.set_level(logging.DEBUG)
    with client(lambda request: reply("ok"), api_key=KEY) as llm:
        llm.complete("hi")
    assert KEY not in caplog.text


def test_both_clients_satisfy_the_protocol(scripted_llm):
    assert isinstance(scripted_llm, LLMClient)
    assert isinstance(client(lambda request: reply("ok")), LLMClient)


def test_scripted_llm_answers_in_order_and_records_prompts(scripted_llm):
    scripted_llm.queue("text", {"a": 1}, '{"a": 2}')

    assert scripted_llm.complete("first") == "text"
    assert scripted_llm.complete_json("second", SCHEMA, max_tokens=5) == {"a": 1}
    assert scripted_llm.complete_json("third", SCHEMA) == {"a": 2}

    assert scripted_llm.prompts == ["first", "second", "third"]
    assert scripted_llm.calls[0].schema is None
    assert scripted_llm.calls[1].schema == SCHEMA
    assert scripted_llm.calls[1].max_tokens == 5
    assert scripted_llm.pending == 0


def test_scripted_llm_raises_queued_errors_and_bad_replies(scripted_llm):
    scripted_llm.queue(LLMError("down"), "not json")

    with pytest.raises(LLMError, match="down"):
        scripted_llm.complete("first")
    with pytest.raises(LLMError, match="not valid JSON"):
        scripted_llm.complete_json("second", SCHEMA)
    assert scripted_llm.prompts == ["first", "second"]


def test_scripted_llm_fails_loudly_when_the_script_runs_out(scripted_llm):
    with pytest.raises(AssertionError, match="no queued result"):
        scripted_llm.complete("hi")
    assert scripted_llm.prompts == ["hi"]


def test_complete_applies_max_tokens_override_temperature_and_url_without_slash():
    seen, handler = recording(reply("ok"))
    llm = client(handler, base_url="http://localhost:9000/v1", max_tokens=50, temperature=0.7)

    assert llm.complete("hi", max_tokens=12) == "ok"
    assert str(seen[0].url) == "http://localhost:9000/v1/chat/completions"
    body = json.loads(seen[0].content)
    assert body["max_tokens"] == 12
    assert body["temperature"] == 0.7


def test_non_json_reply_containing_key_does_not_leak_in_error_or_logs(caplog):
    caplog.set_level(logging.DEBUG)
    llm = client(lambda request: reply(f"not json Bearer {KEY}"), api_key=KEY)

    with pytest.raises(LLMError) as caught:
        llm.complete_json("hi", SCHEMA)

    assert KEY not in "".join(traceback.format_exception(caught.value))
    assert KEY not in caplog.text


def test_client_uses_api_key_loaded_from_settings(tmp_path):
    cfg = tmp_path / "agentmem.toml"
    cfg.write_text(f'[models.extraction]\napi_key = "{KEY}"\n')
    settings = load_settings(cfg, env={})
    seen, handler = recording(reply("ok"))

    OpenAICompatibleClient(
        settings.models.extraction, env={}, transport=httpx.MockTransport(handler)
    ).complete("hi")
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"


def test_scripted_llm_constructor_results_model_id_and_pending():
    llm = ScriptedLLM("one", {"a": 1}, model_id="custom-model")
    assert llm.model_id == "custom-model"
    assert llm.pending == 2
    assert llm.complete("p1") == "one"
    assert llm.pending == 1
    assert llm.complete_json("p2", SCHEMA) == {"a": 1}
    assert llm.pending == 0


def test_scripted_llm_default_model_id_and_type_checks(scripted_llm):
    assert scripted_llm.model_id == "scripted"
    scripted_llm.queue({"a": 1}, "[1, 2]")

    with pytest.raises(TypeError, match="queued string"):
        scripted_llm.complete("first")
    with pytest.raises(LLMError, match="not a JSON object"):
        scripted_llm.complete_json("second", SCHEMA)
    assert scripted_llm.prompts == ["first", "second"]


def test_scripted_llm_isolates_recorded_schema_and_returned_dicts(scripted_llm):
    queued = {"nested": {"x": 1}}
    schema = {"type": "object", "properties": {"nested": {"type": "object"}}}
    scripted_llm.queue(queued)

    result = scripted_llm.complete_json("hi", schema)
    result["nested"]["x"] = 99
    schema["properties"]["added"] = {"type": "string"}

    assert queued["nested"]["x"] == 1
    assert "added" not in scripted_llm.calls[0].schema["properties"]
