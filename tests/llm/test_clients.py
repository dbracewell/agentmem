import json
import logging
import traceback

import httpx
import pytest

from agentmem.config import ModelSettings
from agentmem.llm.base import LLMClient, LLMError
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
        ({"api_key_env": KEY}, {}),  # the key pasted where the variable name belongs
        ({"api_key": f"{KEY}\nX-Other: 1"}, {}),
        ({"api_key": f"{KEY}é"}, {}),
        ({"api_key": KEY, "base_url": "ftp://host/v1"}, {}),
        ({"api_key": KEY, "base_url": "localhost:8080/v1"}, {}),
        ({"api_key": KEY, "base_url": "http://host:port/v1"}, {}),
        ({"base_url": f"http://user:{KEY}@host/v1"}, {}),
        ({"base_url": f"http://host/v1?key={KEY}"}, {}),
    ],
)
def test_bad_endpoint_settings_raise_without_the_key(settings, env):
    with pytest.raises(LLMError) as caught:
        client(lambda request: reply("ok"), env=env, **settings)
    assert KEY not in "".join(traceback.format_exception(caught.value))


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
    "connection refused": raising(httpx.ConnectError),
    "protocol error": raising(httpx.LocalProtocolError),
    "unauthorized": responding(401, text=f"bad key {KEY}"),
    "server error": responding(500, text="boom"),
    "redirect": responding(302, headers={"location": "http://elsewhere/"}),
    "html body": responding(200, text=f"<html>{KEY}</html>"),
    "no choices": responding(200, json={"choices": []}),
    "wrong shape": responding(200, json=[1]),
    "null content": lambda request: reply(None),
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
