import json

import httpx
import pytest

from agentmem.config import ModelSettings
from agentmem.llm.base import LLMError, LLMReplyError
from agentmem.llm.openai_compat import OpenAICompatibleClient


def _client(handler, **settings):
    return OpenAICompatibleClient(
        ModelSettings(**settings), env={"KEY": "secret"}, transport=httpx.MockTransport(handler)
    )


def _reply(content):
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_complete_posts_a_chat_request_and_returns_the_text():
    seen = []

    def handler(request):
        seen.append(request)
        return _reply("hi")

    with _client(handler, model="m1", api_key_env="KEY", max_tokens=5) as client:
        assert client.model_id == "m1"
        assert client.complete("hello", max_tokens=7) == "hi"
    request = seen[0]
    assert request.url.path.endswith("/chat/completions")
    assert request.headers["authorization"] == "Bearer secret"
    body = json.loads(request.content)
    assert body["messages"] == [{"role": "user", "content": "hello"}]
    assert body["max_tokens"] == 7
    assert body["model"] == "m1"


def test_complete_json_sends_the_schema_and_parses_the_reply():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return _reply('{"ok": true}')

    with _client(handler) as client:
        assert client.complete_json("p", {"type": "object"}) == {"ok": True}
    assert bodies[0]["response_format"]["json_schema"]["schema"] == {"type": "object"}


def test_complete_json_rejects_a_non_object_reply():
    with _client(lambda request: _reply("[1]")) as client, pytest.raises(LLMReplyError):
        client.complete_json("p", {})


def test_http_error_status_is_an_llm_error_without_the_body():
    with _client(lambda request: httpx.Response(500, text="secret leak")) as client:
        with pytest.raises(LLMError, match="HTTP 500") as info:
            client.complete("p")
    assert "leak" not in str(info.value)


def test_timeout_and_connection_failures_are_llm_errors():
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    def refused(request):
        raise httpx.ConnectError("nope", request=request)

    with _client(timeout) as client, pytest.raises(LLMError, match="timed out"):
        client.complete("p")
    with _client(refused) as client, pytest.raises(LLMError, match="failed"):
        client.complete("p")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": {"content": None}}]}),
    ],
)
def test_malformed_completion_is_an_llm_error(response):
    with _client(lambda request: response) as client, pytest.raises(LLMError):
        client.complete("p")


@pytest.mark.parametrize(
    "settings",
    [
        {"base_url": "http://user:pw@localhost/v1"},
        {"base_url": "http://localhost/v1?x=1"},
        {"api_key_env": "MISSING"},
    ],
)
def test_bad_endpoint_settings_are_rejected(settings):
    # model_construct skips the config validators, which would reject the URLs first.
    with pytest.raises(LLMError):
        OpenAICompatibleClient(ModelSettings.model_construct(**settings), env={})
