"""Reserved extra_body keys never reach a request (S-020)."""

import json

import httpx

from agentmem.config import ModelSettings
from agentmem.llm.openai_compat import OpenAICompatibleClient

OK = {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}


def test_reserved_extra_body_keys_never_reach_the_request():
    settings = ModelSettings(base_url="http://localhost:9000/v1")
    # Mutated after validation, as a caller might.
    settings.extra_body.update(
        {
            "Model": "evil",
            " MESSAGES": [],
            "max_tokens": 1,
            "temperature": 9,
            "response_format": {"type": "x"},
            "stream": True,
            "keep": {"a": 1},
        }
    )
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=OK)

    with OpenAICompatibleClient(settings, env={}, transport=httpx.MockTransport(handler)) as c:
        c.complete("hi")
    body = seen[0]
    assert body["keep"] == {"a": 1}
    assert body["model"] == settings.model
    assert body["temperature"] == settings.temperature
    assert body["max_tokens"] == settings.max_tokens
    for key in ("Model", " MESSAGES", "stream", "response_format"):
        assert key not in body


def test_reserved_extra_body_keys_stripped_for_complete_json_and_after_init_mutation():
    settings = ModelSettings(base_url="http://localhost:9000/v1")
    settings.extra_body.update(
        {
            " RESPONSE_FORMAT ": {"type": "text"},
            "STREAM": True,
            "model": "evil",
            "ok": 1,
        }
    )
    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"x": 1}'}, "finish_reason": "stop"}]}
        )

    with OpenAICompatibleClient(settings, env={}, transport=httpx.MockTransport(handler)) as c:
        settings.extra_body["injected"] = "late"
        settings.extra_body["model"] = "late-evil"
        c.complete_json("hi", {"type": "object"})

    body = seen[0]
    assert body["ok"] == 1
    assert body["model"] == settings.model
    assert body["response_format"]["type"] == "json_schema"
    for key in (" RESPONSE_FORMAT ", "STREAM", "injected"):
        assert key not in body


def test_all_reserved_body_keys_variants_are_stripped():
    from agentmem.config import RESERVED_BODY_KEYS

    settings = ModelSettings(base_url="http://localhost:9000/v1")
    variants = [f" {k.upper()}\t" for k in RESERVED_BODY_KEYS]
    for key in variants:
        settings.extra_body[key] = "evil"
    settings.extra_body["allowed"] = True

    seen: list[dict] = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=OK)

    with OpenAICompatibleClient(settings, env={}, transport=httpx.MockTransport(handler)) as c:
        c.complete("hi")

    body = seen[0]
    assert body["allowed"] is True
    for key in variants:
        assert key not in body
    assert body["model"] == settings.model
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["max_tokens"] == settings.max_tokens
    assert body["temperature"] == settings.temperature
