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
