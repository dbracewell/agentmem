"""Optional json_schema structured output with one json_object retry (S-007, ADR-0009 §6)."""

import json

import httpx
import pytest

from agentmem.config import ModelSettings
from agentmem.llm.base import LLMError
from agentmem.llm.openai_compat import OpenAICompatibleClient

SCHEMA = {"type": "object"}
OK = {"choices": [{"message": {"content": '{"a": 1}'}, "finish_reason": "stop"}]}


def make(statuses, **settings):
    seen: list[dict] = []
    queue = list(statuses)

    def handler(request):
        seen.append(json.loads(request.content))
        status = queue.pop(0)
        return httpx.Response(status, json=OK if status == 200 else {"error": "no"})

    client = OpenAICompatibleClient(
        ModelSettings(base_url="http://localhost:9000/v1", **settings),
        env={},
        transport=httpx.MockTransport(handler),
    )
    return client, seen


def test_default_is_off_and_request_is_unchanged():
    assert ModelSettings().structured_output == "off"
    client, seen = make([200])
    assert client.complete_json("hi", SCHEMA) == {"a": 1}
    assert seen[0]["response_format"]["type"] == "json_schema"


def test_off_does_not_retry_on_400():
    client, seen = make([400, 200])
    with pytest.raises(LLMError):
        client.complete_json("hi", SCHEMA)
    assert len(seen) == 1


@pytest.mark.parametrize("status", [400, 422])
def test_json_schema_retries_once_with_json_object(status):
    client, seen = make([status, 200], structured_output="json_schema")
    assert client.complete_json("hi", SCHEMA) == {"a": 1}
    assert [b["response_format"]["type"] for b in seen] == ["json_schema", "json_object"]


def test_second_failure_raises_without_a_loop():
    client, seen = make([400, 400, 200], structured_output="json_schema")
    with pytest.raises(LLMError):
        client.complete_json("hi", SCHEMA)
    assert len(seen) == 2


def test_other_statuses_are_not_retried():
    client, seen = make([500, 200], structured_output="json_schema")
    with pytest.raises(LLMError):
        client.complete_json("hi", SCHEMA)
    assert len(seen) == 1


def test_invalid_setting_fails_validation():
    with pytest.raises(ValueError):
        ModelSettings(structured_output="xml")  # type: ignore[arg-type]
