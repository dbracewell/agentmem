"""Additional edge-case verification for S-007 (structured_output with json_object retry)."""

import json
import logging
import traceback

import httpx
import pytest

from agentmem.config import ConfigError, ModelSettings, Settings, load_settings
from agentmem.llm.base import LLMError, LLMReplyError, LLMTokenLimitError
from agentmem.llm.openai_compat import OpenAICompatibleClient

KEY = "sk-s007-SECRET-789"
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
OK = {"choices": [{"message": {"content": '{"a": 1}'}, "finish_reason": "stop"}]}


def _make(responses, **settings):
    seen: list[dict] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return queue.pop(0)

    settings.setdefault("base_url", "http://localhost:9000/v1")
    client = OpenAICompatibleClient(
        ModelSettings(**settings),
        env={},
        transport=httpx.MockTransport(handler),
    )
    return client, seen


def test_default_off_request_body_is_exact_and_ignores_422():
    client, seen = _make(
        [httpx.Response(200, json=OK), httpx.Response(422, json={"error": "bad"})],
        model="local-7b",
        max_tokens=128,
        temperature=0.2,
        extra_body={"top_k": 5},
    )
    assert client.complete_json("hi", SCHEMA, max_tokens=64) == {"a": 1}
    assert seen[0] == {
        "top_k": 5,
        "model": "local-7b",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 128,
        "temperature": 0.2,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": SCHEMA},
        },
    }
    with pytest.raises(LLMError, match="HTTP 422"):
        client.complete_json("hi", SCHEMA)
    assert len(seen) == 2


def test_retry_changes_only_response_format_to_json_object():
    client, seen = _make(
        [httpx.Response(400, json={"error": "unsupported"}), httpx.Response(200, json=OK)],
        model="local-7b",
        max_tokens=128,
        temperature=0.2,
        extra_body={"top_k": 5},
        structured_output="json_schema",
    )
    assert client.complete_json("hi", SCHEMA, max_tokens=64) == {"a": 1}
    assert len(seen) == 2
    assert seen[1] == {**seen[0], "response_format": {"type": "json_object"}}


@pytest.mark.parametrize(("first", "second"), [(422, 422), (400, 500)])
def test_second_failure_raises_without_retry_or_secret_leak(first, second, caplog):
    caplog.set_level(logging.DEBUG)
    client, seen = _make(
        [
            httpx.Response(first, text=f"reject {KEY}"),
            httpx.Response(second, text=f"still bad {KEY}"),
            httpx.Response(200, json=OK),
        ],
        api_key=KEY,
        structured_output="json_schema",
    )
    with pytest.raises(LLMError, match=f"HTTP {second}") as caught:
        client.complete_json("hi", SCHEMA)
    assert len(seen) == 2
    assert [body["response_format"]["type"] for body in seen] == ["json_schema", "json_object"]
    error_text = "".join(traceback.format_exception(caught.value))
    assert KEY not in error_text
    assert KEY not in caplog.text


def test_invalid_json_and_truncated_retry_are_not_retried():
    client, seen = _make(
        [httpx.Response(200, json={"choices": [{"message": {"content": "not json"}}]})],
        structured_output="json_schema",
    )
    with pytest.raises(LLMReplyError):
        client.complete_json("hi", SCHEMA)
    assert len(seen) == 1

    client, seen = _make(
        [
            httpx.Response(400, json={"error": "no"}),
            httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"a": '}, "finish_reason": "length"}]},
            ),
        ],
        max_tokens=200,
        structured_output="json_schema",
    )
    with pytest.raises(LLMTokenLimitError, match=r"max_tokens \(200\)"):
        client.complete_json("hi", SCHEMA, max_tokens=50)
    assert len(seen) == 2


def test_structured_output_inherits_overrides_env_and_changes_hash(tmp_path):
    cfg = tmp_path / "agentmem.toml"
    cfg.write_text(
        "[models.extraction]\n"
        'model = "small"\n'
        'structured_output = "json_schema"\n'
        "[models.judge]\n"
        'structured_output = "off"\n'
        "[models.frontier]\n"
        'model = "big"\n'
    )
    settings = load_settings(cfg, env={})
    assert settings.models.extraction.structured_output == "json_schema"
    assert settings.models.gardener.structured_output == "json_schema"
    assert settings.models.synthesis.structured_output == "json_schema"
    assert settings.models.frontier is not None
    assert settings.models.frontier.structured_output == "json_schema"
    assert settings.models.judge.structured_output == "off"

    env_settings = load_settings(
        env={"AGENTMEM_MODELS__EXTRACTION__STRUCTURED_OUTPUT": "json_schema"}
    )
    assert env_settings.models.extraction.structured_output == "json_schema"
    assert env_settings.config_hash() != Settings().config_hash()


@pytest.mark.parametrize("bad_value", ["json_object", "", True, 1])
def test_other_invalid_structured_output_values_fail_validation(bad_value):
    with pytest.raises(ConfigError):
        load_settings(
            env={},
            overrides={"models": {"extraction": {"structured_output": bad_value}}},
        )
