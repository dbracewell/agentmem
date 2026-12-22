"""Per-model request settings (S-043, ADR-0017 §1)."""

import httpx
import pytest

from agentmem.config import ConfigError, load_settings, model_endpoints
from agentmem.llm.openai_compat import OpenAICompatibleClient

OK = {"choices": [{"message": {"content": "ok"}}]}


def sent_body(**settings) -> bytes:
    from agentmem.config import ModelSettings

    seen: list[bytes] = []

    def handler(request):
        seen.append(request.content)
        return httpx.Response(200, json=OK)

    with OpenAICompatibleClient(
        ModelSettings(model="m", max_tokens=9, **settings),
        env={},
        transport=httpx.MockTransport(handler),
    ) as client:
        client.complete("hi")
    return seen[0]


def test_default_body_is_byte_for_byte_unchanged():
    assert sent_body() == (
        b'{"model":"m","messages":[{"role":"user","content":"hi"}],'
        b'"max_tokens":9,"temperature":0.0}'
    )


def test_max_tokens_field():
    assert sent_body(max_tokens_field="max_completion_tokens") == (
        b'{"model":"m","messages":[{"role":"user","content":"hi"}],'
        b'"max_completion_tokens":9,"temperature":0.0}'
    )


def test_send_temperature_off():
    assert sent_body(send_temperature=False) == (
        b'{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":9}'
    )


def test_both_settings_together():
    assert sent_body(max_tokens_field="max_completion_tokens", send_temperature=False) == (
        b'{"model":"m","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":9}'
    )


def test_settings_are_inherited_on_the_same_endpoint_only():
    env = {
        "AGENTMEM_MODELS__EXTRACTION__MAX_TOKENS_FIELD": "max_completion_tokens",
        "AGENTMEM_MODELS__EXTRACTION__SEND_TEMPERATURE": "false",
        "AGENTMEM_MODELS__EXTRACTION__RATE_LIMIT_RETRIES": "2",
        "AGENTMEM_MODELS__JUDGE__BASE_URL": "https://judge.example/v1",
    }
    settings = load_settings(env=env)
    models = settings.models
    assert models.gardener.max_tokens_field == "max_completion_tokens"
    assert models.gardener.send_temperature is False
    assert models.judge.max_tokens_field == "max_tokens"
    assert models.judge.send_temperature is True
    assert models.judge.rate_limit_retries == 2

    endpoints = model_endpoints(settings)
    assert endpoints["gardener"]["max_tokens_field"] == "max_completion_tokens"
    assert endpoints["gardener"]["send_temperature"] is False
    assert endpoints["judge"]["max_tokens_field"] == "max_tokens"
    assert endpoints["judge"]["send_temperature"] is True


@pytest.mark.parametrize(
    "extraction",
    [
        {"extra_body": {"max_completion_tokens": 1}},
        {"max_tokens_field": "max_output_tokens"},
        {"rate_limit_retries": -1},
    ],
)
def test_invalid_settings_are_rejected(extraction):
    with pytest.raises(ConfigError):
        load_settings(env={}, overrides={"models": {"extraction": extraction}})
