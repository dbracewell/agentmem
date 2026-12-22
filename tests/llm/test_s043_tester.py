"""Tester edge-case checks for S-043 (request settings, 429 retries, usage)."""

import json
import logging
import traceback
from pathlib import Path

import httpx
import pytest

from agentmem.config import (
    ConfigError,
    ModelSettings,
    TieringMode,
    load_settings,
    model_endpoints,
)
from agentmem.llm.base import LLMError, LLMQuotaError, LLMRateLimitError
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.llm.usage import Usage

KEY = "sk-s043-SECRET-key"
TEXT = "s043-REPLY-BODY-marker"
OK = {"choices": [{"message": {"content": '{"ok": true}'}}]}
ROOT = Path(__file__).resolve().parents[2]


def _client(handler, **settings) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        ModelSettings(api_key=KEY, **settings),
        env={},
        transport=httpx.MockTransport(handler),
    )


def test_complete_json_with_max_completion_tokens_and_no_temperature():
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=OK)

    with _client(
        handler,
        max_tokens=16,
        max_tokens_field="max_completion_tokens",
        send_temperature=False,
    ) as client:
        result = client.complete_json("hi", {"type": "object"}, max_tokens=64)

    assert result == {"ok": True}
    assert seen[0]["max_completion_tokens"] == 64
    assert "max_tokens" not in seen[0]
    assert "temperature" not in seen[0]
    assert "response_format" in seen[0]


@pytest.mark.parametrize(
    "bad_key",
    ["max_completion_tokens", "Max_Completion_Tokens", " max_completion_tokens "],
)
def test_extra_body_rejects_max_completion_tokens_normalised(bad_key: str):
    with pytest.raises(ConfigError, match=bad_key.strip()):
        load_settings(
            env={},
            overrides={"models": {"extraction": {"extra_body": {bad_key: 123}}}},
        )


def test_client_strips_max_completion_tokens_if_validation_bypassed():
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=OK)

    settings = ModelSettings.model_construct(
        base_url="http://localhost:8080/v1",
        model="m",
        api_key=None,
        api_key_env=None,
        timeout_seconds=10.0,
        max_tokens=32,
        temperature=0.0,
        max_tokens_field="max_tokens",
        send_temperature=True,
        rate_limit_retries=0,
        extra_body={"Max_Completion_Tokens": 999, "ok_key": 1},
        structured_output="off",
    )
    with OpenAICompatibleClient(settings, env={}, transport=httpx.MockTransport(handler)) as client:
        client.complete("hi")

    assert seen[0]["max_tokens"] == 32
    assert seen[0]["ok_key"] == 1
    assert "Max_Completion_Tokens" not in seen[0]
    assert "max_completion_tokens" not in seen[0]


def test_toml_inheritance_for_synthesis_and_frontier_endpoints(tmp_path: Path):
    cfg = tmp_path / "agentmem.toml"
    cfg.write_text(
        "[models.extraction]\n"
        'base_url = "http://localhost:8080/v1"\n'
        'model = "small"\n'
        'max_tokens_field = "max_completion_tokens"\n'
        "send_temperature = false\n"
        "rate_limit_retries = 3\n"
        "[models.synthesis]\n"
        'base_url = "http://localhost:8082/v1"\n'
        "[models.frontier]\n"
        'base_url = "https://frontier.example/v1"\n'
        'model = "big"\n'
    )
    settings = load_settings(cfg, env={})
    models = settings.models
    assert models.gardener.max_tokens_field == "max_completion_tokens"
    assert models.gardener.send_temperature is False
    assert models.synthesis.max_tokens_field == "max_tokens"
    assert models.synthesis.send_temperature is True
    assert models.synthesis.rate_limit_retries == 3
    assert models.frontier is not None
    assert models.frontier.max_tokens_field == "max_tokens"
    assert models.frontier.send_temperature is True
    assert models.frontier.rate_limit_retries == 3

    endpoints = model_endpoints(settings)
    assert endpoints["frontier"]["max_tokens_field"] == "max_tokens"
    assert endpoints["frontier"]["send_temperature"] is True
    assert endpoints["synthesis"]["max_tokens_field"] == "max_tokens"
    assert endpoints["synthesis"]["send_temperature"] is True


def test_429_followed_by_quota_error_stops_without_further_retry(waits: list[float]):
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"retry-after": "2"}, text=TEXT)
        return httpx.Response(
            429,
            json={"error": {"code": "insufficient_quota", "message": f"{TEXT} {KEY}"}},
        )

    with _client(handler, rate_limit_retries=5) as client:
        with pytest.raises(LLMQuotaError):
            client.complete("hi")
        assert client.usage() == Usage(calls=1, failed_calls=1)

    assert calls == 2
    assert waits == [2.0]


def test_429_body_exact_64_kib_boundary_and_invalid_utf8():
    prefix = b'{"error":{"code":"insufficient_quota"},"pad":"'
    suffix = b'"}'
    exact_pad = b"a" * (64 * 1024 - len(prefix) - len(suffix))
    exact_body = prefix + exact_pad + suffix
    assert len(exact_body) == 64 * 1024

    with _client(
        lambda _r: httpx.Response(429, content=exact_body), rate_limit_retries=0
    ) as client:
        with pytest.raises(LLMQuotaError):
            client.complete("hi")

    over_body = prefix + exact_pad + b"b" + suffix
    assert len(over_body) == 64 * 1024 + 1
    with _client(lambda _r: httpx.Response(429, content=over_body), rate_limit_retries=0) as client:
        with pytest.raises(LLMRateLimitError):
            client.complete("hi")

    with _client(
        lambda _r: httpx.Response(429, content=b"\xff\xfe\xfd"), rate_limit_retries=0
    ) as client:
        with pytest.raises(LLMRateLimitError):
            client.complete("hi")


def test_broken_429_body_leaks_no_key_or_text(caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.DEBUG)

    def body():
        yield f'{{"error":{TEXT}'.encode()
        raise httpx.ReadError(f"Bearer {KEY} {TEXT}")

    with _client(lambda _r: httpx.Response(429, content=body()), rate_limit_retries=1) as client:
        with pytest.raises(LLMError) as caught:
            client.complete("hi")

    rendered = "".join(traceback.format_exception(caught.value)) + caplog.text
    assert KEY not in rendered
    assert TEXT not in rendered


def test_retry_after_mixed_with_backoff_and_large_retry_count(waits: list[float]):
    responses = [
        httpx.Response(429, headers={"retry-after": "3"}, text=TEXT),
        httpx.Response(429, headers={"retry-after": "bad"}, text=TEXT),
        httpx.Response(200, json=OK),
    ]
    queue = list(responses)

    with _client(lambda _r: queue.pop(0), rate_limit_retries=5) as client:
        assert client.complete("hi") == '{"ok": true}'
    assert waits == [3.0, 2.0]

    waits.clear()
    with _client(lambda _r: httpx.Response(429, text=TEXT), rate_limit_retries=20) as client:
        with pytest.raises(LLMRateLimitError):
            client.complete("hi")
    assert len(waits) == 20
    assert max(waits) == 60.0
    assert waits[-1] == 60.0


def test_reply_with_omitted_usage_key_is_accepted():
    body = {"choices": [{"message": {"content": "ok"}}], "model": "m-plain"}
    assert "usage" not in body

    with _client(lambda _r: httpx.Response(200, json=body)) as client:
        assert client.complete("hi") == "ok"
        assert client.usage() == Usage(calls=1, calls_without_usage=1, model_replies={"m-plain": 1})


def test_usage_arithmetic_and_malformed_detail_fields():
    with pytest.raises(TypeError):
        _ = Usage() + 1  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = Usage() - "x"  # type: ignore[operator]

    a = Usage(calls=2, prompt_tokens=10, model_replies={"m": 2, "n": 1})
    b = Usage(calls=1, prompt_tokens=4, model_replies={"m": 2})
    diff = a - b
    assert diff == Usage(calls=1, prompt_tokens=6, model_replies={"n": 1})
    assert diff.models == ("n",)

    bad_details = {
        "prompt_tokens": 5,
        "completion_tokens": 3,
        "completion_tokens_details": {"reasoning_tokens": True},
        "prompt_tokens_details": ["not", "a", "dict"],
    }
    huge_tokens = {"prompt_tokens": 10**12 + 1, "completion_tokens": 1}
    replies = iter(
        [
            {"choices": [{"message": {"content": "1"}}], "usage": bad_details, "model": "\n\t\r"},
            {"choices": [{"message": {"content": "2"}}], "usage": huge_tokens, "model": "m"},
            {"choices": [{"message": {"content": "3"}}], "usage": bad_details, "model": "m"},
        ]
    )
    with _client(lambda _r: httpx.Response(200, json=next(replies))) as client:
        for _ in range(3):
            client.complete("x")
        usage = client.usage()

    assert usage == Usage(
        calls=3,
        failed_calls=0,
        prompt_tokens=10,
        completion_tokens=6,
        reasoning_tokens=0,
        cached_tokens=0,
        calls_without_usage=1,
        model_replies={"m": 2},
    )


def test_router_usage_for_tiered_and_frontier_only():
    usage_reply = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 2},
    }
    small_ext = _client(lambda _r: httpx.Response(200, json=usage_reply))
    small_gar = _client(lambda _r: httpx.Response(200, json=usage_reply))
    large = _client(lambda _r: httpx.Response(200, json=usage_reply))

    small_ext.complete("a")
    large.complete("b")

    tiered = ModelRouter(
        TieringMode.TIERED,
        small={TaskClass.EXTRACTION: small_ext, TaskClass.GARDENER: small_gar},
        large=large,
    )
    tiered_usage = tiered.usage()
    assert set(tiered_usage) == {"extraction", "gardener", "synthesis"}
    assert tiered_usage["extraction"].prompt_tokens == 7
    assert tiered_usage["gardener"] == Usage()
    assert tiered_usage["synthesis"].prompt_tokens == 7

    frontier_only = ModelRouter(TieringMode.FRONTIER_ONLY, large=large)
    frontier_usage = frontier_only.usage()
    assert set(frontier_usage) == {"extraction", "gardener", "synthesis"}
    assert all(u.prompt_tokens == 7 for u in frontier_usage.values())


def test_example_toml_implicit_loads_new_request_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    example = ROOT / "agentmem.example.toml"
    (tmp_path / "agentmem.toml").write_text(example.read_text())
    monkeypatch.chdir(tmp_path)
    settings = load_settings(env={})
    for name in ("extraction", "gardener", "synthesis", "judge"):
        model = getattr(settings.models, name)
        assert model.max_tokens_field == "max_tokens"
        assert model.send_temperature is True
        assert model.rate_limit_retries == 5
