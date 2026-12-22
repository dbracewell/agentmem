"""HTTP 429 retries and quota errors (S-043, ADR-0017 §2)."""

import logging
import traceback

import httpx
import pytest

from agentmem.config import ModelSettings
from agentmem.llm import openai_compat
from agentmem.llm.base import LLMError, LLMQuotaError, LLMRateLimitError
from agentmem.llm.openai_compat import OpenAICompatibleClient

KEY = "sk-rate-SECRET-123"
TEXT = "REPLY-TEXT-marker"
OK = {"choices": [{"message": {"content": "ok"}}]}
QUOTA = {"error": {"code": "insufficient_quota", "message": TEXT}}


def make(handler, **settings):
    return OpenAICompatibleClient(
        ModelSettings(api_key=KEY, **settings), env={}, transport=httpx.MockTransport(handler)
    )


def scripted(*responses):
    """A handler that answers with ``responses`` in order, repeating the last."""
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        status, kwargs = responses[min(len(seen), len(responses)) - 1]
        return httpx.Response(status, **kwargs)

    return seen, handler


def limited(**kwargs):
    return 429, kwargs or {"text": TEXT}


def test_retries_until_success(waits):
    seen, handler = scripted(limited(), limited(), (200, {"json": OK}))
    assert make(handler).complete("hi") == "ok"
    assert len(seen) == 3
    assert waits == [1.0, 2.0]


@pytest.mark.parametrize("retries", [0, 1, 5])
def test_exhausted_retries_raise_rate_limit_error(waits, retries):
    seen, handler = scripted(limited())
    with pytest.raises(LLMRateLimitError):
        make(handler, rate_limit_retries=retries).complete("hi")
    assert len(seen) == retries + 1
    assert len(waits) == retries


def test_backoff_is_capped_at_60_seconds(waits):
    _, handler = scripted(limited())
    with pytest.raises(LLMRateLimitError):
        make(handler, rate_limit_retries=9).complete("hi")
    assert waits == [1, 2, 4, 8, 16, 32, 60, 60, 60]


@pytest.mark.parametrize(
    ("header", "wait"),
    [
        ("7", 7.0),
        ("0.5", 0.5),
        ("0", 0.0),
        ("3600", 60.0),
        ("9" * 5000, 60.0),
        ("Wed, 21 Oct 2026 07:28:00 GMT", 1.0),
        ("-5", 1.0),
        ("nan", 1.0),
        ("", 1.0),
    ],
)
def test_retry_after(waits, header, wait):
    _, handler = scripted(limited(headers={"retry-after": header}), (200, {"json": OK}))
    make(handler).complete("hi")
    assert waits == [wait]


@pytest.mark.parametrize("retries", [0, 5])
def test_quota_error_is_not_retried(waits, retries):
    seen, handler = scripted(limited(json=QUOTA))
    with pytest.raises(LLMQuotaError):
        make(handler, rate_limit_retries=retries).complete_json("hi", {"type": "object"})
    assert len(seen) == 1
    assert waits == []


@pytest.mark.parametrize(
    "content",
    [b"not json", b"[1]", b'{"error": "insufficient_quota"}', b"[" * 60_000, b""],
)
def test_other_429_bodies_are_rate_limits(content):
    _, handler = scripted(limited(content=content))
    with pytest.raises(LLMRateLimitError):
        make(handler, rate_limit_retries=0).complete("hi")


def test_at_most_64_kib_of_the_429_body_is_read():
    produced = []

    def body():
        for _ in range(10_000):
            produced.append(1)
            yield b" " * 1024

    llm = make(lambda r: httpx.Response(429, content=body()), rate_limit_retries=0)
    with pytest.raises(LLMRateLimitError):
        llm.complete("hi")
    assert len(produced) == 65


def test_encoded_429_body_is_not_read():
    produced = []

    def body():
        produced.append(1)
        yield b"x"

    llm = make(
        lambda r: httpx.Response(429, headers={"content-encoding": "gzip"}, content=body()),
        rate_limit_retries=0,
    )
    with pytest.raises(LLMRateLimitError):
        llm.complete("hi")
    assert produced == []


def test_broken_429_body_is_still_a_rate_limit():
    def body():
        yield b'{"error"'
        raise httpx.ReadError(f"Bearer {KEY}")

    llm = make(lambda r: httpx.Response(429, content=body()), rate_limit_retries=0)
    with pytest.raises(LLMRateLimitError):
        llm.complete("hi")


def test_slow_429_body_stops_at_the_deadline(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(openai_compat, "_monotonic", lambda: now[0])
    produced = []

    def body():
        for _ in range(100):
            produced.append(1)
            now[0] += 3
            yield b" "

    llm = make(
        lambda r: httpx.Response(429, content=body()), timeout_seconds=10, rate_limit_retries=0
    )
    with pytest.raises(LLMRateLimitError):
        llm.complete("hi")
    assert len(produced) < 10


@pytest.mark.parametrize(
    "response",
    [
        limited(text=f"{TEXT} {KEY}", headers={"retry-after": f"{TEXT}"}),
        limited(json={"error": {"code": "insufficient_quota", "message": f"{TEXT} {KEY}"}}),
    ],
)
def test_no_key_or_reply_text_in_errors_or_logs(response, caplog):
    caplog.set_level(logging.DEBUG)
    _, handler = scripted(response)
    with pytest.raises(LLMError) as caught:
        make(handler, rate_limit_retries=2).complete("hi")
    text = "".join(traceback.format_exception(caught.value)) + caplog.text
    assert KEY not in text
    assert TEXT not in text
