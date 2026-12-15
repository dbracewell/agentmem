"""Transport hardening of ``OpenAICompatibleClient`` (S-044), with a mocked httpx transport."""

import logging
import traceback

import httpx
import pytest

from agentmem.config import ModelSettings
from agentmem.llm import openai_compat
from agentmem.llm.base import LLMError
from agentmem.llm.openai_compat import OpenAICompatibleClient

KEY = "sk-transport-SECRET-123"
OK = {"choices": [{"message": {"content": "hello"}}]}


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(openai_compat, "_BACKOFF_SECONDS", 0)


def make(handler, **settings):
    settings.setdefault("base_url", "http://localhost:9000/v1")
    return OpenAICompatibleClient(
        ModelSettings(**settings), env={}, transport=httpx.MockTransport(handler)
    )


def text_of(error):
    return "".join(traceback.format_exception(error)) + str(error) + repr(error)


@pytest.mark.parametrize("url", ["http://example.com/v1", "http://10.0.0.5:8000/v1"])
def test_key_over_plain_http_to_remote_host_is_refused_before_any_request(url):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=OK)

    with pytest.raises(LLMError) as caught:
        make(handler, base_url=url, api_key=KEY)
    assert seen == []
    assert KEY not in text_of(caught.value)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:9000/v1",
        "http://127.0.0.1:9000/v1",
        "http://127.0.0.2:9000/v1",
        "http://[::1]:9000/v1",
        "https://example.com/v1",
    ],
)
def test_key_is_allowed_on_loopback_http_and_on_https(url):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=OK)

    assert make(handler, base_url=url, api_key=KEY).complete("hi") == "hello"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"


def test_plain_http_to_remote_host_without_key_is_allowed():
    assert make(lambda r: httpx.Response(200, json=OK), base_url="http://example.com/v1").complete(
        "hi"
    )


@pytest.mark.parametrize("location", ["https://evil.example/steal", "http://localhost:9000/other"])
def test_redirects_are_not_followed(location):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(307, headers={"location": location})

    llm = make(handler, base_url="https://api.example.com/v1", api_key=KEY)
    with pytest.raises(LLMError) as caught:
        llm.complete("hi")
    assert len(seen) == 1
    assert "307" in str(caught.value)
    assert KEY not in text_of(caught.value)


def test_response_over_the_cap_raises_without_reading_it_all(monkeypatch):
    monkeypatch.setattr(openai_compat, "_MAX_RESPONSE_BYTES", 1000)
    produced = []

    def body():
        for _ in range(10_000):
            produced.append(1)
            yield b"x" * 100

    llm = make(lambda r: httpx.Response(200, content=body()))
    with pytest.raises(LLMError, match="size limit"):
        llm.complete("hi")
    assert len(produced) < 20


def test_declared_oversize_content_length_is_rejected(monkeypatch):
    monkeypatch.setattr(openai_compat, "_MAX_RESPONSE_BYTES", 10)
    llm = make(lambda r: httpx.Response(200, json=OK))
    with pytest.raises(LLMError, match="size limit"):
        llm.complete("hi")


def test_reply_under_the_cap_is_read():
    assert make(lambda r: httpx.Response(200, json=OK)).complete("hi") == "hello"


def test_timeouts_are_set_on_the_client():
    seen = []

    def handler(request):
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, json=OK)

    make(handler, timeout_seconds=7).complete("hi")
    timeout = seen[0]
    assert timeout["read"] == 7
    assert timeout["write"] == 7
    assert timeout["pool"] == 7
    assert 0 < timeout["connect"] <= 10


def test_timeout_is_retried_then_raises_llm_error_without_the_key(caplog):
    caplog.set_level(logging.DEBUG)
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ConnectTimeout(f"timed out with Bearer {KEY}", request=request)

    llm = make(handler, api_key=KEY)
    with pytest.raises(LLMError, match="timed out") as caught:
        llm.complete("hi")
    assert len(calls) == openai_compat._RETRIES + 1
    assert KEY not in text_of(caught.value)
    assert KEY not in caplog.text


def test_timeout_then_success_returns_the_reply():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ConnectTimeout("slow", request=request)
        return httpx.Response(200, json=OK)

    assert make(handler).complete("hi") == "hello"
    assert len(calls) == 2


def test_read_timeout_is_not_retried():
    calls = []

    def handler(request):
        calls.append(request)
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMError, match="timed out"):
        make(handler).complete("hi")
    assert len(calls) == 1


def test_key_is_absent_from_client_repr_and_error_reprs(caplog):
    caplog.set_level(logging.DEBUG)
    llm = make(lambda r: httpx.Response(401, text=f"bad key {KEY}"), api_key=KEY)
    with pytest.raises(LLMError) as caught:
        llm.complete("hi")
    assert KEY not in text_of(caught.value)
    assert KEY not in repr(llm)
    assert KEY not in repr(llm._http.headers)
    assert KEY not in caplog.text
