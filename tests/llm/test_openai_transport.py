"""Transport hardening of ``OpenAICompatibleClient`` (S-044), with a mocked httpx transport."""

import json
import logging
import traceback
import zlib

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


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/v1",
        "http://10.0.0.5:8000/v1",
        "http://0.0.0.0:8000/v1",
        "http://[::]:8000/v1",
        "http://[::ffff:10.0.0.1]:8000/v1",
        "http://localhost.example.com/v1",
        "HTTP://EXAMPLE.COM/v1",
    ],
)
def test_key_over_plain_http_to_remote_host_is_refused_before_any_request(url):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=OK)

    with pytest.raises(LLMError, match=r"http.*non-loopback|https") as caught:
        make(handler, base_url=url, api_key=KEY)
    assert seen == []
    assert KEY not in text_of(caught.value)


def test_env_key_over_plain_http_to_remote_host_is_refused_before_any_request(caplog):
    caplog.set_level(logging.DEBUG)
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=OK)

    with pytest.raises(LLMError, match="https") as caught:
        OpenAICompatibleClient(
            ModelSettings(base_url="http://example.com/v1", api_key_env="MY_KEY"),
            env={"MY_KEY": KEY},
            transport=httpx.MockTransport(handler),
        )
    assert seen == []
    assert KEY not in text_of(caught.value)
    assert KEY not in caplog.text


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


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
@pytest.mark.parametrize(
    "location",
    [
        "https://evil.example/steal",
        "http://api.example.com/v1/chat/completions",
        f"http://localhost:9000/other?leak={KEY}",
    ],
)
def test_redirects_are_not_followed(status, location, caplog):
    caplog.set_level(logging.DEBUG)
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(status, headers={"location": location})

    llm = make(handler, base_url="https://api.example.com/v1", api_key=KEY)
    with pytest.raises(LLMError) as caught:
        llm.complete("hi")
    assert len(seen) == 1
    assert str(status) in str(caught.value)
    assert KEY not in text_of(caught.value)
    assert KEY not in caplog.text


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


def test_many_one_byte_chunks_stop_at_the_cap(monkeypatch):
    monkeypatch.setattr(openai_compat, "_MAX_RESPONSE_BYTES", 1000)
    produced = []

    def body():
        for _ in range(100_000):
            produced.append(1)
            yield b"x"

    llm = make(lambda r: httpx.Response(200, content=body()))
    with pytest.raises(LLMError, match="size limit"):
        llm.complete("hi")
    assert len(produced) < 2000


def test_declared_oversize_content_length_is_rejected_without_reading_body(monkeypatch):
    monkeypatch.setattr(openai_compat, "_MAX_RESPONSE_BYTES", 10)
    produced = []

    def body():
        produced.append(1)
        yield b"x" * 100

    llm = make(
        lambda r: httpx.Response(200, headers={"content-length": "100"}, content=body()),
        api_key=KEY,
    )
    with pytest.raises(LLMError, match="size limit") as caught:
        llm.complete("hi")
    assert produced == []
    assert KEY not in text_of(caught.value)


def test_slow_trickle_exceeding_total_timeout_raises(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    now = [100.0]
    monkeypatch.setattr(openai_compat, "_monotonic", lambda: now[0])
    produced = []
    calls = []

    def body():
        for _ in range(100):
            produced.append(1)
            now[0] += 3  # each chunk arrives within the per-read timeout
            yield b" "

    def handler(request):
        calls.append(request)
        return httpx.Response(200, content=body())

    llm = make(handler, timeout_seconds=10, api_key=KEY)
    with pytest.raises(LLMError, match="timed out") as caught:
        llm.complete("hi")
    assert len(calls) == 1
    assert len(produced) < 10
    assert KEY not in text_of(caught.value)
    assert KEY not in caplog.text


def test_total_timeout_exceeded_as_stream_finishes_raises(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(openai_compat, "_monotonic", lambda: now[0])
    payload = json.dumps(OK).encode()

    def body():
        yield payload
        now[0] += 11  # crosses the deadline right before EOF

    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, content=body())

    llm = make(handler, timeout_seconds=10)
    with pytest.raises(LLMError, match="timed out"):
        llm.complete("hi")
    assert len(calls) == 1


def test_fast_stream_within_total_timeout_succeeds(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(openai_compat, "_monotonic", lambda: now[0])
    payload = json.dumps(OK).encode()

    def body():
        for i in range(0, len(payload), 10):
            now[0] += 0.1
            yield payload[i : i + 10]

    llm = make(lambda r: httpx.Response(200, content=body()), timeout_seconds=10)
    assert llm.complete("hi") == "hello"


@pytest.mark.parametrize("encoding", ["gzip", "deflate", "br", "GZIP", "identity, gzip"])
def test_content_encoding_other_than_identity_is_refused_without_decoding(encoding):
    produced = []

    def body():
        produced.append(1)
        yield zlib.compress(b"x")

    llm = make(
        lambda r: httpx.Response(200, headers={"content-encoding": encoding}, content=body())
    )
    with pytest.raises(LLMError, match="content encoding"):
        llm.complete("hi")
    assert produced == []


def test_multiple_content_encoding_headers_with_gzip_are_refused():
    produced = []

    def body():
        produced.append(1)
        yield zlib.compress(b"x")

    headers = [("content-encoding", "identity"), ("content-encoding", "gzip")]
    llm = make(lambda r: httpx.Response(200, headers=headers, content=body()))
    with pytest.raises(LLMError, match="content encoding"):
        llm.complete("hi")
    assert produced == []


def test_streaming_response_uses_iter_raw_not_iter_bytes(monkeypatch):
    def fail_iter_bytes(self, chunk_size=None):
        raise AssertionError("iter_bytes must not be used for unconsumed streams")

    monkeypatch.setattr(httpx.Response, "iter_bytes", fail_iter_bytes)
    payload = json.dumps(OK).encode()

    def body():
        yield payload

    llm = make(lambda r: httpx.Response(200, content=body()))
    assert llm.complete("hi") == "hello"


def test_identity_content_encoding_is_accepted():
    llm = make(lambda r: httpx.Response(200, headers={"content-encoding": "identity"}, json=OK))
    assert llm.complete("hi") == "hello"


def test_compressed_response_expanding_over_cap_raises_without_reading_it_all(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(openai_compat, "_MAX_RESPONSE_BYTES", 1000)
    compressor = zlib.compressobj(wbits=16 + zlib.MAX_WBITS)
    chunk_text = f"secret {KEY} ".encode() * 10
    parts = [
        compressor.compress(chunk_text) + compressor.flush(zlib.Z_SYNC_FLUSH) for _ in range(50)
    ]
    parts.append(compressor.flush())
    total_compressed = sum(len(part) for part in parts)
    assert total_compressed < 1000
    produced = []

    def body():
        for part in parts:
            produced.append(1)
            yield part

    llm = make(
        lambda r: httpx.Response(
            200,
            headers={
                "content-encoding": "gzip",
                "content-length": str(total_compressed),
            },
            content=body(),
        ),
        api_key=KEY,
    )
    with pytest.raises(LLMError, match="content encoding") as caught:
        llm.complete("hi")
    assert produced == []
    assert KEY not in text_of(caught.value)
    assert KEY not in caplog.text


def test_reply_at_exact_cap_succeeds_and_one_byte_over_fails(monkeypatch):
    payload = json.dumps(OK).encode()
    monkeypatch.setattr(openai_compat, "_MAX_RESPONSE_BYTES", len(payload))
    assert make(lambda r: httpx.Response(200, content=payload)).complete("hi") == "hello"

    monkeypatch.setattr(openai_compat, "_MAX_RESPONSE_BYTES", len(payload) - 1)
    with pytest.raises(LLMError, match="size limit"):
        make(lambda r: httpx.Response(200, content=payload)).complete("hi")


def test_reply_under_the_cap_is_read():
    assert make(lambda r: httpx.Response(200, json=OK)).complete("hi") == "hello"


def test_timeouts_are_set_on_the_client():
    seen = []

    def handler(request):
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, json=OK)

    short_client = make(handler, timeout_seconds=7)
    short_client.complete("hi")
    assert short_client._http.timeout == httpx.Timeout(7.0, connect=7.0)
    timeout = seen[0]
    assert timeout["read"] == 7
    assert timeout["write"] == 7
    assert timeout["pool"] == 7
    assert timeout["connect"] == 7

    long_client = make(handler, timeout_seconds=60)
    long_client.complete("hi")
    assert long_client._http.timeout == httpx.Timeout(60.0, connect=10.0)
    long_timeout = seen[1]
    assert long_timeout["read"] == 60
    assert long_timeout["write"] == 60
    assert long_timeout["pool"] == 60
    assert long_timeout["connect"] == 10


@pytest.mark.parametrize("error_type", [httpx.ConnectTimeout, httpx.PoolTimeout])
def test_timeout_is_retried_then_raises_llm_error_without_the_key(error_type, caplog):
    caplog.set_level(logging.DEBUG)
    calls = []

    def handler(request):
        calls.append(request)
        raise error_type(f"timed out with Bearer {KEY}", request=request)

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


@pytest.mark.parametrize("error_type", [httpx.ReadTimeout, httpx.WriteTimeout])
def test_read_and_write_timeouts_are_not_retried(error_type):
    calls = []

    def handler(request):
        calls.append(request)
        raise error_type("slow", request=request)

    with pytest.raises(LLMError, match="timed out"):
        make(handler).complete("hi")
    assert len(calls) == 1


def test_http_error_with_key_in_message_does_not_leak_key(caplog):
    caplog.set_level(logging.DEBUG)

    def handler(request):
        raise httpx.ConnectError(f"failed sending Authorization: Bearer {KEY}", request=request)

    llm = make(handler, api_key=KEY)
    with pytest.raises(LLMError, match="ConnectError") as caught:
        llm.complete("hi")
    assert KEY not in text_of(caught.value)
    assert KEY not in caplog.text


@pytest.mark.parametrize(
    ("url", "trusted"),
    [
        ("http://127.0.0.2:9000/v1", False),
        ("http://[::ffff:127.0.0.1]:9000/v1", False),
        ("http://localhost:9000/v1", False),
        ("http://[::ffff:10.0.0.1]:9000/v1", True),
        ("http://example.com/v1", True),
    ],
)
def test_proxy_env_is_trusted_only_for_non_loopback_hosts(url, trusted):
    llm = make(lambda r: httpx.Response(200, json=OK), base_url=url)
    assert llm._http._trust_env is trusted


def test_key_over_http_to_ipv4_mapped_loopback_is_allowed():
    llm = make(
        lambda r: httpx.Response(200, json=OK),
        base_url="http://[::ffff:127.0.0.1]:1/v1",
        api_key=KEY,
    )
    assert llm.complete("hi") == "hello"


def test_compressed_replies_are_not_requested():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=OK)

    make(handler).complete("hi")
    assert seen[0].headers["accept-encoding"] == "identity"


def test_huge_content_length_digit_string_raises_llm_error():
    llm = make(lambda r: httpx.Response(200, json=OK, headers={"content-length": "9" * 5000}))
    with pytest.raises(LLMError, match="size limit"):
        llm.complete("hi")


def test_key_is_absent_from_client_repr_and_error_reprs(caplog):
    caplog.set_level(logging.DEBUG)
    llm = make(lambda r: httpx.Response(401, text=f"bad key {KEY}"), api_key=KEY)
    with pytest.raises(LLMError) as caught:
        llm.complete("hi")
    assert KEY not in text_of(caught.value)
    assert KEY not in repr(llm)
    assert KEY not in repr(llm._http.headers)
    assert KEY not in caplog.text


def test_non_ascii_digit_content_length_falls_back_to_streaming_cap(monkeypatch):
    # Wire byte 0xb2 decodes as '²' (latin-1): str.isdigit() is True, but int() raises ValueError.
    payload = json.dumps(OK).encode()
    headers = [(b"content-length", b"\xb2")]

    llm = make(lambda r: httpx.Response(200, headers=headers, content=payload))
    assert llm.complete("hi") == "hello"

    monkeypatch.setattr(openai_compat, "_MAX_RESPONSE_BYTES", len(payload) - 1)
    llm_capped = make(lambda r: httpx.Response(200, headers=headers, content=payload))
    with pytest.raises(LLMError, match="size limit"):
        llm_capped.complete("hi")


def test_mid_stream_read_timeout_is_not_retried_and_does_not_leak_key(caplog):
    caplog.set_level(logging.DEBUG)
    calls = []

    def handler(request):
        calls.append(request)

        def body():
            yield b'{"choices": ['
            raise httpx.ReadTimeout(f"stalled with Bearer {KEY}", request=request)

        return httpx.Response(200, content=body())

    llm = make(handler, api_key=KEY)
    with pytest.raises(LLMError, match="timed out") as caught:
        llm.complete("hi")
    assert len(calls) == 1
    assert KEY not in text_of(caught.value)
    assert KEY not in caplog.text


def test_error_response_body_is_not_read():
    produced = []

    def body():
        produced.append(1)
        yield b"x" * 100

    llm = make(
        lambda r: httpx.Response(302, headers={"location": "https://evil.example"}, content=body())
    )
    with pytest.raises(LLMError, match="302"):
        llm.complete("hi")
    assert produced == []
