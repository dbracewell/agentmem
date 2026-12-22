"""``LLMClient`` over an OpenAI-compatible ``/chat/completions`` endpoint (ADR-0003).

Works with ``llama-server``, Ollama and compatible gateways. Error messages are built only from
fixed text, status codes and exception class names: request headers, server replies and the
underlying exception messages can all carry the API key.
"""

import copy
import json
import logging
import os
import re
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Any, NamedTuple, Self

import httpx

from agentmem.config import RESERVED_BODY_KEYS, ModelSettings
from agentmem.llm.base import (
    LLMError,
    LLMQuotaError,
    LLMRateLimitError,
    LLMReplyError,
    LLMTokenLimitError,
    extract_json_object,
)
from agentmem.llm.usage import Usage
from agentmem.netutil import is_loopback_host

_log = logging.getLogger(__name__)

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_CONNECT_TIMEOUT = 10.0
_RETRIES = 2
_BACKOFF_SECONDS = 0.1
_monotonic = time.monotonic  # replaceable in tests
_sleep = time.sleep  # replaceable in tests (waits after HTTP 429)
_MAX_RETRY_WAIT = 60.0
_MAX_ERROR_BYTES = 64 * 1024
_RETRY_AFTER = re.compile(r"[0-9]+(\.[0-9]+)?")
_MAX_MODEL_NAME = 100
_MAX_MODEL_NAMES = 16
_MAX_TOKEN_COUNT = 10**12


class OpenAICompatibleClient:
    """One model on one endpoint.

    ``env`` (default ``os.environ``) is where ``settings.api_key_env`` is looked up.
    ``transport`` replaces the network, for tests.
    """

    def __init__(
        self,
        settings: ModelSettings,
        *,
        env: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        url = _endpoint(settings.base_url)
        key = _api_key(settings, os.environ if env is None else env)
        self._url = url
        self._model = settings.model
        self._timeout = float(settings.timeout_seconds)
        self._max_tokens = settings.max_tokens
        self._temperature = settings.temperature
        self._max_tokens_field = settings.max_tokens_field
        self._send_temperature = settings.send_temperature
        self._rate_limit_retries = settings.rate_limit_retries
        self._key = key
        self._usage = Usage()
        self._usage_lock = threading.Lock()
        self._retry_json_object = settings.structured_output == "json_schema"
        # Reserved keys (stream included: the client reads one JSON reply) never go out, even if
        # the settings dict was changed after validation.
        self._extra_body = {
            k: copy.deepcopy(v)
            for k, v in settings.extra_body.items()
            if str(k).strip().lower() not in RESERVED_BODY_KEYS
        }
        loopback = is_loopback_host(url.host)
        if key and url.scheme != "https" and not loopback:
            raise LLMError(
                "refusing to send an API key over plain http to a non-loopback host; "
                "use an https base_url"
            )
        headers = {"Accept-Encoding": "identity"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        self._http = httpx.Client(
            headers=headers,
            timeout=httpx.Timeout(
                settings.timeout_seconds, connect=min(settings.timeout_seconds, _CONNECT_TIMEOUT)
            ),
            follow_redirects=False,
            transport=transport,
            # A local model server must not be reached through HTTP_PROXY.
            trust_env=not loopback,
        )

    @property
    def model_id(self) -> str:
        return self._model

    def complete(self, prompt: str, *, max_tokens: int | None = None) -> str:
        return self._chat(prompt, max_tokens)

    def complete_json(
        self, prompt: str, schema: Mapping[str, Any], *, max_tokens: int | None = None
    ) -> dict[str, Any]:
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": dict(schema)},
        }
        try:
            reply = self._request(prompt, max_tokens, response_format=response_format)
        except _HTTPStatusError as error:
            if not (self._retry_json_object and error.status in (400, 422)):
                raise
            # One retry only: a second failure propagates as LLMError.
            reply = self._request(prompt, max_tokens, response_format={"type": "json_object"})
        try:
            return extract_json_object(reply.text)
        except LLMReplyError:
            if reply.finish_reason == "length":
                raise LLMTokenLimitError(
                    _limit_message(max(max_tokens or 0, self._max_tokens))
                ) from None
            raise

    def usage(self) -> Usage:
        """A copy of the calls and tokens used so far."""
        with self._usage_lock:
            return self._usage + Usage()

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _chat(self, prompt: str, max_tokens: int | None, **extra: Any) -> str:
        return self._request(prompt, max_tokens, **extra).text

    def _request(self, prompt: str, max_tokens: int | None, **extra: Any) -> "_Reply":
        budget = max(max_tokens or 0, self._max_tokens)
        body = {
            # extra_body first: the client's own keys below always win.
            **self._extra_body,
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            self._max_tokens_field: budget,
            **({"temperature": self._temperature} if self._send_temperature else {}),
            **extra,
        }
        answered: Usage | None = None
        failed = True
        try:
            data = self._exchange(body)
            # Before reading the answer: a reply without a usable one still cost tokens.
            answered = _read_usage(data, self._key)
            reply = _read_reply(data, budget)
            failed = False
        finally:
            call = Usage(calls=1, failed_calls=int(failed))
            with self._usage_lock:
                self._usage += call if answered is None else call + self._capped(answered)
        if reply.finish_reason == "length":
            _log.warning("the model reply was cut off at max_tokens (%d)", budget)
        return reply

    def _capped(self, answered: Usage) -> Usage:
        """``answered`` without a new model name once enough distinct ones are recorded."""
        seen = self._usage.model_replies
        if len(seen) < _MAX_MODEL_NAMES or all(name in seen for name in answered.model_replies):
            return answered
        return replace(answered, model_replies={})

    def _exchange(self, body: dict[str, Any]) -> bytes:
        """Post ``body``, waiting out HTTP 429, and return the body of a successful reply."""
        retries = 0
        while True:
            status, data, retry_after = self._post_once_connected(body)
            if status != 429:
                break
            if _is_quota_error(data):
                raise LLMQuotaError()
            if retries >= self._rate_limit_retries:
                raise LLMRateLimitError()
            delay = _retry_delay(retry_after, retries)
            _log.warning("the model server returned HTTP 429; retrying in %.1f s", delay)
            _sleep(delay)
            retries += 1
        if not 200 <= status < 300:
            raise _HTTPStatusError(status)
        return data

    def _post_once_connected(self, body: dict[str, Any]) -> tuple[int, bytes, str]:
        """``_post``, retrying a connection that never got as far as sending the request."""
        for attempt in range(_RETRIES + 1):
            try:
                return self._post(body)
            except httpx.TimeoutException as error:
                # Only retry when the request was never sent: after a read or write timeout the
                # server may still be generating, and a retry would double the work.
                if attempt < _RETRIES and isinstance(
                    error, httpx.ConnectTimeout | httpx.PoolTimeout
                ):
                    time.sleep(_BACKOFF_SECONDS * (attempt + 1))
                    continue
                raise LLMError("the model request timed out") from None
            except _ResponseTooLarge:
                raise LLMError("the model server reply is larger than the size limit") from None
            except httpx.HTTPError as error:
                raise LLMError(f"the model request failed ({type(error).__name__})") from None
        raise AssertionError("unreachable")  # the last attempt returns or raises

    def _post(self, body: dict[str, Any]) -> tuple[int, bytes, str]:
        """Send the request and return ``(status, body, Retry-After)``.

        At most ``_MAX_RESPONSE_BYTES`` of a successful reply are read, ``_MAX_ERROR_BYTES`` of
        a 429 and nothing of any other error.
        """
        deadline = _monotonic() + self._timeout
        with self._http.stream("POST", self._url, json=body) as response:
            if response.status_code == 429:
                retry_after = response.headers.get("retry-after", "")
                return 429, _read_error_body(response, deadline), retry_after
            if not response.is_success:
                return response.status_code, b"", ""
            # Refuse any content coding: decompression could expand a small chunk far past the cap.
            encoding = response.headers.get("content-encoding", "").strip().lower()
            if encoding not in ("", "identity"):
                raise LLMError("the model server reply uses an unsupported content encoding")
            declared = response.headers.get("content-length", "")
            if declared.isascii() and declared.isdigit():
                if len(declared) > 15 or int(declared) > _MAX_RESPONSE_BYTES:
                    raise _ResponseTooLarge
            received = bytearray()
            size = 0
            for chunk in _raw_chunks(response):
                if _monotonic() > deadline:
                    # Per-read timeouts do not bound a server that trickles bytes.
                    raise httpx.ReadTimeout("total response duration exceeded")
                size += len(chunk)
                if size > _MAX_RESPONSE_BYTES:
                    raise _ResponseTooLarge
                received += chunk
            if _monotonic() > deadline:
                raise httpx.ReadTimeout("total response duration exceeded")
            return response.status_code, bytes(received), ""


def _raw_chunks(response: httpx.Response) -> Iterator[bytes]:
    # iter_raw: no decoder runs, so size caps apply to the bytes actually received.
    # (A test transport may hand over an already-read body; no decoder applies then either.)
    return response.iter_bytes() if response.is_stream_consumed else response.iter_raw()


def _read_error_body(response: httpx.Response, deadline: float) -> bytes:
    """Up to ``_MAX_ERROR_BYTES`` of an error reply, or ``b""`` if it cannot be read whole.

    A body that is too long, encoded, too slow or broken off only means the error code is
    unknown; the status code still stands.
    """
    encoding = response.headers.get("content-encoding", "").strip().lower()
    if encoding not in ("", "identity"):
        return b""
    received = bytearray()
    try:
        for chunk in _raw_chunks(response):
            received += chunk[: _MAX_ERROR_BYTES + 1 - len(received)]
            if len(received) > _MAX_ERROR_BYTES or _monotonic() > deadline:
                return b""
    except httpx.HTTPError:
        return b""
    return bytes(received)


def _is_quota_error(data: bytes) -> bool:
    try:
        parsed = json.loads(data)
    except (ValueError, RecursionError):
        return False
    error = parsed.get("error") if isinstance(parsed, dict) else None
    return isinstance(error, dict) and error.get("code") == "insufficient_quota"


def _retry_delay(retry_after: str, retries: int) -> float:
    """Seconds to wait: a numeric ``Retry-After``, else 1, 2, 4, ..., never above the cap."""
    value = retry_after.strip()
    if _RETRY_AFTER.fullmatch(value):
        return min(float(value), _MAX_RETRY_WAIT)
    return min(2.0 ** min(retries, 16), _MAX_RETRY_WAIT)


def _read_usage(data: bytes, key: str | None) -> Usage:
    """The token counts and model name of a successful reply; absent ones are not an error."""
    try:
        parsed = json.loads(data)
    except (ValueError, RecursionError):
        parsed = None
    if not isinstance(parsed, dict):
        return Usage(calls_without_usage=1)
    models: dict[str, int] = {}
    name = parsed.get("model")
    # The name comes from the server: no control characters, bounded, and never our key.
    if isinstance(name, str) and not (key and key in name):
        cleaned = "".join(c for c in name if c.isprintable()).strip()[:_MAX_MODEL_NAME]
        if cleaned:
            models[cleaned] = 1
    usage = parsed.get("usage")
    prompt = _count(usage, "prompt_tokens")
    completion = _count(usage, "completion_tokens")
    if prompt is None or completion is None:
        return Usage(calls_without_usage=1, model_replies=models)
    assert isinstance(usage, dict)  # noqa: S101 - both counts were found in it
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        reasoning_tokens=_count(usage.get("completion_tokens_details"), "reasoning_tokens") or 0,
        cached_tokens=_count(usage.get("prompt_tokens_details"), "cached_tokens") or 0,
        model_replies=models,
    )


def _count(table: Any, key: str) -> int | None:
    value = table.get(key) if isinstance(table, dict) else None
    if type(value) is int and 0 <= value <= _MAX_TOKEN_COUNT:
        return value
    return None


class _ResponseTooLarge(Exception):
    pass


class _HTTPStatusError(LLMError):
    def __init__(self, status: int) -> None:
        super().__init__(f"the model server returned HTTP {status}")
        self.status = status


class _Reply(NamedTuple):
    text: str
    finish_reason: str | None


_KNOWN_FINISH = frozenset({"stop", "length", "content_filter", "tool_calls", "function_call"})


def _limit_message(max_tokens: int) -> str:
    return (
        f"the model hit max_tokens ({max_tokens}) before answering; "
        "raise max_tokens for this model or turn thinking off (extra_body)"
    )


def _strip_think(text: str) -> str:
    parts: list[str] = []
    pos = 0
    while True:
        start = text.find("<think>", pos)
        if start == -1:
            parts.append(text[pos:])
            break
        parts.append(text[pos:start])
        end = text.find("</think>", start + len("<think>"))
        if end == -1:
            # Cut off inside a think block: all of the rest is thinking.
            break
        pos = end + len("</think>")
    return "".join(parts).strip()


def _read_reply(data: bytes, max_tokens: int | None = None) -> _Reply:
    """Read the answer text and finish reason from a chat completion body (ADR-0009).

    Error messages say which part is missing and never quote the body.
    """
    try:
        parsed = json.loads(data)
    except (ValueError, RecursionError):
        raise LLMError("the model server reply is not JSON") from None
    choices = parsed.get("choices") if isinstance(parsed, dict) else None
    if not isinstance(choices, list) or not choices:
        raise LLMError("the model server reply has no choices")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    if not isinstance(message, dict):
        raise LLMError("the model server reply's first choice has no message")
    raw_finish = choice.get("finish_reason")
    finish = None
    if isinstance(raw_finish, str):
        finish = raw_finish if raw_finish in _KNOWN_FINISH else "other"
    content = message.get("content")
    text = _strip_think(content) if isinstance(content, str) else ""
    if not text and finish != "length":
        reasoning = message.get("reasoning_content")
        if isinstance(reasoning, str):
            text = reasoning.strip()
    if not text:
        if finish == "length":
            raise LLMTokenLimitError(_limit_message(max_tokens or 0))
        raise LLMError(
            f"the model server reply message has no text content (finish_reason={finish})"
        )
    return _Reply(text, finish)


def _endpoint(base_url: str) -> httpx.URL:
    try:
        url = httpx.URL(base_url.rstrip("/") + "/chat/completions")
        valid = url.scheme in ("http", "https") and bool(url.host)
    except (httpx.InvalidURL, ValueError):
        valid = False
    if not valid:
        raise LLMError("base_url must be an http or https URL")
    if url.userinfo:
        raise LLMError("base_url must not contain credentials; use api_key or api_key_env")
    if url.query or url.fragment:
        raise LLMError("base_url must not contain a query string or fragment")
    return url


def _api_key(settings: ModelSettings, env: Mapping[str, str]) -> str | None:
    key = settings.api_key.get_secret_value().strip() if settings.api_key else ""
    if not key and settings.api_key_env:
        # The name is not echoed either: people paste the key itself into api_key_env.
        if not _ENV_NAME.fullmatch(settings.api_key_env):
            raise LLMError("api_key_env is not a valid environment variable name")
        key = env.get(settings.api_key_env, "").strip()
        if not key:
            raise LLMError("the environment variable named by api_key_env is unset or empty")
    if not (key.isascii() and (key.isprintable() or not key)):
        raise LLMError("the API key contains characters that cannot be sent in a header")
    return key or None
