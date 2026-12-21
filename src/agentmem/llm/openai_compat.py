"""``LLMClient`` over an OpenAI-compatible ``/chat/completions`` endpoint (ADR-0003).

Works with ``llama-server``, Ollama and compatible gateways. Error messages are built only from
fixed text, status codes and exception class names: request headers, server replies and the
underlying exception messages can all carry the API key.
"""

import json
import os
import re
import time
from collections.abc import Mapping
from typing import Any, Self

import httpx

from agentmem.config import ModelSettings
from agentmem.llm.base import LLMError, parse_json_object
from agentmem.netutil import is_loopback_host

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MAX_RESPONSE_BYTES = 8 * 1024 * 1024
_CONNECT_TIMEOUT = 10.0
_RETRIES = 2
_BACKOFF_SECONDS = 0.1
_monotonic = time.monotonic  # replaceable in tests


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
        return parse_json_object(self._chat(prompt, max_tokens, response_format=response_format))

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _chat(self, prompt: str, max_tokens: int | None, **extra: Any) -> str:
        body = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self._max_tokens if max_tokens is None else max_tokens,
            "temperature": self._temperature,
            **extra,
        }
        for attempt in range(_RETRIES + 1):
            try:
                status, data = self._post(body)
                break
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
        if not 200 <= status < 300:
            raise LLMError(f"the model server returned HTTP {status}")
        try:
            content = json.loads(data)["choices"][0]["message"]["content"]
        except (ValueError, LookupError, TypeError, RecursionError):
            raise LLMError("the model server reply is not a chat completion") from None
        if not isinstance(content, str):
            raise LLMError("the model server reply has no text content")
        return content

    def _post(self, body: dict[str, Any]) -> tuple[int, bytes]:
        """Send the request and read at most ``_MAX_RESPONSE_BYTES`` of the reply."""
        deadline = _monotonic() + self._timeout
        with self._http.stream("POST", self._url, json=body) as response:
            if not response.is_success:
                return response.status_code, b""
            # Refuse any content coding: decompression could expand a small chunk far past the cap.
            encoding = response.headers.get("content-encoding", "").strip().lower()
            if encoding not in ("", "identity"):
                raise LLMError("the model server reply uses an unsupported content encoding")
            declared = response.headers.get("content-length", "")
            if declared.isascii() and declared.isdigit():
                if len(declared) > 15 or int(declared) > _MAX_RESPONSE_BYTES:
                    raise _ResponseTooLarge
            chunks: list[bytes] = []
            size = 0
            # iter_raw: no decoder runs, so the cap applies to the bytes actually received.
            # (A test transport may hand over an already-read body; no decoder applies then either.)
            raw = response.iter_bytes() if response.is_stream_consumed else response.iter_raw()
            for chunk in raw:
                if _monotonic() > deadline:
                    # Per-read timeouts do not bound a server that trickles bytes.
                    raise httpx.ReadTimeout("total response duration exceeded")
                size += len(chunk)
                if size > _MAX_RESPONSE_BYTES:
                    raise _ResponseTooLarge
                chunks.append(chunk)
            if _monotonic() > deadline:
                raise httpx.ReadTimeout("total response duration exceeded")
            return response.status_code, b"".join(chunks)


class _ResponseTooLarge(Exception):
    pass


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
