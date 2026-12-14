"""``LLMClient`` over an OpenAI-compatible ``/chat/completions`` endpoint (ADR-0003).

Works with ``llama-server``, Ollama and compatible gateways. Error messages are built only from
fixed text, status codes and exception class names: request headers, server replies and the
underlying exception messages can all carry the API key.
"""

import os
import re
from collections.abc import Mapping
from typing import Any, Self

import httpx

from agentmem.config import ModelSettings
from agentmem.llm.base import LLMError, parse_json_object

_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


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
        self._max_tokens = settings.max_tokens
        self._temperature = settings.temperature
        self._http = httpx.Client(
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=settings.timeout_seconds,
            transport=transport,
            # A local model server must not be reached through HTTP_PROXY.
            trust_env=url.host not in _LOOPBACK_HOSTS,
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
        try:
            response = self._http.post(self._url, json=body)
        except httpx.TimeoutException:
            raise LLMError("the model request timed out") from None
        except httpx.HTTPError as error:
            raise LLMError(f"the model request failed ({type(error).__name__})") from None
        if not response.is_success:
            raise LLMError(f"the model server returned HTTP {response.status_code}")
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, LookupError, TypeError, RecursionError):
            raise LLMError("the model server reply is not a chat completion") from None
        if not isinstance(content, str):
            raise LLMError("the model server reply has no text content")
        return content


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
