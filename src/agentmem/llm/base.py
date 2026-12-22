"""The ``LLMClient`` protocol and the one error its implementations raise (ADR-0003)."""

import json
import re
from collections import deque
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable


class LLMError(Exception):
    """A model call failed: bad endpoint settings, timeout, HTTP error or unusable reply."""


class LLMReplyError(LLMError):
    """The model answered, but its text is not the JSON object that was asked for."""


class LLMTokenLimitError(LLMError):
    """The model ran out of ``max_tokens`` before it produced a usable answer."""


class LLMRateLimitError(LLMError):
    """The server kept answering HTTP 429 after the configured retries."""

    def __init__(self) -> None:
        super().__init__("the model server is rate limiting requests (HTTP 429)")


class LLMQuotaError(LLMError):
    """The account's quota is used up, so retrying cannot help."""

    def __init__(self) -> None:
        super().__init__("the model server reports that the quota is used up (HTTP 429)")


@runtime_checkable
class LLMClient(Protocol):
    @property
    def model_id(self) -> str:
        """The model name, as recorded in claim provenance and run manifests."""
        ...

    def complete(self, prompt: str, *, max_tokens: int | None = None) -> str:
        """Return the model's reply to ``prompt``; raise ``LLMError`` on failure."""
        ...

    def complete_json(
        self, prompt: str, schema: Mapping[str, Any], *, max_tokens: int | None = None
    ) -> dict[str, Any]:
        """Return a JSON object constrained to the JSON ``schema``; raise ``LLMError`` on failure.

        The constraint is applied by the model server, so callers still validate the result.
        """
        ...


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a model reply that must be a single JSON object."""
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        raise LLMReplyError("the model reply is not valid JSON") from None
    if not isinstance(value, dict):
        raise LLMReplyError("the model reply is not a JSON object")
    return value


_FENCE = re.compile(r"^\s*```[A-Za-z0-9_-]*[ \t]*\r?\n(.*?)\r?\n?```\s*$", re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any]:
    """Find the JSON object in a model reply.

    Tries the whole text, then the text without a Markdown code fence, then the last balanced
    top-level ``{...}`` in the text (for replies with prose around the object).
    """
    candidates = [text]
    fenced = _FENCE.match(text)
    if fenced:
        candidates.append(fenced.group(1))
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict):
            return value
    found = _last_object(fenced.group(1) if fenced else text)
    if found is None:
        raise LLMReplyError("the model reply does not contain a JSON object")
    return found


_MAX_SPAN_TRIES = 8


def _last_object(text: str) -> dict[str, Any] | None:
    """The last balanced ``{...}`` in ``text`` that parses as a JSON object.

    One linear pass finds the balanced spans (tracking JSON strings only inside braces, so
    quotes in prose are ignored); only the last few are decoded, so cost stays linear.
    """
    stack: list[int] = []
    spans: deque[tuple[int, int]] = deque(maxlen=_MAX_SPAN_TRIES)
    in_string = escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = bool(stack)
        elif char == "{":
            stack.append(index)
        elif char == "}" and stack:
            spans.append((stack.pop(), index + 1))
    for start, end in reversed(spans):
        try:
            value = json.loads(text[start:end])
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict):
            return value
    return None
