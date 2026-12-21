"""The ``LLMClient`` protocol and the one error its implementations raise (ADR-0003)."""

import json
import re
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable


class LLMError(Exception):
    """A model call failed: bad endpoint settings, timeout, HTTP error or unusable reply."""


class LLMReplyError(LLMError):
    """The model answered, but its text is not the JSON object that was asked for."""


class LLMTokenLimitError(LLMError):
    """The model ran out of ``max_tokens`` before it produced a usable answer."""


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
        found = _last_object(text)
    if found is None:
        raise LLMReplyError("the model reply does not contain a JSON object")
    return found


def _last_object(text: str) -> dict[str, Any] | None:
    decoder = json.JSONDecoder()
    last: dict[str, Any] | None = None
    index = text.find("{")
    while index != -1:
        try:
            value, end = decoder.raw_decode(text, index)
        except (ValueError, RecursionError):
            index = text.find("{", index + 1)
            continue
        if isinstance(value, dict):
            last = value
        index = text.find("{", end)
    return last
