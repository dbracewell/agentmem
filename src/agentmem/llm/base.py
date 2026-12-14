"""The ``LLMClient`` protocol and the one error its implementations raise (ADR-0003)."""

import json
from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable


class LLMError(Exception):
    """A model call failed: bad endpoint settings, timeout, HTTP error or unusable reply."""


class LLMReplyError(LLMError):
    """The model answered, but its reply is not the JSON object that was asked for."""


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
