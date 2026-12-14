"""A scripted ``LLMClient`` for tests: no model, no network."""

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from agentmem.llm.base import parse_json_object

Scripted = str | dict[str, Any] | BaseException


@dataclass(frozen=True)
class LLMCall:
    prompt: str
    schema: dict[str, Any] | None
    """``None`` for a ``complete`` call."""
    max_tokens: int | None


class ScriptedLLM:
    """Answers calls from a queue, in order, and records what it was asked.

    A queued exception is raised. A queued string is the raw reply, so ``complete_json`` parses it
    (and raises ``LLMError`` if it is not a JSON object). A queued dict answers ``complete_json``.
    A call with nothing queued fails the test with ``AssertionError``.
    """

    def __init__(self, *results: Scripted, model_id: str = "scripted") -> None:
        self.model_id = model_id
        self.calls: list[LLMCall] = []
        self._results: deque[Scripted] = deque(results)

    @property
    def prompts(self) -> list[str]:
        return [call.prompt for call in self.calls]

    @property
    def pending(self) -> int:
        """How many queued results have not been used."""
        return len(self._results)

    def queue(self, *results: Scripted) -> None:
        self._results.extend(results)

    def complete(self, prompt: str, *, max_tokens: int | None = None) -> str:
        result = self._next(LLMCall(prompt, None, max_tokens))
        if not isinstance(result, str):
            raise TypeError("complete() needs a queued string")
        return result

    def complete_json(
        self, prompt: str, schema: Mapping[str, Any], *, max_tokens: int | None = None
    ) -> dict[str, Any]:
        result = self._next(LLMCall(prompt, deepcopy(dict(schema)), max_tokens))
        if isinstance(result, str):
            return parse_json_object(result)
        return deepcopy(result)

    def _next(self, call: LLMCall) -> str | dict[str, Any]:
        self.calls.append(call)
        if not self._results:
            raise AssertionError(f"ScriptedLLM has no queued result for call {len(self.calls)}")
        result = self._results.popleft()
        if isinstance(result, BaseException):
            raise result
        return result
