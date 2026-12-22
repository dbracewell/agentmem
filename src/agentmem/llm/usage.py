"""Token and call counts for a model client (ADR-0017 §3)."""

from collections.abc import Mapping
from dataclasses import dataclass, field

_COUNTS = (
    "calls",
    "failed_calls",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
    "cached_tokens",
    "calls_without_usage",
)


@dataclass(frozen=True)
class Usage:
    """What a client has used: ``a + b`` adds two, ``later - earlier`` is what happened between.

    A call is one request to the model, however often it was retried; it failed if it gave no
    usable answer. ``calls_without_usage`` counts successful HTTP replies that reported no token
    counts (a failed call without any reply is only in ``failed_calls``).
    ``reasoning_tokens`` and ``cached_tokens`` are parts of the completion and prompt counts.
    """

    calls: int = 0
    failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    calls_without_usage: int = 0
    model_replies: Mapping[str, int] = field(default_factory=dict)
    """Replies per model name as the server reported it (cleaned, at most 100 characters)."""

    @property
    def models(self) -> tuple[str, ...]:
        """The model names the server reported, sorted."""
        return tuple(sorted(self.model_replies))

    def __add__(self, other: object) -> "Usage":
        if not isinstance(other, Usage):
            return NotImplemented
        return self._combine(other, 1)

    def __sub__(self, other: object) -> "Usage":
        if not isinstance(other, Usage):
            return NotImplemented
        return self._combine(other, -1)

    def _combine(self, other: "Usage", sign: int) -> "Usage":
        replies = dict(self.model_replies)
        for name, count in other.model_replies.items():
            replies[name] = replies.get(name, 0) + sign * count
        return Usage(
            **{name: getattr(self, name) + sign * getattr(other, name) for name in _COUNTS},
            model_replies={name: count for name, count in replies.items() if count},
        )
