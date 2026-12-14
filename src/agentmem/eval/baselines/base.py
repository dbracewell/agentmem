"""The ``MemorySystem`` adapter protocol that every benchmarked system implements (§4.4)."""

from collections.abc import Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

from agentmem.eval.types import BenchInput


@runtime_checkable
class MemorySystem(Protocol):
    def reset(self) -> None:
        """Forget everything, so that one benchmark item cannot leak into the next."""
        ...

    def ingest(self, items: Sequence[BenchInput]) -> None:
        """Remember ``items``, which are ordered oldest first."""
        ...

    def answer(self, question: str, as_of: datetime | None = None) -> str:
        """Answer from memory, as of the given time or, with ``None``, the current state."""
        ...
