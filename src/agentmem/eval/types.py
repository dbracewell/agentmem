"""Data contracts shared by the benchmark loaders, memory system adapters, judge and metrics."""

from enum import StrEnum
from itertools import pairwise
from typing import Self

from pydantic import ConfigDict, Field, model_validator

from agentmem.models import Model, QueryType, UtcDatetime


class BenchInput(Model):
    """One piece of text that a memory system is given, and when it became available."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1)
    at: UtcDatetime
    source: str | None = None
    """The dataset's name for where the text came from, such as a session or file id."""


class BenchItem(Model):
    """One benchmark question with the history needed to answer it."""

    model_config = ConfigDict(frozen=True)

    item_id: str = Field(min_length=1)
    inputs: tuple[BenchInput, ...] = Field(min_length=1)
    """Oldest first; inputs with the same time keep their given order."""
    question: str = Field(min_length=1)
    gold_answer: str = Field(min_length=1)
    query_type: QueryType
    as_of: UtcDatetime | None = None
    """The time the question asks about; ``None`` asks about the current state."""
    tests_update: bool = False
    """Whether a later input contradicts an earlier one that the question depends on."""
    group: str | None = None
    """Items with the same group have the same inputs; ``None`` if the item is in no group."""
    category: str | None = None
    """The dataset's own question type, if it has one."""

    @model_validator(mode="after")
    def _time_ordered(self) -> Self:
        if any(later.at < earlier.at for earlier, later in pairwise(self.inputs)):
            raise ValueError("inputs must be ordered by time, oldest first")
        return self


class Verdict(StrEnum):
    """What the judge said about one answer."""

    CORRECT = "correct"
    INCORRECT = "incorrect"
    UNPARSEABLE = "unparseable"
    """The judge replied, but not with a verdict: neither right nor wrong."""
