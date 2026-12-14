"""Predicate names and cardinality (architecture §3 "Contradiction rules", ADR-0004).

Predicates are an open vocabulary. :class:`PredicateRegistry` maps every spelling to one
snake_case name, using the synonyms in ``predicates.toml``, and says whether a subject can
hold only one value of it at a time.
"""

import re
import tomllib
import unicodedata
from collections.abc import Mapping
from enum import StrEnum
from importlib import resources
from typing import Any, Self

from pydantic import BaseModel, ConfigDict

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


class Cardinality(StrEnum):
    SINGLE = "single"
    MULTI = "multi"


class PredicateSpec(BaseModel):
    """One table of ``predicates.toml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cardinality: Cardinality
    synonyms: tuple[str, ...] = ()


def _snake_case(name: str) -> str:
    """``"Works at"``, ``"works-at"`` and ``"worksAt"`` all become ``"works_at"``."""
    text = unicodedata.normalize("NFKC", name).strip()
    # Only split camelCase in unseparated names, so "uses GitHub" keeps "github" whole.
    if text.isalnum():
        text = _CAMEL_BOUNDARY.sub(" ", text)
    # Letters, numbers and combining marks make words; everything else separates them.
    words = "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in text.casefold())
    snake = "_".join(words.split())
    if not snake:
        raise ValueError(f"not a predicate name: {name!r}")
    return snake


def _compact(snake: str) -> str:
    """Lookup key that also matches run-together spellings such as ``"WORKSAT"``."""
    return snake.replace("_", "")


class PredicateRegistry:
    def __init__(
        self,
        specs: Mapping[str, PredicateSpec | Mapping[str, Any]],
        *,
        default_cardinality: Cardinality = Cardinality.MULTI,
    ) -> None:
        """Raise ``ValueError`` if a spec is invalid or a name belongs to two predicates."""
        self._default = Cardinality(default_cardinality)
        self._names: dict[str, str] = {}
        self._cardinality: dict[str, Cardinality] = {}
        for name, raw in specs.items():
            spec = PredicateSpec.model_validate(raw)
            canonical = _snake_case(name)
            for alias in (name, *spec.synonyms):
                key = _compact(_snake_case(alias))
                owner = self._names.setdefault(key, canonical)
                if owner != canonical:
                    raise ValueError(f"{alias!r} is listed for both {owner!r} and {canonical!r}")
            self._cardinality[canonical] = spec.cardinality

    @classmethod
    def load(cls, *, default_cardinality: Cardinality = Cardinality.MULTI) -> Self:
        """The registry from the ``predicates.toml`` shipped with the package."""
        text = resources.files(__package__).joinpath("predicates.toml").read_text("utf-8")
        return cls(tomllib.loads(text), default_cardinality=default_cardinality)

    def normalize(self, name: str) -> str:
        """The canonical snake_case form of ``name``; unknown predicates keep their own.

        Raises ``ValueError`` if ``name`` has no letters or digits.
        """
        snake = _snake_case(name)
        return self._names.get(_compact(snake), snake)

    def cardinality(self, name: str) -> Cardinality:
        """Cardinality of any spelling of a predicate; the default if it is unknown."""
        return self._cardinality.get(self.normalize(name), self._default)
