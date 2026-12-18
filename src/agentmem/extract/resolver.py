"""The entity-resolution gate: link a mention to an existing entity, or create one (F-4).

The stages run in order and the first that matches wins: exact name or alias, then lexical
(punctuation-insensitive equality or character-trigram Jaccard), then embedding cosine, else a new
entity. A false merge corrupts the graph (architecture §8), so every stage needs a compatible type,
and the two fuzzy stages also refuse names that differ in their numbers, ``+`` or ``#``.
"""

import re
import threading
from enum import StrEnum
from typing import NamedTuple

from agentmem.clock import Clock, SystemClock
from agentmem.config import ResolverSettings
from agentmem.embed.base import Embedder
from agentmem.models import Entity, EntityAlias
from agentmem.names import normalize_name
from agentmem.store.base import Store, StoreError

# Punctuation that only changes how a name is written. Periods between digits are kept ("2.5").
_SEPARATORS = re.compile(r"[-_‐‑‒–—,'’\"]+")
_PERIODS = re.compile(r"(?<!\d)\.|\.(?!\d)")
_MARKS = re.compile(r"\d+(?:\.\d+)*|[+#]")
_FIRST_CANDIDATES = 10


class Stage(StrEnum):
    EXACT = "exact"
    LEXICAL = "lexical"
    VECTOR = "vector"
    CREATED = "created"


class Resolution(NamedTuple):
    """The canonical entity a mention stands for, and how it was found.

    ``score`` is the trigram Jaccard or cosine similarity of the matching stage, 1.0 for an exact
    match and 0.0 for a new entity.
    """

    entity: Entity
    stage: Stage
    score: float

    @property
    def created(self) -> bool:
        return self.stage is Stage.CREATED


def type_key(entity_type: str) -> str:
    """The form in which entity types are compared and stored.

    Types are compatible only if their keys are equal: case, spacing, ``_`` and ``-`` are ignored.
    """
    return " ".join(normalize_name(entity_type).replace("_", " ").replace("-", " ").split())


def lexical_key(name: str) -> str:
    """``normalize_name`` that also ignores punctuation such as hyphens, commas and periods."""
    text = _PERIODS.sub("", _SEPARATORS.sub(" ", normalize_name(name)))
    return " ".join(text.split())


def trigram_jaccard(first: str, second: str) -> float:
    """Shared character trigrams over all trigrams of two strings, padded as in ``pg_trgm``."""
    a, b = (_trigrams(text) for text in (first, second))
    return len(a & b) / len(a | b)


def _trigrams(text: str) -> set[str]:
    padded = f"  {text} "
    return {padded[i : i + 3] for i in range(len(padded) - 2)}


def _same_marks(first: str, second: str) -> bool:
    """Whether two names agree on what tells "GPT 3" from "GPT 4" and "C++" from "C#"."""
    return sorted(_MARKS.findall(first)) == sorted(_MARKS.findall(second))


class EntityResolver:
    """Resolve mentions against the store. Calls on one instance are serialized."""

    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        settings: ResolverSettings,
        *,
        clock: Clock | None = None,
    ) -> None:
        """``settings`` is ``Settings.resolver``, which holds the two thresholds."""
        self._store = store
        self._embedder = embedder
        self._settings = settings
        self._clock = clock or SystemClock()
        # Two threads resolving the same new name must not both create it.
        self._lock = threading.Lock()
        self._type_aliases = {
            type_key(source): type_key(target) for source, target in settings.type_aliases.items()
        }
        # Lexical-stage index: compatible type -> (canonical id, norm name, lexical key), oldest
        # entity first. ``_stamp`` is the store's (canonical, merged) entity count it was built at.
        self._index: dict[str, list[tuple[str, str, str]]] | None = None
        self._stamp: tuple[int, int] = (0, 0)

    def _kind(self, entity_type: str) -> str:
        """``type_key`` followed by the configured ``type_aliases``."""
        key = type_key(entity_type)
        return self._type_aliases.get(key, key)

    def _current_index(self) -> dict[str, list[tuple[str, str, str]]]:
        """The index, rebuilt if merges or undo changed the entity set since it was built."""
        stats = self._store.graph_stats()
        stamp = (stats.entities, stats.merged_entities)
        if self._index is None or stamp != self._stamp:
            index: dict[str, list[tuple[str, str, str]]] = {}
            for item in self._store.list_entity_names():
                index.setdefault(self._kind(item.type), []).append(
                    (item.canonical_id, item.norm_name, lexical_key(item.norm_name))
                )
            self._index, self._stamp = index, stamp
        return self._index

    def _index_name(self, canonical_id: str, kind: str, norm_name: str) -> None:
        if self._index is not None:
            self._index.setdefault(kind, []).append(
                (canonical_id, norm_name, lexical_key(norm_name))
            )

    def resolve(self, name: str, entity_type: str) -> Resolution:
        """The canonical entity for a mention, creating it if nothing matches.

        A name matched by the lexical or vector stage is stored as an alias of the entity.
        Raises ``ValueError`` if ``name`` or ``entity_type`` has no letter or digit.
        """
        name = name.strip()
        kind = self._kind(entity_type)
        for value, what in ((name, "name"), (kind, "type")):
            if not any(char.isalnum() for char in value):
                raise ValueError(f"an entity {what} needs a letter or digit: {value!r}")
        with self._lock:
            exact = self._exact(name, kind)
            if exact is not None:
                return Resolution(exact, Stage.EXACT, 1.0)
            match = self._lexical(name, kind)
            if match is None:
                vector = self._embedder.embed([name])[0].tolist()
                match = self._vector(name, kind, vector)
                if match is None:
                    return Resolution(self._create(name, kind, vector), Stage.CREATED, 0.0)
            self._add_alias(match.entity, name)
            return match

    def _exact(self, name: str, kind: str) -> Entity | None:
        """The oldest compatible entity with this name or alias."""
        for entity in self._store.find_entities(name):
            if self._kind(entity.type) == kind:
                return entity
        return None

    def _lexical(self, name: str, kind: str) -> Resolution | None:
        key = lexical_key(name)
        if not key:
            return None
        best_id, best_score = None, 0.0
        for canonical_id, norm_name, other in self._current_index().get(kind, ()):
            if not _same_marks(name, norm_name):
                continue
            score = 1.0 if other == key else trigram_jaccard(key, other)
            # Candidates come oldest entity first, which wins a tie.
            if score >= self._settings.lexical_threshold and score > best_score:
                best_id, best_score = canonical_id, score
        if best_id is None:
            return None
        entity = self._store.get_canonical_entity(best_id)
        if entity is None:
            raise StoreError(f"listed entity is missing: {best_id}")
        return Resolution(entity, Stage.LEXICAL, best_score)

    def _vector(self, name: str, kind: str, vector: list[float]) -> Resolution | None:
        threshold = self._settings.vector_threshold
        k = _FIRST_CANDIDATES
        while True:
            hits = self._store.search_entities(vector, k)
            for entity, score in hits:
                if score < threshold:
                    return None
                if self._kind(entity.type) == kind and _same_marks(name, entity.name):
                    return Resolution(entity, Stage.VECTOR, score)
            if len(hits) < k:
                return None
            # Incompatible entities filled the whole page; a compatible one may be further down.
            k *= 2

    def _add_alias(self, entity: Entity, name: str) -> None:
        norm = normalize_name(name)
        if norm == entity.norm_name:
            return
        self._store.add_alias(
            EntityAlias(
                entity_id=entity.entity_id,
                alias=name,
                norm_alias=norm,
                added_at=self._clock.now(),
            )
        )
        self._index_name(entity.entity_id, self._kind(entity.type), norm)

    def _create(self, name: str, kind: str, vector: list[float]) -> Entity:
        now = self._clock.now()
        entity = self._store.add_entity(
            Entity(
                name=name,
                norm_name=normalize_name(name),
                type=kind,
                embedding=vector,
                created_at=now,
                updated_at=now,
            )
        )
        if self._index is not None:
            self._index_name(entity.entity_id, kind, entity.norm_name)
            self._stamp = (self._stamp[0] + 1, self._stamp[1])
        return entity
