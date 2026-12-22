"""Why an item was missed: match the gold answer against stored claims and chunks (ADR-0014).

Rule based, no model call. ``stage`` describes the claims; whether a source passage still
gave the right answer is reported separately by the adapter.
"""

import re
from collections.abc import Callable, Collection
from datetime import datetime
from enum import StrEnum

from agentmem.engine import MemoryEngine
from agentmem.models import Model

MAX_CONTENT_WORDS = 8

_STOPWORDS = frozenset(
    "a an the of every each and or to in on at is are was were be been by for with as it its "
    "this that these those from into than then so if no not".split()
)
_NON_WORD = re.compile(r"\W+")


class Stage(StrEnum):
    FOUND = "found"
    RETRIEVAL = "retrieval"
    CONTRADICTION = "contradiction"
    EXTRACTION = "extraction"
    NOT_IN_SOURCE = "not_in_source"
    UNKNOWN = "unknown"


class Diagnosis(Model):
    stage: Stage
    claims_with_answer: int = 0
    retrieved_with_answer: int = 0
    source_has_answer: bool = False


def _normalize(text: str) -> str:
    return _NON_WORD.sub(" ", text.casefold()).strip()


def gold_matcher(gold: str) -> Callable[[str], bool] | None:
    """A test for "this text contains the gold answer", or ``None`` if gold is unusable.

    A text matches when it holds the normalized gold as a whole-word phrase, or every content
    word of the gold (words of two or more characters that are not stopwords). Gold with no
    content words, or more than ``MAX_CONTENT_WORDS``, gives ``None``.
    """
    phrase = _normalize(gold)
    words = {w for w in phrase.split() if len(w) >= 2 and w not in _STOPWORDS}
    if not words or len(words) > MAX_CONTENT_WORDS:
        return None
    padded = f" {phrase} "

    def matches(text: str) -> bool:
        normalized = _normalize(text)
        return padded in f" {normalized} " or words <= set(normalized.split())

    return matches


def diagnose(
    engine: MemoryEngine,
    gold: str,
    retrieved_claim_ids: Collection[str],
    as_of: datetime | None = None,
) -> Diagnosis:
    """Classify a miss; ``retrieved_claim_ids`` may hold claim ids or version ids."""
    matcher = gold_matcher(gold)
    if matcher is None:
        return Diagnosis(stage=Stage.UNKNOWN)
    evidence = engine.evidence(matcher, as_of=as_of)
    retrieved = set(retrieved_claim_ids)
    found = sum(1 for c in evidence.claims if c.claim_id in retrieved or c.version_id in retrieved)
    facts = {
        "claims_with_answer": len(evidence.claims),
        "retrieved_with_answer": found,
        "source_has_answer": bool(evidence.chunk_ids),
    }
    if found:
        stage = Stage.FOUND
    elif evidence.claims and not evidence.current_ids:
        stage = Stage.CONTRADICTION
    elif evidence.claims:
        stage = Stage.RETRIEVAL
    elif evidence.chunk_ids:
        stage = Stage.EXTRACTION
    else:
        stage = Stage.NOT_IN_SOURCE
    return Diagnosis(stage=stage, **facts)
