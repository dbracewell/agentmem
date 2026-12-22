"""The claims a model may return for a chunk, and what extraction reports (F-4).

``ExtractedClaim`` is strict: no type coercion and no unknown fields. Model output is untrusted.
"""

import unicodedata
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from agentmem.models import Confidence, Count, Model

MAX_QUOTE_CHARS = 2000


MAX_CLAIMS_PER_CHUNK = 50
"""Claims beyond this many in one reply are dropped (and the truncation logged)."""

_TAG_RANGE = range(0xE0000, 0xE1000)
"""Unicode tag characters: invisible, and category Cn (not Cf) before Unicode 15.1 (py < 3.13)."""

_LINE_BREAKS = str.maketrans({"\n": " ", "\r": " ", "\t": " ", "\x0b": " ", "\x0c": " "})


def clean_text(value: str, *, keep_line_breaks: bool = False) -> str:
    """Control, format (zero-width, bidi) and separator characters are removed.

    Line breaks and tabs become spaces, or stay when ``keep_line_breaks``. May return an empty
    string.
    """
    if not keep_line_breaks:
        value = value.translate(_LINE_BREAKS)
    kept = "".join(
        char
        for char in value
        if (keep_line_breaks and char in "\n\r\t")
        or (
            unicodedata.category(char) not in ("Cc", "Cf", "Zl", "Zp")
            and not _TAG_RANGE.start <= ord(char) < _TAG_RANGE.stop
        )
    )
    return kept.strip()


def _clean(value: str) -> str:
    kept = clean_text(value)
    if not kept:
        raise ValueError("must not be empty or only control characters")
    return kept


def _clean_anchor(value: str | None) -> str | None:
    """An empty or whitespace-only anchor is no anchor."""
    return None if value is None else (clean_text(value) or None)


def _has_word(value: str) -> str:
    if not any(char.isalnum() for char in value):
        raise ValueError("must contain a letter or digit")
    return value


Name = Annotated[
    str, Field(min_length=1, max_length=500), AfterValidator(_clean), AfterValidator(_has_word)
]
Predicate = Annotated[
    str, Field(min_length=1, max_length=100), AfterValidator(_clean), AfterValidator(_has_word)
]
EntityType = Annotated[
    str, Field(min_length=1, max_length=50), AfterValidator(_clean), AfterValidator(_has_word)
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class ExtractedClaim(_Strict):
    """One ``(subject, predicate, object, temporal_anchor)`` claim.

    The model gives ``quote`` or both offsets. A claim returned by ``ClaimExtractor`` has all
    three. The offsets index the original ``chunk.text``; ``quote`` is the cleaned excerpt of
    that span (control, format, separator and tag characters removed), so it may differ from
    ``chunk.text[start_offset:end_offset]``.
    """

    subject: Name
    subject_type: EntityType
    predicate: Predicate
    """As the model wrote it; ``PredicateRegistry`` normalizes it later."""
    object: Annotated[str, Field(min_length=1, max_length=1000), AfterValidator(_clean)]
    object_type: EntityType | None = None
    """The entity type of ``object``; ``None`` when the object is a literal value."""
    temporal_anchor: Annotated[str, Field(max_length=100), AfterValidator(_clean_anchor)] | None = (
        None
    )
    """The date text as stated; ``parse_temporal_anchor`` reads it later."""
    confidence: Confidence
    quote: (
        Annotated[str, Field(min_length=1, max_length=MAX_QUOTE_CHARS), AfterValidator(_clean)]
        | None
    ) = None
    start_offset: Annotated[int, Field(ge=0)] | None = None
    end_offset: Annotated[int, Field(ge=0)] | None = None


class ClaimsReply(_Strict):
    """The JSON object the model is asked for."""

    claims: list[ExtractedClaim]


class RejectedClaim(Model):
    index: Count
    """Position of the claim in the model's reply."""
    reason: str


class ExtractionResult(Model):
    """What extraction produced for one chunk."""

    chunk_id: str
    model_id: str
    """The extractor model, recorded in claim provenance."""
    claims: list[ExtractedClaim] = Field(default_factory=list)
    rejected: list[RejectedClaim] = Field(default_factory=list)
    error: str | None = None
    """Why the whole chunk was rejected, or ``None``."""
    truncated: Count = 0
    """How many claims beyond ``MAX_CLAIMS_PER_CHUNK`` were dropped from the kept reply."""
    attempts: Count = 0
    """How many times the model was called."""
