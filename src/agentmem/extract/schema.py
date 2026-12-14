"""The claims a model may return for a chunk, and what extraction reports (F-4).

``ExtractedClaim`` is strict: no type coercion and no unknown fields. Model output is untrusted.
"""

from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from agentmem.models import Confidence, Count, Model

MAX_QUOTE_CHARS = 2000


def _has_word(value: str) -> str:
    if not any(char.isalnum() for char in value):
        raise ValueError("must contain a letter or digit")
    return value


Name = Annotated[str, Field(min_length=1, max_length=500), AfterValidator(_has_word)]
Predicate = Annotated[str, Field(min_length=1, max_length=100), AfterValidator(_has_word)]
EntityType = Annotated[str, Field(min_length=1, max_length=50), AfterValidator(_has_word)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)


class ExtractedClaim(_Strict):
    """One ``(subject, predicate, object, temporal_anchor)`` claim.

    The model gives ``quote`` or both offsets. A claim returned by ``ClaimExtractor`` has all
    three, with ``quote == chunk.text[start_offset:end_offset]``.
    """

    subject: Name
    subject_type: EntityType
    predicate: Predicate
    """As the model wrote it; ``PredicateRegistry`` normalizes it later."""
    object: Annotated[str, Field(min_length=1, max_length=1000)]
    object_type: EntityType | None = None
    """The entity type of ``object``; ``None`` when the object is a literal value."""
    temporal_anchor: Annotated[str, Field(max_length=100)] | None = None
    """The date text as stated; ``parse_temporal_anchor`` reads it later."""
    confidence: Confidence
    quote: Annotated[str, Field(min_length=1, max_length=MAX_QUOTE_CHARS)] | None = None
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
    attempts: Count = 0
    """How many times the model was called."""
