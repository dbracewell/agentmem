"""Extract validated claims from one chunk with an LLM (F-4).

Rejection reasons are built only from field names and fixed messages, never from model output or
source text, so they are safe to log, store and send back to the model.
"""

import logging
import re
from typing import Any

from pydantic import ValidationError

from agentmem.extract.context import SourceContext
from agentmem.extract.prompts import extraction_prompt
from agentmem.extract.schema import (
    MAX_CLAIMS_PER_CHUNK,
    MAX_QUOTE_CHARS,
    ClaimsReply,
    ExtractedClaim,
    ExtractionResult,
    RejectedClaim,
    clean_text,
)
from agentmem.llm.base import LLMClient, LLMError, LLMReplyError
from agentmem.models import Chunk

MAX_RETRIES = 2
_MAX_PROBLEMS = 5

logger = logging.getLogger(__name__)


class _BadReply(Exception):
    """The reply as a whole is unusable."""


class ClaimExtractor:
    """Asks ``llm`` for the claims in a chunk and keeps the ones that validate.

    A reply with any invalid claim is retried, at most ``max_retries`` times and never more than
    ``MAX_RETRIES``. After that the valid claims of the best reply are kept and the rest reported.
    """

    def __init__(self, llm: LLMClient, *, max_retries: int = MAX_RETRIES) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must not be negative")
        self._llm = llm
        self._max_retries = min(max_retries, MAX_RETRIES)

    def extract(self, chunk: Chunk, context: SourceContext | None = None) -> ExtractionResult:
        """Never raises for a model failure: see ``ExtractionResult.error`` and ``rejected``."""
        result = ExtractionResult(chunk_id=chunk.chunk_id, model_id=self._llm.model_id)
        if not chunk.text.strip():
            return result

        schema = ClaimsReply.model_json_schema()
        best: tuple[list[ExtractedClaim], list[RejectedClaim]] | None = None
        best_dropped = 0
        problems: list[str] = []
        for attempt in range(1, self._max_retries + 2):
            result.attempts = attempt
            try:
                reply = self._llm.complete_json(
                    extraction_prompt(chunk.text, problems=problems, context=context), schema
                )
                dropped = 0
                raw = reply.get("claims")
                if isinstance(raw, list) and len(raw) > MAX_CLAIMS_PER_CHUNK:
                    dropped = len(raw) - MAX_CLAIMS_PER_CHUNK
                    reply = {**reply, "claims": raw[:MAX_CLAIMS_PER_CHUNK]}
                    logger.warning(
                        "chunk %s: reply had %d claims; truncated to %d",
                        chunk.chunk_id,
                        len(raw),
                        MAX_CLAIMS_PER_CHUNK,
                    )
                claims, rejected = _validate(reply, chunk.text)
            except (LLMReplyError, _BadReply) as error:
                problems = [str(error)]
            except LLMError as error:
                # Not the model's output (timeout, HTTP error): asking again is not a retry of it.
                result.error = f"model call failed: {error}"
                logger.warning("chunk %s rejected: %s", chunk.chunk_id, result.error)
                return result
            else:
                if best is None or len(claims) >= len(best[0]):
                    best = claims, rejected
                    best_dropped = dropped
                if not rejected:
                    break
                problems = [f"claim {item.index}: {item.reason}" for item in rejected]
            problems = problems[:_MAX_PROBLEMS]
            logger.info(
                "chunk %s: invalid reply on attempt %d: %s",
                chunk.chunk_id,
                attempt,
                "; ".join(problems),
            )

        if best is None:
            result.error = f"invalid model output: {'; '.join(problems)}"
            logger.warning("chunk %s rejected: %s", chunk.chunk_id, result.error)
            return result
        result.claims, result.rejected = best
        result.truncated = best_dropped
        for item in result.rejected:
            logger.warning(
                "chunk %s: claim %d rejected: %s", chunk.chunk_id, item.index, item.reason
            )
        return result


def _validate(reply: dict[str, Any], text: str) -> tuple[list[ExtractedClaim], list[RejectedClaim]]:
    """Check each claim on its own, so one bad claim does not lose the others."""
    if set(reply) != {"claims"} or not isinstance(reply["claims"], list):
        raise _BadReply('the reply must be an object with only a "claims" list')
    claims: list[ExtractedClaim] = []
    rejected: list[RejectedClaim] = []
    for index, item in enumerate(reply["claims"]):
        try:
            claims.append(_ground(ExtractedClaim.model_validate(item), text))
        except ValidationError as error:
            rejected.append(RejectedClaim(index=index, reason=_describe(error)))
        except ValueError as error:
            rejected.append(RejectedClaim(index=index, reason=str(error)))
    return claims, rejected


def _describe(error: ValidationError) -> str:
    problems = []
    for item in error.errors(include_input=False, include_url=False, include_context=False):
        # The name of an unknown field is the model's text.
        loc = () if item["type"] == "extra_forbidden" else item["loc"]
        where = ".".join(str(part) for part in loc) or "claim"
        problems.append(f"{where}: {item['msg']}")
    return "; ".join(problems[:_MAX_PROBLEMS])


def _ground(claim: ExtractedClaim, text: str) -> ExtractedClaim:
    """Locate the claim's evidence in ``text``; raise ``ValueError`` if it is not there.

    A quote outranks offsets, which small models often get wrong. Line breaks and runs of spaces
    in a quote may differ from the source; the stored quote is the source's own.
    """
    start, end = claim.start_offset, claim.end_offset
    if claim.quote is not None:
        pattern = r"\s+".join(re.escape(word) for word in claim.quote.split())
        # A lookahead, so that overlapping occurrences are all found.
        spans = [match.span(1) for match in re.finditer(f"(?=({pattern}))", text)]
        if not spans:
            raise ValueError("quote: not found in the source text")
        start, end = min(spans, key=lambda span: abs(span[0] - (start or 0)))
    elif start is None or end is None:
        raise ValueError("a claim needs a quote, or start_offset and end_offset")
    elif not (start < end <= len(text)) or not text[start:end].strip():
        raise ValueError("start_offset/end_offset: not a passage of the source text")
    if end - start > MAX_QUOTE_CHARS:
        raise ValueError("the quoted passage is too long")
    # Offsets point at the original text; only the stored quote is cleaned.
    quote = clean_text(text[start:end], keep_line_breaks=True)
    if not quote:
        raise ValueError("quote: only control characters")
    return claim.model_copy(update={"quote": quote, "start_offset": start, "end_offset": end})
