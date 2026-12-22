"""The MCP server (architecture §4.3): three tools over stdio.

stdout is the protocol channel, so nothing here prints and logging goes to stderr.
Inputs are validated by Pydantic models before the engine is called; engine calls are
synchronous and run in worker threads.
"""

import logging
from datetime import UTC, datetime
from typing import Any, ClassVar, Protocol, TypeVar

import anyio.to_thread
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agentmem.engine import MAX_SEARCH_K, MAX_SOURCE_CHARS
from agentmem.logging import configure_logging
from agentmem.models import (
    ClaimView,
    EntityView,
    ObservationResult,
    SearchResult,
    Snippet,
    Timeline,
)

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 2_000
MAX_SUBJECT_CHARS = 500
MAX_DATE_CHARS = 64
MAX_TEXT_CEILING_CHARS = 10_000_000
DEFAULT_MAX_OBSERVATION_CHARS = 20_000


class EngineLike(Protocol):
    """The part of ``MemoryEngine`` (§4.1) that the tools use."""

    def search(self, query: str, *, k: int = 10, as_of: datetime | None = None) -> SearchResult: ...

    def add_observation(
        self, text: str, *, source: str = "agent", observed_at: datetime | None = None
    ) -> ObservationResult: ...

    def timeline(self, subject: str, predicate: str | None = None) -> Timeline: ...


def _utc(parsed: datetime) -> datetime:
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    try:
        return parsed.astimezone(UTC)
    except OverflowError:
        raise ValueError("date is out of range") from None


def _parse_iso(value: object) -> object:
    if value is None:
        return value
    if isinstance(value, datetime):
        return _utc(value)
    if not isinstance(value, str):
        raise ValueError("must be an ISO 8601 date or datetime string")
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"not an ISO 8601 date or datetime: {value[:40]!r}") from None
    return _utc(parsed)


class _Input(BaseModel):
    """Checks raw strings (NUL, single-line fields, length caps) before stripping them."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    # Raw-length caps and single-line printable fields, by field name.
    _caps: ClassVar[dict[str, int]] = {}
    _single_line: ClassVar[frozenset[str]] = frozenset()

    @model_validator(mode="before")
    @classmethod
    def _clean_strings(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        cleaned: dict[Any, Any] = {}
        for name, value in data.items():
            if isinstance(value, str):
                # Length first: oversized input must fail before any scan or encode.
                cap = cls._caps.get(name)
                if cap is not None and len(value) > cap:
                    raise ValueError(f"{name}: longer than {cap} characters")
                if "\x00" in value:
                    raise ValueError(f"{name}: must not contain NUL bytes")
                try:
                    value.encode("utf-8")
                except UnicodeEncodeError:
                    raise ValueError(f"{name}: must be valid UTF-8 text") from None
                if name in cls._single_line and not value.isprintable():
                    raise ValueError(f"{name}: must be single-line printable text")
                value = value.strip()
            cleaned[name] = value
        return cleaned


class SearchInput(_Input):
    _caps: ClassVar[dict[str, int]] = {"query": MAX_QUERY_CHARS, "as_of": MAX_DATE_CHARS}

    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    k: int = Field(default=10, ge=1, le=MAX_SEARCH_K)
    as_of: datetime | None = None

    _iso = field_validator("as_of", mode="before")(_parse_iso)


class ObservationInput(_Input):
    _caps: ClassVar[dict[str, int]] = {
        "source": MAX_SOURCE_CHARS,
        "text": MAX_TEXT_CEILING_CHARS,
        "observed_at": MAX_DATE_CHARS,
    }
    _single_line: ClassVar[frozenset[str]] = frozenset({"source"})

    # build_server enforces the configured (smaller) cap on the raw text first.
    text: str = Field(min_length=1, max_length=MAX_TEXT_CEILING_CHARS)
    observed_at: datetime | None = None
    source: str = Field(default="agent", min_length=1, max_length=MAX_SOURCE_CHARS)

    _iso = field_validator("observed_at", mode="before")(_parse_iso)


class TimelineInput(_Input):
    _caps: ClassVar[dict[str, int]] = {
        "subject": MAX_SUBJECT_CHARS,
        "predicate": MAX_SUBJECT_CHARS,
    }
    _single_line: ClassVar[frozenset[str]] = frozenset({"subject", "predicate"})

    subject: str = Field(min_length=1, max_length=MAX_SUBJECT_CHARS)
    predicate: str | None = Field(default=None, min_length=1, max_length=MAX_SUBJECT_CHARS)


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def _claim(c: ClaimView) -> dict[str, Any]:
    return {
        "claim_id": c.claim_id,
        "subject": c.subject,
        "predicate": c.predicate,
        "object": c.object,
        "valid_from": _iso(c.valid_from),
        "valid_to": _iso(c.valid_to),
        "confidence": c.confidence,
        "provenance": [
            {"path": p.path, "chunk_id": p.chunk_id, "quote": p.quote} for p in c.provenance
        ],
    }


def _entity(e: EntityView) -> dict[str, Any]:
    return {"entity_id": e.entity_id, "name": e.name, "type": e.type, "aliases": e.aliases}


def _snippet(s: Snippet) -> dict[str, Any]:
    return {"path": s.path, "text": s.text, "score": s.score}


def _entry(c: ClaimView) -> dict[str, Any]:
    return {
        "claim_id": c.claim_id,
        "predicate": c.predicate,
        "object": c.object,
        "valid_from": _iso(c.valid_from),
        "valid_to": _iso(c.valid_to),
        "tx_from": _iso(c.tx_from),
        "status": str(c.status),
        "superseded_by": c.superseded_by,
    }


T = TypeVar("T", bound=BaseModel)


def _validated(model: type[T], **fields: Any) -> T:
    try:
        return model(**fields)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in error.errors()
        )
        raise ValueError(f"invalid input: {problems}") from None


def build_server(
    engine: EngineLike, *, max_observation_chars: int = DEFAULT_MAX_OBSERVATION_CHARS
) -> FastMCP:
    """Build the server. Tool errors (bad input or an engine failure) never stop it."""
    if max_observation_chars <= 0:
        raise ValueError("max_observation_chars must be greater than 0")
    server = FastMCP("agentmem")

    async def run(what: str, fn: Any, /, *args: Any, **kwargs: Any) -> Any:
        try:
            return await anyio.to_thread.run_sync(lambda: fn(*args, **kwargs))
        except Exception as error:
            logger.exception("%s failed", what)
            raise RuntimeError(f"{what} failed: {type(error).__name__}") from None

    @server.tool()
    async def search_memory(query: str, k: int = 10, as_of: str | None = None) -> dict[str, Any]:
        """Search the memory: claims, entities and text snippets. ``as_of`` is an ISO date."""
        args = _validated(SearchInput, query=query, k=k, as_of=as_of)
        result: SearchResult = await run(
            "search_memory", engine.search, args.query, k=args.k, as_of=args.as_of
        )
        return {
            "query_type": str(result.query_type),
            "claims": [_claim(c) for c in result.claims],
            "entities": [_entity(e) for e in result.entities],
            "snippets": [_snippet(s) for s in result.snippets],
        }

    @server.tool()
    async def add_observation(
        text: str, observed_at: str | None = None, source: str = "agent"
    ) -> dict[str, Any]:
        """Record a fact or note. ``observed_at`` is an ISO date."""
        if len(text) > max_observation_chars:  # raw length, before any stripping
            raise ValueError(f"invalid input: text: longer than {max_observation_chars} characters")
        args = _validated(ObservationInput, text=text, observed_at=observed_at, source=source)
        result: ObservationResult = await run(
            "add_observation",
            engine.add_observation,
            args.text,
            source=args.source,
            observed_at=args.observed_at,
        )
        return {
            "observation_id": result.observation_id,
            "claims_added": result.claims_added,
            "claims_superseded": result.claims_superseded,
            "entities_created": result.entities_created,
        }

    @server.tool()
    async def inspect_timeline(subject: str, predicate: str | None = None) -> dict[str, Any]:
        """Show how the claims about a subject changed over time."""
        args = _validated(TimelineInput, subject=subject, predicate=predicate)
        result: Timeline = await run(
            "inspect_timeline", engine.timeline, args.subject, args.predicate
        )
        return {
            "subject": result.subject,
            "canonical_name": result.canonical_name,
            "aliases": result.aliases,
            "entries": [_entry(c) for c in result.entries],
        }

    return server


def main() -> None:
    """Open the engine from the configuration and serve MCP on stdio."""
    from agentmem.cli import _error, _open_engine, _UsageError
    from agentmem.config import ConfigError, load_settings
    from agentmem.embed.base import EmbedderError
    from agentmem.store.base import StoreError

    configure_logging()
    try:
        engine = _open_engine(load_settings())
    except (ConfigError, _UsageError) as error:
        _error(" ".join(str(error).split()))
        raise SystemExit(2) from None
    except (StoreError, EmbedderError, OSError) as error:
        _error(" ".join(str(error).split()))
        raise SystemExit(1) from None
    except Exception as error:
        _error(type(error).__name__)
        raise SystemExit(1) from None
    try:
        server = build_server(engine, max_observation_chars=engine.settings.max_observation_chars)
        server.run("stdio")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
