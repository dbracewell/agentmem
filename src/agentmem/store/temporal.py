"""The bitemporal SQL over claim versions (architecture §3 "Bitemporal rules").

Two time axes, both half-open intervals ``[from, to)``: transaction time ``tx_*`` (when the
system believed a row) and valid time ``valid_*`` (when it was true in the world). Every query
reads the subject through ``canonical_id``, so it covers all entities merged with it.

Each function returns a ``(sql, parameters)`` pair for the store to run.
"""

from datetime import datetime
from typing import Any

from agentmem.models import ClaimStatus, LinkKind
from agentmem.store.base import StoreError

# The ids of all entities that share a canonical_id with the entity given as parameter.
ENTITY_GROUP = (
    "SELECT entity_id FROM entities WHERE canonical_id = "
    "(SELECT canonical_id FROM entities WHERE entity_id = ?)"
)
_ORDER = "c.valid_from, c.tx_from, c.tx_to NULLS LAST, c.version_id"


def current(
    entity_id: str, *, predicate: str | None = None, known_at: datetime | None = None
) -> tuple[str, list[Any]]:
    """The open-ended ``active`` claims, as believed now or at ``known_at``."""
    known, known_parameters = _known(known_at)
    subject, subject_parameters = _subject(entity_id, predicate)
    return (
        f"SELECT c.* FROM claims c WHERE {subject} AND {known} "  # noqa: S608 - constant SQL; values are bound
        f"AND c.valid_to IS NULL AND c.status = ? ORDER BY {_ORDER}",
        [*subject_parameters, *known_parameters, ClaimStatus.ACTIVE.value],
    )


def as_of(
    entity_id: str,
    valid_at: datetime,
    *,
    predicate: str | None = None,
    known_at: datetime | None = None,
) -> tuple[str, list[Any]]:
    """The claims valid at ``valid_at``, as believed now or at ``known_at``."""
    _require_aware("valid_at", valid_at)
    known, known_parameters = _known(known_at)
    subject, subject_parameters = _subject(entity_id, predicate)
    return (
        f"SELECT c.* FROM claims c WHERE {subject} AND {known} "  # noqa: S608 - constant SQL; values are bound
        "AND c.valid_from <= ? AND (c.valid_to IS NULL OR c.valid_to > ?) "
        f"AND c.status IN (?, ?) ORDER BY {_ORDER}",
        [
            *subject_parameters,
            *known_parameters,
            valid_at,
            valid_at,
            ClaimStatus.ACTIVE.value,
            ClaimStatus.SUPERSEDED.value,
        ],
    )


def timeline(entity_id: str, *, predicate: str | None = None) -> tuple[str, list[Any]]:
    """Every current version, of any status, with its outgoing ``SUPERSEDED_BY`` links.

    One row per claim and link; a claim without a link has ``NULL`` link columns. A single
    statement, so that claims and links come from the same snapshot.
    """
    known, known_parameters = _known(None)
    subject, subject_parameters = _subject(entity_id, predicate)
    return (
        "SELECT c.*, l.to_claim_id AS link_to, l.tx_from AS link_tx_from FROM claims c "  # noqa: S608 - constant SQL; values are bound
        "LEFT JOIN claim_links l ON l.from_claim_id = c.claim_id AND l.kind = ? "
        f"WHERE {subject} AND {known} ORDER BY {_ORDER}, l.tx_from, l.to_claim_id",
        [LinkKind.SUPERSEDED_BY.value, *subject_parameters, *known_parameters],
    )


def _subject(entity_id: str, predicate: str | None) -> tuple[str, list[Any]]:
    condition = f"c.subject_id IN ({ENTITY_GROUP})"
    if predicate is None:
        return condition, [entity_id]
    return f"{condition} AND c.predicate = ?", [entity_id, predicate]


def _known(known_at: datetime | None) -> tuple[str, list[Any]]:
    """The transaction-time condition: the open rows, or those open at ``known_at``."""
    if known_at is None:
        return "c.tx_to IS NULL", []
    _require_aware("known_at", known_at)
    return "c.tx_from <= ? AND (c.tx_to IS NULL OR c.tx_to > ?)", [known_at, known_at]


def _require_aware(name: str, value: datetime) -> None:
    # DuckDB would read a naive datetime in the machine's local time zone.
    if value.utcoffset() is None:
        raise StoreError(f"{name} must be timezone-aware")
