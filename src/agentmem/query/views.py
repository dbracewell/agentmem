"""The one place a ``Claim`` becomes a ``ClaimView`` (shared by the engine and retrieval)."""

from collections.abc import Callable, Sequence
from datetime import datetime

from agentmem.models import Claim, ClaimLink, ClaimView, LinkKind, ProvenanceView
from agentmem.store.base import Store


def _entity_name(store: Store, entity_id: str) -> str:
    entity = store.get_canonical_entity(entity_id)
    return entity.name if entity else entity_id


def build_claim_view(
    store: Store,
    claim: Claim,
    *,
    score: float | None = None,
    known_at: datetime | None = None,
    links: Sequence[ClaimLink] | None = None,
    link_holds: Callable[[Claim, ClaimLink], bool] | None = None,
) -> ClaimView:
    """A claim with names resolved, its ``SUPERSEDED_BY`` successor and live provenance.

    With ``known_at``, links and provenance recorded after that time are left out. ``links``
    replaces the stored successor links (the timeline already has them); otherwise the stored
    links are read and, when ``link_holds`` is given, filtered by it.
    """
    if links is None:
        links = [
            link
            for link in store.get_claim_links(claim.claim_id, kind=LinkKind.SUPERSEDED_BY)
            if link.from_claim_id == claim.claim_id
            and (known_at is None or link.tx_from <= known_at)
            and (link_holds is None or link_holds(claim, link))
        ]
    if claim.object_entity_id is not None:
        obj = _entity_name(store, claim.object_entity_id)
    else:
        obj = claim.object_literal or claim.object_norm
    provenance: list[ProvenanceView] = []
    for record in store.get_provenance(claim.claim_id, live_only=True):
        if known_at is not None and record.added_at > known_at:
            continue
        document = store.get_document(record.doc_id)
        provenance.append(
            ProvenanceView(
                path=document.path if document else "",
                chunk_id=record.chunk_id,
                quote=record.quote,
            )
        )
    return ClaimView(
        claim_id=claim.claim_id,
        version_id=claim.version_id,
        subject_id=claim.subject_id,
        subject=_entity_name(store, claim.subject_id),
        predicate=claim.predicate,
        object_entity_id=claim.object_entity_id,
        object=obj,
        valid_from=claim.valid_from,
        valid_from_precision=claim.valid_from_precision,
        valid_to=claim.valid_to,
        tx_from=claim.tx_from,
        tx_to=claim.tx_to,
        status=claim.status,
        confidence=claim.confidence,
        needs_review=claim.needs_review,
        superseded_by=links[0].to_claim_id if links else None,
        provenance=provenance,
        score=score,
    )
