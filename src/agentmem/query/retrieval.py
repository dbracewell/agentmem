"""Hybrid retrieval: chunk vectors, entity matches and their claims, fused with RRF (§2 Query).

Signals:

* ``chunk``: vector search over current chunks.
* ``name``: entities whose name or alias occurs in the query.
* ``entity``: entities close to the query by embedding.
* ``support``: claims whose live provenance points at a retrieved chunk.

Claims come from the entities matched by name or embedding, current or as of a time. Each list
is fused with reciprocal rank fusion, so an item found by several signals outranks one found
by a single signal. Ties are broken by id, so the result is deterministic.
"""

import re
from collections import defaultdict
from collections.abc import Hashable, Sequence
from datetime import datetime
from typing import TypeVar

from agentmem.embed.base import Embedder
from agentmem.models import (
    Claim,
    ClaimView,
    EntityView,
    LinkKind,
    Provenance,
    ProvenanceView,
    QueryType,
    SearchResult,
    Snippet,
)
from agentmem.names import normalize_name
from agentmem.store.base import ChunkHit, Store

RRF_K = 60

# The result of ``retrieve``: the MCP output shape of §4.3.
RetrievalResult = SearchResult

T = TypeVar("T", bound=Hashable)

_WORDS = re.compile(r"\w+")


def rrf_fuse(rankings: Sequence[Sequence[T]], k: int = RRF_K) -> list[tuple[T, float]]:
    """Fuse ranked lists (best first): each item scores the sum of ``1 / (k + rank)``.

    Best first; equal scores keep the order of first appearance, so the result is deterministic.
    """
    scores: dict[T, float] = defaultdict(float)
    first: dict[T, int] = {}
    for ranking in rankings:
        seen: set[T] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] += 1.0 / (k + rank)
            first.setdefault(item, len(first))
    return sorted(scores.items(), key=lambda pair: (-pair[1], first[pair[0]]))


def _words(text: str) -> str:
    return " ".join(_WORDS.findall(normalize_name(text)))


class HybridRetriever:
    """Answers a query from the store with snippets, entities and claims."""

    def __init__(self, store: Store, embedder: Embedder, *, rrf_k: int = RRF_K) -> None:
        self._store = store
        self._embedder = embedder
        self._rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        k: int = 10,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
    ) -> RetrievalResult:
        """Up to ``k`` snippets, entities and claims for ``query``.

        ``as_of`` returns the claims valid then instead of the current ones; ``known_at`` limits
        them to what was recorded by that transaction time. Snippets are always current chunks.
        Times must be timezone-aware.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        if not query.strip():
            return RetrievalResult(query_type=QueryType.HYBRID)
        vec = [float(x) for x in self._embedder.embed([query])[0]]
        # Fetch more than ``k`` so fusion has candidates beyond each signal's own top.
        pool = max(k * 3, 20)

        chunk_hits = [h for h in self._store.search_chunks(vec, pool) if h.score > 0]
        name_ids = self._name_matches(query)
        entity_hits = [h for h in self._store.search_entities(vec, pool) if h.score > 0]
        vector_ids = [h.entity.entity_id for h in entity_hits]
        entity_scores = {h.entity.entity_id: h.score for h in entity_hits}

        claims: dict[str, Claim] = {}
        by_name: list[str] = []
        by_vector: list[str] = []
        for ids, ranked in ((name_ids, by_name), (vector_ids, by_vector)):
            for entity_id in ids:
                for claim in self._claims_of(entity_id, as_of, known_at):
                    claims.setdefault(claim.claim_id, claim)
                    ranked.append(claim.claim_id)

        chunk_rank = {hit.chunk.chunk_id: i for i, hit in enumerate(chunk_hits)}
        supported: dict[str, int] = {}
        for claim_id in claims:
            ranks = [
                chunk_rank[p.chunk_id]
                for p in self._provenance(claim_id, known_at)
                if p.chunk_id in chunk_rank
            ]
            if ranks:
                supported[claim_id] = min(ranks)
        by_support = sorted(supported, key=lambda cid: (supported[cid], cid))

        fused_claims = rrf_fuse([by_name, by_vector, by_support], self._rrf_k)[:k]
        fused_entities = rrf_fuse([name_ids, vector_ids], self._rrf_k)[:k]
        support_chunks = self._support_chunks(by_support[:k], chunk_rank, known_at)
        fused_chunks = rrf_fuse(
            [[h.chunk.chunk_id for h in chunk_hits], support_chunks], self._rrf_k
        )

        return RetrievalResult(
            query_type=QueryType.HYBRID,
            claims=[self._claim_view(claims[cid], score, known_at) for cid, score in fused_claims],
            entities=[
                view
                for eid, score in fused_entities
                if (view := self._entity_view(eid, entity_scores.get(eid, score)))
            ],
            snippets=self._snippets(chunk_hits, fused_chunks, k),
        )

    def named_entities(self, query: str) -> list[str]:
        """Canonical entity ids whose name or alias occurs in ``query``, most specific first."""
        return self._name_matches(query)

    def view_claim(
        self, claim: Claim, score: float = 0.0, known_at: datetime | None = None
    ) -> ClaimView:
        """A claim with names resolved, links and provenance (limited to ``known_at``)."""
        return self._claim_view(claim, score, known_at)

    # --- signals -----------------------------------------------------------

    def _name_matches(self, query: str) -> list[str]:
        """Canonical entities named in the query, longest (most specific) name first."""
        padded = f" {_words(query)} "
        found: dict[str, int] = {}
        for entry in self._store.list_entity_names():
            name = _words(entry.norm_name)
            if name and f" {name} " in padded:
                found[entry.canonical_id] = max(found.get(entry.canonical_id, 0), len(name))
        return sorted(found, key=lambda eid: (-found[eid], eid))

    def _claims_of(
        self, entity_id: str, as_of: datetime | None, known_at: datetime | None
    ) -> list[Claim]:
        if as_of is not None:
            return self._store.query_as_of(entity_id, as_of, known_at=known_at)
        return self._store.query_current(entity_id, known_at=known_at)

    def _provenance(self, claim_id: str, known_at: datetime | None) -> list[Provenance]:
        records = self._store.get_provenance(claim_id, live_only=True)
        if known_at is None:
            return records
        return [p for p in records if p.added_at <= known_at]

    def _support_chunks(
        self, claim_ids: list[str], chunk_rank: dict[str, int], known_at: datetime | None
    ) -> list[str]:
        """Retrieved chunks that back the best claims, in claim order."""
        out: list[str] = []
        for claim_id in claim_ids:
            for p in self._provenance(claim_id, known_at):
                if p.chunk_id in chunk_rank and p.chunk_id not in out:
                    out.append(p.chunk_id)
        return out

    # --- views -------------------------------------------------------------

    def _snippets(
        self, hits: list[ChunkHit], fused: list[tuple[str, float]], k: int
    ) -> list[Snippet]:
        by_id = {h.chunk.chunk_id: h for h in hits}
        snippets: list[Snippet] = []
        for chunk_id, _ in fused[:k]:
            hit = by_id[chunk_id]
            document = self._store.get_document(hit.chunk.doc_id) if hit.chunk.doc_id else None
            snippets.append(
                Snippet(
                    path=document.path if document else "",
                    chunk_id=chunk_id,
                    text=hit.chunk.text,
                    score=hit.score,
                )
            )
        return snippets

    def _entity_view(self, entity_id: str, score: float) -> EntityView | None:
        entity = self._store.get_canonical_entity(entity_id)
        if entity is None:
            return None
        aliases = [a.alias for a in self._store.list_aliases(entity.entity_id)]
        return EntityView(
            entity_id=entity.entity_id,
            name=entity.name,
            type=entity.type,
            aliases=aliases,
            score=score,
        )

    def _entity_name(self, entity_id: str) -> str:
        entity = self._store.get_canonical_entity(entity_id)
        return entity.name if entity else entity_id

    def _claim_view(self, claim: Claim, score: float, known_at: datetime | None) -> ClaimView:
        if claim.object_entity_id is not None:
            obj = self._entity_name(claim.object_entity_id)
        else:
            obj = claim.object_literal or claim.object_norm
        successors = [
            link.to_claim_id
            for link in self._store.get_claim_links(claim.claim_id, kind=LinkKind.SUPERSEDED_BY)
            if link.from_claim_id == claim.claim_id
            and (known_at is None or link.tx_from <= known_at)
        ]
        provenance: list[ProvenanceView] = []
        for p in self._provenance(claim.claim_id, known_at):
            document = self._store.get_document(p.doc_id)
            provenance.append(
                ProvenanceView(
                    path=document.path if document else "", chunk_id=p.chunk_id, quote=p.quote
                )
            )
        return ClaimView(
            claim_id=claim.claim_id,
            version_id=claim.version_id,
            subject_id=claim.subject_id,
            subject=self._entity_name(claim.subject_id),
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
            superseded_by=successors[0] if successors else None,
            provenance=provenance,
            score=score,
        )
