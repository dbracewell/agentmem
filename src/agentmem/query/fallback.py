"""Which source passages the answer step sees when claims are not enough (ADR-0012 §2).

Passages are chosen from the chunks closest to the query plus the chunks that back the retrieved
claims. Only the newest version of each source path counts (all of its documents, when several
share ``metadata["version"]``), and a chunk whose claims the Gardener has already superseded is
left out, so the fallback cannot bring back a historical value.
"""

from collections.abc import Sequence
from datetime import datetime

import numpy as np

from agentmem.config import Settings
from agentmem.embed.base import Embedder
from agentmem.models import Chunk, Claim, ClaimStatus, ClaimView, Document, SourcePassage
from agentmem.store.base import Store

_CANDIDATE_FACTOR = 4
"""Vector candidates fetched per passage wanted, to leave room for the filters."""


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    left, right = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    norm = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(left @ right) / norm if norm > 0.0 else 0.0


def _source_path(document: Document) -> str:
    """The source path of a document: observations carry it in their metadata."""
    for key in ("path", "source"):
        value = document.metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return document.path


def _historical(claim: Claim, as_of: datetime | None) -> bool:
    if claim.status in (ClaimStatus.SUPERSEDED, ClaimStatus.RETRACTED):
        return True
    if as_of is not None:
        return claim.valid_from > as_of or (claim.valid_to is not None and claim.valid_to <= as_of)
    return False


class SourceFallback:
    def __init__(self, store: Store, embedder: Embedder, settings: Settings) -> None:
        self._store = store
        self._embedder = embedder
        self._settings = settings

    def best_claim_score(
        self, query_vec: Sequence[float], claims: Sequence[ClaimView]
    ) -> float | None:
        """The max cosine of the query with the claim statements, or ``None`` without claims."""
        if not claims:
            return None
        texts = [f"{c.subject} {c.predicate} {c.object}" for c in claims]
        vectors = self._embedder.embed(texts)
        return max(_cosine(query_vec, row) for row in vectors)

    def passages(
        self,
        query: str,
        query_vec: Sequence[float],
        claims: Sequence[ClaimView],
        *,
        as_of: datetime | None = None,
        known_at: datetime | None = None,
    ) -> list[SourcePassage]:
        """The best ``fallback_max_passages`` source passages for ``query``, best first."""
        limit = self._settings.query.fallback_max_passages
        timed = as_of is not None or known_at is not None
        scored: dict[str, tuple[Chunk, float]] = {}
        for hit in self._store.search_chunks(
            query_vec, limit * _CANDIDATE_FACTOR, include_history=timed
        ):
            scored[hit.chunk.chunk_id] = (hit.chunk, hit.score)
        for view in claims:
            for prov in view.provenance:
                if prov.chunk_id in scored:
                    continue
                chunk = self._store.get_chunk(prov.chunk_id)
                if chunk is not None:
                    scored[chunk.chunk_id] = (chunk, self._chunk_score(query_vec, chunk))

        current_docs: list[Document] | None = None
        newest: dict[str, set[str]] = {}
        documents: dict[str, Document | None] = {}
        out: list[SourcePassage] = []
        for chunk, score in sorted(scored.values(), key=lambda item: -item[1]):
            if chunk.doc_id is None:
                continue
            if chunk.doc_id not in documents:
                documents[chunk.doc_id] = self._store.get_document(chunk.doc_id)
            document = documents[chunk.doc_id]
            if document is None:
                continue
            path = _source_path(document)
            if path not in newest:
                if current_docs is None:
                    current_docs = self._store.list_current_documents()
                newest[path] = self._newest(path, current_docs, as_of, known_at)
            if document.doc_id not in newest[path]:
                continue
            if self._only_superseded(chunk.chunk_id, as_of):
                continue
            out.append(
                SourcePassage(
                    chunk_id=chunk.chunk_id,
                    path=path,
                    at=document.mtime,
                    text=chunk.text,
                    score=score,
                )
            )
        return out[:limit]

    def _chunk_score(self, query_vec: Sequence[float], chunk: Chunk) -> float:
        vector = chunk.embedding
        if vector is None:
            vector = [float(x) for x in self._embedder.embed([chunk.text])[0]]
        return _cosine(query_vec, vector)

    def _newest(
        self,
        path: str,
        current_docs: Sequence[Document],
        as_of: datetime | None,
        known_at: datetime | None,
    ) -> set[str]:
        """The ids of the documents of a source path's newest version at or before ``as_of``.

        A file has versions under one document path; observations share a source path through
        their metadata, one document each. A long input is several documents with the same
        ``metadata["version"]``; without that key the version is the single newest document.
        """
        versions = {d.doc_id: d for d in current_docs if _source_path(d) == path}
        for d in self._store.document_history(path):
            versions[d.doc_id] = d
        timed = as_of is not None or known_at is not None
        kept = [
            d
            for d in versions.values()
            if (as_of is None or d.mtime <= as_of)
            and (known_at is None or d.tx_from <= known_at)
            # Without a time cut only current versions count (a deleted file has none).
            and (timed or d.tx_to is None)
        ]
        if not kept:
            return set()
        latest = max(kept, key=lambda d: (d.mtime, d.tx_from))
        version = latest.metadata.get("version")
        if version is None:
            return {latest.doc_id}
        return {d.doc_id for d in kept if d.metadata.get("version") == version}

    def _only_superseded(self, chunk_id: str, as_of: datetime | None) -> bool:
        """True if the chunk backs claims and every one of them is historical."""
        claim_ids = {p.claim_id for p in self._store.get_chunk_provenance(chunk_id, live_only=True)}
        if not claim_ids:
            return False
        for claim_id in claim_ids:
            claim = self._store.get_claim(claim_id)
            if claim is not None and not _historical(claim, as_of):
                return False
        return True
