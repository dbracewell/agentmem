"""Community detection and summaries (F-7, architecture §2).

Canonical entities linked by claims form a graph; Louvain (fixed seed) splits it into
communities, and each is summarised by the gardener-tier model. A community is stored with a
``member_hash`` over its members and the current claims about them, so a later run only
re-summarises the communities whose hash changed.
"""

import hashlib
import logging
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import networkx as nx

from agentmem.clock import Clock, SystemClock
from agentmem.embed.base import Embedder
from agentmem.llm.base import LLMClient
from agentmem.models import Claim, ClaimStatus, Community
from agentmem.store.base import Store

logger = logging.getLogger(__name__)

SEED = 42
MIN_SIZE = 2
MAX_FACTS = 40
SUMMARY_TOKENS = 400


@dataclass
class Detected:
    """One detected community: sorted canonical entity ids and the claims about them."""

    community_id: str
    member_ids: list[str]
    claims: list[Claim]
    member_hash: str


@dataclass
class RefreshStats:
    communities: int = 0
    summarised: int = 0
    unchanged: int = 0
    failed: int = 0
    deleted: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "communities": self.communities,
            "summarised": self.summarised,
            "unchanged": self.unchanged,
            "failed": self.failed,
            "deleted": self.deleted,
        }


def _current_claims(store: Store, entity_id: str) -> list[Claim]:
    return [
        c
        for c in store.list_claims(entity_id)
        if c.tx_to is None and c.valid_to is None and c.status == ClaimStatus.ACTIVE
    ]


def detect(
    store: Store, *, seed: int = SEED, stop: threading.Event | None = None
) -> list[Detected]:
    """Detect communities of at least ``MIN_SIZE`` canonical entities, deterministically."""
    canonical = sorted({n.canonical_id for n in store.list_entity_names()})
    claims_of: dict[str, list[Claim]] = {}
    weights: Counter[tuple[str, str]] = Counter()
    for entity_id in canonical:
        if stop is not None and stop.is_set():
            return []
        claims = sorted(_current_claims(store, entity_id), key=lambda c: c.version_id)
        claims_of[entity_id] = claims
        for claim in claims:
            if claim.object_entity_id is None:
                continue
            target = store.get_canonical_entity(claim.object_entity_id)
            if target is None or target.entity_id == entity_id:
                continue
            low, high = sorted((entity_id, target.entity_id))
            weights[(low, high)] += 1
    graph: nx.Graph = nx.Graph()
    for (a, b), weight in sorted(weights.items()):
        graph.add_edge(a, b, weight=weight)
    if graph.number_of_nodes() == 0:
        return []
    groups = nx.community.louvain_communities(graph, weight="weight", seed=seed)
    found: list[Detected] = []
    for group in sorted((sorted(g) for g in groups), key=lambda g: g[0]):
        if len(group) < MIN_SIZE:
            continue
        claims = [c for member in group for c in claims_of.get(member, [])]
        digest = hashlib.sha256()
        digest.update("\n".join(group).encode())
        digest.update(b"\x00")
        digest.update("\n".join(c.version_id for c in claims).encode())
        cid = "com_" + hashlib.sha256(group[0].encode()).hexdigest()[:20]
        found.append(Detected(cid, group, claims, digest.hexdigest()))
    return found


def _prompt(store: Store, community: Detected) -> str:
    names: dict[str, str] = {}

    def name(entity_id: str | None) -> str:
        if entity_id is None:
            return "?"
        if entity_id not in names:
            entity = store.get_canonical_entity(entity_id)
            names[entity_id] = entity.name if entity is not None else entity_id
        return names[entity_id]

    lines = []
    for claim in community.claims[:MAX_FACTS]:
        obj = name(claim.object_entity_id) if claim.object_entity_id else claim.object_literal
        lines.append(f"- {name(claim.subject_id)} {claim.predicate} {obj}")
    members = ", ".join(name(m) for m in community.member_ids)
    return (
        "Summarise in two or three sentences what this group of related entities is about, "
        "using only the facts below.\n"
        f"Entities: {members}\nFacts:\n" + "\n".join(lines)
    )


def refresh(
    store: Store,
    llm: LLMClient,
    embedder: Embedder,
    *,
    clock: Clock | None = None,
    seed: int = SEED,
    stop: threading.Event | None = None,
) -> RefreshStats:
    """Detect communities and (re-)summarise those whose ``member_hash`` changed.

    A summary that fails is logged and counted; the other communities are still stored.
    """
    clock = clock or SystemClock()
    stats = RefreshStats()
    stored = {c.community_id: c for c in store.list_communities(level=0)}
    detected = detect(store, seed=seed, stop=stop)
    if stop is None or not stop.is_set():
        live = {c.community_id for c in detected}
        for community_id in stored:
            if community_id not in live:
                store.delete_community(community_id)
                stats.deleted += 1
    for community in detected:
        if stop is not None and stop.is_set():
            break
        stats.communities += 1
        old = stored.get(community.community_id)
        if old is not None and old.member_hash == community.member_hash:
            stats.unchanged += 1
            continue
        try:
            summary = llm.complete(_prompt(store, community), max_tokens=SUMMARY_TOKENS).strip()
            if not summary:
                raise ValueError("empty summary")
            vec = [float(x) for x in embedder.embed([summary])[0]]
            store.upsert_community(
                Community(
                    community_id=community.community_id,
                    level=0,
                    member_ids=community.member_ids,
                    summary=summary,
                    summary_model=llm.model_id,
                    member_hash=community.member_hash,
                    embedding=vec,
                    updated_at=clock.now(),
                )
            )
        except Exception as exc:
            logger.warning(
                "community %s: summary failed: %s", community.community_id, type(exc).__name__
            )
            stats.failed += 1
            stats.errors.append(f"{community.community_id}: {type(exc).__name__}")
            continue
        stats.summarised += 1
    return stats
