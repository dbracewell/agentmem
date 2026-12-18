"""Rule-based contradiction resolution (architecture §3 "Contradiction rules", ADR-0004).

A key is ``(canonical subject, predicate)``. Claims that state the same object corroborate one
another and are folded into one. For a ``single`` predicate the remaining claims form a chain
in valid time: each one is closed where the next begins and linked ``SUPERSEDED_BY`` it.
``multi`` predicates never conflict. No claim row is deleted: every change is a new version,
and a claim folded into another one is kept as ``archived``.

Between claims that valid time cannot order, the one whose date was stated later wins. A claim
that takes its date from a claim folded into it also takes that claim's place in such a tie.

The new claims are already stored when they are resolved, so :meth:`resolve` compares all the
claims of a key and writes only what differs. Running it again therefore changes nothing.
"""

import threading
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import datetime

from agentmem.config import GardenerSettings
from agentmem.extract.predicates import Cardinality, PredicateRegistry
from agentmem.models import Claim, ClaimLink, ClaimStatus, LinkKind, TimePrecision
from agentmem.store.base import ClaimKey, Store

# The inline fast path and the Gardener sweep run on different threads of one process.
_LOCK = threading.Lock()

_CHANGEABLE = (
    "valid_from",
    "valid_from_precision",
    "valid_to",
    "status",
    "confidence",
    "ref_count",
    "last_referenced_at",
    "needs_review",
    "cause",
)


@dataclass
class ResolveReport:
    """How many claims one call folded into another, closed, and newly flagged."""

    corroborated: int = 0
    superseded: int = 0
    flagged: int = 0


@dataclass(frozen=True)
class _Node:
    """A claim as it is going to be stored."""

    stored: Claim
    claim: Claim
    first_seen: tuple
    """When the claim was first believed; revisions move ``tx_from``, this does not move."""
    dated_at: tuple
    """``first_seen`` of the claim that first stated this one's date; orders ties."""
    norms: frozenset[str]
    """Every ``object_norm`` of this claim and of the claims folded into it."""
    object_ids: frozenset[str]
    """The canonical object entities of the same claims."""

    def with_claim(self, **changes: object) -> "_Node":
        return replace(self, claim=self.claim.model_copy(update=changes))


class ContradictionResolver:
    def __init__(
        self,
        store: Store,
        registry: PredicateRegistry,
        *,
        review_margin: float = GardenerSettings().review_margin,
        overwrite_only: bool = False,
    ) -> None:
        self._store = store
        self._registry = registry
        self._review_margin = review_margin
        # Ablation (--overwrite-only): the only way this class ever overwrites a claim row.
        self._overwrite_only = overwrite_only

    def resolve(self, keys: Iterable[ClaimKey]) -> ResolveReport:
        """Apply the contradiction rules to each key and mark its claims consolidated."""
        report = ResolveReport()
        with _LOCK:
            for key in dict.fromkeys(keys):
                self._resolve_key(key, report)
        return report

    def _resolve_key(self, key: ClaimKey, report: ResolveReport) -> None:
        claims = self._store.list_claims(key.subject_id, predicate=key.predicate)
        live = (ClaimStatus.ACTIVE, ClaimStatus.SUPERSEDED)
        nodes = self._nodes(claims, live)
        single = self._registry.cardinality(key.predicate) is Cardinality.SINGLE
        if self._overwrite_only and single:
            self._overwrite_key(claims, nodes, report)
            return

        folded: list[tuple[_Node, str]] = []  # (archived node, claim_id that absorbed it)
        # A chain folds only neighbours in time; multi-valued objects have no sequence.
        chain = _order_and_fold(nodes, folded, neighbours_only=single)
        links: list[tuple[str, str, LinkKind]] = []
        flagged: set[str] = set()
        if single:
            self._supersede(chain, links, flagged)

        absorbed_by = {node.claim.claim_id: target for node, target in folded}
        for claim_id, target in absorbed_by.items():
            while target in absorbed_by:
                target = absorbed_by[target]
            links.append((target, claim_id, LinkKind.CORROBORATED_BY))
            # Before the revisions, so an interrupted run cannot leave evidence behind.
            for record in self._store.get_provenance(claim_id):
                self._store.add_provenance(record.model_copy(update={"claim_id": target}))

        current = {claim.claim_id: claim for claim in claims}
        for node in [*chain, *(n for n, _ in folded)]:
            changes = {
                name: getattr(node.claim, name)
                for name in _CHANGEABLE
                if getattr(node.claim, name) != getattr(node.stored, name)
            }
            if node.stored.status is ClaimStatus.ACTIVE and "status" in changes:
                if changes["status"] is ClaimStatus.SUPERSEDED:
                    report.superseded += 1
            if changes.get("needs_review"):
                report.flagged += 1
            if changes or not node.stored.consolidated:
                changes["consolidated"] = True
                revised = self._store.revise_claim(node.stored.version_id, changes)
                current[revised.claim_id] = revised
        report.corroborated += len(folded)

        # Retracted and archived claims take no part, but the sweep must not see them again.
        self._store.mark_consolidated(
            [c.version_id for c in claims if c.status not in live and not c.consolidated]
        )
        for source, target, kind in links:
            self._store.add_claim_link(
                ClaimLink(
                    from_claim_id=source,
                    to_claim_id=target,
                    kind=kind,
                    tx_from=current[source].tx_from,
                )
            )

    def _overwrite_key(
        self, claims: list[Claim], nodes: list[_Node], report: ResolveReport
    ) -> None:
        """The ``--overwrite-only`` ablation: the oldest row takes the newest claim's content.

        No version is added, nothing is closed and no link is written, so no history is kept.
        The other rows are archived in place.
        """
        ordered = [n.stored for n in _in_valid_order(nodes)]
        if len(ordered) > 1:
            oldest, newest = ordered[0], ordered[-1]
            content = {
                name: getattr(newest, name)
                for name in (
                    "object_entity_id",
                    "object_literal",
                    "object_norm",
                    "valid_from",
                    "valid_from_precision",
                    "valid_to",
                    "confidence",
                )
            }
            self._store.overwrite_claim_in_place(
                oldest.version_id,
                {**content, "status": ClaimStatus.ACTIVE, "consolidated": True},
            )
            for other in ordered[1:]:
                self._store.overwrite_claim_in_place(
                    other.version_id, {"status": ClaimStatus.ARCHIVED, "consolidated": True}
                )
            report.superseded += len(ordered) - 1
        self._store.mark_consolidated([c.version_id for c in claims if not c.consolidated])

    def _nodes(self, claims: list[Claim], live: tuple[ClaimStatus, ...]) -> list[_Node]:
        """The claims that take part, in the order in which their dates were stated."""
        originals = {c.claim_id: self._store.claim_history(c.claim_id)[0] for c in claims}
        absorbed_by = {
            c.claim_id: (c.cause or "").removeprefix("contradiction:")
            for c in claims
            if c.status is ClaimStatus.ARCHIVED and (c.cause or "").startswith("contradiction:")
        }
        supporters: dict[str, list[Claim]] = {}
        for claim_id, original in originals.items():
            target = claim_id
            while target in absorbed_by:
                target = absorbed_by[target]
            supporters.setdefault(target, []).append(original)

        nodes = []
        for claim in claims:
            if claim.status not in live:
                continue
            first_seen = (originals[claim.claim_id].tx_from, claim.claim_id)
            stated = [
                (c.tx_from, c.claim_id)
                for c in supporters.get(claim.claim_id, [])
                if _date(c) == _date(claim)
            ]
            stating = [claim, *supporters.get(claim.claim_id, [])]
            node_claim = claim
            if claim.status is ClaimStatus.SUPERSEDED and (claim.cause or "").startswith(
                "contradiction:"
            ):
                # Closed by an earlier run: start again from the end the sources stated, since
                # claims learned since may have given it another successor, or none.
                ends = [c.valid_to for c in supporters[claim.claim_id]]
                closed_ends = [e for e in ends if e is not None]
                node_claim = claim.model_copy(
                    update={
                        "valid_to": None if len(closed_ends) < len(ends) else max(closed_ends),
                        "status": ClaimStatus.ACTIVE,
                        "cause": None,
                    }
                )
            norms = frozenset(c.object_norm for c in stating)
            object_ids = frozenset(
                self._canonical_id(c.object_entity_id)
                for c in stating
                if c.object_entity_id is not None
            )
            dated_at = min(stated, default=first_seen)
            nodes.append(_Node(claim, node_claim, first_seen, dated_at, norms, object_ids))
        return sorted(nodes, key=lambda node: node.dated_at)

    def _canonical_id(self, entity_id: str) -> str:
        entity = self._store.get_canonical_entity(entity_id)
        return entity.entity_id if entity else entity_id

    def _supersede(
        self, chain: list[_Node], links: list[tuple[str, str, LinkKind]], flagged: set[str]
    ) -> None:
        """Close every claim of ``chain`` where its successor begins."""
        for index in range(len(chain) - 1):
            old, new = chain[index].claim, chain[index + 1].claim
            boundary = max(old.valid_from, new.valid_from)
            valid_to = boundary if old.valid_to is None else min(old.valid_to, boundary)
            # A claim that was closed by something other than this resolver keeps its cause.
            if valid_to != old.valid_to or old.status is not ClaimStatus.SUPERSEDED:
                chain[index] = chain[index].with_claim(
                    valid_to=valid_to,
                    status=ClaimStatus.SUPERSEDED,
                    cause=f"contradiction:{new.claim_id}",
                )
            links.append((old.claim_id, new.claim_id, LinkKind.SUPERSEDED_BY))
            # Rounded so that 0.9 and 0.8 are not "closer" than a margin of 0.1.
            gap = round(abs(old.confidence - new.confidence), 9)
            if _tied(old, new) and gap < self._review_margin:
                flagged.update((old.claim_id, new.claim_id))
        for index, node in enumerate(chain):
            if node.claim.claim_id in flagged:
                chain[index] = node.with_claim(needs_review=True)


def _unknown(claim: Claim) -> bool:
    return claim.valid_from_precision is TimePrecision.UNKNOWN


def _date(claim: Claim) -> tuple:
    return claim.valid_from, claim.valid_from_precision


def _tied(a: Claim, b: Claim) -> bool:
    """Whether valid time cannot say which of two claims is newer."""
    return a.valid_from == b.valid_from or (_unknown(a) and _unknown(b))


def _same_object(a: _Node, b: _Node) -> bool:
    return not (a.norms.isdisjoint(b.norms) and a.object_ids.isdisjoint(b.object_ids))


def _in_valid_order(nodes: list[_Node]) -> list[_Node]:
    """Order by ``valid_from``; between equal dates the one stated later comes later.

    The timestamp of an unknown date says little, so such a claim never sorts before one of
    unknown date stated earlier: it is placed as if it were at least as late. Comparing the
    claims pair by pair instead would not give a consistent order once known dates are mixed in.
    """
    placed: list[tuple[datetime, _Node]] = []
    latest_unknown: datetime | None = None
    for node in sorted(nodes, key=lambda n: n.dated_at):
        at = node.claim.valid_from
        if _unknown(node.claim):
            at = latest_unknown = max(at, latest_unknown or at)
        placed.append((at, node))
    return [node for _, node in sorted(placed, key=lambda item: item[0])]


def _order_and_fold(
    nodes: list[_Node], folded: list[tuple[_Node, str]], *, neighbours_only: bool
) -> list[_Node]:
    """Fold until nothing more merges, so the order rests on the claims a later run will see."""
    while True:
        chain = _fold(_in_valid_order(nodes), folded, neighbours_only)
        if len(chain) == len(nodes):
            return chain
        nodes = chain


def _continues(previous: _Node, node: _Node) -> bool:
    """Whether ``node`` states the object of ``previous`` with no gap in time between them."""
    end = previous.claim.valid_to
    return _same_object(previous, node) and (end is None or node.claim.valid_from <= end)


def _fold(
    ordered: list[_Node], folded: list[tuple[_Node, str]], neighbours_only: bool
) -> list[_Node]:
    """Merge claims that state the same object for one unbroken stretch of time."""
    chain: list[_Node] = []
    for node in ordered:
        earlier = range(len(chain))
        if neighbours_only:
            earlier = earlier[-1:]
        index = next((i for i in earlier if _continues(chain[i], node)), None)
        if index is None:
            chain.append(node)
            continue
        kept, dropped = sorted((chain[index], node), key=lambda n: n.first_seen)
        chain[index] = _corroborate(kept, dropped)
        folded.append(
            (
                dropped.with_claim(
                    status=ClaimStatus.ARCHIVED, cause=f"contradiction:{kept.claim.claim_id}"
                ),
                kept.claim.claim_id,
            )
        )
    return chain


def _corroborate(node: _Node, support: _Node) -> _Node:
    """``node`` with the support of ``support``, which states the same thing."""
    claim, other = node.claim, support.claim
    dated = [c for c in (claim, other) if not _unknown(c)]
    start = min(dated, key=lambda c: c.valid_from) if dated else claim
    open_ended = claim.valid_to is None or other.valid_to is None
    merged_end = (
        None
        if claim.valid_to is None or other.valid_to is None
        else max(claim.valid_to, other.valid_to)
    )
    seen = [t for t in (claim.last_referenced_at, other.last_referenced_at) if t is not None]
    dated_at = min(
        (n.dated_at for n in (node, support) if _date(n.claim) == _date(start)),
        default=node.dated_at,
    )
    merged = replace(
        node,
        dated_at=dated_at,
        norms=node.norms | support.norms,
        object_ids=node.object_ids | support.object_ids,
    )
    return merged.with_claim(
        valid_from=start.valid_from,
        valid_from_precision=start.valid_from_precision,
        valid_to=merged_end,
        status=ClaimStatus.ACTIVE if open_ended else claim.status,
        # Noisy-OR: independent support raises confidence and never passes 1.
        confidence=min(1.0, 1 - (1 - claim.confidence) * (1 - other.confidence)),
        ref_count=claim.ref_count + other.ref_count,
        last_referenced_at=max(seen, default=None),
        needs_review=claim.needs_review or other.needs_review,
    )


def resolve(
    store: Store,
    registry: PredicateRegistry,
    keys: Iterable[ClaimKey],
    *,
    review_margin: float = GardenerSettings().review_margin,
    overwrite_only: bool = False,
) -> ResolveReport:
    """:meth:`ContradictionResolver.resolve` as a function."""
    return ContradictionResolver(
        store, registry, review_margin=review_margin, overwrite_only=overwrite_only
    ).resolve(keys)
