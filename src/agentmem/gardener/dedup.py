"""Merge duplicate entities without destroying anything, and undo a merge (ADR-0002).

A merge points the losers' ``canonical_id`` at the winner, copies their names to the winner as
aliases, writes an audit row to ``merges`` and re-runs contradiction resolution for the keys
the winner now has. Claims are never rewritten or deleted. Entities of different types never
merge.
"""

import threading
from collections.abc import Sequence
from typing import NamedTuple

from agentmem.clock import Clock, SystemClock
from agentmem.extract.predicates import PredicateRegistry
from agentmem.extract.resolver import _same_marks, lexical_key, trigram_jaccard
from agentmem.gardener.contradictions import resolve
from agentmem.models import AliasSource, Entity, EntityAlias, MergeRecord
from agentmem.store.base import ClaimKey, Store, StoreError


class MergeError(ValueError):
    """A merge or undo that cannot be done."""


def merge(
    store: Store,
    winner: str,
    losers: Sequence[str],
    reason: str,
    score: float,
    *,
    registry: PredicateRegistry | None = None,
    clock: Clock | None = None,
    overwrite_only: bool = False,
) -> MergeRecord:
    """Merge ``losers`` into ``winner`` and return the audit record.

    Ids that are already merged are read through their canonical entity. Losers that already
    are the winner are skipped. Raise ``MergeError`` (nothing changed) for an unknown entity,
    entities of different types or nothing left to merge.
    """
    target = _canonical(store, winner)
    chosen: list[Entity] = []
    for loser_id in losers:
        loser = _canonical(store, loser_id)
        if loser.entity_id == target.entity_id or any(
            loser.entity_id == c.entity_id for c in chosen
        ):
            continue
        if loser.type != target.type:
            raise MergeError(
                f"cannot merge {loser.entity_id} ({loser.type}) into "
                f"{target.entity_id} ({target.type}): different types"
            )
        chosen.append(loser)
    if not chosen:
        raise MergeError(f"nothing to merge into {target.entity_id}")

    now = (clock or SystemClock()).now()
    for loser in chosen:
        store.set_canonical(loser.entity_id, target.entity_id)
        store.add_alias(
            EntityAlias(
                entity_id=target.entity_id,
                alias=loser.name,
                norm_alias=loser.norm_name,
                source=AliasSource.MERGE,
                added_at=now,
            )
        )
    record = MergeRecord(
        winner_id=target.entity_id,
        loser_ids=[c.entity_id for c in chosen],
        reason=reason,
        score=score,
        created_at=now,
    )
    store.insert_merge(record)
    _re_resolve(store, target.entity_id, registry, overwrite_only)
    return record


def undo(
    store: Store,
    merge_id: str,
    *,
    registry: PredicateRegistry | None = None,
    overwrite_only: bool = False,
) -> MergeRecord:
    """Restore the losers of a merge as their own canonical entities and mark it undone.

    Entities that were merged into a loser stay with it. Aliases the merge copied are removed.
    Claim versions are left as they are: anything the merge caused to be superseded stays
    superseded, with its history, until contradiction resolution is run again.
    """
    record = store.get_merge(merge_id)
    if record is None:
        raise MergeError(f"unknown merge {merge_id}")
    if record.undone_at is not None:
        raise MergeError(f"merge {merge_id} was already undone")
    losers = []
    for loser_id in record.loser_ids:
        loser = store.get_entity(loser_id)
        if loser is None:
            raise MergeError(f"merge {merge_id}: unknown entity {loser_id}")
        if loser.merged_into is None:
            raise MergeError(f"merge {merge_id}: {loser_id} is not merged any more")
        losers.append(loser)

    keys = _keys(store, record.winner_id) | {k for e in losers for k in _keys(store, e.entity_id)}
    for loser in losers:
        group = {m.entity_id: m for m in store.list_entity_members(loser.entity_id)}
        store.set_canonical(loser.entity_id, loser.entity_id)
        # Members that were merged through this loser go back to it, parents first.
        below = [m for m in group.values() if _leads_to(group, m, loser.entity_id)]
        for member in sorted(below, key=lambda m: _depth(group, m)):
            if member.merged_into is not None:
                store.set_canonical(member.entity_id, member.merged_into)
        store.remove_merge_alias(record.winner_id, loser.norm_name)
    try:
        undone = store.mark_merge_undone(merge_id)
    except StoreError as error:
        raise MergeError(str(error)) from error
    keys |= {k for e in losers for k in _keys(store, e.entity_id)}
    _resolve(store, keys, registry, overwrite_only)
    return undone


class Candidate(NamedTuple):
    """A pair of canonical entities that look like one: ``winner`` is the older."""

    winner: str
    loser: str
    score: float
    lexical: float


def find_candidates(
    store: Store,
    *,
    threshold: float,
    lexical_threshold: float,
    neighbours: int = 5,
    stop: threading.Event | None = None,
) -> list[Candidate]:
    """Blocking: pairs of the same type with embedding cosine >= ``threshold`` and similar names.

    A pair below either threshold is never returned. Pairs whose merge was undone are skipped,
    so that an undo is not merged again by the next run. Oldest entity first, best score first.
    """
    refused = {
        frozenset((m.winner_id, loser))
        for m in store.list_merges()
        if m.undone_at
        for loser in m.loser_ids
    }
    order: dict[str, int] = {}
    for name in store.list_entity_names():
        order.setdefault(name.canonical_id, len(order))
    found: dict[frozenset[str], Candidate] = {}
    for entity_id in order:
        if stop is not None and stop.is_set():
            break
        entity = store.get_entity(entity_id)
        if entity is None or entity.embedding is None or entity.merged_into is not None:
            continue
        for hit in store.search_entities(entity.embedding, neighbours + 1):
            other = hit.entity
            pair = frozenset((entity.entity_id, other.entity_id))
            if other.entity_id == entity.entity_id or pair in found or pair in refused:
                continue
            if other.type != entity.type or hit.score < threshold:
                continue
            lexical = _lexical(entity.name, other.name)
            if lexical < lexical_threshold:
                continue
            first, second = sorted((entity, other), key=lambda e: (e.created_at, e.entity_id))
            found[pair] = Candidate(first.entity_id, second.entity_id, float(hit.score), lexical)
    return sorted(found.values(), key=lambda c: (-c.score, c.winner, c.loser))


def _lexical(first: str, second: str) -> float:
    a, b = lexical_key(first), lexical_key(second)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if not _same_marks(a, b):
        return 0.0
    return trigram_jaccard(a, b)


def _canonical(store: Store, entity_id: str) -> Entity:
    entity = store.get_canonical_entity(entity_id)
    if entity is None:
        raise MergeError(f"unknown entity {entity_id}")
    return entity


def _leads_to(group: dict[str, Entity], entity: Entity, root: str) -> bool:
    """Whether following ``merged_into`` from ``entity`` reaches ``root`` (not ``root`` itself)."""
    seen = {entity.entity_id}
    current = entity.merged_into
    while current is not None and current not in seen:
        if current == root:
            return True
        seen.add(current)
        parent = group.get(current)
        current = parent.merged_into if parent else None
    return False


def _depth(group: dict[str, Entity], entity: Entity) -> int:
    depth = 0
    current = entity.merged_into
    while current is not None and current in group and depth <= len(group):
        depth += 1
        current = group[current].merged_into
    return depth


def _keys(store: Store, entity_id: str) -> set[ClaimKey]:
    canonical = store.get_canonical_entity(entity_id)
    if canonical is None:
        return set()
    return {ClaimKey(canonical.entity_id, c.predicate) for c in store.list_claims(entity_id)}


def _re_resolve(
    store: Store, entity_id: str, registry: PredicateRegistry | None, overwrite_only: bool = False
) -> None:
    _resolve(store, _keys(store, entity_id), registry, overwrite_only)


def _resolve(
    store: Store,
    keys: set[ClaimKey],
    registry: PredicateRegistry | None,
    overwrite_only: bool = False,
) -> None:
    resolve(
        store,
        registry or PredicateRegistry.load(),
        sorted(keys),
        overwrite_only=overwrite_only,
    )
