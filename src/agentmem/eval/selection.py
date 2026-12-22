"""Which questions of a benchmark a run asks (architecture §13.3), and the held-out guard (§13.6).

``eval/protocol/splits.toml``, relative to the working directory, lists the development
conversations of ``locomo`` and ``longmemeval``. Every other question of those two benchmarks is
held out: a run that would ask one is refused unless it is allowed to (ADR-0019 §5). Without the
file there is no guard.
"""

import hashlib
import heapq
import json
import tomllib
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from agentmem.eval.datasets.errors import clean
from agentmem.eval.types import BenchItem

SPLITS_PATH = Path("eval") / "protocol" / "splits.toml"
GUARDED_BENCHMARKS = frozenset({"locomo", "longmemeval"})
DEV = "dev"
HELD_OUT = "held-out"
SPLITS = (DEV, HELD_OUT)
_MAX_SPLITS_BYTES = 64 * 1024
_MAX_LISTED = 2000


class SelectionError(Exception):
    """The requested questions cannot be run: a usage error."""


Question = tuple[str, str]
"""``(item_id, item_hash)`` of one question of a run."""


@dataclass(frozen=True)
class Selected:
    items: Iterable[BenchItem]
    held_out: bool | None
    """Whether ``items`` holds a held-out question; ``None`` if nothing says which those are."""
    questions: tuple[Question, ...] = ()
    """The questions of ``items``, in order."""


class ItemHasher:
    """Hashes items; inputs can be large, so they are hashed again only when they change."""

    def __init__(self) -> None:
        self._inputs: object = None
        self._digest = ""

    def __call__(self, item: BenchItem) -> tuple[str, str]:
        """The digest of the inputs of ``item``, and its ``item_hash``."""
        if item.inputs != self._inputs:
            self._digest = digest([entry.model_dump(mode="json") for entry in item.inputs])
            self._inputs = item.inputs
        as_of = None if item.as_of is None else item.as_of.isoformat()
        return self._digest, digest([item.question, item.gold_answer, as_of, self._digest])


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def identify(items: Iterable[BenchItem]) -> tuple[Question, ...]:
    hasher = ItemHasher()
    return tuple((item.item_id, hasher(item)[1]) for item in items)


def questions_hash(questions: Iterable[Question]) -> str:
    """One hash over the questions of a run, in order."""
    return digest([list(question) for question in questions])


def select(
    items: Iterable[BenchItem],
    *,
    groups: Collection[str] = (),
    sample: int | None = None,
    seed: int = 0,
    limit: int | None = None,
    split: str | None = None,
    development: Collection[str] = frozenset(),
) -> Iterator[BenchItem]:
    """The items of ``groups`` and ``split``, then a sample of those, then the first ``limit``.

    The sample is the ``sample`` items that rank first by ``sha256(seed, item_id)``, in their
    order in ``items``; at most that many are kept in memory. ``development`` names the groups of
    the ``dev`` split. A group that ``items`` does not have raises ``SelectionError`` once
    ``items`` is exhausted.
    """
    chosen = _filter(items, frozenset(groups), split, frozenset(development))
    if sample is not None:
        chosen = _sample(chosen, sample, seed)
    if limit is None:
        yield from chosen
        return
    yield from islice(chosen, limit)
    if groups:
        # An unknown group is reported even if the limit was reached first.
        for _ in chosen:
            pass


def prepare(
    load: Callable[[int | None], Iterable[BenchItem]],
    benchmark: str,
    *,
    groups: Collection[str] = (),
    sample: int | None = None,
    seed: int = 0,
    limit: int | None = None,
    split: str | None = None,
    allow_held_out: bool = False,
) -> Selected:
    """Check the whole selection, then return it; nothing is left to refuse once a run starts.

    ``load(n)`` reads the first ``n`` items of the dataset (all with ``None``) afresh. A sample is
    drawn once and kept. Otherwise the dataset is read once to check it and to identify its
    questions, and again as it is run.
    """
    if sample is not None and sample < 0:
        raise SelectionError("--sample must not be negative")
    guarded = benchmark in GUARDED_BENCHMARKS
    if split is not None and not guarded:
        names = " and ".join(sorted(GUARDED_BENCHMARKS))
        raise SelectionError(f"--split applies to {names} only")
    development = load_development(benchmark) if guarded else None
    if split is not None and development is None:
        raise SelectionError(f"--split needs {SPLITS_PATH}, which is not there")
    narrows = bool(groups) or sample is not None or split is not None

    def stream() -> Iterator[BenchItem]:
        return select(
            load(None if narrows else limit),
            groups=groups,
            sample=sample,
            seed=seed,
            limit=limit,
            split=split,
            development=development or frozenset(),
        )

    held = False

    def check(item: BenchItem) -> None:
        nonlocal held
        if development is None or item.group in development:
            return
        if not allow_held_out:
            raise SelectionError(
                f"this run would ask held-out questions of {benchmark} (such as "
                f"{clean(item.item_id)!r}); pass --held-out to run them, or --split dev for the "
                f"development data only ({SPLITS_PATH})"
            )
        held = True

    items: Iterable[BenchItem]
    checked: Iterable[BenchItem]
    if sample is not None:
        items = checked = list(stream())
    else:
        items, checked = stream(), stream()

    def checking() -> Iterator[BenchItem]:
        for item in checked:
            check(item)
            yield item

    questions = identify(checking())
    unknown = guarded and development is None
    return Selected(items, None if unknown else held, questions)


def load_development(benchmark: str) -> frozenset[str] | None:
    """The development groups of ``benchmark``, or ``None`` if there is no splits file.

    A file that is there but cannot be used raises ``SelectionError``, never "no guard".
    """
    path = SPLITS_PATH
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file():
        raise SelectionError(f"{path} is not a regular file")
    try:
        with path.open("rb") as file:
            data = file.read(_MAX_SPLITS_BYTES + 1)
        if len(data) > _MAX_SPLITS_BYTES:
            raise SelectionError(f"{path} is too large")
        tables = tomllib.loads(data.decode("utf-8"))
    except (OSError, ValueError) as error:
        raise SelectionError(f"cannot read {path}: {clean(str(error))}") from None
    table = tables.get(benchmark, {})
    names = table.get("development", []) if isinstance(table, dict) else None
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise SelectionError(f"{path}: {benchmark}.development must be a list of group ids")
    return frozenset(names)


def _filter(
    items: Iterable[BenchItem],
    groups: frozenset[str],
    split: str | None,
    development: frozenset[str],
) -> Iterator[BenchItem]:
    known: dict[str, None] = {}
    for item in items:
        if groups:
            if item.group is not None:
                known[item.group] = None
            if item.group not in groups:
                continue
        if split is not None and (item.group in development) != (split == DEV):
            continue
        yield item
    unknown = groups - known.keys()
    if unknown:
        listed = ", ".join(clean(name) for name in known)[:_MAX_LISTED]
        raise SelectionError(
            f"unknown group {', '.join(repr(clean(name)) for name in sorted(unknown))}; "
            + (f"known groups: {listed}" if known else "this dataset has no groups")
        )


def _sample(items: Iterable[BenchItem], size: int, seed: int) -> Iterator[BenchItem]:
    # A max-heap on the rank (by negation), so the worst of the kept items is replaced first.
    kept: list[tuple[int, int, BenchItem]] = []
    for position, item in enumerate(items):
        key = json.dumps([seed, item.item_id]).encode()
        entry = (-int.from_bytes(hashlib.sha256(key).digest()), -position, item)
        if len(kept) < size:
            heapq.heappush(kept, entry)
        elif size and entry[:2] > kept[0][:2]:
            heapq.heapreplace(kept, entry)
    for _, _, item in sorted(kept, key=lambda entry: -entry[1]):
        yield item
