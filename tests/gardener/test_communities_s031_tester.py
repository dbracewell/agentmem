"""S-031 tester checks for community detection and summaries.

These cover what ``tests/gardener/test_communities.py`` leaves open: that a failed summary is
*logged*, that the fixed seed is the one Louvain gets (including across processes, where Python's
hash seed and the store's insertion order both change), and that ``MemoryEngine`` hands the
gardener-tier model and the embedder to the job.
"""

import json
import logging
import subprocess
import sys
import threading
from datetime import timedelta

import networkx as nx
import pytest

from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.engine import MemoryEngine
from agentmem.gardener import communities
from agentmem.gardener.jobs import COMMUNITIES
from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import Chunk, Claim, Document, Entity, Provenance
from agentmem.store.base import Store
from agentmem.store.duckdb_store import DuckDBStore

EMBEDDER = HashingEmbedder()
LOGGER = "agentmem.gardener.communities"


def add_entity(store: Store, clock, name: str) -> Entity:
    now = clock.now()
    return store.add_entity(
        Entity(name=name, norm_name=name.lower(), type="thing", created_at=now, updated_at=now)
    )


def link(store: Store, clock, subject: Entity, obj: Entity) -> None:
    """One current claim ``subject related_to obj``, with its own document for provenance."""
    clock.advance(timedelta(hours=1))
    now = clock.now()
    claim = Claim(
        subject_id=subject.entity_id,
        predicate="related_to",
        object_entity_id=obj.entity_id,
        object_norm=obj.norm_name,
        valid_from=now,
        tx_from=now,
        confidence=0.8,
    )
    doc = Document(source_id="src", path=claim.claim_id, content_hash="h", mtime=now, tx_from=now)
    piece = Chunk(ord=0, text="t", text_hash="t", start_offset=0, end_offset=1)
    chunk = store.put_document(doc, [piece]).chunks[0]
    store.insert_claim(
        claim,
        [
            Provenance(
                claim_id=claim.claim_id,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                extractor_model="fake",
                added_at=now,
            )
        ],
    )


def two_clusters(store: Store, clock) -> dict[str, Entity]:
    """Two disconnected clusters: alpha-beta-gamma and delta-epsilon."""
    nodes = {
        name: add_entity(store, clock, name)
        for name in ("alpha", "beta", "gamma", "delta", "epsilon")
    }
    link(store, clock, nodes["alpha"], nodes["beta"])
    link(store, clock, nodes["beta"], nodes["gamma"])
    link(store, clock, nodes["delta"], nodes["epsilon"])
    return nodes


@pytest.fixture
def store(fixed_clock):
    with DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id=EMBEDDER.model_id, embed_dim=EMBEDDER.dim
    ) as opened:
        yield opened


@pytest.fixture
def graph(store, fixed_clock):
    return two_clusters(store, fixed_clock)


def test_a_failed_summary_is_logged(store, graph, caplog):
    """AC: a failing community is logged, not only counted."""
    llm = ScriptedLLM(LLMError("boom"), "fine")

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        stats = communities.refresh(store, llm, EMBEDDER)

    assert stats.failed == 1 and stats.summarised == 1
    records = [
        record
        for record in caplog.records
        if record.name == LOGGER and record.levelno >= logging.WARNING
    ]
    assert len(records) == 1
    assert "com_" in records[0].getMessage()
    assert "LLMError" in records[0].getMessage()


def test_an_empty_summary_is_a_failure_not_an_empty_row(store, graph):
    """A blank reply counts as a failed community, and no empty row is stored."""
    llm = ScriptedLLM("one", "   ")
    stats = communities.refresh(store, llm, EMBEDDER)
    assert stats.failed == 1 and stats.summarised == 1
    assert [c.summary for c in store.list_communities()] == ["one"]


def test_louvain_is_called_with_the_fixed_seed(store, graph, monkeypatch):
    """AC: determinism comes from a fixed seed handed to Louvain, by default and per call."""
    seen: list[dict] = []
    real = nx.community.louvain_communities

    def spy(graph, **kwargs):
        seen.append(kwargs)
        return real(graph, **kwargs)

    monkeypatch.setattr(nx.community, "louvain_communities", spy)

    communities.detect(store)
    communities.detect(store, seed=7)

    assert [call["seed"] for call in seen] == [communities.SEED, 7]
    assert communities.SEED == 42


class _StopAfterFirstReply:
    """Wraps an LLM and raises the gardener stop flag after the first summary comes back."""

    def __init__(self, inner: ScriptedLLM, stop: threading.Event) -> None:
        self.inner = inner
        self.stop = stop
        self.model_id = inner.model_id

    def complete(self, prompt: str, *, max_tokens: int | None = None) -> str:
        reply = self.inner.complete(prompt, max_tokens=max_tokens)
        self.stop.set()
        return reply


def test_stop_event_ends_the_refresh_early(store, graph):
    """A gardener stop between communities must not keep calling the model."""
    stop = threading.Event()
    inner = ScriptedLLM("one", "two")
    llm = _StopAfterFirstReply(inner, stop)

    stats = communities.refresh(store, llm, EMBEDDER, stop=stop)

    assert stats.communities == 1 and stats.summarised == 1 and stats.failed == 0
    assert len(inner.calls) == 1
    assert [c.summary for c in store.list_communities()] == ["one"]


def test_a_stop_set_before_the_job_runs_does_nothing(store, graph):
    stop = threading.Event()
    stop.set()
    llm = ScriptedLLM("one", "two")

    stats = communities.refresh(store, llm, EMBEDDER, stop=stop)

    assert stats.as_dict() == {
        "communities": 0,
        "summarised": 0,
        "unchanged": 0,
        "failed": 0,
        "deleted": 0,
    }
    assert llm.calls == [] and store.list_communities() == []


# Build the same graph in a separate process, in either insertion order, and print the
# communities as entity names with their member_hash. Entity, claim and version ids are pinned so
# the hashes are comparable between runs.
_SCRIPT = """
import json
from datetime import UTC, datetime, timedelta

from agentmem.embed.hashing import HashingEmbedder
from agentmem.gardener import communities
from agentmem.models import Chunk, Claim, Document, Entity, Provenance
from agentmem.store.duckdb_store import DuckDBStore

NAMES = ["alpha", "beta", "gamma", "kappa", "delta", "epsilon", "zeta"]
EDGES = [
    ("alpha", "beta"), ("beta", "gamma"), ("gamma", "alpha"), ("alpha", "kappa"),
    ("beta", "kappa"), ("delta", "epsilon"), ("epsilon", "zeta"), ("zeta", "delta"),
    ("gamma", "delta"),
]

embedder = HashingEmbedder()
clock = [datetime(2025, 1, 1, tzinfo=UTC)]


def stamp():
    clock[0] += timedelta(seconds=1)
    return clock[0]


with DuckDBStore(":memory:", embed_model_id=embedder.model_id, embed_dim=embedder.dim) as store:
    names = NAMES[::-1] if ORDER == "rev" else NAMES
    entities = {}
    for name in names:
        entities[name] = store.add_entity(
            Entity(
                entity_id="ent_" + name,
                name=name,
                norm_name=name,
                type="thing",
                created_at=stamp(),
                updated_at=stamp(),
            )
        )
    edges = EDGES[::-1] if ORDER == "rev" else EDGES
    for subject, obj in edges:
        now = stamp()
        claim = Claim(
            version_id=f"ver_{subject}_{obj}",
            claim_id=f"clm_{subject}_{obj}",
            subject_id=entities[subject].entity_id,
            predicate="related_to",
            object_entity_id=entities[obj].entity_id,
            object_norm=entities[obj].norm_name,
            valid_from=now,
            tx_from=now,
            confidence=0.8,
        )
        doc = Document(
            source_id="src", path=claim.claim_id, content_hash="h", mtime=now, tx_from=now
        )
        piece = Chunk(ord=0, text="t", text_hash="t", start_offset=0, end_offset=1)
        chunk = store.put_document(doc, [piece]).chunks[0]
        store.insert_claim(
            claim,
            [
                Provenance(
                    claim_id=claim.claim_id,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    extractor_model="fake",
                    added_at=now,
                )
            ],
        )
    out = [
        {
            "community_id": found.community_id,
            "member_hash": found.member_hash,
            "members": sorted(m.removeprefix("ent_") for m in found.member_ids),
        }
        for found in communities.detect(store)
    ]
    out.sort(key=lambda item: item["community_id"])
    print(json.dumps(out, sort_keys=True))
"""


def _run(tmp_path, hash_seed: str, order: str) -> list[dict]:
    script = tmp_path / "probe.py"
    script.write_text(f'ORDER = "{order}"\n' + _SCRIPT)
    done = subprocess.run(  # noqa: S603 - a fixed script in tmp_path, run by this interpreter
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONHASHSEED": hash_seed, "PATH": "/usr/bin:/bin"},
        timeout=120,
    )
    return json.loads(done.stdout)


@pytest.mark.integration
def test_detection_is_reproducible_across_processes(tmp_path):
    """AC: a fixed seed makes detection reproducible, not just stable within one process."""
    first = _run(tmp_path, "1", "fwd")

    assert first == _run(tmp_path, "1", "fwd")
    assert first == _run(tmp_path, "97", "fwd")
    assert first == _run(tmp_path, "1", "rev")
    assert sorted(sorted(item["members"]) for item in first) == [
        ["alpha", "beta", "gamma", "kappa"],
        ["delta", "epsilon", "zeta"],
    ]


def test_engine_gives_the_job_the_gardener_model_and_embedder(fixed_clock, hashing_embedder):
    """``run_gardener_once`` must wire the gardener-tier client and the embedder into the job."""
    gardener_llm = ScriptedLLM("About alpha.", "About delta.", model_id="gardener-model")
    router = ModelRouter(
        small={
            TaskClass.EXTRACTION: ScriptedLLM(),
            TaskClass.GARDENER: gardener_llm,
            TaskClass.SYNTHESIS: ScriptedLLM(),
        }
    )
    with MemoryEngine.open(
        Settings(db_path=":memory:"), clock=fixed_clock, embedder=hashing_embedder, router=router
    ) as engine:
        two_clusters(engine._store, fixed_clock)

        report = engine.run_gardener_once([COMMUNITIES])

        assert [run.job for run in report.runs] == [COMMUNITIES]
        assert report.runs[0].error is None
        assert report.runs[0].stats["summarised"] == 2
        assert len(gardener_llm.calls) == 2
        stored = engine._store.list_communities()
        assert sorted(c.summary for c in stored) == ["About alpha.", "About delta."]
        assert {c.summary_model for c in stored} == {"gardener-model"}
        assert all(c.embedding is not None for c in stored)
