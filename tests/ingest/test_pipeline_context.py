"""The source context the extraction step builds per document (F-19, ADR-0013)."""

import pytest

from agentmem.config import ResolverSettings, SourceConfig
from agentmem.extract.extractor import ClaimExtractor
from agentmem.extract.predicates import PredicateRegistry
from agentmem.extract.resolver import EntityResolver
from agentmem.ingest.pipeline import ClaimExtractionStep, IngestPipeline
from agentmem.llm.fake import ScriptedLLM
from agentmem.models import Document, Source, SourceKind
from agentmem.store.duckdb_store import DuckDBStore

EMPTY = {"claims": []}


@pytest.fixture
def store(fixed_clock, hashing_embedder):
    return DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id="h", embed_dim=hashing_embedder.dim
    )


def _step(store, llm, embedder, clock, sources=()):
    return ClaimExtractionStep(
        store,
        ClaimExtractor(llm),
        EntityResolver(store, embedder, ResolverSettings(), clock=clock),
        PredicateRegistry.load(),
        clock=clock,
        sources=sources,
    )


def _ingest(store, embedder, clock, step, *paths):
    pipeline = IngestPipeline(store, embedder, clock=clock, extract=step)
    for path in paths:
        pipeline.ingest_file(path)


def test_configured_project_and_detected_project(tmp_path, store, fixed_clock, hashing_embedder):
    named = tmp_path / "named"
    plain = tmp_path / "plain"
    for root in (named, plain):
        root.mkdir()
        (root / "serve.py").write_text("DEFAULT_PORT = 9200\n")
    (plain / "README.md").write_text("# Lanternfish\n\nA thing.\n")
    llm = ScriptedLLM(EMPTY, EMPTY, EMPTY)
    step = _step(
        store,
        llm,
        hashing_embedder,
        fixed_clock,
        [SourceConfig(path=named, project="  X "), SourceConfig(path=plain)],
    )
    _ingest(store, hashing_embedder, fixed_clock, step, named / "serve.py", plain / "serve.py")
    assert 'Source path: "serve.py"' in llm.prompts[0]
    assert 'Project: "X"' in llm.prompts[0]
    assert 'Project: "Lanternfish"' in llm.prompts[1]


def test_root_directory_name_when_nothing_names_the_project(
    tmp_path, store, fixed_clock, hashing_embedder
):
    root = tmp_path / "widgets"
    root.mkdir()
    (root / "a.py").write_text("X = 1\n")
    llm = ScriptedLLM(EMPTY)
    step = _step(store, llm, hashing_embedder, fixed_clock, [SourceConfig(path=root)])
    _ingest(store, hashing_embedder, fixed_clock, step, root / "a.py")
    assert 'Project: "widgets"' in llm.prompts[0]


def test_observation_with_path_gets_a_context_and_one_without_does_not(
    store, fixed_clock, hashing_embedder
):
    llm = ScriptedLLM(EMPTY, EMPTY)
    step = _step(store, llm, hashing_embedder, fixed_clock)
    src = Source(root_path="repo", kind=SourceKind.OBSERVATION, added_at=fixed_clock.now())
    store.add_source(src)

    def doc(metadata):
        return Document(
            source_id=src.source_id,
            path="observation:o1",
            content_hash="h",
            mtime=fixed_clock.now(),
            tx_from=fixed_clock.now(),
            metadata=metadata,
        )

    assert step._context(doc({"source": "agent"})) is None
    assert step._context(doc({})) is None
    context = step._context(doc({"path": "repo/serve.py", "project": "Lanternfish"}))
    assert context is not None
    assert (context.path, context.project, context.kind) == (
        "repo/serve.py",
        "Lanternfish",
        SourceKind.CODE,
    )


def test_source_config_project_is_stripped_and_bounded():
    assert SourceConfig(path="x", project="  P ").project == "P"
    with pytest.raises(ValueError):
        SourceConfig(path="x", project="   ")
    with pytest.raises(ValueError):
        SourceConfig(path="x", project="a" * 101)
