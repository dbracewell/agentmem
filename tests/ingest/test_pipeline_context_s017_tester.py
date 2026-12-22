"""Tester checks for S-017: SourceConfig.project, engine wiring, and ClaimExtractionStep context."""

import pytest

from agentmem.config import ResolverSettings, Settings, SourceConfig, load_settings
from agentmem.engine import MemoryEngine
from agentmem.extract.extractor import ClaimExtractor
from agentmem.extract.predicates import PredicateRegistry
from agentmem.extract.prompts import extraction_prompt
from agentmem.extract.resolver import EntityResolver
from agentmem.ingest import pipeline as pipeline_mod
from agentmem.ingest.pipeline import ClaimExtractionStep, IngestPipeline
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass
from agentmem.models import Document, Source, SourceKind
from agentmem.store.duckdb_store import DuckDBStore

EMPTY = {"claims": []}


def _router(llm):
    return ModelRouter(small={task: llm for task in TaskClass})


def test_source_config_project_max_length_and_toml(tmp_path):
    exact_100 = "p" * 100
    assert SourceConfig(path="x", project=f"  {exact_100}  ").project == exact_100
    assert SourceConfig(path="x", project=None).project is None

    with pytest.raises(ValueError):
        SourceConfig(path="x", project="")

    with pytest.raises(ValueError):
        SourceConfig(path="x", project=" " + "p" * 101)

    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    cfg = tmp_path / "agentmem.toml"
    cfg.write_text(
        f'[[sources]]\npath = "{src_dir}"\nproject = "  Lanternfish  "\n'
        f'[[sources]]\npath = "{tmp_path / "other"}"\n'
    )
    settings = load_settings(cfg)
    assert [s.project for s in settings.sources] == ["Lanternfish", None]


def test_engine_passes_sources_to_extraction_step(tmp_path, fixed_clock, hashing_embedder):
    named = tmp_path / "named"
    plain_readme = tmp_path / "plain_readme"
    plain_dir = tmp_path / "plain_dir"
    for root in (named, plain_readme, plain_dir):
        (root / "sub").mkdir(parents=True)
        (root / "sub" / "serve.py").write_text("DEFAULT_PORT = 9200\n")
    (plain_readme / "README.md").write_text("# Lanternfish\n\nDocs.\n")

    settings = Settings(
        db_path=":memory:",
        sources=[
            SourceConfig(path=named, project="X"),
            SourceConfig(path=plain_readme),
            SourceConfig(path=plain_dir),
        ],
    )
    llm = ScriptedLLM(EMPTY, EMPTY, EMPTY)
    with MemoryEngine.open(
        settings, clock=fixed_clock, embedder=hashing_embedder, router=_router(llm)
    ) as engine:
        engine.ingest_path(named)
        engine.ingest_path(plain_readme)
        engine.ingest_path(plain_dir)

    prompts = llm.prompts
    # named/sub/serve.py -> configured project "X"
    assert 'Source path: "sub/serve.py"' in prompts[0]
    assert 'Project: "X"' in prompts[0]
    # plain_readme/README.md and plain_readme/sub/serve.py -> README heading "Lanternfish"
    assert any(
        'Source path: "sub/serve.py"' in p and 'Project: "Lanternfish"' in p for p in prompts
    )
    # plain_dir/sub/serve.py -> root directory name "plain_dir"
    assert any('Source path: "sub/serve.py"' in p and 'Project: "plain_dir"' in p for p in prompts)


def test_engine_add_observation_with_and_without_metadata_path(fixed_clock, hashing_embedder):
    settings = Settings(db_path=":memory:")
    llm = ScriptedLLM(EMPTY, EMPTY, EMPTY)
    with MemoryEngine.open(
        settings, clock=fixed_clock, embedder=hashing_embedder, router=_router(llm)
    ) as engine:
        engine.add_observation(
            "DEFAULT_PORT = 9200\n",
            source="agent",
            metadata={"path": "repo/serve.py", "project": "Lanternfish"},
        )
        engine.add_observation("Alice lives in Paris.")
        engine.add_observation("Bob lives in Rome.", source="session_1")

    with_path, without_default, without_session = llm.prompts
    assert 'Source path: "repo/serve.py"' in with_path
    assert 'Project: "Lanternfish"' in with_path
    assert "The source text is code." in with_path

    assert without_default == extraction_prompt("Alice lives in Paris.")
    assert without_session == extraction_prompt("Bob lives in Rome.")


def test_project_precedence_and_cache(tmp_path, fixed_clock, hashing_embedder, monkeypatch):
    root = tmp_path / "app"
    root.mkdir()
    (root / "README.md").write_text("# ReadmeProject\n")
    (root / "a.py").write_text("A = 1\n")
    (root / "b.py").write_text("B = 2\n")

    nested = root / "sub"
    nested.mkdir()
    (nested / "c.py").write_text("C = 3\n")

    store = DuckDBStore(
        ":memory:", clock=fixed_clock, embed_model_id="h", embed_dim=hashing_embedder.dim
    )
    calls = []
    real = pipeline_mod.project_for_root

    def spy(path):
        calls.append(path)
        return real(path)

    monkeypatch.setattr(pipeline_mod, "project_for_root", spy)

    llm = ScriptedLLM(EMPTY, EMPTY, EMPTY)
    step = ClaimExtractionStep(
        store,
        ClaimExtractor(llm),
        EntityResolver(store, hashing_embedder, ResolverSettings(), clock=fixed_clock),
        PredicateRegistry.load(),
        clock=fixed_clock,
        sources=[SourceConfig(path=root), SourceConfig(path=nested, project="Nested")],
    )
    pipeline = IngestPipeline(store, hashing_embedder, clock=fixed_clock, extract=step)
    pipeline.ingest_file(root / "a.py")
    pipeline.ingest_file(root / "b.py")
    pipeline.ingest_file(nested / "c.py")

    # project_for_root is called once for root and cached for b.py; nested uses its config.
    assert calls == [root]
    assert 'Project: "ReadmeProject"' in llm.prompts[0]
    assert 'Project: "ReadmeProject"' in llm.prompts[1]
    assert 'Source path: "c.py"' in llm.prompts[2]
    assert 'Project: "Nested"' in llm.prompts[2]

    # SourceConfig.project beats metadata.project; metadata.project beats project_for_root.
    src = Source(root_path=str(root), kind=SourceKind.CODE, added_at=fixed_clock.now())
    store.add_source(src)
    meta_doc = Document(
        source_id=src.source_id,
        path=str(root / "a.py"),
        content_hash="h1",
        mtime=fixed_clock.now(),
        tx_from=fixed_clock.now(),
        metadata={"project": "MetaProject"},
    )
    assert step._context(meta_doc).project == "MetaProject"

    nested_doc = meta_doc.model_copy(update={"path": str(nested / "c.py")})
    assert step._context(nested_doc).project == "Nested"
