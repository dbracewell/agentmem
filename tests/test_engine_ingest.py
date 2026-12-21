import os
import stat
from datetime import timedelta

import pytest

from agentmem.config import Settings, load_settings
from agentmem.embed.base import EmbedderError
from agentmem.engine import MemoryEngine, _LazyEmbedder
from agentmem.models import Claim, ClaimStatus, Entity, GraphStats
from agentmem.names import normalize_name
from agentmem.store.base import StoreError


def test_empty_engine_has_empty_stats(engine):
    assert engine.stats() == GraphStats()


def test_ingest_file_is_incremental(engine, tmp_path):
    note = tmp_path / "note.md"
    note.write_text("# Title\n\nAlice lives in Paris.\n")

    first = engine.ingest_path(note)
    second = engine.ingest_path(note)

    assert (first.files_ingested, second.files_unchanged) == (1, 1)
    assert engine.stats().documents == 1
    assert engine.stats().chunks == first.chunks_added


def test_ingest_directory_takes_supported_visible_files(engine, tmp_path):
    (tmp_path / "a.md").write_text("alpha")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("beta")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / "agentmem.toml").write_text('db_path = "x"')
    for hidden in (".git", "node_modules"):
        (tmp_path / hidden).mkdir()
        (tmp_path / hidden / "c.md").write_text("gamma")
    (tmp_path / ".secret.md").write_text("delta")

    report = engine.ingest_path(tmp_path)

    assert report.files_ingested == 2
    assert report.errors == []


def test_directory_scan_does_not_follow_symlinks(engine, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "key.md").write_text("secret")
    root = tmp_path / "root"
    root.mkdir()
    (root / "link.md").symlink_to(outside / "key.md")
    (root / "linked_dir").symlink_to(outside)

    report = engine.ingest_path(root)

    assert (report.files_ingested, report.files_skipped) == (0, 1)


def test_one_bad_file_does_not_stop_the_others(engine, tmp_path):
    (tmp_path / "bad.txt").write_bytes(b"\0\0\0")
    (tmp_path / "good.txt").write_text("fine")

    report = engine.ingest_path(tmp_path)

    assert report.files_ingested == 1
    assert [error.path for error in report.errors] == [str(tmp_path / "bad.txt")]


def test_ingest_missing_path(engine, tmp_path):
    with pytest.raises(FileNotFoundError):
        engine.ingest_path(tmp_path / "nope")


def test_delete_path_of_a_file_and_of_a_directory(engine, tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    for name in ("a.md", "b.md"):
        (folder / name).write_text(name)
    sibling = tmp_path / "notes-2.md"
    sibling.write_text("sibling")
    engine.ingest_path(tmp_path)

    assert engine.delete_path(folder / "a.md").files_deleted == 1
    assert engine.delete_path(folder).files_deleted == 1
    assert engine.delete_path(folder).files_deleted == 0
    assert engine.stats().documents == 1


def test_opening_needs_no_model_and_ingest_reports_a_missing_one(tmp_path, monkeypatch):
    def unavailable(settings):
        raise EmbedderError("no model")

    monkeypatch.setattr("agentmem.engine.create_embedder", unavailable)
    note = tmp_path / "note.md"
    note.write_text("text")

    with MemoryEngine.open(Settings(db_path=tmp_path / "db.duckdb")) as engine:
        assert engine.stats().documents == 0
        with pytest.raises(EmbedderError):
            engine.ingest_path(note)


def test_configured_hashing_embedder_and_reopen(tmp_path):
    settings = Settings(db_path=tmp_path / "db.duckdb", embedding={"provider": "hashing"})
    note = tmp_path / "note.md"
    note.write_text("text")
    with MemoryEngine.open(settings) as engine:
        assert engine.ingest_path(note).errors == []
    with MemoryEngine.open(settings) as engine:
        assert engine.stats().documents == 1


def test_engine_close_closes_store(fixed_clock, hashing_embedder):
    opened = MemoryEngine.open(
        Settings(db_path=":memory:"), clock=fixed_clock, embedder=hashing_embedder
    )
    assert opened.stats() == GraphStats()
    opened.close()
    with pytest.raises(StoreError, match="closed"):
        opened.stats()


def test_ingest_directory_skips_pycache_and_records_unreadable_subdir(engine, tmp_path):
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "cached.py").write_text("x = 1\n")
    (tmp_path / "good.py").write_text("y = 2\n")
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "hidden.md").write_text("secret")

    if os.geteuid() != 0:
        locked.chmod(0)
    try:
        report = engine.ingest_path(tmp_path)
    finally:
        locked.chmod(stat.S_IRWXU)

    if os.geteuid() != 0:
        assert report.files_ingested == 1
        assert [error.path for error in report.errors] == [str(locked)]
    else:
        assert report.files_ingested == 2


def test_ingest_modified_file_updates_chunks_and_current_stats(engine, tmp_path, fixed_clock):
    note = tmp_path / "note.md"
    note.write_text("# A\n\nFirst.\n\n# B\n\nSecond.\n")
    first = engine.ingest_path(note)
    assert (first.files_ingested, first.chunks_added, first.chunks_reused) == (1, 2, 0)

    fixed_clock.advance(timedelta(hours=1))
    note.write_text("# A\n\nFirst.\n\n# B\n\nUpdated.\n")
    second = engine.ingest_path(note)
    assert (second.files_ingested, second.chunks_added, second.chunks_reused) == (1, 1, 1)
    # Stats count current document and current chunks only, not closed history.
    assert engine.stats().documents == 1
    assert engine.stats().chunks == 2


def test_stats_counts_entities_merged_claims_and_versions(engine, tmp_path, fixed_clock):
    note = tmp_path / "note.md"
    note.write_text("Ada works at Acme.")
    engine.ingest_path(note)

    store = engine._store
    now = fixed_clock.now()
    ada = store.add_entity(
        Entity(
            name="Ada",
            norm_name=normalize_name("Ada"),
            type="person",
            created_at=now,
            updated_at=now,
        )
    )
    store.add_entity(
        Entity(
            name="Countess",
            norm_name=normalize_name("Countess"),
            type="person",
            canonical_id=ada.entity_id,
            created_at=now,
            updated_at=now,
        )
    )

    c1 = Claim(
        subject_id=ada.entity_id,
        predicate="works_at",
        object_literal="OldCo",
        object_norm="oldco",
        valid_from=now,
        tx_from=now,
        confidence=0.8,
    )
    c2 = Claim(
        subject_id=ada.entity_id,
        predicate="works_at",
        object_literal="NewCo",
        object_norm="newco",
        valid_from=now,
        tx_from=now,
        confidence=0.9,
    )
    store.insert_claim(c1)
    store.insert_claim(c2)
    fixed_clock.advance(timedelta(hours=1))
    store.revise_claim(c1.version_id, {"status": ClaimStatus.SUPERSEDED})

    stats = engine.stats()
    assert stats == GraphStats(
        documents=1,
        chunks=1,
        entities=1,
        merged_entities=1,
        claims=2,
        active_claims=1,
        claim_versions=3,
        communities=0,
    )


def _engine_for(settings, fixed_clock, hashing_embedder):
    return MemoryEngine.open(settings, clock=fixed_clock, embedder=hashing_embedder)


def test_loaded_custom_config_in_ingested_directory_is_skipped(
    tmp_path, fixed_clock, hashing_embedder
):
    notes = tmp_path / "notes"
    notes.mkdir()
    config = notes / "custom.toml"
    config.write_text('db_path = ":memory:"\n')
    (notes / "note.md").write_text("Alice lives in Paris.")
    (notes / "other.md").write_text("Bob lives in Rome.")
    settings = load_settings(config)
    assert settings.config_path == config.resolve()
    assert "config_path" not in settings.model_dump()

    with _engine_for(settings, fixed_clock, hashing_embedder) as engine:
        report = engine.ingest_path(notes)
        assert report.files_ingested == 2  # ordinary files next to the config still count
        assert engine.stats().documents == 2


def test_ingest_path_in_cache_dir_is_skipped(tmp_path, fixed_clock, hashing_embedder):
    cache = tmp_path / "cache"
    (cache / "model").mkdir(parents=True)
    (cache / "model" / "README.md").write_text("cached readme")
    settings = Settings(db_path=":memory:", embedding={"cache_dir": cache})
    with _engine_for(settings, fixed_clock, hashing_embedder) as engine:
        for target in (cache, cache / "model", cache / "model" / "README.md"):
            report = engine.ingest_path(target)
            assert report.files_ingested == 0
            assert report.files_skipped == 1
        assert engine.stats().documents == 0


def test_source_inside_cache_dir_is_rejected(tmp_path):
    cache = tmp_path / "cache"
    (cache / "src").mkdir(parents=True)
    with pytest.raises(ValueError, match="inside embedding.cache_dir"):
        Settings(
            db_path=":memory:",
            embedding={"cache_dir": cache},
            sources=[{"path": cache / "src"}],
        )


def test_loaded_custom_config_file_ingested_directly_is_skipped(
    tmp_path, fixed_clock, hashing_embedder
):
    notes = tmp_path / "notes"
    notes.mkdir()
    config = notes / "custom.toml"
    config.write_text('db_path = ":memory:"\n')
    settings = load_settings(config)

    with _engine_for(settings, fixed_clock, hashing_embedder) as engine:
        report = engine.ingest_path(config)
        assert report.files_ingested == 0
        assert report.files_skipped == 1
        assert engine.stats().documents == 0


def test_skipped_config_file_does_not_load_the_embedder(tmp_path, fixed_clock, monkeypatch):
    config = tmp_path / "custom.toml"
    config.write_text('db_path = ":memory:"\n')
    settings = load_settings(config)

    def fail_load(self):
        raise AssertionError("embedder must not be loaded")

    monkeypatch.setattr(_LazyEmbedder, "load", fail_load)
    with MemoryEngine.open(settings, clock=fixed_clock) as engine:
        report = engine.ingest_path(config)
        assert report.files_skipped == 1
        assert report.files_ingested == 0


def test_walk_skips_nested_cache_dir_and_keeps_prefix_sibling(
    tmp_path, fixed_clock, hashing_embedder
):
    root = tmp_path / "work"
    cache = root / "models" / "cache"
    sibling = root / "models" / "cache-notes"
    cache.mkdir(parents=True)
    sibling.mkdir(parents=True)
    (cache / "README.md").write_text("cached model readme")
    (sibling / "keep.md").write_text("ordinary note in prefix sibling")
    (root / "models" / "top.md").write_text("ordinary note beside cache")
    settings = Settings(db_path=":memory:", embedding={"cache_dir": cache})

    with _engine_for(settings, fixed_clock, hashing_embedder) as engine:
        report = engine.ingest_path(root)
        assert report.files_ingested == 2
        assert sorted(engine.document_paths()) == sorted(
            [str(sibling / "keep.md"), str(root / "models" / "top.md")]
        )


def test_ingest_path_symlink_into_cache_dir_is_skipped(tmp_path, fixed_clock, hashing_embedder):
    cache = tmp_path / "cache"
    (cache / "model").mkdir(parents=True)
    cached = cache / "model" / "README.md"
    cached.write_text("cached readme")
    link_dir = tmp_path / "link_to_cache"
    link_dir.symlink_to(cache)
    link_file = tmp_path / "link_to_cached.md"
    link_file.symlink_to(cached)
    settings = Settings(db_path=":memory:", embedding={"cache_dir": cache})

    with _engine_for(settings, fixed_clock, hashing_embedder) as engine:
        for target in (link_dir, link_file):
            report = engine.ingest_path(target)
            assert report.files_ingested == 0
            assert report.files_skipped == 1
        assert engine.stats().documents == 0


def test_ingest_path_in_cache_dir_does_not_load_embedder(tmp_path, monkeypatch):
    def unavailable(settings):
        raise EmbedderError("should not be loaded")

    monkeypatch.setattr("agentmem.engine.create_embedder", unavailable)
    cache = tmp_path / "cache"
    cache.mkdir()
    cached = cache / "README.md"
    cached.write_text("cached readme")
    settings = Settings(db_path=tmp_path / "db.duckdb", embedding={"cache_dir": cache})

    with MemoryEngine.open(settings) as engine:
        for target in (cache, cached):
            report = engine.ingest_path(target)
            assert report.files_ingested == 0
            assert report.files_skipped == 1


def test_watcher_reconcile_skips_loaded_custom_config(tmp_path, fixed_clock, hashing_embedder):
    from agentmem.ingest.watcher import SourceWatcher

    notes = tmp_path / "notes"
    notes.mkdir()
    config = notes / "custom.toml"
    config.write_text(f'db_path = ":memory:"\n[[sources]]\npath = "{notes.as_posix()}"\n')
    note = notes / "note.md"
    note.write_text("Alice lives in Paris.")
    settings = load_settings(config)

    with _engine_for(settings, fixed_clock, hashing_embedder) as engine:
        report = SourceWatcher(engine, settings.sources).reconcile()
        assert report.files_ingested == 1
        assert report.files_skipped == 1
        assert engine.document_paths() == [str(note)]
