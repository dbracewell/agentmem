import pytest

from agentmem.config import Settings
from agentmem.embed.base import EmbedderError
from agentmem.engine import MemoryEngine
from agentmem.models import GraphStats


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
