from agentmem.config import Settings
from agentmem.engine import MemoryEngine


def test_engine_ingests_a_file_and_reports_stats(engine, tmp_path):
    note = tmp_path / "note.md"
    note.write_text("# Title\n\nAda works at Acme.\n")
    report = engine.ingest_path(note)
    assert report.files_ingested == 1
    assert engine.stats().documents == 1
    assert engine.ingest_path(note).files_unchanged == 1


def test_engine_ingests_a_directory_and_skips_hidden_files(engine, tmp_path):
    (tmp_path / "a.md").write_text("alpha")
    (tmp_path / ".hidden.md").write_text("secret")
    report = engine.ingest_path(tmp_path)
    assert report.files_ingested == 1


def test_engine_delete_path_removes_the_document(engine, tmp_path):
    note = tmp_path / "n.md"
    note.write_text("alpha")
    engine.ingest_path(note)
    report = engine.delete_path(note)
    assert report.files_deleted == 1
    assert engine.delete_path(note).files_deleted == 0


def test_engine_open_without_embedder_does_not_load_a_model():
    settings = Settings.model_validate(
        {"db_path": ":memory:", "embedding": {"provider": "hashing"}}
    )
    with MemoryEngine.open(settings) as opened:
        assert opened.stats().documents == 0
