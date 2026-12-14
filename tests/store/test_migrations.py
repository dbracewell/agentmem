import subprocess
import sys

import duckdb
import pytest

from agentmem.models import IngestLogEntry
from agentmem.store.base import EmbeddingMismatchError, StoreError
from agentmem.store.duckdb_store import DuckDBStore
from agentmem.store.migrate import Migration, load_migrations, migrate

TABLES = {
    "meta",
    "schema_migrations",
    "sources",
    "documents",
    "chunks",
    "entities",
    "entity_aliases",
    "claims",
    "claim_provenance",
    "claim_links",
    "merges",
    "communities",
    "gardener_runs",
    "ingest_log",
    "runs",
}


def versions(connection):
    sql = "SELECT version FROM schema_migrations ORDER BY version"
    return [row[0] for row in connection.execute(sql).fetchall()]


def next_migration():
    version = load_migrations()[-1].version + 1
    return Migration(version, "CREATE TABLE added_later (vec FLOAT[${embed_dim}]);")


def test_migrations_create_every_table_and_run_once(fixed_clock):
    connection = duckdb.connect()
    expected = [migration.version for migration in load_migrations()]

    assert migrate(connection, clock=fixed_clock, embed_dim=4) == expected
    assert migrate(connection, clock=fixed_clock, embed_dim=4) == []

    assert versions(connection) == expected
    names = {row[0] for row in connection.execute("SHOW TABLES").fetchall()}
    assert names == TABLES


def test_reopening_a_database_is_a_no_op(tmp_path, fixed_clock):
    path = tmp_path / "sub" / "memory.duckdb"
    DuckDBStore(path, clock=fixed_clock, embed_model_id="m", embed_dim=4).close()
    with duckdb.connect(str(path)) as connection:
        before = connection.execute("SELECT * FROM schema_migrations").fetchall()

    with DuckDBStore(path, clock=fixed_clock, embed_model_id="m", embed_dim=4) as store:
        assert store.get_meta("schema_version") == str(load_migrations()[-1].version)

    with duckdb.connect(str(path)) as connection:
        assert connection.execute("SELECT * FROM schema_migrations").fetchall() == before


def test_upgrade_from_the_previous_version_keeps_data(tmp_path, fixed_clock):
    path = tmp_path / "memory.duckdb"
    entry = IngestLogEntry(path="a.md", event="created", status="ok", at=fixed_clock.now())
    with DuckDBStore(path, clock=fixed_clock, embed_dim=4) as store:
        store.log_ingest(entry)
    newer = [*load_migrations(), next_migration()]

    # Opened without a dimension, so the upgrade must use the stored one.
    with DuckDBStore(path, clock=fixed_clock, migrations=newer) as store:
        assert store.get_meta("schema_version") == str(newer[-1].version)
        assert store.list_ingest_log() == [entry]

    with duckdb.connect(str(path)) as connection:
        assert versions(connection) == [migration.version for migration in newer]
        types = connection.execute("DESCRIBE added_later").fetchall()
        assert types[0][1] == "FLOAT[4]"


def test_failed_migration_is_rolled_back(fixed_clock):
    connection = duckdb.connect()
    migrate(connection, clock=fixed_clock, embed_dim=4)
    bad = Migration(
        next_migration().version, "CREATE TABLE half (a INTEGER); SELECT * FROM missing;"
    )

    with pytest.raises(StoreError, match="migration"):
        migrate(connection, clock=fixed_clock, embed_dim=4, migrations=[*load_migrations(), bad])

    assert bad.version not in versions(connection)
    assert "half" not in {row[0] for row in connection.execute("SHOW TABLES").fetchall()}


def test_database_from_a_newer_version_is_rejected(tmp_path, fixed_clock):
    path = tmp_path / "memory.duckdb"
    newer = [*load_migrations(), next_migration()]
    DuckDBStore(path, clock=fixed_clock, migrations=newer).close()

    with pytest.raises(StoreError, match="newer"):
        DuckDBStore(path, clock=fixed_clock)


@pytest.mark.parametrize(("model", "dim"), [("other", 4), ("m", 8), ("other", 8)])
def test_embedding_mismatch_is_a_clear_error(tmp_path, model, dim):
    path = tmp_path / "memory.duckdb"
    DuckDBStore(path, embed_model_id="m", embed_dim=4).close()

    with pytest.raises(EmbeddingMismatchError) as error:
        DuckDBStore(path, embed_model_id=model, embed_dim=dim)

    message = str(error.value)
    assert "'m'" in message and "dim 4" in message
    assert repr(model) in message and f"dim {dim}" in message
    with DuckDBStore(path, embed_model_id="m", embed_dim=4) as store:
        assert (store.embed_model_id, store.embed_dim) == ("m", 4)


def test_stored_embedding_settings_are_used_when_none_are_given(tmp_path):
    path = tmp_path / "memory.duckdb"
    DuckDBStore(path, embed_model_id="m", embed_dim=4).close()

    with DuckDBStore(path) as store:
        assert (store.embed_model_id, store.embed_dim) == ("m", 4)


@pytest.mark.parametrize("path", ["", "  ", "a\x00b"])
def test_invalid_paths_are_rejected(path):
    with pytest.raises(StoreError, match="invalid database path"):
        DuckDBStore(path)


def test_a_file_that_is_not_a_database_is_rejected(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("not a database\n" * 1000)

    with pytest.raises(StoreError, match="cannot open"):
        DuckDBStore(path)


@pytest.mark.integration
def test_database_held_by_another_process_is_reported(tmp_path):
    path = tmp_path / "memory.duckdb"
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, duckdb; c = duckdb.connect(sys.argv[1]); "
            "print('ready', flush=True); sys.stdin.read()",
            str(path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "ready"
        with pytest.raises(StoreError, match="in use"):
            DuckDBStore(path)
    finally:
        holder.communicate(timeout=30)
