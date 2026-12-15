import duckdb
import pytest

from agentmem.clock import SystemClock
from agentmem.store.base import StoreError
from agentmem.store.migrate import (
    Migration,
    applied_versions,
    has_table,
    load_migrations,
    migrate,
)


def test_shipped_migrations_load_in_order_from_package_data():
    versions = [m.version for m in load_migrations()]
    assert versions == sorted(versions)
    assert versions[0] == 1


def test_load_migrations_rejects_bad_names_duplicates_and_empty_dirs(tmp_path):
    with pytest.raises(StoreError, match="no migrations"):
        load_migrations(tmp_path)
    (tmp_path / "0001_a.sql").write_text("SELECT 1")
    (tmp_path / "bad.sql").write_text("SELECT 1")
    with pytest.raises(StoreError, match="invalid migration file name"):
        load_migrations(tmp_path)
    (tmp_path / "bad.sql").unlink()
    (tmp_path / "0001_dup.sql").write_text("SELECT 2")
    with pytest.raises(StoreError, match="two migrations have version 1"):
        load_migrations(tmp_path)
    (tmp_path / "0001_dup.sql").unlink()
    assert [m.version for m in load_migrations(tmp_path)] == [1]


def test_migrate_is_idempotent_and_records_versions():
    connection = duckdb.connect(":memory:")
    first = migrate(connection, clock=SystemClock(), embed_dim=8, meta={"embed_model_id": "m"})
    assert first
    assert migrate(connection, clock=SystemClock(), embed_dim=8) == []
    assert applied_versions(connection) == set(first)
    assert has_table(connection, "schema_migrations")
    assert not has_table(connection, "nope")
    value = connection.execute("SELECT value FROM meta WHERE key = 'embed_model_id'").fetchone()
    assert value == ("m",)


def test_migrate_refuses_a_database_from_the_future():
    connection = duckdb.connect(":memory:")
    migrate(connection, clock=SystemClock(), embed_dim=8)
    connection.execute("INSERT INTO schema_migrations VALUES (9999, now())")
    with pytest.raises(StoreError, match="newer than this agentmem"):
        migrate(connection, clock=SystemClock(), embed_dim=8)


def test_failed_migration_rolls_back_and_raises_store_error():
    connection = duckdb.connect(":memory:")
    migrate(connection, clock=SystemClock(), embed_dim=8)
    broken = Migration(5000, "CREATE TABLE ok_table (a INT); SELECT * FROM missing_table;")
    with pytest.raises(StoreError, match="migration 5000 failed"):
        migrate(connection, clock=SystemClock(), embed_dim=8, migrations=[broken])
    assert not has_table(connection, "ok_table")
    assert 5000 not in applied_versions(connection)
