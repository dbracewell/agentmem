"""Apply the numbered SQL files in ``migrations/`` to a DuckDB database.

A file is named ``NNNN_<name>.sql``. ``${embed_dim}`` in it is replaced with the embedding
dimension, because DDL cannot take bound parameters.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from string import Template

import duckdb

from agentmem.clock import Clock
from agentmem.store.base import StoreError

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
_FILE_NAME = re.compile(r"(\d{4})_\w+\.sql")


@dataclass(frozen=True)
class Migration:
    version: int
    sql: str


def load_migrations(directory: Path = MIGRATIONS_DIR) -> list[Migration]:
    """Read the migrations in ``directory``, ordered by version."""
    found: dict[int, Migration] = {}
    for file in directory.glob("*.sql"):
        match = _FILE_NAME.fullmatch(file.name)
        if match is None:
            raise StoreError(f"invalid migration file name: {file.name}")
        version = int(match[1])
        if version in found:
            raise StoreError(f"two migrations have version {version}")
        found[version] = Migration(version, file.read_text(encoding="utf-8"))
    if not found:
        raise StoreError(f"no migrations in {directory}")
    return [found[version] for version in sorted(found)]


def has_table(connection: duckdb.DuckDBPyConnection, name: str) -> bool:
    row = connection.execute(
        "SELECT count(*) FROM information_schema.tables "
        "WHERE table_catalog = current_database() AND table_schema = current_schema() "
        "AND table_name = ?",
        [name],
    ).fetchone()
    return row is not None and row[0] > 0


def applied_versions(connection: duckdb.DuckDBPyConnection) -> set[int]:
    if not has_table(connection, "schema_migrations"):
        return set()
    rows = connection.execute("SELECT version FROM schema_migrations").fetchall()
    return {row[0] for row in rows}


def migrate(
    connection: duckdb.DuckDBPyConnection,
    *,
    clock: Clock,
    embed_dim: int,
    meta: Mapping[str, str] | None = None,
    migrations: Sequence[Migration] | None = None,
) -> list[int]:
    """Apply the migrations not yet recorded and return their versions.

    Each one runs in its own transaction, which also records it in ``schema_migrations``,
    sets ``meta.schema_version`` and adds any ``meta`` entry that is missing.
    """
    migrations = load_migrations() if migrations is None else migrations
    applied = applied_versions(connection)
    latest = max(migration.version for migration in migrations)
    if applied and max(applied) > latest:
        raise StoreError(
            f"the database has schema version {max(applied)}, newer than this agentmem "
            f"supports ({latest}); upgrade agentmem"
        )
    done = []
    for migration in sorted(migrations, key=lambda item: item.version):
        if migration.version in applied:
            continue
        sql = Template(migration.sql).substitute(embed_dim=int(embed_dim))
        connection.begin()
        try:
            connection.execute(sql)
            connection.execute(
                "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                [migration.version, clock.now()],
            )
            connection.execute(
                "INSERT INTO meta (key, value) VALUES ('schema_version', ?) "
                "ON CONFLICT (key) DO UPDATE SET value = excluded.value",
                [str(migration.version)],
            )
            for key, value in (meta or {}).items():
                connection.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT (key) DO NOTHING",
                    [key, value],
                )
            connection.commit()
        except BaseException as error:
            connection.rollback()
            if isinstance(error, duckdb.Error):
                raise StoreError(f"migration {migration.version} failed: {error}") from error
            raise
        done.append(migration.version)
    return done
