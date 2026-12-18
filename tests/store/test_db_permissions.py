import os
import stat
from pathlib import Path
from typing import Any

import pytest

from agentmem.store.duckdb_store import DuckDBStore

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@posix_only
def test_new_database_is_owner_only(tmp_path: Path) -> None:
    path = tmp_path / ".agentmem" / "mem.duckdb"
    DuckDBStore(str(path)).close()
    assert _mode(path.parent) == 0o700
    assert _mode(path) == 0o600


@posix_only
def test_existing_directory_and_file_keep_permissions(tmp_path: Path) -> None:
    directory = tmp_path / "shared"
    directory.mkdir()
    directory.chmod(0o755)
    path = directory / "mem.duckdb"
    DuckDBStore(str(path)).close()
    path.chmod(0o644)
    DuckDBStore(str(path)).close()
    assert _mode(directory) == 0o755
    assert _mode(path) == 0o644


@posix_only
def test_deeply_nested_new_database_directory_is_owner_only(tmp_path: Path) -> None:
    tmp_path.chmod(0o755)
    path = tmp_path / ".agentmem" / "nested" / "mem.duckdb"
    DuckDBStore(str(path)).close()
    assert _mode(path.parent) == 0o700
    assert _mode(path) == 0o600


@posix_only
def test_new_file_in_existing_directory_is_owner_only(tmp_path: Path) -> None:
    tmp_path.chmod(0o755)
    path = tmp_path / "mem.duckdb"
    DuckDBStore(str(path)).close()
    assert _mode(tmp_path) == 0o755
    assert _mode(path) == 0o600


@posix_only
def test_every_new_directory_is_owner_only_and_umask_restored(tmp_path: Path) -> None:
    tmp_path.chmod(0o755)
    before = os.umask(0o022)
    try:
        path = tmp_path / "a" / "b" / "mem.duckdb"
        DuckDBStore(str(path)).close()
        assert os.umask(0o022) == 0o022
    finally:
        os.umask(before)
    assert _mode(tmp_path) == 0o755
    assert _mode(tmp_path / "a") == 0o700
    assert _mode(path.parent) == 0o700


@posix_only
def test_wal_is_owner_only_after_a_write(tmp_path: Path) -> None:
    path = tmp_path / "x" / "mem.duckdb"
    before = os.umask(0o022)
    try:
        store = DuckDBStore(str(path))
        assert os.umask(0o022) == 0o022  # the open restored the umask
        wal = Path(f"{path}.wal")
        try:
            assert wal.is_file(), "the migrations should have written a WAL while open"
            assert _mode(wal) == 0o600
            wal.chmod(0o666)  # simulate DuckDB leaving (or recreating) a loose WAL later
            with store.transaction() as cursor:
                cursor.execute("CREATE TABLE probe (i INTEGER)")
                cursor.execute("INSERT INTO probe VALUES (1)")
            assert wal.is_file()
            assert _mode(wal) == 0o600, "the commit backstop must re-tighten the WAL"
            assert os.umask(0o022) == 0o022
        finally:
            store.close()
    finally:
        os.umask(before)


@posix_only
def test_concurrent_opens_leave_umask_unchanged(tmp_path: Path) -> None:
    import threading

    before = os.umask(0o022)
    errors: list[BaseException] = []

    def open_store(name: str) -> None:
        try:
            DuckDBStore(str(tmp_path / name / "mem.duckdb")).close()
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    try:
        threads = [threading.Thread(target=open_store, args=(f"d{i}",)) for i in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert os.umask(0o022) == 0o022
    finally:
        os.umask(before)
    assert not errors


def test_memory_database_unaffected() -> None:
    with DuckDBStore(":memory:") as store:
        assert store.get_provenance("missing") == []


def test_provenance_rejects_other_conditions() -> None:
    with DuckDBStore(":memory:") as store:
        bad: Any = "1 = 1 OR claim_id"
        with pytest.raises(ValueError):
            store._provenance(bad, "x", False)
