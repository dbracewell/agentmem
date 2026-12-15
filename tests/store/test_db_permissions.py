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


def test_memory_database_unaffected() -> None:
    with DuckDBStore(":memory:") as store:
        assert store.get_provenance("missing") == []


def test_provenance_rejects_other_conditions() -> None:
    with DuckDBStore(":memory:") as store:
        bad: Any = "1 = 1 OR claim_id"
        with pytest.raises(ValueError):
            store._provenance(bad, "x", False)
