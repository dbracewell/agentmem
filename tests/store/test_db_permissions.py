import os
import stat
from pathlib import Path
from typing import Any

import duckdb
import pytest

from agentmem.store import duckdb_store
from agentmem.store.base import StoreError
from agentmem.store.duckdb_store import DuckDBStore

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")


class _WindowsOS:
    """The `os` module as the store sees it on Windows: same calls, `name` is "nt"."""

    name = "nt"

    def __getattr__(self, attribute: str) -> Any:
        return getattr(os, attribute)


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
            with store.transaction() as cursor:  # write first, so the WAL certainly exists
                cursor.execute("CREATE TABLE probe (i INTEGER)")
                cursor.execute("INSERT INTO probe VALUES (1)")
            assert wal.is_file(), "a committed write should leave a WAL while open"
            assert _mode(wal) == 0o600
            wal.chmod(0o666)  # simulate DuckDB leaving (or recreating) a loose WAL later
            with store.transaction() as cursor:
                cursor.execute("INSERT INTO probe VALUES (2)")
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


@posix_only
def test_deeply_nested_new_database_is_fully_owner_only(tmp_path: Path) -> None:
    """AC 1: every directory this call creates is 0o700 and the database file is 0o600."""
    tmp_path.chmod(0o755)
    path = tmp_path / ".agentmem" / "var" / "lib" / "mem.duckdb"
    DuckDBStore(str(path)).close()
    assert _mode(tmp_path) == 0o755  # the caller's directory is untouched
    directory = tmp_path
    for part in (".agentmem", "var", "lib"):
        directory = directory / part
        assert _mode(directory) == 0o700, part
    assert _mode(path) == 0o600


@posix_only
def test_new_scratch_directory_sidecar_is_owner_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DuckDB creates `<db>.tmp` lazily; a new one must still start owner-only."""
    real_connect = duckdb.connect

    def connect(database: str, *args: Any, **kwargs: Any) -> Any:
        connection = real_connect(database, *args, **kwargs)
        scratch = Path(f"{database}.tmp")
        scratch.mkdir()
        scratch.chmod(0o755)  # DuckDB would create it under the ambient umask
        return connection

    monkeypatch.setattr(duckdb, "connect", connect)
    path = tmp_path / "db" / "mem.duckdb"
    DuckDBStore(str(path)).close()
    assert _mode(Path(f"{path}.tmp")) == 0o700


@posix_only
def test_spill_files_are_owner_only_after_a_commit(tmp_path: Path) -> None:
    path = tmp_path / "mem.duckdb"
    store = DuckDBStore(str(path))
    try:
        scratch = Path(f"{path}.tmp")
        scratch.mkdir(exist_ok=True)
        scratch.chmod(0o755)
        nested = scratch / "sub"
        nested.mkdir()
        nested.chmod(0o755)
        spill = nested / "spill.tmp"
        spill.write_bytes(b"claim data")
        spill.chmod(0o666)
        outside = tmp_path / "outside.txt"
        outside.write_bytes(b"keep")
        outside.chmod(0o666)
        (scratch / "link").symlink_to(outside)
        with store.transaction() as cursor:
            cursor.execute("CREATE TABLE probe (i INTEGER)")
        assert _mode(scratch) == 0o700
        assert _mode(nested) == 0o700
        assert _mode(spill) == 0o600
        assert _mode(outside) == 0o666  # links are not followed
    finally:
        store.close()


@posix_only
def test_spill_sweep_does_not_follow_a_symlink_to_a_directory(tmp_path: Path) -> None:
    path = tmp_path / "mem.duckdb"
    with DuckDBStore(str(path)) as store:
        scratch = Path(f"{path}.tmp")
        scratch.mkdir(exist_ok=True)
        outside = tmp_path / "outside"
        outside.mkdir()
        outside.chmod(0o755)
        loose = outside / "loose.txt"
        loose.write_bytes(b"keep")
        loose.chmod(0o666)
        (scratch / "linkdir").symlink_to(outside, target_is_directory=True)
        with store.transaction() as cursor:
            cursor.execute("CREATE TABLE probe (i INTEGER)")
        assert _mode(outside) == 0o755
        assert _mode(loose) == 0o666


@posix_only
def test_spill_sweep_continues_after_a_vanished_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "mem.duckdb"
    with DuckDBStore(str(path)) as store:
        scratch = Path(f"{path}.tmp")
        scratch.mkdir(exist_ok=True)
        files = [scratch / f"spill{i}.tmp" for i in range(4)]
        for file in files:
            file.write_bytes(b"x")
            file.chmod(0o666)
        real_open = os.open

        def flaky(name: Any, *args: Any, **kwargs: Any) -> int:
            if name == "spill1.tmp":
                raise FileNotFoundError(name)
            return real_open(name, *args, **kwargs)

        monkeypatch.setattr(os, "open", flaky)
        store._tighten_spill()
        monkeypatch.undo()
        modes = {file.name: _mode(file) for file in files}
        assert modes["spill1.tmp"] == 0o666
        assert {m for n, m in modes.items() if n != "spill1.tmp"} == {0o600}


@posix_only
def test_spill_files_of_a_rolled_back_write_are_tightened(tmp_path: Path) -> None:
    path = tmp_path / "mem.duckdb"
    with DuckDBStore(str(path)) as store:
        scratch = Path(f"{path}.tmp")
        scratch.mkdir(exist_ok=True)
        spill = scratch / "spill.tmp"
        spill.write_bytes(b"claim data")
        spill.chmod(0o666)
        with pytest.raises(RuntimeError), store.transaction():
            raise RuntimeError("abort")
        assert _mode(spill) == 0o600


@posix_only
def test_spill_sweep_continues_after_a_vanished_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "mem.duckdb"
    with DuckDBStore(str(path)) as store:
        scratch = Path(f"{path}.tmp")
        scratch.mkdir(exist_ok=True)
        subdirs = [scratch / f"sub{i}" for i in range(3)]
        spill_files: dict[str, Path] = {}
        for subdir in subdirs:
            subdir.mkdir()
            subdir.chmod(0o755)
            spill = subdir / "spill.tmp"
            spill.write_bytes(b"x")
            spill.chmod(0o666)
            spill_files[subdir.name] = spill
        real_open = os.open
        vanished: list[str] = []

        def flaky(name: Any, *args: Any, **kwargs: Any) -> int:
            if name in spill_files and not vanished:
                vanished.append(name)
                raise FileNotFoundError(name)
            return real_open(name, *args, **kwargs)

        monkeypatch.setattr(os, "open", flaky)
        store._tighten_spill()
        monkeypatch.undo()
        assert len(vanished) == 1
        skipped = vanished[0]
        assert _mode(scratch / skipped) == 0o755
        assert _mode(spill_files[skipped]) == 0o666
        for name, spill in spill_files.items():
            if name != skipped:
                assert _mode(scratch / name) == 0o700
                assert _mode(spill) == 0o600


@posix_only
def test_spill_sweep_does_not_follow_a_symlinked_scratch_directory(tmp_path: Path) -> None:
    path = tmp_path / "mem.duckdb"
    with DuckDBStore(str(path)) as store:
        outside = tmp_path / "outside"
        outside.mkdir()
        outside.chmod(0o755)
        loose = outside / "loose.txt"
        loose.write_bytes(b"keep")
        loose.chmod(0o666)
        scratch = Path(f"{path}.tmp")
        if scratch.exists():
            scratch.rmdir()
        scratch.symlink_to(outside, target_is_directory=True)
        store._tighten_spill()
        assert _mode(outside) == 0o755
        assert _mode(loose) == 0o666


@posix_only
def test_spill_files_of_a_failed_sql_write_are_tightened(tmp_path: Path) -> None:
    path = tmp_path / "mem.duckdb"
    with DuckDBStore(str(path)) as store:
        scratch = Path(f"{path}.tmp")
        scratch.mkdir(exist_ok=True)
        spill = scratch / "spill.tmp"
        spill.write_bytes(b"claim data")
        spill.chmod(0o666)
        with pytest.raises(StoreError), store.transaction() as cursor:
            cursor.execute("SELECT * FROM does_not_exist")
        assert _mode(spill) == 0o600


@posix_only
def test_pre_existing_sidecar_keeps_its_mode(tmp_path: Path) -> None:
    path = tmp_path / "db" / "mem.duckdb"
    path.parent.mkdir()
    scratch = Path(f"{path}.tmp")
    scratch.mkdir()
    scratch.chmod(0o750)
    DuckDBStore(str(path)).close()
    assert _mode(scratch) == 0o750


def test_opening_on_windows_is_a_no_op(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The POSIX helper is never reached, and nothing is chmod'ed or umask-tightened."""
    calls: list[str] = []
    monkeypatch.setattr(duckdb_store, "_connect_private", lambda *args: calls.append(args[0]))
    monkeypatch.setattr(duckdb_store, "os", _WindowsOS())
    before = os.umask(0o022)
    try:
        path = tmp_path / "win" / "mem.duckdb"
        DuckDBStore(str(path)).close()
        assert os.umask(0o022) == 0o022
    finally:
        os.umask(before)
    assert calls == []
    assert _mode(tmp_path / "win") == 0o755  # the ambient umask, not 0o700


@posix_only
def test_umask_is_restored_when_the_open_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(database: str, *args: Any, **kwargs: Any) -> Any:
        raise duckdb.Error("cannot open")

    monkeypatch.setattr(duckdb, "connect", refuse)
    before = os.umask(0o022)
    try:
        with pytest.raises(StoreError):
            DuckDBStore(str(tmp_path / "gone" / "mem.duckdb"))
        assert os.umask(0o022) == 0o022
    finally:
        os.umask(before)


@posix_only
def test_wal_backstop_does_not_follow_a_symlink(tmp_path: Path) -> None:
    path = tmp_path / "mem.duckdb"
    store = DuckDBStore(str(path))
    try:
        target = tmp_path / "someone-else.log"
        target.write_bytes(b"keep")
        target.chmod(0o666)
        wal = Path(f"{path}.wal")
        if wal.exists():
            wal.unlink()
        wal.symlink_to(target)
        store._tighten_wal()
        assert _mode(target) == 0o666  # a link is left alone, not chmod'ed through
    finally:
        store.close()


def test_memory_database_unaffected() -> None:
    with DuckDBStore(":memory:") as store:
        assert store.get_provenance("missing") == []


def test_provenance_rejects_other_conditions() -> None:
    with DuckDBStore(":memory:") as store:
        bad: Any = "1 = 1 OR claim_id"
        with pytest.raises(ValueError):
            store._provenance(bad, "x", False)
