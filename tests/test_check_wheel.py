import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_wheel.py"
spec = importlib.util.spec_from_file_location("check_wheel", SCRIPT)
assert spec is not None and spec.loader is not None
check_wheel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_wheel)

FILES = [
    "agentmem/extract/predicates.toml",
    "agentmem/store/migrations/0001_init.sql",
    "agentmem/store/migrations/0002_more.sql",
]


@pytest.fixture
def source(tmp_path: Path) -> Path:
    migrations = tmp_path / "src" / "store" / "migrations"
    migrations.mkdir(parents=True)
    (migrations / "0001_init.sql").write_text("select 1;")
    (migrations / "0002_more.sql").write_text("select 2;")
    return tmp_path / "src"


def make_wheel(tmp_path: Path, names: list[str]) -> Path:
    wheel = tmp_path / "agentmem-0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name in names:
            archive.writestr(name, "x")
    return wheel


def run(wheel: Path, source: Path) -> int:
    return int(check_wheel.main([str(wheel), "--source", str(source)]))


def test_complete_wheel_passes(tmp_path: Path, source: Path) -> None:
    assert run(make_wheel(tmp_path, FILES), source) == 0


def test_missing_predicates_fails(tmp_path: Path, source: Path, capsys) -> None:
    assert run(make_wheel(tmp_path, FILES[1:]), source) == 1
    assert "predicates.toml" in capsys.readouterr().err


def test_missing_migration_fails(tmp_path: Path, source: Path, capsys) -> None:
    assert run(make_wheel(tmp_path, FILES[:2]), source) == 1
    assert "0002_more.sql" in capsys.readouterr().err


def test_no_migrations_in_source_fails(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert run(make_wheel(tmp_path, FILES[:1]), empty) == 1


def test_unreadable_wheel_fails(tmp_path: Path, source: Path) -> None:
    bad = tmp_path / "bad.whl"
    bad.write_text("not a zip")
    assert run(bad, source) == 1


def test_real_source_lists_known_data() -> None:
    expected = check_wheel.expected_files(check_wheel.DEFAULT_SOURCE)
    assert "agentmem/extract/predicates.toml" in expected
    assert "agentmem/store/migrations/0001_init.sql" in expected


@pytest.mark.parametrize(
    ("wheel_files", "expected_code"),
    [
        (FILES, 0),
        (FILES[1:], 1),
        (FILES[:2], 1),
    ],
)
def test_cli_exit_code(
    tmp_path: Path, source: Path, wheel_files: list[str], expected_code: int
) -> None:
    wheel = make_wheel(tmp_path, wheel_files)
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(wheel), "--source", str(source)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected_code
