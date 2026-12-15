"""S-055 reviewer tests: run the real ``agentmem`` binary in a subprocess.

The story's own tests call ``agentmem.cli.main`` in the test process. These check what a
user sees at the shell: process exit codes, one-line stderr errors, and no tracebacks.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

CONFIG = 'db_path = ":memory:"\n[embedding]\nprovider = "hashing"\n'


@pytest.fixture
def agentmem_bin() -> str:
    candidate = Path(sys.executable).with_name("agentmem")
    assert candidate.is_file(), f"console script not found at {candidate}"
    return str(candidate)


@pytest.fixture
def project(tmp_path):
    """A working directory with a model-free config; runs happen with cwd set to it."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("AGENTMEM_")}
    (tmp_path / "c.toml").write_text(CONFIG)
    return tmp_path, env


def run(agentmem_bin, project, *args):
    cwd, env = project
    return subprocess.run(
        [agentmem_bin, *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


def assert_one_clean_error(result, *needles):
    """The run printed no traceback and exactly one stderr line naming every needle."""
    combined = result.stdout + result.stderr
    assert "Traceback" not in combined, combined
    lines = [line for line in result.stderr.splitlines() if line]
    assert len(lines) == 1, result.stderr
    assert lines[0].startswith("agentmem: error:"), result.stderr
    for needle in needles:
        assert needle in lines[0], result.stderr


def test_missing_path_exits_1_naming_the_path(agentmem_bin, project):
    result = run(agentmem_bin, project, "--config", "c.toml", "ingest", "does-not-exist")
    assert result.returncode == 1
    assert_one_clean_error(result, "does-not-exist")
    assert result.stdout == ""


def test_unknown_user_exits_1_with_a_clear_message(agentmem_bin, project):
    result = run(agentmem_bin, project, "--config", "c.toml", "ingest", "~nobodyxyz/x")
    assert result.returncode == 1
    assert_one_clean_error(result, "~nobodyxyz")
    assert "RuntimeError" not in result.stdout + result.stderr
    assert result.stdout == ""


def test_no_paths_exits_2(agentmem_bin, project):
    result = run(agentmem_bin, project, "--config", "c.toml", "ingest")
    assert result.returncode == 2


def test_custom_config_in_a_scanned_directory_is_skipped(agentmem_bin, project):
    """A relative --config inside the ingested tree is skipped, wherever it sits."""
    cwd, _ = project
    notes = cwd / "notes"
    (notes / "sub").mkdir(parents=True)
    (notes / "a.md").write_text("hello")
    (notes / "sub" / "b.md").write_text("world")
    (notes / "mine.md").write_text(CONFIG)

    result = run(agentmem_bin, project, "--config", "notes/mine.md", "ingest", "notes")
    assert result.returncode == 0, result.stderr
    assert "2 ingested" in result.stdout, result.stdout
    assert result.stderr == ""


def test_skip_is_by_path_not_by_name(agentmem_bin, project):
    """A different file that merely shares the config's name is still ingested."""
    cwd, _ = project
    (cwd / "conf").mkdir()
    (cwd / "conf" / "mine.md").write_text(CONFIG)
    notes = cwd / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("hello")
    (notes / "mine.md").write_text("an ordinary note")

    result = run(agentmem_bin, project, "--config", "conf/mine.md", "ingest", "notes")
    assert result.returncode == 0, result.stderr
    assert "2 ingested" in result.stdout, result.stdout


def test_valid_paths_are_ingested_when_another_path_is_bad(agentmem_bin, project):
    cwd, _ = project
    notes = cwd / "notes"
    notes.mkdir()
    (notes / "a.md").write_text("hello")

    result = run(
        agentmem_bin, project, "--config", "c.toml", "ingest", "nope", "~nobodyxyz/x", "notes"
    )
    assert result.returncode == 1
    assert "1 ingested" in result.stdout, result.stdout
    errors = [line for line in result.stderr.splitlines() if line]
    assert len(errors) == 2, result.stderr
    assert all(line.startswith("agentmem: error:") for line in errors)
    assert any("nope" in line for line in errors)
    assert any("~nobodyxyz" in line for line in errors)
    assert "Traceback" not in result.stdout + result.stderr


def test_single_unsupported_file_exits_1_with_one_clean_error(agentmem_bin, project):
    """The story description also promises exit 1 and one error line for unsupported files."""
    cwd, _ = project
    (cwd / "blob.bin").write_bytes(b"\x00\x01\x02binary")

    result = run(agentmem_bin, project, "--config", "c.toml", "ingest", "blob.bin")
    assert result.returncode == 1
    assert "Traceback" not in result.stdout + result.stderr
    # The pipeline also logs a WARNING to stderr (ADR-0005); the user-facing error is the
    # "agentmem: error:" line, which must be exactly one and name the file.
    errors = [line for line in result.stderr.splitlines() if line.startswith("agentmem: error:")]
    assert len(errors) == 1, result.stderr
    assert "blob.bin" in errors[0], result.stderr
    assert "unsupported" in errors[0], result.stderr
