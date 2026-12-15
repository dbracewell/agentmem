"""Repository settings that keep local secrets out of git and old dependencies out of installs."""

import os
import subprocess
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def _ignored(name: str) -> bool:
    # --no-index also reports rules that match tracked files; the developer's own global
    # excludes are switched off so that only the repository's rules count.
    result = subprocess.run(
        ["git", "-c", f"core.excludesFile={os.devnull}", "check-ignore", "--no-index", "-q", name],
        cwd=ROOT,
        check=False,
    )
    assert result.returncode in (0, 1), f"git check-ignore failed for {name}"
    return result.returncode == 0


@pytest.mark.parametrize("name", [".env", ".env.local", "agentmem.toml"])
def test_local_secret_files_are_ignored(name):
    assert _ignored(name)


def test_example_config_is_not_ignored():
    assert not _ignored("agentmem.example.toml")


@pytest.mark.parametrize("name", ["httpx", "pypdf", "watchdog"])
def test_dependency_has_a_floor_that_the_lock_satisfies(name):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    requirement = next(r for r in map(Requirement, project["dependencies"]) if r.name == name)
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = [p["version"] for p in lock["package"] if p["name"] == name]

    assert any(s.operator == ">=" for s in requirement.specifier)
    assert locked
    assert all(requirement.specifier.contains(version) for version in locked)
