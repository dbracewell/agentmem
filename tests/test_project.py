import importlib
import re
import subprocess
import sys
import tokenize
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_model_and_bench_tests_are_deselected_by_default(tmp_path):
    sample = tmp_path / "test_sample.py"
    sample.write_text(
        "import pytest\n"
        "def test_plain(): pass\n"
        "@pytest.mark.model\n"
        "def test_needs_model(): pass\n"
        "@pytest.mark.bench\n"
        "def test_needs_bench(): pass\n"
        "@pytest.mark.integration\n"
        "def test_slow(): pass\n"
    )
    command = [sys.executable, "-m", "pytest", "-c", str(ROOT / "pyproject.toml")]
    command += ["--rootdir", str(tmp_path), "-p", "no:cacheprovider", "--collect-only", "-q"]
    result = subprocess.run(command + [str(sample)], capture_output=True, text=True, check=True)
    assert "test_plain" in result.stdout
    assert "test_slow" in result.stdout
    assert "test_needs_model" not in result.stdout
    assert "test_needs_bench" not in result.stdout


def test_fastmcp_is_available():
    from mcp.server.fastmcp import FastMCP

    assert FastMCP


def test_local_data_is_gitignored():
    ignored = (ROOT / ".gitignore").read_text().splitlines()
    assert "eval/data/" in ignored
    assert ".agentmem/" in ignored


def test_architecture_packages_are_importable():
    packages = [
        "agentmem",
        "agentmem.store",
        "agentmem.embed",
        "agentmem.llm",
        "agentmem.ingest",
        "agentmem.extract",
        "agentmem.gardener",
        "agentmem.query",
        "agentmem.eval",
        "agentmem.eval.datasets",
        "agentmem.eval.baselines",
    ]
    for name in packages:
        assert importlib.import_module(name) is not None


def test_pyproject_defines_expected_extras_and_script():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    extras = data["project"]["optional-dependencies"]
    assert "fastembed" in extras["embed"]
    assert {"mypy", "pytest", "pytest-cov", "pytest-timeout", "ruff"} <= set(extras["dev"])
    assert data["project"]["scripts"]["agentmem"] == "agentmem.cli:main"
    # Coverage runs in CI via CLI flags so local pytest stays fast (ADR-0006).
    assert "--cov" not in data["tool"]["pytest"]["ini_options"]["addopts"]


def test_mypy_config_matches_adr_0006():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    mypy = data["tool"]["mypy"]
    assert mypy["files"] == ["src/agentmem"]
    assert mypy["python_version"] == "3.11"
    assert mypy["plugins"] == ["pydantic.mypy"]
    assert mypy["check_untyped_defs"] is True
    assert mypy["warn_unused_ignores"] is True
    assert mypy["warn_redundant_casts"] is True
    assert mypy.get("ignore_missing_imports") is not True

    overrides = mypy["overrides"]
    missing = [o for o in overrides if o.get("ignore_missing_imports") is True]
    assert len(missing) == 1
    assert set(missing[0]["module"]) == {"fastembed.*", "networkx.*"}

    strict = [
        o
        for o in overrides
        if o.get("disallow_untyped_defs") is True and o.get("disallow_incomplete_defs") is True
    ]
    assert len(strict) == 1
    assert set(strict[0]["module"]) == {
        "agentmem.engine",
        "agentmem.mcp_server",
        "agentmem.gardener.*",
        "agentmem.query.*",
        "agentmem.ingest.pipeline",
        "agentmem.ingest.watcher",
        "agentmem.extract.resolver",
        "agentmem.eval.harness",
    }


def test_ruff_security_rules_and_per_file_ignores_match_adr_0006():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    lint = data["tool"]["ruff"]["lint"]
    assert {"E", "F", "I", "UP", "B", "S"} <= set(lint["select"])
    ignores = lint["per-file-ignores"]
    assert set(ignores["tests/**"]) == {"S101", "S108", "S603", "S607"}
    assert set(ignores["scripts/**"]) == {"S603", "S607"}
    assert not any(pattern.startswith("src/") for pattern in ignores)


def _iter_comments(directory: Path):
    for path in sorted(directory.rglob("*.py")):
        with tokenize.open(path) as handle:
            for token in tokenize.generate_tokens(handle.readline):
                if token.type == tokenize.COMMENT:
                    yield path.relative_to(ROOT), token.start[0], token.string


def test_suppressions_have_codes_and_reasons_without_blanket_ignores():
    type_ignore_re = re.compile(r"^#\s*type:\s*ignore(?:\[([^\]]+)\])?(.*)$")
    noqa_re = re.compile(r"^#\s*noqa(?::\s*([A-Z]+\d+(?:\s*,\s*[A-Z]+\d+)*))?(.*)$")
    blanket_re = re.compile(r"^#\s*(?:mypy:\s*.*ignore-errors|ruff:\s*noqa\b|flake8:\s*noqa\b)")

    for rel, lineno, comment in _iter_comments(ROOT / "src" / "agentmem"):
        assert not blanket_re.match(comment), f"blanket ignore at {rel}:{lineno}: {comment}"
        if m := type_ignore_re.match(comment):
            codes, rest = m.group(1), m.group(2).strip(" -:#")
            assert codes and rest, f"type: ignore needs code and reason at {rel}:{lineno}"
        if m := noqa_re.match(comment):
            codes, rest = m.group(1), m.group(2).strip(" -:#")
            assert codes, f"bare noqa without code at {rel}:{lineno}"
            if any(code.strip().startswith("S") for code in codes.split(",")):
                assert rest, f"noqa S suppression needs reason at {rel}:{lineno}"

    for rel, lineno, comment in _iter_comments(ROOT / "tests"):
        assert not blanket_re.match(comment), f"blanket ignore at {rel}:{lineno}: {comment}"
        if m := noqa_re.match(comment):
            codes, rest = m.group(1), m.group(2).strip(" -:#")
            if codes and any(code.strip().startswith("S") for code in codes.split(",")):
                assert rest, f"noqa S suppression needs reason at {rel}:{lineno}"
