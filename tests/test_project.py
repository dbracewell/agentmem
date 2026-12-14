import subprocess
import sys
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
