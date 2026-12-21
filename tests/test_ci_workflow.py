"""Tests for the GitHub Actions CI workflow, ci-ok gate, and README badge."""

from __future__ import annotations

import os
import re
import subprocess
import textwrap
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"
README = ROOT / "README.md"


def _top_level_block(text: str, key: str) -> str:
    """Return the indented body under a top-level YAML key."""
    lines = text.splitlines()
    start = None
    for idx, line in enumerate(lines):
        if re.match(rf"^{re.escape(key)}\s*:", line):
            start = idx + 1
            break
    assert start is not None, f"missing top-level key {key!r}"
    body: list[str] = []
    for line in lines[start:]:
        if line and not line[0].isspace():
            break
        body.append(line)
    return "\n".join(body)


def _job_blocks(workflow_text: str) -> dict[str, str]:
    """Return a mapping of job id -> indented YAML body under ``jobs:``."""
    jobs_body = _top_level_block(workflow_text, "jobs")
    blocks: dict[str, list[str]] = {}
    current: str | None = None
    for line in jobs_body.splitlines():
        match = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if match:
            current = match.group(1)
            blocks[current] = []
        elif current is not None:
            blocks[current].append(line)
    return {name: "\n".join(lines) for name, lines in blocks.items()}


def _extract_ci_ok_script(ci_ok_body: str) -> str:
    """Extract the shell script from the ``run: |`` block inside ``ci-ok``."""
    lines = ci_ok_body.splitlines()
    start = None
    run_indent = 0
    for idx, line in enumerate(lines):
        match = re.match(r"^(\s*)run:\s*\|\s*$", line)
        if match:
            start = idx + 1
            run_indent = len(match.group(1))
            break
    assert start is not None, "ci-ok job must define a multi-line run: | step"
    script_lines: list[str] = []
    for line in lines[start:]:
        if line.strip() and (len(line) - len(line.lstrip(" "))) <= run_indent:
            break
        script_lines.append(line)
    return textwrap.dedent("\n".join(script_lines))


def test_ci_workflow_triggers_and_required_jobs() -> None:
    assert WORKFLOW.is_file(), ".github/workflows/ci.yml must exist"
    text = WORKFLOW.read_text(encoding="utf-8")

    assert re.search(r"^name:\s*CI\s*$", text, re.MULTILINE)
    assert "secrets." not in text

    on_block = _top_level_block(text, "on")
    assert re.search(r"^\s+push:\s*$", on_block, re.MULTILINE)
    assert re.search(r"^\s+pull_request:\s*$", on_block, re.MULTILINE)
    assert "branches" not in on_block

    env_block = _top_level_block(text, "env")
    assert re.search(r'HF_HUB_OFFLINE:\s*["\']?1["\']?', env_block)

    jobs = _job_blocks(text)
    assert set(jobs) == {"lint", "typecheck", "test", "build", "ci-ok"}

    for name in ("lint", "typecheck", "test", "build"):
        assert "uv sync --frozen --extra dev" in jobs[name], f"{name} must run frozen uv sync"

    assert "uv run ruff check ." in jobs["lint"]
    assert "uv run ruff format --check ." in jobs["lint"]
    assert "uv run mypy" in jobs["typecheck"]

    assert '"3.11"' in jobs["test"]
    assert '"3.13"' in jobs["test"]
    assert "--cov=agentmem" in jobs["test"]

    assert "uv build" in jobs["build"]
    assert "scripts/check_wheel.py" in jobs["build"]
    assert "agentmem --help" in jobs["build"]
    assert "load_migrations" in jobs["build"]


def test_ci_ok_job_configuration() -> None:
    jobs = _job_blocks(WORKFLOW.read_text(encoding="utf-8"))
    ci_ok = jobs["ci-ok"]

    assert re.search(r"^\s+if:\s*always\(\)\s*$", ci_ok, re.MULTILINE)
    needs_match = re.search(r"^\s+needs:\s*\[([^\]]+)\]\s*$", ci_ok, re.MULTILINE)
    assert needs_match is not None, "ci-ok must declare needs: [...]"
    needed = {item.strip() for item in needs_match.group(1).split(",")}
    assert needed == {"lint", "typecheck", "test", "build"}
    assert "${{ join(needs.*.result, ' ') }}" in ci_ok


@pytest.mark.parametrize(
    ("results", "expect_pass"),
    [
        ("success success success success", True),
        ("success failure success success", False),
        ("success skipped success success", False),
        ("success cancelled success success", False),
        ("failure skipped cancelled success", False),
        ("", False),
        ("   ", False),
    ],
)
def test_ci_ok_gate_script_results(results: str, expect_pass: bool) -> None:
    jobs = _job_blocks(WORKFLOW.read_text(encoding="utf-8"))
    script = _extract_ci_ok_script(jobs["ci-ok"])

    env = {**os.environ, "RESULTS": results}
    completed = subprocess.run(
        ["bash", "-e", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if expect_pass:
        assert completed.returncode == 0, completed.stdout + completed.stderr
    else:
        assert completed.returncode != 0, f"expected failure for RESULTS={results!r}"


def test_every_action_is_pinned_to_a_sha_with_version_comment() -> None:
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    uses = [line for line in lines if re.match(r"^\s*-?\s*uses:", line)]
    assert uses
    for line in uses:
        assert re.search(r"uses:\s*[\w./-]+@[0-9a-f]{40}\s+#\s*v\d+(\.\d+)*\s*$", line), (
            f"unpinned or uncommented action: {line!r}"
        )


def test_every_checkout_disables_persisted_credentials() -> None:
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    assert jobs
    for name, job in jobs.items():
        if name == "ci-ok":  # the gate only inspects needs.*.result and checks nothing out
            continue
        steps = job.get("steps")
        assert steps, f"{name}: job has no steps"
        checkouts = [
            s for s in steps if str(s.get("uses", "")).split("@", 1)[0] == "actions/checkout"
        ]
        assert checkouts, f"{name}: job must have at least one checkout step"
        for step in checkouts:
            with_block = step.get("with") or {}
            assert with_block.get("persist-credentials") is False, (
                f"{name}: checkout must set with.persist-credentials: false"
            )


@pytest.mark.parametrize(
    "job_yaml",
    [
        """
        steps:
          - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
        """,
        """
        steps:
          - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
            env:
              persist-credentials: false
        """,
        """
        steps:
          - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
          - run: |
              persist-credentials: false
        """,
        """
        steps:
          - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
            with:
              persist-credentials: "false"
        """,
        """
        steps:
          - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
            with:
              persist-credentials: false
          - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
        """,
        """
        steps:
          - run: echo "no checkout"
        """,
    ],
    ids=[
        "missing-with",
        "env-only",
        "run-only",
        "string-false",
        "second-checkout-missing",
        "no-checkout",
    ],
)
def test_checkout_check_rejects_invalid_workflows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job_yaml: str
) -> None:
    fake = tmp_path / "ci.yml"
    fake.write_text(
        "jobs:\n  build:\n" + textwrap.indent(textwrap.dedent(job_yaml), "    "),
        encoding="utf-8",
    )
    monkeypatch.setitem(globals(), "WORKFLOW", fake)
    with pytest.raises(AssertionError):
        test_every_checkout_disables_persisted_credentials()


def test_every_job_has_timeout_and_ci_ok_has_no_permissions() -> None:
    jobs = _job_blocks(WORKFLOW.read_text(encoding="utf-8"))
    for name, body in jobs.items():
        match = re.search(r"^    timeout-minutes:\s*(\d+)\s*$", body, re.MULTILINE)
        assert match, f"{name} must set timeout-minutes"
        assert int(match.group(1)) == (5 if name == "ci-ok" else 15)
    assert re.search(r"^    permissions:\s*\{\}\s*$", jobs["ci-ok"], re.MULTILINE)


def test_dependabot_updates_github_actions() -> None:
    text = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert re.search(r"package-ecosystem:\s*[\"']?github-actions[\"']?", text)


def test_readme_ci_badge_points_at_workflow() -> None:
    readme = README.read_text(encoding="utf-8")
    expected = (
        "[![CI](https://github.com/dbracewell/agentmem/actions/workflows/ci.yml/badge.svg)]"
        "(https://github.com/dbracewell/agentmem/actions/workflows/ci.yml)"
    )
    assert expected in readme
