"""Scratch mutation test (tester): each regression must break a ci.yml test. Deleted after run."""

from __future__ import annotations

import pathlib
import tempfile

import pytest

import tests.test_ci_workflow as m

ORIG = m.WORKFLOW.read_text()

PIN = "uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2"
UV = "uses: astral-sh/setup-uv@d4b2f3b6ecc6e67c4457f6d3e41ec42d3d0fcb86 # v5.4.2"
PC = "        with:\n          persist-credentials: false\n      - uses: astral-sh"
TO = "    timeout-minutes: 5\n"
PM = "    permissions: {}\n"
GUARD = (
    '          if [ -z "${RESULTS//[[:space:]]/}" ]; then\n'
    '            echo "no job results were passed"\n'
    "            exit 1\n"
    "          fi\n"
)


def _mutate(old: str, new: str) -> None:
    assert old in ORIG, f"pattern not found: {old!r}"
    tmp = pathlib.Path(tempfile.mkdtemp()) / "ci.yml"
    tmp.write_text(ORIG.replace(old, new, 1))
    m.WORKFLOW = tmp


@pytest.fixture
def restore():
    yield
    m.WORKFLOW = pathlib.Path(".github/workflows/ci.yml")


@pytest.mark.usefixtures("restore")
def test_pin_removal_caught() -> None:
    _mutate(PIN, "uses: actions/checkout@v4")
    with pytest.raises(AssertionError):
        m.test_every_action_is_pinned_to_a_sha_with_version_comment()


@pytest.mark.usefixtures("restore")
def test_comment_removal_caught() -> None:
    _mutate(UV, UV.split(" #")[0])
    with pytest.raises(AssertionError):
        m.test_every_action_is_pinned_to_a_sha_with_version_comment()


@pytest.mark.usefixtures("restore")
def test_persist_credentials_removal_caught() -> None:
    _mutate(PC, "\n      - uses: astral-sh")
    with pytest.raises(AssertionError):
        m.test_every_checkout_disables_persisted_credentials()


@pytest.mark.usefixtures("restore")
def test_timeout_removal_caught() -> None:
    _mutate(TO, "")
    with pytest.raises(AssertionError):
        m.test_every_job_has_timeout_and_ci_ok_has_no_permissions()


@pytest.mark.usefixtures("restore")
def test_permissions_removal_caught() -> None:
    _mutate(PM, "")
    with pytest.raises(AssertionError):
        m.test_every_job_has_timeout_and_ci_ok_has_no_permissions()


@pytest.mark.usefixtures("restore")
def test_empty_guard_removal_caught() -> None:
    _mutate(GUARD, "")
    with pytest.raises(AssertionError):
        m.test_ci_ok_gate_script_results("", False)
