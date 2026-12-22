"""``eval-compare`` (architecture §13.5, ADR-0018)."""

import json
import math
import os
from pathlib import Path
from typing import Any

import pytest

from agentmem.cli import main
from agentmem.eval import compare
from agentmem.eval.runs import RunDir


def _line(item: str, cluster: str = "a", verdict: str | None = "correct", **changes: Any) -> dict:
    line = {
        "item_id": item,
        "index": 0,
        "item_hash": f"hash-{item}",
        "cluster": cluster,
        "query_type": "single_hop",
        "category": "temporal",
        "tests_update": False,
        "verdict": verdict,
        "token_f1": 0.5,
        "latency_seconds": 1.0,
        "usage": {"synthesis": {"calls": 1, "prompt_tokens": 10, "completion_tokens": 2}},
        "error": None,
        "judge_error": None,
    }
    return {**line, **changes}


def _error(item: str, cluster: str = "a", **changes: Any) -> dict:
    return _line(
        item,
        cluster,
        None,
        token_f1=None,
        latency_seconds=None,
        error="boom",
        **changes,
    )


def _run(path: Path, lines: list[dict], **manifest: Any) -> Path:
    run = RunDir(path)
    run.start(
        {
            "benchmark": "locomo",
            "system": path.name,
            "status": "complete",
            "git_sha": "a" * 40,
            "git_dirty": False,
            "model_ids": {"embedding": "hashing:x", "synthesis": "m", "judge": "j"},
            "judge": {"model": "j"},
            **manifest,
        }
    )
    for line in lines:
        run.append_result(line)
    run.append_ingest({"seconds": 3.0, "usage": {"extraction": {"calls": 4, "prompt_tokens": 80}}})
    return path


def _verdicts(pattern: str, clusters: str) -> list[dict]:
    """``1`` correct, ``0`` incorrect; one cluster letter per question."""
    return [
        _line(f"q{i}", cluster, "correct" if bit == "1" else "incorrect")
        for i, (bit, cluster) in enumerate(zip(pattern, clusters, strict=True))
    ]


def _compare(base: Path, *others: Path) -> compare.Comparison:
    return compare.compare(RunDir(base), [RunDir(other) for other in others])


@pytest.mark.parametrize(
    ("df", "expected"),
    [
        (1, 12.706),
        (2, 4.303),
        (3, 3.182),
        (4, 2.776),
        (6, 2.447),
        (9, 2.262),
        (10, 2.228),
        (30, 2.042),
        (120, 1.980),
        (1000, 1.962),
    ],
)
def test_t_quantile_matches_published_tables(df: int, expected: float) -> None:
    assert compare.t_quantile(df) == pytest.approx(expected, abs=5e-4)


def test_difference_and_interval_match_hand_computed_values(tmp_path: Path) -> None:
    clusters = "aaabbc"
    base = _run(tmp_path / "base", _verdicts("100100", clusters))
    other = _run(tmp_path / "other", _verdicts("111001", clusters))

    overall = _compare(base, other).runs[0].accuracy[0]

    # d_i = 0,1,1 | -1,0 | 1: s = 2,-1,1; n = 3,2,1; N = 6; d = 1/3; G = 3.
    # s - d*n = 1, -5/3, 2/3; squares sum = 38/9; var = 3/2 * 38/9 / 36 = 19/108.
    half = 4.302653 * math.sqrt(19 / 108)
    estimate = overall.estimate
    assert (estimate.n, estimate.clusters, overall.wins, overall.losses) == (6, 3, 3, 1)
    assert overall.base == pytest.approx(2 / 6)
    assert overall.run == pytest.approx(4 / 6)
    assert estimate.difference == pytest.approx(1 / 3)
    assert estimate.low == pytest.approx(1 / 3 - half, abs=1e-5)
    assert estimate.high == pytest.approx(1 / 3 + half, abs=1e-5)


def test_one_cluster_gives_no_interval_and_says_why(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _run(tmp_path / "base", _verdicts("10", "aa"))
    other = _run(tmp_path / "other", _verdicts("11", "aa"))

    assert main(["eval-compare", str(base), str(other)]) == 0

    out = capsys.readouterr().out
    assert "| overall | 2 | 1 | 0.500 | 1.000 | +0.500 | none: fewer than 2 clusters |" in out
    assert _compare(base, other).runs[0].accuracy[0].estimate.low is None


def test_slices_errors_and_the_second_result(tmp_path: Path) -> None:
    lines = [
        _line("q0", "a", tests_update=True, query_type="temporal", category="c1"),
        _line("q1", "b", "incorrect", category=None),
        _line("q2", "a"),
        _line("q3", "b"),
        _line("q4", "b"),
    ]
    changed = [
        _line("q0", "a", "incorrect", tests_update=True, query_type="temporal", category="c1"),
        _error("q1", "b", category=None),
        _error("q2", "a"),
        # A judge failure as the harness writes it: it is not the system's error.
        _error("q3", "b", judge_error="LLMError: down"),
        _line("q4", "b", "unparseable"),
    ]
    result = _compare(_run(tmp_path / "base", lines), _run(tmp_path / "other", changed))
    against = result.runs[0]

    rows = {row.label: row for row in against.accuracy}
    assert list(rows) == [
        "overall",
        "query type: single_hop",
        "query type: temporal",
        "category: c1",
        "category: temporal",
        "tests_update",
    ]
    assert (rows["overall"].estimate.n, rows["tests_update"].estimate.n) == (1, 1)
    wrong = against.errors_as_wrong[0]
    assert (wrong.estimate.n, wrong.wins, wrong.losses) == (3, 0, 2)
    assert against.run.errors == ("q1", "q2")
    assert against.run.judge_errors == ("q3",)
    assert against.run.unreadable == ("q4",)
    assert result.base.errors == ()


def test_token_f1_differences_and_costs(tmp_path: Path) -> None:
    base = _run(tmp_path / "base", [_line("q0", "a"), _line("q1", "b")])
    other = _run(
        tmp_path / "other",
        [
            _line("q0", "a", token_f1=1.0, latency_seconds=2.0),
            _line("q1", "b", token_f1=0.5, latency_seconds=4.0),
        ],
    )

    against = _compare(base, other).runs[0]

    row = against.token_f1[0]
    # d = 0.5, 0: mean 0.25, var = 2 * (0.25^2 * 2) / 4 = 0.0625.
    assert row.estimate.difference == pytest.approx(0.25)
    assert row.estimate.high == pytest.approx(0.25 + 12.706205 * 0.25, abs=1e-5)
    assert row.wins is None
    costs = against.run.costs
    assert costs.ingest_seconds == 3.0
    assert costs.latency_p50_seconds == 3.0
    assert costs.latency_p95_seconds == pytest.approx(3.9)
    assert (costs.ingest_calls_per_question, costs.ingest_tokens_per_question) == (2.0, 40.0)
    assert (costs.answer_calls_per_question, costs.answer_tokens_per_question) == (1.0, 12.0)


@pytest.mark.parametrize(
    ("lines", "manifest", "reason"),
    [
        ([_line("q0"), _line("q2")], {}, "question sets differ"),
        ([_line("q0"), _line("q1", item_hash="x")], {}, "item_hash"),
        ([_line("q0"), _line("q1")], {"judge": {"model": "k"}}, "judge differs"),
        ([_line("q0"), _line("q1")], {"status": "incomplete"}, "unfinished questions"),
        ([_line("q0"), _line("q1")], {"status": "running"}, "unfinished questions"),
        ([_line("q0"), _line("q1")], {"benchmark": "drift"}, "benchmarks differ"),
    ],
)
def test_runs_that_cannot_be_compared_exit_2(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    lines: list[dict],
    manifest: dict[str, Any],
    reason: str,
) -> None:
    base = _run(tmp_path / "base", [_line("q0"), _line("q1")])
    other = _run(tmp_path / "other", lines, **manifest)

    assert main(["eval-compare", str(base), str(other)]) == 2

    captured = capsys.readouterr()
    assert reason in captured.err
    assert captured.out == ""


def test_models_embedders_and_code_versions_only_warn(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _run(tmp_path / "base", [_line("q0")])
    other = _run(
        tmp_path / "other",
        [_line("q0")],
        model_ids={"embedding": "hashing:y", "synthesis": "big", "judge": "j"},
        git_sha="b" * 40,
    )

    assert main(["eval-compare", str(base), str(other)]) == 0

    out = capsys.readouterr().out
    for text in ("answer models differ", "embedders differ", "code versions (git commit) differ"):
        assert f"**Warning:** the {text}." in out


def test_json_file_holds_the_comparison(tmp_path: Path) -> None:
    base = _run(tmp_path / "base", [_line("q0")])
    other = _run(tmp_path / "other", [_line("q0")])
    target = tmp_path / "comparison.json"

    assert main(["eval-compare", str(base), str(other), str(other), "--json", str(target)]) == 0

    data = json.loads(target.read_text())
    assert data["questions"] == 1
    assert len(data["runs"]) == 2
    assert data["runs"][0]["accuracy"][0]["estimate"]["clusters"] == 1


def test_json_is_not_written_through_a_symlink(tmp_path: Path) -> None:
    base = _run(tmp_path / "base", [_line("q0")])
    victim = tmp_path / "victim"
    victim.write_text("keep")
    (tmp_path / "link").symlink_to(victim)

    assert main(["eval-compare", str(base), str(base), "--json", str(tmp_path / "link")]) == 1
    assert victim.read_text() == "keep"


@pytest.mark.parametrize(
    "damage",
    ["missing", "no-results", "bad-json", "bad-type", "repeated", "symlink", "pipe"],
)
def test_a_missing_or_unreadable_run_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    base = _run(tmp_path / "base", [_line("q0")])
    other = tmp_path / "other"
    if damage != "missing":
        _run(other, [_line("q0")])
        results = other / "results" / "locomo.jsonl"
        if damage == "no-results":
            results.unlink()
        elif damage == "bad-json":
            results.write_text("{secret\n")
        elif damage == "bad-type":
            results.write_text(json.dumps(_line("q0", latency_seconds="secret")) + "\n")
        elif damage == "repeated":
            results.write_text(results.read_text() * 2)
        elif damage == "symlink":
            results.rename(other / "moved")
            results.symlink_to(other / "moved")
        else:
            results.unlink()
            os.mkfifo(results)

    assert main(["eval-compare", str(base), str(other)]) == 1

    error = capsys.readouterr().err
    assert "cannot read run" in error
    assert "secret" not in error


def test_untrusted_text_cannot_form_markdown(tmp_path: Path) -> None:
    lines = [_line("q0", category="x|y\n<b>")]
    base = _run(tmp_path / "base", lines)

    text = compare.render_markdown(_compare(base, base))

    assert "category: x\\|y \\<b\\>" in text
