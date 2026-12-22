"""Independent tester checks for S-040 (``eval-sample`` and ``eval-agreement``)."""

import csv
import json
import stat
from pathlib import Path
from typing import Any

import pytest

from agentmem.cli import main
from agentmem.eval import human_check
from agentmem.eval.runs import RunDir


def _line(item: str, verdict: str | None = "correct", **changes: Any) -> dict[str, Any]:
    return {
        "item_id": item,
        "question": f"q {item}",
        "gold_answer": f"ref {item}",
        "prediction": f"ans {item}",
        "verdict": verdict,
        "error": None,
        **changes,
    }


def _make_run(
    path: Path,
    system: str,
    lines: list[dict[str, Any]],
    *,
    started_at: str | None = "2026-01-01T00:00:00+00:00",
) -> Path:
    manifest: dict[str, Any] = {"benchmark": "drift", "system": system}
    if started_at is not None:
        manifest["started_at"] = started_at
    run = RunDir(path)
    run.start(manifest)
    for line in lines:
        run.append_result(line)
    return path


def _read_rows(out: Path) -> list[dict[str, str]]:
    with (out / "answers.csv").open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _read_key(out: Path) -> dict[str, Any]:
    return json.loads((out / "key.json").read_text(encoding="utf-8"))["samples"]


def _write_verdicts(out: Path, verdicts: dict[str, str]) -> None:
    rows = _read_rows(out)
    with (out / "answers.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "human_verdict": verdicts.get(row["sample_id"], "")})


def test_three_runs_equal_split_with_remainder_and_distinct_blind_names(tmp_path: Path) -> None:
    run_paths = [
        _make_run(
            tmp_path / f"secret_dir_{tag}",
            f"secret_sys_{tag}",
            [_line(f"item_{tag}_{i}", ("correct", "incorrect")[i % 2]) for i in range(6)],
        )
        for tag in ("alpha", "beta", "gamma")
    ]
    out = tmp_path / "sample"
    assert (
        main(["eval-sample", *map(str, run_paths), "--n", "10", "--seed", "11", "--out", str(out)])
        == 0
    )

    rows, key = _read_rows(out), _read_key(out)
    assert len(rows) == 10
    counts = [
        sum(Path(e["run"]).name == f"secret_dir_{t}" for e in key.values())
        for t in ("alpha", "beta", "gamma")
    ]
    assert sorted(counts) == [3, 3, 4]

    raw_bytes = (out / "answers.csv").read_bytes()
    assert raw_bytes.startswith(b"\xef\xbb\xbf")
    text = raw_bytes.decode("utf-8-sig")
    for forbidden in ("secret_dir_", "secret_sys_", str(tmp_path)):
        assert forbidden not in text
    for name in ("answers.csv", "key.json"):
        assert stat.S_IMODE((out / name).stat().st_mode) == 0o600


def test_sample_order_independent_of_result_line_order(tmp_path: Path) -> None:
    items = [_line(f"id-{i}", ("correct", "incorrect")[i % 2]) for i in range(10)]
    r1 = _make_run(tmp_path / "a", "sys1", items)
    r2 = _make_run(tmp_path / "b", "sys1", list(reversed(items)))
    assert (
        main(["eval-sample", str(r1), "--n", "6", "--seed", "7", "--out", str(tmp_path / "o1")])
        == 0
    )
    assert (
        main(["eval-sample", str(r2), "--n", "6", "--seed", "7", "--out", str(tmp_path / "o2")])
        == 0
    )
    assert (tmp_path / "o1" / "answers.csv").read_bytes() == (
        tmp_path / "o2" / "answers.csv"
    ).read_bytes()


def test_sample_usage_errors_and_dangling_key_symlink(tmp_path: Path) -> None:
    run = _make_run(tmp_path / "run", "sys1", [_line("a"), _line("b")])
    link_to_run = tmp_path / "run_link"
    link_to_run.symlink_to(run)

    assert (
        main(["eval-sample", str(run), "--n", "0", "--seed", "1", "--out", str(tmp_path / "o0")])
        == 2
    )
    assert (
        main(["eval-sample", str(run), "--n", "-1", "--seed", "1", "--out", str(tmp_path / "on")])
        == 2
    )
    assert (
        main(
            [
                "eval-sample",
                str(run),
                str(link_to_run),
                "--n",
                "2",
                "--seed",
                "1",
                "--out",
                str(tmp_path / "od"),
            ]
        )
        == 2
    )

    out = tmp_path / "existing"
    out.mkdir()
    target = tmp_path / "do_not_create"
    (out / "key.json").symlink_to(target)
    assert main(["eval-sample", str(run), "--n", "1", "--seed", "1", "--out", str(out)]) == 2
    assert not target.exists()


def test_sample_rejects_bad_manifest_and_non_string_fields(tmp_path: Path) -> None:
    bad_manifest = tmp_path / "bad_manifest"
    bad_manifest.mkdir()
    (bad_manifest / "manifest.json").write_text("[]", encoding="utf-8")
    assert (
        main(
            [
                "eval-sample",
                str(bad_manifest),
                "--n",
                "1",
                "--seed",
                "1",
                "--out",
                str(tmp_path / "o1"),
            ]
        )
        == 1
    )

    bad_pred = _make_run(tmp_path / "bad_pred", "sys1", [_line("a", prediction=None)])
    assert (
        main(
            ["eval-sample", str(bad_pred), "--n", "1", "--seed", "1", "--out", str(tmp_path / "o2")]
        )
        == 1
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("\uff0b1", "'\uff0b1"),
        ("\uff0d1", "'\uff0d1"),
        ("\uff20SUM", "'\uff20SUM"),
        ("\x00=1+1", "'=1+1"),
        ("\xa0=1+1", "'\xa0=1+1"),
        ("plain text", "plain text"),
        ("42", "42"),
    ],
)
def test_formula_neutralisation_extra_cases(tmp_path: Path, raw: str, expected: str) -> None:
    run = _make_run(
        tmp_path / "run", "sys1", [_line("a", question=raw, gold_answer=raw, prediction=raw)]
    )
    out = tmp_path / "out"
    assert main(["eval-sample", str(run), "--n", "1", "--seed", "1", "--out", str(out)]) == 0
    row = _read_rows(out)[0]
    assert row["question"] == row["reference"] == row["answer"] == expected


def test_sample_round_trips_multiline_quoted_unicode_and_none_started_at(tmp_path: Path) -> None:
    text = 'He said "hello", then paused.\nSecond line — café'
    run = _make_run(
        tmp_path / "run",
        "sys1",
        [_line("a", question=text, gold_answer=text, prediction=text, verdict="correct")],
        started_at=None,
    )
    out = tmp_path / "out"
    assert main(["eval-sample", str(run), "--n", "1", "--seed", "1", "--out", str(out)]) == 0
    row = _read_rows(out)[0]
    assert row["question"] == row["reference"] == row["answer"] == text
    _write_verdicts(out, {row["sample_id"]: "correct"})
    assert main(["eval-agreement", str(out)]) == 0


def test_kappa_constant_total_disagreement_and_negative_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Constant perfect agreement: chance == 1, kappa is undefined (n/a).
    r_const = _make_run(tmp_path / "const", "s", [_line(f"c{i}", "correct") for i in range(4)])
    o_const = tmp_path / "o_const"
    assert (
        main(["eval-sample", str(r_const), "--n", "4", "--seed", "1", "--out", str(o_const)]) == 0
    )
    _write_verdicts(o_const, {sid: "correct" for sid in _read_key(o_const)})
    capsys.readouterr()
    assert main(["eval-agreement", str(o_const)]) == 0
    assert (
        capsys.readouterr().out.splitlines()[0] == "overall: compared 4, agreement 1.000, kappa n/a"
    )

    # Total disagreement with opposite constants: agreement 0, chance 0, kappa 0.
    o_opp = tmp_path / "o_opp"
    assert main(["eval-sample", str(r_const), "--n", "4", "--seed", "1", "--out", str(o_opp)]) == 0
    _write_verdicts(o_opp, {sid: "incorrect" for sid in _read_key(o_opp)})
    capsys.readouterr()
    assert main(["eval-agreement", str(o_opp)]) == 0
    assert (
        capsys.readouterr().out.splitlines()[0]
        == "overall: compared 4, agreement 0.000, kappa 0.000"
    )

    # Negative kappa: balanced judge & human disagree on every item (po=0, pe=0.5 => kappa=-1).
    r_neg = _make_run(
        tmp_path / "neg",
        "s",
        [
            _line("n0", "correct"),
            _line("n1", "correct"),
            _line("n2", "incorrect"),
            _line("n3", "incorrect"),
        ],
    )
    o_neg = tmp_path / "o_neg"
    assert main(["eval-sample", str(r_neg), "--n", "4", "--seed", "1", "--out", str(o_neg)]) == 0
    _write_verdicts(
        o_neg,
        {
            sid: ("incorrect" if e["verdict"] == "correct" else "correct")
            for sid, e in _read_key(o_neg).items()
        },
    )
    capsys.readouterr()
    assert main(["eval-agreement", str(o_neg)]) == 0
    assert (
        capsys.readouterr().out.splitlines()[0]
        == "overall: compared 4, agreement 0.000, kappa -1.000"
    )


def test_agreement_aggregates_multiple_runs_for_same_system_and_handles_all_empty_system(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    r1 = _make_run(tmp_path / "r1", "agentmem", [_line("a1", "correct"), _line("a2", "incorrect")])
    r2 = _make_run(tmp_path / "r2", "agentmem", [_line("b1", "correct"), _line("b2", "incorrect")])
    r3 = _make_run(tmp_path / "r3", "baseline", [_line("c1", "correct"), _line("c2", "incorrect")])
    out = tmp_path / "out"
    assert (
        main(
            ["eval-sample", str(r1), str(r2), str(r3), "--n", "6", "--seed", "2", "--out", str(out)]
        )
        == 0
    )
    verdicts = {
        sid: ("" if Path(e["run"]).name == "r3" else e["verdict"])
        for sid, e in _read_key(out).items()
    }
    _write_verdicts(out, verdicts)
    capsys.readouterr()

    assert main(["eval-agreement", str(out)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "overall: compared 4, agreement 1.000, kappa 1.000",
        "agentmem: compared 4, agreement 1.000, kappa 1.000",
        "baseline: compared 0, agreement n/a, kappa n/a",
        "rows left empty: 2",
    ]


def test_agreement_reordered_extra_columns_short_row_and_different_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _make_run(tmp_path / "rel_run", "agentmem", [_line("a", "correct"), _line("b", "incorrect")])
    out = tmp_path / "out"
    monkeypatch.chdir(tmp_path)
    assert main(["eval-sample", "rel_run", "--n", "2", "--seed", "1", "--out", "out"]) == 0

    rows = _read_rows(out)
    # Reorder columns, add a notes column, omit trailing human_verdict on the second row.
    with (out / "answers.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["notes", "sample_id", "question", "reference", "answer", "human_verdict"])
        writer.writerow(
            [
                "ok",
                rows[0]["sample_id"],
                rows[0]["question"],
                rows[0]["reference"],
                rows[0]["answer"],
                "correct",
            ]
        )
        writer.writerow(
            [
                "blank",
                rows[1]["sample_id"],
                rows[1]["question"],
                rows[1]["reference"],
                rows[1]["answer"],
            ]
        )

    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    monkeypatch.chdir(other_dir)
    capsys.readouterr()
    assert main(["eval-agreement", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "overall: compared 1," in printed
    assert "rows left empty: 1" in printed


@pytest.mark.parametrize(
    "case",
    [
        "missing-key",
        "missing-dir",
        "symlink-csv",
        "symlink-key",
        "dup-id",
        "unknown-id",
        "bad-csv-nul",
        "non-utf8-key",
        "bad-key-verdict",
        "missing-system",
    ],
)
def test_agreement_exits_one_on_additional_error_cases(tmp_path: Path, case: str) -> None:
    run = _make_run(tmp_path / "run", "agentmem", [_line("a", "correct"), _line("b", "incorrect")])
    out = tmp_path / "out"
    assert main(["eval-sample", str(run), "--n", "2", "--seed", "1", "--out", str(out)]) == 0
    answers, key = out / "answers.csv", out / "key.json"

    if case == "missing-key":
        key.unlink()
    elif case == "missing-dir":
        out = tmp_path / "does_not_exist"
    elif case == "symlink-csv":
        real = tmp_path / "real.csv"
        answers.rename(real)
        answers.symlink_to(real)
    elif case == "symlink-key":
        real = tmp_path / "real.json"
        key.rename(real)
        key.symlink_to(real)
    elif case == "dup-id":
        answers.write_text(
            "sample_id,human_verdict\ns001,correct\ns001,incorrect\n", encoding="utf-8"
        )
    elif case == "unknown-id":
        answers.write_text(
            "sample_id,human_verdict\ns001,correct\ns999,incorrect\n", encoding="utf-8"
        )
    elif case == "bad-csv-nul":
        answers.write_bytes(b"sample_id,human_verdict\ns001,\x00correct\n")
    elif case == "non-utf8-key":
        key.write_bytes(b"\xff\xfe")
    elif case == "bad-key-verdict":
        data = json.loads(key.read_text(encoding="utf-8"))
        next(iter(data["samples"].values()))["verdict"] = "unparseable"
        key.write_text(json.dumps(data), encoding="utf-8")
    elif case == "missing-system":
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        del manifest["system"]
        RunDir(run).write_manifest(manifest)

    assert main(["eval-agreement", str(out)]) == 1


def test_direct_score_helper_and_errors_return_expected_types() -> None:
    empty = human_check._score([])
    assert empty == human_check.Score(0, None, None)
    assert issubclass(human_check.SampleUsageError, human_check.HumanCheckError)
