"""``eval-sample`` and ``eval-agreement`` (architecture §13.7)."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from agentmem.cli import main
from agentmem.eval.runs import RunDir


def _line(item: str, verdict: str | None = "correct", **changes: Any) -> dict[str, Any]:
    line = {
        "item_id": item,
        "question": f"question {item}",
        "gold_answer": f"reference {item}",
        "prediction": f"answer {item}",
        "verdict": verdict,
        "error": None,
    }
    return {**line, **changes}


def _run(path: Path, system: str, lines: list[dict[str, Any]], started: str = "t0") -> Path:
    run = RunDir(path)
    run.start({"benchmark": "drift", "system": system, "started_at": started})
    for line in lines:
        run.append_result(line)
    return path


@pytest.fixture
def runs(tmp_path: Path) -> list[str]:
    return [
        str(
            _run(
                tmp_path / name,
                system,
                [_line(f"{name}-{i}", ("correct", "incorrect")[i % 2]) for i in range(8)],
            )
        )
        for name, system in (("one", "agentmem"), ("two", "vector_rag"))
    ]


def _sample(runs: list[str], out: Path, n: int = 10, seed: int = 3) -> int:
    return main(["eval-sample", *runs, "--n", str(n), "--seed", str(seed), "--out", str(out)])


def _rows(out: Path) -> list[dict[str, str]]:
    with (out / "answers.csv").open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _key(out: Path) -> dict[str, Any]:
    return json.loads((out / "key.json").read_text())["samples"]


def _fill(out: Path, verdicts: dict[str, str]) -> None:
    rows = _rows(out)
    with (out / "answers.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "human_verdict": verdicts.get(row["sample_id"], "")})


def test_sample_draws_equally_and_names_no_system_or_run(runs: list[str], tmp_path: Path) -> None:
    out = tmp_path / "check"
    assert _sample(runs, out) == 0

    rows, key = _rows(out), _key(out)
    assert list(rows[0]) == ["sample_id", "question", "reference", "answer", "human_verdict"]
    assert [row["sample_id"] for row in rows] == sorted(key)
    assert all(row["human_verdict"] == "" for row in rows)
    drawn = [Path(entry["run"]).name for entry in key.values()]
    assert (drawn.count("one"), drawn.count("two")) == (5, 5)
    assert drawn != sorted(drawn), "rows are in random order"
    for row in rows:
        item = key[row["sample_id"]]["item"]
        assert row["question"] == f"question {item}"
        assert row["answer"] == f"answer {item}"
        expected = ("correct", "incorrect")[int(item.split("-")[1]) % 2]
        assert key[row["sample_id"]]["verdict"] == expected
    text = (out / "answers.csv").read_text(encoding="utf-8-sig")
    assert not any(word in text for word in ("agentmem", "vector_rag", str(tmp_path)))


def test_sample_is_reproducible_for_a_seed(runs: list[str], tmp_path: Path) -> None:
    for name, seed in (("a", 3), ("b", 3), ("c", 4)):
        assert _sample(runs, tmp_path / name, seed=seed) == 0
    for file in ("answers.csv", "key.json"):
        assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "b" / file).read_bytes()
    assert _rows(tmp_path / "a") != _rows(tmp_path / "c")


def test_sample_spreads_a_remainder(runs: list[str], tmp_path: Path) -> None:
    assert _sample(runs, tmp_path / "out", n=7) == 0
    drawn = [Path(entry["run"]).name for entry in _key(tmp_path / "out").values()]
    assert sorted((drawn.count("one"), drawn.count("two"))) == [3, 4]


def test_sample_leaves_out_errors_and_unjudged_answers(tmp_path: Path) -> None:
    lines = [
        _line("good"),
        _line("failed", None, error="LLMError: no", prediction=None),
        _line("unjudged", None),
        _line("unread", "unparseable"),
    ]
    run = str(_run(tmp_path / "run", "agentmem", lines))
    assert _sample([run], tmp_path / "out", n=1) == 0
    assert [entry["item"] for entry in _key(tmp_path / "out").values()] == ["good"]
    assert _sample([run], tmp_path / "more", n=2) == 1
    assert not (tmp_path / "more").exists()


@pytest.mark.parametrize(
    "text", ["=1+1", "+1", "-1", "@SUM(A1)", "\tx", "\rx", "\n=1", "  =1", "\uff1d1"]
)
def test_formula_cells_are_neutralised(tmp_path: Path, text: str) -> None:
    line = _line("a", question=text, gold_answer=text, prediction=text)
    run = str(_run(tmp_path / "run", "agentmem", [line]))
    assert _sample([run], tmp_path / "out", n=1) == 0
    row = _rows(tmp_path / "out")[0]
    assert row["question"] == row["reference"] == row["answer"] == "'" + text


@pytest.mark.parametrize("existing", ["answers.csv", "key.json"])
def test_existing_files_are_never_overwritten(
    runs: list[str], tmp_path: Path, existing: str
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / existing).write_text("mine")
    assert _sample(runs, out) == 2
    assert (out / existing).read_text() == "mine"
    assert [path.name for path in out.iterdir()] == [existing]


def test_a_dangling_link_is_not_written_through(runs: list[str], tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "answers.csv").symlink_to(tmp_path / "elsewhere")
    assert _sample(runs, out) == 2
    assert not (tmp_path / "elsewhere").exists()


def test_bad_requests(runs: list[str], tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _sample(runs, out, n=1) == 2
    assert _sample([runs[0], runs[0]], out) == 2
    assert _sample([str(tmp_path / "missing")], out) == 1
    (Path(runs[0]) / "results" / "drift.jsonl").write_text("not json\n")
    assert _sample(runs, out) == 1
    assert not out.exists()


def test_agreement_and_kappa_overall_and_per_system(
    runs: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert _sample(runs, out, n=16) == 0
    verdicts = {}
    for sample_id, entry in _key(out).items():
        name, number = entry["item"].split("-")
        verdict = entry["verdict"]
        # "one": the human agrees everywhere. "two": says correct everywhere, two rows left empty.
        if name == "two":
            verdict = "" if number in ("6", "7") else " Correct "
        verdicts[sample_id] = verdict
    _fill(out, verdicts)
    capsys.readouterr()

    assert main(["eval-agreement", str(out)]) == 0
    # Overall: 14 compared, 11 agree; human 10 correct, judge 7: (11/14 - 1/2) / (1/2).
    assert capsys.readouterr().out.splitlines() == [
        "overall: compared 14, agreement 0.786, kappa 0.571",
        "agentmem: compared 8, agreement 1.000, kappa 1.000",
        "vector_rag: compared 6, agreement 0.500, kappa 0.000",
        "rows left empty: 2",
    ]


def test_agreement_of_an_untouched_sample(
    runs: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    assert _sample(runs, out) == 0
    capsys.readouterr()
    assert main(["eval-agreement", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "overall: compared 0, agreement n/a, kappa n/a" in printed
    assert "rows left empty: 10" in printed


@pytest.mark.parametrize("damage", ["verdict", "row", "columns", "encoding", "key", "no-csv"])
def test_agreement_rejects_damaged_files(runs: list[str], tmp_path: Path, damage: str) -> None:
    out = tmp_path / "out"
    assert _sample(runs, out) == 0
    answers = out / "answers.csv"
    if damage == "verdict":
        _fill(out, {"s001": "maybe"})
    elif damage == "row":
        answers.write_text("sample_id,human_verdict\ns001,correct\n")
    elif damage == "columns":
        answers.write_text("sample_id;human_verdict\n")
    elif damage == "encoding":
        answers.write_bytes(b"\xff\xfe")
    elif damage == "key":
        (out / "key.json").write_text('{"samples": []}')
    else:
        answers.unlink()
    assert main(["eval-agreement", str(out)]) == 1


def test_agreement_needs_the_runs_it_sampled(runs: list[str], tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _sample(runs, out) == 0
    _run(Path(runs[0]), "other", [], started="t1")
    assert main(["eval-agreement", str(out)]) == 1
    (Path(runs[0]) / "manifest.json").unlink()
    assert main(["eval-agreement", str(out)]) == 1
