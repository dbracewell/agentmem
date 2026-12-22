"""S-035 tester: extra CLI and edge-case checks for selection and the held-out guard."""

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.eval import harness, selection
from agentmem.eval.selection import SelectionError, select
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import QueryType

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "eval_memory"
AT = datetime(2024, 1, 1, tzinfo=UTC)


def _item(item_id: str, group: str | None = None) -> BenchItem:
    return BenchItem(
        item_id=item_id,
        inputs=(BenchInput(text=f"text of {group or item_id}", at=AT),),
        question="q?",
        gold_answer="a",
        query_type=QueryType.FACTUAL,
        group=group,
    )


class _Recorder:
    def __init__(self) -> None:
        self.created = False
        self.ingests = 0
        self.questions: list[str] = []

    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        self.ingests += 1

    def answer(self, question: str, as_of=None) -> str:
        self.questions.append(question)
        return "answer"


class _Judge:
    model_id = "fake-judge"

    def judge(self, question: str, gold_answer: str, prediction: str) -> Verdict:
        return Verdict.CORRECT


@pytest.fixture
def system(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
    recorder = _Recorder()

    def create_system(settings):
        recorder.created = True
        return recorder

    monkeypatch.setattr(harness, "create_system", create_system)
    monkeypatch.setattr(harness, "create_judge", lambda settings: _Judge())
    return recorder


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    record = json.loads((FIXTURES / "locomo.json").read_text())[0]
    records = [{**record, "sample_id": name} for name in ("conv-26", "conv-99", "conv-30")]
    (tmp_path / "locomo.json").write_text(json.dumps(records))
    (tmp_path / "cfg.toml").write_text('seed = 3\n[embedding]\nprovider = "hashing"\n')
    splits = tmp_path / "eval" / "protocol" / "splits.toml"
    splits.parent.mkdir(parents=True)
    splits.write_text((ROOT / "eval" / "protocol" / "splits.toml").read_text())
    return tmp_path


def _run(*argv: str, benchmark: str = "locomo", data: str | Path = "locomo.json", out: str = "out"):
    return main(
        ["eval", benchmark, "--config", "cfg.toml", "--data", str(data), "--out", out, *argv]
    )


def _rows(work: Path, benchmark: str = "locomo", out: str = "out") -> list[dict]:
    path = work / out / "results" / f"{benchmark}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def _manifest(work: Path, out: str = "out") -> dict:
    return json.loads((work / out / "manifest.json").read_text())


def test_cli_repeatable_group_filters_rows_and_runs_dev_without_flag(
    work: Path, system: _Recorder
) -> None:
    code = _run("--group", "conv-30", "--group", "conv-26")

    assert code == 0
    rows = _rows(work)
    assert len(rows) == 10
    assert {row["group"] for row in rows} == {"conv-26", "conv-30"}
    assert "conv-99" not in {row["group"] for row in rows}
    manifest = _manifest(work)
    assert manifest["held_out"] is False
    assert manifest["selection"] == {
        "groups": ["conv-26", "conv-30"],
        "sample": None,
        "seed": None,
        "split": None,
        "limit": None,
    }


def test_cli_unknown_group_under_limit_exits_2_with_splits(
    work: Path, system: _Recorder, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _run("--group", "conv-26", "--group", "missing", "--limit", "1")

    assert code == 2
    err = capsys.readouterr().err
    assert "unknown group 'missing'" in err
    assert "known groups: conv-26, conv-99, conv-30" in err
    assert not system.created
    assert system.ingests == 0
    assert not (work / "out").exists()


def test_cli_seed_is_null_in_manifest_when_sample_omitted(work: Path, system: _Recorder) -> None:
    code = _run("--seed", "99", "--limit", "2")

    assert code == 0
    assert _manifest(work)["selection"] == {
        "groups": None,
        "sample": None,
        "seed": None,
        "split": None,
        "limit": 2,
    }


def test_cli_longmemeval_split_dev_and_held_out_manifest(work: Path, system: _Recorder) -> None:
    data = FIXTURES / "longmemeval.json"

    assert _run("--split", "dev", benchmark="longmemeval", data=data, out="out-dev") == 0
    assert _rows(work, benchmark="longmemeval", out="out-dev") == []
    assert _manifest(work, out="out-dev")["held_out"] is False

    assert _run("--held-out", benchmark="longmemeval", data=data, out="out-held") == 0
    assert len(_rows(work, benchmark="longmemeval", out="out-held")) == 3
    assert _manifest(work, out="out-held")["held_out"] is True


def test_cli_split_held_out_with_limit_zero_runs_without_flag(
    work: Path, system: _Recorder
) -> None:
    assert _run("--split", "held-out", "--limit", "0") == 0
    assert _rows(work) == []
    assert _manifest(work)["held_out"] is False


def test_sample_zero_still_reports_unknown_group() -> None:
    items = [_item("g1-q0", "g1"), _item("g2-q0", "g2")]
    with pytest.raises(SelectionError, match=r"unknown group 'nope'; known groups: g1, g2"):
        list(select(items, groups=["nope"], sample=0))


def test_splits_path_is_relative_constant() -> None:
    assert not selection.SPLITS_PATH.is_absolute()
