import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from agentmem.eval.datasets import drift, graphrag_bench
from agentmem.eval.datasets.errors import DatasetError
from agentmem.models import QueryType

ROOT = Path(__file__).parents[2]
CORPUS = ROOT / "eval" / "corpora" / "drift"
FIXTURE = ROOT / "tests" / "fixtures" / "eval_corpus" / "graphrag_bench"

VERSION = {"id": "v1", "source": "a.md", "at": "2025-01-01T00:00:00Z", "text": "one"}
QUESTION = {
    "id": "q1",
    "at": "2025-02-01T00:00:00Z",
    "question": "What?",
    "answer": "one",
    "query_type": "factual",
    "tests_update": False,
}


def _write(directory: Path, sources: list, questions: list) -> Path:
    for name, records in (("sources.jsonl", sources), ("questions.jsonl", questions)):
        lines = [r if isinstance(r, str) else json.dumps(r) for r in records]
        (directory / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


# --- Drift ------------------------------------------------------------------


def test_drift_corpus_is_time_ordered_and_covers_updates():
    items = {item.item_id: item for item in drift.load(CORPUS)}

    for item in items.values():
        times = [version.at for version in item.inputs]
        assert times == sorted(times)
    assert any(item.tests_update for item in items.values())
    assert any(item.as_of for item in items.values())
    early = items["storage-early"]
    assert "DuckDB" not in " ".join(version.text for version in early.inputs)
    assert len(early.inputs) < len(items["storage-current"].inputs)


def test_drift_includes_versions_up_to_the_question_time(tmp_path):
    later = VERSION | {"id": "v2", "at": "2025-02-01T00:00:00Z", "text": "two lines"}
    future = VERSION | {"id": "v3", "at": "2025-03-01T00:00:00Z", "text": "three"}
    lines = [VERSION, "", json.dumps(later, ensure_ascii=False), future]
    _write(tmp_path, lines, [QUESTION | {"tests_update": True}])

    (item,) = drift.load(tmp_path)

    assert [version.text for version in item.inputs] == ["one", "two lines"]
    assert item.inputs[0].source == "a.md"
    assert item.tests_update


def test_drift_limit(tmp_path):
    _write(tmp_path, [VERSION], [QUESTION, QUESTION | {"id": "q2"}])

    assert [item.item_id for item in drift.load(tmp_path, 1)] == ["q1"]
    assert list(drift.load(tmp_path, 0)) == []
    with pytest.raises(ValueError, match="negative"):
        list(drift.load(tmp_path, -1))


@pytest.mark.parametrize(
    ("sources", "questions", "file", "line", "reason"),
    [
        ([VERSION, "{nope"], [QUESTION], "sources.jsonl", 2, "invalid JSON"),
        (["[]"], [QUESTION], "sources.jsonl", 1, "entry"),
        ([VERSION | {"at": "2025-01-01T00:00:00"}], [QUESTION], "sources.jsonl", 1, "at"),
        ([VERSION | {"extra": 1}], [QUESTION], "sources.jsonl", 1, "extra"),
        ([VERSION, VERSION], [QUESTION], "sources.jsonl", 2, "duplicate id"),
        (
            [VERSION, VERSION | {"id": "v0", "at": "2024-01-01T00:00:00Z"}],
            [QUESTION],
            "sources.jsonl",
            2,
            "earlier",
        ),
        ([VERSION, VERSION | {"id": "v2"}], [QUESTION], "sources.jsonl", 2, "same time"),
        ([VERSION], ["", QUESTION | {"answer": ""}], "questions.jsonl", 2, "answer"),
        ([VERSION], [QUESTION, QUESTION], "questions.jsonl", 2, "duplicate id"),
        (
            [VERSION],
            [QUESTION | {"at": "2024-01-01T00:00:00Z"}],
            "questions.jsonl",
            1,
            "no source",
        ),
        ([VERSION], [QUESTION | {"as_of": "2026-01-01T00:00:00Z"}], "questions.jsonl", 1, "as_of"),
        ([VERSION], [QUESTION | {"tests_update": True}], "questions.jsonl", 1, "changed"),
    ],
)
def test_drift_reports_file_and_line(tmp_path, sources, questions, file, line, reason):
    _write(tmp_path, sources, questions)

    with pytest.raises(DatasetError, match=reason) as caught:
        list(drift.load(tmp_path))

    assert caught.value.path == tmp_path / file
    assert caught.value.line == line
    assert f"{file}:{line}" in str(caught.value)


def test_drift_missing_file(tmp_path):
    with pytest.raises(DatasetError, match="sources.jsonl: cannot read"):
        list(drift.load(tmp_path))


# --- GraphRAG-Bench ---------------------------------------------------------


def test_graphrag_bench_fixture_loads():
    items = list(graphrag_bench.load(FIXTURE))

    assert [item.item_id for item in items] == ["Medical-1", "Medical-2", "Novel-q1"]
    assert [item.query_type for item in items] == [
        QueryType.FACTUAL,
        QueryType.GLOBAL,
        QueryType.HYBRID,
    ]
    (novel,) = items[2].inputs
    assert novel.source == "Novel-2"
    assert "goose" in novel.text
    assert novel.at == datetime(2000, 1, 1, tzinfo=UTC)
    assert items[0].gold_answer == "A mild cough"
    assert not any(item.tests_update or item.as_of for item in items)


def test_graphrag_bench_limit():
    assert len(list(graphrag_bench.load(FIXTURE, 2))) == 2
    assert list(graphrag_bench.load(FIXTURE, 0)) == []
    with pytest.raises(ValueError, match="negative"):
        list(graphrag_bench.load(FIXTURE, -1))


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"answer": None}, "answer"),
        ({"source": "Nowhere"}, "unknown source"),
        ({"question_type": "Riddle"}, "unknown question_type"),
        ({"id": "Medical-1"}, "duplicate id"),
    ],
)
def test_graphrag_bench_reports_file_and_id(tmp_path, change, reason):
    directory = shutil.copytree(FIXTURE, tmp_path / "data")
    path = directory / "Questions" / "medical_questions.json"
    entries = json.loads(path.read_text(encoding="utf-8"))
    entries[1] |= change
    path.write_text(json.dumps(entries), encoding="utf-8")

    with pytest.raises(DatasetError, match=reason) as caught:
        list(graphrag_bench.load(directory))

    assert caught.value.path == path
    assert caught.value.entry == entries[1]["id"]


def test_graphrag_bench_reports_bad_files(tmp_path):
    with pytest.raises(DatasetError, match="no Questions"):
        list(graphrag_bench.load(tmp_path))

    directory = shutil.copytree(FIXTURE, tmp_path / "data")
    corpus = directory / "Corpus" / "medical.json"
    corpus.write_text('{"corpus_name": "Medical"}', encoding="utf-8")
    with pytest.raises(DatasetError, match=r"medical.json \(entry Medical\): context"):
        list(graphrag_bench.load(directory))
    corpus.write_text("[\n{,", encoding="utf-8")
    with pytest.raises(DatasetError, match="medical.json:2: invalid JSON"):
        list(graphrag_bench.load(directory))


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _serve_fixture(request: httpx.Request) -> httpx.Response:
    name = request.url.path.split("/Datasets/")[1]
    return httpx.Response(200, content=(FIXTURE / name).read_bytes())


def _files(directory: Path) -> set[str]:
    return {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}


def test_download_writes_only_under_eval_data(tmp_path):
    target = graphrag_bench.download(tmp_path, client=_client(_serve_fixture))

    assert target == tmp_path / "eval" / "data" / "graphrag_bench"
    assert _files(tmp_path) == {f"eval/data/graphrag_bench/{name}" for name in _files(FIXTURE)}
    assert len(list(graphrag_bench.load(target))) == 3


def test_download_failure_leaves_no_partial_file(tmp_path):
    client = _client(lambda request: httpx.Response(404))

    with pytest.raises(DatasetError, match="download failed"):
        graphrag_bench.download(tmp_path, ["medical"], client=client)

    assert _files(tmp_path) == set()


def test_download_size_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(graphrag_bench, "MAX_DOWNLOAD_BYTES", 10)

    with pytest.raises(DatasetError, match="larger than"):
        graphrag_bench.download(tmp_path, client=_client(_serve_fixture))

    assert _files(tmp_path) == set()


def test_download_refuses_a_symlink_out_of_eval_data(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    data = tmp_path / "eval" / "data"
    data.mkdir(parents=True)
    (data / "graphrag_bench").symlink_to(outside, target_is_directory=True)

    with pytest.raises(DatasetError, match="outside"):
        graphrag_bench.download(tmp_path, client=_client(_serve_fixture))

    assert _files(outside) == set()


def test_download_rejects_unknown_subset(tmp_path):
    with pytest.raises(ValueError, match="unknown subsets"):
        graphrag_bench.download(tmp_path, ["../x"])
