import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from agentmem.eval.datasets import _common, locomo, longmemeval
from agentmem.eval.datasets._common import DatasetError
from agentmem.models import QueryType

FIXTURES = Path(__file__).parents[1] / "fixtures" / "eval_memory"
LOADERS = [longmemeval, locomo]


def test_longmemeval_loads_sessions_in_time_order():
    first, second, third = longmemeval.load(FIXTURES / "longmemeval.json")

    assert first.item_id == "ku1"
    assert [item.source for item in first.inputs] == ["s1", "s2"]  # empty session skipped
    assert first.inputs[0].text == "user: I live in Lyon.\nassistant: Noted."
    assert first.inputs[0].at == datetime(2023, 1, 3, 18, 5, tzinfo=UTC)
    assert first.inputs[1].at == datetime(2023, 5, 20, 2, 21, tzinfo=UTC)
    assert first.question == "Where does the user live? (asked on 2023-06-01)"
    assert first.gold_answer == "Porto"
    assert first.as_of is None
    assert [item.query_type for item in (first, second, third)] == [
        QueryType.FACTUAL,
        QueryType.TEMPORAL,
        QueryType.HYBRID,
    ]
    assert [item.tests_update for item in (first, second, third)] == [True, False, False]
    assert second.gold_answer == "12"


def test_locomo_loads_every_question_with_the_conversation():
    items = list(locomo.load(FIXTURES / "locomo.json"))

    assert [item.item_id for item in items] == [f"conv-1-q{n}" for n in range(5)]
    assert [item.source for item in items[0].inputs] == ["conv-1/session_2", "conv-1/session_10"]
    assert items[0].inputs[0].at == datetime(2023, 5, 8, 13, 56, tzinfo=UTC)
    assert items[0].inputs[1].at == datetime(2023, 9, 13, 0, 9, tzinfo=UTC)
    assert items[0].inputs[0].text == (
        "Ana: I adopted a dog.\nBen: Look! [shares an image: a photo of a beach]"
    )
    assert [item.query_type for item in items] == [
        QueryType.FACTUAL,
        QueryType.TEMPORAL,
        QueryType.FACTUAL,
        QueryType.HYBRID,
        QueryType.HYBRID,
    ]
    assert items[2].gold_answer == locomo.NO_ANSWER
    assert items[3].gold_answer == "2023"
    assert not any(item.tests_update for item in items)


@pytest.mark.parametrize("loader", LOADERS)
def test_limit(loader):
    path = FIXTURES / f"{loader.__name__.rsplit('.', 1)[1]}.json"

    assert len(list(loader.load(path, limit=2))) == 2
    assert list(loader.load(path, limit=0)) == []
    with pytest.raises(ValueError, match="limit"):
        loader.load(path, limit=-1)


@pytest.mark.parametrize("loader", LOADERS)
def test_missing_dataset_says_how_to_download_it(loader, tmp_path):
    name = loader.__name__.rsplit(".", 1)[1]

    with pytest.raises(DatasetError, match=rf"no dataset file.*{name}\.download\(\)"):
        loader.load(tmp_path / "absent.json")


@pytest.mark.parametrize("loader", LOADERS)
@pytest.mark.parametrize("content", ["not json", "{}", "[{}]", "[null]"])
def test_bad_file_is_a_dataset_error(loader, content, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(DatasetError):
        list(loader.load(path))


def _serving(body: bytes, seen: list[str]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, content=body)

    return httpx.MockTransport(handle)


@pytest.mark.parametrize("loader", LOADERS)
def test_download_uses_https_and_writes_under_eval_data(loader, tmp_path):
    seen: list[str] = []
    body = json.dumps([]).encode()

    path = loader.download(base_dir=tmp_path, transport=_serving(body, seen))

    assert seen[0].startswith("https://")
    assert path == tmp_path / loader.DEFAULT_PATH
    assert path.is_relative_to(tmp_path / "eval" / "data")
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == [path]
    assert list(loader.load(path)) == []


def test_unknown_longmemeval_variant():
    with pytest.raises(ValueError, match="unknown variant"):
        longmemeval.download("../x")


def test_redirect_away_from_https_is_refused(tmp_path):
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://example.invalid/data"})

    with pytest.raises(DatasetError, match="HTTPS"):
        locomo.download(base_dir=tmp_path, transport=httpx.MockTransport(handle))

    assert len(seen) == 1
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


@pytest.mark.parametrize(("status", "max_bytes"), [(404, 100), (200, 3)])
def test_failed_download_keeps_the_old_file(status, max_bytes, tmp_path):
    target = tmp_path / "eval" / "data" / "x.json"
    target.parent.mkdir(parents=True)
    target.write_text("old")
    transport = httpx.MockTransport(lambda _: httpx.Response(status, content=b"too long"))

    with pytest.raises(DatasetError):
        _common.download_file(
            "https://example.invalid/x.json",
            Path("x.json"),
            base_dir=tmp_path,
            max_bytes=max_bytes,
            transport=transport,
        )

    assert target.read_text() == "old"
    assert list(target.parent.iterdir()) == [target]
