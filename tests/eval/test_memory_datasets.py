import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from agentmem.eval.datasets import _common, locomo, longmemeval
from agentmem.eval.datasets._common import DatasetError
from agentmem.models import QueryType

UNPINNED_DOWNLOADS = True  # mocked downloads serve synthetic bodies; see tests/eval/conftest.py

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


def test_longmemeval_items_keep_the_question_type_and_have_no_group():
    items = list(longmemeval.load(FIXTURES / "longmemeval.json"))

    assert [item.category for item in items] == [
        "knowledge-update",
        "temporal-reasoning",
        "multi-session",
    ]
    assert all(item.group is None for item in items)


def test_locomo_items_are_grouped_by_conversation_and_keep_the_category():
    items = list(locomo.load(FIXTURES / "locomo.json"))

    assert [item.category for item in items] == [
        "single-hop",
        "temporal",
        "adversarial",
        "multi-hop",
        "open-domain",
    ]
    assert {item.group for item in items} == {"conv-1"}
    assert all(item.inputs == items[0].inputs for item in items)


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


def test_longmemeval_all_query_types_abstention_and_blank_turns(tmp_path):
    records = [
        {
            "question_id": f"q-{kind}",
            "question_type": kind,
            "question": f"Question for {kind}?",
            "answer": "yes",
            "question_date": "2023/06/01 (Thu) 09:00",
            "haystack_session_ids": ["s1"],
            "haystack_dates": ["2023/05/01 (Mon) 10:00"],
            "haystack_sessions": [
                [
                    {"role": "user", "content": "   "},
                    {"role": "user", "content": "Actual turn."},
                ]
            ],
        }
        for kind in (
            "single-session-user",
            "single-session-assistant",
            "single-session-preference",
        )
    ]
    records.append(
        {
            "question_id": "ku2_abs",
            "question_type": "knowledge-update",
            "question": "What car does the user drive?",
            "answer": "Not mentioned.",
            "question_date": "2023/06/01 (Thu) 09:00",
            "haystack_session_ids": ["s1"],
            "haystack_dates": ["2023/05/01 (Mon) 10:00"],
            "haystack_sessions": [[{"role": "user", "content": "I ride a bike."}]],
        }
    )
    path = tmp_path / "lme.json"
    path.write_text(json.dumps(records), encoding="utf-8")

    items = list(longmemeval.load(str(path)))

    assert len(items) == 4
    assert all(item.query_type == QueryType.FACTUAL for item in items)
    assert all(not item.tests_update for item in items)
    assert items[0].inputs[0].text == "user: Actual turn."


def test_longmemeval_mismatched_haystack_lengths_is_dataset_error(tmp_path):
    bad = [
        {
            "question_id": "bad1",
            "question_type": "single-session-user",
            "question": "Q?",
            "answer": "A",
            "question_date": "2023/06/01 (Thu) 09:00",
            "haystack_session_ids": ["s1", "s2"],
            "haystack_dates": ["2023/05/01 (Mon) 10:00"],
            "haystack_sessions": [[{"role": "user", "content": "Hi"}]],
        }
    ]
    path = tmp_path / "mismatch.json"
    path.write_text(json.dumps(bad), encoding="utf-8")

    with pytest.raises(DatasetError, match="record 0 is malformed"):
        list(longmemeval.load(path))


def test_locomo_multiple_conversations_empty_session_and_limit(tmp_path):
    records = [
        {
            "sample_id": "c1",
            "conversation": {
                "session_1_date_time": "9:00 am on 1 May, 2023",
                "session_1": [],
                "session_2_date_time": "10:00 am on 2 May, 2023",
                "session_2": [{"speaker": "A", "text": "Hello from c1."}],
            },
            "qa": [
                {"question": "Q1?", "answer": "A1", "category": 4},
                {"question": "Q2?", "answer": "A2", "category": 2},
            ],
        },
        {
            "sample_id": "c2",
            "conversation": {
                "session_1_date_time": "11:00 am on 3 May, 2023",
                "session_1": [{"speaker": "B", "text": "Hello from c2."}],
            },
            "qa": [
                {"question": "Q3?", "answer": "A3", "category": 1},
            ],
        },
    ]
    path = tmp_path / "locomo_multi.json"
    path.write_text(json.dumps(records), encoding="utf-8")

    items = list(locomo.load(str(path), limit=3))

    assert [item.item_id for item in items] == ["c1-q0", "c1-q1", "c2-q0"]
    assert items[0].inputs == items[1].inputs
    assert [item.group for item in items] == ["c1", "c1", "c2"]
    assert [i.source for i in items[0].inputs] == ["c1/session_2"]
    assert [i.source for i in items[2].inputs] == ["c2/session_1"]
    assert items[2].inputs[0].text == "B: Hello from c2."


def test_locomo_unknown_category_is_dataset_error(tmp_path):
    bad = [
        {
            "sample_id": "c1",
            "conversation": {
                "session_1_date_time": "9:00 am on 1 May, 2023",
                "session_1": [{"speaker": "A", "text": "Hi"}],
            },
            "qa": [{"question": "Q?", "answer": "A", "category": 99}],
        }
    ]
    path = tmp_path / "bad_cat.json"
    path.write_text(json.dumps(bad), encoding="utf-8")

    with pytest.raises(DatasetError, match="conversation 0 is malformed"):
        list(locomo.load(path))


@pytest.mark.parametrize("loader", LOADERS)
def test_default_path_missing_reports_download_instructions(loader, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    name = loader.__name__.rsplit(".", 1)[1]

    with pytest.raises(DatasetError) as exc:
        loader.load()

    message = str(exc.value)
    assert str(loader.DEFAULT_PATH) in message
    assert f"{name}.download()" in message
    if loader is locomo:
        assert "CC BY-NC 4.0" in message


@pytest.mark.parametrize("variant", ["oracle", "s", "m"])
def test_longmemeval_all_variants_download_over_https_under_eval_data(variant, tmp_path):
    seen: list[str] = []
    body = json.dumps([]).encode()

    path = longmemeval.download(variant, base_dir=tmp_path, transport=_serving(body, seen))

    assert len(seen) == 1
    assert seen[0].startswith("https://")
    assert path.is_relative_to(tmp_path / "eval" / "data" / "longmemeval")
    assert path.exists()


def test_non_https_url_is_refused_before_request(tmp_path):
    seen: list[str] = []

    with pytest.raises(DatasetError, match="HTTPS"):
        _common.download_file(
            "http://example.invalid/data.json",
            Path("data.json"),
            base_dir=tmp_path,
            max_bytes=100,
            transport=_serving(b"[]", seen),
        )

    assert seen == []
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_https_to_https_redirect_succeeds(tmp_path):
    seen: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if len(seen) == 1:
            return httpx.Response(
                302, headers={"location": "https://cdn.example.invalid/file.json"}
            )
        return httpx.Response(200, content=b"[]")

    path = longmemeval.download(base_dir=tmp_path, transport=httpx.MockTransport(handle))

    assert len(seen) == 2
    assert all(url.startswith("https://") for url in seen)
    assert path == tmp_path / longmemeval.DEFAULT_PATH
    assert path.read_text(encoding="utf-8") == "[]"


def test_longmemeval_unknown_question_type_is_named(tmp_path):
    record = json.loads((FIXTURES / "longmemeval.json").read_text(encoding="utf-8"))[1]
    record["question_type"] = "brand-new-type"
    path = tmp_path / "lme.json"
    path.write_text(json.dumps([record]), encoding="utf-8")

    with pytest.raises(DatasetError, match="brand-new-type"):
        list(longmemeval.load(path))


def test_longmemeval_stops_reading_after_the_limit(tmp_path):
    record = json.loads((FIXTURES / "longmemeval.json").read_text(encoding="utf-8"))[1]
    path = tmp_path / "lme.json"
    # Everything after the first element is invalid, so reading past it would fail.
    path.write_text(json.dumps([record])[:-1] + ", {oops", encoding="utf-8")

    assert len(list(longmemeval.load(path, limit=1))) == 1


def test_longmemeval_unknown_question_type_is_not_rewrapped_or_truncated(tmp_path):
    record = json.loads((FIXTURES / "longmemeval.json").read_text(encoding="utf-8"))[1]
    record["question_type"] = "brand-new-type"
    folder = tmp_path / ("deep" * 40)
    folder.mkdir()
    path = folder / "lme.json"
    path.write_text(json.dumps([record]), encoding="utf-8")

    with pytest.raises(DatasetError) as caught:
        list(longmemeval.load(path))

    assert "brand-new-type" in str(caught.value)
    assert "malformed" not in str(caught.value)
