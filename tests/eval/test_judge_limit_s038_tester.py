"""Independent tester checks for S-038 (remote judge token limit and ledger)."""

import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from agentmem.cli import main
from agentmem.config import ConfigError, load_settings
from agentmem.eval import harness, judging
from agentmem.eval.judge import LLMJudge, judge_prompt
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.models import QueryType

LEDGER = Path("eval/runs/judge-ledger.jsonl")
BASE = '[embedding]\nprovider = "hashing"\n'
REMOTE = BASE + '[models.judge]\nbase_url = "https://judge.example/v1"\nmax_tokens = 100\n'
DUMMY_CRED = "sk-test-super-secret-judge-key-98765"


class System:
    def __init__(self, predictions: dict[str, str] | None = None) -> None:
        self._predictions = predictions or {}

    def reset(self) -> None:
        pass

    def ingest(self, items: Any) -> None:
        pass

    def answer(self, question: str, as_of: Any = None) -> str:
        return self._predictions.get(question, "the prediction")


class Server:
    """Fake OpenAI-compatible judge endpoint with hooks for mid-run mutations."""

    def __init__(self) -> None:
        self.requests = 0
        self.usage: dict[str, Any] | None = {"prompt_tokens": 40, "completion_tokens": 10}
        self.quota_after: int | None = None
        self.fail_on: set[int] = set()
        self.model_name: str | None = "judge-1"
        self.on_request: Any = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        if self.on_request is not None:
            self.on_request(self.requests)
        if self.quota_after is not None and self.requests > self.quota_after:
            return httpx.Response(429, json={"error": {"code": "insufficient_quota"}})
        if self.requests in self.fail_on:
            return httpx.Response(500, json={"error": {"message": "boom"}})
        body: dict[str, Any] = {
            "choices": [{"message": {"content": '{"correct": true}'}, "finish_reason": "stop"}],
        }
        if self.model_name is not None:
            body["model"] = self.model_name
        if self.usage is not None:
            body["usage"] = self.usage
        return httpx.Response(200, json=body)


def item(n: int) -> BenchItem:
    return BenchItem(
        item_id=f"q{n}",
        inputs=(BenchInput(text=f"fact {n}", at=datetime(2025, 1, 1, tzinfo=UTC)),),
        question=f"question {n}",
        gold_answer=f"gold {n}",
        query_type=QueryType.FACTUAL,
    )


@pytest.fixture
def env_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Server:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TEST_JUDGE_API_KEY", DUMMY_CRED)
    fake = Server()
    monkeypatch.setitem(
        harness.BENCHMARKS, "locomo", lambda path, limit: iter([item(n) for n in range(4)][:limit])
    )
    monkeypatch.setattr(harness, "create_system", lambda settings: System())
    monkeypatch.setattr(
        harness,
        "create_judge",
        lambda settings: LLMJudge(
            OpenAICompatibleClient(
                settings.models.judge,
                transport=httpx.MockTransport(fake),
            )
        ),
    )
    return fake


def write_cfg(limit: int | None = 1_000_000, text: str = REMOTE) -> None:
    if limit is not None:
        text += f"[eval]\njudge_token_limit = {limit}\n"
    Path("cfg.toml").write_text(text)


def run_eval(out: str = "out", *extra: str) -> int:
    return main(["eval", "locomo", "--config", "cfg.toml", "--out", out, *extra])


def run_judge(*argv: str) -> int:
    return main(["eval-judge", "--config", "cfg.toml", *argv])


def result_lines(out: str = "out") -> list[dict[str, Any]]:
    text = (Path(out) / "results" / "locomo.jsonl").read_text()
    return [json.loads(line) for line in text.splitlines()]


def read_manifest(out: str = "out") -> dict[str, Any]:
    return json.loads((Path(out) / "manifest.json").read_text())


def read_ledger() -> list[dict[str, Any]]:
    return [json.loads(line) for line in LEDGER.read_text().splitlines()]


def test_eval_judge_without_rejudge_and_without_limit_refuses_remote(env_setup, capsys):
    write_cfg(limit=None)
    assert run_eval("out", "--no-judge") == 0
    before_manifest = read_manifest()
    before_lines = result_lines()

    assert run_judge("out") == 1

    assert env_setup.requests == 0
    assert read_manifest() == before_manifest
    assert result_lines() == before_lines
    assert "eval.judge_token_limit" in capsys.readouterr().err


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_loopback_judge_needs_no_limit_in_eval_and_eval_judge(env_setup, host):
    text = BASE + f'[models.judge]\nbase_url = "http://{host}:8080/v1"\n'
    write_cfg(limit=None, text=text)

    assert run_eval("out", "--no-judge") == 0
    assert run_judge("out") == 0

    assert env_setup.requests == 4
    assert not LEDGER.exists()
    assert [line["verdict"] for line in result_lines()] == ["correct"] * 4


def test_non_loopback_ip_requires_limit(env_setup, capsys):
    text = BASE + '[models.judge]\nbase_url = "https://192.0.2.1/v1"\n'
    write_cfg(limit=None, text=text)

    assert run_eval() == 1

    assert env_setup.requests == 0
    assert "eval.judge_token_limit" in capsys.readouterr().err


@pytest.mark.parametrize("bad_limit", [0, -1, -100])
def test_non_positive_judge_token_limit_is_rejected(tmp_path: Path, bad_limit: int):
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(f"[eval]\njudge_token_limit = {bad_limit}\n")

    with pytest.raises((ConfigError, ValidationError)):
        load_settings(cfg, env={})


def test_api_key_and_content_never_enter_ledger_and_time_is_iso_utc(env_setup):
    text = REMOTE + 'api_key_env = "TEST_JUDGE_API_KEY"\n'
    write_cfg(limit=1000, text=text)

    assert run_eval("a", "--limit", "2") == 0
    assert run_eval("b", "--no-judge") == 0
    assert run_judge("b") == 0

    entries = read_ledger()
    assert len(entries) == 6
    for entry in entries:
        assert set(entry) == {"time", "run", "item", "model", "tokens"}
        parsed = datetime.fromisoformat(entry["time"])
        assert parsed.tzinfo is not None
        assert parsed.utcoffset() == UTC.utcoffset(parsed)
    assert [e["run"] for e in entries[:2]] == ["a", "a"]
    assert [e["run"] for e in entries[2:]] == ["b", "b", "b", "b"]
    raw = LEDGER.read_text()
    for secret in (DUMMY_CRED, "question 0", "gold 0", "the prediction"):
        assert secret not in raw


def test_ledger_is_checked_before_every_call_when_updated_mid_run(env_setup, capsys):
    write_cfg(limit=100)

    def bump_ledger(req_num: int) -> None:
        if req_num == 1:
            # Simulate another process consuming 50 tokens while call 1 is in flight.
            with LEDGER.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"time": "t", "run": "other", "tokens": 50}) + "\n")

    env_setup.on_request = bump_ledger

    assert run_eval() == 1

    # Call 1 recorded 50 + external 50 == limit 100 -> call 2 must not start.
    assert env_setup.requests == 1
    assert [line["verdict"] for line in result_lines()] == ["correct", None, None, None]
    assert read_manifest()["status"] == "incomplete"
    assert "judge_token_limit" in capsys.readouterr().err


def test_empty_prediction_makes_no_request_and_no_ledger_entry(env_setup, monkeypatch):
    monkeypatch.setattr(
        harness,
        "create_system",
        lambda settings: System(predictions={"question 0": "   "}),
    )
    write_cfg(limit=1000)

    assert run_eval("out", "--limit", "2") == 0

    assert env_setup.requests == 1
    assert [line["verdict"] for line in result_lines()] == ["incorrect", "correct"]
    assert len(read_ledger()) == 1
    assert read_ledger()[0]["item"] == "q1"


def test_eval_starting_at_limit_makes_no_request_and_saves_answers(env_setup, capsys):
    write_cfg(limit=50)
    LEDGER.parent.mkdir(parents=True)
    LEDGER.write_text(json.dumps({"time": "t", "run": "old", "tokens": 50}) + "\n")

    assert run_eval() == 1

    assert env_setup.requests == 0
    assert [line["prediction"] for line in result_lines()] == ["the prediction"] * 4
    assert [line["verdict"] for line in result_lines()] == [None] * 4
    assert read_manifest()["status"] == "incomplete"
    assert "eval-judge out" in capsys.readouterr().err


def test_server_missing_model_falls_back_to_configured_model_id(env_setup):
    text = REMOTE + 'model = "configured-judge"\n'
    write_cfg(limit=1000, text=text)
    env_setup.model_name = None

    assert run_eval("out", "--limit", "1") == 0

    assert read_ledger()[0]["model"] == "configured-judge"


def test_zero_reported_usage_is_charged_estimate(env_setup):
    write_cfg(limit=1000)
    env_setup.usage = {"prompt_tokens": 0, "completion_tokens": 0}

    assert run_eval("out", "--limit", "1") == 0

    prompt = judge_prompt("question 0", "gold 0", "the prediction")
    assert read_ledger()[0]["tokens"] == math.ceil(len(prompt) / 3) + 100


def test_judge_without_usage_method_is_charged_estimate(tmp_path: Path):
    class BareJudge:
        model_id = "bare"

        def judge(self, question: str, gold_answer: str, prediction: str) -> Verdict:
            return Verdict.CORRECT

    ledger_path = tmp_path / "judge-ledger.jsonl"
    budget = judging.Budget(limit=10_000, max_tokens=77, ledger=ledger_path)
    line = {
        "item_id": "x1",
        "question": "q?",
        "gold_answer": "a",
        "prediction": "p",
    }

    judging.judge_lines(BareJudge(), [line], budget=budget, run="r1")

    entry = json.loads(ledger_path.read_text().strip())
    prompt = judge_prompt("q?", "a", "p")
    assert entry["tokens"] == math.ceil(len(prompt) / 3) + 77
    assert entry["model"] == "bare"


def test_eval_judge_without_usage_and_on_server_error_charges_estimate(env_setup):
    write_cfg(limit=10_000)
    assert run_eval("out", "--no-judge", "--limit", "2") == 0
    env_setup.usage = None
    env_setup.fail_on = {2}

    assert run_judge("out") == 0

    entries = read_ledger()
    assert len(entries) == 2
    p0 = judge_prompt("question 0", "gold 0", "the prediction")
    p1 = judge_prompt("question 1", "gold 1", "the prediction")
    assert entries[0]["tokens"] == math.ceil(len(p0) / 3) + 100
    assert entries[1]["tokens"] == math.ceil(len(p1) / 3) + 100
    assert result_lines()[0]["verdict"] == "correct"
    assert result_lines()[1]["verdict"] is None
    assert result_lines()[1]["judge_error"] is not None


def test_eval_judge_quota_error_stops_and_preserves_answers_and_status(env_setup, capsys):
    write_cfg(limit=10_000)
    assert run_eval("out", "--no-judge") == 0
    env_setup.quota_after = 1

    assert run_judge("out") == 1

    assert env_setup.requests == 2
    lines = result_lines()
    assert [line["verdict"] for line in lines] == ["correct", None, None, None]
    assert [line["prediction"] for line in lines] == ["the prediction"] * 4
    assert lines[1]["judge_error"] is None
    assert read_manifest()["status"] == "incomplete"
    summary = json.loads((Path("out") / "summary.json").read_text())
    assert summary["judge_judged"] == 1
    assert summary["unjudged"] == 3
    captured = capsys.readouterr()
    assert "quota" in captured.err
    assert "eval-judge" in captured.err


def test_partial_eval_judge_sample_keeps_incomplete_until_all_graded(env_setup):
    write_cfg(limit=50)
    assert run_eval("out") == 1
    assert read_manifest()["status"] == "incomplete"

    write_cfg(limit=1000)
    assert run_judge("out", "--sample", "1") == 0
    assert read_manifest()["status"] == "incomplete"

    assert run_judge("out") == 0
    assert read_manifest()["status"] == "complete"
    assert "status_before_judging_stopped" not in read_manifest()


def test_eval_judge_preserves_prior_incomplete_status(env_setup):
    write_cfg(limit=50)
    assert run_eval("out", "--no-judge") == 0
    manifest_path = Path("out") / "manifest.json"
    data = read_manifest()
    data["status"] = "incomplete"
    manifest_path.write_text(json.dumps(data))

    assert run_judge("out") == 1
    assert read_manifest()["status"] == "incomplete"

    write_cfg(limit=1000)
    assert run_judge("out") == 0
    assert read_manifest()["status"] == "incomplete"
    assert "status_before_judging_stopped" not in read_manifest()


@pytest.mark.parametrize(
    "content",
    [
        b'{"tokens": true}\n',
        b'{"tokens": 1.5}\n',
        b'{"tokens": null}\n',
        b'{"tokens": 10}\n{"tokens": 5',
        b'{"tokens": 10}\nsecret-content-must-not-appear\n',
    ],
)
def test_eval_judge_stops_on_damaged_ledger_without_leaking_contents(env_setup, capsys, content):
    write_cfg(limit=1000)
    assert run_eval("out", "--no-judge") == 0
    before = read_manifest()
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_bytes(content)

    assert run_judge("out") == 1

    assert env_setup.requests == 0
    assert LEDGER.read_bytes() == content
    assert read_manifest() == before
    err = capsys.readouterr().err
    assert "judge ledger" in err
    assert "secret-content-must-not-appear" not in err


def test_directory_at_ledger_path_stops_eval_and_eval_judge(env_setup, capsys):
    write_cfg(limit=1000)
    assert run_eval("out", "--no-judge") == 0
    LEDGER.mkdir(parents=True)

    assert run_eval("other") == 1
    assert env_setup.requests == 0
    assert not Path("other").exists()
    assert "judge ledger" in capsys.readouterr().err

    assert run_judge("out") == 1
    assert env_setup.requests == 0
    assert "judge ledger" in capsys.readouterr().err


@pytest.mark.parametrize("target", ["elsewhere", "missing"])
def test_eval_judge_refuses_symlinked_ledger(env_setup, target):
    write_cfg(limit=1000)
    assert run_eval("out", "--no-judge") == 0
    Path("elsewhere").write_text("")
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.symlink_to(Path(target).resolve())

    assert run_judge("out") == 1

    assert env_setup.requests == 0
    assert Path("elsewhere").read_text() == ""


def test_unwritable_ledger_stops_before_any_request(env_setup, capsys):
    if os.geteuid() == 0:
        pytest.skip("root can write to chmod 0444 files")
    write_cfg(limit=1000)
    LEDGER.parent.mkdir(parents=True)
    LEDGER.write_text("")
    LEDGER.chmod(0o444)
    try:
        assert run_eval() == 1
    finally:
        LEDGER.chmod(0o644)

    assert env_setup.requests == 0
    assert not Path("out").exists()
    assert "judge ledger" in capsys.readouterr().err


def test_damaged_ledger_corrupted_mid_run_stops_next_call(env_setup, capsys):
    write_cfg(limit=1000)

    def corrupt_ledger(req_num: int) -> None:
        if req_num == 1:
            LEDGER.parent.mkdir(parents=True, exist_ok=True)
            with LEDGER.open("a", encoding="utf-8") as handle:
                handle.write("corrupted\n")

    env_setup.on_request = corrupt_ledger

    assert run_eval() == 1

    assert env_setup.requests == 1
    assert [line["verdict"] for line in result_lines()] == ["correct", None, None, None]
    assert read_manifest()["status"] == "incomplete"
    assert "judge ledger" in capsys.readouterr().err


def test_damaged_ledger_does_not_block_loopback_judge(env_setup):
    write_cfg(limit=None, text=BASE)
    LEDGER.parent.mkdir(parents=True)
    LEDGER.write_bytes(b"corrupted ledger\n")

    assert run_eval() == 0

    assert env_setup.requests == 4
    assert [line["verdict"] for line in result_lines()] == ["correct"] * 4


def test_changing_only_limit_changes_config_hash_but_not_answer_config_hash(env_setup, monkeypatch):
    write_cfg(limit=None)
    s_none = load_settings("cfg.toml", env={})
    write_cfg(limit=100)
    s_100 = load_settings("cfg.toml", env={})
    write_cfg(limit=5000)
    s_5000 = load_settings("cfg.toml", env={})

    assert s_none.answer_config_hash() == s_100.answer_config_hash() == s_5000.answer_config_hash()
    assert len({s_none.config_hash(), s_100.config_hash(), s_5000.config_hash()}) == 3

    class FlakySystem(System):
        def __init__(self, fail: set[str]) -> None:
            super().__init__()
            self._fail = fail

        def answer(self, question: str, as_of: Any = None) -> str:
            if question in self._fail:
                raise RuntimeError("transient answer failure")
            return "the prediction"

    monkeypatch.setattr(
        harness, "create_system", lambda settings: FlakySystem({"question 2", "question 3"})
    )
    assert run_eval("out") == 0
    assert [line["error"] is None for line in result_lines()] == [True, True, False, False]

    monkeypatch.setattr(harness, "create_system", lambda settings: FlakySystem(set()))
    write_cfg(limit=10000)
    assert run_eval("out", "--resume") == 0
    assert read_manifest()["status"] == "complete"
    assert [line["verdict"] for line in result_lines()] == ["correct"] * 4
