"""Extra verification tests for Story S-037 (--no-judge and eval-judge)."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from agentmem.cli import main
from agentmem.config import ModelSettings, Settings
from agentmem.eval import harness, judging
from agentmem.eval.judge import PROMPT_SHA256, LLMJudge
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.llm.base import LLMError
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.llm.usage import Usage
from agentmem.models import QueryType


class System:
    def __init__(self, fail_on: set[str] | None = None, reply: str = "gold") -> None:
        self.fail_on = fail_on or set()
        self.reply = reply

    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        pass

    def answer(self, question, as_of=None) -> str:
        if question in self.fail_on:
            raise RuntimeError("answer boom")
        return self.reply


class FakeJudge:
    model_id = "fake-judge"

    def __init__(
        self,
        *,
        verdict: Verdict = Verdict.CORRECT,
        fail: set[str] | None = None,
        track_usage: bool = False,
        server_model: str = "server-judge",
        without_usage: bool = False,
    ) -> None:
        self.verdict = verdict
        self.fail = fail or set()
        self.asked: list[str] = []
        self.created = 0
        self.closed = 0
        self._track_usage = track_usage
        self._server_model = server_model
        self._without_usage = without_usage
        self._usage = Usage()

    def judge(self, question, gold_answer, prediction) -> Verdict:
        self.asked.append(question)
        if question in self.fail:
            if self._track_usage:
                self._usage += Usage(calls=1, failed_calls=1)
            raise LLMError("judge\nSECRET\x00 " + "x" * 400)
        if self._track_usage:
            if self._without_usage:
                self._usage += Usage(
                    calls=1,
                    calls_without_usage=1,
                    model_replies={self._server_model: 1},
                )
            else:
                self._usage += Usage(
                    calls=1,
                    prompt_tokens=40,
                    completion_tokens=10,
                    model_replies={self._server_model: 1},
                )
        return self.verdict

    def usage(self) -> Usage | None:
        if not self._track_usage:
            return None
        return self._usage

    def close(self) -> None:
        self.closed += 1


class NoUsageJudge:
    model_id = "no-usage-judge"

    def __init__(self) -> None:
        self.asked: list[str] = []

    def judge(self, question, gold_answer, prediction) -> Verdict:
        self.asked.append(question)
        return Verdict.INCORRECT


def make_item(n: int) -> BenchItem:
    return BenchItem(
        item_id=f"q{n}",
        inputs=(BenchInput(text=f"secret-fact-{n}", at=datetime(2025, 1, 1, tzinfo=UTC)),),
        question=f"question {n}",
        gold_answer="gold",
        query_type=QueryType.FACTUAL,
        group=f"grp-{n}",
        category="cat-secret",
        as_of=datetime(2025, 6, 1, tzinfo=UTC),
        tests_update=True,
    )


def lines(out: str | Path) -> list[dict]:
    text = (Path(out) / "results" / "locomo.jsonl").read_text()
    return [json.loads(line) for line in text.split("\n")[:-1]]


def read_json(out: str | Path, name: str) -> dict:
    return json.loads((Path(out) / name).read_text())


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("cfg.toml").write_text('[embedding]\nprovider = "hashing"\n')
    monkeypatch.setitem(
        harness.BENCHMARKS,
        "locomo",
        lambda path, limit: iter([make_item(n) for n in range(4)][:limit]),
    )
    monkeypatch.setattr(harness, "create_system", lambda settings: System())
    return tmp_path


def test_judge_identity_tracks_request_fields_and_ignores_api_key_and_timeout():
    base = Settings()
    base_id = judging.judge_identity(base)
    assert base_id["prompt_sha256"] == PROMPT_SHA256
    assert base_id["extra_body_sha256"] == hashlib.sha256(b"{}").hexdigest()

    # Non-request fields do not alter judge identity.
    same = Settings.model_validate(
        {
            "models": {
                "judge": {
                    "api_key": "sk-do-not-leak",
                    "timeout_seconds": 120.0,
                    "rate_limit_retries": 0,
                }
            }
        }
    )
    assert judging.judge_identity(same) == base_id
    assert "sk-do-not-leak" not in json.dumps(judging.judge_identity(same))

    # Every request-shaping field alters judge identity.
    mutations = [
        {"base_url": "http://localhost:9999/v1"},
        {"model": "another-model"},
        {"max_tokens": 2048},
        {"max_tokens_field": "max_completion_tokens"},
        {"temperature": 0.5},
        {"send_temperature": False},
        {"structured_output": "json_schema"},
        {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
    ]
    for patch in mutations:
        other = Settings.model_validate({"models": {"judge": patch}})
        assert judging.judge_identity(other) != base_id, patch


def test_extra_body_change_refuses_without_rejudge(env, monkeypatch, capsys):
    Path("extra.toml").write_text(
        '[embedding]\nprovider = "hashing"\n[models.judge.extra_body]\nthinking = false\n'
    )
    judge = FakeJudge()
    monkeypatch.setattr(harness, "create_judge", lambda settings: judge)

    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "out"]) == 0
    assert main(["eval-judge", "--config", "extra.toml", "out"]) == 2
    assert "--rejudge" in capsys.readouterr().err


def test_missing_judge_identity_in_manifest_with_verdicts_is_refused(env, monkeypatch, capsys):
    judge = FakeJudge()
    monkeypatch.setattr(harness, "create_judge", lambda settings: judge)

    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "out"]) == 0
    manifest_path = Path("out/manifest.json")
    manifest = json.loads(manifest_path.read_text())
    del manifest["judge"]
    manifest_path.write_text(json.dumps(manifest))

    assert main(["eval-judge", "--config", "cfg.toml", "out"]) == 2
    assert "--rejudge" in capsys.readouterr().err


def test_mixed_runs_refuse_all_if_any_has_another_judge(env, monkeypatch, capsys):
    Path("other.toml").write_text(
        '[embedding]\nprovider = "hashing"\n[models.judge]\nmodel = "other"\n'
    )
    created = 0

    def make_judge(settings):
        nonlocal created
        created += 1
        return FakeJudge()

    monkeypatch.setattr(harness, "create_judge", make_judge)
    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "clean", "--no-judge"]) == 0
    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "judged"]) == 0
    created = 0

    assert main(["eval-judge", "--config", "other.toml", "clean", "judged"]) == 2
    assert created == 0
    assert all(line["verdict"] is None for line in lines("clean"))
    assert "judged" in capsys.readouterr().err


def test_rejudge_keeps_old_verdicts_if_create_judge_fails(env, monkeypatch):
    monkeypatch.setattr(harness, "create_judge", lambda settings: FakeJudge())
    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "out"]) == 0

    def boom(settings):
        raise LLMError("no api key")

    monkeypatch.setattr(harness, "create_judge", boom)
    assert main(["eval-judge", "--config", "cfg.toml", "--rejudge", "out"]) == 1
    assert [line["verdict"] for line in lines("out")] == ["correct"] * 4


def test_eval_judge_skips_errored_and_unparseable_and_rebuilds_summaries(env, monkeypatch, capsys):
    monkeypatch.setattr(harness, "create_system", lambda settings: System(fail_on={"question 2"}))
    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "a", "--no-judge"]) == 0
    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "b", "--no-judge"]) == 0

    # Mark q0 in run "a" as unparseable (already has a verdict).
    a_lines = lines("a")
    a_lines[0]["verdict"] = "unparseable"
    a_lines[0]["judge_model"] = "fake-judge"
    (Path("a/results/locomo.jsonl")).write_text(
        "".join(json.dumps(line) + "\n" for line in a_lines)
    )
    manifest = read_json("a", "manifest.json")
    manifest["judge"] = judging.judge_identity(Settings())
    Path("a/manifest.json").write_text(json.dumps(manifest))

    judge = FakeJudge(track_usage=True)
    monkeypatch.setattr(harness, "create_judge", lambda settings: judge)

    assert main(["eval-judge", "--config", "cfg.toml", "a", "b"]) == 0
    assert judge.closed == 1
    # run a: q0 unparseable (skipped), q1 judged, q2 error (skipped), q3 judged
    # run b: q0, q1, q3 judged (q2 error skipped)
    assert len(judge.asked) == 5
    assert "question 2" not in judge.asked
    assert lines("a")[0]["verdict"] == "unparseable"
    assert lines("a")[2]["verdict"] is None
    assert read_json("a", "summary.json")["judge_unparseable"] == 1
    assert read_json("a", "summary.json")["judge_judged"] == 2
    assert read_json("a", "summary.json")["unjudged"] == 0
    assert read_json("b", "summary.json")["judge_judged"] == 3
    assert read_json("b", "summary.json")["errors"] == 1
    assert read_json("b", "summary.json")["unjudged"] == 0
    out = capsys.readouterr().out
    assert "graded 5 answer(s), judge_errors 0" in out
    assert "tokens used: 250 (prompt 200, completion 50); average per answer 50.0" in out

    # Running again grades nothing and prints 0 tokens.
    judge.asked.clear()
    assert main(["eval-judge", "--config", "cfg.toml", "a", "b"]) == 0
    assert judge.asked == []
    out = capsys.readouterr().out
    assert "graded 0 answer(s), judge_errors 0" in out
    assert "tokens used: 0" in out

    # --rejudge drops unparseable too and re-grades all 6 answered items.
    assert main(["eval-judge", "--config", "cfg.toml", "--rejudge", "a", "b"]) == 0
    assert len(judge.asked) == 6
    assert lines("a")[0]["verdict"] == "correct"
    assert read_json("a", "summary.json")["judge_unparseable"] == 0
    assert read_json("a", "summary.json")["judge_judged"] == 3


def test_eval_judge_failure_keeps_answer_metrics_and_cleans_error(env, monkeypatch, capsys):
    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "out", "--no-judge"]) == 0
    before = lines("out")[1]
    judge = FakeJudge(fail={"question 1"}, track_usage=True)
    monkeypatch.setattr(harness, "create_judge", lambda settings: judge)

    assert main(["eval-judge", "--config", "cfg.toml", "out"]) == 0
    after = lines("out")[1]
    assert after["verdict"] is None
    assert after["error"] is None
    assert after["judge_error"].startswith("LLMError: judge")
    assert "\n" not in after["judge_error"]
    assert "\x00" not in after["judge_error"]
    assert len(after["judge_error"]) <= 300
    for key in ("prediction", "token_f1", "exact_match", "latency_seconds"):
        assert after[key] == before[key]
    summary = read_json("out", "summary.json")
    assert summary["errors"] == 0
    assert summary["judge_errors"] == 1
    assert summary["judge_judged"] == 3
    assert summary["judge_accuracy"] == 1.0
    out = capsys.readouterr().out
    assert "graded 3 answer(s), judge_errors 1" in out


def test_eval_default_records_judge_model_and_usage(env, monkeypatch):
    judge = FakeJudge(track_usage=True, server_model="gpt-judge-pinned")
    monkeypatch.setattr(harness, "create_judge", lambda settings: judge)

    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "out"]) == 0
    for line in lines("out"):
        assert line["judge_model"] == "gpt-judge-pinned"
        assert line["judge_usage"]["prompt_tokens"] == 40
        assert line["judge_usage"]["completion_tokens"] == 10
        assert line["judge_usage"]["calls"] == 1


def test_eval_judge_reports_unknown_tokens_and_missing_usage_warning(env, monkeypatch, capsys):
    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "out", "--no-judge"]) == 0

    monkeypatch.setattr(harness, "create_judge", lambda settings: NoUsageJudge())
    assert main(["eval-judge", "--config", "cfg.toml", "out"]) == 0
    out = capsys.readouterr().out
    assert "tokens used: unknown" in out
    assert all(line["judge_model"] == "no-usage-judge" for line in lines("out"))
    assert all(line["judge_usage"] is None for line in lines("out"))

    monkeypatch.setattr(
        harness,
        "create_judge",
        lambda settings: FakeJudge(track_usage=True, without_usage=True),
    )
    assert main(["eval-judge", "--config", "cfg.toml", "--rejudge", "out"]) == 0
    out = capsys.readouterr().out
    assert "4 call(s) reported no token counts" in out


def test_all_judge_failures_do_not_count_as_wrong_or_errors(env, monkeypatch, capsys):
    judge = FakeJudge(fail={f"question {n}" for n in range(4)})
    monkeypatch.setattr(harness, "create_judge", lambda settings: judge)

    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "out"]) == 0
    summary = read_json("out", "summary.json")
    assert summary["errors"] == 0
    assert summary["judge_errors"] == 4
    assert summary["judge_judged"] == 0
    assert summary["judge_accuracy"] is None
    assert "judge_errors 4" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["missing-dir", "is-file", "invalid-manifest", "bad-verdict"])
def test_unreadable_runs_exit_1_naming_path(env, capsys, kind):
    if kind == "missing-dir":
        target = "does-not-exist"
    elif kind == "is-file":
        Path("not-a-dir").write_text("hi")
        target = "not-a-dir"
    else:
        assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "bad", "--no-judge"]) == 0
        target = "bad"
        if kind == "invalid-manifest":
            Path("bad/manifest.json").write_text("[]")
        elif kind == "bad-verdict":
            rows = lines("bad")
            rows[0]["verdict"] = "maybe"
            Path("bad/results/locomo.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )

    assert main(["eval-judge", "--config", "cfg.toml", target]) == 1
    assert target in capsys.readouterr().err


def test_request_body_excludes_metadata_with_multiline_values(env, monkeypatch):
    bodies: list[dict] = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "model": "judge-pinned",
                "choices": [{"message": {"content": '{"correct": false}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            },
        )

    multiline = BenchItem(
        item_id="secret-id-42",
        inputs=(BenchInput(text="secret-source-chunk", at=datetime(2025, 1, 1, tzinfo=UTC)),),
        question="line1\nline2?",
        gold_answer="ref\nanswer",
        query_type=QueryType.FACTUAL,
        group="secret-group",
        category="secret-category",
        as_of=datetime(2025, 6, 1, tzinfo=UTC),
        tests_update=True,
    )
    monkeypatch.setitem(harness.BENCHMARKS, "locomo", lambda path, limit: iter([multiline]))
    monkeypatch.setattr(harness, "create_system", lambda settings: System(reply="sys\nanswer"))
    monkeypatch.setattr(
        harness,
        "create_judge",
        lambda settings: LLMJudge(
            OpenAICompatibleClient(ModelSettings(), transport=httpx.MockTransport(reply))
        ),
    )

    assert main(["eval", "locomo", "--config", "cfg.toml", "--out", "out", "--no-judge"]) == 0
    assert main(["eval-judge", "--config", "cfg.toml", "out"]) == 0

    assert len(bodies) == 1
    (message,) = bodies[0]["messages"]
    data_line = next(t for t in message["content"].split("\n") if t.startswith('{"question"'))
    data = json.loads(data_line)
    assert data == {
        "question": "line1\nline2?",
        "reference_answer": "ref\nanswer",
        "answer": "sys\nanswer",
    }
    raw = json.dumps(bodies[0])
    for forbidden in ("secret-id-42", "secret-source-chunk", "secret-group", "secret-category"):
        assert forbidden not in raw
