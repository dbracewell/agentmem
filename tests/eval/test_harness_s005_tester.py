import json
from datetime import UTC, datetime

from agentmem.config import Settings, model_endpoints
from agentmem.eval import harness
from agentmem.eval.types import BenchInput, BenchItem, Verdict
from agentmem.models import QueryType


def _item() -> BenchItem:
    return BenchItem(
        item_id="q1",
        inputs=(BenchInput(text="fact 1", at=datetime(2025, 1, 1, tzinfo=UTC)),),
        question="what is fact 1?",
        gold_answer="fact 1",
        query_type=QueryType.FACTUAL,
    )


class _FakeSystem:
    def reset(self) -> None:
        pass

    def ingest(self, items) -> None:
        pass

    def answer(self, question, as_of=None) -> str:
        return "fact 1"


class _FakeJudge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction) -> Verdict:
        return Verdict.CORRECT


def test_manifest_includes_frontier_endpoints_and_excludes_all_secrets(tmp_path) -> None:
    settings = Settings.model_validate(
        {
            "models": {
                "extraction": {
                    "base_url": "http://localhost:9000/secret-path?k=EXTQUERY",
                    "model": "small-m",
                    "api_key": "sk-EXTSECRET",
                    "extra_body": {"think": "EXTBODY"},
                },
                "frontier": {
                    "base_url": "https://frontier.example/f-path?k=FRQUERY",
                    "model": "big-m",
                    "api_key": "sk-FRSECRET",
                    "extra_body": {"mode": "FRBODY"},
                    "timeout_seconds": 180.0,
                    "max_tokens": 4096,
                },
            }
        }
    )
    out = tmp_path / "out"
    harness.run_benchmark("fake", [_item()], _FakeSystem(), _FakeJudge(), settings, out)
    text = (out / "manifest.json").read_text()
    manifest = json.loads(text)
    assert manifest["model_endpoints"] == model_endpoints(settings)
    assert list(manifest["model_endpoints"]) == [
        "extraction",
        "gardener",
        "synthesis",
        "judge",
        "frontier",
    ]
    for secret in (
        "EXTSECRET",
        "EXTBODY",
        "EXTQUERY",
        "secret-path",
        "FRSECRET",
        "FRBODY",
        "FRQUERY",
        "f-path",
        "http://",
        "https://",
    ):
        assert secret not in text
