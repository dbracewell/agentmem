"""S-013 tester: verify output contents, zero item errors, and repo cleanliness on real data."""

import json
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.eval import harness
from agentmem.eval.types import Verdict
from agentmem.llm.fake import ScriptedLLM

pytestmark = pytest.mark.realdata

ROOT = Path(__file__).resolve().parents[3]

CASES = [
    ("longmemeval", "longmemeval/longmemeval_oracle.json"),
    ("locomo", "locomo/locomo10.json"),
    ("graphrag-bench", "graphrag_bench"),
]


class _AnyReply(ScriptedLLM):
    def complete(self, prompt: str, *, max_tokens: int | None = None) -> str:
        self.queue("scripted answer")
        return super().complete(prompt, max_tokens=max_tokens)


class _Judge:
    model_id = "scripted-judge"

    def judge(self, question: str, gold_answer: str, prediction: str) -> Verdict:
        return Verdict.INCORRECT


def _git_status() -> str:
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


@pytest.mark.parametrize(("benchmark", "relative"), CASES)
def test_eval_real_outputs_clean_and_repo_untouched(
    benchmark: str,
    relative: str,
    real_data: Callable[[str], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if benchmark == "graphrag-bench":
        corpus = real_data("graphrag_bench/Corpus/medical.json")
        real_data("graphrag_bench/Questions/medical_questions.json")
        data = corpus.parents[1]
    else:
        data = real_data(relative)
    monkeypatch.setattr(harness, "OpenAICompatibleClient", lambda settings: _AnyReply())
    monkeypatch.setattr(harness, "create_judge", lambda settings: _Judge())
    config = tmp_path / "cfg.toml"
    config.write_text('[embedding]\nprovider = "hashing"\ndim = 64\n', encoding="utf-8")
    out = tmp_path / "out"
    before = _git_status()

    code = main(
        [
            "eval",
            benchmark,
            "--config",
            str(config),
            "--data",
            str(data),
            "--limit",
            "2",
            "--out",
            str(out),
            # All of LongMemEval is held out; the two LoCoMo questions are development data.
            *(["--held-out"] if benchmark == "longmemeval" else []),
        ]
    )

    assert code == 0
    assert _git_status() == before

    results_path = out / "results" / f"{benchmark}.jsonl"
    assert results_path.is_file()
    rows = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert row["error"] is None
        assert row["prediction"] == "scripted answer"
        assert row["verdict"] == str(Verdict.INCORRECT)

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["benchmark"] == benchmark
    assert summary["system"] == "vector_rag"
    assert summary["items"] == 2
    assert summary["answered"] == 2
    assert summary["errors"] == 0
    assert (out / "manifest.json").is_file()
