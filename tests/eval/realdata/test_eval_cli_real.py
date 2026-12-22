"""`agentmem eval <bench>` end to end on the real local files, offline.

Models are scripted and embeddings are hashed. Skips when the real files are absent. Output goes
to ``tmp_path`` only, so nothing from the datasets is written into the repo.
"""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.eval import harness
from agentmem.eval.types import Verdict
from agentmem.llm.fake import ScriptedLLM

pytestmark = pytest.mark.realdata

CASES = [
    ("longmemeval", "longmemeval/longmemeval_oracle.json"),
    ("locomo", "locomo/locomo10.json"),
    ("graphrag-bench", "graphrag_bench"),
]


class _AnyReply(ScriptedLLM):
    """A scripted model that never runs out of replies."""

    def complete(self, prompt: str, *, max_tokens: int | None = None) -> str:
        self.queue("scripted answer")
        return super().complete(prompt, max_tokens=max_tokens)


class _Judge:
    model_id = "scripted-judge"

    def judge(self, question: str, gold_answer: str, prediction: str) -> Verdict:
        return Verdict.INCORRECT


@pytest.mark.parametrize(("benchmark", "relative"), CASES)
def test_eval_runs_on_real_data(
    benchmark: str,
    relative: str,
    real_data: Callable[[str], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if benchmark == "graphrag-bench":
        real_data("graphrag_bench/Corpus/medical.json")
        real_data("graphrag_bench/Questions/medical_questions.json")
        data = real_data("graphrag_bench/Corpus/medical.json").parents[1]
    else:
        data = real_data(relative)
    monkeypatch.setattr(harness, "OpenAICompatibleClient", lambda settings: _AnyReply())
    monkeypatch.setattr(harness, "create_judge", lambda settings: _Judge())
    config = tmp_path / "cfg.toml"
    config.write_text('[embedding]\nprovider = "hashing"\ndim = 64\n')
    out = tmp_path / "out"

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
    results = list((out / "results").glob("*.jsonl"))
    assert results
    rows = [json.loads(line) for path in results for line in path.read_text().splitlines()]
    assert len(rows) == 2
    summary = json.loads((out / "summary.json").read_text())
    assert summary["items"] == 2
