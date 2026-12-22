"""Golden offline check of the source fallback on the drift corpus (``port-current``).

Extraction finds no claim in ``repo/serve.py`` (a scripted model that extracts nothing), so the
answer must come from a source passage: the newest version (9200), never the older one (8710).
"""

import json
from pathlib import Path

from agentmem.config import Settings
from agentmem.eval import harness
from agentmem.eval.baselines.agentmem_adapter import NO_ANSWER, AgentMemSystem
from agentmem.eval.datasets import drift
from agentmem.eval.types import Verdict
from agentmem.llm.routing import ModelRouter, TaskClass

CORPUS = Path(__file__).parent.parent.parent / "eval" / "corpora" / "drift"


class NothingExtractedLLM:
    """Extracts no claim; answers from the first passage that holds ``9200`` if one is shown."""

    model_id = "scripted-drift"

    def __init__(self) -> None:
        self.synthesis_prompts: list[str] = []

    def complete(self, prompt, *, max_tokens=None):
        return ""

    def complete_json(self, prompt, schema, *, max_tokens=None):
        if "claim_ids" not in schema.get("properties", {}):
            return {"claims": []}
        self.synthesis_prompts.append(prompt)
        for line in prompt.split("Source passages")[-1].splitlines():
            if line.startswith("[") and "9200" in line:
                chunk_id = json.loads(line)[0]
                return {
                    "answer": "The default port is 9200.",
                    "claim_ids": [],
                    "answerable": True,
                    "passage_ids": [chunk_id],
                }
        return {"answer": "unknown", "claim_ids": [], "answerable": False, "passage_ids": []}

    def close(self) -> None:
        pass


class Judge:
    model_id = "judge"

    def judge(self, question, gold_answer, prediction):
        return Verdict.CORRECT if gold_answer in prediction else Verdict.INCORRECT


def run(tmp_path, hashing_embedder, mode):
    llm = NothingExtractedLLM()
    router = ModelRouter(small={task: llm for task in TaskClass})
    settings = Settings(
        db_path=":memory:", embedding={"provider": "hashing"}, ablation={"source_fallback": mode}
    )
    system = AgentMemSystem(settings, hashing_embedder, router)
    items = [item for item in drift.load(CORPUS) if item.item_id == "port-current"]
    assert len(items) == 1
    try:
        harness.run_benchmark("drift", items, system, Judge(), settings, tmp_path / mode)
    finally:
        system.close()
    out = tmp_path / mode
    (line,) = [
        json.loads(text) for text in (out / "results" / "drift.jsonl").read_text().splitlines()
    ]
    return llm, line, json.loads((out / "summary.json").read_text())


def test_port_current_is_answered_from_the_newest_source_passage(tmp_path, hashing_embedder):
    llm, line, summary = run(tmp_path, hashing_embedder, "auto")
    assert line["error"] is None
    assert "9200" in line["prediction"]
    assert line["verdict"] == Verdict.CORRECT.value
    assert line["source_fallback"] is True
    assert line["cited_paths"] == ["repo/serve.py"]
    assert line["diagnosis"]["stage"] == "extraction"
    assert summary["source_fallback_answers"] == 1
    assert llm.synthesis_prompts
    assert all("8710" not in prompt for prompt in llm.synthesis_prompts)


def test_without_the_fallback_the_answer_is_the_no_answer_reply(tmp_path, hashing_embedder):
    llm, line, summary = run(tmp_path, hashing_embedder, "off")
    assert line["prediction"] == NO_ANSWER
    assert line["source_fallback"] is False
    assert summary["source_fallback_answers"] == 0
    assert llm.synthesis_prompts == []
    flags = json.loads((tmp_path / "off" / "manifest.json").read_text())["flags"]
    assert flags["source_fallback"] == "off"
