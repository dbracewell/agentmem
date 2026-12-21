"""S-011 tester: verify unknown question_type errors name the offending value."""

import json
import shutil
from pathlib import Path

import pytest

from agentmem.eval.datasets import graphrag_bench
from agentmem.eval.datasets.errors import DatasetError

FIXTURE = Path(__file__).parents[2] / "tests" / "fixtures" / "eval_corpus" / "graphrag_bench"


def test_unknown_question_type_error_names_the_value(tmp_path: Path) -> None:
    directory = shutil.copytree(FIXTURE, tmp_path / "data")
    path = directory / "Questions" / "novel_questions.json"
    entries = json.loads(path.read_text(encoding="utf-8"))
    entries[0]["question_type"] = "Timeline Riddle"
    path.write_text(json.dumps(entries), encoding="utf-8")

    with pytest.raises(DatasetError, match="Timeline Riddle") as caught:
        list(graphrag_bench.load(directory))

    assert caught.value.path == path
    assert caught.value.entry == entries[0]["id"]
    assert "unknown question_type" in caught.value.reason
