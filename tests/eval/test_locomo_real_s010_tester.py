"""S-010 tester: verify realdata skip behavior, gitignore rule, and real-layout edge cases."""

import importlib.util
import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from agentmem.eval.datasets import locomo

ROOT = Path(__file__).resolve().parents[2]
REAL_TEST_PATH = ROOT / "tests" / "eval" / "realdata" / "test_locomo_real.py"


@pytest.fixture
def repo_root(tmp_path: Path) -> Path:
    return tmp_path


def test_real_locomo_test_skips_when_file_absent(real_data: Callable[[str], Path]) -> None:
    spec = importlib.util.spec_from_file_location("test_locomo_real_s010", REAL_TEST_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with pytest.raises(pytest.skip.Exception, match="locomo10.json"):
        module.test_real_locomo_parses_fully(real_data)


def test_eval_data_is_ignored_by_git() -> None:
    result = subprocess.run(
        [
            "git",
            "-c",
            f"core.excludesFile={os.devnull}",
            "check-ignore",
            "--no-index",
            "-q",
            "eval/data",
        ],
        cwd=ROOT,
        check=False,
    )
    assert result.returncode == 0


def test_locomo_adversarial_with_both_answer_fields_and_redownload_key(tmp_path: Path) -> None:
    records = [
        {
            "qa": [
                {
                    "question": "Did Ana buy a cat?",
                    "answer": "No",
                    "adversarial_answer": "A cat",
                    "evidence": ["D1:1"],
                    "category": 5,
                }
            ],
            "conversation": {
                "speaker_a": "Ana",
                "speaker_b": "Ben",
                "session_1_date_time": "9:00 am on 1 May, 2023",
                "session_1": [
                    {
                        "speaker": "Ana",
                        "dia_id": "D1:1",
                        "text": "I have a dog.",
                        "blip_caption": "a dog on grass",
                        "re-download": True,
                    }
                ],
            },
            "observation": {},
            "session_summary": {},
            "event_summary": {},
            "sample_id": "conv-edge",
        }
    ]
    path = tmp_path / "locomo_edge.json"
    path.write_text(json.dumps(records), encoding="utf-8")

    (item,) = list(locomo.load(path))

    assert item.gold_answer == locomo.NO_ANSWER
    assert item.inputs[0].text == "Ana: I have a dog. [shares an image: a dog on grass]"
