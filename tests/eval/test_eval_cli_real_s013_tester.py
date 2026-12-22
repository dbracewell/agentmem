"""S-013 tester: verify realdata marker and clean skip behavior for test_eval_cli_real.py."""

import importlib.util
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REAL_TEST_PATH = ROOT / "tests" / "eval" / "realdata" / "test_eval_cli_real.py"


def _load_real_module():
    spec = importlib.util.spec_from_file_location("test_eval_cli_real_s013", REAL_TEST_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def repo_root(tmp_path: Path) -> Path:
    return tmp_path


def test_eval_cli_real_has_realdata_marker() -> None:
    module = _load_real_module()
    assert module.pytestmark.name == "realdata"


@pytest.mark.parametrize(
    ("benchmark", "relative", "expected_missing"),
    [
        ("longmemeval", "longmemeval/longmemeval_oracle.json", "longmemeval_oracle.json"),
        ("locomo", "locomo/locomo10.json", "locomo10.json"),
        ("graphrag-bench", "graphrag_bench", "medical.json"),
    ],
)
def test_eval_cli_real_skips_when_files_absent(
    benchmark: str,
    relative: str,
    expected_missing: str,
    real_data: Callable[[str], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_real_module()

    with pytest.raises(pytest.skip.Exception, match=expected_missing):
        module.test_eval_runs_on_real_data(benchmark, relative, real_data, tmp_path, monkeypatch)


def test_eval_cli_real_graphrag_skips_when_questions_absent(
    real_data: Callable[[str], Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    corpus = tmp_path / "eval" / "data" / "graphrag_bench" / "Corpus" / "medical.json"
    corpus.parent.mkdir(parents=True)
    corpus.write_text("[]", encoding="utf-8")
    module = _load_real_module()

    with pytest.raises(pytest.skip.Exception, match="medical_questions.json"):
        module.test_eval_runs_on_real_data(
            "graphrag-bench", "graphrag_bench", real_data, tmp_path, monkeypatch
        )
