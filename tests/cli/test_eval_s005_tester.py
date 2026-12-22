from pathlib import Path

import pytest

from agentmem.cli import main
from agentmem.eval import harness
from agentmem.eval.types import Verdict

FIXTURE = Path(__file__).parent.parent / "fixtures" / "eval_memory" / "longmemeval.json"


class _EchoLLM:
    model_id = "echo"

    def complete(self, prompt, *, max_tokens=None):
        return "Porto"


class _FakeJudge:
    model_id = "fake-judge"

    def judge(self, question, gold_answer, prediction):
        return Verdict.CORRECT


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(harness, "OpenAICompatibleClient", lambda settings: _EchoLLM())
    monkeypatch.setattr(harness, "create_judge", lambda settings: _FakeJudge())


def test_endpoint_lines_printed_before_run_starts(offline, tmp_path, monkeypatch, capsys) -> None:
    cfg = tmp_path / "cfg.toml"
    cfg.write_text(
        '[embedding]\nprovider = "hashing"\ndim = 64\n'
        "[models.extraction]\n"
        'base_url = "http://localhost:9000/secret-path?key=QUERYSECRET"\n'
        'model = "local-m"\n'
        'api_key = "sk-APISECRET"\n'
        "timeout_seconds = 90\n"
        "max_tokens = 2048\n"
        "[models.frontier]\n"
        'base_url = "https://frontier.example/v1/sub?k=FRQUERY"\n'
        'model = "big-m"\n'
        "[models.frontier.extra_body]\n"
        'note = "BODYSECRET"\n'
        "flag = false\n"
    )
    events: list[tuple[str, str, str]] = []
    real_load = harness.load_items
    real_run = harness.run_benchmark

    def spy_load(*args, **kwargs):
        cap = capsys.readouterr()
        events.append(("load_items", cap.out, cap.err))
        return real_load(*args, **kwargs)

    def spy_run(*args, **kwargs):
        cap = capsys.readouterr()
        events.append(("run_benchmark", cap.out, cap.err))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(harness, "load_items", spy_load)
    monkeypatch.setattr(harness, "run_benchmark", spy_run)

    out = tmp_path / "out"
    code = main(
        [
            "eval",
            "longmemeval",
            "--config",
            str(cfg),
            "--data",
            str(FIXTURE),
            "--limit",
            "1",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    # The dataset is read once to identify its questions and again as it is run.
    assert [name for name, _, _ in events] == ["load_items", "load_items", "run_benchmark"]
    _, load_out, load_err = events[0]
    assert load_out == ""
    lines = load_err.splitlines()
    assert [line.split()[2] for line in lines] == [
        "extraction:",
        "gardener:",
        "synthesis:",
        "judge:",
        "frontier:",
    ]
    assert (
        lines[0] == "agentmem: model extraction: localhost:9000 model=local-m timeout=90.0s "
        "max_tokens=2048 extra_body_keys=-"
    )
    assert (
        lines[4] == "agentmem: model frontier: frontier.example model=big-m timeout=90.0s "
        "max_tokens=2048 extra_body_keys=flag,note"
    )
    for secret in ("APISECRET", "QUERYSECRET", "FRQUERY", "BODYSECRET", "secret-path", "http"):
        assert secret not in load_err


@pytest.mark.parametrize(
    ("extraction_failed", "expected_present"),
    [
        (0, False),
        (1, True),
    ],
)
def test_final_line_extraction_failed_threshold(
    offline, tmp_path, monkeypatch, capsys, extraction_failed: int, expected_present: bool
) -> None:
    cfg = tmp_path / "cfg.toml"
    cfg.write_text('[embedding]\nprovider = "hashing"\ndim = 64\n')
    real = harness.run_benchmark

    def run(*args, **kwargs):
        result = real(*args, **kwargs)
        result.summary["extraction_failed"] = extraction_failed
        return result

    monkeypatch.setattr(harness, "run_benchmark", run)
    code = main(
        [
            "eval",
            "longmemeval",
            "--config",
            str(cfg),
            "--data",
            str(FIXTURE),
            "--limit",
            "1",
            "--out",
            str(tmp_path / f"out-{extraction_failed}"),
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    if expected_present:
        assert f"extraction_failed {extraction_failed}" in out
    else:
        assert "extraction_failed" not in out
