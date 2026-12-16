from datetime import UTC, datetime

import pytest

from agentmem.cli import main
from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass


def claim(obj, quote):
    return {
        "subject": "Alice",
        "subject_type": "person",
        "predicate": "lives_in",
        "object": obj,
        "object_type": "place",
        "temporal_anchor": None,
        "confidence": 0.9,
        "quote": quote,
    }


@pytest.fixture
def config(tmp_path):
    db = tmp_path / "m.duckdb"
    path = tmp_path / "c.toml"
    path.write_text(f'db_path = "{db}"\n[embedding]\nprovider = "hashing"\n')
    llm = ScriptedLLM(model_id="scripted-x")
    router = ModelRouter(small={task: llm for task in TaskClass})
    with MemoryEngine.open(
        Settings(db_path=str(db), embedding={"provider": "hashing"}),
        embedder=HashingEmbedder(),
        router=router,
    ) as engine:
        for obj, year in (("Paris", 2020), ("Berlin", 2023)):
            text = f"Alice lives in {obj}."
            llm.queue({"claims": [claim(obj, text)]})
            engine.add_observation(text, observed_at=datetime(year, 1, 1, tzinfo=UTC))
    return str(path)


def test_timeline_lists_versions_in_order_with_superseded_marker(config, capsys):
    assert main(["--config", config, "timeline", "Alice"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "Alice"
    assert "Paris" in lines[1] and "[superseded by" in lines[1]
    assert "Berlin" in lines[2] and "superseded" not in lines[2]
    assert lines[1].startswith("2020-01-01")


def test_timeline_with_predicate(config, capsys):
    assert main(["--config", config, "timeline", "Alice", "lives_in"]) == 0
    assert "Berlin" in capsys.readouterr().out


def test_unknown_subject_exits_1(config, capsys):
    assert main(["--config", config, "timeline", "Nobody"]) == 1
    assert "subject not found: Nobody" in capsys.readouterr().err
