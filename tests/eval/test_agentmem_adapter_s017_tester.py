"""Tester checks for S-017: adapter grouping, newest version selection, and benchmark prompts."""

from datetime import UTC, datetime

import pytest

from agentmem.config import Settings
from agentmem.eval.baselines.agentmem_adapter import AgentMemSystem
from agentmem.eval.types import BenchInput
from agentmem.extract.prompts import extraction_prompt
from agentmem.llm.fake import ScriptedLLM
from agentmem.llm.routing import ModelRouter, TaskClass

OLD = datetime(2024, 1, 1, tzinfo=UTC)
NEW = datetime(2024, 6, 1, tzinfo=UTC)
EMPTY = {"claims": []}


@pytest.fixture
def llm():
    return ScriptedLLM(model_id="scripted-x")


@pytest.fixture
def router(llm):
    return ModelRouter(small={task: llm for task in TaskClass})


def test_newest_readme_version_wins_regardless_of_input_order(router, llm, hashing_embedder):
    system = AgentMemSystem(Settings(), hashing_embedder, router)
    try:
        llm.queue(EMPTY, EMPTY, EMPTY)
        system.ingest(
            [
                BenchInput(text="# NewName\n\nNew docs.\n", at=NEW, source="repo/README.md"),
                BenchInput(text="# OldName\n\nOld docs.\n", at=OLD, source="repo/README.md"),
                BenchInput(text="DEFAULT_PORT = 9200\n", at=NEW, source="repo/serve.py"),
            ]
        )
        assert all('Project: "NewName"' in p for p in llm.prompts)
        assert 'Source path: "repo/serve.py"' in llm.prompts[2]
        assert "The source text is code." in llm.prompts[2]
    finally:
        system.close()


def test_groups_are_independent_by_first_segment(router, llm, hashing_embedder):
    system = AgentMemSystem(Settings(), hashing_embedder, router)
    try:
        llm.queue(EMPTY, EMPTY, EMPTY)
        system.ingest(
            [
                BenchInput(text="# Lanternfish\n", at=OLD, source="repo/README.md"),
                BenchInput(text="A = 1\n", at=OLD, source="repo/sub/a.py"),
                BenchInput(text="B = 2\n", at=OLD, source="other/b.py"),
            ]
        )
        assert 'Source path: "repo/sub/a.py"' in llm.prompts[1]
        assert 'Project: "Lanternfish"' in llm.prompts[1]
        assert 'Source path: "other/b.py"' in llm.prompts[2]
        assert "Project:" not in llm.prompts[2]
    finally:
        system.close()


def test_longmemeval_and_locomo_prompts_are_unchanged(router, llm, hashing_embedder):
    system = AgentMemSystem(Settings(), hashing_embedder, router)
    try:
        longmemeval_text = "user: I bought a blue bicycle.\nassistant: Nice!"
        locomo_text = "Alice: I moved to Seattle.\nBob: Congrats!"
        llm.queue(EMPTY, EMPTY, EMPTY)
        system.ingest(
            [
                BenchInput(text=longmemeval_text, at=OLD, source="ultrachat_42"),
                BenchInput(text=locomo_text, at=OLD, source="conv-26/session_1"),
                BenchInput(text="No source here.", at=OLD, source=None),
            ]
        )
        assert llm.prompts[0] == extraction_prompt(longmemeval_text)
        assert llm.prompts[1] == extraction_prompt(locomo_text)
        assert llm.prompts[2] == extraction_prompt("No source here.")
    finally:
        system.close()


def test_split_drift_file_keeps_context_on_every_piece(router, llm, hashing_embedder):
    settings = Settings(ingest={"chunk_max_chars": 30, "chunk_overlap_chars": 0})
    system = AgentMemSystem(settings, hashing_embedder, router)
    try:
        code = "FIRST_PORT = 8710\nSECOND_PORT = 9200\n"
        llm.queue(EMPTY, EMPTY, EMPTY)
        system.ingest(
            [
                BenchInput(text="# Lanternfish\n", at=OLD, source="repo/README.md"),
                BenchInput(text=code, at=NEW, source="repo/serve.py"),
            ]
        )
        assert len(llm.prompts) == 3
        for prompt in llm.prompts[1:]:
            assert 'Source path: "repo/serve.py"' in prompt
            assert 'Project: "Lanternfish"' in prompt
    finally:
        system.close()
