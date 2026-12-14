from datetime import UTC, datetime

import pytest

from agentmem.clock import FixedClock
from agentmem.embed.hashing import HashingEmbedder
from agentmem.llm.fake import ScriptedLLM


@pytest.fixture
def hashing_embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def fixed_clock() -> FixedClock:
    return FixedClock(datetime(2025, 1, 1, tzinfo=UTC))


@pytest.fixture
def scripted_llm() -> ScriptedLLM:
    """An empty script: queue replies or errors with ``scripted_llm.queue(...)``."""
    return ScriptedLLM()
