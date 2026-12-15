from collections.abc import Iterator
from datetime import UTC, datetime

import pytest

from agentmem.clock import FixedClock
from agentmem.config import Settings
from agentmem.embed.hashing import HashingEmbedder
from agentmem.engine import MemoryEngine
from agentmem.llm.fake import ScriptedLLM


@pytest.fixture
def hashing_embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def fixed_clock() -> FixedClock:
    return FixedClock(datetime(2025, 1, 1, tzinfo=UTC))


@pytest.fixture
def engine(fixed_clock, hashing_embedder) -> Iterator[MemoryEngine]:
    """A ``MemoryEngine`` on an in-memory database, needing no model."""
    settings = Settings(db_path=":memory:")
    with MemoryEngine.open(settings, clock=fixed_clock, embedder=hashing_embedder) as opened:
        yield opened


@pytest.fixture
def scripted_llm() -> ScriptedLLM:
    """An empty script: queue replies or errors with ``scripted_llm.queue(...)``."""
    return ScriptedLLM()
