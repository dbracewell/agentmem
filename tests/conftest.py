from datetime import UTC, datetime

import pytest

from agentmem.clock import FixedClock
from agentmem.embed.hashing import HashingEmbedder


@pytest.fixture
def hashing_embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def fixed_clock() -> FixedClock:
    return FixedClock(datetime(2025, 1, 1, tzinfo=UTC))
