from datetime import UTC, datetime

import pytest

from agentmem.clock import FixedClock


@pytest.fixture
def fixed_clock() -> FixedClock:
    return FixedClock(datetime(2025, 1, 1, tzinfo=UTC))
