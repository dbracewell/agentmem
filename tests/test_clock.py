from datetime import UTC, datetime, timedelta, timezone

import pytest

from agentmem.clock import FixedClock, SystemClock


def test_system_clock_is_utc():
    assert SystemClock().now().utcoffset() == timedelta(0)


def test_fixed_clock_converts_to_utc():
    clock = FixedClock(datetime(2025, 1, 1, 2, tzinfo=timezone(timedelta(hours=2))))
    assert clock.now().tzinfo is UTC
    assert clock.now() == datetime(2025, 1, 1, tzinfo=UTC)


def test_fixed_clock_only_moves_when_told(fixed_clock):
    start = fixed_clock.now()
    assert fixed_clock.now() == start
    assert fixed_clock.advance(timedelta(days=1)) == start + timedelta(days=1)
    assert fixed_clock.now() == start + timedelta(days=1)


def test_fixed_clock_rejects_naive_datetime():
    with pytest.raises(ValueError):
        FixedClock(datetime(2025, 1, 1))
