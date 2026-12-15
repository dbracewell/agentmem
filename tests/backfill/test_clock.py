from datetime import UTC, datetime, timedelta, timezone

import pytest

from agentmem.clock import FixedClock, SystemClock


def test_system_clock_is_timezone_aware_utc():
    now = SystemClock().now()
    assert now.utcoffset() == timedelta(0)


def test_fixed_clock_only_moves_when_told_to():
    clock = FixedClock(datetime(2025, 1, 1, tzinfo=UTC))
    assert clock.now() == clock.now() == datetime(2025, 1, 1, tzinfo=UTC)
    assert clock.advance(timedelta(days=1)) == datetime(2025, 1, 2, tzinfo=UTC)
    clock.set(datetime(2024, 6, 1, tzinfo=UTC))
    assert clock.now() == datetime(2024, 6, 1, tzinfo=UTC)


def test_fixed_clock_converts_to_utc_and_rejects_naive_times():
    clock = FixedClock(datetime(2025, 1, 1, 2, tzinfo=timezone(timedelta(hours=2))))
    assert clock.now() == datetime(2025, 1, 1, tzinfo=UTC)
    assert clock.now().utcoffset() == timedelta(0)
    with pytest.raises(ValueError, match="timezone-aware"):
        FixedClock(datetime(2025, 1, 1))
