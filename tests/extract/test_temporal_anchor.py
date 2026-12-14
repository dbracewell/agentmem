from datetime import UTC, datetime, timedelta

import pytest

from agentmem.extract.temporal_anchor import parse_temporal_anchor
from agentmem.models import TimePrecision


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


@pytest.mark.parametrize(
    ("text", "expected", "precision"),
    [
        ("2024", utc(2024, 1, 1), TimePrecision.YEAR),
        ("in 2024", utc(2024, 1, 1), TimePrecision.YEAR),
        ("2024-03", utc(2024, 3, 1), TimePrecision.MONTH),
        ("March 2023", utc(2023, 3, 1), TimePrecision.MONTH),
        ("  mar.   2023 ", utc(2023, 3, 1), TimePrecision.MONTH),
        ("Sept 2023", utc(2023, 9, 1), TimePrecision.MONTH),
        ("Since May, 2023.", utc(2023, 5, 1), TimePrecision.MONTH),
        ("2024-03-05", utc(2024, 3, 5), TimePrecision.DAY),
        ("2024-02-29", utc(2024, 2, 29), TimePrecision.DAY),
        ("March 5, 2023", utc(2023, 3, 5), TimePrecision.DAY),
        ("on Mar 5th 2023", utc(2023, 3, 5), TimePrecision.DAY),
        ("5 March 2023", utc(2023, 3, 5), TimePrecision.DAY),
        ("as of 1st of December, 2023", utc(2023, 12, 1), TimePrecision.DAY),
        ("2024-03-05T10:30", utc(2024, 3, 5, 10, 30), TimePrecision.INSTANT),
        ("2024-03-05 10:30:15", utc(2024, 3, 5, 10, 30, 15), TimePrecision.INSTANT),
        ("2024-03-05t10:30:15z", utc(2024, 3, 5, 10, 30, 15), TimePrecision.INSTANT),
        ("2024-03-05 10:30 UTC", utc(2024, 3, 5, 10, 30), TimePrecision.INSTANT),
        ("2024-03-05T10:30:15.5Z", utc(2024, 3, 5, 10, 30, 15, 500000), TimePrecision.INSTANT),
        (
            "2024-03-05T10:30:15.123456789Z",
            utc(2024, 3, 5, 10, 30, 15, 123456),
            TimePrecision.INSTANT,
        ),
    ],
)
def test_gives_start_of_period_and_precision(text, expected, precision):
    assert parse_temporal_anchor(text) == (expected, precision)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024-03-05T10:30:00+02:00", utc(2024, 3, 5, 8, 30)),
        ("2024-03-05T10:30:00-0530", utc(2024, 3, 5, 16, 0)),
        ("2024-03-05 10:30 +01", utc(2024, 3, 5, 9, 30)),
        ("2024-01-01T00:30:00+01:00", utc(2023, 12, 31, 23, 30)),
    ],
)
def test_offsets_are_converted_to_utc(text, expected):
    value, precision = parse_temporal_anchor(text)

    assert value == expected
    assert value.utcoffset() == timedelta(0)
    assert precision is TimePrecision.INSTANT


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "   ",
        "yesterday",
        "last March",
        "March",
        "March 5",
        "March 23",
        "Marchember 2023",
        "before 2024",
        "2023-2024",
        "03/04/2024",
        "03-04-2024",
        "24",
        "202403",
        "0000",
        "2024-13",
        "2023-02-29",
        "31 April 2023",
        "2024-3-5",
        "2024-03-05T10",
        "2024-03-05T24:00",
        "2024-03-05T10:30+25:00",
        "2024-03-05T10:30+01:75",
        "0001-01-01T00:00+01:00",
        "9999-12-31T23:00-02:00",
        "٢٠٢٤",
    ],
)
def test_unparseable_or_ambiguous_text_is_unknown(text):
    assert parse_temporal_anchor(text) == (None, TimePrecision.UNKNOWN)
