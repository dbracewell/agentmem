from datetime import UTC, datetime, timedelta

import pytest

from agentmem.extract.temporal_anchor import UNKNOWN_ANCHOR, TemporalAnchor, parse_temporal_anchor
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
        ("on 2024-03-05T10:30Z", utc(2024, 3, 5, 10, 30), TimePrecision.INSTANT),
        ("2024-03-05 10:30 UTC", utc(2024, 3, 5, 10, 30), TimePrecision.INSTANT),
        ("2024-03-05 10:30 GMT", utc(2024, 3, 5, 10, 30), TimePrecision.INSTANT),
        ("2024-03-05T10:30:15.5Z", utc(2024, 3, 5, 10, 30, 15, 500000), TimePrecision.INSTANT),
        ("2024-03-05T10:30:15,05Z", utc(2024, 3, 5, 10, 30, 15, 50000), TimePrecision.INSTANT),
        (
            "2024-03-05T10:30:15.123456789Z",
            utc(2024, 3, 5, 10, 30, 15, 123456),
            TimePrecision.INSTANT,
        ),
    ],
)
def test_gives_start_of_period_and_precision(text, expected, precision):
    anchor = parse_temporal_anchor(text)

    assert isinstance(anchor, TemporalAnchor)
    assert anchor == (expected, precision)
    assert anchor.value is not None
    assert anchor.value.tzinfo is UTC
    assert anchor.precision is precision


@pytest.mark.parametrize(
    ("month_number", "full_name"),
    list(
        enumerate(
            [
                "January",
                "February",
                "March",
                "April",
                "May",
                "June",
                "July",
                "August",
                "September",
                "October",
                "November",
                "December",
            ],
            start=1,
        )
    ),
)
def test_all_month_names_and_abbreviations(month_number, full_name):
    expected = (utc(2024, month_number, 1), TimePrecision.MONTH)
    assert parse_temporal_anchor(f"{full_name} 2024") == expected
    assert parse_temporal_anchor(f"{full_name[:3]} 2024") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2024-03-05T10:30:00+02:00", utc(2024, 3, 5, 8, 30)),
        ("2024-03-05T10:30:00-0530", utc(2024, 3, 5, 16, 0)),
        ("2024-03-05 10:30 +01", utc(2024, 3, 5, 9, 30)),
        ("2024-01-01T00:30:00+01:00", utc(2023, 12, 31, 23, 30)),
        ("2024-12-31T23:30:00-02:00", utc(2025, 1, 1, 1, 30)),
        ("2024-03-05T10:30:00-00:30", utc(2024, 3, 5, 11, 0)),
        ("2024-03-05T10:30:00+00:00", utc(2024, 3, 5, 10, 30)),
        ("2024-03-05T10:30:00-00:00", utc(2024, 3, 5, 10, 30)),
        ("2024-03-05T10:30:15,25-05:00", utc(2024, 3, 5, 15, 30, 15, 250000)),
        ("2024-03-05T10:30:00+23:59", utc(2024, 3, 4, 10, 31)),
        ("2024-03-05T10:30:00-23:59", utc(2024, 3, 6, 10, 29)),
    ],
)
def test_offsets_are_converted_to_utc(text, expected):
    value, precision = parse_temporal_anchor(text)

    assert value == expected
    assert value is not None
    assert value.tzinfo is UTC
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
        "March 0, 2023",
        "Marchember 2023",
        "before 2024",
        "in in 2024",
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
        "2024-03-05+02:00",
        "2024-03-05Z",
        "2024-03-05T10",
        "2024-03-05T24:00",
        "2024-03-05T10:60Z",
        "2024-03-05T10:30:60Z",
        "2024-03-05T10:30:15.Z",
        "2024-03-05T10:30 CST",
        "2024-03-05T10:30 PST",
        "2024-03-05T10:30+02:00Z",
        "2024-03-05T10:30+24:00",
        "2024-03-05T10:30-24:00",
        "2024-03-05T10:30+25:00",
        "2024-03-05T10:30+01:75",
        "0001-01-01T00:00+01:00",
        "9999-12-31T23:00-02:00",
        "٢٠٢٤",
    ],
)
def test_unparseable_or_ambiguous_text_is_unknown(text):
    assert parse_temporal_anchor(text) == UNKNOWN_ANCHOR
    assert parse_temporal_anchor(text) == (None, TimePrecision.UNKNOWN)
