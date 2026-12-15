"""Parse temporal anchor text into a UTC time and the precision it was stated with.

Accepted forms (month names may be abbreviated, case is ignored, and a leading
"in", "on", "since" or "as of" is allowed):

* year: ``2024``
* month: ``2024-03``, ``March 2023``
* day: ``2024-03-05``, ``March 5, 2023``, ``5 March 2023``
* instant: ``2024-03-05T10:30[:15[.5]]`` with an optional ``Z``, ``UTC``, ``GMT``
  or numeric offset; a time without a zone is taken to be UTC

Anything else, including numeric forms whose field order is ambiguous such as
``03/04/2024``, is unknown.
"""

import re
from datetime import UTC, datetime, timedelta, timezone
from typing import NamedTuple, cast

from agentmem.models import TimePrecision


class TemporalAnchor(NamedTuple):
    """The start of the stated period in UTC; ``value`` is None when unknown."""

    value: datetime | None
    precision: TimePrecision


UNKNOWN_ANCHOR = TemporalAnchor(None, TimePrecision.UNKNOWN)

_MONTH_NAMES = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
_MONTHS = {
    key: number
    for number, name in enumerate(_MONTH_NAMES, start=1)
    for key in (name, name[:3])
} | {"sept": 9}

_FLAGS = re.ASCII | re.IGNORECASE
_YEAR = r"(?P<year>\d{4})"
_NAME = r"(?P<name>[a-z]+)\.?"
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"

_PREFIX = re.compile(r"(?:in|on|since|as of) ", _FLAGS)
_PATTERNS = tuple(
    re.compile(pattern, _FLAGS)
    for pattern in (
        _YEAR,
        _YEAR + r"-(?P<month>\d{2})(?:-(?P<day>\d{2}))?",
        _NAME + r",? " + _YEAR,
        _NAME + " " + _DAY + r",? " + _YEAR,
        _DAY + r"(?: of)? " + _NAME + r",? " + _YEAR,
    )
)
_INSTANT = re.compile(
    _YEAR + r"-(?P<month>\d{2})-(?P<day>\d{2})"
    r"(?:T| )(?P<hour>\d{2}):(?P<minute>\d{2})"
    r"(?::(?P<second>\d{2})(?:[.,](?P<fraction>\d+))?)?"
    r"(?: ?(?:Z|UTC|GMT|(?P<sign>[+-])(?P<off_hour>\d{2})(?::?(?P<off_minute>[0-5]\d))?))?",
    _FLAGS,
)


def parse_temporal_anchor(text: str | None) -> TemporalAnchor:
    """Return ``(value, precision)`` for ``text``. Never raises for bad input."""
    if not text:
        return UNKNOWN_ANCHOR
    cleaned = " ".join(text.split()).rstrip(".")
    prefix = _PREFIX.match(cleaned)
    if prefix:
        cleaned = cleaned[prefix.end() :]
    try:
        if match := _INSTANT.fullmatch(cleaned):
            return TemporalAnchor(_instant(match), TimePrecision.INSTANT)
        for pattern in _PATTERNS:
            if match := pattern.fullmatch(cleaned):
                return _period(match.groupdict())
    except (ValueError, OverflowError):
        # Impossible dates and times, or a UTC conversion outside years 1-9999.
        pass
    return UNKNOWN_ANCHOR


def _period(fields: dict[str, str | None]) -> TemporalAnchor:
    """Build a year, month or day anchor from the groups of a matched pattern."""
    month, day = fields.get("month"), fields.get("day")
    if name := fields.get("name"):
        number = _MONTHS.get(name.lower())
        if number is None:
            return UNKNOWN_ANCHOR
        month = str(number)
    if day is not None:
        precision = TimePrecision.DAY
    elif month is not None:
        precision = TimePrecision.MONTH
    else:
        precision = TimePrecision.YEAR
    value = datetime(
        int(cast(str, fields["year"])),  # every pattern requires a year
        int(month if month is not None else 1),
        int(day if day is not None else 1),
        tzinfo=UTC,
    )
    return TemporalAnchor(value, precision)


def _instant(match: re.Match[str]) -> datetime:
    zone = UTC
    if match["sign"]:
        offset = timedelta(hours=int(match["off_hour"]), minutes=int(match["off_minute"] or 0))
        zone = timezone(-offset if match["sign"] == "-" else offset)
    local = datetime(
        int(match["year"]),
        int(match["month"]),
        int(match["day"]),
        int(match["hour"]),
        int(match["minute"]),
        int(match["second"] or 0),
        int((match["fraction"] or "")[:6].ljust(6, "0")),
        tzinfo=zone,
    )
    return local.astimezone(UTC)
