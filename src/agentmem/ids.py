"""Prefixed, time-sortable unique ids (ULID layout)."""

import re
import secrets
import time

_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"  # Crockford base32
_LENGTH = 26
_PREFIX = re.compile(r"[a-z][a-z0-9]*")


def new_id(prefix: str) -> str:
    """Return ``<prefix>_<26 chars>``: 48 bits of millisecond time, then 80 random bits.

    Ids from different milliseconds sort by creation time; ids within one millisecond do not.
    """
    if not _PREFIX.fullmatch(prefix):
        raise ValueError(f"invalid id prefix: {prefix!r}")
    value = (time.time_ns() // 1_000_000) << 80 | secrets.randbits(80)
    chars = []
    for _ in range(_LENGTH):
        value, digit = divmod(value, 32)
        chars.append(_ALPHABET[digit])
    return f"{prefix}_{''.join(reversed(chars))}"
