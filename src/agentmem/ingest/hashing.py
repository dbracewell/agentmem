"""Content hashes that ignore differences an editor introduces by itself."""

import hashlib
import re

LINE_BREAK = re.compile(r"\r\n|\r|\n")


def normalize_text(text: str) -> str:
    """Use LF line endings, strip trailing whitespace and drop surrounding blank lines."""
    return "\n".join(line.rstrip() for line in LINE_BREAK.split(text)).strip("\n")


def text_hash(text: str) -> str:
    """SHA-256 hex digest of the normalized text."""
    # surrogatepass: text decoded from a damaged PDF can hold lone surrogates.
    return hashlib.sha256(normalize_text(text).encode("utf-8", "surrogatepass")).hexdigest()
