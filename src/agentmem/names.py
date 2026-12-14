"""The normalized form by which entity names and aliases are matched."""

import unicodedata


def normalize_name(name: str) -> str:
    """NFKC-normalize, ignore case and collapse whitespace. Applying it twice changes nothing."""
    folded = unicodedata.normalize("NFKC", name).casefold()
    # Case folding can leave a string that is no longer NFKC.
    return " ".join(unicodedata.normalize("NFKC", folded).split())
