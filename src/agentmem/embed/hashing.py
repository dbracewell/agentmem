"""A deterministic bag-of-words embedder that needs no model, for tests and offline use."""

import hashlib
import re
import unicodedata
from collections.abc import Sequence

import numpy as np

from agentmem.embed.base import normalize_rows

# Letters and digits; underscores separate words so snake_case identifiers share their parts.
_WORD = re.compile(r"[^\W_]+")


class HashingEmbedder:
    """Counts words into ``dim`` hashed buckets, so cosine similarity tracks word overlap."""

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_id(self) -> str:
        return "hashing-v1"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = _WORD.findall(unicodedata.normalize("NFKC", text).casefold())
            # A text without words still needs a unit vector: cosine of a zero vector is NaN.
            for word in words or [""]:
                vectors[row, self._bucket(word)] += 1
        return normalize_rows(vectors)

    def _bucket(self, word: str) -> int:
        # Not hash(): it is salted per process, and stored vectors must stay comparable.
        digest = hashlib.blake2b(word.encode("utf-8", "surrogatepass"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self._dim
