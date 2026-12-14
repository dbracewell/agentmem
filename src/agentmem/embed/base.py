"""The ``Embedder`` protocol (architecture §4.4)."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np


class EmbedderError(RuntimeError):
    """An embedder could not be created."""


class Embedder(Protocol):
    @property
    def dim(self) -> int:
        """Length of every vector."""
        ...

    @property
    def model_id(self) -> str:
        """Identifies the vector space; vectors with different ids are not comparable."""
        ...

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a ``float32`` array of shape ``(len(texts), dim)`` with unit-length rows."""
        ...


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to unit length; all-zero rows are left unchanged."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)
