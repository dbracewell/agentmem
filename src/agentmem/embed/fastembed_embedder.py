"""Embeddings from ``fastembed`` (ONNX on the CPU), installed with the ``embed`` extra.

``fastembed`` is imported only when a ``FastEmbedEmbedder`` is created, so the rest of AgentMem
works without it. It downloads a model on first use and runs from its cache afterwards.
"""

from collections.abc import Sequence

import numpy as np

from agentmem.embed.base import EmbedderError, normalize_rows


class FastEmbedEmbedder:
    def __init__(self, model: str) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as error:
            raise EmbedderError(
                "embedding provider 'fastembed' needs the 'embed' extra: install it with "
                "`uv sync --extra embed` or `pip install 'agentmem[embed]'`, "
                'or set [embedding] provider = "hashing"'
            ) from error

        dims = {
            entry["model"].lower(): entry["dim"]
            for entry in TextEmbedding.list_supported_models()
        }
        if model.lower() not in dims:
            raise EmbedderError(f"fastembed does not support the embedding model {model!r}")
        self._dim = int(dims[model.lower()])
        self._model_id = model
        try:
            self._model = TextEmbedding(model_name=model)
        except Exception as error:  # fastembed raises various types for download failures
            raise EmbedderError(
                f"cannot load embedding model {model!r} (the first use downloads it): {error}"
            ) from error

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)
        vectors = np.asarray(list(self._model.embed(list(texts))), dtype=np.float32)
        return normalize_rows(vectors)
