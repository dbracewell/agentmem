"""Embeddings from ``fastembed`` (ONNX on the CPU), installed with the ``embed`` extra.

``fastembed`` is imported only when a ``FastEmbedEmbedder`` is created, so the rest of AgentMem
works without it. It downloads a model on first use and runs from its cache afterwards.
"""

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from agentmem.embed.base import EmbedderError, normalize_rows


def _private_directory(directory: Path) -> Path:
    """Create ``directory`` (owner-only on POSIX); refuse a symlink or another user's directory."""
    try:
        if directory.is_symlink():
            raise OSError(f"{directory} is a symbolic link")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == "posix":
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                # New files belong to the effective user, which may differ from the real one.
                if os.fstat(fd).st_uid != os.geteuid():
                    raise OSError(f"{directory} is owned by another user")
                os.fchmod(fd, 0o700)
            finally:
                os.close(fd)
    except OSError as error:
        raise EmbedderError(
            f"cannot create the embedding cache directory {directory}: {error}"
        ) from error
    return directory


class FastEmbedEmbedder:
    def __init__(self, model: str, cache_dir: str | os.PathLike[str] | None = None) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as error:
            raise EmbedderError(
                "embedding provider 'fastembed' needs the 'embed' extra: install it with "
                "`uv sync --extra embed` or `pip install 'agentmem[embed]'`, "
                'or set [embedding] provider = "hashing"'
            ) from error

        dims = {
            entry["model"].lower(): entry["dim"] for entry in TextEmbedding.list_supported_models()
        }
        if model.lower() not in dims:
            raise EmbedderError(f"fastembed does not support the embedding model {model!r}")
        self._dim = int(dims[model.lower()])
        self._model_id = model
        if cache_dir is None:
            try:
                cache_dir = Path.home() / ".cache" / "agentmem"
            except RuntimeError as error:
                raise EmbedderError(
                    f"cannot find the home directory for the embedding cache: {error}; "
                    "set [embedding] cache_dir"
                ) from error
        if not str(cache_dir).strip():
            raise EmbedderError("the embedding cache directory must not be empty")
        try:
            expanded = Path(cache_dir).expanduser()
        except RuntimeError as error:
            raise EmbedderError(
                f"cannot expand the embedding cache directory {cache_dir}: {error}"
            ) from error
        directory = _private_directory(expanded)
        kwargs: dict[str, object] = {"cache_dir": str(directory)}
        offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")
        if offline:
            kwargs["local_files_only"] = True
        try:
            self._model = TextEmbedding(model_name=model, **kwargs)
        except Exception as error:  # fastembed raises various types for download failures
            if offline:
                where = kwargs["cache_dir"]
                raise EmbedderError(
                    f"embedding model {model!r} is not cached in {where} and HF_HUB_OFFLINE=1 "
                    f"forbids downloading it: unset HF_HUB_OFFLINE once to fetch it ({error})"
                ) from error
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
