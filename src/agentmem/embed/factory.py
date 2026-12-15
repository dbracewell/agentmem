"""Create the embedder that the settings select."""

from agentmem.config import Settings
from agentmem.embed.base import Embedder, EmbedderError
from agentmem.embed.fastembed_embedder import FastEmbedEmbedder
from agentmem.embed.hashing import HashingEmbedder


def embedding_identity(settings: Settings) -> tuple[str, int]:
    """The ``(model_id, dim)`` of the configured embedder, without loading a model."""
    embedding = settings.embedding
    if embedding.provider == "hashing":
        return HashingEmbedder(embedding.dim).model_id, embedding.dim
    return embedding.model, embedding.dim


def create_embedder(settings: Settings) -> Embedder:
    """Build the embedder for ``settings.embedding``; raise ``EmbedderError`` if it cannot be.

    ``hashing`` produces vectors of the configured ``dim`` and ignores ``model``. A ``fastembed``
    model has a fixed size, which the configured ``dim`` must match.
    """
    embedding = settings.embedding
    if embedding.provider == "hashing":
        return HashingEmbedder(embedding.dim)
    embedder = FastEmbedEmbedder(embedding.model, embedding.cache_dir)
    if embedder.dim != embedding.dim:
        raise EmbedderError(
            f"embedding.dim is {embedding.dim} but model {embedding.model!r} produces "
            f"{embedder.dim}-dimensional vectors; set embedding.dim = {embedder.dim}"
        )
    return embedder
