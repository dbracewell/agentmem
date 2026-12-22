"""The one chunker every benchmarked system splits its inputs with (ADR-0019 §1)."""

from pathlib import Path

from agentmem.config import IngestSettings
from agentmem.eval.types import BenchInput
from agentmem.ingest.chunking import chunk_file
from agentmem.ingest.loaders import detect_kind
from agentmem.models import LoadedFile, SourceKind


def chunk_input(item: BenchInput, ingest_settings: IngestSettings) -> list[str]:
    """The chunk texts of ``item``, in order; none for a blank input."""
    # A source named like a file is chunked as that kind of file.
    path = Path(item.source or "")
    loaded = LoadedFile(
        path=path,
        kind=detect_kind(path) or SourceKind.TEXT,
        text=item.text,
        mtime=item.at,
    )
    return [chunk.text for chunk in chunk_file(loaded, ingest_settings)]
