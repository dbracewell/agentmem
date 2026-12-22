"""Where a chunk came from, as extra context for the extraction prompt (F-19, ADR-0013)."""

from dataclasses import dataclass

from agentmem.extract.schema import clean_text
from agentmem.models import SourceKind

MAX_PATH_CHARS = 200
MAX_PROJECT_CHARS = 100


@dataclass(frozen=True)
class SourceContext:
    path: str
    project: str | None
    kind: SourceKind

    def clean(self) -> "SourceContext":
        """Control characters and line breaks removed; path capped at 200, project at 100."""
        path = clean_text(self.path)[:MAX_PATH_CHARS].strip()
        project = clean_text(self.project)[:MAX_PROJECT_CHARS].strip() if self.project else None
        return SourceContext(path=path, project=project or None, kind=self.kind)
