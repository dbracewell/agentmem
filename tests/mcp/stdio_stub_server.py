"""Run the MCP server on stdio with a stub engine. Used by test_stdio.py as a subprocess."""

import logging
import sys
from datetime import datetime

from agentmem.logging import configure_logging
from agentmem.mcp_server import build_server
from agentmem.models import ObservationResult, SearchResult, Snippet, Timeline


class Stub:
    def search(self, query: str, *, k: int = 10, as_of: datetime | None = None) -> SearchResult:
        logging.getLogger("stub").warning("searching for %s", query)
        print("stray diagnostic", file=sys.stderr)
        if query == "__raise__":
            raise RuntimeError("secret stdio failure")
        return SearchResult(snippets=[Snippet(path="a.md", text=query, score=1.0)])

    def add_observation(
        self, text: str, *, source: str = "agent", observed_at: datetime | None = None
    ) -> ObservationResult:
        return ObservationResult(observation_id="obs_1")

    def timeline(self, subject: str, predicate: str | None = None) -> Timeline:
        return Timeline(subject=subject)


if __name__ == "__main__":
    configure_logging()
    build_server(Stub()).run("stdio")
