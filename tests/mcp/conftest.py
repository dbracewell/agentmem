from datetime import UTC, datetime
from typing import Any

import pytest

from agentmem.models import (
    ClaimStatus,
    ClaimView,
    EntityView,
    ObservationResult,
    ProvenanceView,
    SearchResult,
    Snippet,
    Timeline,
)

T0 = datetime(2024, 1, 1, tzinfo=UTC)


def make_view(**over: Any) -> ClaimView:
    base: dict[str, Any] = {
        "claim_id": "clm_1",
        "version_id": "ver_1",
        "subject_id": "ent_1",
        "subject": "Ada",
        "predicate": "works_at",
        "object": "Acme",
        "valid_from": T0,
        "tx_from": T0,
        "status": ClaimStatus.ACTIVE,
        "confidence": 0.9,
        "provenance": [ProvenanceView(path="a.md", chunk_id="chk_1", quote="Ada works at Acme")],
    }
    base.update(over)
    return ClaimView(**base)


class StubEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.error: Exception | None = None

    def _record(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        self.calls.append((name, args, kwargs))
        if self.error:
            raise self.error

    def search(self, query: str, *, k: int = 10, as_of: datetime | None = None) -> SearchResult:
        self._record("search", (query,), {"k": k, "as_of": as_of})
        return SearchResult(
            claims=[make_view()],
            entities=[EntityView(entity_id="ent_1", name="Ada", type="person", aliases=["A."])],
            snippets=[Snippet(path="a.md", text="Ada works at Acme", score=0.5)],
        )

    def add_observation(
        self, text: str, *, source: str = "agent", observed_at: datetime | None = None
    ) -> ObservationResult:
        self._record("add_observation", (text,), {"source": source, "observed_at": observed_at})
        return ObservationResult(
            observation_id="obs_1", claims_added=2, claims_superseded=1, entities_created=1
        )

    def timeline(self, subject: str, predicate: str | None = None) -> Timeline:
        self._record("timeline", (subject, predicate), {})
        return Timeline(
            subject=subject,
            canonical_name="Ada",
            aliases=["A."],
            entries=[make_view(valid_to=T0, status=ClaimStatus.SUPERSEDED, superseded_by="clm_2")],
        )


@pytest.fixture
def stub() -> StubEngine:
    return StubEngine()
