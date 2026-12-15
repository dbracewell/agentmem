from datetime import UTC, datetime

import pytest

from agentmem.models import ClaimStatus, LinkKind
from agentmem.store.base import StoreError
from agentmem.store.temporal import ENTITY_GROUP, as_of, current, timeline

T1 = datetime(2024, 1, 1, tzinfo=UTC)
T2 = datetime(2025, 1, 1, tzinfo=UTC)
NAIVE = datetime(2024, 1, 1)


def test_current_builds_parameterized_sql_for_now_and_known_at():
    sql, params = current("ent_1")
    assert ENTITY_GROUP in sql
    assert "c.tx_to IS NULL" in sql
    assert "c.valid_to IS NULL" in sql
    assert params == ["ent_1", ClaimStatus.ACTIVE.value]

    sql_known, params_known = current("ent_1", predicate="works_at", known_at=T2)
    assert "c.predicate = ?" in sql_known
    assert "c.tx_from <= ?" in sql_known
    assert params_known == ["ent_1", "works_at", T2, T2, ClaimStatus.ACTIVE.value]


def test_as_of_includes_active_and_superseded_and_optional_filters():
    sql, params = as_of("ent_1", T1)
    assert "c.valid_from <= ?" in sql
    assert params == ["ent_1", T1, T1, ClaimStatus.ACTIVE.value, ClaimStatus.SUPERSEDED.value]

    sql_full, params_full = as_of("ent_1", T1, predicate="lives_in", known_at=T2)
    assert "c.predicate = ?" in sql_full
    assert "c.tx_from <= ?" in sql_full
    assert params_full == [
        "ent_1",
        "lives_in",
        T2,
        T2,
        T1,
        T1,
        ClaimStatus.ACTIVE.value,
        ClaimStatus.SUPERSEDED.value,
    ]


def test_timeline_joins_superseded_by_links_and_filters_by_predicate():
    sql, params = timeline("ent_1")
    assert "LEFT JOIN claim_links" in sql
    assert params == [LinkKind.SUPERSEDED_BY.value, "ent_1"]

    sql_pred, params_pred = timeline("ent_1", predicate="works_at")
    assert "c.predicate = ?" in sql_pred
    assert params_pred == [LinkKind.SUPERSEDED_BY.value, "ent_1", "works_at"]


def test_temporal_queries_reject_naive_datetimes():
    with pytest.raises(StoreError, match="valid_at must be timezone-aware"):
        as_of("ent_1", NAIVE)
    with pytest.raises(StoreError, match="known_at must be timezone-aware"):
        current("ent_1", known_at=NAIVE)
    with pytest.raises(StoreError, match="known_at must be timezone-aware"):
        as_of("ent_1", T1, known_at=NAIVE)
