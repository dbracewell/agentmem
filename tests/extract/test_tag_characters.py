"""S-073: Unicode tag characters are stripped on every Python version."""

import pytest

from agentmem.extract.schema import ExtractedClaim, clean_text

TAGS = "\U000e0001\U000e0020\U000e0041\U000e007f"


def test_clean_text_removes_tag_characters() -> None:
    assert clean_text(f"Al{TAGS}ice") == "Alice"
    assert clean_text(f"a{TAGS}\nb", keep_line_breaks=True) == "a\nb"


@pytest.mark.parametrize("field", ["subject", "subject_type", "predicate", "object", "quote"])
def test_claim_fields_drop_tag_characters(field: str) -> None:
    data = {
        "subject": "Alice",
        "subject_type": "person",
        "predicate": "works_at",
        "object": "Acme",
        "confidence": 0.9,
        "quote": "Alice works at Acme",
    }
    data[field] = data[field][:2] + TAGS + data[field][2:]
    claim = ExtractedClaim.model_validate(data)
    assert getattr(claim, field) == data[field].replace(TAGS, "")
