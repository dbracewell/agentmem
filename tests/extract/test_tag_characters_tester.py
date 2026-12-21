"""S-073: independent tester checks for Unicode tag-character stripping."""

import unicodedata

import pytest
from pydantic import ValidationError

from agentmem.extract import schema
from agentmem.extract.extractor import ClaimExtractor
from agentmem.extract.schema import ExtractedClaim, clean_text
from agentmem.llm.fake import ScriptedLLM
from agentmem.models import Chunk

SPEC_TAGS = "\U000e0001" + "".join(chr(cp) for cp in range(0xE0020, 0xE0080))
ALL_TAG_RANGE = "".join(chr(cp) for cp in range(0xE0000, 0xE1000))


def _patch_tags_as_cn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate Python 3.11/3.12 where Unicode tag characters have category Cn, not Cf."""
    real_category = unicodedata.category

    def fake_category(char: str) -> str:
        if 0xE0000 <= ord(char) < 0xE1000:
            return "Cn"
        return real_category(char)

    monkeypatch.setattr(schema.unicodedata, "category", fake_category)


def _claim(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "subject": "Alice",
        "subject_type": "person",
        "predicate": "works_at",
        "object": "Acme",
        "object_type": "organization",
        "temporal_anchor": "2024",
        "confidence": 0.9,
        "quote": "Alice works at Acme",
    }
    return base | changes


def test_clean_text_strips_full_tag_range_when_category_is_cn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_tags_as_cn(monkeypatch)
    assert clean_text(f"A{ALL_TAG_RANGE}B") == "AB"
    assert clean_text(f"a{SPEC_TAGS}\nb", keep_line_breaks=True) == "a\nb"


def test_clean_text_keeps_codepoints_outside_tag_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_category = unicodedata.category

    def fake_category(char: str) -> str:
        if ord(char) in (0xDFFFF, 0xE1000):
            return "Lo"
        if 0xE0000 <= ord(char) < 0xE1000:
            return "Cn"
        return real_category(char)

    monkeypatch.setattr(schema.unicodedata, "category", fake_category)
    assert clean_text("\U000dffff\U000e0000\U000e0fff\U000e1000") == "\U000dffff\U000e1000"


SHORT_TAGS = [SPEC_TAGS[i : i + 25] for i in range(0, len(SPEC_TAGS), 25)]


@pytest.mark.parametrize(
    "field",
    ["subject", "subject_type", "predicate", "object", "object_type", "temporal_anchor", "quote"],
)
@pytest.mark.parametrize("tags", SHORT_TAGS)
def test_all_claim_string_fields_strip_spec_tags_when_category_is_cn(
    monkeypatch: pytest.MonkeyPatch, field: str, tags: str
) -> None:
    _patch_tags_as_cn(monkeypatch)
    data = _claim()
    original = str(data[field])
    data[field] = original[:1] + tags + original[1:]
    extracted = ExtractedClaim.model_validate(data)
    assert getattr(extracted, field) == original


@pytest.mark.parametrize(
    "field",
    ["subject", "subject_type", "predicate", "object", "object_type", "quote"],
)
def test_tag_only_required_field_is_rejected(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    _patch_tags_as_cn(monkeypatch)
    with pytest.raises(ValidationError):
        ExtractedClaim.model_validate(_claim(**{field: SHORT_TAGS[0]}))


def test_tag_only_temporal_anchor_becomes_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tags_as_cn(monkeypatch)
    extracted = ExtractedClaim.model_validate(_claim(temporal_anchor=SHORT_TAGS[0]))
    assert extracted.temporal_anchor is None


def test_extractor_cleans_tags_from_grounded_quote_and_keeps_offsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_tags_as_cn(monkeypatch)
    text = "x Alice\U000e0001 works\U000e0020\U000e007f at Acme."
    start = text.index("Alice")
    end = text.index(".")
    chunk = Chunk(ord=0, text=text, text_hash="h", start_offset=0, end_offset=len(text))
    llm = ScriptedLLM({"claims": [_claim(quote=None, start_offset=start, end_offset=end)]})
    result = ClaimExtractor(llm, max_retries=0).extract(chunk)
    assert result.rejected == []
    [extracted] = result.claims
    assert extracted.quote == "Alice works at Acme"
    assert (extracted.start_offset, extracted.end_offset) == (start, end)
    assert "\U000e0001" in text[start:end]


def test_extractor_rejects_tag_only_span(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_tags_as_cn(monkeypatch)
    text = f"Alice {SPEC_TAGS} end"
    start = len("Alice ")
    end = start + len(SPEC_TAGS)
    chunk = Chunk(ord=0, text=text, text_hash="h", start_offset=0, end_offset=len(text))
    llm = ScriptedLLM({"claims": [_claim(quote=None, start_offset=start, end_offset=end)]})
    result = ClaimExtractor(llm, max_retries=0).extract(chunk)
    assert result.claims == []
    assert len(result.rejected) == 1
