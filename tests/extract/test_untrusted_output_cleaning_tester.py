"""S-067: independent tester checks for cleaning untrusted extraction text."""

import pytest

from agentmem.extract.schema import clean_text
from agentmem.llm.fake import ScriptedLLM
from tests.extract.test_untrusted_output import claim, run

ZWSP = "\u200b"
RLO = "\u202e"


def test_clean_text_strips_control_format_and_removes_or_keeps_line_breaks():
    raw = "a\nb\tc\u200bd\x00"
    assert clean_text(raw) == "a b cd"  # Cf characters are dropped, not replaced by a space
    assert clean_text(raw, keep_line_breaks=True) == "a\nb\tcd"


def test_format_characters_are_removed_from_entity_types():
    llm = ScriptedLLM(
        {"claims": [claim(subject_type=f"per{ZWSP}son", object_type=f"orga{RLO}nization")]}
    )
    [extracted] = run(llm).claims
    assert extracted.subject_type == "person"
    assert extracted.object_type == "organization"


def test_model_quote_is_cleaned_before_it_is_located_in_the_chunk():
    llm = ScriptedLLM({"claims": [claim(quote=f"Ada Lovelace{ZWSP} works at{RLO} Acme")]})
    [extracted] = run(llm).claims
    assert extracted.quote == "Ada Lovelace works at Acme"
    assert ZWSP not in extracted.quote and RLO not in extracted.quote


@pytest.mark.parametrize("anchor", [f"{ZWSP}{ZWSP}", f" {RLO} ", "\t", "\u00a0"])
def test_anchor_of_only_whitespace_or_format_characters_is_none(anchor):
    llm = ScriptedLLM({"claims": [claim(temporal_anchor=anchor)]})
    result = run(llm)
    assert result.rejected == []
    assert result.claims[0].temporal_anchor is None


def test_offsets_still_point_at_the_original_text_after_the_quote_is_cleaned():
    text = "x Ada\x00 Lovelace\x07 works at Acme."
    start = text.index("Ada")
    end = text.index(".")
    llm = ScriptedLLM({"claims": [claim(quote=None, start_offset=start, end_offset=end)]})
    [extracted] = run(llm, text).claims
    assert (extracted.start_offset, extracted.end_offset) == (start, end)
    raw = text[start:end]
    assert "\x00" in raw and "\x07" in raw
    assert extracted.quote == "Ada Lovelace works at Acme"
