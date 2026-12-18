import pytest

from agentmem.extract.schema import ExtractedClaim
from agentmem.llm.fake import ScriptedLLM
from tests.extract.test_untrusted_output import claim, run


def test_format_characters_are_removed_from_subject_predicate_object():
    llm = ScriptedLLM(
        {"claims": [claim(subject="Ad​a‮ Lovelace", predicate="works​_at", object="Ac‮me")]}
    )
    [extracted] = run(llm).claims
    assert (extracted.subject, extracted.predicate, extracted.object) == (
        "Ada Lovelace",
        "works_at",
        "Acme",
    )


@pytest.mark.parametrize("anchor", ["", "  ", "​", "\n"])
def test_empty_temporal_anchor_becomes_none(anchor):
    llm = ScriptedLLM({"claims": [claim(temporal_anchor=anchor)]})
    result = run(llm)
    assert result.rejected == []
    assert result.claims[0].temporal_anchor is None


def test_real_temporal_anchor_is_kept():
    assert ExtractedClaim.model_validate(claim(temporal_anchor=" 2020 ")).temporal_anchor == "2020"


def test_stored_quote_is_cleaned_and_offsets_are_unchanged():
    text = "Ada Lovelace works\x00 at\x07 Acme​."
    end = text.index(".")
    llm = ScriptedLLM({"claims": [claim(quote=None, start_offset=0, end_offset=end)]})
    [extracted] = run(llm, text).claims
    assert extracted.quote == "Ada Lovelace works at Acme"
    assert (extracted.start_offset, extracted.end_offset) == (0, end)


def test_passage_of_only_control_characters_is_rejected():
    text = "Ada\x00\x01\x02 end"
    llm = ScriptedLLM({"claims": [claim(quote=None, start_offset=3, end_offset=6)]})
    result = run(llm, text)
    assert result.claims == [] and len(result.rejected) == 1
