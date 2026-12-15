"""Tester's supplementary checks for S-047 (Treat extraction output as untrusted data).

Covers the logging half of the acceptance criteria, the cap boundary, and the cleaning or
length bounds on fields the story's own tests do not touch.
"""

import logging

from agentmem.extract.extractor import ClaimExtractor
from agentmem.extract.schema import MAX_CLAIMS_PER_CHUNK, MAX_QUOTE_CHARS
from agentmem.llm.fake import ScriptedLLM
from agentmem.models import Chunk

TEXT = "Ada Lovelace works at Acme.\nGrace Hopper works at Initech."


def make_chunk(text: str = TEXT) -> Chunk:
    return Chunk(ord=0, text=text, text_hash="h", start_offset=0, end_offset=len(text))


def claim(**changes: object) -> dict:
    base = {
        "subject": "Ada Lovelace",
        "subject_type": "person",
        "predicate": "works_at",
        "object": "Acme",
        "object_type": "organization",
        "temporal_anchor": None,
        "confidence": 0.9,
        "quote": "Ada Lovelace works at Acme",
    }
    return base | changes


def run(llm: ScriptedLLM, text: str = TEXT):
    return ClaimExtractor(llm, max_retries=0).extract(make_chunk(text))


def test_control_character_rejection_is_logged(caplog):
    llm = ScriptedLLM({"claims": [claim(subject_type="\x00\x1f"), claim()]})
    with caplog.at_level(logging.WARNING):
        result = run(llm)
    assert len(result.claims) == 1
    assert [item.index for item in result.rejected] == [0]
    assert "claim 0 rejected" in caplog.text


def test_quote_not_in_chunk_rejection_is_logged(caplog):
    llm = ScriptedLLM({"claims": [claim(quote="Alan Turing works at Bletchley")]})
    with caplog.at_level(logging.WARNING):
        result = run(llm)
    assert result.claims == []
    assert "claim 0 rejected" in caplog.text


def test_over_length_object_and_temporal_anchor_are_rejected():
    llm = ScriptedLLM(
        {
            "claims": [
                claim(object="o" * 1001),
                claim(temporal_anchor="a" * 101),
                claim(),
            ]
        }
    )
    result = run(llm)
    assert len(result.claims) == 1
    assert [item.index for item in result.rejected] == [0, 1]


def test_over_length_quote_is_rejected():
    llm = ScriptedLLM({"claims": [claim(quote="q" * (MAX_QUOTE_CHARS + 1))]})
    result = run(llm)
    assert result.claims == []
    assert len(result.rejected) == 1


def test_control_characters_in_quote_predicate_and_anchor_are_cleaned():
    llm = ScriptedLLM(
        {
            "claims": [
                claim(
                    subject_type="per\x00son",
                    predicate="works\x07_at",
                    temporal_anchor="202\x004",
                    quote="Ada\x00 Lovelace works at Acme",
                )
            ]
        }
    )
    [extracted] = run(llm).claims
    assert extracted.subject_type == "person"
    assert extracted.predicate == "works_at"
    assert extracted.temporal_anchor == "2024"
    assert extracted.quote == TEXT[TEXT.index("Ada") : TEXT.index(".\n")]


def test_exactly_at_the_cap_is_not_truncated(caplog):
    llm = ScriptedLLM({"claims": [claim() for _ in range(MAX_CLAIMS_PER_CHUNK)]})
    with caplog.at_level(logging.WARNING):
        result = run(llm)
    assert len(result.claims) == MAX_CLAIMS_PER_CHUNK
    assert result.truncated == 0
    assert "truncated" not in caplog.text


def test_truncation_keeps_the_first_claims_of_the_reply(caplog):
    replies = []
    for i in range(MAX_CLAIMS_PER_CHUNK + 3):
        if i % 2:
            replies.append(claim(subject="Grace Hopper", quote="Grace Hopper works at Initech"))
        else:
            replies.append(claim())
    llm = ScriptedLLM({"claims": replies})
    with caplog.at_level(logging.WARNING):
        result = run(llm)
    assert len(result.claims) == MAX_CLAIMS_PER_CHUNK
    assert result.truncated == 3
    assert [item.subject for item in result.claims] == [
        reply["subject"] for reply in replies[:MAX_CLAIMS_PER_CHUNK]
    ]
    assert "truncated" in caplog.text
