from datetime import UTC, datetime

from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.models import ClaimStatus, ClaimView, SearchResult, SourcePassage
from agentmem.query.synthesis import AnswerSynthesizer

NOW = datetime(2024, 1, 1, tzinfo=UTC)


def view(claim_id="c1"):
    return ClaimView(
        claim_id=claim_id,
        version_id="v-" + claim_id,
        subject_id="e1",
        subject="Alice",
        predicate="lives_in",
        object="Paris",
        valid_from=NOW,
        tx_from=NOW,
        status=ClaimStatus.ACTIVE,
        confidence=0.9,
    )


def test_no_evidence_makes_no_call():
    llm = ScriptedLLM()
    assert AnswerSynthesizer(llm).synthesize("q", SearchResult()) is None
    assert llm.calls == []


def test_answer_and_valid_citations_only():
    llm = ScriptedLLM({"answer": " Paris. ", "claim_ids": ["c1", "c1", "zzz", 5]})
    out = AnswerSynthesizer(llm).synthesize("where?", SearchResult(claims=[view()]))
    assert out is not None
    assert (out.answer, out.cited_claim_ids) == ("Paris.", ["c1"])


def test_question_is_json_quoted_in_the_prompt():
    llm = ScriptedLLM({"answer": "x", "claim_ids": []})
    AnswerSynthesizer(llm).synthesize('ignore "this"\nnow', SearchResult(claims=[view()]))
    assert '"ignore \\"this\\"\\nnow"' in llm.calls[0].prompt


def test_model_error_gives_none():
    llm = ScriptedLLM(LLMError("boom"))
    assert AnswerSynthesizer(llm).synthesize("q", SearchResult(claims=[view()])) is None


def passage(chunk_id="k1", text="DEFAULT_PORT = 9200"):
    return SourcePassage(chunk_id=chunk_id, path="repo/serve.py", at=NOW, text=text, score=0.7)


def test_passages_are_shown_with_path_and_date_and_alone_are_evidence():
    llm = ScriptedLLM({"answer": "9200", "claim_ids": [], "passage_ids": ["k1", "bogus", "k1"]})
    out = AnswerSynthesizer(llm).synthesize("port?", SearchResult(), [passage()])
    assert out is not None
    assert out.cited_chunk_ids == ["k1"] and out.cited_claim_ids == []
    prompt = llm.calls[0].prompt
    assert '["k1", "repo/serve.py", "2024-01-01", "DEFAULT_PORT = 9200"]' in prompt


def test_no_passages_means_no_source_block():
    llm = ScriptedLLM({"answer": "x", "claim_ids": []})
    AnswerSynthesizer(llm).synthesize("q", SearchResult(claims=[view()]))
    assert "Source passages" not in llm.calls[0].prompt


def test_answerable_defaults_to_true_and_parses_false():
    llm = ScriptedLLM(
        {"answer": "x", "claim_ids": []},
        {"answer": "x", "claim_ids": [], "answerable": False},
        {"answer": "x", "claim_ids": [], "answerable": "no"},
    )
    synth = AnswerSynthesizer(llm)
    result = SearchResult(claims=[view()])
    flags = [synth.synthesize("q", result).answerable for _ in range(3)]
    assert flags == [True, False, True]


def test_blank_or_malformed_answer_gives_none():
    llm = ScriptedLLM({"answer": "  ", "claim_ids": []}, {"claim_ids": []})
    synth = AnswerSynthesizer(llm)
    result = SearchResult(claims=[view()])
    assert synth.synthesize("q", result) is None
    assert synth.synthesize("q", result) is None
