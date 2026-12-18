from datetime import UTC, datetime

from agentmem.llm.base import LLMError
from agentmem.llm.fake import ScriptedLLM
from agentmem.models import ClaimStatus, ClaimView, SearchResult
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


def test_blank_or_malformed_answer_gives_none():
    llm = ScriptedLLM({"answer": "  ", "claim_ids": []}, {"claim_ids": []})
    synth = AnswerSynthesizer(llm)
    result = SearchResult(claims=[view()])
    assert synth.synthesize("q", result) is None
    assert synth.synthesize("q", result) is None
