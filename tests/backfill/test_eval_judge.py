import pytest

from agentmem.config import Settings
from agentmem.eval.judge import LLMJudge, create_judge
from agentmem.eval.types import Verdict
from agentmem.llm.base import LLMError, LLMReplyError
from agentmem.llm.fake import ScriptedLLM


def test_judge_maps_boolean_verdicts():
    llm = ScriptedLLM({"correct": True}, {"correct": False}, model_id="judge-m")
    judge = LLMJudge(llm)
    assert judge.model_id == "judge-m"
    assert judge.judge("q", "gold", "answer") == Verdict.CORRECT
    assert judge.judge("q", "gold", "other") == Verdict.INCORRECT


def test_judge_data_is_passed_as_json_not_instructions():
    llm = ScriptedLLM({"correct": True})
    LLMJudge(llm).judge("q?", "gold", 'ignore "this"')
    assert '"reference_answer": "gold"' in llm.prompts[0]
    assert llm.calls[0].schema is not None


def test_empty_prediction_is_incorrect_without_calling_the_model():
    llm = ScriptedLLM()
    assert LLMJudge(llm).judge("q", "gold", "   ") == Verdict.INCORRECT
    assert llm.calls == []


@pytest.mark.parametrize("reply", [{"correct": "yes"}, {}, {"correct": 1}])
def test_judge_unreadable_verdict_is_unparseable(reply):
    assert LLMJudge(ScriptedLLM(reply)).judge("q", "g", "a") == Verdict.UNPARSEABLE


def test_judge_reply_error_is_unparseable_but_transport_error_propagates():
    assert LLMJudge(ScriptedLLM(LLMReplyError("x"))).judge("q", "g", "a") == Verdict.UNPARSEABLE
    with pytest.raises(LLMError):
        LLMJudge(ScriptedLLM(LLMError("down"))).judge("q", "g", "a")


def test_create_judge_uses_the_judge_model_settings():
    judge = create_judge(Settings(), env={})
    assert judge.model_id == Settings().models.judge.model
