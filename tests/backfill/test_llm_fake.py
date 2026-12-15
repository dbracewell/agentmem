import pytest

from agentmem.llm.base import LLMError, LLMReplyError
from agentmem.llm.fake import ScriptedLLM


def test_answers_in_order_and_records_calls():
    llm = ScriptedLLM("one", {"k": 1}, model_id="m")
    assert llm.model_id == "m"
    assert llm.complete("p1", max_tokens=5) == "one"
    assert llm.complete_json("p2", {"type": "object"}) == {"k": 1}
    assert llm.prompts == ["p1", "p2"]
    assert llm.calls[0].schema is None
    assert llm.calls[0].max_tokens == 5
    assert llm.calls[1].schema == {"type": "object"}
    assert llm.pending == 0


def test_queue_adds_results_and_string_replies_are_parsed_as_json():
    llm = ScriptedLLM()
    llm.queue('{"a": 2}', "garbage")
    assert llm.pending == 2
    assert llm.complete_json("p", {}) == {"a": 2}
    with pytest.raises(LLMReplyError):
        llm.complete_json("p", {})


def test_queued_exception_is_raised():
    llm = ScriptedLLM(LLMError("down"))
    with pytest.raises(LLMError, match="down"):
        llm.complete("p")


def test_empty_script_fails_loudly_and_complete_needs_a_string():
    with pytest.raises(AssertionError, match="no queued result"):
        ScriptedLLM().complete("p")
    with pytest.raises(TypeError):
        ScriptedLLM({"a": 1}).complete("p")


def test_returned_dicts_are_copies():
    reply = {"a": [1]}
    llm = ScriptedLLM(reply)
    llm.complete_json("p", {})["a"].append(2)
    assert reply == {"a": [1]}
