import pytest

from agentmem.llm.base import LLMClient, LLMError, LLMReplyError, parse_json_object
from agentmem.llm.fake import ScriptedLLM


def test_parse_json_object_accepts_an_object():
    assert parse_json_object('{"a": 1}') == {"a": 1}


@pytest.mark.parametrize("text", ["not json", "[1, 2]", '"x"', "", "[" * 100000])
def test_parse_json_object_rejects_everything_else(text):
    with pytest.raises(LLMReplyError):
        parse_json_object(text)


def test_reply_error_is_an_llm_error():
    assert issubclass(LLMReplyError, LLMError)


def test_scripted_llm_satisfies_the_protocol():
    assert isinstance(ScriptedLLM(), LLMClient)
