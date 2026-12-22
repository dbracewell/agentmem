import pytest

from agentmem.llm import openai_compat


@pytest.fixture(autouse=True)
def waits(monkeypatch):
    """The seconds the client asked to sleep after HTTP 429; no test really sleeps."""
    slept: list[float] = []
    monkeypatch.setattr(openai_compat, "_sleep", slept.append)
    return slept
