import httpx
import pytest

from agentmem.config import ModelSettings, _is_loopback
from agentmem.llm.openai_compat import OpenAICompatibleClient


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "127.0.0.1",
        "127.0.0.2",
        "[::1]",
        "[0:0:0:0:0:0:0:1]",
        "[::ffff:127.0.0.1]",
        "example.com",
    ],
)
def test_client_and_config_agree(host: str) -> None:
    base_url = f"http://{host}:8080/v1"
    client = OpenAICompatibleClient(ModelSettings(base_url=base_url), env={})
    try:
        assert client._http._trust_env is (not _is_loopback(base_url))
    finally:
        client._http.close()


def test_loopback_alias_disables_trust_env() -> None:
    client = OpenAICompatibleClient(ModelSettings(base_url="http://127.0.0.2:8080/v1"), env={})
    try:
        assert client._http._trust_env is False
    finally:
        client._http.close()
    assert isinstance(client._http, httpx.Client)
