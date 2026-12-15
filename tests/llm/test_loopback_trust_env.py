import httpx
import pytest

from agentmem.config import ModelSettings, _is_loopback
from agentmem.llm.openai_compat import OpenAICompatibleClient
from agentmem.netutil import is_loopback_host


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


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "LOCALHOST",
        "localhost.",
        "127.0.0.1",
        "127.0.0.2",
        "127.255.255.254",
        "[::1]",
        "[0:0:0:0:0:0:0:1]",
        "[::ffff:127.0.0.1]",
        "[::FFFF:127.9.9.9]",
    ],
)
def test_every_loopback_form_disables_trust_env(host: str) -> None:
    """Every host form the helper (and so config) accepts must disable trust_env."""
    assert is_loopback_host(host), host
    base_url = f"http://{host}:8080/v1"
    assert _is_loopback(base_url), base_url
    client = OpenAICompatibleClient(ModelSettings(base_url=base_url), env={})
    try:
        assert client._http._trust_env is False
    finally:
        client._http.close()


def test_loopback_alias_disables_trust_env() -> None:
    client = OpenAICompatibleClient(ModelSettings(base_url="http://127.0.0.2:8080/v1"), env={})
    try:
        assert client._http._trust_env is False
    finally:
        client._http.close()
    assert isinstance(client._http, httpx.Client)


@pytest.mark.parametrize(
    "host",
    [
        "LOCALHOST",
        "localhost.",
        "127.255.255.254",
        "[::ffff:127.9.9.9]",
        "localhost.evil.com",
        "169.254.1.1",
        "[::ffff:10.0.0.1]",
    ],
)
def test_agreement_on_more_hosts(host: str) -> None:
    """Whatever the config check accepts as loopback, the client must not proxy around."""
    base_url = f"http://{host}:8080/v1"
    settings = ModelSettings(base_url=base_url)
    loopback = _is_loopback(settings.base_url)
    client = OpenAICompatibleClient(settings, env={})
    try:
        assert client._http._trust_env is (not loopback)
        if loopback:
            assert client._http._trust_env is False
    finally:
        client._http.close()
