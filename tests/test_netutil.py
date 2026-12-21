import pytest

from agentmem.netutil import is_loopback_host


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "LOCALHOST",
        "127.0.0.1",
        "127.0.0.2",
        "::1",
        "[::1]",
        "0:0:0:0:0:0:0:1",
        "::ffff:127.0.0.1",
    ],
)
def test_loopback(host: str) -> None:
    assert is_loopback_host(host)


@pytest.mark.parametrize(
    "host",
    [
        "127.255.255.254",  # every address in 127.0.0.0/8 is loopback
        "0:0:0:0:0:0:0:1",
        "[0:0:0:0:0:0:0:1]",
        "::FFFF:127.0.0.1",  # upper-case hex
        "::1%lo",  # IPv6 zone id is ignored
        "::1%lo0",
        "[::1%lo0]",
        "localhost.",  # trailing dot is the same DNS name
        "LOCALHOST.",  # trailing dot
        " 127.0.0.1 ",  # surrounding whitespace
    ],
)
def test_loopback_extra_forms(host: str) -> None:
    assert is_loopback_host(host)


@pytest.mark.parametrize(
    "host", ["example.com", "10.0.0.1", "::ffff:10.0.0.1", "", "localhost.evil.com"]
)
def test_not_loopback(host: str) -> None:
    assert not is_loopback_host(host)


@pytest.mark.parametrize(
    "host",
    [
        "169.254.1.1",  # link-local, not loopback
        "::ffff:127.0.0.1.evil.com",
        "127.0.0.1.evil.com",
        ".",
        "0x7f000001",  # not accepted by ipaddress, so not trusted as loopback
        "localhost%evil.com",  # zones apply to IPv6 literals only
        "127.0.0.1%lo0",
        "::1%",  # empty zone
        "[[::1]]",  # exactly one bracket pair is stripped
        "[::1",
        "::1]",
    ],
)
def test_not_loopback_extra_forms(host: str) -> None:
    assert not is_loopback_host(host)
