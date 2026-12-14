import logging

import pytest

from agentmem.logging import configure_logging


@pytest.fixture(autouse=True)
def restore_logging():
    root, package = logging.getLogger(), logging.getLogger("agentmem")
    handlers, level = root.handlers[:], package.level
    yield
    root.handlers[:] = handlers
    package.setLevel(level)


def test_logs_go_to_stderr_only(capsys):
    configure_logging(1)
    logging.getLogger("agentmem.test").info("hello-info")
    logging.getLogger("thirdparty").warning("hello-warning")
    out, err = capsys.readouterr()
    assert out == ""
    assert "hello-info" in err
    assert "hello-warning" in err


def test_default_level_hides_info(capsys):
    configure_logging()
    logging.getLogger("agentmem.test").info("quiet")
    assert capsys.readouterr().err == ""


def test_repeated_configuration_does_not_duplicate(capsys):
    configure_logging()
    configure_logging()
    logging.getLogger("agentmem.test").warning("once")
    assert capsys.readouterr().err.count("once") == 1


@pytest.mark.parametrize("verbosity", [2, 3])
def test_debug_verbosity_writes_only_to_stderr_and_keeps_thirdparty_quiet(capsys, verbosity):
    configure_logging(verbosity)
    logging.getLogger("agentmem.test").debug("hello-debug")
    logging.getLogger("thirdparty").info("quiet-thirdparty")
    out, err = capsys.readouterr()
    assert out == ""
    assert "hello-debug" in err
    assert "quiet-thirdparty" not in err
