import logging

import pytest

from agentmem.logging import configure_logging


@pytest.fixture
def restore_logging():
    root, package = logging.getLogger(), logging.getLogger("agentmem")
    handlers, level = root.handlers[:], package.level
    yield
    root.handlers[:] = handlers
    package.setLevel(level)


@pytest.mark.parametrize(
    ("verbosity", "level"),
    [
        (0, logging.WARNING),
        (1, logging.INFO),
        (2, logging.DEBUG),
        (9, logging.DEBUG),
        (-3, logging.WARNING),
    ],
)
def test_verbosity_sets_package_level(restore_logging, verbosity, level):
    configure_logging(verbosity)
    assert logging.getLogger("agentmem").level == level


def test_repeated_calls_keep_one_handler(restore_logging):
    configure_logging(0)
    configure_logging(1)
    ours = [h for h in logging.getLogger().handlers if h.get_name() == "agentmem-stderr"]
    assert len(ours) == 1


def test_logs_go_to_stderr_only(restore_logging, capsys):
    configure_logging(1)
    logging.getLogger("agentmem.test").info("hello")
    captured = capsys.readouterr()
    assert "hello" in captured.err
    assert captured.out == ""
