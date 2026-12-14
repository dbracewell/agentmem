"""Logging setup. Logs go to stderr only: stdout is the MCP channel in ``serve``."""

import logging
import sys

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_HANDLER_NAME = "agentmem-stderr"


def configure_logging(verbosity: int = 0) -> None:
    """Attach one stderr handler to the root logger. Safe to call repeatedly.

    ``verbosity`` sets the level of the ``agentmem`` loggers: 0 warnings, 1 info, 2+ debug.
    Third-party loggers keep their own levels.
    """
    root = logging.getLogger()
    for old in [h for h in root.handlers if h.get_name() == _HANDLER_NAME]:
        root.removeHandler(old)
    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(handler)
    levels = [logging.WARNING, logging.INFO, logging.DEBUG]
    logging.getLogger("agentmem").setLevel(levels[max(0, min(verbosity, 2))])
