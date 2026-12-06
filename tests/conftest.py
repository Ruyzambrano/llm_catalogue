import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


import logging

import pytest


@pytest.fixture(autouse=True)
def restore_package_logger():
    """Restores the ``llm_catalogue`` logger after every test.

    ``scraper.main()`` configures that logger for a command-line run --
    it swaps the NullHandler for a stderr handler and stops propagation.
    That's correct for a program and wrong to leave behind for the next
    test, which may be asserting on records via ``caplog`` (which listens
    at the root logger and so needs propagation intact).
    """
    logger = logging.getLogger("llm_catalogue")
    handlers, level, propagate = list(logger.handlers), logger.level, logger.propagate
    try:
        yield
    finally:
        logger.handlers = handlers
        logger.setLevel(level)
        logger.propagate = propagate
