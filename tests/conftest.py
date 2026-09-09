"""Put the repo root on sys.path so `import src...` works in pytest."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def pytest_addoption(parser):
    """Custom flags shared across test files."""
    parser.addoption(
        "--update-golden",
        action="store_true",
        default=False,
        help="Refresh golden files (backtest, etc.) from the current run.",
    )


def pytest_configure(config):
    """Register custom markers so they don't emit warnings."""
    config.addinivalue_line(
        "markers", "soak: long-running stability test — excluded by default."
    )
    config.addinivalue_line(
        "markers",
        "slow: slow test (real-emulator runs / soak). Opt out with "
        "`-m 'not slow'` for the fast inner loop.",
    )


def pytest_sessionstart(session):
    """Refuse to start the suite while a registered run holds the box.

    A full pytest run is one of the heavy jobs the box lock exists to
    keep off a machine that is already solving. The lock lives outside
    every checkout, so this refuses in a scratch clone as well as on the
    live tree. See src/utils/box_lock.py.
    """
    from src.utils import box_lock

    held = box_lock.refuse_if_held(me="pytest")
    if held is not None:
        pytest.exit(
            box_lock.describe(held)
            + "; the suite does not run while the box is held",
            returncode=3,
        )
