"""WorkerDebug dump writes must never crash the worker (worker_debug.py).

Every write in `_write_bundle` is wrapped under the documented
invariant -- diagnostics must never crash the worker they're trying to
diagnose. The dump-dir `mkdir` and the `meta.json` write are held to
the same bar: a full or unwritable dump dir must cost a diagnostic,
never the rollout.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.diagnostics.worker_debug import WorkerDebug  # noqa: E402


@pytest.fixture
def debug(tmp_path, monkeypatch):
    monkeypatch.setenv("NES_DEBUG", "1")
    monkeypatch.setenv("NES_DEBUG_DIR", str(tmp_path / "dbg"))
    wd = WorkerDebug.maybe(3, game="zelda")
    assert wd is not None
    return wd


def test_an_unwritable_dump_dir_does_not_crash_on_step(debug, monkeypatch):
    """A corrupt frame on a full disk dumps a bundle; if the dump
    itself cannot be created, on_step must return normally anyway --
    the worker's rollout is the thing being protected.

    Revert-verify: removing the try/except around the `out.mkdir`
    makes this test fail with OSError out of on_step; restored, it
    passes.
    """
    import pathlib

    def broken_mkdir(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(pathlib.Path, "mkdir", broken_mkdir)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)  # 100% black → corrupt dump
    debug.on_step(0x10, b"\x00" * 8, frame)  # must not raise


def test_an_unwritable_meta_json_does_not_crash_on_step(debug, monkeypatch):
    """The meta.json write was the last unwrapped file operation in
    the bundle; it is held to the same invariant as the sibling
    frame/ram/actions writes.

    Revert-verify: removing the try/except around the meta.json open
    makes this test fail with OSError out of on_step; restored, it
    passes.
    """
    real_open = open

    def broken_open(file, *args, **kwargs):
        if str(file).endswith("meta.json"):
            raise OSError(28, "No space left on device")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", broken_open)
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    debug.on_step(0x10, b"\x00" * 8, frame)  # must not raise
