"""VideoWriter (src/utils/video.py) close() failure surfacing.

`write()` already refuses to fail silently -- a write error logs a
warning and disables the writer. `close()` used to swallow the same
class of failure with a bare `except Exception: pass`, which left a
truncated, unplayable MP4 on disk while `_frames_written` still
reported success.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.video import VideoWriter  # noqa: E402


def test_a_close_failure_is_surfaced_not_swallowed(tmp_path, caplog):
    """A failed final MP4 flush means the file on disk is NOT the
    episode the frame count advertises. The failure must fire the same
    warning path `write()` uses, and be recordable on the object so a
    caller can check it.

    Revert-verify: restoring the bare `except Exception: pass` in
    `close()` makes this test fail -- no warning, no recorded error;
    restored, both fire.
    """
    w = VideoWriter(tmp_path / "episode.mp4")

    class _Writer:
        def close(self):
            raise RuntimeError("ffmpeg flush failed")

    w._writer = _Writer()  # non-None, so close() takes the close path
    w._frames_written = 120

    import logging
    with caplog.at_level(logging.WARNING, logger="src.utils.video"):
        w.close()

    assert any("close failed" in r.getMessage() for r in caplog.records), (
        "a failed final flush must log a warning, not vanish: the MP4 "
        "on disk is truncated while frames_written says 120")
    assert w.close_error is not None, (
        "the failure must be surfaceable on the object, so a caller "
        "can tell a clean close from a truncated file")
    assert isinstance(w.close_error, RuntimeError)
    assert w._writer is None, "close must still detach the writer"


def test_a_clean_close_records_no_error(tmp_path):
    w = VideoWriter(tmp_path / "episode.mp4")
    w.close()
    assert w.close_error is None
