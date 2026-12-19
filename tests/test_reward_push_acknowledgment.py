"""M4 pin (2026-12-17): queue pushes carry a real acknowledgment.

The trainer's reward_queue and audio_queue are maxsize=32; the old
_push callbacks swallowed queue.Full and PASSED while the windows went
on claiming "sent: ..." -- a silently dropped reward update mid-tuning.
Pins, without constructing any real window (offscreen QApplication
guard per tests/test_grid_paint_budget.py):

1. AppController._push_reward_updates / _push_audio_update return
   False when the queue is full, True when delivered.
2. RewardTuningWindow._emit_changes says NOT delivered on a False
   return, keeps the updates pending for retry, and only claims
   "sent" on a real delivery.
"""
from __future__ import annotations

import os
import queue
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication  # noqa: E402

_app = QApplication.instance() or QApplication([])

from src.gui import main as gui_main  # noqa: E402
from src.gui.reward_tuning_window import RewardTuningWindow  # noqa: E402


def _controller_stub(queue_maxsize: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        _active_profile_weights={},
        reward_queue=queue.Queue(maxsize=queue_maxsize),
        audio_queue=queue.Queue(maxsize=queue_maxsize),
    )


def test_reward_push_returns_false_when_queue_full() -> None:
    fake = _controller_stub(queue_maxsize=1)
    assert gui_main.AppController._push_reward_updates(fake, {"motion": 1.0}) is True
    assert gui_main.AppController._push_reward_updates(fake, {"motion": 2.0}) is False


def test_reward_push_false_when_session_gone() -> None:
    fake = _controller_stub(4)
    fake.reward_queue = None
    assert gui_main.AppController._push_reward_updates(fake, {"motion": 1.0}) is False


def test_audio_push_returns_false_when_queue_full() -> None:
    fake = _controller_stub(queue_maxsize=1)
    assert gui_main.AppController._push_audio_update(fake, {"volume": 0.5}) is True
    assert gui_main.AppController._push_audio_update(fake, {"volume": 0.6}) is False


class _StatusLabelStub:
    def __init__(self) -> None:
        self.text = None

    def setText(self, s: str) -> None:
        self.text = s


def _tuning_stub(on_change) -> RewardTuningWindow:
    win = RewardTuningWindow.__new__(RewardTuningWindow)
    win._pending = {"motion": 0.5}
    win._on_change = on_change
    win.status_label = _StatusLabelStub()
    return win


def test_emit_changes_reports_not_delivered_and_keeps_pending() -> None:
    pushes: list[dict] = []

    def _on_change(updates: dict) -> bool:
        pushes.append(updates)
        return False  # queue full

    win = _tuning_stub(_on_change)
    win._emit_changes()
    assert win.status_label.text is not None
    assert "NOT delivered" in win.status_label.text
    assert "sent" not in win.status_label.text.split("NOT")[0]
    # The dropped updates stay pending so the next control change retries.
    assert win._pending == {"motion": 0.5}


def test_emit_changes_claims_sent_only_on_delivery() -> None:
    win = _tuning_stub(lambda updates: True)
    win._emit_changes()
    assert win.status_label.text is not None
    assert win.status_label.text.startswith("sent:")
    assert win._pending == {}


def test_emit_changes_treats_none_callback_as_delivered() -> None:
    # Legacy on_change callbacks (predating the bool contract) return
    # None; those must not be labelled a failure.
    win = _tuning_stub(lambda updates: None)
    win._emit_changes()
    assert win.status_label.text.startswith("sent:")
