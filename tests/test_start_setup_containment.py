"""M3 pin (2026-12-17): Start-button setup failures are contained.

The _on_start setup block (grid construction, highlight-recorder dir,
checkpoint-dir mkdir, dashboard/pyqtgraph construction) used to run
bare -- one failure escaped the Start button's Qt slot and aborted the
whole app, the only uncontained path in the file. Now it routes through
_report_window_error and reverts the buttons, same as every other
failure surface.

Fake-self pattern (per tests/test_gui_trainer_crash_surface.py): no
real widgets; the heavy constructors are monkeypatched to raise.
"""
from __future__ import annotations

import os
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


@pytest.fixture
def no_dialog(monkeypatch):
    """Keep _report_window_error off a blocking modal QMessageBox --
    force the status-line fallback instead."""

    def _boom(*a, **k):
        raise RuntimeError("no dialogs in tests")

    monkeypatch.setattr("PyQt6.QtWidgets.QMessageBox.critical", _boom)


def test_grid_construction_failure_is_contained(monkeypatch, tmp_path, no_dialog):
    # chdir so the real HighlightRecorder / derive_checkpoint_dir mkdirs
    # land in tmp_path, not the repo root.
    monkeypatch.chdir(tmp_path)
    deferred: list = []

    class _FakeQTimer:
        @staticmethod
        def singleShot(_delay, fn):
            deferred.append(fn)

    monkeypatch.setattr(gui_main, "QTimer", _FakeQTimer)

    def _boom_grid(*a, **k):
        raise OSError("simulated grid blow-up")

    monkeypatch.setattr(gui_main, "EmulatorGrid", _boom_grid)

    profile = tmp_path / "profile.yaml"
    profile.write_text("name: TestGame\n")

    finalized: list[bool] = []
    status: list[str] = []
    fake = types.SimpleNamespace(
        training_thread=None,
        _stop_event=None,
        control_queue=None,
        metrics_timer=None,
        narrator_timer=None,
        _ingest_timer=None,
        grid_window=None,
        dashboard_window=None,
        highlight_recorder=None,
        _dashboard_config=None,
        main_window=types.SimpleNamespace(_show_status=status.append),
        _finalize_stop=lambda: finalized.append(True),
        _revert_ignored_start=lambda: None,
    )

    fake._report_window_error = types.MethodType(
        gui_main.AppController._report_window_error, fake)

    gui_main.AppController._on_start(
        fake,
        {
            "num_instances": 2,
            "profile_path": str(profile),
            "rom_path": "unused.nes",
        },
    )

    # The error surfaced through the status line (dialog fallback), the
    # session state was finalized so Start is pressable again, and the
    # button revert is deferred to the next event-loop iteration.
    assert finalized == [True]
    assert any("Cannot start training" in s for s in status)
    assert any("OSError" in s for s in status)
    assert len(deferred) == 1


def test_dashboard_failure_after_grid_closes_the_grid(monkeypatch, tmp_path, no_dialog):
    """A dashboard/pyqtgraph blow-up must not strand the already-shown
    grid window."""
    monkeypatch.chdir(tmp_path)
    deferred: list = []

    class _FakeQTimer:
        @staticmethod
        def singleShot(_delay, fn):
            deferred.append(fn)

    monkeypatch.setattr(gui_main, "QTimer", _FakeQTimer)

    closed: list[str] = []

    class _FakeGrid:
        def __init__(self, num_instances):
            self.num_instances = num_instances

        def set_frame_provider(self, p):
            pass

        def show(self):
            pass

        def close(self):
            closed.append("grid")

    class _BoomDashboard:
        def __init__(self, **kw):
            raise RuntimeError("pyqtgraph exploded")

    monkeypatch.setattr(gui_main, "EmulatorGrid", _FakeGrid)
    monkeypatch.setattr(gui_main, "TrainingDashboardWindow", _BoomDashboard)

    profile = tmp_path / "profile.yaml"
    profile.write_text("name: TestGame\n")

    finalized: list[bool] = []
    status: list[str] = []
    fake = types.SimpleNamespace(
        training_thread=None,
        _stop_event=None,
        control_queue=None,
        metrics_timer=None,
        narrator_timer=None,
        _ingest_timer=None,
        grid_window=None,
        dashboard_window=None,
        highlight_recorder=None,
        _dashboard_config=None,
        main_window=types.SimpleNamespace(_show_status=status.append),
        _finalize_stop=lambda: finalized.append(True),
        _revert_ignored_start=lambda: None,
    )

    fake._report_window_error = types.MethodType(
        gui_main.AppController._report_window_error, fake)

    gui_main.AppController._on_start(
        fake,
        {
            "num_instances": 1,
            "profile_path": str(profile),
            "rom_path": "unused.nes",
        },
    )

    assert closed == ["grid"], "partially-built grid must be closed, not orphaned"
    assert finalized == [True]
    assert any("RuntimeError" in s for s in status)
    assert fake.grid_window is None
