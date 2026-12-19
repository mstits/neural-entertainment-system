"""H4 pin (2026-12-17): a failed genome load must NEUTRALIZE first.

The old _load_selected caught the RuntimeError, set a status label,
and returned -- leaving self.net holding the PREVIOUS genome's weights
and self._coreml_policy the previous policy. Genome #0 kept playing
under genome #7's label, and the next _tick_step overwrote the status.

Driven WITHOUT full widget construction: the window object is built
with `__new__` and its collaborators are real-or-stub attributes
(same pattern as test_char_curriculum_glue.py / test_nespy_adapter.py).
The offscreen QApplication guard matches tests/test_grid_paint_budget.py
so the sip wrapper can exist under pytest; no window is ever shown.
What this can't cover and the manual checklist must: that the paused
tile actually freezes on screen.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PyQt6")
pytest.importorskip("torch")

from PyQt6.QtWidgets import QApplication  # noqa: E402

_app = QApplication.instance() or QApplication([])

from src.gui.replay_window import ReplayWindow  # noqa: E402
from src.models.policy_network import PolicyNetwork  # noqa: E402


def _window() -> ReplayWindow:
    rw = ReplayWindow.__new__(ReplayWindow)
    rw.action_space = [["right"], []]
    rw._genomes = [
        {"genome_id": "bad", "fitness": 1.0, "state_dict": {}},
        {"genome_id": "good", "fitness": 0.5, "state_dict": None},
    ]
    rw._selected_idx = 0
    rw._checkpoint_path = None  # skip the Core ML export path entirely
    rw.device = torch.device("cpu")
    rw.net = PolicyNetwork(num_actions=2)
    rw._coreml_policy = "stale-policy-sentinel"
    rw.status_label = types.SimpleNamespace(setText=lambda text: None)
    return rw


def test_failed_load_neutralizes_before_return() -> None:
    rw = _window()
    # state_dict={} with strict=True raises RuntimeError (missing keys)
    # -- the exact exception type an arch mismatch raises.
    rw._load_selected()
    assert rw.net is None, "failed load must neutralize self.net, not keep stale weights"
    assert rw._coreml_policy is None, "failed load must drop the stale Core ML policy"


def test_tick_refuses_to_step_without_a_net() -> None:
    rw = _window()
    rw._load_selected()  # neutralizes
    assert rw.net is None
    rw._paused = False
    stops: list[bool] = []
    rw._timer = types.SimpleNamespace(stop=lambda: stops.append(True))
    btn_text: list[str] = []
    rw.pause_btn = types.SimpleNamespace(setText=btn_text.append)
    rw._tick()
    assert stops == [True], "_tick must stop the timer when no net is loaded"
    assert rw._paused is True
    assert btn_text and "No policy" in btn_text[0]


def test_genome_change_does_not_unpause_after_failed_load() -> None:
    rw = _window()
    rw._load_selected()  # genome 0 fails -> neutralized
    rw._paused = True

    # A good genome's state_dict for the rebuild path.
    good = PolicyNetwork(num_actions=2)
    rw._genomes[1]["state_dict"] = good.state_dict()

    # While still broken (net None), a genome change must NOT un-pause.
    # Simulate by pointing at the failing genome again first:
    rw._selected_idx = 0
    rw._load_selected()
    assert rw.net is None

    resets: list[bool] = []
    rw._reset_episode = lambda: resets.append(True)
    rw._on_genome_changed(0)
    assert resets == [], "must not _reset_episode (un-pause) with no loaded policy"
    assert rw._paused is True


def test_genome_change_after_failure_rebuilds_and_loads() -> None:
    rw = _window()
    rw._load_selected()  # fails -> net None
    good = PolicyNetwork(num_actions=2)
    rw._genomes[1]["state_dict"] = good.state_dict()
    rw.status_label = types.SimpleNamespace(setText=lambda s: None)
    resets: list[bool] = []
    rw._reset_episode = lambda: resets.append(True)
    rw._on_genome_changed(1)
    assert rw.net is not None, "a successful later pick must rebuild self.net"
    assert resets == [True], "a loaded policy resumes the normal reset path"
