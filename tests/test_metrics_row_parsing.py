"""M2 pin (2026-12-17): metrics.jsonl rows parse defensively.

A non-numeric `generation` / `best_fitness` / `reward_*` value used to
raise ValueError out of TrainingDashboardWindow._reload_metrics or
MetricsWindow._refresh -- both QTimer slots -- and PyQt6 killed the whole
app (the trainer runs in-process). Both windows now share
parse_metric_row: a malformed row is skipped with a ONE-TIME warning
and never raises. All-or-nothing per row, so per-series lists stay
aligned. Pure-function test -- no widgets.
"""
from __future__ import annotations

import json
import logging

import pytest

pytest.importorskip("pyqtgraph")  # training_dashboard imports pyqtgraph

from src.gui.training_dashboard import parse_metric_row


def _reset_warning_flag() -> None:
    import src.gui.training_dashboard as td
    td._MALFORMED_ROW_WARNED = False


@pytest.fixture(autouse=True)
def _fresh_warning_state():
    _reset_warning_flag()
    yield
    _reset_warning_flag()


def test_valid_row_is_fully_coerced() -> None:
    raw = {
        "generation": 7,
        "best_fitness": 12.5,
        "avg_fitness": 3,
        "success_rate": 0.25,
        "depth_scalar": 4,
        "reward_forward": 1.5,
        "reward_death": "-0.25",
        "stage": "1-2",           # non-numeric extras ride along in raw
        "episodes": 42,
    }
    parsed = parse_metric_row(json.dumps(raw))
    assert parsed is not None
    row, raw_out = parsed
    assert row["generation"] == 7
    assert row["best_fitness"] == 12.5
    assert row["avg_fitness"] == 3.0
    assert row["reward_signals"] == {"forward": 1.5, "death": -0.25}
    # Raw dict preserved for header fields the coerced row omits.
    assert raw_out["stage"] == "1-2"
    assert raw_out["episodes"] == 42
    # Absent PPO/WM stats parse as NaN (broken curve, not a fake zero).
    import math
    assert math.isnan(row["ppo_loss"])


@pytest.mark.parametrize("bad", [
    '{"generation": "abc", "best_fitness": 1.0}',      # non-numeric generation
    '{"generation": 1, "best_fitness": "lots"}',       # non-numeric fitness
    '{"generation": 1, "reward_forward": [1, 2]}',     # non-numeric reward_*
    'not json at all',                                  # torn / corrupted line
    '[1, 2, 3]',                                        # JSON but not an object
])
def test_malformed_rows_return_none_and_never_raise(bad: str) -> None:
    assert parse_metric_row(bad) is None


def test_warning_fires_once_per_process(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="src.gui.training_dashboard"):
        parse_metric_row('{"generation": "abc"}')
        parse_metric_row('{"generation": "def"}')
        parse_metric_row('{"best_fitness": "lots"}')
    warns = [r for r in caplog.records if "malformed row" in r.message]
    assert len(warns) == 1, "one-time warning, not one per bad row"


def test_blank_lines_pass_silently() -> None:
    # Whitespace-only lines are routine (torn final write); they must
    # not consume the one-time warning or log anything.
    assert parse_metric_row("   \n") is None
