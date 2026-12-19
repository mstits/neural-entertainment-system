"""AUTHORED STATICALLY 2026-12-18 — run before merge.

Pins emit_episode()'s contained-failure behavior
(src/training/metrics_sink.py, the 2026-12-17 audit fix): the method
used to be a bare `json.dumps` mid-rollout — one non-serializable value
in the episode dict aborted the whole call. It must now behave like
emit(): the drop is logged with the reason, nothing is appended, and
the sink keeps working for the next (serializable) episode.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from src.training.metrics_sink import MetricsSink


def _sink(tmp_path: Path) -> MetricsSink:
    return MetricsSink(
        metrics_path=tmp_path / "metrics.jsonl",
        tb_log_dir=tmp_path / "tb",
        tb_enabled=False,  # skip torch.utils.tensorboard import
    )


def test_emit_episode_contained_on_nonserializable_value(
        tmp_path: Path, caplog) -> None:
    """A non-JSON-serializable field must not abort emit_episode(): the
    drop is logged, no partial line lands, and the call returns
    normally."""
    sink = _sink(tmp_path)
    with caplog.at_level(logging.WARNING):
        sink.emit_episode(
            generation=0, worker_id=1,
            unserializable=object(),      # would raise TypeError pre-fix
        )

    # Nothing was appended — episodes.jsonl was never even created.
    assert not (tmp_path / "episodes.jsonl").exists()

    # The drop is logged with the reason, naming the surface.
    warnings = [
        r for r in caplog.records
        if r.levelno == logging.WARNING
        and "not JSON-serializable" in r.getMessage()
        and "episode" in r.getMessage()
    ]
    assert warnings, "emit_episode() dropped a row without logging why"


def test_sink_still_emits_after_a_dropped_episode(tmp_path: Path) -> None:
    """Sink state stays consistent: after a contained drop, the next
    serializable episode still lands with the usual stamps."""
    sink = _sink(tmp_path)
    sink.emit_episode(generation=0, worker_id=0, unserializable=object())
    sink.emit_episode(
        generation=1, worker_id=2, episode_return=7.5, episode_length=31,
    )

    lines = (tmp_path / "episodes.jsonl").read_text().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["generation"] == 1
    assert row["worker_id"] == 2
    assert row["episode_return"] == 7.5
    assert row["episode_length"] == 31
    assert "timestamp" in row
    assert row["schema_version"] == 1
    # metrics.jsonl is untouched — emit_episode() never writes there.
    assert not (tmp_path / "metrics.jsonl").exists()


def test_emit_episode_serializable_payload_still_emits(tmp_path: Path) -> None:
    """Control: a fully serializable episode dict is appended verbatim
    plus the timestamp/schema stamps — the guard must not eat good
    rows."""
    sink = _sink(tmp_path)
    sink.emit_episode(
        generation=3, worker_id=1, episode_return=12.5, episode_length=44,
        final_x=680, env_done=False, reward_done=True,
    )
    lines = (tmp_path / "episodes.jsonl").read_text().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["final_x"] == 680
    assert row["env_done"] is False
    assert row["reward_done"] is True
