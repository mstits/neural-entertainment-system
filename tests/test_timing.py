"""Tests for the per-generation timing accumulator."""

from __future__ import annotations

from types import SimpleNamespace

from src.training import timing

from src.training.timing import GenTimer


def _clock(monkeypatch, *milliseconds):
    ticks = iter(ms * 1_000_000 for ms in milliseconds)
    monkeypatch.setattr(timing, "time", SimpleNamespace(perf_counter_ns=ticks.__next__))


def test_section_accumulates_across_calls(monkeypatch) -> None:
    _clock(monkeypatch, 0, 20, 100, 127)
    t = GenTimer()
    with t.section("foo"):
        pass
    with t.section("foo"):
        pass
    assert t.snapshot() == {"timing_foo_ms": 47.0}


def test_reset_clears_accumulators(monkeypatch) -> None:
    _clock(monkeypatch, 0, 5)
    t = GenTimer()
    with t.section("a"):
        pass
    assert t.snapshot() == {"timing_a_ms": 5.0}
    t.reset()
    assert t.snapshot() == {}


def test_add_records_manual_duration() -> None:
    t = GenTimer()
    t.add("raw", 5_000_000)  # 5 ms in ns
    snap = t.snapshot()
    assert "timing_raw_ms" in snap
    assert abs(snap["timing_raw_ms"] - 5.0) < 0.01


def test_multiple_sections_independent(monkeypatch) -> None:
    _clock(monkeypatch, 5, 15, 20, 40)
    t = GenTimer()
    with t.section("x"):
        pass
    with t.section("y"):
        pass
    assert t.snapshot() == {"timing_x_ms": 10.0, "timing_y_ms": 20.0}
