"""scripts/bench_emulator_phases.py: the replicated phase split (BL-54).

decompose and format_report are pure and are fed hand-built samples
whose per-config means solve to round per-frame costs (A = 1 ms,
B = 1 ms per frame at steps=1), so every expected interval below is
derived by hand from the propagation formulas in decompose's docstring.
main() is driven with a bench_single_env stand-in so the exit code on a
failed cross-check is proven without an emulator.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.bench_emulator_phases as bep  # noqa: E402

# Five samples per config, steps=1 so ms total is ms/step. Means 2, 17
# and 64 ms/step solve to A = (17 - 2) / 15 = 1 ms and B = 2 - 1 = 1 ms,
# and the predicted fs=64 cost 63 A + B = 64 matches the measured mean.
T1 = [2.0, 2.1, 1.9, 2.0, 2.0]      # sd 0.070711, se 0.031623
T16 = [17.0, 17.5, 16.5, 17.0, 17.0]  # sd 0.353553, se 0.158114
T64 = [64.0, 64.4, 63.6, 64.0, 64.0]  # sd 0.282843, se 0.126491


def test_split_carries_an_interval_from_five_runs():
    r = bep.decompose(T1, T16, T64, steps=1)
    assert r["fs1"]["n_reps"] == 5 and r["df"] == 4
    assert r["t_quantile"] == pytest.approx(2.776)
    assert r["a_us"]["mean"] == pytest.approx(1000.0)
    assert r["b_us"]["mean"] == pytest.approx(1000.0)
    # a_var = (se16^2 + se1^2) / 225 = 0.026 / 225; half = 2.776 * sqrt.
    assert r["a_us"]["half"] == pytest.approx(29.84, abs=0.01)
    # b_var = (256 se1^2 + se16^2) / 225 = 0.281 / 225.
    assert r["b_us"]["half"] == pytest.approx(98.10, abs=0.01)
    assert r["pixel_pct"]["mean"] == pytest.approx(100.0 / 17.0)
    assert r["pixel_pct"]["half"] > 0
    assert r["check"]["predicted_ms"] == pytest.approx(64.0)
    assert r["check"]["gap_ms"] == pytest.approx(0.0)
    assert r["check"]["tolerance_ms"] == pytest.approx(1.868, abs=0.001)
    assert r["check_ok"] is True

    text = bep.format_report(r, "zelda.nes")
    assert "reps:     5 per config, 95% intervals on t(4)" in text
    assert "PPU pixel rendering:       1000.0 +/-  98.1 us/frame" in text
    assert "= 5.9% +/- " in text
    assert "PASS" in text and "FAIL" not in text


def test_interval_tracks_the_spread_not_a_constant():
    tight = bep.decompose(T1, T16, T64, steps=1)
    wide = bep.decompose(
        [2.0 + 10 * (v - 2.0) for v in T1],
        [17.0 + 10 * (v - 17.0) for v in T16],
        [64.0 + 10 * (v - 64.0) for v in T64],
        steps=1,
    )
    assert wide["b_us"]["mean"] == pytest.approx(tight["b_us"]["mean"])
    assert wide["b_us"]["half"] == pytest.approx(10 * tight["b_us"]["half"])
    assert wide["check"]["tolerance_ms"] == pytest.approx(10 * tight["check"]["tolerance_ms"])


def test_cross_check_fails_loudly_beyond_its_tolerance():
    r = bep.decompose(T1, T16, [v + 6.0 for v in T64], steps=1)
    assert r["check"]["gap_ms"] == pytest.approx(-6.0)
    assert abs(r["check"]["gap_ms"]) > r["check"]["tolerance_ms"]
    assert r["check_ok"] is False
    assert "FAIL" in bep.format_report(r, "zelda.nes")


def test_one_sample_has_no_interval():
    with pytest.raises(ValueError):
        bep.decompose([2.0], [17.0], [64.0], steps=1)


def _fake_env(samples: dict):
    """bench_single_env stand-in that pops the next sample for a config."""
    queues = {fs: list(v) for fs, v in samples.items()}

    def fake(rom, frame_skip, steps):
        return queues[frame_skip].pop(0)

    return fake


def test_main_guards_the_box_first_then_refuses_reps_below_two(monkeypatch, capsys):
    """The box guard is the first thing main() does, as in every entry
    point (tests/test_box_entry_point_guards.py); the reps check comes
    next and still refuses before any emulator work starts."""
    seen = []

    def _refuse(*args, **kwargs):
        raise AssertionError("emulator work started")

    monkeypatch.setattr(bep, "bench_single_env", _refuse)
    monkeypatch.setattr(bep.box_lock, "guard", lambda me: seen.append(me))
    monkeypatch.setattr(sys, "argv", ["bench_emulator_phases.py", "--reps", "1"])
    assert bep.main() == 1
    assert seen == ["bench_emulator_phases"]
    assert "no interval" in capsys.readouterr().err


def test_main_interleaves_reps_and_exits_two_on_a_failed_check(monkeypatch, tmp_path, capsys):
    (tmp_path / "roms").mkdir()
    (tmp_path / "roms" / "zelda.nes").write_bytes(b"")
    monkeypatch.setattr(bep, "_REPO", tmp_path)
    monkeypatch.setattr(bep.box_lock, "guard", lambda me: None)

    order = []
    real = _fake_env({1: T1, 16: T16, 64: [v + 6.0 for v in T64]})

    def spy(rom, frame_skip, steps):
        order.append(frame_skip)
        return real(rom, frame_skip, steps)

    monkeypatch.setattr(bep, "bench_single_env", spy)
    monkeypatch.setattr(sys, "argv",
                        ["bench_emulator_phases.py", "--reps", "5", "--steps", "1"])
    assert bep.main() == 2
    # Reps outer, configs inner: drift is spread over all three configs.
    assert order == [1, 16, 64] * 5
    assert "FAIL" in capsys.readouterr().out

    monkeypatch.setattr(bep, "bench_single_env", _fake_env({1: T1, 16: T16, 64: T64}))
    assert bep.main() == 0
    assert "PASS" in capsys.readouterr().out
