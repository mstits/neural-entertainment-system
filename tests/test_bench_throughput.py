"""scripts/bench_throughput.py -- the --reps distribution helpers and the
pre-Pool contention refusal (BL-22).

summarize_reps, refuse_if_contended and _stamp_load are pure and get
tested directly. main()'s refusal path is tested through monkeypatched
os.getloadavg/os.cpu_count and a nes_core.Pool stand-in that raises if
it is ever constructed, so the test proves the refusal runs before any
emulator work rather than merely that it runs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.bench_throughput as bt  # noqa: E402


# The seven LOW-endpoint reps' throughput.peak_raw_nes_frames_per_s, at
# full precision, from
# reports/macos-emulation-and-training/2026-09-03-resolve/bisect-main/
# receipts/low-1cb85af/rep{1..7}.json. Inlined as literals because that
# report directory is not in this tree.
_LOW_REPS = [
    1433.1705643609873,
    1439.5825406764804,
    1434.0303506306795,
    1428.364029807897,
    1428.9158917563348,
    1433.8672897732497,
    1428.1911969774076,
]


def test_summarize_reps_reproduces_the_bisect_low_endpoint():
    summary = bt.summarize_reps(_LOW_REPS)
    assert round(summary["mean"], 2) == 1432.30
    assert round(summary["sd"], 3) == 4.145
    assert round(summary["cov"], 4) == 0.0029
    assert len(summary["reps"]) == 7
    assert summary["n_reps"] == 7


def test_bench_refuses_a_contended_box_before_building_a_pool(monkeypatch, capsys):
    monkeypatch.setattr(bt.os, "getloadavg", lambda: (9.0, 9.0, 9.0))
    monkeypatch.setattr(bt.os, "cpu_count", lambda: 16)

    def _refuse_to_build(*args, **kwargs):
        raise AssertionError("Pool built")

    monkeypatch.setattr(bt.nes_core, "Pool", _refuse_to_build)
    monkeypatch.setattr(sys, "argv", ["bench_throughput.py", "--workers", "1"])

    rc = bt.main()

    assert rc == 1
    assert "contended" in capsys.readouterr().err


def test_bench_runs_when_quiet_or_allowed():
    assert bt.refuse_if_contended(7.9, 16, False) is None
    assert bt.refuse_if_contended(9.0, 16, True) is None
    assert isinstance(bt.refuse_if_contended(9.0, 16, False), str)


def test_every_row_carries_loadavg_and_contended():
    busy = bt._stamp_load({}, 9.0, 16)
    assert busy["contended"] is True
    assert busy["loadavg_1_5_15"][0] == 9.0

    quiet = bt._stamp_load({}, 7.9, 16)
    assert quiet["contended"] is False
    assert quiet["loadavg_1_5_15"][0] == 7.9


def test_reps_1_output_is_a_superset_of_the_old_schema(monkeypatch, tmp_path):
    fixed_row = {
        "workers": 1,
        "frame_skip": 4,
        "mode": "raw",
        "wall_s": 3.0,
        "pool_calls": 1000,
        "pool_calls_per_s": 333.0,
        "env_steps_per_s": 333.0,
        "nes_frames_per_s": 1400.0,
        "realtime_x": 23.3,
    }

    def _fixed_bench_config(rom, state, workers, frame_skip,
                            skip_preprocess, budget_s, warmup, min_calls):
        row = dict(fixed_row)
        row["mode"] = "raw" if skip_preprocess else "preprocess"
        return row

    monkeypatch.setattr(bt, "_bench_config", _fixed_bench_config)
    monkeypatch.setattr(bt.os, "getloadavg", lambda: (1.0, 1.0, 1.0))

    result = bt.run("rom.nes", "state.bin", [1], 4, 3.0, 16, 200,
                    [True, False])

    assert "peak_raw_nes_frames_per_s" in result
    assert "peak_raw_workers" in result
    assert all("nes_frames_per_s" in row for row in result["rows"])

    out_path = tmp_path / "bench.json"
    bt._merge_out(out_path, "throughput", result)

    import json
    doc = json.loads(out_path.read_text())
    assert "loadavg_1_5_15" in doc["throughput"]
    assert "contended" in doc["throughput"]


def test_reps_rows_print_the_shared_interval(monkeypatch, capsys):
    # BL-53: summarize_reps lives in scripts/bench_stats.py and every
    # row at --reps > 1 prints the interval under itself.
    import scripts.bench_stats as bs
    assert bt.summarize_reps is bs.summarize_reps

    fps = iter([1400.0, 1420.0, 1410.0])

    def _fixed_bench_config(rom, state, workers, frame_skip,
                            skip_preprocess, budget_s, warmup, min_calls):
        v = next(fps)
        return {
            "workers": workers, "frame_skip": frame_skip, "mode": "raw",
            "wall_s": 3.0, "pool_calls": 1000, "pool_calls_per_s": v / 4,
            "env_steps_per_s": v / 4, "nes_frames_per_s": v,
            "realtime_x": v / bt.NES_HZ,
        }

    monkeypatch.setattr(bt, "_bench_config", _fixed_bench_config)
    monkeypatch.setattr(bt.os, "getloadavg", lambda: (1.0, 1.0, 1.0))

    result = bt.run("rom.nes", "state.bin", [1], 4, 3.0, 16, 200, [True], reps=3)
    out = capsys.readouterr().out
    row = result["rows"][0]
    assert row["n_reps"] == 3 and row["ci_lo"] < row["mean"] < row["ci_hi"]
    assert "mean 1410 fps, sd 10, 95% CI [" in out
    assert "reps [1400, 1420, 1410]" in out
    assert result["peak_raw_nes_frames_per_s"] == 1420.0
