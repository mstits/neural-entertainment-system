"""scripts/bench_stats.py and the --reps reporting in every bench (BL-53).

The helper is pure and gets tested directly against hand-derived
numbers. Each script's reporting function is driven with fake timings,
never a real pool, so the tests prove the printed interval and the
gate's verdict without running a bench.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.bench_stats as bs  # noqa: E402


# The seven LOW-endpoint reps from tests/test_bench_throughput.py, the
# same list BL-22 verified summarize_reps against.
_LOW_REPS = [
    1433.1705643609873,
    1439.5825406764804,
    1434.0303506306795,
    1428.364029807897,
    1428.9158917563348,
    1433.8672897732497,
    1428.1911969774076,
]


# ---------------------------------------------------------------- helper

def test_summarize_reps_carries_the_t_interval():
    s = bs.summarize_reps(_LOW_REPS)
    assert round(s["mean"], 2) == 1432.30
    assert round(s["sd"], 3) == 4.145
    assert s["n_reps"] == 7
    half = 2.447 * s["sd"] / math.sqrt(7)
    assert round(s["ci_lo"], 3) == round(s["mean"] - half, 3)
    assert round(s["ci_hi"], 3) == round(s["mean"] + half, 3)
    assert s["ci_lo"] < s["mean"] < s["ci_hi"]


def test_one_rep_interval_is_the_point():
    s = bs.summarize_reps([100.0])
    assert s["sd"] == 0.0
    assert s["ci_lo"] == s["mean"] == s["ci_hi"] == 100.0


def test_t95_table_edges():
    assert bs.t95(1) == 12.706
    assert bs.t95(6) == 2.447
    assert bs.t95(30) == 2.042
    assert bs.t95(31) == 1.960
    assert bs.t95(0.4) == 12.706


def test_format_summary_prints_mean_sd_interval_n_and_reps():
    s = bs.summarize_reps([10.0, 12.0, 11.0])
    text = bs.format_summary(s, "ms")
    assert text.startswith("mean 11.0 ms, sd 1.0, 95% CI [")
    assert "n=3" in text
    assert "reps [10.0, 12.0, 11.0]" in text
    lo, hi = s["ci_lo"], s["ci_hi"]
    assert f"[{lo:.1f}, {hi:.1f}]" in text


def test_difference_interval_of_identical_samples_contains_zero():
    a = bs.summarize_reps([100.0, 102.0, 98.0, 101.0])
    lo, hi = bs.difference_interval(a, a)
    assert lo < 0.0 < hi
    assert round(lo, 6) == round(-hi, 6)


def test_compare_intervals_flags_a_tight_drop_and_not_a_noisy_one():
    base = bs.summarize_reps([100.0, 101.0, 99.0, 100.5, 99.5])
    tight_drop = bs.summarize_reps([85.0, 86.0, 84.0, 85.5, 84.5])
    v = bs.compare_intervals(tight_drop, base, 0.10)
    assert v["regressed"] is True
    assert v["indistinguishable"] is False
    assert v["diff_hi"] < v["floor"] < 0.0

    # Same 12 percent drop in the point ratio, but the candidate's own
    # spread is wide enough that the difference interval contains zero.
    noisy_drop = bs.summarize_reps([60.0, 110.0, 70.0, 120.0, 80.0])
    v = bs.compare_intervals(noisy_drop, base, 0.10)
    assert v["ratio"] < 0.90
    assert v["regressed"] is False
    assert v["indistinguishable"] is True


def test_compare_intervals_with_one_rep_each_side_is_the_ratio_test():
    base = bs.summarize_reps([100.0])
    assert bs.compare_intervals(bs.summarize_reps([85.0]), base, 0.10)["regressed"] is True
    assert bs.compare_intervals(bs.summarize_reps([95.0]), base, 0.10)["regressed"] is False


def test_coerce_summary_accepts_a_bare_baseline_number():
    s = bs.coerce_summary(1234.5)
    assert s["n_reps"] == 1 and s["mean"] == 1234.5
    again = bs.coerce_summary(bs.summarize_reps([1.0, 2.0, 3.0]))
    assert again["n_reps"] == 3 and again["mean"] == 2.0


# --------------------------------------------------------------- bench.py

@pytest.fixture
def bench():
    import scripts.bench as b
    return b


def test_bench_report_prints_intervals_and_gates_on_them(bench, capsys):
    results = {
        "preprocess_ops_per_sec": bs.summarize_reps([60.0, 110.0, 70.0, 120.0, 80.0]),
        "bc_pretrain_steps_per_sec": bs.summarize_reps([85.0, 86.0, 84.0, 85.5, 84.5]),
    }
    baseline = {
        "preprocess_ops_per_sec": bs.summarize_reps([100.0, 101.0, 99.0, 100.5, 99.5]),
        "bc_pretrain_steps_per_sec": 100.0,
    }
    regressions = bench.report(results, baseline)
    out = capsys.readouterr().out
    assert [k for k, _v in regressions] == ["bc_pretrain_steps_per_sec"]
    assert "95% CI [" in out
    assert "indistinguishable from baseline at this n" in out
    assert "reps [60.0, 110.0, 70.0, 120.0, 80.0]" in out


def test_bench_main_reps_flow_into_collect_and_the_gate_reads_intervals(
        bench, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench.box_lock, "guard", lambda name: None)
    monkeypatch.setattr(bench.torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(bench, "BASELINE_PATH", tmp_path / "bench_baseline.json")
    seen = {}

    def fake_collect(reps, use_mps):
        seen["reps"] = reps
        return {"preprocess_ops_per_sec": bs.summarize_reps(seen["values"][:reps])}

    monkeypatch.setattr(bench, "collect", fake_collect)

    seen["values"] = [100.0, 101.0, 99.0, 100.5, 99.5]
    monkeypatch.setattr(sys, "argv", ["bench.py", "--reps", "5"])
    assert bench.main() == 0
    assert seen["reps"] == 5
    doc = json.loads(bench.BASELINE_PATH.read_text())
    assert doc["preprocess_ops_per_sec"]["n_reps"] == 5
    assert "ci_lo" in doc["preprocess_ops_per_sec"]

    # A 12 percent point drop whose interval overlaps the baseline's
    # passes; the old ratio gate would have failed it.
    seen["values"] = [60.0, 110.0, 70.0, 120.0, 80.0]
    assert bench.main() == 0
    assert "All metrics within tolerance" in capsys.readouterr().out

    # The same size of drop with a tight spread fails.
    seen["values"] = [85.0, 86.0, 84.0, 85.5, 84.5]
    assert bench.main() == 1
    out = capsys.readouterr().out
    assert "REGRESSION: 1 metrics regressed >10% by interval" in out
    assert "below floor" in out


def test_bench_rejects_reps_under_one(bench, monkeypatch):
    monkeypatch.setattr(bench.box_lock, "guard", lambda name: None)
    monkeypatch.setattr(sys, "argv", ["bench.py", "--reps", "0"])
    assert bench.main() == 2


# ------------------------------------------------------- bench_hot_path

def test_hot_path_report_prints_each_layer_interval(capsys):
    import scripts.bench_hot_path as hp
    runs = [
        {"pool_step": 800.0, "policy_forward": 100.0, "narrator": 10.0},
        {"pool_step": 820.0, "policy_forward": 90.0, "narrator": 12.0},
        {"pool_step": 780.0, "policy_forward": 110.0, "narrator": 11.0},
    ]
    summaries = hp.report_hot_path(runs, steps=200, workers=16, init_dt=5.0)
    out = capsys.readouterr().out
    assert summaries["pool_step"]["n_reps"] == 3
    assert round(summaries["pool_step"]["mean"], 1) == 800.0
    assert round(summaries["TOTAL"]["mean"], 1) == 911.0
    assert out.count("95% CI [") == 5
    assert "reps [800.0, 820.0, 780.0]" in out
    assert "worker-steps: 3200 per rep, reps: 3" in out


# ------------------------------------------------ bench_worker_scaling

def test_scaling_report_uses_means_and_prints_intervals(capsys):
    import scripts.bench_worker_scaling as ws
    ms = {1: [100.0, 110.0, 90.0], 4: [110.0, 120.0, 100.0]}
    rows = ws.report_scaling([1, 4], ms, steps=100)
    out = capsys.readouterr().out
    assert rows[0]["mean"] == 100.0 and rows[0]["n_reps"] == 3
    assert round(rows[0]["total_sps"], 1) == 1000.0
    assert round(rows[1]["per_worker_sps"], 1) == round(400 / 0.110 / 4, 1)
    assert round(rows[1]["efficiency"], 1) == round(rows[1]["per_worker_sps"] / 1000.0 * 100, 1)
    assert out.count("95% CI [") == 2
    assert "reps [100, 110, 90]" in out


# ----------------------------------------------- bench_async_pipeline

def test_async_report_calls_noise_noise_and_a_real_gain_a_gain(capsys):
    import scripts.bench_async_pipeline as ap
    noisy = {
        "sync": [1000.0, 1100.0, 900.0, 1050.0, 950.0],
        "mps-async": [1050.0, 900.0, 1100.0, 950.0, 1000.0],
        "thread-async": [900.0, 905.0, 895.0, 902.0, 898.0],
    }
    s = ap.report_async(noisy, steps=200, workers=16)
    out = capsys.readouterr().out
    assert s["diff:mps-async"]["ci_lo"] <= 0.0 <= s["diff:mps-async"]["ci_hi"]
    assert "not significantly different from sync at this n" in out
    assert s["diff:thread-async"]["ci_lo"] > 0.0
    assert "faster than sync" in out
    assert out.count("95% CI [") == 5
    assert "paired sync minus thread-async: mean 100.0 ms" in out


# --------------------------------------------------- bench_vs_nes_py

def test_head_to_head_report_ratio_of_means_with_a_paired_interval(capsys):
    import scripts.bench_vs_nes_py as vs
    timings = {
        key: {"py": [1000.0, 1100.0, 900.0], "core": [5000.0, 5500.0, 4500.0]}
        for key, _t, _a, _b in vs.CONFIGS
    }
    out_d = vs.report_head_to_head(timings)
    out = capsys.readouterr().out
    fs1 = out_d["fs1"]
    assert fs1["ratio"]["n_reps"] == 3
    assert round(fs1["ratio"]["mean"], 2) == 5.00
    assert fs1["ratio"]["sd"] == 0.0
    assert "[5.00x nes-py]" in out
    assert "paired multiple: mean 5.00 x, sd 0.00, 95% CI [5.00, 5.00]" in out
    assert "fs=16 12-parallel: " in out and "paired 95% CI [5.00, 5.00]" in out
    assert out.count("95% CI [") == 4 * 3 + 4
