#!/usr/bin/env python3
"""
Emulator phase breakdown: isolate CPU+APU cost vs PPU rendering cost.

The main hot-path bench showed `pool_step` is 89% of trainer wall-time.
This drill-down splits the 20 ms/step emulator budget into:

  - Full-render cost (CPU + APU + PPU pixel work)
  - Skip-render cost (CPU + APU + PPU state ticks only, no pixel work)
  - Difference = pure PPU pixel rendering

Why: Batch 6's per-scanline PPU rewrite targets the pixel-rendering
path. This bench quantifies how much headroom actually exists there.
If skip-render is about equal to full-render, the CPU is the bottleneck
and Batch 6 won't help. If full-render >> skip-render, Batch 6 is the
right lever.

Every config is measured --reps times (default 5, minimum 2) and the
decomposition is reported as mean and a 95% interval propagated from the
three inputs' intervals. The per-frame split divides a difference of two
measurements by 15, which multiplies whatever noise those two carried by
about 15x; a single sample cannot say how wide that noise is, so one
subtraction was never a number anyone could act on. The fs=64
cross-check now carries a tolerance and the script exits 2 when the
predicted and measured fs=64 step costs disagree beyond it.

Usage: .venv/bin/python scripts/bench_emulator_phases.py [--reps N]
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import nes_core
from src.utils import box_lock

# Frame-skip configs the decomposition solves over. The two-point solve
# uses 1 and 16; 64 is the held-out cross-check.
FS_FIT_LOW = 1
FS_FIT_HIGH = 16
FS_CHECK = 64

# Two-sided 97.5% Student t quantiles for 1..30 degrees of freedom, then
# the normal quantile beyond. Enough for a bench that runs single-digit
# reps; no scipy dependency.
_T975 = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
]


def t_quantile(df: int) -> float:
    """97.5% Student t quantile for `df` degrees of freedom (df >= 1)."""
    if df < 1:
        raise ValueError("need at least two samples for an interval")
    if df > len(_T975):
        return 1.960
    return _T975[df - 1]


def summarize_reps(values: list) -> dict:
    """Reduce repeated measurements of one config to mean, sample sd,
    standard error and a 95% half-width. Same field names as
    bench_throughput.summarize_reps plus `se` and `half`. Pure."""
    n = len(values)
    if n < 2:
        raise ValueError("summarize_reps needs at least two samples")
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(variance)
    se = sd / math.sqrt(n)
    return {
        "reps": list(values),
        "n_reps": n,
        "mean": mean,
        "sd": sd,
        "cov": (sd / mean) if mean else 0.0,
        "se": se,
        "half": t_quantile(n - 1) * se,
    }


def bench_single_env(rom: str, frame_skip: int, steps: int) -> float:
    """Step a single NESEnvironment `steps` times at `frame_skip` and
    return wall-clock ms.

    `env.step()` only renders the final frame of each `frame_skip`
    window, so at frame_skip=1 every call renders one full frame and at
    frame_skip=16 only 1 of 16 frames is full-rendered. A large
    frame_skip therefore isolates the skip-render cost: the one full
    render per step becomes a minor fraction.
    """
    env = nes_core.NESEnvironment(rom, frame_skip=frame_skip)
    env.reset()
    # Warm-up: one reset frame is already rendered; five more steps
    # settle mapper state and the APU.
    for _ in range(5):
        env.step(0)
    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(0)
    return (time.perf_counter() - t0) * 1000.0


def decompose(t1_ms: list, t16_ms: list, t64_ms: list, steps: int) -> dict:
    """Solve the per-frame split from replicated step timings and carry
    the interval through the arithmetic.

    Inputs are per-config lists of total ms for `steps` steps. With
    A = CPU+APU+PPU_skip and B = PPU_full - PPU_skip per frame:

        t1  = A + B          (every step renders one frame)
        t16 = 16 A + B       (one of sixteen frames rendered)
        A   = (t16 - t1) / 15
        B   = t1 - A = (16 t1 - t16) / 15
        t64 predicted = 63 A + B = (62 t16 - 47 t1) / 15

    The three configs are separate runs, so their errors are taken as
    independent and variances add with the squared coefficients above.
    The degrees of freedom for the propagated intervals are the smallest
    config's n minus one, which is the conservative choice. pixel_pct is
    100 B / t16 and its interval comes from the first-order (delta)
    expansion in t1 and t16.

    Returns a dict of per-config summaries plus, for a_us, b_us,
    pixel_pct and the cross-check, a mean and 95% half-width, and
    `check_ok`: whether predicted and measured fs=64 step costs agree
    within their combined interval. Pure.
    """
    s1 = summarize_reps([v / steps for v in t1_ms])
    s16 = summarize_reps([v / steps for v in t16_ms])
    s64 = summarize_reps([v / steps for v in t64_ms])
    df = min(s1["n_reps"], s16["n_reps"], s64["n_reps"]) - 1
    tq = t_quantile(df)
    v1, v16, v64 = s1["se"] ** 2, s16["se"] ** 2, s64["se"] ** 2

    a_ms = (s16["mean"] - s1["mean"]) / 15.0
    a_var = (v16 + v1) / 225.0
    b_ms = (16.0 * s1["mean"] - s16["mean"]) / 15.0
    b_var = (256.0 * v1 + v16) / 225.0

    pred64 = (62.0 * s16["mean"] - 47.0 * s1["mean"]) / 15.0
    pred64_var = (62.0 ** 2 * v16 + 47.0 ** 2 * v1) / 225.0
    gap = pred64 - s64["mean"]
    tolerance = tq * math.sqrt(pred64_var + v64)

    # pixel_pct = (100 / 15) * (16 t1 / t16 - 1); partials in t1 and t16.
    t1m, t16m = s1["mean"], s16["mean"]
    pct = 100.0 * b_ms / t16m
    d1 = (100.0 / 15.0) * 16.0 / t16m
    d16 = -(100.0 / 15.0) * 16.0 * t1m / (t16m ** 2)
    pct_var = d1 ** 2 * v1 + d16 ** 2 * v16

    return {
        "steps": steps,
        "df": df,
        "t_quantile": tq,
        "fs1": s1,
        "fs16": s16,
        "fs64": s64,
        "a_us": {"mean": a_ms * 1000.0, "half": tq * math.sqrt(a_var) * 1000.0},
        "b_us": {"mean": b_ms * 1000.0, "half": tq * math.sqrt(b_var) * 1000.0},
        "pixel_pct": {"mean": pct, "half": tq * math.sqrt(pct_var)},
        "check": {
            "predicted_ms": pred64,
            "predicted_half": tq * math.sqrt(pred64_var),
            "measured_ms": s64["mean"],
            "measured_half": tq * math.sqrt(v64),
            "gap_ms": gap,
            "tolerance_ms": tolerance,
        },
        "check_ok": abs(gap) <= tolerance,
    }


def format_report(r: dict, rom: str) -> str:
    """Render a decomposition as the text the bench prints. Pure."""
    n = r["fs1"]["n_reps"]
    a, b, p, c = r["a_us"], r["b_us"], r["pixel_pct"], r["check"]
    lines = [
        "== emulator phase bench ==",
        f"  rom:      {rom}",
        f"  steps:    {r['steps']} per config",
        f"  reps:     {n} per config, 95% intervals on t({r['df']})",
        "",
        f"{'config':16}{'ms/step':>12}{'half':>10}{'sd':>10}{'reps':>6}",
        "-" * 54,
    ]
    for label, key in ((f"frame_skip={FS_FIT_LOW}", "fs1"),
                       (f"frame_skip={FS_FIT_HIGH}", "fs16"),
                       (f"frame_skip={FS_CHECK}", "fs64")):
        s = r[key]
        lines.append(f"{label:16}{s['mean']:12.3f}{s['half']:10.3f}"
                     f"{s['sd']:10.3f}{s['n_reps']:6d}")
    lines += [
        "",
        "per-frame decomposition (mean +/- 95% half-width):",
        f"  CPU + APU + PPU(skip):    {a['mean']:7.1f} +/- {a['half']:5.1f} us/frame",
        f"  PPU pixel rendering:      {b['mean']:7.1f} +/- {b['half']:5.1f} us/frame",
        f"  Full-render frame total:  {a['mean'] + b['mean']:7.1f} us/frame",
        "",
        f"cross-check fs={FS_CHECK}: predicted {c['predicted_ms']:.3f} "
        f"+/- {c['predicted_half']:.3f} ms/step vs measured "
        f"{c['measured_ms']:.3f} +/- {c['measured_half']:.3f} ms/step",
        f"  gap {c['gap_ms']:+.3f} ms, tolerance {c['tolerance_ms']:.3f} ms: "
        + ("PASS" if r["check_ok"] else "FAIL, the two-point model does not "
           "explain fs=64; do not quote the split"),
        "",
        f"At frame_skip={FS_FIT_HIGH}:",
        f"  full step cost:          {r['fs16']['mean'] * 1000.0:7.1f} us",
        f"  PPU pixel rendering:     {b['mean']:7.1f} us = {p['mean']:.1f}% "
        f"+/- {p['half']:.1f} pts  (ceiling on per-scanline PPU rewrite savings)",
        f"  CPU+APU+PPU(state):      {16 * a['mean']:7.1f} us = "
        f"{100.0 - p['mean']:.1f}% (everything-else floor)",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--reps", type=int, default=5,
                    help="measurements per config (default 5, minimum 2)")
    ap.add_argument("--steps", type=int, default=400,
                    help="env steps per measurement (default 400)")
    args = ap.parse_args(argv)
    if args.reps < 2:
        print("--reps must be at least 2: one sample has no interval",
              file=sys.stderr)
        return 1

    box_lock.guard("bench_emulator_phases")
    rom = str(_REPO / "roms" / "zelda.nes")
    if not Path(rom).exists():
        print(f"ROM not found: {rom}", file=sys.stderr)
        return 1

    # Reps are the outer loop and configs the inner one, so a drift
    # across the run (thermal, a daemon waking) is spread over all three
    # configs instead of landing on whichever ran last.
    samples = {FS_FIT_LOW: [], FS_FIT_HIGH: [], FS_CHECK: []}
    for _ in range(args.reps):
        for fs in (FS_FIT_LOW, FS_FIT_HIGH, FS_CHECK):
            samples[fs].append(bench_single_env(rom, frame_skip=fs, steps=args.steps))

    r = decompose(samples[FS_FIT_LOW], samples[FS_FIT_HIGH], samples[FS_CHECK],
                  args.steps)
    print(format_report(r, rom))
    return 0 if r["check_ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
