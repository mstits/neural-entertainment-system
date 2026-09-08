#!/usr/bin/env python3
"""
Pure-emulation throughput benchmark — how many NES frames/second the
core produces, headless, with no policy in the loop.

This exists to put a real number behind the "~30k fps" claim. It steps
`nes_core.Pool` with no-op actions (no policy forward pass), in
headless mode (no RGB framebuffer), and reports for each worker count:

  pool_calls_per_s  step_all() invocations per second (one call steps
                    every worker once)
  env_steps_per_s   pool_calls_per_s x workers — the training sample
                    rate ("steps/s")
  nes_frames_per_s  env_steps_per_s x frame_skip — raw NES video frames
                    emulated per second ("fps"). With --reps > 1 this is
                    the mean across reps for that (mode, workers) config.
  realtime_x        nes_frames_per_s / 60.0988 — multiple of wall-clock
                    NES speed

With --reps > 1, each (mode, workers) config is measured that many
times and each row also carries reps (the raw per-rep fps values),
mean, sd (sample standard deviation, n-1), cov (sd / mean) and n_reps.
peak_raw_nes_frames_per_s stays best-of-reps: the single highest raw
rep across the whole sweep, not the best row mean, so it means the same
thing at --reps 1 and --reps N.

Two observation modes are swept so the number is honestly bounded:
  raw       headless + skip_preprocess — pure emulator advance, the
            true fps ceiling
  preprocess headless with the 84x84 grayscale kernel on — the actual
            training data-collection path (still no policy)

Worker counts default to 1/8/16/60. 60 on a 16-core machine is
deliberately oversubscribed to show the past-saturation behaviour.

Before anything else runs, main() refuses to start when the 1-minute
loadavg exceeds half of os.cpu_count() (pass --allow-contended to run
anyway). The refusal happens before the ROM/state existence check and
before any nes_core.Pool is built, so a contended box costs nothing
but a stderr line and exit 1.

Usage:
    .venv/bin/python scripts/bench_throughput.py
    .venv/bin/python scripts/bench_throughput.py --workers 1 8 16 60 --frame-skip 4
    .venv/bin/python scripts/bench_throughput.py --reps 7 --workers 1
    .venv/bin/python scripts/bench_throughput.py --out runs/emulator_bench_2026-07-20.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import nes_core

DEFAULT_ROM = _REPO / "roms" / "Super Mario Bros. (World).nes"
DEFAULT_STATE = _REPO / "roms" / "Super Mario Bros. (World)_start.state.bin"

# NTSC NES frame rate (CPU 1.7898 MHz / 29780.5 cycles per frame).
NES_HZ = 60.0988

# A box is "contended" once the 1-minute loadavg passes this fraction of
# os.cpu_count(). One threshold, shared by the pre-run refusal in main(),
# the stdout warning in run(), the file-level stamp in _merge_out() and
# the per-row stamp in _stamp_load(); see refuse_if_contended().
CONTENDED_LOAD_FRACTION = 0.5


def refuse_if_contended(l1, cpu_count, allow_contended: bool):
    """Return a refusal message if l1 is over CONTENDED_LOAD_FRACTION of
    cpu_count and allow_contended is False, else None. Pure: no I/O, no
    reads of the live loadavg or cpu count: the caller supplies both."""
    if allow_contended or l1 is None:
        return None
    threshold = (cpu_count or 1) * CONTENDED_LOAD_FRACTION
    if l1 > threshold:
        return (f"contended: 1-minute loadavg {l1:.2f} is over "
                f"{CONTENDED_LOAD_FRACTION:.0%} of cpu_count {cpu_count} "
                f"({threshold:.2f}); pass --allow-contended to run anyway")
    return None


def _stamp_load(row: dict, load1, cpu_count) -> dict:
    """Stamp the 1-minute loadavg and contention state onto row in
    place, and return it. Only load1 is known at row-emission time; the
    5/15-minute figures are left None here; the full triple is stamped
    once at the file level in _merge_out. Pure otherwise: same
    CONTENDED_LOAD_FRACTION threshold as refuse_if_contended, no I/O."""
    row["loadavg_1_5_15"] = [load1, None, None]
    row["contended"] = bool(refuse_if_contended(load1, cpu_count, False) is not None)
    return row


def summarize_reps(values: list) -> dict:
    """Reduce a list of repeated fps measurements to reps/mean/sd/cov/
    n_reps. sd is the sample standard deviation (n-1 denominator); cov is
    sd / mean (0.0 when mean is 0, to avoid a ZeroDivisionError). Pure:
    no I/O, deterministic in the input list."""
    n = len(values)
    mean = sum(values) / n
    if n > 1:
        variance = sum((v - mean) ** 2 for v in values) / (n - 1)
        sd = variance ** 0.5
    else:
        sd = 0.0
    cov = (sd / mean) if mean else 0.0
    return {
        "reps": list(values),
        "mean": mean,
        "sd": sd,
        "cov": cov,
        "n_reps": n,
    }


def _bench_config(rom: str, state: str, workers: int, frame_skip: int,
                  skip_preprocess: bool, budget_s: float,
                  warmup: int, min_calls: int) -> dict:
    """Run one (workers, frame_skip, mode) config for ~budget_s and
    return a throughput dict."""
    pool = nes_core.Pool(rom_path=rom, num_workers=workers,
                         frame_skip=frame_skip, start_state_path=state)
    pool.set_headless(True)
    if skip_preprocess:
        pool.set_skip_preprocess(True)
    pool.reset_all()
    noop = np.zeros(workers, dtype=np.uint8)

    for _ in range(warmup):
        pool.step_all(noop)

    calls = 0
    t0 = time.perf_counter()
    deadline = t0 + budget_s
    # Batch the deadline check so perf_counter overhead is amortised
    # across a handful of steps rather than paid every call.
    while True:
        for _ in range(8):
            pool.step_all(noop)
        calls += 8
        if calls >= min_calls and time.perf_counter() >= deadline:
            break
    dt = time.perf_counter() - t0

    pool.shutdown()

    calls_per_s = calls / dt
    env_steps_per_s = calls_per_s * workers
    nes_frames_per_s = env_steps_per_s * frame_skip
    return {
        "workers": workers,
        "frame_skip": frame_skip,
        "mode": "raw" if skip_preprocess else "preprocess",
        "wall_s": dt,
        "pool_calls": calls,
        "pool_calls_per_s": calls_per_s,
        "env_steps_per_s": env_steps_per_s,
        "nes_frames_per_s": nes_frames_per_s,
        "realtime_x": nes_frames_per_s / NES_HZ,
    }


def _print_row(r: dict) -> None:
    print(f"{r['workers']:>7d}{r['frame_skip']:>4d}  {r['mode']:<10s}"
          f"{r['pool_calls_per_s']:>12.0f}"
          f"{r['env_steps_per_s']:>14.0f}"
          f"{r['nes_frames_per_s']:>16.0f}"
          f"{r['realtime_x']:>11.0f}x")


def run(rom: str, state: str, worker_counts, frame_skip: int,
        budget_s: float, warmup: int, min_calls: int, modes,
        reps: int = 1) -> dict:
    print("== pure-emulation throughput bench ==")
    print(f"  rom:        {rom}")
    print(f"  frame_skip: {frame_skip}")
    print(f"  budget:     {budget_s:.1f}s per config")
    print(f"  reps:       {reps}")
    print(f"  cpu_count:  {os.cpu_count()}")
    try:
        l1, l5, l15 = os.getloadavg()
        warn = ("  <-- CONTENDED, numbers are a lower bound"
                if refuse_if_contended(l1, os.cpu_count(), False) is not None
                else "")
        print(f"  loadavg:    {l1:.1f} {l5:.1f} {l15:.1f}{warn}")
    except (OSError, AttributeError):
        pass
    print(f"  NES rate:   {NES_HZ} fps (realtime)")
    print()
    print(f"{'workers':>7}{'fs':>4}  {'mode':<10}"
          f"{'calls/s':>12}{'env-steps/s':>14}{'nes-frames/s':>16}{'realtime':>12}")
    print("-" * 76)

    rows = []
    # Individual raw-mode reps, unaggregated: the pool the file-level
    # peak is drawn from, so peak_raw_nes_frames_per_s stays best-of-reps
    # rather than best-of-means.
    raw_reps = []
    for skip_pp in modes:
        for n in worker_counts:
            rep_results = [
                _bench_config(rom, state, n, frame_skip, skip_pp,
                             budget_s, warmup, min_calls)
                for _ in range(reps)
            ]
            if skip_pp:
                raw_reps.extend(rep_results)
            summary = summarize_reps(
                [rr["nes_frames_per_s"] for rr in rep_results])
            row = dict(rep_results[-1])
            row.update(summary)
            row["nes_frames_per_s"] = summary["mean"]
            rows.append(row)
            _print_row(row)
    print()

    # Headline: peak raw NES fps across the sweep, best single rep.
    peak_source = raw_reps or rows
    peak = max(peak_source, key=lambda r: r["nes_frames_per_s"])
    print(f"  peak raw NES fps: {peak['nes_frames_per_s']:.0f} "
          f"at {peak['workers']} workers "
          f"({peak['realtime_x']:.0f}x realtime)")

    return {
        "rom": rom,
        "start_state": state,
        "frame_skip": frame_skip,
        "budget_s": budget_s,
        "nes_hz": NES_HZ,
        "reps": reps,
        "rows": rows,
        "peak_raw_nes_frames_per_s": peak["nes_frames_per_s"],
        "peak_raw_workers": peak["workers"],
    }


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(_REPO), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _merge_out(out_path: Path, section_key: str, payload: dict) -> None:
    doc = {}
    if out_path.exists():
        try:
            doc = json.loads(out_path.read_text())
        except Exception:
            doc = {}
    try:
        load1, load5, load15 = os.getloadavg()
    except (OSError, AttributeError):
        load1 = load5 = load15 = None
    cpu_count = os.cpu_count()
    doc.setdefault("machine", {
        "cpu_count": cpu_count,
        "platform": sys.platform,
    })
    payload["loadavg_1_5_15"] = [load1, load5, load15]
    payload["contended"] = bool(refuse_if_contended(load1, cpu_count, False)
                                is not None)
    for row in payload.get("rows", []):
        _stamp_load(row, load1, cpu_count)
    doc["git_commit"] = _git_commit()
    doc[section_key] = payload
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=2) + "\n")
    print(f"  wrote {section_key} -> {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rom", default=str(DEFAULT_ROM))
    ap.add_argument("--state", default=str(DEFAULT_STATE))
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 8, 16, 60])
    ap.add_argument("--frame-skip", type=int, default=4)
    ap.add_argument("--budget", type=float, default=3.0,
                    help="seconds to run each config")
    ap.add_argument("--warmup", type=int, default=16)
    ap.add_argument("--min-calls", type=int, default=200)
    ap.add_argument("--reps", type=int, default=1,
                    help="repeat each (mode, workers) config N times")
    ap.add_argument("--only-raw", action="store_true",
                    help="skip the preprocess-on pass")
    ap.add_argument("--allow-contended", action="store_true",
                    help="run even when the 1-minute loadavg is over "
                         "half of cpu_count")
    ap.add_argument("--out", default=None,
                    help="merge results into this JSON file")
    args = ap.parse_args()

    # Refuse before touching the ROM/state paths or building a Pool:
    # a contended box costs nothing but this check.
    try:
        l1, _l5, _l15 = os.getloadavg()
    except (OSError, AttributeError):
        l1 = None
    refusal = refuse_if_contended(l1, os.cpu_count(), args.allow_contended)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 1

    for pth in (args.rom, args.state):
        if not Path(pth).exists():
            print(f"missing: {pth}", file=sys.stderr)
            return 1

    modes = [True] if args.only_raw else [True, False]  # raw first
    result = run(args.rom, args.state, args.workers, args.frame_skip,
                 args.budget, args.warmup, args.min_calls, modes, args.reps)

    if args.out:
        _merge_out(Path(args.out), "throughput", result)

    return 0


if __name__ == "__main__":
    sys.exit(main())
