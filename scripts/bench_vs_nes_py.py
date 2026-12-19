#!/usr/bin/env python3
"""Head-to-head throughput: nes-py (C++ reference) vs nes_core (Rust/ASM).

Reports frames/sec and multiples-of-realtime for:
  1. Single env, frame_skip=1 (raw per-frame stepping)
  2. Single env, frame_skip=4 (typical RL-training cadence)
  3. Parallel: 12 nes_core workers (Pool) vs 12 nes-py subprocesses

The Pool number is the one that actually drives training throughput.

The parallel nes-py timer opens only after all workers have reset and signalled
ready (see `_nes_py_worker` / `bench_nes_py_parallel` below), the same ready/start
barrier used by `scripts/bench_vs_nes_py_sweep.py`, so 12 process spawns, 12
`from nes_py import NESEnv` imports and 12 ROM loads do not sit inside nes-py's
denominator while nes_core's Pool construction sits outside nes_core's. Before
2026-09-08 the timer opened at `Process.start()`, biasing the parallel multiples
upward by an unrecorded amount; see docs/receipts/bench/nes_py_2026-09-08.md.

With --reps N every config runs N times, nes-py then nes_core within
each rep, and each side prints the mean, sample sd, 95 percent interval
and rep list from scripts/bench_stats.py. The printed multiple is the
ratio of means; beside it is the interval of the paired per-rep ratio
(nes_core rep i over nes-py rep i), so a multiple from one run is no
longer reported with the same confidence as one from seven.

Usage:
    .venv/bin/python scripts/bench_vs_nes_py.py [--reps 5]
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from scripts.bench_stats import format_summary, summarize_reps  # noqa: E402

ROM = str(REPO / "roms" / "CONTRA.NES")
FRAMES_SINGLE = 1200
STEPS_PARALLEL = 2000


def bench_nes_py_single(frame_skip: int) -> float:
    from nes_py import NESEnv

    env = NESEnv(ROM)
    env.reset()
    # NOTE (symmetric laziness, deliberate): first-frame lazy init is
    # INSIDE the timed region for both single-env arms below -- nes-py
    # pays its mapper/APU warm-up on its first timed step and nes_core
    # pays the equivalent on its first timed step. So the ratio is
    # fair even though both absolute fps numbers include one lazy
    # frame. Don't "fix" one arm without the other.
    t0 = time.perf_counter()
    steps = FRAMES_SINGLE // frame_skip
    for _ in range(steps):
        for _ in range(frame_skip):
            env.step(0)
    el = time.perf_counter() - t0
    env.close()
    return FRAMES_SINGLE / el


def bench_nes_core_single(frame_skip: int) -> float:
    import nes_core

    env = nes_core.NESEnvironment(ROM, frame_skip=frame_skip)
    env.reset()
    t0 = time.perf_counter()
    steps = FRAMES_SINGLE // frame_skip
    for _ in range(steps):
        env.step(0)
    el = time.perf_counter() - t0
    return FRAMES_SINGLE / el


def _nes_py_worker(rom: str, n_steps: int, frame_skip: int, ready_ev: mp.Event, start_ev: mp.Event, done_ev: mp.Event):
    """nes-py worker for multiprocess parallel test.

    Resets, does a 2-step warm-up, signals ready, then waits on the shared
    start barrier before the timed loop -- ported from
    scripts/bench_vs_nes_py_sweep.py:30-46 so the parent's timer can open
    after every worker has finished setup instead of before any of them start.
    """
    from nes_py import NESEnv

    env = NESEnv(rom)
    env.reset()
    for _ in range(2):
        for _ in range(frame_skip):
            env.step(0)
    ready_ev.set()
    start_ev.wait()
    for _ in range(n_steps):
        for _ in range(frame_skip):
            env.step(0)
    env.close()
    done_ev.set()


def bench_nes_py_parallel(num_workers: int, frame_skip: int) -> float:
    ctx = mp.get_context("spawn")
    ready = [ctx.Event() for _ in range(num_workers)]
    start = ctx.Event()
    done = [ctx.Event() for _ in range(num_workers)]
    procs = [
        ctx.Process(
            target=_nes_py_worker,
            kwargs=dict(
                rom=ROM,
                n_steps=STEPS_PARALLEL,
                frame_skip=frame_skip,
                ready_ev=ready[i],
                start_ev=start,
                done_ev=done[i],
            ),
        )
        for i in range(num_workers)
    ]
    for p in procs:
        p.start()
    for ev in ready:
        ev.wait()
    t0 = time.perf_counter()
    start.set()
    for ev in done:
        ev.wait()
    el = time.perf_counter() - t0
    for p in procs:
        p.join()
    total_frames = num_workers * STEPS_PARALLEL * frame_skip
    return total_frames / el


def bench_nes_core_pool(num_workers: int, frame_skip: int) -> float:
    import nes_core

    p = nes_core.Pool(rom_path=ROM, num_workers=num_workers, frame_skip=frame_skip)
    p.reset_all()
    # Warm-up
    for _ in range(2):
        p.step_all([0] * num_workers)
    t0 = time.perf_counter()
    for _ in range(STEPS_PARALLEL):
        p.step_all([0] * num_workers)
    el = time.perf_counter() - t0
    total_frames = num_workers * STEPS_PARALLEL * frame_skip
    return total_frames / el


def fmt(fps: float) -> str:
    return f"{fps:>10.0f} fps  ({fps/60:>6.1f}x realtime)"


CONFIGS = (
    ("fs1", "Single env, frame_skip=1 (raw per-frame stepping)",
     "nes-py:   ", "nes_core: "),
    ("fs4", "Single env, frame_skip=4 (typical RL cadence)",
     "nes-py:   ", "nes_core: "),
    ("par4", "12 parallel envs, frame_skip=4 (training workload)",
     "nes-py x12 (multiprocessing):", "nes_core Pool x12:           "),
    ("par16", "12 parallel envs, frame_skip=16 (aggressive RL)",
     "nes-py x12 (multiprocessing):", "nes_core Pool x12:           "),
)
SUMMARY_LABELS = {
    "fs1": "fs=1  single-env: ",
    "fs4": "fs=4  single-env: ",
    "par4": "fs=4  12-parallel:",
    "par16": "fs=16 12-parallel:",
}


def _measure(key: str, side: str) -> float:
    if key == "fs1":
        return bench_nes_py_single(1) if side == "py" else bench_nes_core_single(1)
    if key == "fs4":
        return bench_nes_py_single(4) if side == "py" else bench_nes_core_single(4)
    if key == "par4":
        return bench_nes_py_parallel(12, 4) if side == "py" else bench_nes_core_pool(12, 4)
    return bench_nes_py_parallel(12, 16) if side == "py" else bench_nes_core_pool(12, 16)


def report_head_to_head(timings: dict) -> dict:
    """Print the four head-to-head sections from
    {config: {"py": [fps per rep], "core": [fps per rep]}} and return
    {config: {"py": summary, "core": summary, "ratio": summary}}. The
    printed multiple is core mean over py mean; the ratio summary is
    the paired per-rep multiple with its own interval."""
    out = {}
    for key, title, py_label, core_label in CONFIGS:
        py = summarize_reps(list(timings[key]["py"]))
        core = summarize_reps(list(timings[key]["core"]))
        ratio = summarize_reps([c / p for c, p in zip(timings[key]["core"], timings[key]["py"])])
        out[key] = {"py": py, "core": core, "ratio": ratio}
        print(f"=== {title} ===")
        print(f"  {py_label} {fmt(py['mean'])}")
        if py["n_reps"] > 1:
            print(f"      {format_summary(py, 'fps', 0)}")
        print(f"  {core_label} {fmt(core['mean'])}    [{core['mean'] / py['mean']:.2f}x nes-py]")
        if core["n_reps"] > 1:
            print(f"      {format_summary(core, 'fps', 0)}")
            print(f"      paired multiple: {format_summary(ratio, 'x', 2)}")
        print()

    print("=== Summary (total frames/sec multiple, ratio of means) ===")
    for key, _title, _a, _b in CONFIGS:
        r = out[key]
        line = f"  {SUMMARY_LABELS[key]} {r['core']['mean'] / r['py']['mean']:5.2f}x"
        if r["ratio"]["n_reps"] > 1:
            line += f"  paired 95% CI [{r['ratio']['ci_lo']:.2f}, {r['ratio']['ci_hi']:.2f}]"
        print(line)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=1,
                    help="run every config N times, nes-py then nes_core per rep")
    args = ap.parse_args()
    if args.reps < 1:
        print("--reps must be at least 1", file=sys.stderr)
        return 2

    print(f"ROM:          {ROM}")
    print(f"CPU count:    {os.cpu_count()}")
    print(f"reps:         {args.reps}")
    print()

    timings = {key: {"py": [], "core": []} for key, _t, _a, _b in CONFIGS}
    for _ in range(args.reps):
        for key, _t, _a, _b in CONFIGS:
            timings[key]["py"].append(_measure(key, "py"))
            timings[key]["core"].append(_measure(key, "core"))
    report_head_to_head(timings)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
