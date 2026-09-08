#!/usr/bin/env python3
"""Scratch measurement harness for BL-27.

Forked from scripts/bench_vs_nes_py.py at HEAD 3a2d6864af43f9a369b4c304a7964993c067ccd3
in /Users/stits/Documents/macos-emulation-and-training. REPO is pinned to that repo
(not derived from __file__, since this copy lives in scratch and
`Path(__file__).resolve().parent.parent` would resolve to the scratch tree, breaking
the ROM path) so the ROM and nes_core come from the real repo unchanged.

Runs ONE (variant, steps, frame_skip) condition and writes one rep JSON with:
  nes_py_fps, nes_core_fps, el_py, el_core, loadavg_1m, variant, steps, frame_skip,
  num_workers.

variant=asymmetric reproduces today's bench_vs_nes_py.py:68-82 exactly (timer opens
before Process.start(), workers do not signal readiness).

variant=barrier ports the ready/start barrier from scripts/bench_vs_nes_py_sweep.py:30-74
into _nes_py_worker / bench_nes_py_parallel: each worker resets, does a 2-step warm-up,
signals ready, then waits on a shared start Event; the parent times from after all 12
workers have signalled ready (`for ev in ready: ev.wait()`) rather than from before
`Process.start()`.

nes_core side (bench_nes_core_pool) is unchanged from scripts/bench_vs_nes_py.py:85-98
in both variants -- construction, reset_all, 2-step warm-up, THEN t0 -- since BL-27 is
about symmetrizing the nes-py side to match, not about changing the nes_core side.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/Users/stits/Documents/macos-emulation-and-training")
sys.path.insert(0, str(REPO))

ROM = str(REPO / "roms" / "CONTRA.NES")


def loadavg_1m() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.loadavg"], text=True).strip()
    # format: "{ 3.28 3.53 3.58 }"
    parts = out.strip("{}").split()
    return float(parts[0])


# ---------------------------------------------------------------------------
# nes_core side: identical in both variants (scripts/bench_vs_nes_py.py:85-98)
# ---------------------------------------------------------------------------
def bench_nes_core_pool(num_workers: int, frame_skip: int, steps: int) -> tuple[float, float]:
    import nes_core

    p = nes_core.Pool(rom_path=ROM, num_workers=num_workers, frame_skip=frame_skip)
    p.reset_all()
    for _ in range(2):
        p.step_all([0] * num_workers)
    t0 = time.perf_counter()
    for _ in range(steps):
        p.step_all([0] * num_workers)
    el = time.perf_counter() - t0
    total_frames = num_workers * steps * frame_skip
    return total_frames / el, el


# ---------------------------------------------------------------------------
# nes-py side, ASYMMETRIC variant: verbatim port of :55-82
# ---------------------------------------------------------------------------
def _nes_py_worker_asymmetric(rom: str, n_steps: int, frame_skip: int, done_ev):
    from nes_py import NESEnv

    env = NESEnv(rom)
    env.reset()
    for _ in range(n_steps):
        for _ in range(frame_skip):
            env.step(0)
    env.close()
    done_ev.set()


def bench_nes_py_parallel_asymmetric(num_workers: int, frame_skip: int, steps: int) -> tuple[float, float]:
    ctx = mp.get_context("spawn")
    evs = [ctx.Event() for _ in range(num_workers)]
    procs = [
        ctx.Process(target=_nes_py_worker_asymmetric, args=(ROM, steps, frame_skip, evs[i]))
        for i in range(num_workers)
    ]
    t0 = time.perf_counter()
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    el = time.perf_counter() - t0
    total_frames = num_workers * steps * frame_skip
    return total_frames / el, el


# ---------------------------------------------------------------------------
# nes-py side, BARRIER variant: ported from scripts/bench_vs_nes_py_sweep.py:30-74
# ---------------------------------------------------------------------------
def _nes_py_worker_barrier(rom: str, n_steps: int, frame_skip: int, ready_ev, start_ev, done_ev):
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


def bench_nes_py_parallel_barrier(num_workers: int, frame_skip: int, steps: int) -> tuple[float, float]:
    ctx = mp.get_context("spawn")
    ready = [ctx.Event() for _ in range(num_workers)]
    start = ctx.Event()
    done = [ctx.Event() for _ in range(num_workers)]
    procs = [
        ctx.Process(
            target=_nes_py_worker_barrier,
            args=(ROM, steps, frame_skip, ready[i], start, done[i]),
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
    total_frames = num_workers * steps * frame_skip
    return total_frames / el, el


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["asymmetric", "barrier"], required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--frame-skip", type=int, required=True)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    loadavg_before = loadavg_1m()

    if args.variant == "asymmetric":
        py_fps, el_py = bench_nes_py_parallel_asymmetric(args.num_workers, args.frame_skip, args.steps)
    else:
        py_fps, el_py = bench_nes_py_parallel_barrier(args.num_workers, args.frame_skip, args.steps)

    loadavg_mid = loadavg_1m()

    core_fps, el_core = bench_nes_core_pool(args.num_workers, args.frame_skip, args.steps)

    loadavg_after = loadavg_1m()

    record = {
        "variant": args.variant,
        "steps": args.steps,
        "frame_skip": args.frame_skip,
        "num_workers": args.num_workers,
        "nes_py_fps": py_fps,
        "nes_core_fps": core_fps,
        "el_py": el_py,
        "el_core": el_core,
        "multiple": core_fps / py_fps,
        "loadavg_1m": loadavg_before,
        "loadavg_before": loadavg_before,
        "loadavg_mid": loadavg_mid,
        "loadavg_after": loadavg_after,
        "rom_sha256": "26541a5550ee22deeb3d5484e4a96130219b58cff74d068fb1eb6567fa5e5519",
        "repo_head": "3a2d6864af43f9a369b4c304a7964993c067ccd3",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
