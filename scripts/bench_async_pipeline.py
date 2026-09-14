#!/usr/bin/env python3
"""
Prove-out bench for the async pipeline optimization.

Measures two loops that do the same work:

  1. **Sync** — stack → forward → step, serially. Current trainer.
  2. **Async** — step (in a thread) concurrent with forward. Overlap
     the 10.1% MPS forward-pass budget with the 89.3% emulator step.

If the async loop is ≥5% faster, the trainer integration is worth
doing. If the numbers are statistical noise, the GIL / MPS dispatch
synchronization defeats the overlap and we pivot to CPU bulk-stepping
instead.

With --reps N each rep builds a fresh setup for each loop and runs
sync, mps-async and thread-async in that order, so the three loops
are paired within a rep. The table carries each loop's mean, sample
sd, 95 percent interval and rep list from scripts/bench_stats.py, and
the speedup lines carry the interval of the paired per-rep difference
(sync minus async): a difference interval that contains zero is
printed as not significantly different, which is the "statistical
noise" branch of the rule above.

Usage:
    .venv/bin/python scripts/bench_async_pipeline.py [--reps 5]
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import torch
import yaml

import nes_core
from scripts.bench_stats import format_summary, summarize_reps
from src.emulation.frame_utils import FrameStacker
from src.models.policy_network import PolicyNetwork, get_best_device


def _build_setup(workers: int, frame_skip: int, num_actions: int):
    rom = str(_REPO / "roms" / "zelda.nes")
    pool = nes_core.Pool(rom_path=rom, num_workers=workers, frame_skip=frame_skip)
    device = get_best_device()
    net = PolicyNetwork(num_actions=num_actions).to(device).eval()
    stackers = [FrameStacker(stack_size=4) for _ in range(workers)]
    init = pool.reset_all()
    for i, (frame, pp, _ram, _done) in enumerate(init):
        stackers[i].reset(frame, pp)
    # Warm up MPS (first forward compiles the graph).
    stacked = np.zeros((workers, 4, 84, 84), dtype=np.uint8)
    with torch.no_grad():
        obs_t = torch.from_numpy(stacked).to(device).float().div_(255.0)
        _ = net(obs_t).argmax(dim=1).cpu().numpy()
    if device == "mps":
        torch.mps.synchronize()
    return pool, net, stackers, device


def sync_loop(pool, net, stackers, device, steps: int, workers: int) -> float:
    stacked = np.zeros((workers, 4, 84, 84), dtype=np.uint8)
    for i in range(workers):
        stacked[i] = stackers[i]._view_oldest_to_newest()

    t0 = time.perf_counter()
    for _ in range(steps):
        # forward
        with torch.no_grad():
            obs_t = torch.from_numpy(stacked).to(device).float().div_(255.0)
            acts = net(obs_t).argmax(dim=1).cpu().numpy()
        if device == "mps":
            torch.mps.synchronize()

        # step
        results = pool.step_all([int(a) & 0xFF for a in acts])

        # stack
        for i, (frame, pp, _ram, _done) in enumerate(results):
            stacked[i] = stackers[i].push(frame, pp)
    return (time.perf_counter() - t0) * 1000.0


def mps_async_loop(pool, net, stackers, device, steps: int, workers: int) -> float:
    """MPS-native async overlap — no Python threads.

    PyTorch MPS dispatches kernels asynchronously; `net(obs)` returns a
    tensor handle immediately while the Metal kernel runs on the GPU.
    Only `.cpu()` / `.numpy()` / `mps.synchronize()` force a host-side
    wait.

    Strategy: kick off forward(t+1) IMMEDIATELY after we have stacked
    frames, BEFORE calling pool.step_all(t+1). MPS runs the kernel
    while Rust does emulator work (GIL-released). When we come back
    to materialise the acts after step_all returns, most of the
    forward's work is already done.

    This sidesteps the failed `threading.Thread` approach by exploiting
    async dispatch that's already there. No thread overhead.
    """
    stacked = np.zeros((workers, 4, 84, 84), dtype=np.uint8)
    for i in range(workers):
        stacked[i] = stackers[i]._view_oldest_to_newest()

    # Bootstrap forward — this one can't overlap with anything yet.
    with torch.no_grad():
        obs_t = torch.from_numpy(stacked).to(device).float().div_(255.0)
        logits_pending = net(obs_t)

    t0 = time.perf_counter()
    for _ in range(steps):
        # Materialise the prior forward pass's result. This blocks on
        # MPS iff the kernel hasn't finished yet. If the kernel has been
        # running during the prior iteration's step_all, we pay ~0 here.
        acts = logits_pending.argmax(dim=1).cpu().numpy()

        # Step the emulator — Rust releases the GIL, 20 ms.
        results = pool.step_all([int(a) & 0xFF for a in acts])

        # Stack this step's results.
        for i, (frame, pp, _ram, _done) in enumerate(results):
            stacked[i] = stackers[i].push(frame, pp)

        # Queue the NEXT forward pass. This returns immediately; the
        # Metal kernel runs on the GPU while we loop around to the
        # next step_all, which releases the GIL for 20 ms.
        with torch.no_grad():
            obs_t = torch.from_numpy(stacked).to(device).float().div_(255.0)
            logits_pending = net(obs_t)
    # Drain the final pending forward to keep timing honest.
    _ = logits_pending.argmax(dim=1).cpu().numpy()
    if device == "mps":
        torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def async_loop(pool, net, stackers, device, steps: int, workers: int) -> float:
    """Overlap forward(t+1) with step_all(t).

    Thread model:
    - Main thread runs forward passes + stack/book-keeping.
    - Worker thread blocks on pool.step_all inside Rust's
      `py.allow_threads` — GIL-released, Python main thread can make
      progress on the next forward pass concurrently.
    """
    stacked = np.zeros((workers, 4, 84, 84), dtype=np.uint8)
    for i in range(workers):
        stacked[i] = stackers[i]._view_oldest_to_newest()

    # Bootstrap: first forward to seed the pipeline (no overlap yet).
    with torch.no_grad():
        obs_t = torch.from_numpy(stacked).to(device).float().div_(255.0)
        next_acts = net(obs_t).argmax(dim=1).cpu().numpy()
    if device == "mps":
        torch.mps.synchronize()

    result_holder: dict = {"results": None}

    def run_step(actions):
        result_holder["results"] = pool.step_all([int(a) & 0xFF for a in actions])

    t0 = time.perf_counter()
    pending = threading.Thread(target=run_step, args=(next_acts,))
    pending.start()

    for step_idx in range(steps):
        # While pool.step_all runs on the worker thread, start the
        # NEXT forward pass on the main thread. We can't actually
        # compute next_next_acts yet because we need the stacked frames
        # from THIS step's results — so the main thread idles on MPS
        # until the worker thread finishes.
        #
        # Optimal overlap means "prior forward" and "current step" run
        # concurrently; the forward for the NEXT step has to wait for
        # this step's results. So the overlap is only worthwhile if
        # forward takes ~same time as the step's "stack + process"
        # overhead, which is small. Measure and see.
        pending.join()
        results = result_holder["results"]

        # stack (needs results)
        for i, (frame, pp, _ram, _done) in enumerate(results):
            stacked[i] = stackers[i].push(frame, pp)

        # Kick off the NEXT forward for step t+1 AND next_next step.
        # The forward kicked off here runs CONCURRENTLY with the step
        # that's about to be spawned below.
        with torch.no_grad():
            obs_t = torch.from_numpy(stacked).to(device).float().div_(255.0)
            future_acts = net(obs_t)

        # Actions for the upcoming pool step are the ones we computed
        # on the previous iteration. Spawn the step now so it runs
        # concurrently with the MPS dispatch we just kicked off.
        if step_idx + 1 < steps:
            acts_for_this_step = next_acts
            pending = threading.Thread(
                target=run_step, args=(acts_for_this_step,)
            )
            pending.start()

        # Wait on the forward pass we started above. This materialises
        # CPU-side numpy values.
        next_acts = future_acts.argmax(dim=1).cpu().numpy()
        if device == "mps":
            torch.mps.synchronize()

    # Drain any straggler step (last iteration spawned nothing).
    return (time.perf_counter() - t0) * 1000.0


LOOP_NAMES = ("sync", "mps-async", "thread-async")


def report_async(timings: dict, steps: int, workers: int) -> dict:
    """Print the loop table and the speedups from {loop: [ms per rep]}
    and return {loop: summary} plus a paired difference summary per
    async loop under "diff:<loop>". Speedup is the ratio of mean wall
    times; the paired difference is sync minus the loop, rep by rep,
    and its interval decides whether the loops differ at this n."""
    summaries = {name: summarize_reps(list(timings[name])) for name in LOOP_NAMES}
    n = summaries["sync"]["n_reps"]

    print(f"{'loop':14}{'ms total':>14}{'ms/step':>12}{'sps':>12}{'sd':>10}")
    print("-" * 64)
    for name in LOOP_NAMES:
        sm = summaries[name]
        t = sm["mean"]
        print(f"{name:14}{t:14.1f}{t / steps:12.3f}{workers * steps / (t / 1000):12.0f}{sm['sd']:10.1f}")
        if n > 1:
            print(f"{'':14}{format_summary(sm, 'ms')}")
    print()

    t_sync = summaries["sync"]["mean"]
    for name in LOOP_NAMES[1:]:
        t_loop = summaries[name]["mean"]
        pct = 100.0 * (t_sync - t_loop) / t_sync
        diffs = [s_ms - l_ms for s_ms, l_ms in zip(timings["sync"], timings[name])]
        diff = summarize_reps(diffs)
        summaries[f"diff:{name}"] = diff
        verdict = ("not significantly different from sync at this n"
                   if diff["ci_lo"] <= 0.0 <= diff["ci_hi"]
                   else ("faster than sync" if diff["mean"] > 0 else "slower than sync"))
        print(f"{name + ':':14}{t_sync / t_loop:.3f}x  ({pct:+.1f}% wall-time)")
        print(f"{'':14}paired sync minus {name}: {format_summary(diff, 'ms')}")
        print(f"{'':14}{verdict}")
    return summaries


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps", type=int, default=1,
                   help="run the three loops N times, paired within a rep")
    args = p.parse_args()
    if args.reps < 1:
        print("--reps must be at least 1", file=sys.stderr)
        return 2

    workers = 16
    frame_skip = 16
    steps = 200
    num_actions = 6

    timings = {name: [] for name in LOOP_NAMES}
    dev = None
    for _ in range(args.reps):
        pool_s, net_s, stack_s, dev = _build_setup(workers, frame_skip, num_actions)
        timings["sync"].append(sync_loop(pool_s, net_s, stack_s, dev, steps, workers))
        del pool_s, stack_s

        pool_m, net_m, stack_m, _ = _build_setup(workers, frame_skip, num_actions)
        timings["mps-async"].append(mps_async_loop(pool_m, net_m, stack_m, dev, steps, workers))
        del pool_m, stack_m

        pool_a, net_a, stack_a, _ = _build_setup(workers, frame_skip, num_actions)
        timings["thread-async"].append(async_loop(pool_a, net_a, stack_a, dev, steps, workers))
        del pool_a, stack_a

    print(f"device: {dev}, workers: {workers}, frame_skip: {frame_skip}, "
          f"steps: {steps}, reps: {args.reps}")
    print()
    report_async(timings, steps, workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
