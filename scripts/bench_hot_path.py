#!/usr/bin/env python3
"""
Per-component trainer hot-path benchmark.

Runs a representative load on an M4 Max and reports wall-clock time
spent in each layer:

  - Pool.step_all (Rust: emulator step + preprocess + RAM snapshot)
  - Reward compute (Rust via nes_core.build_reward_function)
  - Policy forward (PyTorch MPS)
  - Audio drain+push (Rust + sounddevice-compatible callback)
  - Narrator observe
  - DepthTracker observe
  - Python bookkeeping (stacker push, action table lookup)

Output is a single table. Use as the baseline for optimization work:
"which layer is eating the budget" questions answerable without
guessing. With --reps N the step loop runs N times on the same pool
and every layer's row carries the mean, sample sd, 95 percent
interval and rep list from scripts/bench_stats.py, so two runs can be
told apart from noise.

Usage:
    .venv/bin/python scripts/bench_hot_path.py [--rom roms/zelda.nes]
                                               [--profile configs/zelda.yaml]
                                               [--workers 16]
                                               [--steps 200]
                                               [--reps 5]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import torch
import yaml

import nes_core
from src.emulation.frame_utils import FrameStacker
from src.models.policy_network import PolicyNetwork, get_best_device
from src.training.depth_tracker import DepthTracker
from src.training.narrator import Narrator
from src.training.profile_utils import action_space_to_bitmasks
from scripts.bench_stats import format_summary, summarize_reps
from src.utils import box_lock
from src.utils.reward_functions import build_reward_function

BUCKET_NAMES = (
    "pool_step",
    "stacker_push",
    "policy_forward",
    "reward_compute",
    "narrator",
    "depth_tracker",
    "audio_drain",
)
WALL_KEY = "wall"


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def main() -> int:
    box_lock.guard("bench_hot_path")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rom", default=str(_REPO / "roms" / "zelda.nes"))
    p.add_argument("--profile", default=str(_REPO / "configs" / "zelda.yaml"))
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--frame-skip", type=int, default=16)
    p.add_argument("--reps", type=int, default=1,
                   help="run the step loop N times and report intervals")
    p.add_argument(
        "--headless",
        action="store_true",
        default=bool(__import__("os").environ.get("NES_BENCH_HEADLESS")),
        help="Call pool.set_headless(true) — skips the 184 KB RGB "
             "unpack per step. Use in PGO profile-gen runs so the "
             "headless code path gets covered by the emitted profile.",
    )
    args = p.parse_args()
    if args.reps < 1:
        print("--reps must be at least 1", file=sys.stderr)
        return 2

    rom = Path(args.rom)
    if not rom.exists():
        print(f"ROM not found: {rom}", file=sys.stderr)
        return 1

    profile_data = yaml.safe_load(Path(args.profile).read_text())
    action_space = profile_data["action_space"]
    num_actions = len(action_space)

    device = get_best_device()
    print(f"== hot-path bench ==")
    print(f"  rom:       {rom}")
    print(f"  profile:   {profile_data.get('name', '?')}")
    print(f"  workers:   {args.workers}")
    print(f"  steps:     {args.steps}")
    print(f"  frame_skip:{args.frame_skip}")
    print(f"  reps:      {args.reps}")
    print(f"  device:    {device}")
    print()

    # Initialise the pieces the trainer assembles.
    pool = nes_core.Pool(
        rom_path=str(rom),
        num_workers=args.workers,
        frame_skip=args.frame_skip,
    )
    if args.headless and hasattr(pool, "set_headless"):
        pool.set_headless(True)
        print(f"  headless:  True (skipping RGB unpack)")
    net = PolicyNetwork(num_actions=num_actions).to(device).eval()
    rewards = [build_reward_function(profile_data) for _ in range(args.workers)]
    for r in rewards:
        r.reset()
    stackers = [FrameStacker(stack_size=4) for _ in range(args.workers)]
    narrator = Narrator(rng_seed=0)
    depth = DepthTracker(profile_data.get("name", "generic"))

    # Warm-up: reset all + initial stacker fill. This prevents the first
    # step from skewing the numbers.
    t0 = _now_ms()
    init = pool.reset_all()
    init_dt = _now_ms() - t0
    for i, (frame, pp, _ram, _done) in enumerate(init):
        stackers[i].reset(frame, pp)

    # Warm up MPS (the first forward compiles kernels, as in
    # bench_async_pipeline.py) so the first timed forward isn't paying
    # one-time JIT/compile cost.
    _warm_obs = torch.zeros((args.workers, 4, 84, 84), dtype=torch.uint8)
    with torch.no_grad():
        _warm_t = _warm_obs.to(device).float().div_(255.0)
        _ = net(_warm_t).argmax(dim=1).cpu().numpy()
    if device == "mps":
        torch.mps.synchronize()

    runs = [
        run_once(pool, net, rewards, stackers, narrator, depth, device,
                 action_space, args.workers, args.steps)
        for _ in range(args.reps)
    ]
    report_hot_path(runs, args.steps, args.workers, init_dt)
    return 0


def run_once(pool, net, rewards, stackers, narrator, depth, device,
             action_space, workers: int, steps: int) -> dict:
    """One pass of the step loop. Returns the ms spent in each layer,
    keyed by BUCKET_NAMES, plus WALL_KEY, the wall time of the whole
    loop including the untimed glue between the layers."""
    num_actions = len(action_space)
    buckets: dict[str, float] = {name: 0.0 for name in BUCKET_NAMES}

    # Fixed actions (cycle through action space): we're benching layers,
    # not policy exploration. Simpler and more reproducible.
    action_cycle = np.arange(num_actions, dtype=np.int64)

    for r in rewards:
        r.reset()
    prev_breakdown = [dict(r.breakdown) for r in rewards]

    # The trainer's own action-index to NES bitmask table.
    bitmask_table = action_space_to_bitmasks(action_space)

    t_wall_start = time.perf_counter()
    for step_idx in range(steps):
        # --- Pool.step_all -----------------------------------------
        action_idx = action_cycle[step_idx % num_actions]
        bitmask = bitmask_table[int(action_idx)]
        actions = [bitmask] * workers
        t = _now_ms()
        results = pool.step_all(actions)
        buckets["pool_step"] += _now_ms() - t

        # --- Stacker push ------------------------------------------
        t = _now_ms()
        stacked = np.zeros((workers, 4, 84, 84), dtype=np.uint8)
        for i, (frame, pp, _ram, _done) in enumerate(results):
            stacked[i] = stackers[i].push(frame, pp)
        buckets["stacker_push"] += _now_ms() - t

        # --- Policy forward ---------------------------------------
        t = _now_ms()
        with torch.no_grad():
            obs_t = torch.from_numpy(stacked).to(device).float().div_(255.0)
            logits = net(obs_t)
            acts = logits.argmax(dim=1).cpu().numpy()
        if device == "mps":
            torch.mps.synchronize()
        buckets["policy_forward"] += _now_ms() - t
        del acts  # not used further

        # --- Reward compute (all workers) --------------------------
        t = _now_ms()
        for i, (_frame, _pp, ram, _done) in enumerate(results):
            rewards[i].compute(bytes(ram), action=bitmask)
        buckets["reward_compute"] += _now_ms() - t

        # --- Narrator observe -------------------------------------
        t = _now_ms()
        for i in range(workers):
            new_bd = dict(rewards[i].breakdown)
            narrator.observe(i, f"w{i}", prev_breakdown[i], new_bd)
            prev_breakdown[i] = new_bd
        buckets["narrator"] += _now_ms() - t

        # --- DepthTracker observe ---------------------------------
        t = _now_ms()
        for i, (_frame, _pp, ram, _done) in enumerate(results):
            depth.observe(bytes(ram), i, f"w{i}", 0)
        buckets["depth_tracker"] += _now_ms() - t

        # --- Audio drain ------------------------------------------
        t = _now_ms()
        for i in range(workers):
            _ = pool.drain_audio(i)
        buckets["audio_drain"] += _now_ms() - t

    buckets[WALL_KEY] = (time.perf_counter() - t_wall_start) * 1000.0
    return buckets


def report_hot_path(runs: list, steps: int, workers: int,
                    init_dt: float = 0.0) -> dict:
    """Print the per-layer table from a list of run_once results and
    return {layer: summary} plus "TOTAL" (the timed layers) and, when the
    runs carry it, WALL_KEY. Percentages are of the mean total; the interval line under each row is the layer's
    own 95 percent interval across reps."""
    names = [k for k in runs[0] if k != WALL_KEY]
    summaries = {name: summarize_reps([r[name] for r in runs]) for name in names}
    totals = [sum(r[name] for name in names) for r in runs]
    # Throughput is over the wall time of the loop: the untimed glue
    # between layers is real per-step cost.
    walls = [r.get(WALL_KEY, total) for r, total in zip(runs, totals)]
    summaries["TOTAL"] = summarize_reps(totals)
    mean_total = summaries["TOTAL"]["mean"]
    n = len(runs)

    print(f"{'layer':22}{'ms':>12}{'% of total':>12}{'ms/step':>12}{'sd':>10}")
    print("-" * 68)
    for name in sorted(names, key=lambda k: -summaries[k]["mean"]):
        sm = summaries[name]
        pct = 100.0 * sm["mean"] / max(mean_total, 1e-9)
        per = sm["mean"] / steps
        print(f"{name:22}{sm['mean']:12.1f}{pct:12.1f}{per:12.3f}{sm['sd']:10.1f}")
        if n > 1:
            print(f"{'':22}{format_summary(sm, 'ms')}")
    print("-" * 68)
    tot = summaries["TOTAL"]
    print(f"{'TOTAL':22}{tot['mean']:12.1f}{100.0:12.1f}{tot['mean'] / steps:12.3f}{tot['sd']:10.1f}")
    print(f"{'':22}{format_summary(tot, 'ms')}")
    summaries[WALL_KEY] = summarize_reps(walls)
    print(f"{'WALL (incl. glue)':22}{summaries[WALL_KEY]['mean']:12.1f}")
    print(f"{'pool.reset_all (init)':22}{init_dt:12.1f}")
    print()
    worker_steps = workers * steps
    sps = summarize_reps([worker_steps / (t / 1000.0) for t in walls])
    print(f"worker-steps: {worker_steps} per rep, reps: {n}")
    print(f"sps (total/wall): {format_summary(sps, 'sps', 0)}")
    summaries["sps"] = sps
    return summaries


if __name__ == "__main__":
    sys.exit(main())
