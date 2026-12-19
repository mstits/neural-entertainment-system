"""
Performance benchmarks with regression thresholds.

Measures:
  * Frame-preprocessing throughput (ops/sec)
  * Policy forward pass latency (ms) on CPU and MPS
  * BC pretraining step time

Each benchmark runs --reps times (default 1) and prints the mean,
sample standard deviation, 95 percent interval and the rep list from
scripts/bench_stats.py. The baseline file stores that summary per
metric. If a baseline exists the gate compares intervals, not points:
a metric has regressed when the whole 95 percent interval for
candidate minus baseline lies below -REGRESSION_TOL times the baseline
mean (bench_stats.compare_intervals). A difference interval that
contains zero is printed as indistinguishable at this n. With one rep
on both sides the intervals are points and the gate reduces to the
old ratio test. First run creates the baseline.

Usage:
    python scripts/bench.py [--update-baseline] [--reps N]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.bench_stats import (  # noqa: E402
    coerce_summary, compare_intervals, print_summary, summarize_reps,
)
from src.utils import box_lock  # noqa: E402


BASELINE_PATH = Path(__file__).resolve().parent.parent / "bench_baseline.json"
PROVENANCE_KEY = "provenance"
REGRESSION_TOL = 0.10  # fail if the interval says 10% slower than baseline


def _time(fn, *args, warmup: int = 2, trials: int = 5, **kwargs) -> float:
    """Return the median of `trials` wall-clock times in seconds."""
    for _ in range(warmup):
        fn(*args, **kwargs)
    times = []
    for _ in range(trials):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    times.sort()
    return times[len(times) // 2]


def bench_preprocess_frame() -> float:
    from src.emulation.frame_utils import preprocess_frame
    frame = np.random.randint(0, 256, (240, 256, 3), dtype=np.uint8)
    def loop():
        for _ in range(200):
            preprocess_frame(frame)
    t = _time(loop)
    return 200.0 / t  # ops/sec


def bench_policy_forward(device: torch.device) -> float:
    from src.models.policy_network import PolicyNetwork
    net = PolicyNetwork(num_actions=12).to(device)
    net.eval()
    # Use random inputs (not zeros) so we measure real-world throughput.
    # Some conv kernels short-circuit on all-zero inputs, producing
    # over-optimistic numbers that don't match real training latency.
    g = torch.Generator(device="cpu").manual_seed(0)
    batch = torch.randint(
        0, 256, (8, 4, 84, 84), generator=g, dtype=torch.uint8
    ).to(device).float().div_(255.0)
    def loop():
        with torch.no_grad():
            for _ in range(50):
                net(batch)
        if device.type == "mps":
            torch.mps.synchronize()
    t = _time(loop)
    return (50.0 * 8) / t  # forward-pass-samples per second


# Pool throughput is measured by `make bench-hot`, which drives the real
# nes_core pool. The section that used to sit here imported two modules
# that were never committed, so `make bench` died on every run.

# A bench number has to be attributable to the code that produced it, so
# every run records commit, branch and merge-base with main. A field is
# None when git is absent.
def _git_provenance() -> dict:
    fields = {
        "git_head": ("git", "rev-parse", "HEAD"),
        "git_branch": ("git", "rev-parse", "--abbrev-ref", "HEAD"),
        "git_merge_base_with_main": ("git", "merge-base", "HEAD", "main"),
    }
    out = {}
    for name, cmd in fields.items():
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=10
            )
            out[name] = proc.stdout.strip() if proc.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            out[name] = None
    return out


def bench_bc_pretrain_step() -> float:
    from src.models.policy_network import PolicyNetwork
    import torch.nn.functional as F
    net = PolicyNetwork(num_actions=12)
    g = torch.Generator(device="cpu").manual_seed(0)
    # Random states + varied labels — zero-init produces over-optimistic
    # numbers (cross-entropy on identical labels gives a degenerate loss
    # surface that some optimizers short-circuit on).
    states = torch.rand(128, 4, 84, 84, generator=g)
    actions = torch.randint(0, 12, (128,), generator=g, dtype=torch.long)
    optim = torch.optim.Adam(net.parameters(), lr=1e-3)
    def loop():
        for _ in range(20):
            logits = net(states)
            loss = F.cross_entropy(logits, actions)
            optim.zero_grad()
            loss.backward()
            optim.step()
    t = _time(loop, warmup=1, trials=3)
    return 20.0 / t  # steps/sec


def collect(reps: int, use_mps: bool) -> dict:
    """Run every bench reps times and return {metric: summary}."""
    benches = [
        ("preprocess_ops_per_sec", bench_preprocess_frame),
        ("policy_forward_cpu_samples_per_sec",
         lambda: bench_policy_forward(torch.device("cpu"))),
    ]
    if use_mps:
        benches.append(("policy_forward_mps_samples_per_sec",
                        lambda: bench_policy_forward(torch.device("mps"))))
    benches += [
        ("bc_pretrain_steps_per_sec", bench_bc_pretrain_step),
    ]
    results = {}
    for name, fn in benches:
        print(f"{name} ...")
        results[name] = summarize_reps([fn() for _ in range(reps)])
    return results


def report(results: dict, baseline, tol: float = REGRESSION_TOL) -> list:
    """Print every metric's summary and, when a baseline is given, the
    interval comparison for each metric present in both. Returns the
    list of (metric, verdict) pairs that regressed. baseline is a dict
    of {metric: summary or bare number} or None."""
    print()
    print("Results:")
    for k, v in results.items():
        if k == PROVENANCE_KEY:
            continue
        print_summary(f"  {k}", v, digits=1, width=40)
    if baseline is None:
        return []

    print()
    regressions = []
    for k, v in results.items():
        if k == PROVENANCE_KEY:
            continue
        base_raw = baseline.get(k)
        if base_raw is None:
            continue
        base = coerce_summary(base_raw)
        verdict = compare_intervals(v, base, tol)
        ratio = verdict["ratio"]
        arrow = "=" if abs(ratio - 1) < 0.02 else ("up" if ratio > 1 else "down")
        print(f"  vs baseline {arrow:4} {k}: {v['mean']:.1f} / {base['mean']:.1f} "
              f"= {ratio:.2f}x, diff 95% CI [{verdict['diff_lo']:.1f}, "
              f"{verdict['diff_hi']:.1f}] vs floor {verdict['floor']:.1f} "
              f"(n {v['n_reps']} vs {base['n_reps']})")
        if verdict["indistinguishable"]:
            print("    indistinguishable from baseline at this n")
        if verdict["regressed"]:
            regressions.append((k, verdict))
    return regressions


def main() -> int:
    box_lock.guard("bench")
    p = argparse.ArgumentParser()
    p.add_argument("--update-baseline", action="store_true")
    p.add_argument("--reps", type=int, default=1,
                   help="repeat every bench N times and report the interval")
    args = p.parse_args()
    if args.reps < 1:
        print("--reps must be at least 1", file=sys.stderr)
        return 2

    results = collect(args.reps, torch.backends.mps.is_available())
    # Rides in the same JSON as the metrics; report() skips it.
    results[PROVENANCE_KEY] = _git_provenance()

    if args.update_baseline or not BASELINE_PATH.exists():
        report(results, None)
        BASELINE_PATH.write_text(json.dumps(results, indent=2))
        print(f"\nBaseline written to {BASELINE_PATH.name}")
        return 0

    baseline = json.loads(BASELINE_PATH.read_text())
    regressions = report(results, baseline)

    if regressions:
        print(f"\nREGRESSION: {len(regressions)} metrics regressed >{int(REGRESSION_TOL*100)}% "
              f"by interval")
        for k, verdict in regressions:
            print(f"  {k}: {verdict['ratio']:.2f}x baseline, diff 95% CI "
                  f"[{verdict['diff_lo']:.1f}, {verdict['diff_hi']:.1f}] "
                  f"below floor {verdict['floor']:.1f}")
        return 1

    print("\nAll metrics within tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
