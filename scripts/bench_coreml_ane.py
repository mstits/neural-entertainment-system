#!/usr/bin/env python3
"""
Core ML / ANE inference bench for the policy network.

Compares three compute-unit targets for the same trained-shape CNN:

  - PyTorch MPS (GPU)
  - Core ML with `compute_units=ALL` (ANE preferred, GPU/CPU fallback)
  - Core ML with `compute_units=CPU_ONLY` (baseline)

What this measures: WALL-TIME per forward pass only. It does NOT
measure power. Any power-efficiency claims about the ANE are
asserted, not measured here -- verify with an external tool
(e.g. `powermetrics`) before quoting one.

Not a training-path optimization — training needs backprop which
ANE doesn't support.

Bench shape matches the trainer's: batch=16 × 4 × 84 × 84. Batch=1
is also measured since the replay viewer uses single-frame
inference.

Usage: .venv/bin/python scripts/bench_coreml_ane.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# Silence the "Torch version x has not been tested" coremltools warning
# since we know 2.11 works fine for our simple Nature-DQN.
os.environ.setdefault("COREMLTOOLS_DISABLE_TORCH_VERSION_WARNINGS", "1")

import numpy as np
import torch


NUM_ACTIONS = 6


def bench_mps(net, batch: int, iters: int, warmup: int = 20) -> float:
    dev = torch.device("mps")
    net = net.to(dev).eval()
    obs = torch.rand(batch, 4, 84, 84, device=dev)
    with torch.no_grad():
        for _ in range(warmup):
            _ = net(obs).argmax(dim=1).cpu().numpy()
    torch.mps.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            _ = net(obs).argmax(dim=1).cpu().numpy()
    torch.mps.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def bench_coreml(mlmodel_path: str, batch: int, iters: int, warmup: int = 20) -> float:
    import coremltools as ct
    m = ct.models.MLModel(mlmodel_path)
    obs = np.random.rand(batch, 4, 84, 84).astype(np.float32)
    spec = m.get_spec().description
    in_name = next(iter(spec.input)).name
    out_name = next(iter(spec.output)).name
    for _ in range(warmup):
        _ = m.predict({in_name: obs})[out_name]
    t0 = time.perf_counter()
    for _ in range(iters):
        out = m.predict({in_name: obs})[out_name]
        _ = out.argmax()
    return (time.perf_counter() - t0) * 1000.0


def _ane_verified(mlmodel) -> bool:
    """Best-effort check that the model's compute plan actually places
    ops on the ANE. coremltools' compute-plan API only exists on newer
    versions / macOS 15+ and its exact names vary, so any failure here
    returns False (caller then reports ANE as asserted-not-verified,
    which is the honest default)."""
    import coremltools as ct
    try:
        if not hasattr(ct, "compute_plan"):
            return False
        plan = ct.compute_plan.get_compute_plan(mlmodel)
        # Walk the plan's device descriptors looking for an ANE entry.
        # The class/attribute names vary by coremltools version, so
        # stringify and search -- a plan that mentions "ANE" in any
        # device descriptor means the ANE is in the schedule.
        return "ANE" in str(plan).upper()
    except Exception:
        return False


def main() -> int:
    import coremltools as ct  # raises if not installed

    from src.models.policy_network import PolicyNetwork

    batch_sizes = [1, 16]
    iters = 200
    results: list[tuple] = []

    for batch in batch_sizes:
        print(f"\n== batch_size = {batch} ==")
        net = PolicyNetwork(num_actions=NUM_ACTIONS).eval()

        # PyTorch MPS
        t_mps = bench_mps(net, batch, iters)
        results.append(("MPS", batch, t_mps))
        print(f"  MPS:              {t_mps:8.1f} ms  ({t_mps/iters:.3f} ms/fwd)")

        # Core ML export. 2026-12-18: compute_units=ALL lets the ANE
        # run ops but silently falls back to GPU/CPU where it can't --
        # the label below is honest about that. ANE execution is
        # ASSERTED-NOT-VERIFIED unless the compute-plan check in
        # _ane_verified() succeeds for this build of coremltools.
        example = torch.zeros(batch, 4, 84, 84)
        traced = torch.jit.trace(net.to("cpu"), example)
        for label, units in [
            ("CoreML(compute_units=ALL)", ct.ComputeUnit.ALL),
            ("CoreML(compute_units=CPU_ONLY)", ct.ComputeUnit.CPU_ONLY),
        ]:
            mlmodel = ct.convert(
                traced,
                inputs=[ct.TensorType(
                    name="obs", shape=(batch, 4, 84, 84), dtype=np.float32,
                )],
                outputs=[ct.TensorType(name="logits", dtype=np.float32)],
                convert_to="mlprogram",
                compute_units=units,
                minimum_deployment_target=ct.target.macOS14,
            )
            tmpath = f"/tmp/policy_ane_bench_b{batch}.mlpackage"
            mlmodel.save(tmpath)
            t_cml = bench_coreml(tmpath, batch, iters)
            extra = ""
            if units == ct.ComputeUnit.ALL:
                extra = ("  [ANE execution verified via compute plan]"
                         if _ane_verified(mlmodel)
                         else "  [ANE execution asserted, NOT verified]")
            results.append((label, batch, t_cml))
            print(f"  {label:32}  {t_cml:8.1f} ms  ({t_cml/iters:.3f} ms/fwd){extra}")

    print("\n== summary ==")
    print(f"{'target':32}{'batch':>8}{'ms/fwd':>12}{'vs MPS':>12}")
    print("-" * 64)
    for label, batch, t in results:
        if label == "MPS":
            ref = t
            print(f"{label:32}{batch:>8}{t/iters:>12.3f}{'1.000x':>12}")
            continue
        # Find MPS baseline for this batch.
        ref = next(x[2] for x in results if x[0] == "MPS" and x[1] == batch)
        ratio = t / ref
        print(f"{label:32}{batch:>8}{t/iters:>12.3f}{ratio:>11.3f}x")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
