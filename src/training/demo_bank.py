"""Fixed demonstration bank for demo-anchored PPO (DQfD-style).

A device-resident, immutable store of (obs, action) pairs from winning
demo trajectories. The vanilla-PPO minibatch loop draws a demo minibatch
alongside every on-policy minibatch and adds a supervised anchor loss
(see `src.training.ppo.demo_anchor_loss`), keeping the policy on the
demo manifold through a hard seam while the reward gradient sculpts the
parts behavior cloning alone cannot fit. The bank never receives policy
rollouts — self-collected data stays in the PPO buffers.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


class DemoBank:
    """Immutable bank of demo (obs float32 (M, D), act int64 (M,))."""

    def __init__(self, obs: torch.Tensor, acts: torch.Tensor, device) -> None:
        self.obs = obs.to(device)
        self.acts = acts.to(device)
        self.n = int(obs.shape[0])

    @classmethod
    def from_npz(cls, paths: Sequence[str], feature_dim: int,
                 num_actions: int, device) -> "DemoBank":
        """Load per-demo npz banks (keys obs_i (Li, D) int8 / act_i (Li,)).

        Guards (all bitten in practice): obs width must equal the net's
        input dim; actions must fit the action table; and each demo's obs
        rows must be substantially unique — a collector that stores views
        into a reused feature buffer produces a bank of identical rows,
        which is unfittable by construction (one input, many labels).
        """
        O, A = [], []
        widths: dict[int, list[str]] = {}
        for p in paths:
            d = np.load(str(p))
            obs_keys = sorted(k for k in d.files if k.startswith("obs_"))
            if not obs_keys:
                raise ValueError(
                    f"{p}: no obs_-prefixed keys — got {sorted(d.files)}; "
                    "this looks like a different npz schema (e.g. "
                    "state/action/next_state from gen_iq_transitions.py), "
                    "not a demo bank")
            rows = 0
            for k in obs_keys:
                j = k.split("_", 1)[1]
                o, a = d[k], d[f"act_{j}"]
                assert o.ndim == 2, f"{p}:{k} not 2D: {o.shape}"
                # F9b (2026-12-17): the dtype the docstring contract
                # states but never checked. int8 tile features are
                # signed [-128, 127]; a uint8 (0..255) or float bank
                # loaded without complaint shifts the whole input
                # distribution the anchor loss trains on -- refusing
                # loudly beats silently anchoring on the wrong scale.
                if o.dtype != np.int8:
                    raise ValueError(
                        f"{p}:{k} obs dtype is {o.dtype}, expected int8 "
                        "(demo-bank contract: signed int8 tile features)"
                    )
                widths.setdefault(o.shape[1], []).append(f"{p}:{k}")
                assert int(a.max()) < num_actions, \
                    f"{p}:act_{j} max {a.max()} >= {num_actions}"
                uniq = len(np.unique(o, axis=0))
                assert uniq > 0.5 * len(o), \
                    f"{p}:{k} only {uniq}/{len(o)} unique obs rows — " \
                    "buffer-aliased collection (store copies, not views)"
                rows += len(o)
                O.append(o)
                A.append(a)
            if rows == 0:
                raise ValueError(f"{p}: obs_-prefixed keys present but 0 rows")
        bad = {w: fs for w, fs in widths.items() if w != feature_dim}
        if bad:
            detail = ", ".join(f"{w}: {fs}" for w, fs in widths.items())
            raise ValueError(
                f"mismatched obs width across demo files (expected "
                f"feature_dim={feature_dim}): {detail}")
        assert O, f"no demos found in {list(paths)}"
        obs = torch.from_numpy(np.concatenate(O)).float()
        acts = torch.from_numpy(np.concatenate(A).astype(np.int64))
        return cls(obs, acts, device)

    def sample(self, batch: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.n, (batch,), device=self.obs.device)
        return self.obs[idx], self.acts[idx]
