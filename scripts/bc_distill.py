"""Behavioral-cloning distillation of Go-Explore solution trajectories.

Stage 2 of the research-grounded pipeline (Blueprint §2C): take the (tile-obs,
action) demo pairs produced by replay_to_demos.py from the Go-Explore solver's
solution traces, and BC-pretrain a TilePolicyNetwork to reproduce them. This is
the first (imitation) half of distillation; sticky fine-tune / DAgger
robustification is a separate step.

Saves a checkpoint eval_game.py can load (shape-inferred), so the honest gate is
  eval_game.py --profile <p> --checkpoint <out>/vanilla_ppo_iter_00000.pt \
      --sequential --level-clear [--sticky-prob 0.25 --start-jitter 16]

Holdout: with 2+ demo files, whole files are held out (never rows) so
holdout accuracy cannot be inflated by near-duplicate consecutive frames
of the same trajectory leaking into both splits. A single matched file
falls back to a contiguous tail row split, and says so. --min-holdout-acc
gates the save on holdout accuracy only; train accuracy is still printed
but never drives the refusal (a memorized trajectory reaches 1.000 train
accuracy and can still fail completely off-distribution).
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.models.tile_policy import TilePolicyNetwork  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--demos", required=True,
                    help="Glob of .npz demo files (obs_0, act_0).")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--out", required=True, help="Checkpoint dir to write.")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--trunk-dim", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout-frac", type=float, default=0.1,
                    help="Fraction of demos held out for holdout eval. "
                         "With 2+ demo files, whole files are held out "
                         "(at least one). A single matched file falls "
                         "back to a contiguous tail row split.")
    ap.add_argument("--min-holdout-acc", type=float, default=0.0,
                    help="Refuse to save (exit 1, no checkpoint written) "
                         "if holdout accuracy is below this floor. "
                         "Default 0.0 keeps existing callers (e.g. "
                         "engine_driver.py's anchor_* action) saving "
                         "unconditionally.")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    profile = yaml.safe_load(Path(args.profile).read_text())
    num_actions = len(profile["action_space"])

    files = sorted(glob.glob(args.demos))
    if not files:
        raise SystemExit(f"no demos matched {args.demos!r}")

    per_file = []
    for f in files:
        d = np.load(f)
        per_file.append((f, d["obs_0"].astype(np.float32),
                          d["act_0"].astype(np.int64)))

    if len(files) >= 2:
        # Hold out whole files, never rows: consecutive frames of one
        # trajectory are near-duplicates, so a row-level split leaks
        # train-distribution rows into "holdout" and the gate below
        # would be decorative.
        n_holdout_files = max(1, round(args.holdout_frac * len(files)))
        n_holdout_files = min(n_holdout_files, len(files) - 1)
        holdout_names = {f for f, _, _ in per_file[-n_holdout_files:]}
        train_parts = [(o, a) for f, o, a in per_file if f not in holdout_names]
        holdout_parts = [(o, a) for f, o, a in per_file if f in holdout_names]
        print(f"[bc] holdout: {n_holdout_files} of {len(files)} demo "
              f"files held out whole "
              f"({sorted(Path(f).name for f in holdout_names)})",
              flush=True)
    else:
        f, o, a = per_file[0]
        n_rows = o.shape[0]
        n_holdout_rows = max(1, round(args.holdout_frac * n_rows)) \
            if n_rows > 1 else 0
        split = n_rows - n_holdout_rows
        train_parts = [(o[:split], a[:split])]
        holdout_parts = [(o[split:], a[split:])] if n_holdout_rows else []
        print(f"[bc] only one demo file matched -- falling back to a "
              f"contiguous tail row split for holdout "
              f"({n_holdout_rows} of {n_rows} rows)", flush=True)

    obs = np.concatenate([o for o, _ in train_parts], axis=0)
    act = np.concatenate([a for _, a in train_parts], axis=0)
    feature_dim = obs.shape[1]

    if holdout_parts:
        holdout_obs = np.concatenate([o for o, _ in holdout_parts], axis=0)
        holdout_act = np.concatenate([a for _, a in holdout_parts], axis=0)
    else:
        holdout_obs = np.zeros((0, feature_dim), dtype=np.float32)
        holdout_act = np.zeros((0,), dtype=np.int64)

    print(f"[bc] {len(files)} demos -> {obs.shape[0]} train pairs, "
          f"{holdout_obs.shape[0]} holdout pairs, feature_dim="
          f"{feature_dim}, num_actions={num_actions}", flush=True)
    # Class balance (BC on a right-biased trajectory is imbalanced).
    binc = np.bincount(act, minlength=num_actions)
    print(f"[bc] action histogram: {binc.tolist()}", flush=True)

    X = torch.from_numpy(obs)
    Y = torch.from_numpy(act)
    Xh = torch.from_numpy(holdout_obs)
    Yh = torch.from_numpy(holdout_act)
    net = TilePolicyNetwork(num_actions=num_actions, feature_dim=feature_dim,
                            hidden_dim=args.hidden_dim, trunk_dim=args.trunk_dim)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    n = X.shape[0]
    net.train()
    for ep in range(args.epochs):
        perm = torch.randperm(n)
        tot_loss = tot_correct = 0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            xb, yb = X[idx], Y[idx]
            logits, _ = net.forward_ac(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot_loss += float(loss.detach()) * len(idx)
            tot_correct += int((logits.argmax(-1) == yb).sum())
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"[bc] epoch {ep:3d}  loss={tot_loss/n:.4f}  "
                  f"train_acc={tot_correct/n:.3f}", flush=True)

    train_acc = tot_correct / n
    net.eval()
    with torch.no_grad():
        if Xh.shape[0] > 0:
            h_logits, _ = net.forward_ac(Xh)
            holdout_acc = float((h_logits.argmax(-1) == Yh).float().mean())
        else:
            holdout_acc = 0.0
    net.train()
    print(f"[bc] final  train_acc={train_acc:.3f}  "
          f"holdout_acc={holdout_acc:.3f}", flush=True)

    if holdout_acc < args.min_holdout_acc:
        print(f"[bc] holdout_acc={holdout_acc:.3f} is below "
              f"--min-holdout-acc={args.min_holdout_acc:.3f} -- NOT saved",
              flush=True)
        return 1

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "vanilla_ppo_iter_00000.pt"
    torch.save({"net_state_dict": {k: v.detach().cpu()
                                   for k, v in net.state_dict().items()},
                "iter": 0, "provenance": "bc_distill",
                "demos": files}, str(ckpt))
    print(f"[bc] saved {ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
