"""Deterministic action replay -> DemoBank-compatible npz.

(root save-state, action sequence) in; (obs, action) anchor pairs out,
rendered through the profile's encoder exactly as the trainer's
collection path builds them (resolve_encoder + TileFeatureStacker).
This is the ONE renderer downstream of every 2-1 demo generator
(go_explore_2_1.py solutions, searched sequences, banked prefixes), so
every bank the DQfD anchor consumes shares one obs-assembly path.

Replay convention (matches robustify_level.run_episode and the banked
ep231 prefix — verified: the prefix lands at gx1966 only under it):
load the root blob, take ONE NOOP step to materialize RAM, seed the
stacker from it, then step the actions in order. Pair i is (stacked
features BEFORE action i, action i).

--cold-boot is a second, mutually exclusive entry mode for a tape that
was captured from a cold `reset()` rather than from a saved state (no
root blob exists to load). It skips both load_worker_state and the
materialize NOOP; the stacker is seeded straight from the RAM already
sitting in Pool.reset_all()'s own return value, so the first obs comes
from a reset, never from a step.

--masks changes what --actions holds: instead of indices into the
profile's action_space, it holds raw NES controller bitmask bytes
(0-255) applied to the emulator unchanged. Each byte is labelled by
looking it up in the profile's own action_space table
(bitmasks.index(mask)); a byte absent from that table (e.g. START,
never a trained action) still steps the emulator so downstream frames
stay in sync, but is not emitted as a row; it is tallied in the
sidecar under unlabelled_steps / unlabelled_masks instead.

Rows are stored as copies: the stacker reuses a single output buffer,
and a collector that stores views produces a bank of identical rows —
the aliasing failure DemoBank.from_npz's uniqueness guard rejects.

NOTE: the profile must name the encoder the consuming net was trained
on. The Run B anchor bank is v2 (smb_tiles_pos, 178 x 4 = 712 wide);
configs/smb_oneshot_tiles.yaml is the v1 175-dim encoder and will NOT
produce 712-wide rows.

Usage:
  python scripts/replay_to_demos.py \
      --start-state checkpoints/harvested_seeds/seed_2_1_gx1421_runway.state \
      --actions checkpoints/harvested_seeds/ep231_prefix_actions.npy \
      --profile checkpoints/mario_2_1_runB/weld_2_1_runB.yaml \
      --out checkpoints/harvested_seeds/demos_2_1_ep231.npz \
      [--root-id gx1421_runway]

  python scripts/replay_to_demos.py \
      --cold-boot --masks \
      --actions docs/receipts/full_run/full_tape.npy \
      --profile configs/smb_4_4_micro.yaml \
      --out demos/full_tape_11way.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from nes_core import Pool  # noqa: E402
from src.emulation.frame_utils import TileFeatureStacker  # noqa: E402
from src.training.profile_utils import (  # noqa: E402
    action_space_to_bitmasks, resolve_encoder,
)

ROM = str(REPO / "roms/Super Mario Bros. (World).nes")


def _run_replay(pool, bitmasks, extractor, stacker, actions, *,
                 start_state_bytes: bytes | None, cold_boot: bool,
                 masks_mode: bool):
    """Drive `pool` through `actions`, returning (rows, final_ram,
    unlabelled_masks). Pure sequencing logic, factored out of main()
    so it can be driven against a stub pool in tests without a real
    ROM.

    Convention preserved from the original single-mode script: pair i
    is (stacked features BEFORE action/mask i, label i). Under
    cold_boot the first obs comes straight from reset_all()'s own RAM
    (index 2 of its (frame, preprocessed, ram, done) tuple, the same
    slot step_all's return uses; nes_core/src/pool.rs's
    `build_result_list` gives both the identical 4-tuple shape, so
    there is no separate "index 1" convention for reset_all despite
    the stale usage-example comment in pool.rs's doc block). Under
    --start-state, behaviour is byte-identical to before: one NOOP
    step after loading the state materializes the first RAM.
    """
    r0 = pool.reset_all()
    if cold_boot:
        ram = r0[0][2]
    else:
        pool.load_worker_state(0, start_state_bytes)
        r = pool.step_all(np.zeros(1, dtype=np.uint8))  # materialize RAM
        ram = r[0][2]
    obs = stacker.reset(extractor.extract(ram))

    rows = []
    unlabelled_masks: dict[str, int] = {}
    final_ram = ram
    for a in actions:
        a_int = int(a)
        if masks_mode:
            mask = a_int
            idx = bitmasks.index(mask) if mask in bitmasks else None
        else:
            idx = a_int
            mask = bitmasks[idx]
        if idx is None:
            key = str(mask)
            unlabelled_masks[key] = unlabelled_masks.get(key, 0) + 1
        else:
            # .copy(): obs is a view into the stacker's reused ring buffer.
            rows.append((np.array(obs, dtype=np.int8, copy=True), idx))
        r = pool.step_all(np.array([mask], dtype=np.uint8))
        obs = stacker.push(extractor.extract(r[0][2]))
        final_ram = r[0][2]
    return rows, final_ram, unlabelled_masks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    root_group = ap.add_mutually_exclusive_group(required=True)
    root_group.add_argument(
        "--start-state",
        help="Root save-state the actions replay from. Must be the "
             "sequence's OWN root; traces do not transplant across "
             "roots. Mutually exclusive with --cold-boot.")
    root_group.add_argument(
        "--cold-boot", action="store_true",
        help="Seed the stacker from a fresh reset_all() instead of a "
             "loaded state: no load_worker_state call, no materialize "
             "NOOP. For a tape captured from a cold boot, which has no "
             "root blob to load. Mutually exclusive with --start-state.")
    ap.add_argument("--actions", required=True,
                    help=".npy int sequence: action-space indices by "
                         "default, or raw controller bitmask bytes "
                         "under --masks.")
    ap.add_argument("--masks", action="store_true",
                    help="--actions holds raw NES controller bitmask "
                         "bytes (0-255), fed to the emulator unchanged. "
                         "Each byte is labelled by its position in the "
                         "profile's action_space table; a byte with no "
                         "entry there still steps the emulator but is "
                         "not emitted as a row (see unlabelled_steps / "
                         "unlabelled_masks in the sidecar).")
    ap.add_argument("--profile", required=True,
                    help="Profile yaml: action_space, frame_skip and the "
                         "encoder the pairs are rendered under.")
    ap.add_argument("--out", required=True, help="Output .npz path.")
    ap.add_argument("--root-id", default=None,
                    help="Provenance tag for the root state; written to the "
                         "sidecar json next to --out.")
    args = ap.parse_args()

    profile = yaml.safe_load(Path(args.profile).read_text())
    bitmasks = action_space_to_bitmasks(profile["action_space"])
    extractor, feature_dim, stacked_dim = resolve_encoder(profile)
    stacker = TileFeatureStacker(
        stack_size=stacked_dim // feature_dim, feature_dim=feature_dim,
    )
    actions = np.load(args.actions).astype(np.int64)
    if args.masks:
        assert actions.ndim == 1 and int(actions.max()) <= 255, \
            f"actions {actions.shape} max {actions.max()} not a byte " \
            f"(0-255) range under --masks"
    else:
        assert actions.ndim == 1 and int(actions.max()) < len(bitmasks), \
            f"actions {actions.shape} max {actions.max()} vs " \
            f"{len(bitmasks)}-way"

    pool = Pool(rom_path=ROM, num_workers=1,
                frame_skip=int(profile.get("frame_skip", 4)))
    pool.set_headless(True)
    pool.set_skip_preprocess(True)
    start_state_bytes = (
        None if args.cold_boot else Path(args.start_state).read_bytes()
    )
    rows, ram, unlabelled_masks = _run_replay(
        pool, bitmasks, extractor, stacker, actions,
        start_state_bytes=start_state_bytes, cold_boot=args.cold_boot,
        masks_mode=args.masks,
    )
    final_gx = (int(ram[0x006D]) << 8) | int(ram[0x0086])
    pool.shutdown()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out, n=1,
        obs_0=np.stack([o for o, _ in rows]).astype(np.int8),
        act_0=np.array([a for _, a in rows], dtype=np.int64),
    )
    unlabelled_steps = sum(unlabelled_masks.values())
    sidecar = {
        "provenance": "search",
        "root_id": args.root_id or (
            Path(args.start_state).stem if args.start_state else "cold_boot"
        ),
        "root_state": str(args.start_state) if args.start_state else None,
        "actions": str(args.actions),
        "profile": str(args.profile),
        "pairs": len(rows),
        "feature_dim": stacked_dim,
        "final_gx": final_gx,
        "final_player_state": int(ram[0x000E]),
        "final_world_disp": [int(ram[0x075F]), int(ram[0x075C])],
        "final_opermode": int(ram[0x0770]),
        "unlabelled_steps": unlabelled_steps,
        "unlabelled_masks": unlabelled_masks,
    }
    out.with_suffix(".provenance.json").write_text(
        json.dumps(sidecar, indent=2) + "\n")
    print(f"[replay_to_demos] {len(rows)} pairs ({stacked_dim}-wide) -> "
          f"{out}  (final gx {final_gx}, ps {sidecar['final_player_state']}, "
          f"unlabelled {unlabelled_steps})",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
