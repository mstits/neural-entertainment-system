"""Checkpoint owner for the vanilla-PPO conductor.

The `CheckpointManager` owns the three checkpoint responsibilities that used
to be inlined in `_run_vanilla_ppo`: the resume scan/load, the reproducibility
run manifest, and the periodic iter-checkpoint save (with its numeric-collapse
poison guard and atomic write). The logic lives here; the trainer keeps only a
thin `_maybe_resume_vanilla_ppo` shim for pre-existing direct callers.

The manager holds a reference back to the owning `Trainer` so that the resume
scan can stage the same `_pending_*` / `_vppo_resumed_from_iter` / `_gx_counts`
attributes the inline code did, and the save can read the live `_rnd` module,
`_gx_counts` table, and `checkpoint_dir` — every attribute assignment and side
effect is preserved verbatim, just relocated. This is the first strangler step
of `docs/proposals/trainer_decomposition_plan.md` (Task 1).
"""
from __future__ import annotations

import logging
import os
import random
import sys
import uuid

import numpy as np
import torch

log = logging.getLogger(__name__)


def _capture_rng_state() -> dict:
    """Snapshot the process-global RNG streams in a weights_only=True-safe
    payload (tensors + plain primitives only).

    numpy's get_state() carries an ndarray, which the weights_only
    unpickler does not allowlist, so the 624-word key stream is copied
    into a plain list of ints; python's get_state() tuple is flattened
    the same way. Without this payload a resume silently reseeds the
    whole process -- the resumed run then draws a different entropy/action
    stream than the crashed run would have, so "resume" is not a
    continuation of the run, just a run that starts nearby (and two
    resumes of the same checkpoint diverge from step one, breaking every
    A/B that assumes identical continuation).
    """
    _pv, _pst, _pg = random.getstate()
    _nps = np.random.get_state()
    _payload = {
        "python": {
            "version": int(_pv),
            "state": [int(x) for x in _pst],
            # gauss is None or a 2-tuple of floats
            "gauss": None if _pg is None else [float(_pg[0]), float(_pg[1])],
        },
        "numpy": {
            "keys": [int(x) for x in _nps[1]],
            "pos": int(_nps[2]),
            "has_gauss": int(_nps[3]),
            "cached_gaussian": float(_nps[4]),
        },
        "torch": torch.get_rng_state(),
    }
    try:
        if torch.cuda.is_available():
            _payload["torch_cuda"] = torch.cuda.get_rng_state_all()
    except Exception:  # pragma: no cover -- cuda query failure is not fatal
        pass
    # MPS (Apple GPU) seeds its own stream -- trainer setup calls
    # torch.mps.manual_seed alongside torch.manual_seed -- so a resume on
    # the same Mac must restore it too, or the MPS-side draws (any op
    # dispatched to the Metal device that consumes device-side RNG)
    # diverge from the crashed run's while the CPU streams line up.
    # Guarded degrade: torch.mps does not exist off macOS builds, and
    # availability is checked the same way trainer.py checks it before
    # seeding.
    try:
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            _payload["torch_mps"] = torch.mps.get_rng_state()
    except Exception:  # pragma: no cover -- mps query failure is not fatal
        pass
    return _payload


def _apply_rng_state(payload: dict) -> None:
    """Restore RNG streams captured by `_capture_rng_state`. Each stream
    restores independently: a partial payload (older checkpoint) or a
    single malformed stream degrades to a logged warning, never a failed
    resume."""
    try:
        _p = payload["python"]
        _g = _p.get("gauss")
        random.setstate((
            int(_p["version"]),
            tuple(int(x) for x in _p["state"]),
            None if _g is None else (float(_g[0]), float(_g[1])),
        ))
    except Exception as exc:
        log.warning("[vanilla_ppo] python RNG restore failed: %s", exc)
    try:
        _n = payload["numpy"]
        np.random.set_state((
            "MT19937",
            np.array(_n["keys"], dtype=np.uint32),
            int(_n["pos"]),
            int(_n["has_gauss"]),
            float(_n["cached_gaussian"]),
        ))
    except Exception as exc:
        log.warning("[vanilla_ppo] numpy RNG restore failed: %s", exc)
    try:
        _t = payload["torch"]
        torch.set_rng_state(
            _t.cpu().to(torch.uint8)
            if torch.is_tensor(_t) else torch.tensor(
                list(_t), dtype=torch.uint8
            )
        )
    except Exception as exc:
        log.warning("[vanilla_ppo] torch RNG restore failed: %s", exc)
    try:
        _tc = payload.get("torch_cuda")
        if _tc is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(list(_tc))
    except Exception as exc:
        log.warning("[vanilla_ppo] torch cuda RNG restore failed: %s", exc)
    try:
        _tm = payload.get("torch_mps")
        if _tm is not None and hasattr(torch, "mps") \
                and torch.backends.mps.is_available():
            torch.mps.set_rng_state(
                _tm.cpu().to(torch.uint8)
                if torch.is_tensor(_tm) else torch.tensor(
                    list(_tm), dtype=torch.uint8
                )
            )
    except Exception as exc:
        log.warning("[vanilla_ppo] torch mps RNG restore failed: %s", exc)


class CheckpointManager:
    """Resume + save owner for one vanilla-PPO run.

    `trainer` is the owning `Trainer`; the manager reads and writes the
    trainer-owned checkpoint state (`_pending_*`, `_gx_counts`, `_rnd`,
    `checkpoint_dir`, `device`) through the `self.trainer` ref so the loop sees
    exactly the state it expects.
    """

    # Consecutive failed periodic saves before the run is halted loudly.
    # One failed save is a transient (a race, a hiccup); three in a row
    # at a 10-iteration cadence means durability is OFF — most likely
    # ENOSPC — and every further hour of compute produces results that
    # will not survive a crash. The old behavior (log.warning, continue
    # forever) burned exactly that way: an unattended multi-week run
    # degrades into compute-without-persistence with only a log line
    # (external audit 2026-08-29, disk at 91%).
    SAVE_FAILURE_LIMIT = 3

    # Format version stamped into every vanilla_ppo_iter_*.pt payload and
    # checked before anything is loaded from one. The payload is a plain
    # dict that has grown a key at a time as features landed, and resume
    # resolved each addition with an `if key in state` guard; nothing said
    # which format a file was written in, so a checkpoint from before a
    # mechanism existed and one whose mechanism was simply off this run
    # looked identical. RoomIndex (scripts/go_explore_solve.py) and the
    # NCST save-state blob (nes_core/SECURITY.md) both stamp a version and
    # refuse on mismatch; this is the same discipline for the training
    # checkpoint. A file without the field is refused, never defaulted:
    # a default is a guess about history (MISTAKES.md 2026-08-27,
    # "Resumed an archive from before the mechanism existed"). Bump when
    # a key is renamed, a value's shape changes, or a key becomes required.
    CKPT_VERSION = 1
    CKPT_VERSION_KEY = "ckpt_version"

    def __init__(self, trainer, *, checkpoint_dir, device=None, game_name=None):
        self.trainer = trainer
        self.checkpoint_dir = checkpoint_dir
        self.device = device
        self.game_name = game_name
        self._consecutive_save_failures = 0

    def resume(self, net, optimizer, *, fresh_start: bool = False) -> int:
        """Load the newest vanilla_ppo_iter_*.pt on top of the freshly
        built net + optimizer and return the absolute iteration offset to
        continue checkpoint numbering from (0 = nothing loaded).

        The GA-path resume at trainer.run() loads `gen_*.pt` and is a
        no-op for our `vanilla_ppo_iter_*.pt` format, so this is the only
        resume a vanilla_ppo run gets. `fresh_start` is the user's
        explicit from-scratch request — the GUI "Resume" checkbox
        unticked, or headless `--no-resume` — and skips the scan so the
        run starts from random weights even when a checkpoint is sitting
        in the dir. Default False preserves the historical auto-resume so
        headless scripts that rely on it are unaffected.

        Sets `trainer._vppo_resumed_from_iter` to the resumed iter (or None
        when nothing was loaded) so the caller can surface it to the GUI.
        """
        self.trainer._vppo_resumed_from_iter = None
        if fresh_start:
            # MOVE prior checkpoints aside, don't just ignore them. A
            # fresh run numbers its own checkpoints from 0, below any
            # abandoned longer run's; if left in place, a supervisor
            # crash-relaunch (which runs fresh_start=False) would resume
            # the OLD run by highest-number and silently discard the
            # fresh run — the "fresh run resumed at stage N" confusion,
            # now automatable by the self-healing supervisor. Relocating
            # them makes the fresh run's numbering unambiguous and
            # leaves the old checkpoints recoverable under prevrun_*/.
            existing = list(
                self.trainer.checkpoint_dir.glob("vanilla_ppo_iter_*.pt")
            )
            if existing:
                from datetime import datetime as _dt
                dest = self.trainer.checkpoint_dir / f"prevrun_{_dt.now():%Y%m%d_%H%M%S}"
                try:
                    dest.mkdir(parents=True, exist_ok=True)
                    for p in existing:
                        p.rename(dest / p.name)
                    log.info(
                        "[vanilla_ppo] fresh start — moved %d prior "
                        "checkpoint(s) to %s so a relaunch can't resume "
                        "them", len(existing), dest,
                    )
                except OSError as exc:
                    log.warning(
                        "[vanilla_ppo] fresh start — could not relocate "
                        "%d prior checkpoint(s) (%s); they are ignored "
                        "this launch but a crash-relaunch may resume "
                        "them", len(existing), exc,
                    )
            return 0

        iter_offset = 0
        # Tear-tolerant resume: walk candidates NEWEST->OLDEST and load
        # the first that opens. A single torn newest checkpoint (a death
        # mid-save, now made rare by the atomic write above but still
        # possible on older runs) must NOT trigger a silent from-scratch
        # restart while ~50 good checkpoints sit on disk — that converts
        # a long run into random-weights training with only a log line,
        # and under the supervisor it happens unattended. A corrupt file
        # is renamed aside so it stops winning the sort, and starting
        # fresh is an ERROR (not a shrug) reached only when NOTHING loads.
        candidates = []
        for _p in self.trainer.checkpoint_dir.glob("vanilla_ppo_iter_*.pt"):
            try:
                _k = int(_p.stem.rsplit("_", 1)[-1])
            except ValueError:
                # 2026-12-17 audit: the sort key used to int() every stem
                # unguarded, so one malformed sibling
                # (`vanilla_ppo_iter_backup.pt`) crashed EVERY resume.
                # Skip it from the scan with a stderr note -- deliberately
                # NOT quarantined (renamed .corrupt): a non-numeric stem
                # may not be a checkpoint at all, and renaming a
                # hand-placed file would be destructive.
                print(
                    f"[vanilla_ppo] NOTE: resume scan skipping "
                    f"non-numeric checkpoint name: {_p.name}",
                    file=sys.stderr,
                )
                continue
            candidates.append((_k, _p))
        candidates.sort(key=lambda kp: kp[0], reverse=True)
        candidates = [p for _, p in candidates]
        state = None
        latest = None
        for cand in candidates:
            try:
                # weights_only=True: `save_iter` (checkpoint_manager.py, the
                # sole writer of vanilla_ppo_iter_*.pt) builds this blob out
                # of net/optimizer/RND/PR-MDP-adversary state_dicts (tensors
                # + PyTorch's own plain-dict Adam state), gx_counts (a
                # dict[int, int]), and the backward/curriculum-resume
                # state_dicts, which their own docstrings guarantee are
                # "pure JSON/pickle-safe types" — no custom class instances
                # anywhere in the payload. Verified by loading a broad
                # sample of real checkpoints (every naming variant under
                # checkpoints/, including a freshly-written one with every
                # optional field populated) with this flag before it shipped.
                state = torch.load(
                    str(cand), map_location=self.trainer.device,
                    weights_only=True,
                )
                latest = cand
                break
            except Exception as exc:
                corrupt = cand.with_suffix(".pt.corrupt")
                try:
                    cand.rename(corrupt)
                except OSError:
                    pass
                log.error(
                    "[vanilla_ppo] checkpoint %s failed to load (%s) — "
                    "quarantined as %s, trying next-older",
                    cand.name, exc, corrupt.name,
                )
        if state is not None and isinstance(state, dict) \
                and "net_state_dict" in state:
            # Version check before a single tensor is loaded. This sits
            # outside the loop above on purpose: a file that opens but
            # speaks another format is not torn, so it must not be
            # quarantined and skipped for the next-older candidate (which
            # would be the same format, ending in a from-scratch restart
            # under the supervisor). It is refused, loudly, by name.
            ckpt_version = self._check_ckpt_version(state, latest)
            net.load_state_dict(state["net_state_dict"], strict=False)
            try:
                optimizer.load_state_dict(state["optimizer_state_dict"])
            except Exception as exc:
                log.warning(
                    "[vanilla_ppo] optimizer state load failed "
                    "(continuing with fresh Adam state): %s", exc,
                )
            iter_offset = int(state.get("iter", 0) or 0)
            if "rnd_state_dict" in state:
                self.trainer._pending_rnd_state = state["rnd_state_dict"]
            if "prmdp_adv_net_state_dict" in state:
                self.trainer._pending_prmdp_adv = (
                    state["prmdp_adv_net_state_dict"],
                    state.get("prmdp_adv_optimizer_state_dict"),
                )
            if "anticollapse" in state:
                self.trainer._pending_anticollapse = state["anticollapse"]
            if "backward_curriculum" in state:
                self.trainer._pending_backward_curriculum = state["backward_curriculum"]
            if "curriculum_resume" in state:
                self.trainer._pending_curriculum_resume = state["curriculum_resume"]
            if "gx_counts" in state:
                self.trainer._gx_counts = {
                    int(k): int(v) for k, v in state["gx_counts"].items()
                }
            if "rng_state" in state:
                # Restore the stochastic streams immediately: everything the
                # caller does between this return and the training loop
                # (curriculum load, worker spawn, probe jitter) then draws
                # from the continued stream, not a fresh one.
                _apply_rng_state(state["rng_state"])
            else:
                # 2026-12-17 audit: the silent reseed on an old checkpoint.
                # No `rng_state` in the payload means every stream below
                # was freshly seeded at process start and stays that way --
                # say so loudly, in the solver's H2 wording: this resume
                # is a nearby run, not a continuation of the interrupted
                # run's draw sequence.
                log.warning(
                    "[vanilla_ppo] checkpoint %s carries no rng_state "
                    "(pre-RNG-payload format) -- python/numpy/torch "
                    "streams start FRESH: this is a nearby run, not a "
                    "continuation of the interrupted run's draw sequence",
                    latest,
                )
            self.trainer._vppo_resumed_from_iter = iter_offset
            log.info(
                "[vanilla_ppo] RESUMED net + optimizer from %s "
                "(saved at iter %d, %s %d; continuing checkpoint "
                "numbering)",
                latest, iter_offset, self.CKPT_VERSION_KEY, ckpt_version,
            )
        elif candidates:
            log.error(
                "[vanilla_ppo] NO loadable checkpoint among %d candidate(s)"
                " — starting from random weights", len(candidates),
            )
        return iter_offset

    def _check_ckpt_version(self, state: dict, path) -> int:
        """Return the checkpoint's format version, or raise ValueError.

        Raises when the field is absent (a checkpoint written before the
        format was versioned) or when it names a version this build does
        not speak. The message names the field, the file, and the version
        this build writes, so the operator can decide what to do with the
        file: move it aside, or start the run with `fresh_start`.
        """
        key = self.CKPT_VERSION_KEY
        if key not in state:
            raise ValueError(
                f"checkpoint {path} has no {key!r} field; this build "
                f"writes {key}={self.CKPT_VERSION} and does not default a "
                f"missing version. Move the file aside or resume with "
                f"fresh_start."
            )
        found = state[key]
        if found != self.CKPT_VERSION:
            raise ValueError(
                f"checkpoint {path} carries {key}={found!r}; this build "
                f"speaks {key}={self.CKPT_VERSION}. Move the file aside or "
                f"resume with fresh_start."
            )
        return int(found)

    def write_manifest(
        self, *, game, rom_path, start_state_path, seed, profile,
        num_envs, frame_skip,
    ) -> None:
        """Write the reproducibility run manifest (ROM + start state + seed +
        git commit + pinned hyperparameters) to the checkpoint dir.

        Best-effort — never blocks training.
        """
        try:
            from src.training.run_manifest import write_run_manifest
            mpath = write_run_manifest(
                self.checkpoint_dir,
                game=game,
                rom_path=rom_path,
                start_state_path=start_state_path,
                seed=seed,
                profile=profile,
                num_envs=num_envs,
                frame_skip=frame_skip,
            )
            log.info("[vanilla_ppo] wrote run manifest: %s", mpath)
        except Exception as exc:
            log.warning("[vanilla_ppo] run manifest write failed: %s", exc)

    def save_iter(
        self, *, net, optimizer, adv_net, adv_opt, bwd_on, bwd_sched,
        anticollapse, it, global_it, curriculum_resume=None,
    ) -> bool:
        """Save the periodic vanilla_ppo iter checkpoint, poison-guarded.

        The loop-local collaborators (`net`, `optimizer`, the PR-MDP
        adversary, the backward scheduler, the anti-collapse baseline,
        `it`/`global_it`) arrive as arguments; the live `_rnd`, `_gx_counts`,
        and `checkpoint_dir` are read from the trainer exactly as the inline
        block did. `anticollapse` is the `(best_net_snapshot,
        best_snapshot_fitness, collapse_strikes)` rollback baseline.
        `curriculum_resume` is the SMB curriculum's rolling advance history +
        Go-Explore burst bookkeeping (builtin-typed dict, or None to omit).

        Returns `_params_finite` so the conductor's winner-retention gate is
        identical to the inline `if it > 0 and it % 10 == 0 and _params_finite:`
        block. The write is skipped (poison guard) on non-finite params.
        """
        best_net_snapshot, best_snapshot_fitness, collapse_strikes = anticollapse
        _adv_net = adv_net
        _adv_opt = adv_opt
        # Checkpoint every 10 iters. No GA to save — just the policy
        # network's state_dict (plus the ABSOLUTE iter counter for
        # resume). Filenames use global_it so a resumed run never
        # overwrites checkpoints saved before the resume point.
        _params_finite = True
        if it > 0 and it % 10 == 0:
            # Poison guard: a numerically-collapsed net must never
            # become the auto-resume point, or the crash supervisor
            # would relaunch straight back into NaN. Refusing the
            # save keeps the last GOOD checkpoint as the rollback.
            # Checks the NET, the RND module, AND the optimizer
            # moments: grad clipping covers net.parameters() only, so
            # the RND predictor (same Adam) can go non-finite while
            # the net stays finite — a save landing there would
            # persist finite-net + NaN-RND/NaN-moments as the resume
            # point, and the load path restores them unvalidated.
            def _all_finite(sd) -> bool:
                return all(
                    torch.isfinite(v).all()
                    for v in sd.values()
                    if torch.is_tensor(v) and v.is_floating_point()
                )
            _params_finite = _all_finite(net.state_dict())
            if _params_finite and self.trainer._rnd is not None:
                _params_finite = _all_finite(self.trainer._rnd.state_dict())
            if _params_finite:
                for _grp in optimizer.state.values():
                    if not all(
                        torch.isfinite(t).all()
                        for t in _grp.values()
                        if torch.is_tensor(t) and t.is_floating_point()
                    ):
                        _params_finite = False
                        break
            if not _params_finite:
                log.error(
                    "[vanilla_ppo] REFUSING checkpoint save at iter "
                    "%d: non-finite parameters (numeric collapse) — "
                    "auto-resume will roll back to the last good "
                    "checkpoint", global_it,
                )
        if it > 0 and it % 10 == 0 and _params_finite:
            ckpt_path = (
                self.trainer.checkpoint_dir
                / f"vanilla_ppo_iter_{global_it:05d}.pt"
            )
            try:
                _ckpt_payload = {
                    self.CKPT_VERSION_KEY: self.CKPT_VERSION,
                    "iter": global_it,
                    "net_state_dict": {
                        k: v.detach().cpu()
                        for k, v in net.state_dict().items()
                    },
                    "optimizer_state_dict": optimizer.state_dict(),
                    # Persist the python/numpy/torch RNG streams so a resume
                    # continues the run's stochastic stream instead of
                    # silently reseeding (see _capture_rng_state).
                    "rng_state": _capture_rng_state(),
                }
                # Persist RND (predictor weights + obs/reward running
                # stats) so resume keeps the novelty memory instead of
                # re-rewarding every already-explored state.
                if self.trainer._rnd is not None:
                    _ckpt_payload["rnd_state_dict"] = {
                        k: v.detach().cpu()
                        for k, v in self.trainer._rnd.state_dict().items()
                    }
                # Persist the PR-MDP adversary (net + optimizer) so a
                # resume continues the arms race instead of pitting the
                # trained protagonist against a fresh random opponent.
                if _adv_net is not None:
                    _ckpt_payload["prmdp_adv_net_state_dict"] = {
                        k: v.detach().cpu()
                        for k, v in _adv_net.state_dict().items()
                    }
                    _ckpt_payload["prmdp_adv_optimizer_state_dict"] = (
                        _adv_opt.state_dict()
                    )
                # Persist the gx-visitation table so a bounce doesn't
                # re-inflate already-trodden buckets' bonuses.
                if self.trainer._gx_counts:
                    _ckpt_payload["gx_counts"] = self.trainer._gx_counts
                # Persist the backward cursor (tau + the trailing rung
                # window + entrance counters) so a resume continues the
                # ladder where it stopped. Without it, --resume put tau
                # back at the ladder top and the run re-walked ground it
                # had already earned — B4 v3 resumed at iter 80 with
                # tau=757/757, so the at-entrance winner gate (which
                # selects this mode's deliverable) never fired again.
                if bwd_on and bwd_sched is not None:
                    _ckpt_payload["backward_curriculum"] = (
                        bwd_sched.state_dict()
                    )
                # Persist the anti-collapse rollback baseline (best-ever
                # healthy snapshot + its fitness + strike count) so a
                # resumed run keeps its collapse-recovery memory. The
                # snapshot is already cpu-cloned at capture time.
                if best_net_snapshot is not None:
                    _ckpt_payload["anticollapse"] = {
                        "best_net_snapshot": best_net_snapshot,
                        "best_snapshot_fitness": float(best_snapshot_fitness),
                        "collapse_strikes": int(collapse_strikes),
                    }
                # Persist the curriculum's rolling advance history + the
                # Go-Explore burst state so a resume continues the advance
                # gate and stall clock where they stopped, instead of
                # re-earning the rolling window from an empty history.
                if curriculum_resume is not None:
                    _ckpt_payload["curriculum_resume"] = curriculum_resume
                # Atomic write: tmp + fsync + os.replace, so a death
                # mid-save (OOM/SIGKILL — and the full CPU state copy
                # above widens that window) can never leave a
                # TRUNCATED highest-numbered checkpoint that the
                # resume scan would then pick and fail to load. The
                # old bare torch.save-to-final-path could, converting
                # a long run into a silent from-scratch restart under
                # the supervisor. Mirrors save_checkpoint_atomic.
                #
                # The tmp filename carries a pid+uuid suffix (not just
                # the final path's name) so two writers sharing a
                # checkpoint_dir at the same global_it boundary open
                # DISTINCT inodes instead of racing torch.save's
                # buffered writes onto one shared tmp file — the
                # latter can interleave into a torn blob that
                # os.replace then promotes to the canonical name,
                # silently defeating the atomicity guarantee above.
                _tmp_path = ckpt_path.with_suffix(
                    f".pt.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
                )
                torch.save(_ckpt_payload, str(_tmp_path))
                try:
                    _fd = os.open(str(_tmp_path), os.O_RDONLY)
                    try:
                        os.fsync(_fd)
                    finally:
                        os.close(_fd)
                except OSError:
                    pass
                os.replace(str(_tmp_path), str(ckpt_path))
                log.info("[vanilla_ppo] saved checkpoint: %s", ckpt_path)
                self._consecutive_save_failures = 0
                # Opt-in rotation for the vanilla-PPO family. Default 0 =
                # keep ALL (`rotate_old_checkpoints` no-ops at <= 0):
                # registered campaigns whose scoring reads the full grid
                # (v32 cross-fit Theta, the corrected peak ladders) must
                # never lose checkpoints to a rotation they did not opt
                # into. Before this, the vanilla path NEVER rotated
                # (external audit 2026-08-28; checkpoints/ at 98 GB
                # against a halt-only 40 GB floor).
                _keep = int(self.trainer.game_profile.get(
                    "reinforce", {}).get("checkpoint_keep_last", 0) or 0)
                if _keep > 0:
                    from src.training.checkpointing import (
                        rotate_old_checkpoints,
                    )
                    rotate_old_checkpoints(
                        self.checkpoint_dir, keep_last=_keep,
                        pattern="vanilla_ppo_iter_*.pt",
                    )
            except Exception as exc:
                self.record_save_failure(exc)
        return _params_finite

    def record_save_failure(self, exc: BaseException) -> None:
        """Count one failed checkpoint save; halt and notify at the limit.

        The one counter behind `SAVE_FAILURE_LIMIT`. `save_iter` calls
        this from its own except block, and the trainer's winner saves
        (`best_cold.pt`, `best_<level>.pt`, through
        `checkpointing.save_winner`) call it from theirs, so a disk that
        stops taking writes is counted the same way whichever file it
        refuses first. Before this, the winner saves logged a warning and
        moved on, and under sustained ENOSPC a run could burn compute for
        hours with every champion write failing and nothing counting.

        A successful `save_iter` resets the counter; a winner save does
        not, so the count reads as "failures since the last periodic
        checkpoint landed". Raises `RuntimeError` at the limit, after a
        best-effort macOS notification.
        """
        self._consecutive_save_failures += 1
        log.warning(
            "[vanilla_ppo] checkpoint save failed (%d consecutive):"
            " %s", self._consecutive_save_failures, exc,
        )
        if self._consecutive_save_failures >= self.SAVE_FAILURE_LIMIT:
            try:
                from src.training.notifications import notify_macos
                notify_macos(
                    "Training halted: checkpoint saves failing",
                    f"{self.checkpoint_dir}: "
                    f"{self._consecutive_save_failures} consecutive "
                    f"save failures (last: {exc}). Likely disk "
                    f"full.",
                )
            except Exception:
                pass
            raise RuntimeError(
                f"{self._consecutive_save_failures} consecutive "
                f"checkpoint save failures (last: {exc}): a run "
                f"that cannot persist results is burning compute "
                f"for output that will not survive a crash. "
                f"Free disk space and resume from the last good "
                f"checkpoint."
            ) from exc
