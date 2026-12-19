"""Pins for the 2026-12-17 adjudicated trainer defects (GA/cache paths).

Covers four findings the shared audit surfaced, each pinned without
booting a full Trainer:

  * F1 -- the GA (`_reinforce_update`) and recurrent paths carried the
    RND-predictor gradient-clip exclusion that was fixed the same day
    on the vanilla path (ppo_updater.py `_pred_params`): the clip
    computed its global norm over `net.parameters()` only while the
    RND predictor trains in the SAME Adam, so an exploding predictor
    gradient escaped the rescale. Also: the GA save
    (`save_checkpoint_atomic`) had no finiteness poison guard, so a
    NaN-collapsed population became the auto-resume point -- the
    vanilla `CheckpointManager.save_iter` has refused such saves all
    along.
  * F4 -- GA checkpoints carried no RNG streams / optimizer state /
    RND state; a GA "resume" silently reseeded every stochastic
    stream and dropped Adam moments + novelty memory.
  * F2 -- the BC seed cache hit must run the SAME provenance gate the
    direct `build_dataset` path runs (defense in depth over the
    cache-key encoding; sidecars can change between key computation
    and load).
  * F9a -- `configs/demo_allowlist.txt` is resolved against the repo
    root, not the CWD, and a genuinely absent allowlist must log the
    gate as UNGATED (source-structure pin, per the
    test_vanilla_save_path_wires_the_rotation_key precedent).

Static-analysis-friendly: no ROM, no pool, no emulator.
"""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.tile_policy import TilePolicyNetwork
from src.models.tile_rnd import TileRND
from src.training.genetic_algorithm import GeneticAlgorithm

ROOT = Path(__file__).resolve().parent.parent
_TRAINER_PATH = ROOT / "src" / "training" / "trainer.py"

_NA, _FDIM = 4, 4
_T, _POP = 6, 2


class _TinyNet(torch.nn.Module):
    """Deterministic same-weights-every-time factory net (GA tests)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 3, bias=True)


def _factory() -> _TinyNet:
    return _TinyNet()


# ---------------------------------------------------------------------------
# F1: the GA path must clip the RND predictor's gradient too.
# Mirrors test_ppo_updater.test_grad_clip_covers_rnd_predictor_grads.
# ---------------------------------------------------------------------------

def _reinforce_fake_trainer(net: torch.nn.Module, rnd: TileRND,
                            optimizer) -> types.SimpleNamespace:
    """Attribute shell covering everything `_reinforce_update` touches.
    `ExplorationController` is stubbed out at the trainer-module level by
    the caller (monkeypatch), so no RND build side effects run."""
    t = types.SimpleNamespace()
    t.device = torch.device("cpu")
    t._is_tile_mode = True
    t.preprocess_f16 = False
    t.autocast_enabled = False
    t.drq_aug = False
    t.symlog_rewards = False
    t._ppo_net = net
    t._ppo_optimizer = optimizer
    t._pending_ga_optimizer_state = None
    t._rnd = rnd
    t.reinforce_steps = 1
    t.reinforce_gamma = 0.99
    t.gae_lambda = 0.95
    t.reinforce_max_steps = 64
    t.max_episode_steps = 100
    t.ppo_clip_eps = 0.2
    t.value_loss_kind = "huber"
    t.value_coef = 0.5
    t.entropy_coef = 0.0
    t.rnd_loss_coef = 1e4   # explode the predictor gradient so the clip binds
    t.rnd_intrinsic_coef = 0.0
    t.reinforce_grad_clip = 0.5
    return t


def test_reinforce_update_clips_rnd_predictor_grads(monkeypatch) -> None:
    """The GA path's clip call must receive the RND predictor's params.

    Pre-fix the call passed `net.parameters()` only; a predictor-only
    gradient scaled far past `reinforce_grad_clip` hit optimizer.step()
    at full magnitude. With rnd_loss_coef=1e4 the post-update
    norm of each group must sit within the clip bound."""
    import src.training.trainer as trainer_mod

    class _StubEC:
        def __init__(self, _t) -> None:
            pass

        def build_rnd(self, *, log_msg: str = "") -> None:
            pass

    monkeypatch.setattr(trainer_mod, "ExplorationController", _StubEC)

    captured: list[list] = []
    real_clip = torch.nn.utils.clip_grad_norm_

    def _spy(params, max_norm, *args, **kwargs):
        params = list(params)
        captured.append(params)
        return real_clip(params, max_norm, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _spy)

    torch.manual_seed(0)
    np.random.seed(0)
    net = TilePolicyNetwork(
        num_actions=_NA, feature_dim=_FDIM, hidden_dim=8, trunk_dim=4
    )
    rnd = TileRND(feature_dim=_FDIM, feat_dim=8)
    # Mirror the real optimizer contract: one Adam over net + predictor.
    opt = torch.optim.Adam(
        list(net.parameters()) + list(rnd.predictor.parameters()), lr=1e-3
    )
    src_net = TilePolicyNetwork(
        num_actions=_NA, feature_dim=_FDIM, hidden_dim=8, trunk_dim=4
    )
    genome = types.SimpleNamespace(
        state_dict={k: v.clone() for k, v in src_net.state_dict().items()}
    )
    rng = np.random.default_rng(0)
    traj_obs = rng.integers(-128, 127, size=(_POP, _T, _FDIM)).astype(np.int8)
    traj_flat = dict(
        obs=traj_obs,
        actions=rng.integers(0, _NA, size=(_POP, _T)).astype(np.int32),
        rewards=rng.normal(size=(_POP, _T)).astype(np.float32),
        log_probs=np.full((_POP, _T), -1.2, dtype=np.float32),
        lens=np.full(_POP, _T, dtype=np.int64),
        terminated=np.ones(_POP, dtype=bool),
    )
    t = _reinforce_fake_trainer(net, rnd, opt)

    trainer_mod.Trainer._reinforce_update(
        t, genome, traj_flat["obs"], traj_flat["actions"],
        traj_flat["rewards"], traj_flat["log_probs"], traj_flat["lens"],
        elite_indices=[0, 1], traj_terminated=traj_flat["terminated"],
    )

    assert captured, "the GA update must invoke grad clipping"
    clip_ids = {id(p) for call in captured for p in call}
    pred_ids = {id(p) for p in rnd.predictor.parameters()}
    assert pred_ids <= clip_ids, (
        "the GA path's grad clip ran over net.parameters() only -- the RND "
        "predictor (same Adam) escaped the global-norm rescale"
    )

    def _global_norm(grads):
        return torch.sqrt(sum((g.detach() ** 2).sum() for g in grads))

    net_grads = [p.grad for p in net.parameters() if p.grad is not None]
    pred_grads = [p.grad for p in rnd.predictor.parameters()
                  if p.grad is not None]
    assert pred_grads, "predictor must carry grads (rnd_loss_coef > 0)"
    for name, grads in (("net", net_grads), ("predictor", pred_grads)):
        norm = float(_global_norm(grads))
        assert norm <= t.reinforce_grad_clip * (1 + 1e-3), (
            f"{name} grad norm {norm} escaped the clip"
        )


def test_recurrent_ppo_update_clips_rnd_predictor_grads(monkeypatch) -> None:
    """Same exclusion existed on the recurrent path -- pin it there too."""
    from src.models.tile_policy import TileRecurrentPolicyNetwork

    import src.training.trainer as trainer_mod

    captured: list[list] = []
    real_clip = torch.nn.utils.clip_grad_norm_

    def _spy(params, max_norm, *args, **kwargs):
        params = list(params)
        captured.append(params)
        return real_clip(params, max_norm, *args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _spy)

    torch.manual_seed(0)
    np.random.seed(0)
    net = TileRecurrentPolicyNetwork(
        num_actions=_NA, feature_dim=_FDIM, hidden_dim=8, gru_dim=4
    )
    rnd = TileRND(feature_dim=_FDIM, feat_dim=8)
    opt = torch.optim.Adam(
        list(net.parameters()) + list(rnd.predictor.parameters()), lr=1e-3
    )
    t = _reinforce_fake_trainer(net, rnd, opt)
    t.recurrent_env_minibatch = 2

    rng = np.random.default_rng(1)
    obs_buf = rng.integers(-128, 127, size=(_T, 2, _FDIM)).astype(np.int8)
    kwargs = dict(
        obs_buf=obs_buf,
        action_buf=rng.integers(0, _NA, size=(_T, 2)).astype(np.int32),
        log_prob_buf=np.full((_T, 2), -1.2, dtype=np.float32),
        advantages_norm=rng.normal(size=(_T, 2)).astype(np.float32),
        value_targets=rng.normal(size=(_T, 2)).astype(np.float32),
        done_buf=np.zeros((_T, 2), dtype=bool),
        num_envs=2,
        rollout_steps=_T,
    )
    trainer_mod.Trainer._recurrent_ppo_update(t, net, opt, **kwargs)

    assert captured, "the recurrent update must invoke grad clipping"
    clip_ids = {id(p) for call in captured for p in call}
    pred_ids = {id(p) for p in rnd.predictor.parameters()}
    assert pred_ids <= clip_ids, (
        "the recurrent path's grad clip ran over net.parameters() only"
    )


# ---------------------------------------------------------------------------
# F1: the GA save must refuse a non-finite population (poison guard).
# ---------------------------------------------------------------------------

class _GenomeShell:
    def __init__(self, sd: dict) -> None:
        self.state_dict = sd


def _ga_shell(population: list) -> types.SimpleNamespace:
    def _save(path: str) -> None:
        Path(path).write_bytes(b"ga-payload")

    return types.SimpleNamespace(population=population, save_checkpoint=_save)


class _CurrShell:
    def state_dict(self) -> dict:
        return {"stage": 1}


def test_ga_save_refuses_nonfinite_population(tmp_path: Path) -> None:
    from src.training.checkpointing import save_checkpoint_atomic

    good = {"w": torch.zeros(3)}
    bad = {"w": torch.tensor([1.0, float("nan")])}
    ga = _ga_shell([_GenomeShell(good), _GenomeShell(bad)])
    out = save_checkpoint_atomic(
        path=tmp_path / "gen_00001.pt",
        ga=ga,
        curriculum=_CurrShell(),
        checkpoint_dir=tmp_path,
    )
    assert out is False
    # NOTHING was written -- the last good checkpoint stays the rollback
    # point and the curriculum cannot advance past it.
    assert not (tmp_path / "gen_00001.pt").exists()
    assert not (tmp_path / "curriculum.json").exists()


def test_ga_save_accepts_finite_population(tmp_path: Path) -> None:
    from src.training.checkpointing import save_checkpoint_atomic

    ga = _ga_shell([_GenomeShell({"w": torch.zeros(3)})])
    out = save_checkpoint_atomic(
        path=tmp_path / "gen_00002.pt",
        ga=ga,
        curriculum=_CurrShell(),
        checkpoint_dir=tmp_path,
    )
    assert out is True
    assert (tmp_path / "gen_00002.pt").exists()
    assert (tmp_path / "curriculum.json").exists()


# ---------------------------------------------------------------------------
# F4: GA checkpoint/resume carries the trainer-owned resume state.
# ---------------------------------------------------------------------------

def test_ga_save_persists_trainer_state_payload(tmp_path: Path) -> None:
    from src.training.checkpointing import save_checkpoint_atomic

    ga = GeneticAlgorithm(population_size=2, network_factory=_factory)
    ga.initialize()
    out = save_checkpoint_atomic(
        path=tmp_path / "gen_00003.pt",
        ga=ga,
        curriculum=_CurrShell(),
        checkpoint_dir=tmp_path,
        trainer_state={"rng_state": {"marker": 1}},
    )
    assert out is True
    data = torch.load(
        str(tmp_path / "gen_00003.pt"), map_location="cpu",
        weights_only=False,
    )
    assert data["trainer_state"] == {"rng_state": {"marker": 1}}


def test_ga_checkpoint_round_trip_restores_rng_continuation(
    tmp_path: Path,
) -> None:
    """Save with RNG capture → draw → restore on a fresh object → the
    continuation must match draw-for-draw across ALL THREE streams. This
    is the same property the vanilla path's rng_state payload guarantees;
    before F4 the GA payload didn't carry one at all, so every resume
    silently reseeded the process."""
    import random as _random

    from src.training.checkpoint_manager import (
        _apply_rng_state,
        _capture_rng_state,
    )

    torch.manual_seed(123)
    np.random.seed(456)
    _random.seed(789)
    ga = GeneticAlgorithm(population_size=4, network_factory=_factory, seed=5)
    ga.initialize()
    for i, g in enumerate(ga.population):
        g.fitness = float(i)

    ckpt = tmp_path / "ga.pt"
    ga.save_checkpoint(
        str(ckpt), extra_state={"rng_state": _capture_rng_state()}
    )

    torch_cont = [torch.rand(3).tolist() for _ in range(4)]
    py_cont = [_random.random() for _ in range(4)]
    np_cont = [float(np.random.rand()) for _ in range(4)]

    ga2 = GeneticAlgorithm(population_size=4, network_factory=_factory)
    data = ga2.load_checkpoint(str(ckpt))
    assert isinstance(data, dict) and "trainer_state" in data
    _apply_rng_state(data["trainer_state"]["rng_state"])

    torch_resumed = [torch.rand(3).tolist() for _ in range(4)]
    py_resumed = [_random.random() for _ in range(4)]
    np_resumed = [float(np.random.rand()) for _ in range(4)]

    assert torch_cont == torch_resumed, "torch stream diverged on resume"
    assert py_cont == py_resumed, "python stream diverged on resume"
    assert np_cont == np_resumed, "numpy stream diverged on resume"


def test_reinforce_update_applies_pending_optimizer_state(
    monkeypatch,
) -> None:
    """The GA resume stages the checkpoint's Adam moments; the first
    `_reinforce_update` after the resume must load them into the lazily
    built optimizer exactly once and clear the staging slot."""
    import src.training.trainer as trainer_mod

    class _StubEC:
        def __init__(self, _t) -> None:
            pass

        def build_rnd(self, *, log_msg: str = "") -> None:
            pass

    monkeypatch.setattr(trainer_mod, "ExplorationController", _StubEC)
    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_",
        lambda params, max_norm, *a, **k: torch.tensor(0.0),
    )

    torch.manual_seed(0)
    net = TilePolicyNetwork(
        num_actions=_NA, feature_dim=_FDIM, hidden_dim=8, trunk_dim=4
    )
    rnd = TileRND(feature_dim=_FDIM, feat_dim=8)

    # Pre-populate Adam state the way a crashed run's optimizer would
    # have (one step taken, whatever the gradients were).
    pre = torch.optim.Adam(
        list(net.parameters()) + list(rnd.predictor.parameters()), lr=1e-3
    )
    for p in list(net.parameters()) + list(rnd.predictor.parameters()):
        p.grad = torch.zeros_like(p)
    pre.step()
    saved_state = pre.state_dict()

    fresh = torch.optim.Adam(
        list(net.parameters()) + list(rnd.predictor.parameters()), lr=1e-3
    )
    t = _reinforce_fake_trainer(net, rnd, None)
    # Instance attribute shadows the bound method: the pin is about the
    # RESTORE wiring, not the optimizer construction.
    t._build_ppo_optimizer = lambda _net: fresh
    t._ppo_optimizer = None
    t._pending_ga_optimizer_state = saved_state

    src_net = TilePolicyNetwork(
        num_actions=_NA, feature_dim=_FDIM, hidden_dim=8, trunk_dim=4
    )
    genome = types.SimpleNamespace(
        state_dict={k: v.clone() for k, v in src_net.state_dict().items()}
    )
    rng = np.random.default_rng(0)
    trainer_mod.Trainer._reinforce_update(
        t, genome,
        rng.integers(-128, 127, size=(_POP, _T, _FDIM)).astype(np.int8),
        rng.integers(0, _NA, size=(_POP, _T)).astype(np.int32),
        rng.normal(size=(_POP, _T)).astype(np.float32),
        np.full((_POP, _T), -1.2, dtype=np.float32),
        np.full(_POP, _T, dtype=np.int64),
        elite_indices=[0], traj_terminated=np.ones(_POP, dtype=bool),
    )

    assert t._ppo_optimizer is fresh
    steps = [
        float(st["step"]) for st in fresh.state_dict()["state"].values()
        if "step" in st
    ]
    assert steps and all(s == 2.0 for s in steps), (
        "the staged optimizer state (step=1, plus this update) was not "
        "loaded into the lazily built GA optimizer"
    )
    assert t._pending_ga_optimizer_state is None, (
        "the staging slot must be cleared after a successful restore"
    )


def test_ga_resume_block_wires_trainer_state() -> None:
    """Source-structure pin: the GA resume block in run() must consume
    the checkpoint's trainer_state (RNG restore, optimizer staging, RND
    staging, RND-absence warning) -- the wiring is inline in a method that
    cannot be called without a full run."""
    src = _TRAINER_PATH.read_text()
    idx = src.index("_ga_ckpt, resume_from = self._load_ga_checkpoint_tolerant(")
    block = src[idx: idx + 4000]
    assert "_apply_rng_state(" in block, (
        "GA resume must restore the captured RNG streams"
    )
    assert "_pending_ga_optimizer_state" in block, (
        "GA resume must stage the saved Adam state for the lazy build"
    )
    assert "_pending_rnd_state" in block, (
        "GA resume must stage the RND state for the lazy build"
    )
    assert "NO RND state" in block, (
        "GA resume must warn loudly when RND is configured but the "
        "checkpoint carries no RND state"
    )


# ---------------------------------------------------------------------------
# F2: the BC cache-hit path must run the provenance gate.
# ---------------------------------------------------------------------------

def test_bc_cache_hit_runs_provenance_gate(tmp_path: Path,
                                           monkeypatch) -> None:
    """A cache hit must NOT bypass check_tape_provenance. A tape recorded
    warm-started from `warm.state`, cached, then loaded by a run
    configured cold must be REFUSED -- the direct build_dataset path
    refuses the identical configuration."""
    import src.training.trainer as trainer_mod
    from src.training.tape_provenance import write_provenance

    torch.manual_seed(0)
    arch = dict(
        num_actions=_NA, feature_dim=_FDIM, hidden_dim=8, trunk_dim=4
    )
    net = TilePolicyNetwork(**arch)
    cache_path = tmp_path / "bc_seed_deadbeef.pt"
    torch.save(
        {k: v.clone() for k, v in net.state_dict().items()}, str(cache_path)
    )

    demo = tmp_path / "demo.state.bin"
    demo.write_bytes(b"tape-bytes")
    warm = tmp_path / "warm.state"
    warm.write_bytes(b"warm-bytes")
    write_provenance(
        demo, kind="bc_tape", backend="nes_core",
        rom_path=str(tmp_path / "r.nes"), warm_start=str(warm),
        frame_count=10,
    )

    t = types.SimpleNamespace()
    t._bc_seed_cache_path = lambda: cache_path
    t._bc_demo_paths = lambda: [demo]
    t._make_network = lambda: TilePolicyNetwork(**arch)
    t.ga = types.SimpleNamespace(population=[])

    seeded = []
    monkeypatch.setattr(
        trainer_mod, "seed_population_from_weights",
        lambda population, seed, noise_std: seeded.append(seed),
    )

    # Cold-configured run against a warm-recorded tape: REFUSED.
    t.start_state_path = None
    with pytest.raises(ValueError, match="provenance mismatch"):
        trainer_mod.Trainer._behavior_clone_seed(t)
    assert not seeded, "a refused config must not seed the population"

    # Matching configuration: the hit proceeds and seeds.
    t.start_state_path = str(warm)
    trainer_mod.Trainer._behavior_clone_seed(t)
    assert len(seeded) == 1, "a matching cache hit must seed the population"


# ---------------------------------------------------------------------------
# F9a: the allowlist gate resolves against the repo root and names
# itself UNGATED when the file is genuinely absent.
# ---------------------------------------------------------------------------

def test_demo_allowlist_gate_resolves_repo_root_and_warns() -> None:
    src = _TRAINER_PATH.read_text()
    idx = src.index("demo_allowlist.txt")
    region = src[max(0, idx - 800): idx + 200]
    assert "parents[2]" in region, (
        "the allowlist path must be resolved from the repo root "
        "(Path(__file__).parents[2]), not the CWD"
    )
    assert "UNGATED" in src[idx: idx + 3000], (
        "a genuinely absent allowlist must log the gate as ungated"
    )


# ---------------------------------------------------------------------------
# Rollout gap (2026-12-17 determinism audit): a re-die on the FIRST
# post-restore step re-arms the stage-0 deferral, and the consumption
# gate (`t > _stage0_reseed_at[i]`) then never fires for that row --
# leaving one stack-mismatched transition with valid_buf=True in the
# loss.
# ---------------------------------------------------------------------------

def test_stage0_rearm_invalidates_the_redie_row() -> None:
    """Source-structure pin: both done-branch re-arm sites of the
    stage-0 deferral (the burst-diverted branch and the tile-mode
    inline-restart branch) must invalidate the current transition row
    when a deferral was ALREADY pending -- the re-die case. A first
    death (no pending deferral) must NOT invalidate its row: that
    transition is a real, well-formed death step."""
    src = _TRAINER_PATH.read_text()
    rearm_sites = src.count("_stage0_reseed[i] = True")
    assert rearm_sites == 2, (
        f"expected exactly two done-branch re-arm sites, found "
        f"{rearm_sites} -- a new re-arm site needs the same re-die "
        f"invalidation"
    )
    # Each re-arm must be guarded by the pending-deferral check that
    # keeps the first death's row valid.
    first = src.index("if _stage0_reseed[i]:\n"
                      "                                            "
                      "valid_buf[t, i] = False")
    second = src.index("if _stage0_reseed[i]:\n"
                       "                                        "
                       "valid_buf[t, i] = False")
    assert 0 < first < second
    # Both guards sit immediately before their re-arm assignment.
    assert src[first:second].count("_stage0_reseed[i] = True") == 1
    assert src[second:].count("_stage0_reseed[i] = True") == 1
    # And the consumption path still marks the deferred row invalid --
    # the contract both re-arm sites defer to.
    assert "valid_buf[t, i] = False" in src[
        src.index("DEFERRED-RESEED CONSUMPTION"):]
