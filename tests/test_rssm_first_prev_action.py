"""Pins `RSSM.observe(..., first_prev_action=...)`
(src/models/world_model.py, the 2026-12-17 audit contract): at t==0 the
latent's deterministic state h must condition on the action executed
IMMEDIATELY BEFORE embed_seq[:, 0] when the caller supplies one, and
default to the historical zero vector when it does not. At t>0 the
prev-action shift `action_seq[:, t-1]` is unchanged and
`first_prev_action` is never consulted again.

The dreamer-side `_prev_actions` zeroing on done
(src/training/dreamer.py, the done branch of _collect_step) is
exercised too: DreamerTrainer constructs without a pool (run() is what
builds one), so a fake `step_all` makes that branch drivable without a
ROM. That done branch exists precisely so the NEXT observe() call
conditions on zeros at t==0 -- the two pins are one contract.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models.world_model import RSSM, WorldModelConfig


def _small_cfg() -> WorldModelConfig:
    """CPU-cheap config; sizes are the only thing shrunk -- the observe()
    code path is identical to production's."""
    return WorldModelConfig(
        num_actions=3,
        deter_dim=16,
        hidden_dim=16,
        latent_kind="categorical",
        stoch_dim=4,
        stoch_classes=4,
        encoder_feat_dim=8,
    )


def _inputs(cfg: WorldModelConfig, B: int = 2, L: int = 3):
    torch.manual_seed(0)
    embed = torch.randn(B, L, cfg.encoder_feat_dim)
    actions = F.one_hot(
        torch.randint(0, cfg.num_actions, (B, L)),
        num_classes=cfg.num_actions,
    ).float()
    return embed, actions


def test_first_prev_action_conditions_the_t0_latent() -> None:
    """At t==0, h = GRU(f(zero_stoch, a), zero_deter) -- a deterministic
    function of first_prev_action alone, since initial_state is zeros.
    Supplying the action taken before obs_0 must move states[0].deter;
    omitting it must reproduce the zero-vector default."""
    cfg = _small_cfg()
    rssm = RSSM(cfg)
    embed, actions = _inputs(cfg)
    B = embed.shape[0]
    first_prev = F.one_hot(
        torch.full((B,), cfg.num_actions - 1, dtype=torch.long),
        num_classes=cfg.num_actions,
    ).float()

    torch.manual_seed(123)
    states_with = rssm.observe(embed, actions, first_prev_action=first_prev)
    torch.manual_seed(123)
    states_without = rssm.observe(embed, actions)

    zero_state = rssm.initial_state(B, embed.device)
    # t==0 h conditions on the SUPPLIED action...
    expected_with = rssm._step_deter(
        zero_state.stoch, first_prev, zero_state.deter)
    assert torch.allclose(states_with[0].deter, expected_with)
    # ...and without one, on the historical zero vector.
    expected_without = rssm._step_deter(
        zero_state.stoch,
        torch.zeros(B, cfg.num_actions),
        zero_state.deter,
    )
    assert torch.allclose(states_without[0].deter, expected_without)
    # The two must actually differ -- that IS the conditioning.
    assert not torch.allclose(states_with[0].deter, states_without[0].deter)


def test_omitted_first_prev_action_is_bit_identical_to_explicit_zeros() -> None:
    """Replay-based training callers pass nothing and must get the
    historical zero-vector behavior bit-for-bit (same seed, same draws):
    observe(..., first_prev_action=None) === observe(..., zeros)."""
    cfg = _small_cfg()
    rssm = RSSM(cfg)
    embed, actions = _inputs(cfg)
    B = embed.shape[0]
    zeros = torch.zeros(B, cfg.num_actions)

    torch.manual_seed(7)
    states_none = rssm.observe(embed, actions)
    torch.manual_seed(7)
    states_zeros = rssm.observe(embed, actions, first_prev_action=zeros)

    assert len(states_none) == len(states_zeros)
    for s_none, s_zeros in zip(states_none, states_zeros):
        assert torch.equal(s_none.deter, s_zeros.deter)
        assert torch.equal(s_none.stoch, s_zeros.stoch)


def test_first_prev_action_is_ignored_at_t_gt_0() -> None:
    """Spy on _step_deter and record the prev-action each step feeds the
    GRU. The t==0 call gets first_prev_action; every t>0 call gets
    action_seq[:, t-1] -- bit-identical between a first_prev_action call
    and a two-arg call made under the same seed. (Downstream LATENTS at
    t>0 legitimately diverge between the two runs -- the t==0 h differs
    by design and that difference propagates; what is pinned here is
    that no t>0 step ever consults first_prev_action.)"""
    cfg = _small_cfg()
    rssm = RSSM(cfg)
    embed, actions = _inputs(cfg)
    B = embed.shape[0]
    # Action 0's ONE-HOT -- deliberately distinct from the zero vector
    # that encodes "no previous action", so a mix-up between the two is
    # visible in the comparison below.
    first_prev = F.one_hot(
        torch.zeros(B, dtype=torch.long), num_classes=cfg.num_actions,
    ).float()

    seen: list[torch.Tensor] = []
    orig_step = rssm._step_deter

    def spy(prev_stoch, prev_action_onehot, prev_deter):
        seen.append(prev_action_onehot.detach().clone())
        return orig_step(prev_stoch, prev_action_onehot, prev_deter)

    rssm._step_deter = spy
    try:
        torch.manual_seed(11)
        rssm.observe(embed, actions, first_prev_action=first_prev)
        with_fpa = list(seen)
        seen.clear()
        torch.manual_seed(11)
        rssm.observe(embed, actions)
        without_fpa = list(seen)
    finally:
        rssm._step_deter = orig_step

    L = embed.shape[1]
    assert len(with_fpa) == L == len(without_fpa)
    # t==0: supplied action vs the zero default.
    assert torch.equal(with_fpa[0], first_prev)
    assert torch.equal(without_fpa[0], torch.zeros(B, cfg.num_actions))
    # t>0: the shift is action_seq[:, t-1] in BOTH calls -- first_prev
    # never reappears.
    for t in range(1, L):
        assert torch.equal(with_fpa[t], actions[:, t - 1])
        assert torch.equal(without_fpa[t], actions[:, t - 1])
        assert torch.equal(with_fpa[t], without_fpa[t])


# ---------------------------------------------------------------------------
# Dreamer side: `_prev_actions` zeroing on done
# (src/training/dreamer.py, the done branch of _collect_step)
# ---------------------------------------------------------------------------

class _FakeRewardFn:
    """Stands in for nes_core's reward function: no state, no signal."""

    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def compute(self, ram, action: int):
        return 0.0, False, None


class _FakePool:
    """Just enough pool for one _collect_step: returns canned StepResults
    regardless of the bitmasks (the action choice is not what's pinned)."""

    def __init__(self, results) -> None:
        self._results = results

    def step_all(self, bitmasks):
        return list(self._results)


def test_dreamer_prev_action_is_zeroed_on_done(tmp_path) -> None:
    """The done branch of DreamerTrainer._collect_step must override the
    post-step store with 0: `r` is the auto-reset FIRST frame of a new
    episode, the RSSM state was just re-zeroed, so the next observe()
    must condition on zeros, not on the terminal action of the episode
    that just ended. (Constructing DreamerTrainer needs no pool -- run()
    is what builds one -- so a fake pool standing in for step_all makes
    the done branch drivable without a ROM.)"""
    pytest.importorskip("nes_core")
    from src.emulation.rust_pool_adapter import StepResult
    from src.emulation.frame_utils import FrameStacker
    from src.training.dreamer import DreamerTrainer

    profile = {
        "name": "test",
        "action_space": ["noop", "right", "a", "b"],
        "frame_skip": 16,
        "reward_weights": {},
        "dreamer": {
            "batch_size": 2, "seq_len": 8, "imag_horizon": 4,
            "replay_capacity": 200, "warmup_steps": 0,
        },
    }
    t = DreamerTrainer(
        rom_path="/dev/null", game_profile=profile, num_instances=2,
        checkpoint_dir=str(tmp_path),
    )

    # Mirror the per-worker setup run() does before its first _collect_step.
    t._stackers = [FrameStacker() for _ in range(2)]
    t._reward_fns = [_FakeRewardFn() for _ in range(2)]
    t._rssm_states = [
        t.wm.rssm.initial_state(1, t.device) for _ in range(2)
    ]
    t._prev_actions[:] = 1        # stale "previous action" from prior steps
    t._episode_steps = np.zeros(2, dtype=np.int64)

    pp = np.zeros((84, 84), dtype=np.uint8)
    frame = np.zeros((240, 256, 4), dtype=np.uint8)
    t.pool = _FakePool([
        StepResult(worker_id=0, frame=frame, ram_snapshot=bytes(2048),
                   done=True, preprocessed=pp),    # episode ended
        StepResult(worker_id=1, frame=frame, ram_snapshot=bytes(2048),
                   done=False, preprocessed=pp),   # still running
    ])

    stacked = np.zeros((2, 4, 84, 84), dtype=np.uint8)
    t._collect_step(stacked)

    # Worker 0: the done branch overrides the post-step store...
    assert t._prev_actions[0] == 0
    # ...re-arms a zero RSSM state for the fresh episode...
    assert torch.all(t._rssm_states[0].deter == 0.0)
    assert torch.all(t._rssm_states[0].stoch == 0.0)
    # ...resets the episode step counter and the reward-fn state.
    assert t._episode_steps[0] == 0
    assert t._reward_fns[0].resets == 1

    # Worker 1: still mid-episode -- the plain post-step store applies
    # (whatever the actor chose, in [0, num_actions)), no zeroing, no
    # reset, steps advanced.
    assert 0 <= t._prev_actions[1] < t.num_actions
    assert t._episode_steps[1] == 1
    assert t._reward_fns[1].resets == 0
