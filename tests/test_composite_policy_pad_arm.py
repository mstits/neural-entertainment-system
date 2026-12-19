"""AUTHORED STATICALLY 2026-12-18 — run before merge.

Regression pins for the pad-arm adapter lifecycle in
`src/training/composite_policy.py` (2026-12-17 audit, begin() ~510-523,
observe()'s level-switch branch ~585-600, mid-pad branch ~633-645).

The pre-fix bug: begin() with `entry_opts[key].noop_pad > 0` skipped
adapter creation entirely (the adapter was only built in the no-pad
branch), so `self.adapter` stayed None while the pad was armed. An
area-byte change DURING the pad with `continuous_stack: true` then hit
`self.adapter.push(...)` on None in observe()'s area-change branch —
AttributeError, which the episode harness swallowed and silently scored
the episode 0 via the eval_composite sentinel.

Fixture style mirrors tests/test_composite_policy.py (stub extractor +
stub net + minimal RAM), no emulator, no checkpoints.
"""

from __future__ import annotations

import numpy as np
import torch

from src.training.composite_policy import CompositeController
from src.training.smb_sequential import RAM_AREA, RAM_DISPLAY, RAM_WORLD


def mk_ram(world: int, display: int) -> bytearray:
    """Minimal RAM blob carrying just the router bytes ($075F world,
    $075C level) — same helper shape as tests/test_composite_policy.py."""
    ram = bytearray(0x800)
    ram[RAM_WORLD] = world & 0xFF
    ram[RAM_DISPLAY] = display & 0xFF
    return ram


class _AreaKeyedExtractor:
    """Tile extractor whose feature is the internal area byte ($0760),
    repeated — lets a `push` (history preserved) be told apart from a
    `reset` (history wiped) even though the displayed level never
    changes."""

    feature_dim = 8

    def extract(self, ram) -> np.ndarray:
        return np.full(self.feature_dim, int(ram[RAM_AREA]), dtype=np.int8)


class _StubNet:
    """Stateless net that always argmaxes to a fixed action index."""

    def __init__(self, action_idx: int) -> None:
        self._idx = action_idx

    def forward_ac(self, x):
        logits = torch.full((x.shape[0], 7), -1.0)
        logits[:, self._idx] = 10.0
        return logits, torch.zeros(x.shape[0])


def _area_levelnet(label, action_idx):
    from src.training.composite_policy import LevelNet
    return LevelNet(
        label=label, net=_StubNet(action_idx), is_recurrent=False,
        mode="tile", bitmasks=(0, 0x80, 0x81, 0x82, 0x83, 0x01, 0x40),
        device=torch.device("cpu"), extractor=_AreaKeyedExtractor(),
        stack_size=4, feature_dim=8,
    )


def test_begin_with_noop_pad_arms_the_adapter() -> None:
    """begin() must build + reset-seed the incoming net's adapter in the
    pad branch too — the pad is a well-defined state, not a None-shaped
    trap."""
    net = _area_levelnet("1-1", action_idx=1)
    ctrl = CompositeController(
        {"1-1": net}, ["1-1"], torch.device("cpu"), k=2,
        entry_opts={"1-1": {"noop_pad": 3}},
    )
    ram = mk_ram(0, 0)
    ram[RAM_AREA] = 0
    ctrl.begin(ram, None)

    assert ctrl._gx_pad == 3                      # pad armed
    assert ctrl.adapter is not None               # THE FIX: not None
    assert np.all(ctrl.obs == 0)                  # reset-seeded from area 0
    assert ctrl.act() == 0                        # noop through the pad


def test_area_change_during_pad_pushes_through_the_armed_adapter() -> None:
    """THE regression: begin(noop_pad>0) -> area-byte change -> observe()
    must flow through the adapter armed at pad-arm time. Pre-fix this
    raised AttributeError on None.adapter and the episode silently
    scored 0."""
    net = _area_levelnet("1-1", action_idx=1)
    ctrl = CompositeController(
        {"1-1": net}, ["1-1"], torch.device("cpu"), k=2,
        entry_opts={"1-1": {"noop_pad": 2, "continuous_stack": True}},
    )
    ram_start = mk_ram(0, 0)
    ram_start[RAM_AREA] = 0
    ctrl.begin(ram_start, None)
    pad_adapter = ctrl.adapter
    assert pad_adapter is not None

    # Scene cut during the pad: area byte changes, displayed level does
    # not, so observe() takes the area-change branch, which (with
    # continuous_stack) pushes through the CURRENT adapter.
    ram_cut = mk_ram(0, 0)
    ram_cut[RAM_AREA] = 1
    assert ctrl.observe(ram_cut, None, 1) is None  # would AttributeError pre-fix

    # push() preserved history: 3 old (0) slots + 1 new (1) slot — NOT
    # a fresh reset (which would be all-1).
    assert ctrl.adapter is pad_adapter
    assert np.all(ctrl.obs[:24] == 0)
    assert np.all(ctrl.obs[24:] == 1)


def test_area_change_during_pad_without_continuous_stack_reseeds() -> None:
    """Without continuous_stack, an area change during the pad replaces
    the adapter and reset-seeds it — also fine now that the adapter is
    armed in the pad branch (pre-fix: the same AttributeError)."""
    net = _area_levelnet("1-1", action_idx=1)
    ctrl = CompositeController(
        {"1-1": net}, ["1-1"], torch.device("cpu"), k=2,
        entry_opts={"1-1": {"noop_pad": 2}},
    )
    ram_start = mk_ram(0, 0)
    ram_start[RAM_AREA] = 0
    ctrl.begin(ram_start, None)

    ram_cut = mk_ram(0, 0)
    ram_cut[RAM_AREA] = 1
    assert ctrl.observe(ram_cut, None, 1) is None  # would AttributeError pre-fix
    assert np.all(ctrl.obs == 1)                   # fresh reset from the new area
    assert ctrl.switches == 0                      # same level -> no switch counted


def test_pad_ends_with_a_fresh_reset_seeded_from_the_pad_end_frame() -> None:
    """Mid-pad observe() decrements and, at pad end, re-creates the
    adapter and re-seeds it from the pad-end frame (the load -> one-noop
    -> act replay convention) — whatever was pushed mid-pad is
    discarded."""
    net = _area_levelnet("1-1", action_idx=1)
    ctrl = CompositeController(
        {"1-1": net}, ["1-1"], torch.device("cpu"), k=2,
        entry_opts={"1-1": {"noop_pad": 1, "continuous_stack": True}},
    )
    ram = mk_ram(0, 0)
    ram[RAM_AREA] = 0
    ctrl.begin(ram, None)
    begin_adapter = ctrl.adapter

    # A same-area step mid-pad: no area change, so the mid-pad branch
    # decrements and (reaching 0) rebuilds + re-seeds.
    assert ctrl.observe(mk_ram(0, 0), None, 1) is None
    assert ctrl._gx_pad == 0
    assert ctrl.adapter is not begin_adapter       # re-created at pad end
    assert np.all(ctrl.obs == 0)                   # re-seeded from the pad-end frame
