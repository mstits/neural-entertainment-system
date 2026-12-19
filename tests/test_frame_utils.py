"""Tests for the frame / tile feature stackers.

TileFeatureStacker is the temporal-context layer that turns the
175-dim point-in-time SMB tile vector into a 700-dim 4-frame stack
(yumouwei recipe). Its ring-wrap correctness is load-bearing — a
bug here silently feeds the policy a scrambled history and the
training run just doesn't learn.

Also pins `_resize_area`'s area-weighting: the NumPy path must match
the Rust kernel's (`nes_core::preprocess::resize_area_into`)
real-valued overlap weighting, not nearest-neighbor -- the old
fallback diverged from the Pool's observations and shifted the
observation space at the BC→RL handoff (2026-12 audit).
"""

from __future__ import annotations

import numpy as np

from src.emulation.frame_utils import TileFeatureStacker, _resize_area


FEATURE_DIM = 8
STACK_SIZE = 4


def _vec(label: int) -> np.ndarray:
    """Distinct, identifiable feature vector. label 1 → [1,1,1,...]."""
    return np.full((FEATURE_DIM,), label, dtype=np.int8)


def test_reset_fills_ring_with_initial_features() -> None:
    """reset(v0) must produce concat(v0, v0, v0, v0) — no zero
    padding leaking into the first observation of the episode."""
    s = TileFeatureStacker(stack_size=STACK_SIZE, feature_dim=FEATURE_DIM)
    out = s.reset(_vec(7))
    assert out.shape == (STACK_SIZE * FEATURE_DIM,)
    expected = np.concatenate([_vec(7)] * STACK_SIZE)
    np.testing.assert_array_equal(out, expected)


def test_push_until_full_preserves_oldest_to_newest_order() -> None:
    """After reset(v0) + push(v1..v4) the output must be concat(v1, v2, v3, v4)
    — i.e. the ring rotates so the oldest live frame is at offset 0."""
    s = TileFeatureStacker(stack_size=STACK_SIZE, feature_dim=FEATURE_DIM)
    s.reset(_vec(0))
    out = None
    for i in range(1, STACK_SIZE + 1):
        out = s.push(_vec(i))
    expected = np.concatenate([_vec(1), _vec(2), _vec(3), _vec(4)])
    np.testing.assert_array_equal(out, expected)


def test_push_past_capacity_wraps_correctly() -> None:
    """Push 6 distinct vectors into a stack of 4 — only the last 4
    should survive, still in oldest→newest order."""
    s = TileFeatureStacker(stack_size=STACK_SIZE, feature_dim=FEATURE_DIM)
    s.reset(_vec(0))
    out = None
    for i in range(1, 7):  # v1..v6
        out = s.push(_vec(i))
    expected = np.concatenate([_vec(3), _vec(4), _vec(5), _vec(6)])
    np.testing.assert_array_equal(out, expected)


def test_reset_after_push_clears_history() -> None:
    """A fresh reset mid-stream must wipe the entire window — episode
    boundaries can't leak the previous episode's frames into the next."""
    s = TileFeatureStacker(stack_size=STACK_SIZE, feature_dim=FEATURE_DIM)
    s.reset(_vec(0))
    for i in range(1, 5):
        s.push(_vec(i))
    out = s.reset(_vec(99))
    expected = np.concatenate([_vec(99)] * STACK_SIZE)
    np.testing.assert_array_equal(out, expected)


def test_vectorized_matches_per_slot_reference() -> None:
    """The optimized np.concatenate flatten must produce the same
    bytes as a per-slot Python reference, across every possible
    head position. Guards future micro-opts of _flatten_oldest_to_newest."""
    s = TileFeatureStacker(stack_size=STACK_SIZE, feature_dim=FEATURE_DIM)
    s.reset(_vec(0))
    # Walk the head pointer through every position in the ring.
    for i in range(1, STACK_SIZE + 1):
        s.push(_vec(i))
        # Reference: explicit per-slot copy in oldest→newest order.
        ref = np.empty(STACK_SIZE * FEATURE_DIM, dtype=np.int8)
        for k in range(STACK_SIZE):
            ref[k * FEATURE_DIM:(k + 1) * FEATURE_DIM] = s._ring[
                (s._head + k) % STACK_SIZE
            ]
        np.testing.assert_array_equal(s._flatten_oldest_to_newest(), ref)


# ---------------------------------------------------------------------------
# _resize_area -- area-weighting pins (must match the Rust kernel)
# ---------------------------------------------------------------------------


def test_resize_uniform_region_stays_uniform() -> None:
    """A uniform-color image must survive area downsampling exactly:
    every output pixel is an area-weighted average of identical values,
    so nothing (and no nearest-neighbor aliasing) can shift it off its
    value."""
    for value in (0, 7, 128, 200, 255):
        out = _resize_area(np.full((240, 256), value, dtype=np.uint8), 84)
        assert out.shape == (84, 84)
        assert (out == value).all(), (
            f"value {value} drifted under area resize: "
            f"{out.min()}..{out.max()}"
        )


def test_resize_area_weights_match_hand_computed_case() -> None:
    """Hand-computed 4→3 case pinning the real-valued overlap weights
    (s = 4/3, footprint area (4/3)² = 16/9 per output pixel). A 255
    stripe occupying source rows 1-2 (y extent [1, 3)), full width:
      * output row 0's y footprint [0, 4/3) overlaps [1, 3) by 1/3;
        with the x footprint contributing 4/3, covered area is
        (1/3)·(4/3) = 4/9 → average 255·(4/9)/(16/9) = 63.75 → 64;
      * row 1's [4/3, 8/3) is fully inside the stripe → 255;
      * row 2's [8/3, 4) overlaps [1, 3) by 1/3 → 63.75 → 64.
    All rounded half-away-from-zero, like Rust's f32::round.
    Nearest-neighbor would alias this to clean [0, 255, 255] rows
    instead, so this pins the 2026-12 area-weighted fix."""
    gray = np.zeros((4, 4), dtype=np.uint8)
    gray[1:3, :] = 255
    out = _resize_area(gray, 3)
    np.testing.assert_array_equal(out[:, 0], np.array([64, 255, 64], dtype=np.uint8))


def test_resize_stripe_lands_only_on_overlapped_outputs() -> None:
    """At the real 240→84 scale (s = 240/84 ≈ 2.857), a 2px-wide stripe
    occupying source rows [2, 4) must contribute ONLY to the output rows
    whose real-valued footprint [o·s, (o+1)·s) intersects [2, 4) -- rows
    0 and 1 -- and nothing beyond. Nearest-neighbor would instead smear
    the stripe over whichever integer row indexes happened to round
    there (previously rows 0-2 via `2·240//84`-style truncation)."""
    gray = np.zeros((240, 256), dtype=np.uint8)
    gray[2:4, :] = 255
    out = _resize_area(gray, 84)
    nonzero_rows = np.nonzero(out[:, 0])[0].tolist()
    assert nonzero_rows == [0, 1]


def test_resize_integer_ratio_fast_path_unchanged() -> None:
    """The exact-integer-ratio reshape+mean branch is still taken when
    both axes divide evenly (here 168/84 = 2): a uniform image maps to
    itself at full value."""
    out = _resize_area(np.full((168, 168), 9, dtype=np.uint8), 84)
    assert (out == 9).all()
