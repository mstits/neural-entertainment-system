"""Inertness + discrimination tests for the LEX-LATCH lock objective
(B-O2, Contra gx-3072 wall, docs/research/CONTRA_WALL_2026-08-27.md,
Route B).

Four groups, matching the anti-vacuity discipline the campaign is bound
by (six vacuous gates have already shipped; this one must prove it can
FAIL):

  T1 -- the default stream (mode absent, or explicitly "off", or
        selected but not yet ARMED) is byte-identical to the pre-change
        solver: same pick-key sequence, same final RNG state.
  T2 -- once genuinely armed, every cell OUTSIDE this run's own lock is
        untouched: `_lock_weight_factor` == 1.0, `_sel_maxscore` is
        bit-equal to an unarmed run's, and `record()` sees `merit=None`
        for it.
  T3 -- THE MUTATION TEST. `Solver._lock_armed` and `Solver._in_lock`
        are each independently forced to always report True, and T1/T2's
        own assertions are shown to FAIL under that mutation -- proving
        the guard was actually doing the work, not just existing.
  T4 -- THE ABORT CRITERION. Run entirely offline against the banked
        solve20 archive (no emulation): does the count-arm selection
        weight formula, given a real (if here synthetic-for-testing)
        merit signal, actually redistribute picks across the archive's
        own banked wall cells -- paired with a shuffle control, so a
        pass cannot be "re-weighting noise looks like a distribution
        shift".
"""

from __future__ import annotations

import pickle
import time
import zlib
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from scripts.go_explore_solve import Solver, count_wmax, in_lock_key, lock_armed
from tests.test_go_explore_solve import (
    _burst_cells,
    _burst_solver,
    _ocell,
    _ortho_solver,
    _parse_solver_argv,
)

ARCHIVE_PATH = (Path(__file__).resolve().parents[1]
               / "runs" / "play_one_well" / "contra" / "solve20"
               / "archive.pkl")

_LOCK_METHODS = ("_lock_armed", "_in_lock", "_lock_weight_factor",
                 "_lock_weighted_pick")


def _lock_archive_ns(cells, merits: dict | None = None):
    """Archive stand-in that adds `merit_of()` on top of `_ortho_solver`'s
    bare `SimpleNamespace(cells=...)` — the real `GoExploreArchive`'s
    accessor, backed by a plain dict a test can seed directly."""
    m = dict(merits or {})
    return SimpleNamespace(cells={c.key: c for c in cells},
                           merit_of=lambda key, default=0.0, _m=m:
                               _m.get(key, default))


def _lock_deep_solver(cells, *, merits=None, **over):
    """Isolates the DEEP-FRONTIER arm (deep_bias=1.0, ortho off) with the
    lock-objective methods bound, exactly like `_ortho_solver` isolates
    the ortho arm for its own tests."""
    f = _ortho_solver(cells, ortho_mode="off",
                      args=SimpleNamespace(deep_bias=1.0), **over)
    f.archive = _lock_archive_ns(cells, merits)
    for name in _LOCK_METHODS:
        setattr(f, name, MethodType(getattr(Solver, name), f))
    return f


def _lock_count_solver(cells, *, merits=None, **over):
    """Isolates the COUNT arm (sel_mode=count, deep/ortho off)."""
    f = _ortho_solver(cells, ortho_mode="off", sel_mode="count", **over)
    f.args.deep_bias = 0.0
    f.archive = _lock_archive_ns(cells, merits)
    for name in _LOCK_METHODS:
        setattr(f, name, MethodType(getattr(Solver, name), f))
    return f


BUILDERS = (_lock_deep_solver, _lock_count_solver)


def _picks_and_state(f, n=300):
    f._sel_cells = None      # force one refresh, then a stable cache
    picks = [f.select().key for _ in range(n)]
    return picks, f.rng.bit_generator.state


def _assert_matches_off(build_fn, lock_kwargs, n=300):
    """The shared helper T1 calls directly (must not raise) and T3 wraps
    in `pytest.raises` (must raise once the guard is mutated). Builds a
    FRESH cell population for each solver -- `select()` mutates
    `times_chosen`/`explored` on its cell objects in place, so the two
    solvers under comparison must never share the same underlying
    `_ocell` instances or the second one silently inherits the first
    one's picks as its own starting state."""
    off = build_fn(_burst_cells())
    on = build_fn(_burst_cells(), **lock_kwargs)
    picks_off, state_off = _picks_and_state(off, n)
    picks_on, state_on = _picks_and_state(on, n)
    assert picks_on == picks_off, "pick-key sequence diverged from off"
    assert state_on == state_off, "rng state diverged from off"


# ---------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------

def test_lock_objective_cli_defaults_to_off(monkeypatch):
    args = _parse_solver_argv(monkeypatch)
    assert args.lock_objective == "off"


def test_lock_objective_cli_offers_latch(monkeypatch):
    args = _parse_solver_argv(monkeypatch, "--lock-objective", "latch")
    assert args.lock_objective == "latch"


# ---------------------------------------------------------------------
# Pure-function primitives
# ---------------------------------------------------------------------

def test_lock_armed_mirrors_ortho_armed_shape():
    assert lock_armed("latch", 100.0, 220.0, 120.0) is True
    assert lock_armed("latch", 100.0, 219.9, 120.0) is False
    for mode in ("off", "", None):
        assert lock_armed(mode, 0.0, 1e9, 0.0) is False


def test_in_lock_key_is_band_and_axis_exact():
    key = (0, 0, 0, (), 0, (), 2, 9, (1,), 5, 191)
    assert in_lock_key(key, max_sect=0, max_area=2, topgx=191, band=0)
    assert not in_lock_key(key, max_sect=0, max_area=2, topgx=192, band=0)
    assert in_lock_key(key, max_sect=0, max_area=2, topgx=192, band=1)
    assert not in_lock_key(key, max_sect=1, max_area=2, topgx=191, band=0)
    assert not in_lock_key(key, max_sect=0, max_area=3, topgx=191, band=0)


def test_count_wmax_extends_without_moving_the_legacy_ceiling():
    assert count_wmax(0.0, 1.0) == pytest.approx(1.1)
    assert count_wmax(0.0, 1.0, 1.0) == pytest.approx(1.1)
    assert count_wmax(0.0, 1.0, 1.0, 1.0) == pytest.approx(1.1)
    assert count_wmax(0.0, 1.0, 1.0, 3.0) == pytest.approx(3.3)


# ---------------------------------------------------------------------
# T1 -- default stream is byte-identical with the arm off
# ---------------------------------------------------------------------

@pytest.mark.parametrize("build_fn", BUILDERS)
def test_lock_objective_absent_matches_explicit_off(build_fn):
    _assert_matches_off(build_fn, {"lock_mode": "off"})


@pytest.mark.parametrize("build_fn", BUILDERS)
def test_lock_objective_latch_but_unarmed_matches_off(build_fn):
    # Selected but the frontier has not pinned long enough (lock_pin_secs
    # is enormous): this must cost NOTHING extra, not merely pick "as if"
    # uniformly through a different (rejection-loop) code path, which
    # would still perturb the RNG stream for every arm running after it.
    _assert_matches_off(build_fn,
                        {"lock_mode": "latch", "lock_band": 0,
                         "lock_pin_secs": 120.0, "_pin_time": time.time()})


def test_observe_is_a_strict_no_op_when_off(monkeypatch):
    # The observe()-side half of T1: with the arm off, `merit` stays
    # None and `record()` is called exactly as it always was (no new
    # kwarg VALUE, even though the kwarg is now always passed).
    cell = _ocell(4, 0)
    f = _burst_solver([cell], learn_every=0)
    calls = []
    real = f.archive.record
    def spy(*a, **kw):
        calls.append(kw.get("merit", "MISSING"))
        return real(*a, **kw)
    f.archive.record = spy
    assert f.observe(0, bytes(2048), [0], 1, "entrance", ctx={}) == "live"
    assert calls == [None]


# ---------------------------------------------------------------------
# T2 -- an armed run scores and weights every non-lock cell identically
# ---------------------------------------------------------------------

def test_lock_weight_factor_is_the_identity_off_the_lock():
    cells = _burst_cells()          # gx in range(12), yb in range(8), area 0
    off = _lock_count_solver(cells)
    on = _lock_count_solver(cells, lock_mode="latch", lock_band=0,
                            lock_pin_secs=0.0, _pin_time=0.0, max_area=0)
    on._refresh_sel_cache()
    assert on._lock_armed() is True
    non_lock = [c.key for c in cells if c.key[-1] != on._sel_topgx]
    lock_keys = [c.key for c in cells if c.key[-1] == on._sel_topgx]
    assert non_lock and lock_keys
    for key in non_lock:
        assert on._in_lock(key) is False
        assert on._lock_weight_factor(key) == 1.0
        assert off._lock_weight_factor(key) == 1.0
    assert any(on._in_lock(k) for k in lock_keys)


def test_sel_maxscore_is_untouched_armed_vs_off():
    cells = _burst_cells()
    off = _lock_count_solver(cells)
    on = _lock_count_solver(cells, lock_mode="latch", lock_pin_secs=0.0,
                            _pin_time=0.0)
    off._refresh_sel_cache()
    on._refresh_sel_cache()
    assert on._sel_maxscore == off._sel_maxscore


def test_record_sees_merit_none_for_a_key_outside_this_runs_own_lock():
    # max_area mismatched on purpose: no key this run ever produces can
    # satisfy `_in_lock`, no matter how strongly the objective is armed.
    cell = _ocell(4, 0)
    f = _burst_solver([cell], learn_every=0, lock_mode="latch",
                      lock_band=0, lock_pin_secs=0.0, max_area=999)
    f._sel_topgx = 4
    for name in ("_lock_armed", "_in_lock", "_lock_latch_merit"):
        setattr(f, name, MethodType(getattr(Solver, name), f))
    calls = []
    real = f.archive.record
    def spy(*a, **kw):
        calls.append(kw.get("merit", "MISSING"))
        return real(*a, **kw)
    f.archive.record = spy
    assert f.observe(0, bytes(2048), [0], 1, "entrance", ctx={}) == "live"
    assert calls == [None]


def test_record_sees_a_real_merit_for_a_key_inside_this_runs_own_lock():
    # Positive control for the test above: same objective, but this
    # run's own max_area/max_sect/topgx now DO match the key observe()
    # produces, so merit must stop being None.
    cell = _ocell(4, 0)
    f = _burst_solver([cell], learn_every=0, lock_mode="latch",
                      lock_band=0, lock_pin_secs=0.0, max_area=0)
    f._sel_topgx = 4
    for name in ("_lock_armed", "_in_lock", "_lock_latch_merit"):
        setattr(f, name, MethodType(getattr(Solver, name), f))
    calls = []
    real = f.archive.record
    def spy(*a, **kw):
        calls.append(kw.get("merit", "MISSING"))
        return real(*a, **kw)
    f.archive.record = spy
    assert f.observe(0, bytes(2048), [0], 1, "entrance", ctx={}) == "live"
    assert calls == [0.0]     # first in-lock observation: entry snapshot only


def test_the_probe_control_is_rooted_at_the_key_first_entered_not_the_burst_root():
    # Regression for a real bug caught live (2026-08-27): a burst can be
    # ROOTED a few gx buckets short of the lock and cross into it
    # mid-burst (common from the deep arm's 24-bucket sub-band with
    # --lock-band 0). The paired-NOOP control must be probed from the
    # KEY actually entered, not from `ctx["key"]` (the burst's root) --
    # otherwise the "matched" control starts from a different RAM state
    # than the real lineage did, which is not a control on anything.
    lock_cell = _ocell(4, 0)     # gx bucket 4 == topgx: in lock
    root_cell = _ocell(3, 0)     # gx bucket 3 != topgx: NOT in lock
    f = _burst_solver([lock_cell, root_cell], learn_every=0,
                      lock_mode="latch", lock_band=0, lock_pin_secs=0.0,
                      lock_latch_hold=8, max_area=0)
    f._sel_topgx = 4
    for name in ("_lock_armed", "_in_lock", "_lock_latch_merit"):
        setattr(f, name, MethodType(getattr(Solver, name), f))
    assert f._in_lock(lock_cell.key) is True
    assert f._in_lock(root_cell.key) is False

    probed_with = []
    f._lock_probe_control = lambda root_key: (
        probed_with.append(root_key) or None)

    ctx = {"key": root_cell.key}     # burst rooted OFF the lock
    # First in-lock observation: captures the entry snapshot AND which
    # key it was entered at.
    f._lock_latch_merit(lock_cell.key, bytes(2048), ctx)
    assert ctx["_lock_entry_key"] == lock_cell.key
    assert ctx["_lock_entry_key"] != root_cell.key
    # Second observation: the probe must be queried against the ENTRY
    # key, never the burst root.
    ram2 = b"\x01" + bytes(2047)
    f._lock_latch_merit(lock_cell.key, ram2, ctx)
    assert probed_with == [lock_cell.key]


# ---------------------------------------------------------------------
# T3 -- THE MUTATION TEST
# ---------------------------------------------------------------------

@pytest.mark.parametrize("build_fn", BUILDERS)
def test_the_armed_guard_is_load_bearing(monkeypatch, build_fn):
    kwargs = {"lock_mode": "latch", "lock_band": 0,
             "lock_pin_secs": 120.0, "_pin_time": time.time()}
    # Un-mutated: this is exactly test_lock_objective_latch_but_unarmed_
    # matches_off above, restated so the mutation below has a live
    # control right next to it.
    _assert_matches_off(build_fn, kwargs)
    monkeypatch.setattr(Solver, "_lock_armed", lambda self: True)
    with pytest.raises(AssertionError):
        _assert_matches_off(build_fn, kwargs)


def test_the_in_lock_guard_is_load_bearing(monkeypatch):
    cells = _burst_cells()
    hot_key = max(cells, key=lambda c: c.key[-1]).key
    merits = {hot_key: 0.9}

    def _weight(mutated: bool):
        if mutated:
            monkeypatch.setattr(Solver, "_in_lock", lambda self, key: True)
        f = _lock_count_solver(cells, merits=merits, lock_mode="latch",
                               lock_pin_secs=0.0, _pin_time=0.0,
                               max_area=999)   # mismatched: nothing is
                                                # really in lock
        f._refresh_sel_cache()
        return f._lock_weight_factor(hot_key)

    assert _weight(False) == 1.0     # honest guard: area mismatch -> off
    assert _weight(True) != 1.0      # mutated guard: now "in lock" leaks in


def test_observe_merit_wiring_is_load_bearing(monkeypatch):
    # The observe()-side counterpart: mutate `_in_lock` to always True
    # and show the "outside this run's own lock" record-merit test above
    # now fails, i.e. `record()` starts seeing non-None merit for a key
    # that was never supposed to be in this run's lock.
    cell = _ocell(4, 0)

    def _merit_seen(mutated: bool):
        f = _burst_solver([cell], learn_every=0, lock_mode="latch",
                          lock_band=0, lock_pin_secs=0.0, max_area=999)
        f._sel_topgx = 4
        for name in ("_lock_armed", "_in_lock", "_lock_latch_merit"):
            setattr(f, name, MethodType(getattr(Solver, name), f))
        if mutated:
            f._in_lock = MethodType(lambda self, key: True, f)
        calls = []
        real = f.archive.record
        def spy(*a, **kw):
            calls.append(kw.get("merit", "MISSING"))
            return real(*a, **kw)
        f.archive.record = spy
        f.observe(0, bytes(2048), [0], 1, "entrance", ctx={})
        return calls[-1]

    assert _merit_seen(False) is None
    assert _merit_seen(True) is not None


# ---------------------------------------------------------------------
# T4 -- THE ABORT CRITERION: offline discrimination against the banked
# solve20 archive. No emulation; seconds.
# ---------------------------------------------------------------------

def _synthetic_merit(key, seed: int = 1) -> float:
    """A reproducible stand-in merit, deliberately built from the axes
    the campaign already measured as LIVE and NON-score at the wall
    (route_sig, sig, yband) and deliberately EXCLUDING hp (the axis the
    characterisation found `best_score` already leaks, the transient-
    multiplex artifact) -- so a pass here cannot be re-discovering that
    artifact under a new name. `crc32` over a `repr()`, not `hash()`, so
    the value is stable across interpreter runs regardless of
    PYTHONHASHSEED (`repr` of an int/tuple payload is hash-seed-
    independent; `hash()` of one is not, for the str/bytes case CRC32
    sidesteps entirely)."""
    payload = repr((seed, key[-6], key[-3], key[-2])).encode()
    h = zlib.crc32(payload)
    return (h % 1_000_003) / 1_000_003.0


@pytest.mark.skipif(not ARCHIVE_PATH.exists(),
                    reason="banked solve20 archive not present on this "
                           "machine")
def test_the_objective_actually_discriminates_inside_the_lock():
    with open(ARCHIVE_PATH, "rb") as fh:
        cells_dict = pickle.load(fh)
    topgx = max(c.key[-1] for c in cells_dict.values())
    wall_cells = [c for c in cells_dict.values() if c.key[-1] == topgx]
    # Sanity: this really is the banked wall the characterisation found
    # (measured 1,331 distinct cells at the terminal bucket), not some
    # accident of the pickle's shape.
    assert len(wall_cells) > 500, (
        f"only {len(wall_cells)} cells at the archive's own top gx "
        f"bucket {topgx} -- this is not the wall the characterisation "
        f"measured (1,331); T4 needs the real archive, not a stand-in")

    real_merits = {c.key: _synthetic_merit(c.key, seed=1) for c in wall_cells}
    shuffled_vals = list(real_merits.values())
    np.random.default_rng(0).shuffle(shuffled_vals)
    shuffled_merits = dict(zip(real_merits.keys(), shuffled_vals))

    def _make(merits, mode):
        f = _lock_count_solver(wall_cells, merits=merits,
                               max_area=wall_cells[0].key[-5],
                               max_sect=wall_cells[0].key[0])
        f.lock_mode = mode
        f.lock_pin_secs = 0.0
        f._pin_time = 0.0
        f.lock_band = 0
        # A strong multiplier ON PURPOSE: T4 asks "can the selection
        # MECHANISM discriminate at all, given a real merit signal" --
        # not "does the shipped --lock-weight default (1.0) already do
        # so". The live campaign chooses its own operating point
        # separately (see runs/contra_lock2/B-O2/).
        f.lock_weight = 20.0
        return f

    f_off = _make({}, "off")
    f_real = _make(real_merits, "latch")
    f_shuf = _make(shuffled_merits, "latch")

    def _pick_hist(f, n=20_000):
        f._refresh_sel_cache()
        counts: dict = {}
        for _ in range(n):
            c = f.select()
            counts[c.key] = counts.get(c.key, 0) + 1
        return counts

    n_draws = 20_000
    hist_off = _pick_hist(f_off, n_draws)
    hist_real = _pick_hist(f_real, n_draws)
    hist_shuf = _pick_hist(f_shuf, n_draws)

    keys = [c.key for c in wall_cells]

    def _tv(a, b):
        return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in keys) / n_draws

    tv_real = _tv(hist_real, hist_off)
    tv_shuf = _tv(hist_shuf, hist_off)

    # Decile split by the REAL merit ranking -- used to grade BOTH the
    # real run and the shuffled run against the SAME partition, which is
    # what makes this a pairing test rather than a magnitude test. A
    # TV-distance-only comparison (real vs shuffled, both vs off) is NOT
    # enough here: shuffling redistributes the identical multiset of
    # weight VALUES onto different keys, so the aggregate deviation from
    # uniform is nearly the same either way (measured below) -- it is
    # the CORRELATION with the real ranking that a broken pairing must
    # destroy, not the amount of total probability mass that moved.
    order = sorted(keys, key=lambda k: real_merits[k])
    decile = max(1, len(order) // 10)
    bottom, top = order[:decile], order[-decile:]
    bottom_picks = sum(hist_real.get(k, 0) for k in bottom)
    top_picks = sum(hist_real.get(k, 0) for k in top)
    shuf_bottom_picks = sum(hist_shuf.get(k, 0) for k in bottom)
    shuf_top_picks = sum(hist_shuf.get(k, 0) for k in top)

    print(f"[T4] wall_cells={len(wall_cells)} tv_real={tv_real:.3f} "
          f"tv_shuffled={tv_shuf:.3f} top_decile_picks={top_picks} "
          f"bottom_decile_picks={bottom_picks} "
          f"shuffled_top_by_real_rank={shuf_top_picks} "
          f"shuffled_bottom_by_real_rank={shuf_bottom_picks}")

    # Pre-registered thresholds (design doc): TV >= 0.20 against the
    # arm-off distribution, and the top merit decile outdrawn by >= 3x
    # over the bottom decile.
    assert tv_real >= 0.20, (
        "the selection mechanism did not measurably redistribute picks "
        "across the archive's own wall cells given a real merit signal "
        "-- ABORT: the defect is misdiagnosed, selection still cannot "
        "prefer one wall state over another")
    assert top_picks >= 3 * max(bottom_picks, 1), (
        "top-merit-decile cells were not preferred >= 3x over the "
        "bottom decile -- ABORT")
    # Shuffle control, graded against the SAME real-merit decile split:
    # destroying the (key, merit) pairing must collapse the preference
    # for "the cells the real run called top-decile" back toward parity,
    # or "real beats shuffled" was never actually about WHICH cell holds
    # WHICH merit. (A plain TV-distance-vs-off comparison would not have
    # caught this: tv_shuf lands within ~0.01 of tv_real here, because
    # shuffling preserves the multiset of weight values and only
    # scrambles which key gets which -- it is this ranked-partition
    # ratio, not the aggregate TV distance, that the shuffle must break.)
    real_ratio = top_picks / max(bottom_picks, 1)
    shuf_ratio = shuf_top_picks / max(shuf_bottom_picks, 1)
    assert shuf_ratio < real_ratio / 2, (
        f"a shuffled merit assignment still preferred the real run's "
        f"top decile {shuf_ratio:.2f}x over its bottom decile (real: "
        f"{real_ratio:.2f}x) -- the effect is not actually keyed to "
        f"which cell holds which merit")
