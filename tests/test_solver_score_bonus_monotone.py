"""Pins for the boss_typed monotone damage-dealt accumulator (C8).

AUTHORED STATICALLY 2026-12-18 — run before merge.

On a `boss_typed` profile, `GenericGame.score_bonus`
(scripts/go_explore_solve.py) is a BANKED, monotone damage-dealt
accumulator, not the instantaneous HP deficit it used to be — the
deficit read exactly 0 whenever no tracked boss type was multiplexed
into the observed slots, erasing the kill incentive mid-fight
(docs/research/CONTRA_WALL_2026-08-27.md §5.4; CONTRA_LOCK2 "What to
do next" #3). The contract pinned here, per tracked slot:

  * only a DROP in hp banks credit (prev - cur damage units, x2000);
  * the FIRST sight of a slot re-arms it and banks nothing;
  * a rise banks nothing and RE-ARMS the slot (the same
    re-arm-on-rise discipline as fight_gate_step — a fresh boss
    respawning at full hp is creditable from its own full value);
  * the type byte leaving the tracked set RETAINS the slot's last hp
    (no reset), so a re-entry that starts lower still counts the drop;
  * credit is PER SCORING WORKER (`note_damage_worker` names the
    scorer; the pool steps workers in lockstep through one shared
    adapter, so credit banked by one worker's burst must never land in
    another's bucket);
  * `Solver._assign` zeroes one worker's credit at the same
    load_worker_state boundary as `_fight_reset`, so a fresh burst
    banks from 0 — monotone WITHIN an episode, never across them.

All of that is reachable without a ROM: GenericGame parses a profile
dict (the tests/test_room_fp.py pattern) and score_bonus /
note_damage_worker / reset_damage_credit only touch RAM-image dicts
and per-worker dicts. The _assign wiring is exercised through the
duck-typed MethodType shell tests/test_room_router.py uses for the
real _assign (prev=None so the barren bookkeeping is skipped; the
`_stasis_rejects` map `_assign` reads is provided explicitly).
"""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import numpy as np

from scripts.go_explore_solve import GenericGame, Solver

_TYPE0, _HP0 = 0x0311, 0x04BF
_TYPE1, _HP1 = 0x0312, 0x04C0
_TRACKED, _UNTRACKED = 54, 33

# Contra-base-shaped boss_typed block: two shared slots, the wall guns
# (types 54/68) tracked, the soldiers (33/44) not.
_BT = {
    "types": [_TRACKED, 68],
    "type_addrs": [_TYPE0, _TYPE1],
    "hp_addrs": [_HP0, _HP1],
    "start": 12,
}


def _game() -> GenericGame:
    return GenericGame({"solve": {
        "rom": "roms/x.nes",
        "progress": {"lo": 0x0070},
        "y": 0x0084,
        "level_key": [],
        "lives": 0x002A,
        "boss_typed": dict(_BT),
    }})


def _ram(h0: int, t0: int = _TRACKED, h1: int = 5,
         t1: int = _UNTRACKED) -> dict:
    return {_TYPE0: t0, _HP0: h0, _TYPE1: t1, _HP1: h1}


# ---------------------------------------------------------------------------
# bank / re-arm mechanics
# ---------------------------------------------------------------------------

def test_first_sight_banks_nothing_and_a_drop_banks_prev_minus_cur() -> None:
    g = _game()
    g.note_damage_worker(0)
    # First observation: no previous reading — re-arm only, pay nothing.
    assert g.score_bonus(_ram(12)) == 0
    # A drop banks prev - cur damage units, scaled x2000.
    assert g.score_bonus(_ram(9)) == 3 * 2000


def test_a_rise_banks_nothing_but_re_arms_the_slot() -> None:
    g = _game()
    g.note_damage_worker(0)
    g.score_bonus(_ram(12))
    assert g.score_bonus(_ram(9)) == 3 * 2000       # banked 3
    # A rise pays nothing — and re-arms the slot at the HIGHER value.
    assert g.score_bonus(_ram(11)) == 3 * 2000
    # ...so the next drop counts from the re-armed reading, not the
    # sticky floor of the previous fight.
    assert g.score_bonus(_ram(8)) == 6 * 2000


def test_oscillation_pays_only_the_drops() -> None:
    """Oscillating hp over-counts by design ("regress is not negative
    progress, it is no progress") — but only DOWNSWINGS pay: down, up,
    down banks 2 + 0 + 2, never the rise."""
    g = _game()
    g.note_damage_worker(0)
    total = None
    for hp in (12, 10, 12, 10):
        total = g.score_bonus(_ram(hp))
    assert total == 4 * 2000


def test_untracked_gap_retains_last_hp_so_reentry_below_banks() -> None:
    """The type byte leaving the tracked set must NOT reset the slot:
    the last tracked hp is retained, so a re-entry that starts lower
    still counts the whole drop across the untracked gap."""
    g = _game()
    g.note_damage_worker(0)
    g.score_bonus(_ram(12))                 # re-arm at 12
    # Type byte churns out of the tracked set while the hp byte moves.
    assert g.score_bonus(_ram(4, t0=_UNTRACKED)) == 0
    # Re-entry at 4: the drop is measured against the retained 12.
    assert g.score_bonus(_ram(4)) == 8 * 2000


# ---------------------------------------------------------------------------
# per-worker buckets
# ---------------------------------------------------------------------------

def test_credit_is_per_worker() -> None:
    """One shared adapter, lockstep workers: each scorer banks into (and
    re-arms from) its OWN bucket — worker 1's first sight of an
    already-damaged boss banks nothing, and worker 0's credit is
    untouched by worker 1's observations."""
    g = _game()
    g.note_damage_worker(0)
    g.score_bonus(_ram(12))
    assert g.score_bonus(_ram(10)) == 2 * 2000      # worker 0 banked 2
    g.note_damage_worker(1)
    # Worker 1's first sight banks nothing, even at the same hp worker 0
    # had already dropped from.
    assert g.score_bonus(_ram(10)) == 0
    assert g.score_bonus(_ram(6)) == 4 * 2000       # worker 1 banked 4
    g.note_damage_worker(0)
    assert g.score_bonus(_ram(10)) == 2 * 2000      # worker 0 still 2


# ---------------------------------------------------------------------------
# per-attempt lifecycle reset
# ---------------------------------------------------------------------------

def test_reset_damage_credit_zeroes_one_worker_only() -> None:
    g = _game()
    g.note_damage_worker(0)
    g.score_bonus(_ram(12))
    g.score_bonus(_ram(10))
    g.note_damage_worker(1)
    g.score_bonus(_ram(12))
    g.score_bonus(_ram(8))
    g.reset_damage_credit(0)
    assert 0 not in g._dmg_dealt and 0 not in g._dmg_seen
    assert g._dmg_dealt.get(1) == 4 and 1 in g._dmg_seen


def _cell():
    return SimpleNamespace(
        key=(0, 0, 0, (), 0, ()), state=b"s", best_score=1.0, best_steps=1)


def _assign_fixture(cell, game) -> SimpleNamespace:
    """Duck-typed Solver carrying the REAL `_assign` (MethodType), the
    same shell tests/test_room_router.py uses. `_stasis_rejects` is
    read unguarded by _assign, so the fixture carries it explicitly;
    `game` is the attribute the C8 reset hook is getattr-guarded on."""
    f = SimpleNamespace(
        archive=SimpleNamespace(cells={cell.key: cell}),
        traces={cell.key: ("root", b"", 0, (), 1, cell.key[3], 0)},
        pool=SimpleNamespace(load_worker_state=lambda *a: None),
        args=SimpleNamespace(burst=64, root_state="unused"),
        rng=np.random.default_rng(0), weights=np.array([1.0]),
        _ortho_ids=set(), gate_mode="off", _gate_inject=[],
        frontier_throttle=0, _stasis_rejects={},
        game=game)
    f.select = lambda: cell
    f._assign = MethodType(Solver._assign, f)
    return f


def test_assign_clears_the_burst_workers_credit() -> None:
    """`Solver._assign` calls `reset_damage_credit(wid)` right next to
    the load_worker_state boundary — the fresh burst banks from 0, and
    ONLY the assigned worker's bucket is cleared."""
    g = _game()
    g.note_damage_worker(3)
    g.score_bonus(_ram(12))
    g.score_bonus(_ram(10))                 # worker 3 banked 2
    g.note_damage_worker(4)
    g.score_bonus(_ram(12))
    g.score_bonus(_ram(8))                  # worker 4 banked 4

    f = _assign_fixture(_cell(), g)
    f._assign(3)

    assert 3 not in g._dmg_dealt and 3 not in g._dmg_seen
    assert g._dmg_dealt.get(4) == 4         # other workers untouched

    # ...and the fresh burst banks from 0 again.
    g.note_damage_worker(3)
    g.score_bonus(_ram(10))
    assert g.score_bonus(_ram(7)) == 3 * 2000
