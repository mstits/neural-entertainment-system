"""AUTHORED STATICALLY 2026-12-18 — run before merge.

Pins the S1 boundary-row formula and the S2 zero-row sweep guard in
`scripts/mesen_parity.py`, both added by the 2026-12-17 audit.

S1 — the boundary-row index. Under `--materialize`,
`nes_core_ram_dump.materialize_tape` inserts `materialize` NOOP rows
after tape offset `materialize_at`, so a boundary step whose tape
offset (`step * frame_skip`) sits AT or AFTER the insertion point
indexes `materialize` rows further into the dump than the pre-S1
receipt did. The formula lived inline in `main()` (not a module-level
function), so this file mirrors it as `_boundary_row()` AND source-pins
the exact expression in the script (same convention as
tests/test_actor_learner_parity.py's source pins): if either drifts,
the pin test fails and the mirror must be re-read against the source
before it is updated blindly.

S2 — the sweep's zero-row exclusion. `score_alignment` returns
`rows=0` on an empty overlap; a `min()` over those could crown a
zero-row candidate as the "swept" winner. The fix filters to
`rows > 0` candidates and, when none overlapped, prints the exact
note to stderr and keeps the default phase. The fallback branch itself
runs inside `main()` after real Mesen runs, so it is NOT reachable as
a pure function — the branch is pinned by source text, and the
`rows=0` trigger condition is exercised through the importable
`score_alignment` directly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parent.parent
_MESEN = _REPO / "scripts" / "mesen_parity.py"


# ---------------------------------------------------------------------------
# S1 — the boundary-row formula (mirrored; source-pinned below)
# ---------------------------------------------------------------------------

def _boundary_row(step: int, frame_skip: int, materialize: int,
                  materialize_at: int) -> int:
    """Mirror of scripts/mesen_parity.py's boundary-row expression.

    ours row index: root row is 0, so frame f lands in row f+1 — the
    boundary row is the one after stepping frame `step*frame_skip - 1`,
    which sits at tape offset `step*frame_skip`. Under `--materialize`,
    that tape offset is post-insertion — shifted by `materialize` rows
    in the dump — iff `step*frame_skip >= materialize_at`.
    """
    return step * frame_skip + (
        materialize if step * frame_skip >= materialize_at else 0)


@pytest.mark.parametrize("step,expected", [
    (0, 0),    # root-adjacent boundary, well below the insertion point
    (1, 4),    # 1*4 = 4  < 10 -> no offset
    (2, 8),    # 2*4 = 8  < 10 -> no offset
    (3, 15),   # 3*4 = 12 >= 10 -> +3 materialize rows
    (4, 19),   # 4*4 = 16 >= 10 -> +3
])
def test_s1_boundary_row_below_and_above_materialize_at(
        step: int, expected: int) -> None:
    assert _boundary_row(step, frame_skip=4, materialize=3,
                         materialize_at=10) == expected


def test_s1_boundary_row_exact_materialize_at_gets_the_offset() -> None:
    """`step*frame_skip == materialize_at` is POST-insertion (the tape
    offset names the position the NOOP rows were inserted after), so it
    takes the offset — the `>=` is load-bearing, not `>`."""
    assert _boundary_row(step=5, frame_skip=2, materialize=4,
                         materialize_at=10) == 14


def test_s1_boundary_row_last_pre_insertion_step_has_no_offset() -> None:
    """One step-frame below the insertion point: still pre-insertion."""
    assert _boundary_row(step=1, frame_skip=9, materialize=7,
                         materialize_at=9) == 9


def test_s1_zero_materialize_matches_no_materialize_shape() -> None:
    """With `--materialize 0` every boundary row is the bare tape offset,
    whatever `materialize_at` says."""
    for step in range(6):
        assert _boundary_row(step, frame_skip=4, materialize=0,
                             materialize_at=2) == step * 4


def test_s1_formula_is_still_the_one_in_the_script() -> None:
    """Source pin: the mirrored `_boundary_row` above is only honest while
    scripts/mesen_parity.py still computes the row this way. If this
    fails, the script's formula changed — re-read it and update the
    mirror deliberately, not silently."""
    src = _MESEN.read_text()
    assert "row = step * args.frame_skip + (" in src
    assert (
        "args.materialize if step * args.frame_skip >= args.materialize_at"
        in src
    )


# ---------------------------------------------------------------------------
# S2 — the zero-row sweep exclusion
# ---------------------------------------------------------------------------

def _load_mesen_module():
    """Import scripts.mesen_parity, skipping cleanly when nes_core is
    not built (the module imports it transitively via
    scripts.tracing.nes_core_ram_dump at import time)."""
    pytest.importorskip("nes_core")
    import scripts.mesen_parity as mp
    return mp


def test_score_alignment_returns_zero_rows_on_empty_overlap() -> None:
    """The S2 trigger condition: disjoint row windows overlap in zero
    rows, and score_alignment must SAY so (rows=0) rather than fabricate
    a score — a min() over such candidates is what the S2 guard filters
    out."""
    mp = _load_mesen_module()
    ours = np.zeros((4, mp.RAM_BYTES), dtype=np.uint8)
    theirs = np.zeros((4, mp.RAM_BYTES), dtype=np.uint8)
    # offset +4: theirs window [4:8) vs ours [0:4) — no comparable rows.
    s = mp.score_alignment(ours, theirs, offset=4, n=100)
    assert s["rows"] == 0
    assert s["exact_rows"] == 0


def test_score_alignment_scores_a_real_overlap() -> None:
    """Control for the zero-row case above: an aligned pair of identical
    dumps scores rows>0 with median 0."""
    mp = _load_mesen_module()
    ours = np.zeros((4, mp.RAM_BYTES), dtype=np.uint8)
    theirs = np.zeros((4, mp.RAM_BYTES), dtype=np.uint8)
    s = mp.score_alignment(ours, theirs, offset=0, n=100)
    assert s["rows"] == 4
    assert s["exact_rows"] == 4
    assert s["median"] == 0


def test_s2_zero_row_filter_and_stderr_note_are_still_in_the_script() -> None:
    """Source pin for the fallback branch itself: it runs inside main()
    after real Mesen runs, so it cannot be driven as a pure function —
    pin its shape instead. The exact stderr note is what an operator
    greps a run log for when a sweep came back hollow."""
    src = _MESEN.read_text()
    assert 'scored = [s for s in sweep if s["rows"] > 0]' in src, (
        "the S2 zero-row exclusion changed shape in mesen_parity.py")
    assert "[mesen_parity] sweep measured zero overlapping rows " in src
    assert 'file=sys.stderr' in src
    assert '"default"' in src  # hollow sweep falls back to phase_source="default"
