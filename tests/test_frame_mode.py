"""Tests for src/utils/frame_mode.py, the one place the env frame mode's
name, values and default are stated.

Every test names the corruption it catches in its docstring, and that
corruption is one the test's own assertions tell apart from the correct
behaviour. Nothing here touches nes_core: the subject is the reading
and writing of a string field, and the fixtures are dicts and the
committed receipts under docs/receipts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils import frame_mode as fm  # noqa: E402
from src.utils.frame_mode import (  # noqa: E402
    ANCHOR_FLAG, DEFAULT, FIELD, FIXED_29781, HW_ANCHOR, MODES,
    FrameModeError, frame_mode_for, recorded_frame_mode,
    sidecar_frame_mode_conflict,
)

#: The four flags the Castlevania cv_chain_hw2 lineage ran under. None
#: of them moves the frame length.
CV_FLAGS = ["reset_alignment", "mmio_read_timing", "dmc_stall_timing",
            "nmi_poll_timing"]


# --------------------------------------------------------------------
# The statement itself.
# --------------------------------------------------------------------

def test_the_field_its_two_values_and_the_default_are_stated_once():
    """Catches a renamed value or a moved default. Every writer imports
    these names; a change here is a change to what the 129 committed
    receipts at 52a4e23 mean, so the spelling and the default are pinned
    to the charter's text (reports/.../frame-mode/CHARTER.md section 2)."""
    assert FIELD == "frame_mode"
    assert MODES == ("fixed_29781", "hw_anchor")
    assert FIXED_29781 == "fixed_29781" and HW_ANCHOR == "hw_anchor"
    assert DEFAULT == FIXED_29781, "absence means the fixed step"
    assert ANCHOR_FLAG == "frame_anchor"
    assert fm.CYCLES_PER_FIXED_STEP == 29781


# --------------------------------------------------------------------
# frame_mode_for: the flag list decides, and only the anchor flag.
# --------------------------------------------------------------------

@pytest.mark.parametrize("flags,want", [
    ([], FIXED_29781),
    (None, FIXED_29781),
    (CV_FLAGS, FIXED_29781),
    (["frame_anchor"], HW_ANCHOR),
    (["set_hw_frame_anchor"], HW_ANCHOR),
    (["reset_alignment", "frame_anchor"], HW_ANCHOR),
    (("frame_anchor",), HW_ANCHOR),
    ("none", FIXED_29781),
    ("reset_alignment,frame_anchor", HW_ANCHOR),
    ("frame_anchor", HW_ANCHOR),
])
def test_frame_mode_for_is_decided_by_the_anchor_flag_alone(flags, want):
    """Catches a derivation keyed on the wrong thing: one that reads any
    non-empty list as anchored fails on CV_FLAGS, one that hard-codes
    either value fails on half the rows, one that misses the method
    spelling fails on `set_hw_frame_anchor`, one that only matches a
    lone anchor flag fails on the mixed list, and one that iterates a
    CLI string character by character (a solver receipt's
    solver_args.hw_flags is that string) fails on the last two rows."""
    assert frame_mode_for(flags) == want


# --------------------------------------------------------------------
# recorded_frame_mode: what a written record claims.
# --------------------------------------------------------------------

@pytest.mark.parametrize("record", [
    None, {}, {"hw_flags": []},
    {"hw_flags": ["mmio_read_timing"], "frame_skip": 4, "nes_core": {}},
    {"hw_flags": CV_FLAGS},
    {"tape_sha256": "ab", "frames_compared": 10, "parity_held": True},
])
def test_recorded_frame_mode_reads_absence_as_fixed_29781(record):
    """Catches a reader that refuses or misreads the committed records
    written before the field existed (129 tracked at 52a4e23, 131 at
    a63f1f0): each of these shapes is one of them, and each must read
    as fixed_29781 without raising."""
    assert recorded_frame_mode(record) == FIXED_29781


def test_recorded_frame_mode_returns_the_value_it_finds():
    """Catches a reader that ignores the field and derives from the
    flags alone (which would be right by accident on these records but
    could never return hw_anchor for a record with no hw_flags key)."""
    assert recorded_frame_mode({"frame_mode": "hw_anchor"}) == HW_ANCHOR
    assert recorded_frame_mode({"frame_mode": "fixed_29781"}) == FIXED_29781
    assert recorded_frame_mode({"frame_mode": "hw_anchor",
                                "hw_flags": ["frame_anchor"]}) == HW_ANCHOR


def test_recorded_frame_mode_refuses_an_unlabelled_anchored_record():
    """Catches the silent misread the decision document warns about: an
    anchored record written before the field (hw_flags names
    frame_anchor, no frame_mode) read as the fixed step. It must raise,
    and the message must name both the flag and the missing field."""
    with pytest.raises(FrameModeError) as e:
        recorded_frame_mode({"hw_flags": ["frame_anchor"], "frame_skip": 1},
                            label="parity_receipt.json")
    msg = str(e.value)
    assert "frame_anchor" in msg and "frame_mode" in msg
    assert "parity_receipt.json" in msg


def test_recorded_frame_mode_refuses_a_value_outside_the_two():
    """Catches a third spelling slipping in ("anchored", "fixed", a
    boolean): the reader must raise and quote the value, not coerce it
    to either mode."""
    for bad in ("anchored", "fixed", True, 29781):
        with pytest.raises(FrameModeError) as e:
            recorded_frame_mode({"frame_mode": bad}, label="rec")
        assert repr(bad) in str(e.value)


def test_recorded_frame_mode_refuses_a_record_that_contradicts_itself():
    """Catches a hand-edited or mis-written record whose field and
    flags disagree. Trusting the field would let "fixed_29781" cover an
    anchored replay; trusting the flags would let "hw_anchor" cover a
    fixed one. Both shapes must raise."""
    with pytest.raises(FrameModeError) as e1:
        recorded_frame_mode({"frame_mode": "fixed_29781",
                             "hw_flags": ["frame_anchor"]})
    with pytest.raises(FrameModeError) as e2:
        recorded_frame_mode({"frame_mode": "hw_anchor", "hw_flags": []})
    assert "contradicts" in str(e1.value) and "contradicts" in str(e2.value)


# --------------------------------------------------------------------
# sidecar_frame_mode_conflict: the check the state sidecar wiring calls.
# --------------------------------------------------------------------

def test_sidecar_conflict_is_none_when_the_modes_agree():
    """Catches a check that fires on every pre-field sidecar (they have
    no field and must agree with a fixed run) or on every anchored pair
    (a labelled anchored sidecar under an anchored run agrees)."""
    assert sidecar_frame_mode_conflict({"hw_flags": []}, []) is None
    assert sidecar_frame_mode_conflict({"hw_flags": CV_FLAGS}, CV_FLAGS) is None
    assert sidecar_frame_mode_conflict(
        {"hw_flags": ["frame_anchor"], "frame_mode": "hw_anchor"},
        ["frame_anchor"]) is None
    assert sidecar_frame_mode_conflict(None, []) is None


def test_sidecar_conflict_names_both_modes_when_they_differ():
    """Catches a message that says "mismatch" without saying which two
    frame lengths are in play: a fixed sidecar under an anchored run,
    and an anchored sidecar under a fixed run, must each name both
    modes and the sidecar's label."""
    fixed_under_anchor = sidecar_frame_mode_conflict(
        {"hw_flags": [], "frame_skip": 4}, ["frame_anchor"], label="e.state")
    anchor_under_fixed = sidecar_frame_mode_conflict(
        {"hw_flags": ["frame_anchor"], "frame_mode": "hw_anchor"}, [],
        label="a.state")
    for reason in (fixed_under_anchor, anchor_under_fixed):
        assert reason is not None
        assert "fixed_29781" in reason and "hw_anchor" in reason
    assert "e.state" in fixed_under_anchor and "a.state" in anchor_under_fixed


def test_sidecar_conflict_reports_an_unreadable_sidecar_instead_of_passing_it():
    """Catches the unlabelled anchored sidecar passing a fixed run: with
    no field and hw_flags naming frame_anchor, the check must return
    the reader's reason (not None) whatever the run's flags are."""
    rec = {"hw_flags": ["frame_anchor"], "frame_skip": 4}
    for run_flags in ([], ["frame_anchor"]):
        reason = sidecar_frame_mode_conflict(rec, run_flags, label="u.state")
        assert reason is not None and "no frame_mode" in reason


# --------------------------------------------------------------------
# The committed tree: the definition's premise, and the immutability of
# every receipt already banked.
# --------------------------------------------------------------------

#: Records the charter names as bound to the fixed step and untouched.
COMMITTED_FIXED = (
    "docs/receipts/parity/smb_full_2026-09-03/parity_receipt.json",
    "docs/receipts/full_run/receipts.json",
    "docs/receipts/zelda_l1/run6/cell1/archive.stats.json",
    "docs/receipts/zelda_l1/run6/cell1/roots.json",
    "docs/receipts/games/bubble_bobble_round69_win_meta.json",
)


def _machine_blocks(doc):
    """Every dict in `doc` that describes a machine: one carrying a
    list-typed `hw_flags` or a `frame_mode` at its top level.
    hw_provenance blocks and the entries of roots.json are reached by
    descending. A solver receipt's `solver_args.hw_flags` is the CLI
    STRING and is not a machine block: the machine is the sibling
    `hw_provenance`, which is where the field lives."""
    if isinstance(doc, dict):
        if isinstance(doc.get("hw_flags"), list) or FIELD in doc:
            yield doc
        for v in doc.values():
            yield from _machine_blocks(v)
    elif isinstance(doc, list):
        for v in doc:
            yield from _machine_blocks(v)


def test_the_committed_receipts_the_charter_names_read_as_fixed_and_carry_no_field():
    """Catches an edit to a banked receipt. Absence of the field on
    these five is what makes them fixed_29781 by definition; a
    backfilled field, however true, would be a rewrite of history.
    None of the document or its machine blocks may carry the
    field, and every block, the document included, must read as
    fixed_29781."""
    for rel in COMMITTED_FIXED:
        doc = json.loads((REPO / rel).read_text())
        # The document itself is a record too: receipts.json describes
        # its machine at the top level and carries no hw_flags key at
        # all (the 2026-07-27 shape), so it has no inner block to find.
        blocks = [doc] + [b for b in _machine_blocks(doc) if b is not doc]
        for b in blocks:
            assert FIELD not in b, f"{rel}: carries {FIELD}, it was edited"
            assert recorded_frame_mode(b, label=rel) == FIXED_29781


def test_no_receipt_under_docs_receipts_is_unlabelled_anchored():
    """Catches the premise of the default breaking: the definition
    "absent means fixed_29781" is only honest while no committed record
    names frame_anchor without the field. Every machine block in every
    JSON under docs/receipts must be readable by `recorded_frame_mode`
    (an anchored record written by a landed writer carries the field
    and reads fine; an anchored record without it raises here). Also
    asserts the walk saw a real corpus, so an empty directory cannot
    pass it."""
    seen = 0
    unreadable = []
    for p in sorted((REPO / "docs" / "receipts").rglob("*.json")):
        try:
            doc = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        for b in _machine_blocks(doc):
            seen += 1
            try:
                recorded_frame_mode(b, label=str(p.relative_to(REPO)))
            except FrameModeError as e:
                unreadable.append(str(e))
    # 63 blocks in 62 files at a63f1f0, 61 in 60 at 52a4e23 (the run 6
    # cell5 receipts landed between). The rest of the 131 tracked
    # `"hw_flags": []` records sit under runs/, which is not walked: it
    # is mostly untracked and large.
    assert seen >= 50, f"only {seen} machine blocks seen under docs/receipts"
    assert unreadable == [], "\n".join(unreadable)
