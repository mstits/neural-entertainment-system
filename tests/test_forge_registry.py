"""src/forge/registry.py -- the arm library and index-only selector.

FORGE_SPEC_2026-09-01.md Section 2c. Each test is revert-verified against
a named corruption (in the test's own docstring).
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.forge.registry import (  # noqa: E402
    ARMS, Arm, audit_violations, is_auditable, select_arm, _eligible,
)


def _bundle(wall_id: str, classes: list[tuple[str, str]],
            arms_tried: list | None = None,
            cell_rate_rows: list | None = None) -> dict:
    return {
        "wall_id": wall_id,
        "mechanism_class": [{"class": c, "certainty": cert} for c, cert in classes],
        "arms_tried": arms_tried or [],
        "cell_rate_history": {"data": cell_rate_rows or []},
    }


# ------------------------------------------------------------------ audit

def test_every_registered_arm_has_activity_counter_or_is_unarmable():
    """Every entry in ARMS is either auditable (armed_signal +
    activity_counter both set) or its own status admits it is not
    (UNAUDITABLE / K0-HALTED) -- never a status that reads as live with
    no counter behind it to audit.

    Revert-verify: register an arm with activity_counter=None and
    status="ARMED" -- audit_violations must name it by name.
    """
    assert audit_violations(ARMS) == []
    assert {a.name: is_auditable(a) for a in ARMS} == {
        "ortho": "AUDITABLE", "lock": "UNAUDITABLE", "gate_opener": "UNAUDITABLE",
    }

    broken_lock = dataclasses.replace(ARMS[1], activity_counter=None, status="ARMED")
    corrupted = (ARMS[0], broken_lock, ARMS[2])
    assert audit_violations(corrupted) == ["lock"]
    # A real counter clears the same corrupted status -- the check
    # reads the counter, not the name "ARMED" as a magic string.
    fixed = dataclasses.replace(broken_lock, activity_counter="lock_selections")
    assert audit_violations((ARMS[0], fixed, ARMS[2])) == []


def test_is_auditable_requires_armed_signal_not_only_a_counter():
    """`is_auditable` reads AUDITABLE only when both `armed_signal` and
    `activity_counter` are set. Against the shipped ARMS this has no
    witness -- ortho carries both, lock and gate_opener carry neither
    (lock's `armed_signal` is set but its `activity_counter` is None,
    which alone already fails the check) -- so a regression that drops
    the `armed_signal` half of the conjunct (`have_both =
    bool(arm.activity_counter)`) leaves every ARMS verdict unchanged.
    This fixture supplies the missing case: a counter with no
    armed_signal.

    Revert-verify: change `is_auditable` to `bool(arm.activity_counter)`
    alone -- this fails (reads AUDITABLE, not UNAUDITABLE).
    """
    counter_no_signal = dataclasses.replace(
        ARMS[0], armed_signal=None, activity_counter="ortho_selections")
    assert is_auditable(counter_no_signal) == "UNAUDITABLE"

    signal_no_counter = dataclasses.replace(
        ARMS[0], armed_signal="ortho_armed()", activity_counter=None)
    assert is_auditable(signal_no_counter) == "UNAUDITABLE"


# --------------------------------------------------------------- select

def test_select_returns_index_in_range_only():
    """select_arm never returns an arm's name -- only an int index into
    the arms tuple it was given, which the caller resolves.

    Revert-verify: change select_arm's returned "index" to
    `arms[index].name` and this fails on the isinstance(int) check.
    """
    bundle = _bundle("cv_hall", [("KEY_BLIND", "confirmed_by_receipt")])
    result = select_arm(bundle, ARMS)
    assert isinstance(result["index"], int) and not isinstance(result["index"], bool)
    assert 0 <= result["index"] < len(ARMS)
    assert ARMS[result["index"]].name == "ortho"


def test_select_marks_tried_arm_redundant():
    """A bundle whose arms_tried already carries the same knob-space
    point the selector would propose -> redundant_with:["ortho"]. A
    different wall's selection over the same registry (no matching
    history for THAT wall) reads redundant_with:[].

    Updated 2026-12-17 (F11): `_knob_matches` used to say same-mode =
    same trial regardless of secondary knobs, while proposal.py's
    refuter said a coarse mode-only history entry is NOT evidence any
    particular pin-secs point was tried -- two definitions of one LE
    rule 14 judgment. `_knob_matches` now defers to the refuter's
    knob-space distance, so a COARSE entry (`{"mode": "up"}` alone, the
    shape the seeded CLAIMS.md:223-242 record has) no longer marks an
    ortho selection redundant -- the selector's proposed knobs carry
    registered secondary values the coarse entry never recorded. A
    redundant match now requires the entry to cover the same point:
    either the full knob vector, or an arm with no numeric knobs at
    all.

    Revert-verify: make select_arm ignore bundle["arms_tried"] and
    arm.history entirely (always return redundant_with=[]) -- the first
    assertion below fails.
    """
    full_ortho_knobs = dict(ARMS[0].knobs, mode="up")
    tried = [{"arm": "ortho", "knobs": full_ortho_knobs, "verdict": "FIRED",
              "outcome": "MECHANISM_VALIDATED/PREMISE_STALE",
              "receipt": "CLAIMS.md:223-242"}]
    bundle = _bundle("cv_hall", [("KEY_BLIND", "confirmed_by_receipt")], arms_tried=tried)
    result = select_arm(bundle, ARMS)
    assert ARMS[result["index"]].name == "ortho"
    assert result["redundant_with"] == ["ortho"]

    # The coarse mode-only record (the seeded trial's real shape) does
    # NOT cover the selector's full registered knob vector: same mode,
    # but nothing was recorded about pin-secs/bias/band, so it is not
    # evidence this exact point was tried (F11, 2026-12-17).
    coarse = [{"arm": "ortho", "knobs": {"mode": "up"},
               "verdict": "FIRED",
               "outcome": "MECHANISM_VALIDATED/PREMISE_STALE",
               "receipt": "CLAIMS.md:223-242"}]
    coarse_bundle = _bundle("cv_hall", [("KEY_BLIND", "confirmed_by_receipt")],
                            arms_tried=coarse)
    assert select_arm(coarse_bundle, ARMS)["redundant_with"] == []

    # The coarse entry still bites for an arm with NO numeric knobs --
    # `gate_opener`, whose only knob-space axis is the mode itself:
    # there the coarse record IS the whole point. (The registry entry
    # is K0-HALTED and a live peer would be preferred, so the selection
    # runs against a live stand-in with the same knob shape.)
    gate_tried = [{"arm": "gate_opener", "knobs": {"mode": "enumerate"}}]
    gate_bundle = _bundle("cv_hall", [("KEY_BLIND", "confirmed_by_receipt")],
                          arms_tried=gate_tried)
    live_gate = dataclasses.replace(
        ARMS[2], status="FORGE-PENDING-VALIDATION")
    reordered = (live_gate, ARMS[0], ARMS[1])  # gate_opener first: it is picked
    gate_result = select_arm(gate_bundle, reordered)
    assert reordered[gate_result["index"]].name == "gate_opener"
    assert gate_result["redundant_with"] == ["gate_opener"]

    # A wall with no matching trial history is never marked redundant:
    # no arms_tried in the bundle, and the registry's own per-arm
    # history is wall-scoped, so another wall's selection reads [].
    other = _bundle("some_other_wall", [("KEY_BLIND", "confirmed_by_receipt")])
    assert select_arm(other, ARMS)["redundant_with"] == []


def test_select_on_key_blind_never_picks_spatial_only_arm():
    """`lock` is registered for SCRIPTED_RELEASE/OBSERVABLE_DEFECT only
    -- positional/survival objective, no interaction-discovery angle on
    a KEY_BLIND wall -- so it must never be eligible for a KEY_BLIND
    selection, and select_arm must never return its index for one.

    Revert-verify: make _eligible ignore `cls` and return every arm
    index regardless of class (dropping the class filter) -- the set
    equality below fails, since `lock`'s index would then appear.
    """
    assert set(_eligible("KEY_BLIND", ARMS)) == {0, 2}  # ortho, gate_opener
    assert ARMS[1].name == "lock"
    assert 1 not in _eligible("KEY_BLIND", ARMS)

    bundle = _bundle("cv_hall", [("KEY_BLIND", "confirmed_by_receipt")])
    result = select_arm(bundle, ARMS)
    assert ARMS[result["index"]].name != "lock"


# -------------------------------------------------------- extra coverage

def test_select_picks_the_confirmed_class_over_a_merely_candidate_one():
    """contra's real bundle carries two classes at once (SD finding 13):
    SCRIPTED_RELEASE at "candidate", OBSERVABLE_DEFECT at
    "confirmed_by_receipt". Both route to `lock` in this registry, but
    the certainty ranking must still prefer the confirmed reading's
    class_match reason code over the candidate one's.

    Revert-verify: sort ranked classes by bundle order instead of
    certainty (drop _CERTAINTY_RANK) -- with the classes listed
    candidate-first in a bundle, the first reason_code would then read
    "class_match:SCRIPTED_RELEASE:candidate" instead.
    """
    bundle = _bundle("contra_wall", [
        ("SCRIPTED_RELEASE", "candidate"),
        ("OBSERVABLE_DEFECT", "confirmed_by_receipt"),
    ])
    result = select_arm(bundle, ARMS)
    assert ARMS[result["index"]].name == "lock"
    assert result["reason_codes"][0] == "class_match:OBSERVABLE_DEFECT:confirmed_by_receipt"


def test_select_never_picks_the_k0_halted_arm_over_a_live_peer():
    """`gate_opener` shares wall_classes=("KEY_BLIND",) with `ortho` but
    is K0-HALTED -- parked, not pickable tonight (PA open question 1,
    option B). A KEY_BLIND selection must prefer the live arm.

    Revert-verify: drop the live/halted tiebreak (always take
    `eligible[0]` in registration order) -- harmless here only because
    ortho is already index 0; reorder ARMS so gate_opener precedes
    ortho and this fails without the tiebreak.
    """
    bundle = _bundle("cv_hall", [("KEY_BLIND", "confirmed_by_receipt")])
    reordered = (ARMS[2], ARMS[0], ARMS[1])  # gate_opener, ortho, lock
    result = select_arm(bundle, reordered)
    assert reordered[result["index"]].name == "ortho"


def test_knob_pin_secs_derived_only_from_bundle_cell_rate_history():
    """The `*-pin-secs` knob override comes only from the bundle's own
    cell_rate_history span -- never invented when that data is absent
    (contra's real bundle has none: not_probed).

    Revert-verify: hardcode a pin-secs override regardless of whether
    cell_rate_history has rows -- the second assertion (no override
    key change when rows are empty) fails.
    """
    with_rows = _bundle("cv_hall", [("KEY_BLIND", "confirmed_by_receipt")],
                         cell_rate_rows=[{"elapsed_s": 60, "cells": 1},
                                         {"elapsed_s": 3601, "cells": 2}])
    result = select_arm(with_rows, ARMS)
    assert result["knobs"]["--ortho-pin-secs"] == 3541.0

    no_rows = _bundle("cv_hall", [("KEY_BLIND", "confirmed_by_receipt")])
    result2 = select_arm(no_rows, ARMS)
    assert result2["knobs"]["--ortho-pin-secs"] == ARMS[0].knobs["--ortho-pin-secs"]


def test_arms_registry_has_no_duplicate_names_and_valid_off_values():
    """Self-check on ARMS's own shape, the same discipline
    tests/test_forge_gates.py runs over FORGE_REGISTRY."""
    names = [a.name for a in ARMS]
    assert len(names) == len(set(names)) == 3
    for a in ARMS:
        assert a.off_value == "off"
        assert isinstance(a.wall_classes, tuple) and a.wall_classes
        assert isinstance(a.history, tuple)


def test_every_registered_arm_has_a_primary_value():
    """The `mode` axis is what `_knob_matches` keys redundancy on and
    what `design_proposals` refuses to manufacture; an arm without a
    registered primary value leaves `select_arm` emitting knobs with no
    `mode` in them (redundancy silently never matching) and the
    designer raising. The audit names the gap.

    Corrupt: drop "gate_opener" from `_DEFAULT_PRIMARY_VALUE` -- this
    fails on both asserts.
    """
    from src.forge.registry import missing_primary_value
    assert missing_primary_value(ARMS) == []
    assert audit_violations(ARMS) == []

    # A REGISTERED arm missing its table entry is the gap the audit
    # names -- "absent from the tuple" is a different condition and
    # names nothing. (The audit checks table membership per arm, not
    # tuple coverage; a two-arm registry is not a violation.)
    stranger = dataclasses.replace(ARMS[0], name="stranger_arm")
    assert missing_primary_value((stranger,)) == ["stranger_arm"]
    assert audit_violations((stranger,)) == ["stranger_arm"]

    # An arm absent from the tuple is invisible to the audit by
    # construction, which is the audit's own scope, not a gap in it.
    assert missing_primary_value((ARMS[0], ARMS[1])) == []
    assert audit_violations((ARMS[0], ARMS[1])) == []


def test_trailing_segment_span_reads_the_last_segment_only():
    """`progress.jsonl` is append-mode (solver :9382) and a resumed run
    restarts `elapsed_s` from ~0 while the file keeps the previous
    segment's rows: first-to-last across a resume boundary reads hours
    for a window that is minutes, and the pin-secs knob derived from it
    would be set from clock time no run spent. The span is the trailing
    CONTIGUOUS segment's, with the truncation named.

    Corrupt: revert select_arm to the naive `rows[-1] - rows[0]` span --
    the second assertion here then reads 3540.0 and the knob is set
    from a window no run actually lived.
    """
    from src.forge.registry import trailing_segment_span

    # Monotone series: unchanged, and nothing truncated.
    span, truncated = trailing_segment_span(
        [{"elapsed_s": 60}, {"elapsed_s": 3601}])
    assert (span, truncated) == (3541.0, False)

    # A resume boundary inside the window: the trailing segment's span.
    rows = ([{"elapsed_s": 60 + s} for s in range(0, 3600, 60)]
            + [{"elapsed_s": 5}, {"elapsed_s": 65}, {"elapsed_s": 125}])
    span, truncated = trailing_segment_span(rows)
    assert (span, truncated) == (120.0, True)

    # The boundary reason code surfaces in the selection.
    bundle = _bundle("cv_hall", [("KEY_BLIND", "confirmed_by_receipt")],
                     cell_rate_rows=rows)
    result = select_arm(bundle, ARMS)
    assert result["knobs"]["--ortho-pin-secs"] == 120.0
    assert "cell_rate_span_is_trailing_segment" in result["reason_codes"]

    # Degenerate inputs stay honest: no stamps, no span, no knob.
    span, truncated = trailing_segment_span(
        [{"elapsed_s": None}, {"cells": 3}])
    assert span is None and truncated is False
    assert trailing_segment_span([{"elapsed_s": 5}]) == (None, False)

    # A HOLE (null/missing elapsed_s) mid-window is a boundary the
    # contiguous run cannot be proven across -- it truncates the span
    # instead of crashing the comparison the old scan would have
    # raised (int < None).
    span, truncated = trailing_segment_span(
        [{"elapsed_s": 60}, {"elapsed_s": None}, {"elapsed_s": 120}])
    assert (span, truncated) == (0.0, True)
    span, truncated = trailing_segment_span(
        [{"elapsed_s": 60}, {"elapsed_s": 120}, None, {"elapsed_s": 180}])
    assert (span, truncated) == (0.0, True)
    # The last row itself unstamped is the pre-existing honest None.
    assert trailing_segment_span(
        [{"elapsed_s": 60}, {"elapsed_s": None}]) == (None, False)
