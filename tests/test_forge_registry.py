"""src/forge/registry.py -- the arm library and index-only selector.

FORGE_SPEC_2026-09-01.md Section 2c. Each test is revert-verified against
a named corruption (in the test's own docstring).
"""
from __future__ import annotations

import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.forge.registry import (  # noqa: E402
    ARMS, Arm, GATE_RULE_INTERVAL, GATE_RULE_THRESHOLD, INTERVAL_GATE_METRICS,
    NO_GATE_METRIC, REFERENCE_KIND, RETIRED_GATE_METRICS, audit_violations,
    gate_metric, gate_rule, gate_threshold, grant_pool, is_auditable,
    retired_gate_metric_violations, round_robin_pick, select_arm,
    shared_channel_violations, _DEFAULT_PRIMARY_VALUE, _eligible,
)

#: A committed positive-control progress row is the only proof on disk of
#: what `progress_line` emits UNCONDITIONALLY. The control runs every
#: registered arm at its `off_value`, so every key it carries is one that
#: arrives whether an arm is armed or not. Block 5's is the newest of the
#: five granted blocks; all seven committed control receipts under
#: docs/receipts/forge/cv_hall carry the same 24-key set, and the block 5
#: pilot's 30 keys are these 24 plus six `ortho_*`/`pinned_secs` keys.
#: Real files under version control, not fixtures: the invariant is about
#: what the solver actually emits.
CONTROL_PROGRESS = (
    ROOT / "docs" / "receipts" / "forge" / "cv_hall"
    / "block5_ortho_20260907T181926" / "positive_control" / "progress.jsonl")
PILOT_PROGRESS = CONTROL_PROGRESS.parent.parent / "pilot_0" / "progress.jsonl"


def _first_row_keys(path: Path) -> set:
    """The key set of the first well-formed row of a progress.jsonl."""
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            return set(json.loads(line))
    raise AssertionError(f"no progress rows in {path}")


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
        "ortho": "AUDITABLE", "lock": "UNAUDITABLE",
        # gate_opener carries both halves since 2026-09-08:
        # armed_signal="gate_armed()", activity_counter="gate_admitted",
        # both emitted by progress_line under gate_mode != "off". Being
        # AUDITABLE is not the same as being pickable -- its status is
        # still K0-HALTED, which is what `grant_pool` reads.
        "gate_opener": "AUDITABLE",
        # baseline is exempt by kind. Neither half is present and
        # neither is required of a reference arm.
        "baseline": "AUDITABLE",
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
    tests/test_forge_gates.py runs over FORGE_REGISTRY.

    The inventory FORGE_SPEC Section 4 row (c) counts is the MECHANISM
    arms, and that is still three. `baseline` is a fourth entry of a
    different kind, counted separately here so that registering a
    reference arm can never quietly satisfy a row about mechanisms.
    """
    names = [a.name for a in ARMS]
    assert len(names) == len(set(names)) == 4
    assert [a.name for a in ARMS if a.kind == "arm"] == [
        "ortho", "lock", "gate_opener"]
    assert [a.name for a in ARMS if a.kind == REFERENCE_KIND] == ["baseline"]
    for a in ARMS:
        assert a.off_value == "off"
        assert isinstance(a.wall_classes, tuple)
        if a.kind == REFERENCE_KIND:
            # A reference arm addresses no wall class: it makes no
            # mechanism claim, and the empty tuple is what keeps
            # `_eligible` from ever offering it as a treatment.
            assert a.wall_classes == ()
        else:
            assert a.wall_classes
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


# ------------------------------------------------- the reference arm

def test_the_reference_arm_holds_every_arm_at_its_off_value():
    """`baseline`'s own inertness claim, and the test its
    `inertness_test` field names. The reference arm IS the off
    configuration: it names no flag, proposes its own `off_value` as its
    mode, and carries no knob for a block plan to append. That is what
    makes `_default_block_plan` (loop.py:287-288, which appends an arm's
    flag only when the proposed mode differs from `off_value`) emit a
    command with no arm flag on it at all.

    Revert-verify: give `baseline` a non-empty `flag` and one entry in
    `knobs` -- the flag and knobs assertions fail, and a reference block
    would go to the solver carrying an arm flag.
    """
    reference = [a for a in ARMS if a.kind == REFERENCE_KIND]
    assert [a.name for a in reference] == ["baseline"]
    baseline = reference[0]

    assert baseline.flag == ""
    assert baseline.off_value == "off"
    assert baseline.knobs == {}
    assert baseline.armed_signal is None
    assert baseline.activity_counter is None
    assert baseline.activity_kind is None
    assert baseline.history == ()
    assert baseline.inertness_test.endswith(
        "::test_the_reference_arm_holds_every_arm_at_its_off_value")

    # The mode a selection would propose for it is its own off_value,
    # which is the whole reason no flag can reach a command line.
    assert _DEFAULT_PRIMARY_VALUE["baseline"] == baseline.off_value


def test_is_auditable_exempts_a_reference_arm_by_kind_and_never_by_status():
    """The carve-out is on `kind`. A reference arm reads AUDITABLE with
    both halves absent; a MECHANISM arm with both halves absent still
    reads UNAUDITABLE whatever status it carries, including the
    reference arm's own status string.

    Revert-verify: change `is_auditable`'s carve-out to
    `arm.status == "FORGE-REFERENCE"` -- the impostor assertions fail,
    because any arm could then buy the exemption by editing one word.
    """
    baseline = [a for a in ARMS if a.kind == REFERENCE_KIND][0]
    assert baseline.armed_signal is None and baseline.activity_counter is None
    assert is_auditable(baseline) == "AUDITABLE"
    assert audit_violations(ARMS) == []

    # `lock` wearing the reference arm's status is still a mechanism
    # arm with no counter, and both checks still say so.
    impostor = dataclasses.replace(ARMS[1], status=baseline.status)
    assert impostor.name == "lock" and impostor.kind == "arm"
    assert is_auditable(impostor) == "UNAUDITABLE"
    assert audit_violations((impostor,)) == ["lock"]

    # And the exemption does not depend on which half is present: a
    # reference arm that somehow carried a counter is exempt for the
    # same reason, by kind.
    with_counter = dataclasses.replace(baseline, activity_counter="cells")
    assert is_auditable(with_counter) == "AUDITABLE"
    assert audit_violations((with_counter,)) == []


def test_select_arm_never_returns_the_reference_arm():
    """`select_arm` picks the one mechanism a cycle will trial. The
    reference arm is not a mechanism and has to be unreachable from it
    on every wall class the registry knows, at every certainty. A grant
    reaches it only through `grant_pool`.

    Revert-verify: give `baseline` a non-empty `wall_classes` -- it
    becomes eligible, and on SCRIPTED_RELEASE (where the only other
    registered arm, `lock`, is UNAUDITABLE and therefore halted) the
    selector returns it, so `design_proposals` would be handed an arm
    with no knob space.
    """
    classes = sorted({c for a in ARMS for c in a.wall_classes})
    assert classes == ["KEY_BLIND", "OBSERVABLE_DEFECT", "SCRIPTED_RELEASE"]
    for cls in classes:
        assert all(ARMS[i].kind != REFERENCE_KIND
                   for i in _eligible(cls, ARMS)), cls
        for certainty in ("confirmed_by_receipt", "candidate", "not_probed"):
            bundle = _bundle("any_wall", [(cls, certainty)])
            picked = ARMS[select_arm(bundle, ARMS)["index"]]
            assert picked.kind != REFERENCE_KIND, (cls, certainty)


# ------------------------------------------- the shared-channel invariant

def test_every_registered_gate_metric_is_a_shared_channel_key():
    """The registry invariant this grant adds, asserted against a file
    already on disk rather than a hand-written key list: every
    registered arm's `gate_fn` metric must be a key `progress_line`
    emits unconditionally, and the proof that a key is unconditional is
    that a matched control -- every arm at its `off_value` -- emitted
    it.

    A metric only the pilot side can emit leaves the control
    structurally unable to score on it: `loop.forge_gate` returns
    reason="CONTROL_METRIC_ABSENT" and the cycle is VOID however the
    pilot read. That is F-3, and it closes here for every future arm at
    once rather than for `ortho` alone.

    Revert-verify: put `ortho_cols_improved>=8` back on the ortho arm.
    The corruption block at the end of this test is that exact edit and
    it must name "ortho"; `shared_channel_violations(keys, ARMS) == []`
    above fails at the same time.
    """
    rows = [json.loads(line) for line
            in CONTROL_PROGRESS.read_text().splitlines() if line.strip()]
    assert rows, f"no control rows in {CONTROL_PROGRESS}"
    keys = set(rows[0])
    assert all(set(r) == keys for r in rows), (
        "a control's key set must be stable across its own rows, or "
        "'emitted unconditionally' means nothing")
    assert len(keys) == 24
    assert "cells" in keys

    assert shared_channel_violations(keys, ARMS) == []

    # The registered metric IS the grant's statistic, and the threshold
    # IS delta_min in cells (1.0 * sigma_prior, sd(S) = 179.1446 over
    # the five committed pilot receipts, quoted at 179.1).
    assert gate_metric(ARMS[0]) == "cells"          # ortho
    assert gate_threshold(ARMS[0], 8) == 179.1
    assert gate_metric(ARMS[3]) == "cells"          # baseline
    assert gate_threshold(ARMS[3], 1) == 179.1
    # `lock` registers no gate at all, so it claims no metric and the
    # invariant has nothing to check on it.
    assert gate_metric(ARMS[1]) is None

    # The retired metric is the witness. progress_line emits it only
    # under ortho_mode != "off" (go_explore_solve.py:9040-9050), so it
    # is absent from every committed control row.
    assert "ortho_cols_improved" not in keys
    retired = dataclasses.replace(ARMS[0], gate_fn="ortho_cols_improved>=8")
    assert shared_channel_violations(keys, (retired,)) == ["ortho"]
    assert shared_channel_violations(keys, (retired,) + ARMS[1:]) == ["ortho"]


# ------------------------------------------------ the round-robin pool

def test_grant_pool_is_the_reference_arm_plus_the_live_arms_for_that_class():
    """What a grant samples round robin: the reference arm always, then
    every non-halted arm registered for the wall's class, in
    registration order. Today cv_hall's KEY_BLIND pool is k = 2 --
    `baseline` against `ortho` -- because `gate_opener` is still
    K0-HALTED, which is exactly the fallback the grant design names.
    Lifting that halt is the one edit that takes the pool to k = 3.

    Revert-verify: drop the `_HALTED_STATUSES` filter from `grant_pool`
    -- the first assertion fails, because `gate_opener` would join the
    pool while still halted.
    """
    def names(arms, idxs):
        return [arms[i].name for i in idxs]

    assert names(ARMS, grant_pool("KEY_BLIND", ARMS)) == ["baseline", "ortho"]
    assert ARMS[2].name == "gate_opener" and ARMS[2].status == "K0-HALTED"

    lifted = (ARMS[0], ARMS[1],
              dataclasses.replace(ARMS[2], status="FORGE-PENDING-VALIDATION"),
              ARMS[3])
    assert names(lifted, grant_pool("KEY_BLIND", lifted)) == [
        "baseline", "ortho", "gate_opener"]

    # `lock` is registered for SCRIPTED_RELEASE/OBSERVABLE_DEFECT only
    # and is UNAUDITABLE, so it is in no pool; the reference arm is in
    # every pool without claiming any class.
    assert "lock" not in names(ARMS, grant_pool("KEY_BLIND", ARMS))
    assert names(ARMS, grant_pool("SCRIPTED_RELEASE", ARMS)) == ["baseline"]
    assert names(ARMS, grant_pool("OBSERVABLE_DEFECT", ARMS)) == ["baseline"]
    assert names(ARMS, grant_pool("NO_SUCH_CLASS", ARMS)) == ["baseline"]


def test_round_robin_pick_gives_every_arm_in_the_pool_the_same_block_count():
    """The grant's own arithmetic, in code: 21 blocks over a 3-arm pool
    is 7 blocks an arm, and the rotation is deterministic, so a receipt
    reader can say which arm block n was without re-deriving it.

    Revert-verify: make `round_robin_pick` return `pool[0]` -- the
    Counter assertion fails with all 21 blocks on one arm.
    """
    pool = [3, 0, 2]                       # baseline, ortho, gate_opener
    picks = [round_robin_pick(pool, n) for n in range(21)]
    assert dict(Counter(picks)) == {3: 7, 0: 7, 2: 7}
    assert picks[:4] == [3, 0, 2, 3]

    # k = 2 does not divide 21, and the helper does not pretend
    # otherwise: choosing n = k * m is the grant's decision, not this
    # function's.
    assert dict(Counter(round_robin_pick([3, 0], n) for n in range(21))) == {
        3: 11, 0: 10}
    assert dict(Counter(round_robin_pick([3, 0], n) for n in range(20))) == {
        3: 10, 0: 10}

    try:
        round_robin_pick(pool, -1)
    except ValueError:
        pass
    else:
        raise AssertionError("round_robin_pick accepted a negative block")
    try:
        round_robin_pick([], 0)
    except ValueError:
        pass
    else:
        raise AssertionError("round_robin_pick accepted an empty pool")


# ----------------------------------- the retired metric and the rule

def test_no_arm_gates_on_a_metric_the_matched_control_cannot_emit():
    """The shared-channel invariant (F-3), read from both progress files
    of one committed block rather than from an opinion about what
    ``progress_line`` prints. Stage 2 scores an arm against a reading
    taken with the arm off, so a gate metric only the pilot's
    configuration emits makes the comparison undefined: the control's
    reading is not a smaller number, it is no number at all.

    On block 5 of the first cv_hall grant the control emitted 24 keys
    and the pilot 30, and all six of the difference are the arm-specific
    ``ortho_*``/``pinned_secs`` keys -- ``ortho_cols_improved`` among
    them, which is why it could never have been settled against a
    control at any threshold.

    Revert-verify: re-register ``gate_fn="ortho_cols_improved>=8"`` on
    ARMS[0] (the value it carried until 2026-09-08) -- the first
    ``shared_channel_violations`` assertion fails, naming ``ortho``.
    Corrupting ``shared_channel_violations`` to return ``[]``
    unconditionally fails the fixture assertion below instead.
    """
    channel = _first_row_keys(CONTROL_PROGRESS)
    pilot_keys = _first_row_keys(PILOT_PROGRESS)
    assert len(channel) == 24 and len(pilot_keys) == 30
    assert channel < pilot_keys
    assert pilot_keys - channel == {
        "ortho_best_yband", "ortho_cols_improved", "ortho_deep_yband",
        "ortho_pool", "ortho_selections", "pinned_secs"}

    assert shared_channel_violations(channel, ARMS) == []

    # Anti-vacuity, both ways. The retired metric IS a violation, so
    # the check can fail; a metric the control emits is not, so it does
    # not simply refuse every gate_fn.
    off_channel = dataclasses.replace(ARMS[0],
                                       gate_fn="ortho_cols_improved>=8")
    assert shared_channel_violations(channel, (off_channel,)) == ["ortho"]
    on_channel = dataclasses.replace(ARMS[0], gate_fn="cells>=1")
    assert shared_channel_violations(channel, (on_channel,)) == []

    # The proposal-side fallback for a gateless arm is, by design, not a
    # channel key: that is what makes forge_gate read VOID rather than a
    # verdict on an arm that registered no metric. The registry itself
    # reports no metric for such an arm rather than the fallback name.
    assert NO_GATE_METRIC not in channel
    assert ARMS[1].name == "lock" and gate_metric(ARMS[1]) is None


def test_a_retired_gate_metric_cannot_come_back_at_a_lower_threshold():
    """``ortho_cols_improved`` is retired, not recalibrated. Five
    same-configuration granted blocks put its terminal value at one
    column (53, 54, 53, 53, 54) over armed windows running from 23 to
    482 seconds (CLAIMS.md:1122), and it gained a column while
    ``ortho_selections``, the arm's own activity counter, was frozen for
    278 and 458 seconds (CLAIMS.md:1099, :1110). A metric that moves
    while the arm is still cannot distinguish the arm working from the
    solver working at any threshold, so lowering the number is not a
    repair -- it is the repair the retirement refuses.

    The check reads the metric name and never the number beside it,
    which is the whole point: ``ortho_cols_improved>=2`` is caught. What
    replaced the metric on ``ortho`` is the grant's own statistic on the
    shared channel, not a recalibration of the retired counter.

    Revert-verify: register ``gate_fn="ortho_cols_improved>=2"`` on
    ARMS[0] -- the first assertion fails, naming
    ``ortho:ortho_cols_improved``. Corrupting
    ``retired_gate_metric_violations`` to compare the whole ``gate_fn``
    string against ``RETIRED_GATE_METRICS`` instead of the metric name
    fails the recalibrated-threshold assertion below.
    """
    assert retired_gate_metric_violations(ARMS) == []
    assert "ortho_cols_improved" in RETIRED_GATE_METRICS
    assert ARMS[0].name == "ortho" and ARMS[0].gate_fn == "cells>=179.1"
    assert gate_metric(ARMS[0]) == "cells"

    recalibrated = dataclasses.replace(ARMS[0],
                                        gate_fn="ortho_cols_improved>=2")
    assert retired_gate_metric_violations((recalibrated,)) == [
        "ortho:ortho_cols_improved"]

    # A metric that was never retired is not caught, so the check is not
    # a blanket refusal of every gate_fn, and an arm with no gate_fn has
    # no metric to retire.
    other = dataclasses.replace(ARMS[0], gate_fn="cells>=1")
    assert retired_gate_metric_violations((other,)) == []
    assert gate_metric(other) == "cells"
    assert retired_gate_metric_violations((ARMS[1],)) == []


def test_the_stage2_rule_is_read_off_the_registered_metric():
    """Which rule a ``gate_fn`` is read under is a registry fact, keyed
    on the metric: ``cells`` is the key the grant's per-block statistic
    S is the time average of, so ``cells>=179.1`` registers the interval
    rule with 179.1 as ``delta_min`` (spec Clause F), and every arm the
    second cv_hall grant samples carries exactly that string. Any other
    metric is the threshold rule, and an arm with no ``gate_fn`` has no
    rule at all.

    Revert-verify: make ``gate_rule`` return ``GATE_RULE_THRESHOLD`` for
    every metric -- the three interval assertions fail here, and
    ``tests/test_forge_loop.py::test_a_registered_pool_arm_reaches_the_
    interval_rule_through_its_own_proposal`` fails with it, because the
    proposal built from ``ortho`` then carries a 179.1 threshold and the
    gate reads an end-of-block delta the grant never registered.
    """
    assert INTERVAL_GATE_METRICS == frozenset({"cells"})
    assert "cells" in _first_row_keys(CONTROL_PROGRESS)

    by_name = {a.name: a for a in ARMS}
    for name in ("baseline", "ortho", "gate_opener"):
        assert by_name[name].gate_fn == "cells>=179.1", name
        assert gate_rule(by_name[name]) == GATE_RULE_INTERVAL, name
        assert gate_threshold(by_name[name], 0) == 179.1, name
    assert gate_rule(by_name["lock"]) is None

    old_ortho = dataclasses.replace(ARMS[0], gate_fn="ortho_cols_improved>=8")
    assert gate_rule(old_ortho) == GATE_RULE_THRESHOLD
    on_channel_threshold = dataclasses.replace(ARMS[0], gate_fn="c_local>=3")
    assert gate_rule(on_channel_threshold) == GATE_RULE_THRESHOLD


# ------------------------------------------------- the arm's own history

GRANT_2_ANCHOR = "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08"
GRANT_2_VERDICT = (ROOT / "docs" / "receipts" / "forge" / "cv_hall_g2"
                   / "GRANT_VERDICT_2026-09-08.md")
GRANT_2_ANALYSIS = GRANT_2_VERDICT.parent / "verdict_analysis" / "analysis.json"


def test_ortho_history_names_the_grant_2_verdict_and_its_receipt():
    """The registry is the library a Forge cycle consults, so the most
    recent real read on an arm has to be visible where the registry
    keeps that arm's history. The second cv_hall grant spent twenty
    blocks on `ortho` against the reference arm and read
    MECHANISM_INDETERMINATE on 2026-09-09; before this entry landed the
    arm's history stopped at the pre-Forge trial (CLAIMS.md:223-242).

    The gate is the artifact and not the entry's own words: the receipt
    the entry names exists, its title line carries the grant anchor and
    its verdict line the same verdict string, and the pooled sigma and
    block count the entry records match the analysis file that
    re-derived them beside the verdict.

    Revert-verify: drop the second history tuple element from `ortho` in
    src/forge/registry.py -- the first assertion fails.
    """
    ortho = {a.name: a for a in ARMS}["ortho"]
    g2 = [e for e in ortho.history if e.get("grant_entry") == GRANT_2_ANCHOR]
    assert len(g2) == 1, "ortho's history carries no grant 2 entry"
    entry = g2[0]
    assert entry["wall_id"] == "cv_hall"
    assert entry["knobs"] == {"mode": "up"}
    assert entry["verdict"] == "MECHANISM_INDETERMINATE"

    receipt = ROOT / entry["receipt"]
    assert receipt == GRANT_2_VERDICT and receipt.is_file()
    lines = receipt.read_text().splitlines()
    assert "FORGE-GRANT-cv_hall-2026-09-08" in lines[0]
    assert "read 2026-09-09" in lines[0] and entry["read"] == "2026-09-09"
    assert "**MECHANISM_INDETERMINATE." in lines[2]
    assert "| **verdict** | **MECHANISM_INDETERMINATE** |" in lines

    pool = json.loads(GRANT_2_ANALYSIS.read_text())["pool"]
    assert entry["n_blocks"] == pool["n_blocks"] == 20
    assert entry["df"] == pool["df"] == 18
    assert entry["sigma_pool"] == round(pool["sigma"], 4) == 109.2691

    # The grant's anchor is a real heading in the ledger, not a string
    # the registry chose.
    heading = "#### " + GRANT_2_ANCHOR.split("#", 1)[1] + "\n"
    assert heading in (ROOT / "CLAIMS.md").read_text()

    # The pre-Forge trial still stands ahead of it. Neither entry blocks
    # the seed arm: each is the bare mode with no knob point, and only a
    # trial of the same knob point makes another one redundant.
    assert ortho.history[0]["receipt"] == "CLAIMS.md:223-242"
    assert len(ortho.history) == 2
    bare = _bundle("cv_hall", [("KEY_BLIND", "confirmed_by_receipt")])
    assert select_arm(bare, ARMS)["redundant_with"] == []
