"""Designer tests for src/forge/proposal.py's ``design_proposals``.

Covers the one field a ledger entry quotes verbatim from a proposal,
``wall_class_addressed`` (rendered at src/forge/proposal.py:422 and
re-stated in ``why_tried_arms_dont_fit``): it has to name the wall class
that actually made the arm eligible in ``registry.select_arm``, because
that is the claim a reader checks the selection against.

The bundle fixture here is the shape a receipt-shaped wall produces:
``bundle._classify_receipt_shaped`` appends SCRIPTED_RELEASE at
certainty ``candidate`` before OBSERVABLE_DEFECT at
``confirmed_by_receipt``, so the bundle's own first entry is the
*less* certain of the two while ``select_arm`` ranks by certainty. A
one-class bundle (cv_hall's) cannot tell the two orderings apart.
"""
from __future__ import annotations

import copy
import dataclasses

from src.forge.proposal import (
    design_proposals, null_candidate, reference_proposal, refute_proposal,
    repair_proposal,
)
from src.forge.registry import ARMS, NO_GATE_METRIC, REFERENCE_KIND, select_arm

BUDGET = {"max_secs": 1200, "max_steps": 2_000_000, "seed": 1,
          "control": "same seed, flag off"}

#: The measured contra_wall bundle's ``mechanism_class``, in the order
#: src/forge/bundle.py:301-317 emits it: the candidate class first, the
#: receipt-confirmed one second.
CONTRA_CLASSES = [
    {"class": "SCRIPTED_RELEASE", "certainty": "candidate",
     "receipt": "runs/contra_wall/A8/A8_result.json"},
    {"class": "OBSERVABLE_DEFECT", "certainty": "confirmed_by_receipt",
     "receipt": "runs/contra_wall/A6/A6_RECEIPT.json"},
]


def _receipt_shaped_bundle(classes=None) -> dict:
    """A receipt-shaped bundle: no progress member, so no frontier
    shape and no cell_rate_history (src/forge/bundle.py:195-259)."""
    return {
        "wall_id": "contra_wall",
        "frontier_shape": {"certainty": "not_probed", "data": None},
        "cell_rate_history": {"certainty": "not_probed", "data": []},
        "ram_observables": "not_probed",
        "arms_tried": [],
        "mechanism_class": list(CONTRA_CLASSES if classes is None else classes),
        "missing": [],
    }


def _measured_bundle(classes=None) -> dict:
    """A bundle with MEASURED ground: a confirmed frontier shape and a
    cell_rate_history whose trailing contiguous span is 360 s. Needed
    since F12 (2026-12-17): a bundle whose frontier_shape is not_probed
    no longer gets the novel knob ladder designed -- only the base arm
    with a ``design_degraded`` reason -- so every test that pins the
    ladder's shape needs ground that was actually measured."""
    return {
        "wall_id": "cv_hall",
        "frontier_shape": {"certainty": "confirmed_by_receipt",
                            "data": {"axis_cardinality": [1, 2, 3]}},
        "cell_rate_history": {"certainty": "confirmed_by_receipt",
                               "data": [{"elapsed_s": 0, "cells": 1},
                                         {"elapsed_s": 360, "cells": 2}]},
        "ram_observables": "not_probed",
        "arms_tried": [],
        "mechanism_class": list(CONTRA_CLASSES if classes is None else classes),
        "missing": [],
    }


def _arm(name: str):
    for i, a in enumerate(ARMS):
        if a.name == name:
            return i, a
    raise AssertionError(f"no registered arm named {name!r}")


def _selected_class(selection: dict) -> str:
    """The class from select_arm's own ``class_match:<cls>:<certainty>``
    reason code -- the selector's stated grounds, not a re-derivation."""
    for code in selection.get("reason_codes", []):
        if code.startswith("class_match:"):
            return code.split(":")[1]
    raise AssertionError(f"no class_match reason code in {selection!r}")


def test_the_proposal_names_the_class_that_made_the_arm_eligible():
    """C4. On a two-class receipt-shaped bundle the selector picks the
    arm on OBSERVABLE_DEFECT (confirmed_by_receipt) while the bundle
    lists SCRIPTED_RELEASE (candidate) first. Taking ``classes[0]``
    stamps the class the selection did not use into the field the
    ledger entry quotes."""
    bundle = _receipt_shaped_bundle()
    selection = select_arm(bundle)
    arm_index = selection["index"]
    arm = ARMS[arm_index]
    assert arm.name == "lock", "fixture assumes the lock arm is selected"

    picked = _selected_class(selection)
    assert picked == "OBSERVABLE_DEFECT"
    assert bundle["mechanism_class"][0]["class"] == "SCRIPTED_RELEASE", (
        "fixture must keep the bundle's first entry different from the "
        "selector's, or it cannot see the defect")

    proposals = design_proposals(bundle, arm, arm_index, "contra_wall",
                                 k=3, budget=BUDGET)
    assert proposals
    for p in proposals:
        assert p["wall_class_addressed"] == picked
        assert p["wall_class_addressed"] in arm.wall_classes
        assert picked in p["why_tried_arms_dont_fit"]
        assert "SCRIPTED_RELEASE" not in p["why_tried_arms_dont_fit"]


def test_a_class_the_arm_does_not_address_is_never_named():
    """The certainty ordering alone is not enough: the top-ranked class
    still has to be one this arm registers for, or the proposal claims
    to address a class the registry says the arm never covers."""
    arm_index, arm = _arm("lock")
    bundle = _receipt_shaped_bundle([
        {"class": "KEY_BLIND", "certainty": "confirmed_by_receipt"},
        {"class": "SCRIPTED_RELEASE", "certainty": "candidate"},
    ])
    assert "KEY_BLIND" not in arm.wall_classes

    proposals = design_proposals(bundle, arm, arm_index, "contra_wall",
                                 k=1, budget=BUDGET)
    assert proposals[0]["wall_class_addressed"] == "SCRIPTED_RELEASE"


def test_reference_proposal_is_scored_and_the_null_is_not():
    """The promotion, in one pair of assertions. `null_candidate` is the
    anti-vacuity fixture the spec requires and is marked `is_null`;
    `reference_proposal` is the comparator the grant scores and is not.
    Both hold their arm at its `off_value`, so neither puts an arm flag
    on a command line, and that identical shape is exactly why one
    object was doing both jobs before.

    Revert-verify: set `is_null=True` in `reference_proposal` -- a
    reference block would then be treated as the cycle's vacuity
    fixture and required to read VOID, which is the defect the split
    exists to remove.
    """
    _, baseline = _arm("baseline")
    _, ortho = _arm("ortho")
    assert baseline.kind == REFERENCE_KIND

    ref = reference_proposal(baseline, "cv_hall", BUDGET, arm_index=3)
    assert ref["is_null"] is False
    assert ref["arm_index"] == 3
    assert ref["knobs"] == {"mode": baseline.off_value}
    assert ref["wall_class_addressed"] == "reference"
    # `cells>=179.1` registers the interval rule: the metric is the key
    # S is built from and the number is the grant's delta_min, so the
    # frozen stage 2 says `rule: "interval"` and carries no threshold.
    assert ref["gate"]["stage2"]["metric"] == "cells"
    assert ref["gate"]["stage2"]["rule"] == "interval"
    assert ref["gate"]["stage2"]["delta_min"] == 179.1
    assert "threshold" not in ref["gate"]["stage2"]
    assert ref["gate"]["stage2"]["vs"] == "arm_means_across_blocks"

    null = null_candidate(ortho, "cv_hall", BUDGET)
    assert null["is_null"] is True
    assert null["knobs"] == {"mode": ortho.off_value}
    # The null candidate's own stage 2 metric now rides the shared
    # channel too, because it is read off the arm's registered gate_fn.
    # Before the retirement it was `ortho_cols_improved`, a key the
    # control cannot emit, so the control's reading was structurally
    # absent (loop.forge_gate's CONTROL_METRIC_ABSENT).
    assert null["gate"]["stage2"]["metric"] == "cells"
    assert null["gate"]["stage2"]["rule"] == "interval"
    assert null["gate"]["stage2"]["delta_min"] == 179.1
    assert "threshold" not in null["gate"]["stage2"]

    # Neither is rejected by the four fixed refuter checks: a real
    # positive floor, no address literal, no pin-secs knob at all.
    for prop in (ref, null):
        assert refute_proposal(prop, budget=BUDGET)["rejected"] is False

    # An arm with no registered gate_fn carries the proposal-side
    # fallback name under the threshold rule. The fallback is not a key
    # any progress row emits, so the gate reads VOID on it rather than a
    # verdict, and the refuter still admits it: the floor is real.
    _, lock = _arm("lock")
    assert lock.gate_fn is None
    gateless = null_candidate(lock, "contra_wall", BUDGET)
    assert gateless["gate"]["stage2"] == {
        "metric": NO_GATE_METRIC, "threshold": 1, "vs": "matched_control"}
    assert refute_proposal(gateless, budget=BUDGET)["rejected"] is False


def test_design_proposals_refuses_the_reference_arm():
    """A reference arm has no knob space to design over: `knobs` is
    empty and `flag` is the empty string, so the mode fallback in
    `design_proposals` would stamp `{"mode": "on"}` onto an arm whose
    off_value is "off", and `_default_block_plan` would put `["", "on"]`
    on a command line.

    Revert-verify: delete the guard -- `design_proposals` returns k
    proposals carrying `{"mode": "on"}` and nothing downstream notices.
    """
    arm_index, baseline = _arm("baseline")
    bundle = _receipt_shaped_bundle([
        {"class": "KEY_BLIND", "certainty": "confirmed_by_receipt"},
    ])
    try:
        design_proposals(bundle, baseline, arm_index, "cv_hall", k=3,
                         budget=BUDGET)
    except ValueError as exc:
        assert "reference" in str(exc)
        assert "baseline" in str(exc)
    else:
        raise AssertionError("design_proposals accepted the reference arm")


def test_a_designed_proposal_carries_the_rule_its_arm_registered():
    """One place builds a proposal's stage 2 (`_stage2_from_arm`) and it
    reads the rule off the registry, so the designed proposals for the
    real `ortho` entry register the interval rule with delta_min 179.1
    and no threshold key, and pass the refuter on that floor. An arm
    whose metric is outside `registry.INTERVAL_GATE_METRICS` keeps the
    threshold rule in its original shape. The refuter's vacuity check
    reads the registered rule's own floor: an interval proposal with
    delta_min 0 is rejected, and its repair lands on delta_min rather
    than on a threshold it does not carry.

    Revert-verify: make `_vacuity_violation` read `threshold`
    unconditionally -- every interval-rule proposal is rejected as
    vacuous on arrival and the first refuter assertion fails.
    """
    arm_index, ortho = _arm("ortho")
    bundle = _measured_bundle([
        {"class": "KEY_BLIND", "certainty": "confirmed_by_receipt"},
    ])
    proposals = design_proposals(bundle, ortho, arm_index, "cv_hall",
                                 k=3, budget=BUDGET)
    assert len(proposals) == 3
    for prop in proposals:
        assert prop["gate"]["stage2"] == {
            "metric": "cells", "rule": "interval", "delta_min": 179.1,
            "vs": "arm_means_across_blocks"}
        assert refute_proposal(prop, budget=BUDGET)["rejected"] is False
    # Each proposal owns its stage-2 dict, so repairing one cannot edit
    # the others behind their frozen hashes.
    assert proposals[0]["gate"]["stage2"] is not proposals[1]["gate"]["stage2"]

    # A metric outside the interval set keeps the threshold rule.
    threshold_arm = dataclasses.replace(ortho, gate_fn="c_local>=3")
    prop = design_proposals(bundle, threshold_arm, arm_index, "cv_hall",
                            k=1, budget=BUDGET)[0]
    assert prop["gate"]["stage2"] == {
        "metric": "c_local", "threshold": 3.0, "vs": "matched_control"}

    # Vacuity is judged on the registered rule's own floor.
    vacuous = copy.deepcopy(proposals[0])
    vacuous["gate"]["stage2"]["delta_min"] = 0
    verdict = refute_proposal(vacuous, budget=BUDGET)
    assert verdict["rejected"] is True
    assert any(r.startswith("vacuity") and "delta_min" in r
               for r in verdict["reasons"])
    repaired = repair_proposal(vacuous, verdict["reasons"])
    assert repaired["gate"]["stage2"]["delta_min"] == 1
    assert "threshold" not in repaired["gate"]["stage2"]
    assert refute_proposal(repaired, budget=BUDGET)["rejected"] is False


def test_a_single_class_bundle_is_unchanged():
    """cv_hall's shape: one class, and it is the ortho arm's own. The
    fix must not move this case, which is why cv_hall could not surface
    the defect. (Bundle updated for F12, 2026-12-17: the ladder is only
    designed on measured ground, so this pin now uses
    ``_measured_bundle`` -- on the old not_probed fixture the designer
    correctly refuses the ladder and returns one base proposal.)
    """
    arm_index, arm = _arm("ortho")
    bundle = _measured_bundle([
        {"class": "KEY_BLIND", "certainty": "confirmed_by_receipt"},
    ])
    proposals = design_proposals(bundle, arm, arm_index, "cv_hall",
                                 k=3, budget=BUDGET)
    assert [p["wall_class_addressed"] for p in proposals] == ["KEY_BLIND"] * 3


def test_no_class_at_all_still_falls_back_to_the_arms_own_first_class():
    """An empty ``mechanism_class`` keeps the pre-existing fallback:
    the arm's first registered class, then the UNKNOWN literal."""
    arm_index, arm = _arm("lock")
    bundle = _receipt_shaped_bundle([])
    proposals = design_proposals(bundle, arm, arm_index, "contra_wall",
                                 k=1, budget=BUDGET)
    assert proposals[0]["wall_class_addressed"] == arm.wall_classes[0]


def test_no_intersection_falls_back_to_the_highest_certainty_class():
    """When nothing the bundle names is in ``arm.wall_classes``, the
    proposal still names a class the bundle actually carries, and the
    most-trusted one rather than whichever happens to be listed first."""
    arm_index, arm = _arm("lock")
    bundle = _receipt_shaped_bundle([
        {"class": "SOMETHING_ELSE", "certainty": "not_probed"},
        {"class": "KEY_BLIND", "certainty": "confirmed_by_receipt"},
    ])
    proposals = design_proposals(bundle, arm, arm_index, "contra_wall",
                                 k=1, budget=BUDGET)
    assert proposals[0]["wall_class_addressed"] == "KEY_BLIND"


# ------------------- the primary value is the registry's, not a copy

def test_design_proposals_primary_value_is_the_registrys_table(monkeypatch):
    """``select_arm`` and ``design_proposals`` must read ONE primary-
    value table. The designer used to carry its own inline copy
    (`.get(arm.name, "on")`), which is how ``select_arm``'s knob output
    was dead on arrival: the selection could name one primary value
    while the proposals piloted another, and the copies drifted
    silently the day either changed.

    Corrupt: restore the inline dict in design_proposals -- the mutated
    table below changes what the selection names but not what the
    proposals pilot, and the assert fails.
    """
    import src.forge.registry as registry_mod
    monkeypatch.setitem(registry_mod._DEFAULT_PRIMARY_VALUE, "ortho", "down")

    arm_index, arm = _arm("ortho")
    bundle = _receipt_shaped_bundle([
        {"class": "KEY_BLIND", "certainty": "confirmed_by_receipt"},
    ])
    proposals = design_proposals(bundle, arm, arm_index, "cv_hall",
                                 k=1, budget=BUDGET)
    assert [p["knobs"]["mode"] for p in proposals] == ["down"]
    # select_arm reads the same table: one source, one answer.
    assert select_arm(bundle)["knobs"]["mode"] == "down"


def test_design_proposals_refuses_an_arm_with_no_registered_primary_value():
    """An arm outside the registry's primary-value table has no
    comparable mode axis -- `_knob_matches` keys redundancy on it. The
    old `.get(name, "on")` filled the gap by manufacturing a mode
    nothing backs (`lock`'s flag has no "on" value at all). Refusing,
    not fabricating: a registry gap is an audit finding
    (`registry.missing_primary_value`), not a proposal.
    """
    import pytest

    from src.forge.registry import Arm
    stranger = Arm(
        name="unregistered_arm", kind="arm", flag="--x", off_value="off",
        knobs={"--x-pin-secs": 60.0}, armed_signal="x_armed()",
        activity_counter="x_selections", activity_kind="cumulative",
        gate_fn="x_metric>=1", inertness_test="tests/test_x.py::test_x",
        forge_entry=None, status="FORGE-PENDING-VALIDATION",
        wall_classes=("UNKNOWN",), history=(),
    )
    bundle = _receipt_shaped_bundle()
    with pytest.raises(ValueError, match="no registered primary value"):
        design_proposals(bundle, stranger, 0, "contra_wall", k=1,
                         budget=BUDGET)


def test_a_one_point_knob_space_yields_one_proposal_not_k_copies():
    """The registry's `gate_opener` has knobs={} -- its only knob-space
    axis is `mode`. The old ladder emitted that one point k times: k
    identical proposals, each refuted clean in turn (redundancy only
    sees arms_tried, not this cycle's own pilots), each piloted, each
    failing identically -- the same trial run k times under the same
    name, which spec Section 3's "never silently retried" forbids a
    fortiori under the same one.

    Corrupt: drop the `seen_knobs` dedupe in design_proposals -- this
    reads 3 identical proposals and fails.
    """
    arm_index, arm = _arm("gate_opener")
    bundle = _receipt_shaped_bundle([
        {"class": "KEY_BLIND", "certainty": "confirmed_by_receipt"},
    ])
    proposals = design_proposals(bundle, arm, arm_index, "cv_hall",
                                 k=3, budget=BUDGET)
    assert len(proposals) == 1
    assert proposals[0]["knobs"] == {"mode": "enumerate"}
    assert "proposal 0" in proposals[0]["why_tried_arms_dont_fit"]

    # A knob the ladder CAN vary still yields k distinct points: the
    # dedupe collapses copies, never the ladder itself. (Bundle updated
    # for F12, 2026-12-17: the ladder needs measured ground -- see
    # _measured_bundle.)
    ortho_index, ortho = _arm("ortho")
    ortho_bundle = _measured_bundle([
        {"class": "KEY_BLIND", "certainty": "confirmed_by_receipt"},
    ])
    props = design_proposals(ortho_bundle, ortho, ortho_index, "cv_hall",
                             k=3, budget=BUDGET)
    assert len(props) == 3
    assert len({tuple(sorted(p["knobs"].items())) for p in props}) == 3


# ------------------- degraded design on unmeasured ground (F12) ------

def test_a_not_probed_frontier_gets_the_base_arm_only_with_a_loud_reason():
    """F12 (2026-12-17): a bundle whose ``frontier_shape`` is not_probed
    used to get the full novel knob ladder designed and piloted anyway,
    and an absent span silently fell back to the registered base_pin or
    a bare 60.0 -- proposals presented the fallback as if it had been
    derived from the wall. The designer now refuses the novel ladder on
    unmeasured ground: exactly ONE proposal at the arm's REGISTERED
    knobs, carrying ``design_degraded`` reasons that name what was
    never measured.

    Corrupt: restore the ``or 60.0`` span fallback or drop the degraded
    branch -- the ortho call below returns three span-derived ladder
    points and the length/design_degraded assertions fail.
    """
    arm_index, arm = _arm("ortho")
    bundle = _receipt_shaped_bundle([
        {"class": "KEY_BLIND", "certainty": "confirmed_by_receipt"},
    ])
    proposals = design_proposals(bundle, arm, arm_index, "cv_hall",
                                 k=3, budget=BUDGET)
    assert len(proposals) == 1
    degraded = proposals[0]["design_degraded"]
    assert any("frontier_shape" in r for r in degraded)
    assert any("span" in r for r in degraded)
    # The base proposal is the arm's REGISTERED values -- mode from the
    # registry table, pin-secs from the registry's own entry. No 60.0,
    # no ladder fraction, nothing invented.
    assert proposals[0]["knobs"] == dict(arm.knobs, mode="up")
    assert proposals[0]["knobs"]["--ortho-pin-secs"] == 120.0


def test_a_confirmed_frontier_without_a_span_is_also_degraded():
    """The frontier was measured but the cell-rate span was not: the
    ladder still derives from the span, so the design still refuses it
    -- naming the span, not the frontier, as the unmeasured ground."""
    arm_index, arm = _arm("ortho")
    bundle = _measured_bundle([
        {"class": "KEY_BLIND", "certainty": "confirmed_by_receipt"},
    ])
    bundle["cell_rate_history"] = {"certainty": "not_probed", "data": []}
    proposals = design_proposals(bundle, arm, arm_index, "cv_hall",
                                 k=3, budget=BUDGET)
    assert len(proposals) == 1
    degraded = proposals[0]["design_degraded"]
    assert any("span" in r for r in degraded)
    assert not any("frontier_shape" in r for r in degraded)


def test_measured_ground_designs_the_ladder_with_no_degraded_marker():
    """The other half of F12: on measured ground nothing is degraded --
    the full k-point ladder comes back, no ``design_degraded`` key is
    attached, and the pin values derive from the measured span (360 s:
    360, 180, 540 after the max_secs clamp), never the old 60.0
    fallback."""
    arm_index, arm = _arm("ortho")
    bundle = _measured_bundle([
        {"class": "KEY_BLIND", "certainty": "confirmed_by_receipt"},
    ])
    proposals = design_proposals(bundle, arm, arm_index, "cv_hall",
                                 k=3, budget=BUDGET)
    assert len(proposals) == 3
    assert all("design_degraded" not in p for p in proposals)
    pins = sorted(p["knobs"]["--ortho-pin-secs"] for p in proposals)
    assert pins == [180.0, 360.0, 540.0]
