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
    bundle = _receipt_shaped_bundle([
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
    the defect."""
    arm_index, arm = _arm("ortho")
    bundle = _receipt_shaped_bundle([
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
