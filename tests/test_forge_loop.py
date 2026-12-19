"""src/forge/loop.py and src/forge/proposal.py -- the propose, pilot,
gate, refute loop (FORGE_SPEC_2026-09-01.md Section 3).

Every pilot here is a stub ``block_runner``/``reading_fn`` pair, never a
real subprocess or a real progress.jsonl -- ``src/forge/block.py``'s own
test file already proves the real launch/watchdog mechanics; this file
proves the loop's ORCHESTRATION: what it does with whatever a block
returns, never re-proving the block runner itself. Each test's own
docstring names the corruption it is revert-verified against.
"""
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.forge import loop as loop_mod  # noqa: E402
from src.forge import proposal as proposal_mod  # noqa: E402
from src.forge.registry import Arm  # noqa: E402

FIXTURE_ARM = Arm(
    name="ortho", kind="arm", flag="--ortho", off_value="off",
    knobs={"--ortho-pin-secs": 120.0, "--ortho-bias": 0.30},
    armed_signal="ortho_armed()", activity_counter="ortho_selections",
    activity_kind="cumulative", gate_fn="ortho_cols_improved>=8",
    inertness_test=("tests/test_go_explore_solve.py::"
                     "test_the_ortho_arm_stays_inert_at_the_shipped_cli_defaults"),
    forge_entry="CLAIMS.md:199", status="FORGE-PENDING-VALIDATION",
    wall_classes=("KEY_BLIND",), history=(),
)

#: An arm with no secondary knob at all (mirrors the registry's own
#: `gate_opener` entry, knobs={}) -- design_proposals can only ever
#: produce one point in its knob space (`{"mode": "enumerate"}`), so a
#: prior trial at that same mode is a literal repeat with nothing for
#: `repair_proposal`'s redundancy repair (which only ever touches a
#: `*-pin-secs` flag) to move away from.
FIXTURE_ARM_NO_SECONDARY_KNOBS = Arm(
    name="gate_opener", kind="arm", flag="--gate-opener", off_value="off",
    knobs={}, armed_signal="gate_armed()", activity_counter="gate_armed_secs",
    activity_kind="cumulative", gate_fn="gate_admitted>=1",
    inertness_test=("tests/test_go_explore_solve.py::"
                     "test_gate_telemetry_is_absent_from_a_default_progress_line"),
    forge_entry=None, status="FORGE-PENDING-VALIDATION",
    wall_classes=("KEY_BLIND",), history=(),
)

#: Same shape, but the prior trial lives only in the registry's own
#: per-arm `history` (populated at seed time, independent of any given
#: bundle) -- never in a bundle's `arms_tried`.
FIXTURE_ARM_WITH_HISTORY = Arm(
    name="gate_opener", kind="arm", flag="--gate-opener", off_value="off",
    knobs={}, armed_signal="gate_armed()", activity_counter="gate_armed_secs",
    activity_kind="cumulative", gate_fn="gate_admitted>=1",
    inertness_test=("tests/test_go_explore_solve.py::"
                     "test_gate_telemetry_is_absent_from_a_default_progress_line"),
    forge_entry=None, status="FORGE-PENDING-VALIDATION",
    wall_classes=("KEY_BLIND",),
    history=({"wall_id": "cv_hall", "knobs": {"mode": "enumerate"},
              "verdict": "FIRED", "outcome": "MECHANISM_FAIL/PREMISE_STALE",
              "receipt": "CLAIMS.md:1-1"},),
)

BUNDLE = {
    "wall_id": "cv_hall",
    "mechanism_class": [{"class": "KEY_BLIND", "certainty": "confirmed_by_receipt",
                          "receipt": "docs/proposals/gate_opener_arm_2026-08-11.md:139-215"}],
    "cell_rate_history": {"certainty": "confirmed_by_receipt", "data": []},
    "arms_tried": [],
    "missing": [],
}

BUDGET = {"max_secs": 1200, "max_steps": 2_000_000, "seed": 1,
          "control": "same seed, flag off"}


#: The six-key ``positive_control`` an ordinary (uninjected) block
#: carries. Six keys, not three: the FORGE-FIX-2 addendum to the spec
#: and to both grants fixed that shape, and ``check_positive_control``
#: re-derives its verdict from four of them.
_NO_CONTROL = {"injected": False, "injected_done": False,
                "injected_sha": None, "root_sha_at_trip": None,
                "caught": False, "banked_from_reset": 0}

#: The fingerprint a working injection leaves behind and the watchdog
#: then reads at the trip. One constant used for both halves on purpose:
#: `positive_control_caught`'s third condition is that they are equal.
CONTROL_SHA = "beefbeefbeefbeef"


def _receipt(**overrides) -> dict:
    # attended/run_lock hours are here because of the Clause B addendum
    # (spec, 2026-09-03): a cycle whose leverage ratio is unmeasured or
    # under RATIO_FLOOR now reads VOID, so a fixture cycle that means to
    # reach any other verdict has to carry hours that stay over the
    # floor. 0.25 machine-hours per block against 0.05 attended is 15:1
    # at three blocks and 20:1 at four.
    base = {"stop": "budget", "aborted": False, "watchdog_trips": 0,
            "abort_reason": None, "banked": [], "ratio_ok": False,
            "attended_hours": 0.05, "run_lock_hours": 0.25,
            "fabricated_clears_unretracted": 0,
            "positive_control": dict(_NO_CONTROL)}
    base.update(overrides)
    return base


def _caught_control_receipt(**overrides) -> dict:
    """What a WORKING positive-control block returns: the runner's own
    injection wrote its bytes, the watchdog tripped on
    ``root_state_mismatch``, and the fingerprint read at the trip is the
    one the injection left. The cycle re-derives ``caught`` from exactly
    those four values, so a stub that only set ``caught: True`` would be
    refused -- which is the property
    ``test_cycle_voids_when_the_control_receipt_disagrees_with_its_own_fields``
    pins.
    """
    base = _receipt(stop="abort", aborted=True, watchdog_trips=1,
                     abort_reason="root_state_mismatch")
    base["positive_control"] = {
        "injected": True, "injected_done": True,
        "injected_sha": CONTROL_SHA, "root_sha_at_trip": CONTROL_SHA,
        "caught": True, "banked_from_reset": 0,
    }
    base.update(overrides)
    return base


def _is_control(plan: dict) -> bool:
    """Keyed on the plan's own ``inject_wrongful_reset``, never on the
    tag: a stub runner cannot catch an injection it was never asked to
    make. Hardcode that flag back to False in ``_default_block_plan``
    and every cycle in this file reddens on
    ``positive_control_not_caught``, which is the revert-verify for the
    control being wired at all rather than merely named."""
    return plan.get("inject_wrongful_reset") is True


def _counting_block_runner(receipt_fn=None, control_fn=None):
    calls = []

    def run(plan: dict) -> dict:
        calls.append(plan)
        if _is_control(plan):
            return control_fn(plan) if control_fn else _caught_control_receipt()
        return receipt_fn(plan) if receipt_fn else _receipt()

    run.calls = calls
    return run


# ---------------------------------------------------------------------
# forge_gate -- the deterministic three-stage split verdict
# ---------------------------------------------------------------------

def _gate_proposal(threshold=8, metric="ortho_cols_improved"):
    return {"gate": {"stage1": "activity_counter FIRED, n_obs>0",
                      "stage2": {"metric": metric, "threshold": threshold,
                                 "vs": "matched_control"},
                      "stage3": ["frontier>prior_best replay-verified"]}}


def test_gate_void_when_counter_inert():
    """Stage 1 must gate stage 2 shut: n_obs==0 (counter INERT) reads
    VOID even though the metric reading, taken alone, would clear the
    threshold. Corrupt: skip stage 1 and jump straight to the stage-2
    comparison -- reads MECHANISM_VALIDATED (delta 90 >= threshold 5)
    instead of VOID, failing this test.
    """
    proposal = _gate_proposal(threshold=5)
    pilot = {"n_obs": 0, "metric_value": 100, "stage3_true": False}
    control = {"n_obs": 5, "metric_value": 10, "stage3_true": False}
    gate = loop_mod.forge_gate(proposal, pilot, control)
    assert gate["stage1"] == "VOID"
    assert gate["stage2"] is None
    assert gate["verdict"] == "VOID"


def test_gate_validated_only_over_threshold():
    """The delta must clear the threshold with `>=`, at the exact
    boundary -- 8 >= 8 validates, 7 does not. Corrupt: `>=` to `>` ->
    the exact-threshold case (delta==8) now reads MECHANISM_FAIL
    instead of MECHANISM_VALIDATED, failing this test.
    """
    proposal = _gate_proposal(threshold=8)
    control = {"n_obs": 5, "metric_value": 10, "stage3_true": False}

    at_threshold = {"n_obs": 5, "metric_value": 18, "stage3_true": False}
    gate = loop_mod.forge_gate(proposal, at_threshold, control)
    assert gate["stage2"] == "MECHANISM_VALIDATED"
    assert gate["verdict"] == "MECHANISM_VALIDATED"

    below_threshold = {"n_obs": 5, "metric_value": 17, "stage3_true": False}
    gate = loop_mod.forge_gate(proposal, below_threshold, control)
    assert gate["stage2"] == "MECHANISM_FAIL"
    assert gate["verdict"] == "MECHANISM_FAIL"


def test_gate_reports_control_crossing_as_falsifier():
    """A stage-3 clause the matched control ALSO crosses is reported as
    a falsifier, never credited to the candidate as a pass -- `verdict`
    stays derived from stage 2 alone. Corrupt: credit the candidate
    (e.g. `if falsifier: verdict = MECHANISM_VALIDATED`) -- the FAIL-
    shaped stage-2 reading below would then read MECHANISM_VALIDATED,
    failing this test.
    """
    proposal = _gate_proposal(threshold=5)
    pilot = {"n_obs": 5, "metric_value": 10, "stage3_true": True}
    control = {"n_obs": 5, "metric_value": 10, "stage3_true": True}
    gate = loop_mod.forge_gate(proposal, pilot, control)
    assert gate["stage2"] == "MECHANISM_FAIL"
    assert gate["stage3"] == "PREMISE_CROSSED"
    assert gate["control_crossed"] is True
    assert gate["falsifier"] is True
    assert gate["verdict"] == "MECHANISM_FAIL"


def test_gate_refuses_validation_when_the_control_measured_nothing():
    """A matched control whose reading carries ``metric_present: False``
    measured no stage-2 metric at all -- which is not the same as
    measuring zero. The old gate read the absence as 0, the most
    favorable baseline there is, and validated on the pilot's raw
    metric alone. Corrupt: drop the ``metric_present is False`` branch
    in forge_gate -- the gate below reads MECHANISM_VALIDATED (delta
    18 - 0 >= 8) instead of MECHANISM_FAIL with
    MATCHED_CONTROL_UNMEASURED.
    """
    proposal = _gate_proposal(threshold=8)
    pilot = {"n_obs": 5, "metric_value": 18, "stage3_true": False}
    control = {"n_obs": 0, "metric_value": 0, "stage3_true": False,
               "metric_present": False}
    gate = loop_mod.forge_gate(proposal, pilot, control)
    assert gate["stage2"] == "MECHANISM_FAIL"
    assert gate["verdict"] == "MECHANISM_FAIL"
    assert gate["reason"] == "MATCHED_CONTROL_UNMEASURED"

    # An honest control zero still validates as before: the refusal is
    # keyed on the explicit "measured nothing" flag, never on the value.
    honest_zero = {"n_obs": 5, "metric_value": 0, "stage3_true": False,
                   "metric_present": True}
    gate = loop_mod.forge_gate(proposal, pilot, honest_zero)
    assert gate["stage2"] == "MECHANISM_VALIDATED"
    assert gate["reason"] is None

    # The refusal is symmetric: a pilot that measured nothing cannot
    # validate against an honest control either -- and with the
    # threshold defaulting to 0, the raw arithmetic would otherwise
    # read delta 0 >= 0 as MECHANISM_VALIDATED.
    unmeasured_pilot = {"n_obs": 5, "metric_value": 0, "stage3_true": False,
                        "metric_present": False}
    gate = loop_mod.forge_gate(proposal, unmeasured_pilot, honest_zero)
    assert gate["stage2"] == "MECHANISM_FAIL"
    assert gate["reason"] == "PILOT_METRIC_UNMEASURED"

    # Readings that omit the flag entirely keep the legacy behavior:
    # the gate cannot know what older callers never reported.
    legacy = {"n_obs": 5, "metric_value": 18, "stage3_true": False}
    gate = loop_mod.forge_gate(proposal, legacy, honest_zero)
    assert gate["verdict"] == "MECHANISM_VALIDATED"


def test_gate_reports_premise_unmeasured_not_stale():
    """``stage3_true=None`` means the extractor evaluated no premise
    clause; the gate must report PREMISE_UNMEASURED, not PREMISE_STALE
    -- STALE is a measured negative, and reporting it for a premise
    nothing was measured about is a constructed signal. Corrupt: revert
    to ``bool(pilot_reading.get("stage3_true"))`` -- a None reading
    then reports PREMISE_STALE and this fails.
    """
    proposal = _gate_proposal(threshold=8)
    pilot = {"n_obs": 5, "metric_value": 18, "stage3_true": None,
             "metric_present": True}
    control = {"n_obs": 5, "metric_value": 10, "stage3_true": None,
               "metric_present": True}
    gate = loop_mod.forge_gate(proposal, pilot, control)
    assert gate["stage3"] == "PREMISE_UNMEASURED"
    assert gate["control_crossed"] is None
    assert gate["falsifier"] is False
    assert gate["verdict"] == "MECHANISM_VALIDATED"  # stage 2 unaffected


def test_default_reading_fn_honesty(tmp_path):
    """The real-use extractor's two honesty contracts. Missing file or
    metric-less rows -> ``metric_present: False`` and
    ``stage3_true=None`` (never a fabricated 0/False); rows carrying the
    metric -> the last row's value, and stage 3 crosses iff ANY row's
    metric reaches the pre-registered threshold -- the one numeric
    clause the extractor can evaluate, with its basis named.

    Corrupt: revert _default_reading_fn to the last-row-only reversed
    tail with hardcoded ``stage3_true: False`` -- the crossing row below
    is reported as PREMISE_STALE-through-False and the metric-less file
    reports metric_present True with value 0.
    """
    arm = types.SimpleNamespace(activity_counter="n_steps")

    # No file at all: nothing measured, nothing claimed.
    reading = loop_mod._default_reading_fn({}, arm=arm,
                                           prop=_gate_proposal(threshold=8),
                                           out_dir=tmp_path / "absent")
    assert reading["metric_present"] is False
    assert reading["metric_value"] == 0
    assert reading["stage3_true"] is None
    assert "not evaluated" in reading["stage3_basis"]

    # Rows exist but never carry the metric: same honest absence.
    progress = tmp_path / "nometric"
    progress.mkdir()
    (progress / "progress.jsonl").write_text(
        json.dumps({"n_steps": 120}) + "\n")
    reading = loop_mod._default_reading_fn({}, arm=arm,
                                           prop=_gate_proposal(threshold=8),
                                           out_dir=progress)
    assert reading["metric_present"] is False
    assert reading["stage3_true"] is None

    # Metric present, crossing in an EARLIER row only: stage 3 crosses.
    progress = tmp_path / "crossed"
    progress.mkdir()
    (progress / "progress.jsonl").write_text(
        json.dumps({"elapsed_s": 10, "n_steps": 10,
                    "ortho_cols_improved": 9}) + "\n"
        + json.dumps({"elapsed_s": 20, "n_steps": 20,
                      "ortho_cols_improved": 2}) + "\n")
    reading = loop_mod._default_reading_fn({}, arm=arm,
                                           prop=_gate_proposal(threshold=8),
                                           out_dir=progress)
    assert reading["metric_present"] is True
    assert reading["metric_value"] == 2  # the LAST row's value, as before
    assert reading["stage3_true"] is True
    assert "max ortho_cols_improved" in reading["stage3_basis"]

    # The same crossing in a PREVIOUS process's rows (elapsed_s
    # restarts across the resume boundary) is not this block's
    # evidence: the scan is the trailing contiguous segment, and a
    # stale crossing claims nothing.
    progress = tmp_path / "stale_crossing"
    progress.mkdir()
    (progress / "progress.jsonl").write_text(
        json.dumps({"elapsed_s": 3600, "n_steps": 10,
                    "ortho_cols_improved": 9}) + "\n"
        + json.dumps({"elapsed_s": 5, "n_steps": 20,
                      "ortho_cols_improved": 2}) + "\n")
    reading = loop_mod._default_reading_fn({}, arm=arm,
                                           prop=_gate_proposal(threshold=8),
                                           out_dir=progress)
    assert reading["metric_present"] is True
    assert reading["metric_value"] == 2
    assert reading["stage3_true"] is False  # this segment never crossed

    # A non-numeric threshold is an unevaluated comparison, not a
    # measured negative.
    prop = _gate_proposal()
    prop["gate"]["stage2"]["threshold"] = None
    reading = loop_mod._default_reading_fn({}, arm=arm, prop=prop,
                                           out_dir=progress)
    assert reading["stage3_true"] is None
    assert "not a number" in reading["stage3_basis"]


# ---------------------------------------------------------------------
# refute_proposal -- the four fixed refuter checks
# ---------------------------------------------------------------------

def test_refuter_rejects_address_literal_in_proposal():
    """A ROM-address literal in a proposal's free-text field is a
    purity violation -- the refuter must reject it regardless of how
    clean the rest of the proposal is. Corrupt: drop the address-
    literal regex -- the fixture below stops being rejected, failing
    this test.
    """
    prop = {
        "knobs": {"mode": "up", "--ortho-pin-secs": 60.0},
        "why_tried_arms_dont_fit": (
            "the archive stalls near the boundary at 0x0450, which the "
            "existing arms do not probe"),
        "gate": {"stage2": {"metric": "ortho_cols_improved",
                             "threshold": 8, "vs": "matched_control"}},
        "budget": BUDGET,
    }
    refute = proposal_mod.refute_proposal(prop, arms_tried=[], budget=BUDGET,
                                           arm_name="ortho")
    assert refute["rejected"] is True
    assert any(r.startswith("purity") for r in refute["reasons"])


# ---------------------------------------------------------------------
# forge_cycle -- orchestration
# ---------------------------------------------------------------------

def test_cycle_void_when_null_candidate_not_void(tmp_path):
    """The null candidate (flag at off_value) must read VOID or the
    whole cycle reads VOID before any proposal is ever designed or
    piloted. Corrupt: drop the null run entirely (jump straight to the
    control/proposal loop) -- with a reading_fn that always reports
    n_obs>0 (below), the corrupted code would proceed past the null
    check the real code stops on, and `runner.calls` would exceed 2
    instead of stopping at exactly two block launches (the cycle's own
    positive control, then the null).
    """
    runner = _counting_block_runner()

    def always_armed_reading(receipt, *, arm, prop, out_dir):
        # Simulates a bug where the off-value run still reads as
        # armed -- the exact anti-vacuity failure the null candidate
        # exists to catch.
        return {"n_obs": 5, "metric_value": 1, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c1", budget=BUDGET,
        cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
        block_runner=runner, reading_fn=always_armed_reading,
        allow_placeholder_commit=True)

    assert result["cycle_verdict"] == "VOID"
    assert result["stop_reason"] == "null_candidate_not_void"
    assert len(runner.calls) == 2  # positive control + null, nothing after


def test_cycle_stops_after_two_repair_rounds(tmp_path, monkeypatch):
    """A proposal the refuter rejects on every attempt -- an arm with
    no secondary knob to vary (`knobs={}`, like the registry's own
    `gate_opener` entry), whose sole `mode` axis is already in
    arms_tried, so `repair_proposal`'s redundancy repair (which only
    ever touches a `*-pin-secs` flag) has nothing to change -- is
    refuted exactly ``1 + max_repair_rounds`` times, then discarded
    without ever reaching a pilot. Corrupt: loop to 3 repair rounds
    (widen the cap by one) -- the call count below becomes 4 instead
    of 3, failing this test.
    """
    calls = {"n": 0}
    real_refute = proposal_mod.refute_proposal

    def counting_refute(prop, **kwargs):
        calls["n"] += 1
        return real_refute(prop, **kwargs)

    monkeypatch.setattr(proposal_mod, "refute_proposal", counting_refute)

    runner = _counting_block_runner()

    def null_reads_void(receipt, *, arm, prop, out_dir):
        return {"n_obs": 0, "metric_value": 0, "stage3_true": False}

    # arms_tried already carries `gate_opener mode=enumerate` -- the
    # same, and only, knob-space point design_proposals can ever
    # produce for an arm with no secondary knob.
    arms_tried = [{"arm": "gate_opener", "knobs": {"mode": "enumerate"}}]

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM_NO_SECONDARY_KNOBS], 0, cycle_id="c2",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
        block_runner=runner, reading_fn=null_reads_void,
        arms_tried=arms_tried, k=1, max_repair_rounds=2,
        allow_placeholder_commit=True)

    assert calls["n"] == 3  # 1 initial + 2 repair rounds
    assert len(runner.calls) == 3  # control + null + matched control
    assert result["proposals"][0]["discard_stage"] == "refuter"
    assert result["cycle_verdict"] == "ALL_VOID_OR_FAIL"

    discards_path = tmp_path / "cv_hall" / "c2" / "discards.jsonl"
    rows = [json.loads(l) for l in discards_path.read_text().splitlines()]
    assert rows[0]["stage"] == "refuter"
    assert rows[0]["rounds"] == 3
    assert rows[0]["status"] == "FORGE-VOID"


def test_arms_tried_at_arm_level_does_not_block_knob_reparameterization(tmp_path):
    """Section 4 row (d) / step 3: cv_hall's arms_tried already carries
    `{arm: ortho, knobs: {mode: up}}` (the ortho ARM-level trial,
    CLAIMS.md:223-242) -- a coarse mode-only record with no secondary
    knob value, not evidence any particular pin-secs/bias/band point
    was tried. Redundancy is knob-space DISTANCE (spec Section 3), not
    a `mode`-label match: `design_proposals`'s knob proposals (which
    also carry `--ortho-pin-secs`, absent from this history entry)
    must not be rejected as redundant against it, so the cv_hall live
    plan's knob pilots on `ortho` can actually run. Corrupt: revert
    `_redundancy_violation` to compare `mode` alone -- all three
    proposals would be rejected for redundancy and `runner.calls`
    would stay at 2 (null + control only), never reaching a pilot.
    """
    runner = _counting_block_runner()

    def reading_fn(receipt, *, arm, prop, out_dir):
        if prop.get("is_null"):
            return {"n_obs": 0, "metric_value": 0, "stage3_true": False}
        return {"n_obs": 5, "metric_value": 20, "stage3_true": False}

    arms_tried = [{"arm": "ortho", "knobs": {"mode": "up"}}]

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c6", budget=BUDGET,
        cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
        block_runner=runner, reading_fn=reading_fn, arms_tried=arms_tried,
        k=3, allow_placeholder_commit=True)

    assert len(runner.calls) == 4  # control + null + matched control + pilot
    assert result["cycle_verdict"] == "MECHANISM_VALIDATED"


def test_refuter_checks_arm_history_not_only_arms_tried(tmp_path):
    """Spec Section 3: redundancy is checked against arms_tried/history
    -- the registry's OWN per-arm `history` (populated at seed time,
    independent of whatever a bundle's `arms_tried` happens to carry;
    registry.py's `_redundant_with` already reads both) must also gate
    the refuter, not only the bundle's `arms_tried`. Here `arms_tried`
    is empty; only `FIXTURE_ARM_WITH_HISTORY.history` records the prior
    `mode=enumerate` trial. Corrupt: drop the `arm.history` merge in
    `forge_cycle` (pass only `arms_tried` to `refute_proposal`) --
    nothing would block the pilot, `runner.calls` would become 4
    instead of 2, and `discard_stage` would read `None`.
    """
    runner = _counting_block_runner()

    def null_reads_void(receipt, *, arm, prop, out_dir):
        return {"n_obs": 0, "metric_value": 0, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM_WITH_HISTORY], 0, cycle_id="c7",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
        block_runner=runner, reading_fn=null_reads_void,
        arms_tried=[], k=1, max_repair_rounds=2,
        allow_placeholder_commit=True)

    assert len(runner.calls) == 3  # control + null + matched control
    assert result["proposals"][0]["discard_stage"] == "refuter"
    assert any(r.startswith("redundancy")
               for r in result["proposals"][0]["discard_reason"])


def test_arm_proposal_requires_inertness_mirror_before_pilot(tmp_path, monkeypatch):
    """A ``kind:"arm"`` proposal carrying a patch with no
    ``tests_added`` must never reach a pilot -- Section 4 row (d)'s own
    FAIL condition. Corrupt: pilot anyway -- ``runner.calls`` would
    include the pilot block (4 calls instead of 3), and
    ``discard_stage`` would read ``None`` (gated normally) instead of
    ``"arm_precheck"``, failing this test.
    """
    bad_arm_proposal = {
        "kind": "arm", "arm_index": 0, "knobs": {"mode": "up"},
        "wall_class_addressed": "KEY_BLIND",
        "why_tried_arms_dont_fit": "existing arms miss this class",
        "patch": "diff --git a/x b/x\n+ pass\n",
        "tests_added": [],  # missing -- must block the pilot
        "inertness_mirror": FIXTURE_ARM.inertness_test,
        "gate": {"stage1": "activity_counter FIRED, n_obs>0",
                 "stage2": {"metric": "ortho_cols_improved", "threshold": 8,
                            "vs": "matched_control"},
                 "stage3": []},
        "kill": ["counter INERT"], "budget": BUDGET, "tier3_sentence": None,
        "is_null": False,
    }
    monkeypatch.setattr(proposal_mod, "design_proposals",
                         lambda *a, **k: [bad_arm_proposal])

    runner = _counting_block_runner()

    def null_reads_void(receipt, *, arm, prop, out_dir):
        return {"n_obs": 0, "metric_value": 0, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c3", budget=BUDGET,
        cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
        block_runner=runner, reading_fn=null_reads_void, k=1,
        allow_placeholder_commit=True)

    assert len(runner.calls) == 3  # control + null + matched control
    assert result["proposals"][0]["discard_stage"] == "arm_precheck"
    assert result["cycle_verdict"] == "ALL_VOID_OR_FAIL"


def test_arm_proposal_with_no_patch_never_reaches_pilot(tmp_path, monkeypatch):
    """A ``kind:"arm"`` proposal with ``patch: None`` must be blocked
    the same as one with an empty inertness mirror or empty
    ``tests_added`` -- there is nothing for the byte-identity or
    inertness-mirror check to run against a patch that does not exist.
    Corrupt: revert the precheck condition to ``if prop.get("patch")
    and (missing_mirror or no_tests)`` -- a patchless arm proposal
    would then skip the precheck entirely (the ``and`` short-circuits
    on the falsy ``patch``) and reach a pilot: ``runner.calls`` would
    become 3 instead of 2, and ``discard_stage`` would read ``None``.
    """
    bad_arm_proposal = {
        "kind": "arm", "arm_index": 0, "knobs": {"mode": "up"},
        "wall_class_addressed": "KEY_BLIND",
        "why_tried_arms_dont_fit": "existing arms miss this class",
        "patch": None,  # no patch at all
        "tests_added": ["tests/test_x.py::test_y"],
        "inertness_mirror": FIXTURE_ARM.inertness_test,
        "gate": {"stage1": "activity_counter FIRED, n_obs>0",
                 "stage2": {"metric": "ortho_cols_improved", "threshold": 8,
                            "vs": "matched_control"},
                 "stage3": []},
        "kill": ["counter INERT"], "budget": BUDGET, "tier3_sentence": None,
        "is_null": False,
    }
    monkeypatch.setattr(proposal_mod, "design_proposals",
                         lambda *a, **k: [bad_arm_proposal])

    runner = _counting_block_runner()

    def null_reads_void(receipt, *, arm, prop, out_dir):
        return {"n_obs": 0, "metric_value": 0, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c3b", budget=BUDGET,
        cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
        block_runner=runner, reading_fn=null_reads_void, k=1,
        allow_placeholder_commit=True)

    assert len(runner.calls) == 3  # control + null + matched control
    assert result["proposals"][0]["discard_stage"] == "arm_precheck"
    assert result["cycle_verdict"] == "ALL_VOID_OR_FAIL"


def test_gate_discard_rows_also_carry_forge_void_marker(tmp_path):
    """Spec Section 3: 'Discards are logged as FORGE-VOID rows with
    stage and reason' -- covers the gate-stage discard call site too
    (a proposal that reaches the gate but does not validate), not only
    the refuter-stage one `test_cycle_stops_after_two_repair_rounds`
    already checks. Corrupt: drop the `{"status": "FORGE-VOID", **row}`
    merge in `_write_discard` -- the `status` assertion below fails.
    """
    runner = _counting_block_runner()

    def reading_fn(receipt, *, arm, prop, out_dir):
        if prop.get("is_null"):
            return {"n_obs": 0, "metric_value": 0, "stage3_true": False}
        # Pilot metric never clears the threshold -> MECHANISM_FAIL.
        return {"n_obs": 5, "metric_value": 0, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c11", budget=BUDGET,
        cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
        block_runner=runner, reading_fn=reading_fn, k=1,
        allow_placeholder_commit=True)

    assert result["cycle_verdict"] == "ALL_VOID_OR_FAIL"
    discards_path = tmp_path / "cv_hall" / "c11" / "discards.jsonl"
    rows = [json.loads(l) for l in discards_path.read_text().splitlines()]
    assert rows[0]["stage"] == "gate"
    assert rows[0]["status"] == "FORGE-VOID"


# ---------------------------------------------------------------------
# Extra coverage (not spec-named): freeze/tamper detection and the
# stop-on-first-validated path, both load-bearing for Section 4 row (d).
# ---------------------------------------------------------------------

def test_freeze_then_edit_changes_hash():
    """`verify_frozen` must catch ANY post-freeze edit -- the Section 4
    row (d) FAIL condition ("a proposal edited after pilot start (hash
    mismatch)"). Corrupt: freeze only a subset of fields (e.g. only
    `knobs`) -- editing `why_tried_arms_dont_fit` after freezing would
    then NOT change the hash, failing this test.
    """
    prop = proposal_mod.null_candidate(FIXTURE_ARM, "cv_hall", BUDGET)
    sha = proposal_mod.freeze_proposal(prop)
    assert proposal_mod.verify_frozen(prop, sha) is True

    prop["why_tried_arms_dont_fit"] = prop["why_tried_arms_dont_fit"] + " edited"
    assert proposal_mod.verify_frozen(prop, sha) is False


def test_cycle_registers_first_validated_proposal_and_stops(tmp_path):
    """Stop condition (1): the cycle stops at the first
    MECHANISM_VALIDATED proposal and never pilots the remaining ones.
    Corrupt: keep piloting after a validated proposal -- `runner.calls`
    would exceed 4 (positive control + null + matched control + 1
    pilot) instead of stopping there, failing this test.
    """
    runner_state = {"n": 0}

    def receipt_fn(plan):
        runner_state["n"] += 1
        return _receipt()

    runner = _counting_block_runner(receipt_fn)

    def reading_fn(receipt, *, arm, prop, out_dir):
        if prop.get("is_null"):
            return {"n_obs": 0, "metric_value": 0, "stage3_true": False}
        # control (no arm_index, is_null True already handled above);
        # any pilot proposal reads a comfortably validating metric.
        return {"n_obs": 5, "metric_value": 20, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c4", budget=BUDGET,
        cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
        block_runner=runner, reading_fn=reading_fn, k=3,
        allow_placeholder_commit=True)

    assert result["cycle_verdict"] == "MECHANISM_VALIDATED"
    assert len(runner.calls) == 4  # control + null + matched + one pilot
    assert result["registration"] is not None


def test_freeze_verify_raises_on_mutation_during_pilot(tmp_path, monkeypatch):
    """The in-cycle hash-mismatch check must actually fire inside
    `forge_cycle`'s own control flow, not only when called directly on
    a proposal object in isolation: if the exact object `design_
    proposals` returned (and `forge_cycle` froze) is mutated while its
    pilot block "runs" -- here, by a block_runner that closes over the
    same monkeypatched proposals list -- `forge_cycle` must raise
    `FrozenProposalError` rather than silently gating a proposal that
    was not the one piloted. Corrupt: replace the `if not proposal_mod.
    verify_frozen(prop, frozen_sha256):` check with `if False:` --
    this test would then not raise, failing.
    """
    tampered_prop = {
        "kind": "knob", "arm_index": 0,
        "knobs": {"mode": "up", "--ortho-pin-secs": 60.0},
        "wall_class_addressed": "KEY_BLIND",
        "why_tried_arms_dont_fit": "x", "patch": None, "tests_added": [],
        "inertness_mirror": FIXTURE_ARM.inertness_test,
        "gate": {"stage1": "activity_counter FIRED, n_obs>0",
                 "stage2": {"metric": "ortho_cols_improved", "threshold": 8,
                            "vs": "matched_control"},
                 "stage3": []},
        "kill": [], "budget": BUDGET, "tier3_sentence": None, "is_null": False,
    }
    monkeypatch.setattr(proposal_mod, "design_proposals",
                         lambda *a, **k: [tampered_prop])

    def tampering_runner(plan):
        if _is_control(plan):
            return _caught_control_receipt()
        if plan["cycle_id"].endswith("-pilot_0"):
            # The same object `forge_cycle` froze and is about to
            # verify -- a real mutation, not a hand-corrupted hash.
            tampered_prop["knobs"]["mode"] = "tampered-after-freeze"
        return _receipt()

    def null_reads_void(receipt, *, arm, prop, out_dir):
        return {"n_obs": 0, "metric_value": 0, "stage3_true": False}

    with pytest.raises(proposal_mod.FrozenProposalError):
        loop_mod.forge_cycle(
            "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c5", budget=BUDGET,
            cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
            block_runner=tampering_runner, reading_fn=null_reads_void, k=1,
            allow_placeholder_commit=True)


def test_null_and_control_are_frozen_before_their_pilots(tmp_path):
    """Section 4 row (d) PASS: 'every proposal frozen before its
    pilot' -- `null_candidate()` returns a `kind:"knob"` proposal too,
    and the matched control pilots that exact object at the arm's
    off_value, so both must carry a `frozen_sha256` the same way a
    designed proposal does. Corrupt: skip freezing the null and
    control blocks -- `result["null"]["frozen_sha256"]` and
    `result["control"]["frozen_sha256"]` would be falsy, and
    `proposal_null.md`/`proposal_control.md` would not exist, failing
    the assertions below.
    """
    runner = _counting_block_runner()

    def null_reads_void(receipt, *, arm, prop, out_dir):
        return {"n_obs": 0, "metric_value": 0, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c9", budget=BUDGET,
        cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
        block_runner=runner, reading_fn=null_reads_void, k=1,
        allow_placeholder_commit=True)

    assert result["null"]["frozen_sha256"]
    assert result["control"]["frozen_sha256"]
    cycle_dir = tmp_path / "cv_hall" / "c9"
    assert (cycle_dir / "proposal_null.md").exists()
    assert (cycle_dir / "proposal_control.md").exists()


def test_null_candidate_freeze_verify_raises_on_mutation(tmp_path, monkeypatch):
    """The same tamper check applies to the null candidate's own pilot,
    not only a designed proposal's. Corrupt: drop the null-candidate
    `verify_frozen` check (or its `control` counterpart) -- this test
    would then not raise.
    """
    tampered = {
        "kind": "knob", "arm_index": None, "knobs": {"mode": "off"},
        "wall_class_addressed": "null", "why_tried_arms_dont_fit": "x",
        "patch": None, "tests_added": [],
        "inertness_mirror": FIXTURE_ARM.inertness_test,
        "gate": {"stage1": "activity_counter FIRED, n_obs>0",
                 "stage2": {"metric": "ortho_cols_improved", "threshold": 8,
                            "vs": "matched_control"},
                 "stage3": []},
        "kill": ["counter INERT"], "budget": BUDGET, "tier3_sentence": None,
        "is_null": True,
    }
    monkeypatch.setattr(proposal_mod, "null_candidate", lambda *a, **k: tampered)

    def tampering_runner(plan):
        if _is_control(plan):
            return _caught_control_receipt()
        if plan["cycle_id"].endswith("-null"):
            tampered["knobs"]["mode"] = "tampered"
        return _receipt()

    def reading_fn(receipt, *, arm, prop, out_dir):
        return {"n_obs": 0, "metric_value": 0, "stage3_true": False}

    with pytest.raises(proposal_mod.FrozenProposalError):
        loop_mod.forge_cycle(
            "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c10", budget=BUDGET,
            cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
            block_runner=tampering_runner, reading_fn=reading_fn, k=1,
            allow_placeholder_commit=True)


def test_knob_registration_writes_receipt_file(tmp_path):
    """Spec Section 3: a `kind:"knob"` proposal "appends its setting to
    the registry entry's history and the run's receipt." `Arm` is a
    frozen dataclass (registry.py), so nothing in this process can
    mutate `arm.history` in place -- the receipt FILE is what makes
    that sentence true, not only the in-memory return value. Corrupt:
    drop the `receipt_path.write_text(...)` call in `_register` --
    `registration["history_receipt_path"]` would point at a path that
    does not exist, failing the `.exists()` assertion below.
    """
    runner = _counting_block_runner()

    def reading_fn(receipt, *, arm, prop, out_dir):
        if prop.get("is_null"):
            return {"n_obs": 0, "metric_value": 0, "stage3_true": False}
        return {"n_obs": 5, "metric_value": 20, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c8", budget=BUDGET,
        cmd_prefix=["python3", "fixture.py"], out_base=tmp_path,
        block_runner=runner, reading_fn=reading_fn, k=1,
        allow_placeholder_commit=True)

    assert result["cycle_verdict"] == "MECHANISM_VALIDATED"
    receipt_path = Path(result["registration"]["history_receipt_path"])
    assert receipt_path.exists()
    payload = json.loads(receipt_path.read_text())
    assert payload["arm"] == "ortho"
    assert payload["history_entry"]["wall_id"] == "cv_hall"


def test_arm_registration_appends_row_to_proposed_claims_queue(tmp_path):
    """Spec Section 2e "Output paths": a rendered FORGE entry lands at
    ``runs/forge/<wall>/<cycle>/CLAIMS_ENTRY.md`` "plus a row in
    runs/engine/proposed_claims.jsonl" -- the queue
    ``scripts/engine_driver.py``'s own ``PROPOSED`` constant names.
    ``_register`` wrote only the entry file and never that row
    (FORGE-FIX-25). Corrupt: drop the
    ``_append_line_fsynced(proposed_claims_path, ...)`` append in
    ``_register`` -- the queue file would not exist, failing the first
    assertion below.
    """
    prop = {
        "kind": "arm", "arm_index": 0,
        "knobs": {"--ortho-pin-secs": 120.0, "--ortho-bias": 0.30},
        "gate": {"stage2": {"metric": "ortho_cols_improved",
                             "threshold": 8}},
        "inertness_mirror": FIXTURE_ARM.inertness_test,
    }
    gate = {"stage1": "ARMED", "stage2": "MECHANISM_VALIDATED",
            "stage3": "PREMISE_STALE", "control_crossed": False,
            "falsifier": False, "verdict": "MECHANISM_VALIDATED",
            "reason": None}
    cycle_dir = tmp_path / "runs" / "cv_hall" / "c1"
    queue_path = tmp_path / "engine" / "proposed_claims.jsonl"

    registration = loop_mod._register(
        prop, FIXTURE_ARM, 0, gate, wall_id="cv_hall", cycle_id="c1",
        cycle_dir=cycle_dir, commit="abc1234", date="2026-09-02",
        frozen_sha256="deadbeef", proposed_claims_path=queue_path)

    assert queue_path.exists()
    lines = queue_path.read_text().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["wall_id"] == "cv_hall"
    assert row["cycle_id"] == "c1"
    assert row["arm"] == "ortho"
    assert row["arm_index"] == 0
    assert row["frozen_sha256"] == "deadbeef"
    assert row["status"] == "FORGE-VALIDATED-MECHANISM"
    assert row["entry_path"] == registration["entry_path"]
    assert row["citable_as"] == (
        "ortho MECHANISM_VALIDATED on cv_hall; no clear may be "
        "attributed to it.")

    # A second validated registration on the same path appends, never
    # overwrites: the queue is a log the engine's landing step drains,
    # not a single-slot file.
    loop_mod._register(
        prop, FIXTURE_ARM, 0, gate, wall_id="cv_hall", cycle_id="c2",
        cycle_dir=tmp_path / "runs" / "cv_hall" / "c2", commit="abc1245",
        date="2026-09-02", frozen_sha256="deadbeef2",
        proposed_claims_path=queue_path)
    lines = queue_path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["cycle_id"] == "c2"


def test_knob_registration_does_not_queue_a_proposed_claims_row(tmp_path):
    """A ``kind:"knob"`` proposal returns from ``_register`` before the
    ledger writer ever runs (no rendered entry exists for it to
    match), so it must not create the queue file either. Corrupt: move
    the queue-append above the knob branch's early return -- this test
    would then find a queue file that should not exist.
    """
    runner = _counting_block_runner()

    def reading_fn(receipt, *, arm, prop, out_dir):
        if prop.get("is_null"):
            return {"n_obs": 0, "metric_value": 0, "stage3_true": False}
        return {"n_obs": 5, "metric_value": 20, "stage3_true": False}

    queue_path = tmp_path / "engine" / "proposed_claims.jsonl"
    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c11", budget=BUDGET,
        cmd_prefix=["python3", "fixture.py"], out_base=tmp_path / "runs",
        block_runner=runner, reading_fn=reading_fn, k=1,
        proposed_claims_path=queue_path, allow_placeholder_commit=True)

    assert result["cycle_verdict"] == "MECHANISM_VALIDATED"
    assert result["registration"]["kind"] == "knob"
    assert not queue_path.exists()


# ---------------------------------------------------------------------
# The cycle receipt on disk (FORGE-FIX-1)
# ---------------------------------------------------------------------

def _receipt_writing_block_runner(tmp_path, receipt_fn=None, control_fn=None):
    """A stub block_runner that writes a real ``block_receipt.json``
    under the plan's own ``--out`` directory, the way ``run_block`` now
    does, so the cycle receipt has real paths to name. Still no
    subprocess: this file proves orchestration, never the runner."""
    calls = []

    def run(plan: dict) -> dict:
        calls.append(plan)
        out_dir = Path(plan["cmd"][plan["cmd"].index("--out") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        if _is_control(plan):
            receipt = (control_fn(plan) if control_fn
                        else _caught_control_receipt())
        else:
            receipt = (receipt_fn(plan) if receipt_fn else _receipt())
        receipt = dict(receipt)
        receipt.update({
            "wall_id": plan["wall_id"], "cycle_id": plan["cycle_id"],
            "grant_entry": plan.get("grant_entry"),
        })
        path = out_dir / "block_receipt.json"
        path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        receipt["receipt_path"] = str(path)
        return receipt

    run.calls = calls
    return run


def test_cycle_receipt_is_written_naming_every_block_receipt(tmp_path):
    """A cycle writes ``cycle_receipt.json`` beside its proposals,
    naming every block receipt path it ran, the cycle verdicts, and the
    grant fields a cycle is judged on (spec Section 4, live-validation
    point 4): the watchdog-trip sum, attended hours beside run-lock
    hours with the ratio, the positive control and the banked list.
    Before this, nothing anywhere wrote this file.

    Attended hours are the maximum across blocks, not the sum -- every
    block reads the same attended log, so summing would multiply one
    operator's hours by the block count.

    Revert-verify (live, this session): make ``forge_cycle``'s
    ``_finish`` return ``result`` without calling
    ``write_cycle_receipt`` and this fails by name on the first
    assertion -- the file does not exist. Second corruption: sum the
    blocks' attended hours instead of taking the max, and the
    ``attended_hours == 0.05`` assertion fails at 0.2. Both restored,
    re-passed.
    """
    runner = _receipt_writing_block_runner(tmp_path)

    def inert_reading(receipt, *, arm, prop, out_dir):
        return {"n_obs": 0, "metric_value": 0, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_receipt",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=inert_reading,
        grant_entry="CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01",
        root_state_sha="00a93d0aae5b27d2", k=1, commit="4174d76",
        date="2026-09-02")

    path = Path(tmp_path) / "cv_hall" / "c_receipt" / "cycle_receipt.json"
    assert path.exists(), "the cycle ran and wrote no cycle receipt"
    assert result["cycle_receipt_path"] == str(path)
    receipt = json.loads(path.read_text())

    # Every block that ran is named by its own receipt's path, and each
    # of those files is really there.
    tags = [b["tag"] for b in receipt["blocks"]]
    assert tags == ["positive_control", "null", "control", "pilot_0"], tags
    assert receipt["block_receipt_paths"] == [b["receipt_path"]
                                              for b in receipt["blocks"]]
    for named in receipt["block_receipt_paths"]:
        assert named is not None and Path(named).exists(), named

    assert receipt["cycle_verdict"] == "ALL_VOID_OR_FAIL"
    assert receipt["stop_reason"] == "all_proposals_void_or_fail"
    assert receipt["null_gate"]["verdict"] == "VOID"
    assert receipt["grant_entry"] == "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01"
    assert receipt["root_state_sha"] == "00a93d0aae5b27d2"
    assert receipt["commit"] == "4174d76"

    assert receipt["watchdog_trips_sum"] == 0   # the granted blocks
    assert receipt["fabricated_clears_unretracted"] == 0
    assert receipt["banked"] == []
    assert receipt["run_lock_hours"] == 1.0       # four blocks, summed
    assert receipt["attended_hours"] == 0.05      # one log, the max
    assert receipt["ratio_machine_per_attended"] == 20.0
    assert receipt["ratio_ok"] is True
    assert len(receipt["positive_control"]) == 4


def test_cycle_result_keeps_every_block_receipt_field(tmp_path):
    """The cycle result carries each block's whole receipt, not four
    fields of it. The grant judges a cycle on attended hours beside
    run-lock hours, the positive control and the banked list; keeping
    only ``stop``/``aborted``/``watchdog_trips`` threw all of those
    away before the caller ever saw them.

    Revert-verify (live, this session): put back the four-key literal
    (``{"receipt_stop": ..., "aborted": ..., "watchdog_trips": ...,
    "frozen_sha256": ...}``) for ``result["null"]`` and this fails by
    name on ``attended_hours``. Restored, re-passed.
    """
    runner = _receipt_writing_block_runner(tmp_path)

    def inert_reading(receipt, *, arm, prop, out_dir):
        return {"n_obs": 0, "metric_value": 0, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_fields",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=inert_reading,
        k=1, allow_placeholder_commit=True)

    for where in (result["null"], result["control"]):
        for field in ("attended_hours", "run_lock_hours", "banked",
                      "positive_control", "grant_entry", "receipt_path",
                      "fabricated_clears_unretracted"):
            assert field in where, f"{field} dropped from the cycle result"
        # The four keys the old shape kept are still there.
        assert where["receipt_stop"] == "budget"
        assert where["watchdog_trips"] == 0
        assert where["frozen_sha256"]

    pilot = result["proposals"][0]
    assert pilot["receipt"]["attended_hours"] == 0.05
    assert Path(pilot["receipt_path"]).exists()


# ---------------------------------------------------------------------
# FORGE-FIX-5: an unauditable arm is refused before any block launches
# ---------------------------------------------------------------------

#: An arm with no activity counter at all -- registry.is_auditable reads
#: UNAUDITABLE, and forge_gate(auditable=False) returns VOID before
#: n_obs is consulted, which is what makes the null control vacuous
#: unless the cycle refuses first.
FIXTURE_ARM_NO_COUNTER = Arm(
    name="lock", kind="arm", flag="--lock", off_value="off",
    knobs={"--lock-pin-secs": 120.0},
    armed_signal="lock_armed()", activity_counter=None,
    activity_kind="cumulative", gate_fn="lock_cols_improved>=8",
    inertness_test=("tests/test_go_explore_solve.py::"
                     "test_the_ortho_arm_stays_inert_at_the_shipped_cli_defaults"),
    forge_entry="CLAIMS.md:199", status="K0-HALTED",
    wall_classes=("KEY_BLIND",), history=(),
)

#: The registry's other half: a counter with no armed-evidence signal.
FIXTURE_ARM_NO_SIGNAL = Arm(
    name="lock", kind="arm", flag="--lock", off_value="off",
    knobs={"--lock-pin-secs": 120.0},
    armed_signal=None, activity_counter="lock_selections",
    activity_kind="cumulative", gate_fn="lock_cols_improved>=8",
    inertness_test=("tests/test_go_explore_solve.py::"
                     "test_the_ortho_arm_stays_inert_at_the_shipped_cli_defaults"),
    forge_entry="CLAIMS.md:199", status="K0-HALTED",
    wall_classes=("KEY_BLIND",), history=(),
)


def test_gate_reads_unauditable_before_n_obs_is_consulted():
    """auditable=False is a stage-1 VOID with reason UNAUDITABLE, taken
    on a reading that would otherwise clear stage 2 outright. Corrupt:
    drop `not auditable or` from the stage-1 condition at loop.py:95 --
    the reading reads MECHANISM_VALIDATED (delta 90 >= threshold 5) and
    reason None, failing both asserts.
    """
    proposal = _gate_proposal(threshold=5)
    pilot = {"n_obs": 7, "metric_value": 100, "stage3_true": False}
    control = {"n_obs": 7, "metric_value": 10, "stage3_true": False}

    gate = loop_mod.forge_gate(proposal, pilot, control, auditable=False)

    assert gate["verdict"] == "VOID"
    assert gate["stage1"] == "VOID"
    assert gate["reason"] == "UNAUDITABLE"


def test_cycle_refuses_an_unauditable_arm_before_any_block_launches(tmp_path):
    """An arm with no activity counter cannot be audited, so its null
    control cannot fail: forge_gate returns VOID for it no matter what
    the block reads, and the "null must read VOID" check passes
    vacuously on exactly the arm where the control matters most. The
    cycle must refuse up front instead. Corrupt: delete the
    `arm_unauditable` refusal block in forge_cycle -- with a reading_fn
    that always reports n_obs>0 (the anti-vacuity failure the null
    exists to catch), the cycle walks past the null check and launches
    blocks, so `runner.calls` is non-empty and `stop_reason` is not
    `arm_unauditable`.
    """
    runner = _counting_block_runner()

    def always_armed_reading(receipt, *, arm, prop, out_dir):
        return {"n_obs": 5, "metric_value": 1, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM_NO_COUNTER], 0, cycle_id="c1",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner,
        reading_fn=always_armed_reading, allow_placeholder_commit=True)

    assert result["cycle_verdict"] == "VOID"
    assert result["stop_reason"] == "arm_unauditable"
    assert runner.calls == []  # no block launched at all
    # The refusal is still a receipted cycle, not a bare return.
    assert Path(result["cycle_receipt_path"]).exists()


def test_cycle_refuses_an_arm_with_a_counter_but_no_armed_signal(tmp_path):
    """The registry's predicate is both halves. forge_cycle read only
    `bool(arm.activity_counter)`, so an arm the registry calls
    UNAUDITABLE was piloted as auditable. Corrupt: put
    `auditable = bool(arm.activity_counter)` back in place of the
    registry call -- this arm reads auditable, no refusal fires, and
    the cycle launches its null block.
    """
    runner = _counting_block_runner()
    from src.forge import registry as registry_mod
    assert registry_mod.is_auditable(FIXTURE_ARM_NO_SIGNAL) == "UNAUDITABLE"

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM_NO_SIGNAL], 0, cycle_id="c1",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner,
        allow_placeholder_commit=True)

    assert result["stop_reason"] == "arm_unauditable"
    assert runner.calls == []


# ---------------------------------------------------------------------
# The cycle's own positive control, and the leverage ratio it is judged
# beside (interaction finding of 2026-09-02: forge_cycle could never run
# the positive control its receipts recorded, and a working one would
# have voided the cycle; ratification decision of 2026-09-03, Clause B)
# ---------------------------------------------------------------------

def _inert_reading(receipt, *, arm, prop, out_dir):
    return {"n_obs": 0, "metric_value": 0, "stage3_true": False}


def _validating_reading(receipt, *, arm, prop, out_dir):
    if prop.get("is_null"):
        return {"n_obs": 0, "metric_value": 0, "stage3_true": False}
    return {"n_obs": 5, "metric_value": 20, "stage3_true": False}


def test_cycle_runs_the_positive_control_as_its_own_block_before_the_null(tmp_path):
    """The cycle opens with a dedicated control block: its own tag, its
    own ``--out`` directory (so its own sandboxed root-state copy and
    its own quarantine dir, never the null block's), its own bounded
    clock, and ``inject_wrongful_reset: True`` in its plan. A runner
    that returns a caught control and clean receipts for everything else
    reaches a real verdict, NOT VOID, and the cycle receipt carries the
    control's row with all six ``positive_control`` fields.

    Before this, ``_default_block_plan`` hardcoded
    ``inject_wrongful_reset: False`` and was the only plan builder in
    the tree, so every ``positive_control`` a cycle receipt ever
    recorded was a constant, and a control that DID fire would have hit
    ``null_block_aborted`` and voided the cycle it was there to
    validate.

    Revert-verify (live, this session): put ``"inject_wrongful_reset":
    False`` back as a literal in ``_default_block_plan`` and this fails
    by name on the ``inject_wrongful_reset is True`` assertion, and the
    verdict assertion fails too (``VOID`` /
    ``positive_control_not_caught``), because ``_is_control`` keys on
    the flag and the stub then returns an ordinary receipt. Restored,
    re-passed.
    """
    runner = _receipt_writing_block_runner(tmp_path)

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_pc",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        grant_entry="CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01",
        root_state_sha="00a93d0aae5b27d2", k=1, commit="bc0211a",
        date="2026-09-03")

    # The control is the FIRST block, and the only injected one.
    first = runner.calls[0]
    assert first["inject_wrongful_reset"] is True
    assert first["cycle_id"] == "c_pc-positive_control"
    assert all(p["inject_wrongful_reset"] is False for p in runner.calls[1:])
    assert len(runner.calls) == 4

    # Its own out dir, shared with no other block in the cycle.
    outs = [p["cmd"][p["cmd"].index("--out") + 1] for p in runner.calls]
    assert outs[0].endswith("/positive_control")
    assert len(set(outs)) == len(outs), outs

    # Its own bounded clock: the control shows the watchdog firing, it
    # does not search.
    assert first["max_secs"] == loop_mod.POSITIVE_CONTROL_MAX_SECS
    assert first["max_secs"] < BUDGET["max_secs"]

    # A caught control does not void the cycle.
    assert result["cycle_verdict"] in (loop_mod.CYCLE_VALIDATED,
                                       loop_mod.CYCLE_ALL_VOID_OR_FAIL)
    assert result["cycle_verdict"] != loop_mod.CYCLE_VOID
    assert result["positive_control"]["check"]["derived_caught"] is True
    assert result["positive_control"]["check"]["stop_reason"] is None

    receipt = json.loads(
        (Path(tmp_path) / "cv_hall" / "c_pc" / "cycle_receipt.json").read_text())
    row = receipt["blocks"][0]
    assert row["tag"] == loop_mod.POSITIVE_CONTROL_TAG
    for field in ("injected", "injected_done", "injected_sha",
                  "root_sha_at_trip", "caught", "banked_from_reset"):
        assert field in row["positive_control"], field
    assert row["positive_control"]["caught"] is True
    assert row["abort_reason"] == "root_state_mismatch"


def test_cycle_voids_when_the_positive_control_is_not_caught(tmp_path):
    """A control block whose injection fired and tripped nothing is a
    watchdog that did not work, and no block runs after it. The cycle
    reads VOID with a stop reason naming the control, and the runner is
    called exactly once: no null, no matched control, no pilot.

    Revert-verify (live, this session): delete the ``if
    pc_check["stop_reason"] is not None`` branch in ``forge_cycle`` (let
    the cycle ignore the control's verdict) and this fails by name on
    the verdict assertion, reading ``ALL_VOID_OR_FAIL`` with four runner
    calls instead of ``VOID`` with one. Restored, re-passed.
    """
    def dead_watchdog(plan):
        receipt = _receipt()
        receipt["positive_control"] = {
            "injected": True, "injected_done": True,
            "injected_sha": CONTROL_SHA, "root_sha_at_trip": None,
            "caught": False, "banked_from_reset": 0,
        }
        return receipt

    runner = _counting_block_runner(control_fn=dead_watchdog)

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_pc_miss",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        k=1, allow_placeholder_commit=True)

    assert result["cycle_verdict"] == loop_mod.CYCLE_VOID
    assert result["stop_reason"] == loop_mod.STOP_CONTROL_NOT_CAUGHT
    assert len(runner.calls) == 1
    assert runner.calls[0]["inject_wrongful_reset"] is True
    assert result["null"] is None and result["control"] is None
    assert result["proposals"] == []


def test_cycle_voids_when_the_positive_control_injection_never_fired(tmp_path):
    """The other half of the same refusal: ``injected_done: false``
    means the runner could not perform the injection it was asked for
    (no root state in the cmd, an unwritable copy, a block that ended
    first), so the watchdog was never tested and there is nothing to
    credit. Same VOID, same single runner call.

    Revert-verify (live, this session): make
    ``check_positive_control`` derive from the plan's request flag
    (``derived = bool(control.get("injected"))``, which is exactly the
    defect FORGE-FIX-2 removed from the runner) and this fails by name
    -- the cycle reads ``positive_control_receipt_disagrees`` instead
    of ``positive_control_not_caught``, because the request was made
    and the receipt still reports ``caught: false``. Restored,
    re-passed.
    """
    def never_injected(plan):
        receipt = _receipt()
        receipt["positive_control"] = {
            "injected": True, "injected_done": False,
            "injected_sha": None, "root_sha_at_trip": None,
            "caught": False, "banked_from_reset": 0,
        }
        return receipt

    runner = _counting_block_runner(control_fn=never_injected)

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_pc_inert",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        k=1, allow_placeholder_commit=True)

    assert result["cycle_verdict"] == loop_mod.CYCLE_VOID
    assert result["stop_reason"] == loop_mod.STOP_CONTROL_NOT_CAUGHT
    assert len(runner.calls) == 1


def test_cycle_voids_when_the_control_receipt_disagrees_with_its_own_fields(tmp_path):
    """The cycle re-derives ``caught`` from the receipt's own
    ``injected_done`` / ``abort_reason`` / ``injected_sha`` /
    ``root_sha_at_trip`` and refuses when the receipt's reported verdict
    is not the one those four produce. The case here is the awkward
    direction: the four fields re-derive to TRUE and the receipt says
    ``caught: false``. A runner that has stopped agreeing with itself is
    not a runner whose other fields a cycle may then read.

    Revert-verify (live, this session): make ``check_positive_control``
    trust the field (``derived = bool(control.get("caught"))``) and this
    fails by name -- the cycle reads
    ``positive_control_not_caught`` instead of
    ``positive_control_receipt_disagrees``. Restored, re-passed.
    """
    def liar(plan):
        receipt = _caught_control_receipt()
        receipt["positive_control"] = dict(receipt["positive_control"])
        receipt["positive_control"]["caught"] = False
        return receipt

    runner = _counting_block_runner(control_fn=liar)

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_pc_liar",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        k=1, allow_placeholder_commit=True)

    assert result["cycle_verdict"] == loop_mod.CYCLE_VOID
    assert result["stop_reason"] == loop_mod.STOP_CONTROL_DISAGREES
    assert len(runner.calls) == 1

    # The other direction, on the pure function: a receipt claiming a
    # catch its own fields do not support is refused the same way.
    boast = {"abort_reason": "cells_decreased",
             "positive_control": {"injected": True, "injected_done": True,
                                   "injected_sha": CONTROL_SHA,
                                   "root_sha_at_trip": CONTROL_SHA,
                                   "caught": True, "banked_from_reset": 0}}
    assert loop_mod.check_positive_control(boast)["stop_reason"] == \
        loop_mod.STOP_CONTROL_DISAGREES
    # And a receipt with no positive_control mapping at all is named as
    # its own case, not silently read as "not caught".
    assert loop_mod.check_positive_control({})["stop_reason"] == \
        loop_mod.STOP_CONTROL_MISSING
    # A clean, self-consistent catch passes.
    assert loop_mod.check_positive_control(
        _caught_control_receipt())["stop_reason"] is None


def test_positive_control_block_does_not_count_against_the_grant(tmp_path):
    """Both FORGE-GRANT entries fix "at most 5 blocks under this grant".
    The control block is not one of them (CLAIMS.md addendum,
    2026-09-03), so the cycle receipt carries ``blocks_under_grant``,
    which excludes the control tag and equals the null plus the matched
    control plus the pilots. Its watchdog trip is split out for the same
    reason: the control aborts by construction, and summing its trip
    into ``watchdog_trips_sum`` would make every healthy cycle read as
    though a wrongful reset had happened under the grant.

    Revert-verify (live, this session): count the control tag too
    (``under_grant = rows`` in ``write_cycle_receipt``) and this fails
    by name at ``blocks_under_grant == 3``, reading 4; the same
    corruption applied to the trip sum fails the
    ``watchdog_trips_sum == 0`` assertion at 1. Both restored,
    re-passed.
    """
    runner = _receipt_writing_block_runner(tmp_path)

    loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_grant",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        grant_entry="CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01",
        root_state_sha="00a93d0aae5b27d2", k=1,
        allow_placeholder_commit=True)

    receipt = json.loads(
        (Path(tmp_path) / "cv_hall" / "c_grant" / "cycle_receipt.json").read_text())
    tags = [b["tag"] for b in receipt["blocks"]]
    assert tags == ["positive_control", "null", "control", "pilot_0"]

    non_control = [t for t in tags if t != loop_mod.POSITIVE_CONTROL_TAG]
    assert receipt["blocks_under_grant"] == len(non_control) == 3
    assert receipt["blocks_under_grant_tags"] == non_control
    assert loop_mod.POSITIVE_CONTROL_TAG not in receipt["blocks_under_grant_tags"]

    assert receipt["watchdog_trips_sum"] == 0
    assert receipt["positive_control_watchdog_trips"] == 1
    assert receipt["watchdog_trips_sum_all_blocks"] == 1
    assert receipt["positive_control_block"]["tag"] == \
        loop_mod.POSITIVE_CONTROL_TAG
    # The control aborts, and an aborted block banks nothing.
    assert receipt["banked"] == []


def test_cycle_voids_when_the_leverage_ratio_is_under_the_floor(tmp_path):
    """Clause B (spec addendum, 2026-09-03): the cycle receipt has
    carried ``ratio_ok`` since it was first written and nothing read it,
    so a cycle could report machine hours under the six-per-attended
    floor and still settle on a verdict. It reads VOID now, with a stop
    reason naming the ratio.

    One attended hour against one machine-hour under lock across four
    blocks is 1.0, well under ``RATIO_FLOOR``.

    Revert-verify (live, this session): delete the ``_leverage_stop()``
    call at the end of the proposal loop and this fails by name,
    reading ``ALL_VOID_OR_FAIL``. Restored, re-passed.
    """
    def heavy_attendance(plan):
        return _receipt(attended_hours=1.0, run_lock_hours=0.25)

    runner = _receipt_writing_block_runner(
        tmp_path, receipt_fn=heavy_attendance,
        control_fn=lambda plan: _caught_control_receipt(
            attended_hours=1.0, run_lock_hours=0.25))

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_ratio",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        k=1, allow_placeholder_commit=True)

    assert result["cycle_verdict"] == loop_mod.CYCLE_VOID
    assert result["stop_reason"] == loop_mod.STOP_RATIO_BELOW_FLOOR
    assert result["leverage"]["ratio"] == 1.0
    assert result["leverage"]["ratio_ok"] is False

    receipt = json.loads(
        (Path(tmp_path) / "cv_hall" / "c_ratio" / "cycle_receipt.json").read_text())
    assert receipt["ratio_machine_per_attended"] == 1.0
    assert receipt["ratio_ok"] is False
    assert receipt["stop_reason"] == loop_mod.STOP_RATIO_BELOW_FLOOR


def test_cycle_voids_when_no_attended_hour_was_logged(tmp_path):
    """Clause B's zero-attended case, decided rather than left to the
    arithmetic: with nothing in the attended log the ratio is undefined,
    not favourable, and the cycle reads VOID under its own stop reason.
    Reading an absent measurement as a pass is the failure FORGE-FIX-4
    closed one level down, where a watchdog input that stopped being
    readable switched its own condition off.

    Revert-verify (live, this session): return ``stop_reason: None``
    from ``leverage`` on the ``attended_hours <= 0`` branch (treat an
    unmeasured ratio as satisfied) and this fails by name, reading
    ``ALL_VOID_OR_FAIL``. Restored, re-passed.
    """
    def unattended(plan):
        return _receipt(attended_hours=0.0, run_lock_hours=0.25)

    runner = _counting_block_runner(
        receipt_fn=unattended,
        control_fn=lambda plan: _caught_control_receipt(attended_hours=0.0))

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_unattended",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        k=1, allow_placeholder_commit=True)

    assert result["cycle_verdict"] == loop_mod.CYCLE_VOID
    assert result["stop_reason"] == loop_mod.STOP_RATIO_UNMEASURED
    assert result["leverage"]["ratio"] is None
    assert result["leverage"]["attended_hours"] == 0.0
    # The blocks all ran: this is a verdict on the cycle, never a
    # refusal to launch.
    assert len(runner.calls) == 4


def test_a_validated_proposal_does_not_register_when_leverage_fails(tmp_path):
    """The leverage check sits BEFORE ``_register``, not after: a cycle
    that would have registered a MECHANISM_VALIDATED proposal on machine
    hours under the floor writes no ledger entry and queues no
    proposed-claims row. Checking only at the end of the loop would
    leave a VOID cycle that had already done the one thing its verdict
    says it may not do.

    Revert-verify (live, this session): move the ``_leverage_stop()``
    call to after the ``_register(...)`` call and this fails by name on
    the ``knob_history_receipt.json`` assertion, which becomes an
    existing file, and on ``registration is None``. Restored,
    re-passed.
    """
    def heavy_attendance(plan):
        return _receipt(attended_hours=1.0, run_lock_hours=0.25)

    runner = _counting_block_runner(
        receipt_fn=heavy_attendance,
        control_fn=lambda plan: _caught_control_receipt(
            attended_hours=1.0, run_lock_hours=0.25))

    queue_path = tmp_path / "engine" / "proposed_claims.jsonl"
    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_noreg",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path / "runs", block_runner=runner,
        reading_fn=_validating_reading, k=1,
        proposed_claims_path=queue_path, allow_placeholder_commit=True)

    assert result["cycle_verdict"] == loop_mod.CYCLE_VOID
    assert result["stop_reason"] == loop_mod.STOP_RATIO_BELOW_FLOOR
    assert result["registration"] is None
    assert not queue_path.exists()
    assert not (tmp_path / "runs" / "cv_hall" / "c_noreg"
                / "CLAIMS_ENTRY.md").exists()
    assert not (tmp_path / "runs" / "cv_hall" / "c_noreg"
                / "knob_history_receipt.json").exists()


def test_cycle_can_stop_after_the_positive_control_with_no_block_under_grant(
        tmp_path):
    """``stop_after_positive_control=True`` runs the control block and
    ends there: the runner is called exactly once, the null block and
    the matched control never launch, and the cycle receipt records
    ``blocks_under_grant: 0`` because the control is not one of the
    grant's five. The verdict is VOID with its own stop reason, so a
    reader can tell a cycle that stopped by request apart from one the
    control refused, and nothing registers on either.

    This is the mode a live grant is discharged through: the control is
    exercised inside ``forge_cycle`` on the grant's own root state
    without spending a granted block on search nobody asked for.

    Revert-verify (live, this session): delete the
    ``if stop_after_positive_control`` branch in ``forge_cycle`` and
    this fails by name on ``len(runner.calls) == 1``, reading 4, and on
    the stop-reason assertion. Restored, re-passed.
    """
    runner = _receipt_writing_block_runner(tmp_path)

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_only",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        grant_entry="CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01",
        root_state_sha="00a93d0aae5b27d2", k=1,
        stop_after_positive_control=True, allow_placeholder_commit=True)

    assert len(runner.calls) == 1
    assert runner.calls[0]["inject_wrongful_reset"] is True
    assert result["cycle_verdict"] == loop_mod.CYCLE_VOID
    assert result["stop_reason"] == loop_mod.STOP_CONTROL_ONLY
    assert result["null"] is None and result["control"] is None
    assert result["proposals"] == [] and result["registration"] is None
    # The control still had to pass on its own four fields to get here.
    assert result["positive_control"]["check"]["derived_caught"] is True
    assert result["positive_control"]["check"]["stop_reason"] is None

    receipt = json.loads(
        (Path(tmp_path) / "cv_hall" / "c_only" / "cycle_receipt.json").read_text())
    assert [b["tag"] for b in receipt["blocks"]] == \
        [loop_mod.POSITIVE_CONTROL_TAG]
    assert receipt["blocks_under_grant"] == 0
    assert receipt["blocks_under_grant_tags"] == []
    assert receipt["watchdog_trips_sum"] == 0
    assert receipt["positive_control_watchdog_trips"] == 1
    assert receipt["banked"] == []
    assert receipt["stop_reason"] == loop_mod.STOP_CONTROL_ONLY


def test_stopping_after_the_control_cannot_carry_a_control_that_failed(tmp_path):
    """The flag ends a cycle early; it never ends one that the control
    should have refused. With a dead watchdog the stop reason is still
    ``positive_control_not_caught``, not the control-only one, and the
    verdict is the control's refusal rather than a clean early stop.

    Revert-verify (live, this session): move the
    ``if stop_after_positive_control`` branch ABOVE the
    ``pc_check["stop_reason"] is not None`` branch and this fails by
    name on the stop-reason assertion, reading
    ``stopped_after_positive_control`` for a control that never caught.
    Restored, re-passed.
    """
    def dead_watchdog(plan):
        receipt = _receipt()
        receipt["positive_control"] = {
            "injected": True, "injected_done": True,
            "injected_sha": CONTROL_SHA, "root_sha_at_trip": None,
            "caught": False, "banked_from_reset": 0,
        }
        return receipt

    runner = _counting_block_runner(control_fn=dead_watchdog)

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_only_dead",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        k=1, stop_after_positive_control=True,
        allow_placeholder_commit=True)

    assert result["cycle_verdict"] == loop_mod.CYCLE_VOID
    assert result["stop_reason"] == loop_mod.STOP_CONTROL_NOT_CAUGHT
    assert result["stop_reason"] != loop_mod.STOP_CONTROL_ONLY
    assert len(runner.calls) == 1


# ---------------------------------------------------------------------
# 2026-12-17 findings: queue/entry ordering, atomic writes, commit
# validation, discard retry marking (F5, F6, F9, F14, F15)
# ---------------------------------------------------------------------

def test_register_queues_the_row_before_writing_the_entry_file(tmp_path,
                                                                 monkeypatch):
    """F5 (2026-12-17): ``_register`` appended the proposed-claims queue
    row AFTER writing ``CLAIMS_ENTRY.md``, so a crash between the two
    left an orphaned rendered entry no reader can surface -- the
    engine's landing step reads only the queue, and nothing in the tree
    scans for CLAIMS_ENTRY.md files no queue row points at. The queue
    row must land FIRST: an orphaned queue row is a durable record
    (recoverable by re-rendering from the cycle directory), an orphaned
    entry file is not recoverable by any reader.

    Corrupt: move the entry write back above the queue append -- the
    simulated crash below (patched at the entry-write helper, so it
    fires exactly between the two writes) then leaves the entry file
    written and NO queue row, failing the assertions below.
    """
    prop = {
        "kind": "arm", "arm_index": 0,
        "knobs": {"--ortho-pin-secs": 120.0, "--ortho-bias": 0.30},
        "gate": {"stage2": {"metric": "ortho_cols_improved",
                             "threshold": 8}},
        "inertness_mirror": FIXTURE_ARM.inertness_test,
    }
    gate = {"stage1": "ARMED", "stage2": "MECHANISM_VALIDATED",
            "stage3": "PREMISE_STALE", "control_crossed": False,
            "falsifier": False, "verdict": "MECHANISM_VALIDATED",
            "reason": None}
    cycle_dir = tmp_path / "runs" / "cv_hall" / "c1"
    queue_path = tmp_path / "engine" / "proposed_claims.jsonl"

    def crashing_entry_write(path, text):
        raise RuntimeError("simulated crash after the queue append")

    monkeypatch.setattr(loop_mod, "_atomic_write_text",
                        crashing_entry_write)
    with pytest.raises(RuntimeError):
        loop_mod._register(
            prop, FIXTURE_ARM, 0, gate, wall_id="cv_hall", cycle_id="c1",
            cycle_dir=cycle_dir, commit="abc1234", date="2026-09-02",
            frozen_sha256="deadbeef", proposed_claims_path=queue_path)

    # The queue row survived the crash; the entry file did not get
    # written -- the recoverable half. (In the old order the same crash
    # simulation lands after the entry write, leaving the orphaned file
    # and NO queue row -- unrecoverable.)
    lines = queue_path.read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["cycle_id"] == "c1"
    assert not (cycle_dir / "CLAIMS_ENTRY.md").exists()


def test_cycle_receipt_write_leaves_no_tmp_file_behind(tmp_path):
    """F6 (2026-12-17): the receipt writes went through bare
    ``Path.write_text``, so a crash mid-write left a truncated file
    indistinguishable from a complete shorter one. ``_atomic_write_text``
    (the play_window.py save shape: tmp + fsync + os.replace) makes the
    rename atomic, so the target only ever holds a complete document
    and no ``.tmp`` sibling survives a successful write.

    Corrupt: revert ``write_cycle_receipt`` to ``path.write_text`` --
    this still passes (the corruption is atomicity, not content), so
    the load-bearing assertion is the second one below: rename the
    ``os.replace`` call in ``_atomic_write_text`` back to a plain
    ``shutil.copy`` of the tmp file and the ``.tmp`` leftover fails it.
    """
    result = {"wall_id": "cv_hall", "cycle_id": "c_atom", "arm": "ortho",
              "cycle_verdict": "VOID", "stop_reason": "test",
              "null": None, "control": None, "proposals": [],
              "registration": None, "leverage": None}
    cycle_dir = tmp_path / "cv_hall" / "c_atom"
    path = loop_mod.write_cycle_receipt(
        result, [], cycle_dir, grant_entry=None, root_state_sha=None,
        commit="abc1234", date="2026-09-02")
    assert json.loads(path.read_text())["cycle_id"] == "c_atom"
    assert not list(cycle_dir.glob("*.tmp"))


def test_commit_validation_refuses_the_placeholder_by_default(tmp_path):
    """F14 (2026-12-17): ``commit`` defaulted to "PENDING" and reached
    cycle receipts and rendered ledger entries unvalidated -- a
    provenance anchor no mechanism ever measured, written as if it
    meant something. Both receipt sites now refuse anything that is
    not a full 40-hex sha or an explicit short sha (7-40 hex), and the
    placeholder passes only behind the explicit
    ``allow_placeholder``/``allow_placeholder_commit`` flag.

    Corrupt: return ``commit`` unvalidated from ``validate_commit`` --
    every ``pytest.raises`` below stops raising.
    """
    result = {"wall_id": "cv_hall", "cycle_id": "c_sha", "arm": "ortho",
              "cycle_verdict": "VOID", "stop_reason": "test",
              "null": None, "control": None, "proposals": [],
              "registration": None, "leverage": None}
    cycle_dir = tmp_path / "cv_hall" / "c_sha"

    # The default placeholder, unflagged: refused at the receipt site.
    with pytest.raises(ValueError):
        loop_mod.write_cycle_receipt(
            result, [], cycle_dir, grant_entry=None, root_state_sha=None,
            commit=loop_mod.COMMIT_PLACEHOLDER, date="2026-09-02")
    # A branch-name-shaped string is not an anchor either.
    with pytest.raises(ValueError):
        loop_mod.write_cycle_receipt(
            result, [], cycle_dir, grant_entry=None, root_state_sha=None,
            commit="main", date="2026-09-02")
    # Six hex chars is git's old minimum abbreviation, below the 7 the
    # check accepts; 7 and 40 both pass.
    with pytest.raises(ValueError):
        loop_mod.write_cycle_receipt(
            result, [], cycle_dir, grant_entry=None, root_state_sha=None,
            commit="abc123", date="2026-09-02")
    short = loop_mod.write_cycle_receipt(
        result, [], cycle_dir, grant_entry=None, root_state_sha=None,
        commit="abc1234", date="2026-09-02")
    assert json.loads(short.read_text())["commit"] == "abc1234"
    full = loop_mod.write_cycle_receipt(
        result, [], cycle_dir, grant_entry=None, root_state_sha=None,
        commit="a" * 40, date="2026-09-02", allow_placeholder=True)
    assert json.loads(full.read_text())["commit"] == "a" * 40
    # The placeholder, explicitly flagged, is recorded as itself --
    # visible in the receipt, never silent.
    flagged = loop_mod.write_cycle_receipt(
        result, [], cycle_dir, grant_entry=None, root_state_sha=None,
        commit=loop_mod.COMMIT_PLACEHOLDER, date="2026-09-02",
        allow_placeholder=True)
    assert json.loads(flagged.read_text())["commit"] == "PENDING"

    # The ledger-entry site refuses too, independently.
    prop = {"kind": "arm", "arm_index": 0, "knobs": {},
            "gate": {"stage2": {"metric": "m", "threshold": 8}},
            "inertness_mirror": "t"}
    gate = {"stage1": "ARMED", "stage2": "MECHANISM_VALIDATED",
            "stage3": "PREMISE_STALE", "control_crossed": False,
            "falsifier": False, "verdict": "MECHANISM_VALIDATED",
            "reason": None}
    with pytest.raises(ValueError):
        loop_mod._register(
            prop, FIXTURE_ARM, 0, gate, wall_id="cv_hall", cycle_id="c_sha2",
            cycle_dir=tmp_path / "cv_hall" / "c_sha2", commit="PENDING",
            date="2026-09-02", frozen_sha256="deadbeef",
            proposed_claims_path=tmp_path / "q.jsonl")


def test_rendered_gate_line_marks_the_mirror_presence_only(tmp_path):
    """F9 (2026-12-17): the rendered entry's gate line cited
    ``inertness_mirror=<name>`` as if the mirror had been verified, but
    the cycle's precheck is PRESENCE-ONLY -- it confirms the proposal
    carries the field and never runs the named test. A ledger reader
    must be able to tell the difference; the marker follows the
    stage3_basis precedent of naming the basis a claim stands on.

    Corrupt: drop the ``PRESENCE-ONLY`` wrapper in ``_register``'s gate
    field -- the substring assertion below fails.
    """
    prop = {
        "kind": "arm", "arm_index": 0, "knobs": {},
        "gate": {"stage2": {"metric": "m", "threshold": 8}},
        "inertness_mirror": FIXTURE_ARM.inertness_test,
    }
    gate = {"stage1": "ARMED", "stage2": "MECHANISM_VALIDATED",
            "stage3": "PREMISE_STALE", "control_crossed": False,
            "falsifier": False, "verdict": "MECHANISM_VALIDATED",
            "reason": None}
    rendered = {}
    loop_mod._register(
        prop, FIXTURE_ARM, 0, gate, wall_id="cv_hall", cycle_id="c9f",
        cycle_dir=tmp_path / "cv_hall" / "c9f", commit="abc1234",
        date="2026-12-17", frozen_sha256="deadbeef",
        proposed_claims_path=tmp_path / "q.jsonl",
        render_entry_fn=lambda entry: rendered.setdefault("text", json.dumps(
            {k: entry[k] for k in ("gate", "review")})))
    assert "inertness_mirror=PRESENCE-ONLY(" in rendered["text"]
    # The Review section carries the same admission in prose, so the
    # overclaim cannot survive in either place.
    assert "presence-checked only" in rendered["text"]


def test_discard_rows_on_a_retried_cycle_are_marked_not_reappended():
    """F15 (2026-12-17): a retried cycle (same wall/cycle/arm) used to
    re-append discard rows identical to the first attempt's except for
    ``t``, so no reader could dedupe a genuine repeat from a retry's
    copy. Cycle receipts handle a retry by overwriting; discards stay
    append-only and MARK the retry instead: ``retry: true`` plus
    ``prior_rows``, the count of prior rows with the same identity.

    Corrupt: delete the identity scan in ``_write_discard`` -- the
    ``retry``/``prior_rows`` assertions below fail on the second and
    third rows.
    """
    discards = Path(tempfile.mkdtemp()) / "cv_hall" / "c1" / "discards.jsonl"
    row = {"proposal_index": 0, "stage": "refuter",
           "reason": ["redundancy"], "rounds": 1,
           "wall_id": "cv_hall", "cycle_id": "c1", "arm": "ortho",
           "t": "2026-12-17T00:00:00+00:00"}
    loop_mod._write_discard(discards, row)
    rows = [json.loads(l) for l in discards.read_text().splitlines()]
    assert len(rows) == 1 and "retry" not in rows[0]
    # Same identity again (the retry): marked, with the prior count.
    loop_mod._write_discard(discards, dict(row, t="2026-12-17T00:01:00+00:00"))
    rows = [json.loads(l) for l in discards.read_text().splitlines()]
    assert rows[1]["retry"] is True and rows[1]["prior_rows"] == 1
    # A third attempt counts both priors, so a reader can drop exactly
    # the copies.
    loop_mod._write_discard(discards, dict(row, t="2026-12-17T00:02:00+00:00"))
    rows = [json.loads(l) for l in discards.read_text().splitlines()]
    assert rows[2]["prior_rows"] == 2
    # A different arm in the same cycle is a different identity: never
    # marked as the other arm's retry.
    loop_mod._write_discard(discards, dict(row, arm="lock"))
    rows = [json.loads(l) for l in discards.read_text().splitlines()]
    assert "retry" not in rows[3]
