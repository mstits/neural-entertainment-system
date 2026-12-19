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

from src.forge import block as block_mod  # noqa: E402
from src.forge import grant as grant_mod  # noqa: E402
from src.forge import loop as loop_mod  # noqa: E402
from src.forge import proposal as proposal_mod  # noqa: E402
from src.forge.registry import ARMS, Arm  # noqa: E402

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
    # floor. Under Clause E (2026-09-07) both columns are summed --
    # each block carries its OWN prorated share of the declaration
    # covering it -- so 0.25 machine-hours against 0.0125 attended is
    # 20:1 at any block count, where the Clause D maximum made the
    # ratio drift with the count.
    base = {"stop": "budget", "aborted": False, "watchdog_trips": 0,
            "abort_reason": None, "banked": [], "ratio_ok": False,
            "attended_hours": 0.0125, "run_lock_hours": 0.25,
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


def test_gate_reports_premise_unmeasured_not_stale():
    """``stage3_true=None`` means the extractor evaluated no premise
    clause; the gate must report PREMISE_UNMEASURED, not PREMISE_STALE
    -- STALE is a measured negative, and reporting it for a premise
    nothing was measured about is a constructed signal. Corrupt: revert
    to ``bool(pilot_reading.get("stage3_true"))`` -- a None reading
    then reports PREMISE_STALE and this fails.
    """
    proposal = _gate_proposal(threshold=8)
    pilot = {"n_obs": 5, "metric_value": 18, "stage3_true": None}
    control = {"n_obs": 5, "metric_value": 10, "stage3_true": None}
    gate = loop_mod.forge_gate(proposal, pilot, control)
    assert gate["stage3"] == "PREMISE_UNMEASURED"
    assert gate["control_crossed"] is None
    assert gate["falsifier"] is False
    assert gate["verdict"] == "MECHANISM_VALIDATED"  # stage 2 unaffected


def test_default_reading_fn_honesty(tmp_path):
    """The real-use extractor's two honesty contracts. Missing file or
    metric-less rows -> ``metric_value: None`` and
    ``stage3_true=None`` (never a fabricated 0/False); rows carrying the
    metric -> the last row's value, and stage 3 crosses iff ANY row's
    metric reaches the pre-registered threshold -- the one numeric
    clause the extractor can evaluate, with its basis named.

    Corrupt: revert _default_reading_fn to the last-row-only reversed
    tail with hardcoded ``stage3_true: False`` -- the crossing row below
    is reported as PREMISE_STALE-through-False and the metric-less file
    reports a metric_value of 0.
    """
    arm = types.SimpleNamespace(activity_counter="n_steps")

    # No file at all: nothing measured, nothing claimed.
    reading = loop_mod._default_reading_fn({}, arm=arm,
                                           prop=_gate_proposal(threshold=8),
                                           out_dir=tmp_path / "absent")
    assert reading["metric_value"] is None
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
    assert reading["metric_value"] is None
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

    # The interval rule registers no threshold, so there is no numeric
    # premise clause to evaluate. Reading it as >= 0 would cross always.
    del prop["gate"]["stage2"]["threshold"]
    reading = loop_mod._default_reading_fn({}, arm=arm, prop=prop,
                                           out_dir=progress)
    assert reading["stage3_true"] is None


def test_stage2_is_unreachable_from_the_five_committed_pilot_readings():
    """The five committed cv_hall ortho pilots (blocks 1-5) read
    ortho_cols_improved 53, 54, 53, 53, 54 -- three 53s and two 54s.
    Every ordered pairing of one reading as pilot against another as
    control tops out at delta 1 (54 vs 53, six of the twenty pairs);
    the rest land at delta 0. Against stage 2's threshold of 8
    (registry.py's ``ortho_cols_improved>=8``), stage 2 was
    arithmetically unreachable from these five readings before block 1
    even launched -- not a property of any one block's pairing.
    Corrupt: `delta >= threshold` to `delta >= threshold - 8` at
    loop.py:220 (the same corruption `test_gate_validated_only_over_
    threshold` guards) -- the effective threshold drops to 0 and every
    delta>=0 pair (14 of the 20, all but the six delta==-1 pairs) flips
    to MECHANISM_VALIDATED, failing this test. That corruption is not
    scoped to this fixture: it also fails
    test_gate_validated_only_over_threshold and
    test_gate_reports_control_crossing_as_falsifier and
    test_gate_discard_rows_also_carry_forge_void_marker, because all
    four exercise the same shared threshold check.
    """
    block_dirs = sorted(
        ROOT.glob("docs/receipts/forge/cv_hall/block[1-5]_ortho_*")
    )
    progress_paths = [d / "pilot_0" / "progress.jsonl" for d in block_dirs]
    if len(block_dirs) < 5 or not all(p.exists() for p in progress_paths):
        pytest.skip("docs/receipts/forge/cv_hall block1-5 pilot_0/progress.jsonl "
                     "receipt tree not present")

    readings = []
    for progress in progress_paths:
        last_row = json.loads(progress.read_text().splitlines()[-1])
        readings.append(last_row["ortho_cols_improved"])

    assert readings == [53, 54, 53, 53, 54]

    proposal = _gate_proposal(threshold=8)
    max_delta = 0
    for i in range(len(readings)):
        for j in range(len(readings)):
            if i == j:
                continue
            pilot = {"n_obs": 1, "metric_value": readings[i],
                      "stage3_true": False}
            control = {"n_obs": 1, "metric_value": readings[j],
                        "stage3_true": False}
            gate = loop_mod.forge_gate(proposal, pilot, control)
            max_delta = max(max_delta, abs(readings[i] - readings[j]))
            assert gate["verdict"] == "MECHANISM_FAIL", (
                f"pilot={readings[i]} control={readings[j]} -> "
                f"{gate['verdict']}"
            )
    assert max_delta == 1


# ---------------------------------------------------------------------
# forge_gate stage 2, the registered interval rule and its third verdict
# (src/forge/interval.py; spec addendum of 2026-09-08). The arithmetic
# itself is proven in tests/test_forge_interval.py; these six prove the
# gate reads it, reports it, and refuses to read anything else in its
# place.
# ---------------------------------------------------------------------

#: The grant 2 floor: 1.0 sigma_prior, 179.1 cells, 5.6425 percent of
#: the time-averaged mean. Declared in the grant's CLAIMS.md entry
#: before its first block, which is why it arrives through the frozen
#: proposal rather than as a default anywhere in the code.
DELTA_MIN_CV_HALL = 179.1446
MEAN_S_CV_HALL = 3174.9176

#: A 7-value pattern with sample mean 0; scaled by its own sample sd it
#: has sample sd exactly 1, so an arm built from it has a known mean
#: and a known within-arm sd and the pooled sigma of two such arms is
#: that sd exactly. 7 because the grant buys 7 blocks an arm.
_UNIT_BLOCKS = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
_UNIT_BLOCKS_SD = (sum(z * z for z in _UNIT_BLOCKS) / (len(_UNIT_BLOCKS) - 1)) ** 0.5


def _interval_proposal(delta_min=DELTA_MIN_CV_HALL, metric="cells_time_averaged"):
    """A proposal whose frozen stage 2 registers the interval rule."""
    return {"gate": {"stage1": "activity_counter FIRED, n_obs>0",
                      "stage2": {"metric": metric, "rule": "interval",
                                 "delta_min": delta_min,
                                 "vs": "matched_control"},
                      "stage3": ["frontier>prior_best replay-verified"]}}


def _blocks(mean, sigma=DELTA_MIN_CV_HALL):
    return [mean + sigma * (z / _UNIT_BLOCKS_SD) for z in _UNIT_BLOCKS]


def _reading(blocks, stage3_true=False):
    return {"n_obs": len(blocks), "block_values": list(blocks),
            "stage3_true": stage3_true}


def _committed_block_means():
    """S per block for the five committed cv_hall ortho pilots: the
    mean of `cells` over the block's own 17 progress rows, which is the
    design's decision statistic. Skips rather than fails when the
    committed receipt tree is not present, matching
    test_stage2_is_unreachable_from_the_five_committed_pilot_readings.
    """
    block_dirs = sorted(
        ROOT.glob("docs/receipts/forge/cv_hall/block[1-5]_ortho_*")
    )
    progress_paths = [d / "pilot_0" / "progress.jsonl" for d in block_dirs]
    if len(block_dirs) < 5 or not all(p.exists() for p in progress_paths):
        pytest.skip("docs/receipts/forge/cv_hall block1-5 pilot_0/progress.jsonl "
                     "receipt tree not present")
    means = []
    for progress in progress_paths:
        rows = [json.loads(line) for line in progress.read_text().splitlines()
                if line.strip()]
        assert len(rows) == 17, f"{progress} has {len(rows)} rows, expected 17"
        means.append(sum(row["cells"] for row in rows) / len(rows))
    return means


def test_interval_rule_reads_indeterminate_on_the_five_committed_readings():
    """The five committed blocks are one arm against a reference arm at
    the same mean (each reading reflected about it, so the mean and the
    sd are identical and the sample is not a copy). D is exactly zero
    and the interval is [-261.27, +261.27] on 8 degrees of freedom, so
    it straddles delta_min 179.14: MECHANISM_INDETERMINATE. That is the
    reading the third verdict exists for. Before it, this same data
    read MECHANISM_FAIL, which says the mechanism was ruled out by five
    blocks that in fact could not separate it from its own reference at
    a difference of zero.

    Corrupt: collapse the straddle branch into the FAIL branch (`elif
    ci_high < delta_min` becomes `else`, the pre-2026-09-08 two-valued
    rule) -- this reads MECHANISM_FAIL and fails here. The same
    corruption is invisible to the three synthetic readings below,
    because each of those sits wholly on one side of delta_min.
    """
    means = _committed_block_means()
    published = [3122.9412, 3472.6471, 3087.6471, 3187.4706, 3003.8824]
    for got, want in zip(means, published):
        assert abs(got - want) < 1e-4, f"S reads {got}, receipt gives {want}"

    mean_of_means = sum(means) / len(means)
    assert abs(mean_of_means - MEAN_S_CV_HALL) < 1e-3
    reference = [2.0 * mean_of_means - s for s in means]

    gate = loop_mod.forge_gate(_interval_proposal(), _reading(means),
                                _reading(reference))

    assert gate["stage1"] == "ARMED"
    assert gate["reason"] is None
    assert gate["stage2"] == "MECHANISM_INDETERMINATE"
    assert gate["verdict"] == "MECHANISM_INDETERMINATE"

    interval = gate["stage2_interval"]
    assert (interval["n_blocks"], interval["k_arms"], interval["df"]) == (10, 2, 8)
    assert abs(interval["d"]) < 1e-9
    assert abs(interval["sigma_pool"] - DELTA_MIN_CV_HALL) < 5e-4
    assert interval["ci_low"] < DELTA_MIN_CV_HALL < interval["ci_high"]
    assert abs(interval["half_width"] - 261.2726) < 5e-3


def test_interval_rule_validates_a_three_sigma_gap_at_seven_blocks_an_arm():
    """Seven blocks an arm, a true gap of 3 sigma: D 537.43, half-width
    208.64 on 12 degrees of freedom, interval [328.80, 746.07], wholly
    above delta_min 179.14. MECHANISM_VALIDATED.

    Corrupt: take the t multiplier at 1 degree of freedom rather than
    `n - k` (a df computed off one arm instead of the pool) -- t rises
    from 2.17881 to 12.70620, the half-width to 1216.7 cells, the
    interval to [-679.3, 1754.1], and this reads
    MECHANISM_INDETERMINATE instead of MECHANISM_VALIDATED.
    """
    pilot = _blocks(MEAN_S_CV_HALL + 3.0 * DELTA_MIN_CV_HALL)
    control = _blocks(MEAN_S_CV_HALL)

    gate = loop_mod.forge_gate(_interval_proposal(), _reading(pilot),
                                _reading(control))

    assert gate["verdict"] == "MECHANISM_VALIDATED"
    interval = gate["stage2_interval"]
    assert (interval["m_pilot"], interval["m_control"], interval["df"]) == (7, 7, 12)
    assert abs(interval["d"] - 3.0 * DELTA_MIN_CV_HALL) < 1e-9
    assert abs(interval["half_width"] - 208.6362) < 5e-3
    assert interval["ci_low"] > DELTA_MIN_CV_HALL


def test_interval_rule_fails_a_gap_of_minus_two_sigma():
    """The same seven blocks an arm with the gap the other way, minus 2
    sigma: interval [-566.93, -149.65], wholly below delta_min.
    MECHANISM_FAIL, and this is the branch that lets a grant retire an
    arm at all.

    Corrupt: drop the FAIL branch so anything not wholly above
    delta_min reads MECHANISM_INDETERMINATE -- an arm measured as
    clearly worse than its control would then never be ruled out, and
    this reads MECHANISM_INDETERMINATE instead of MECHANISM_FAIL.
    """
    pilot = _blocks(MEAN_S_CV_HALL - 2.0 * DELTA_MIN_CV_HALL)
    control = _blocks(MEAN_S_CV_HALL)

    gate = loop_mod.forge_gate(_interval_proposal(), _reading(pilot),
                                _reading(control))

    assert gate["verdict"] == "MECHANISM_FAIL"
    interval = gate["stage2_interval"]
    assert abs(interval["d"] + 2.0 * DELTA_MIN_CV_HALL) < 1e-9
    assert interval["ci_high"] < DELTA_MIN_CV_HALL
    assert abs(interval["ci_high"] + 149.6530) < 5e-3


def test_interval_rule_is_indeterminate_at_a_gap_of_exactly_delta_min():
    """A true gap of exactly delta_min: D 179.1446, interval
    [-29.49, 387.78], which straddles delta_min because half of it lies
    below by construction. MECHANISM_INDETERMINATE, at every block
    count and not only this one. That is the design's own 0.025 result
    (`design-r2.md` section 1): the power of this rule at a gap of
    exactly delta_min is the size of the test at its own null, 2.5
    percent, for m 7 and for m 1000 alike, so no budget buys
    MECHANISM_VALIDATED here and the grant must not promise one.

    Corrupt: compare the point estimate against the floor and skip the
    interval (`d > delta_min` -> VALIDATED, `d < delta_min` -> FAIL) --
    a gap of exactly delta_min reads MECHANISM_FAIL, and a gap one cell
    over reads MECHANISM_VALIDATED off a single block-pair difference
    with no interval anywhere in it. This test reads MECHANISM_FAIL
    instead of MECHANISM_INDETERMINATE and fails.
    """
    pilot = _blocks(MEAN_S_CV_HALL + DELTA_MIN_CV_HALL)
    control = _blocks(MEAN_S_CV_HALL)

    gate = loop_mod.forge_gate(_interval_proposal(), _reading(pilot),
                                _reading(control))

    assert gate["verdict"] == "MECHANISM_INDETERMINATE"
    interval = gate["stage2_interval"]
    assert abs(interval["d"] - DELTA_MIN_CV_HALL) < 1e-9
    assert interval["ci_low"] < DELTA_MIN_CV_HALL < interval["ci_high"]
    assert abs(interval["ci_low"] + 29.4916) < 5e-3


def test_interval_rule_voids_a_block_whose_metric_was_never_emitted():
    """The BL-2 absent-metric reading (commit 8bda65b) on the block
    series: one block whose progress rows never carried the metric key
    arrives as a None among the block values, and the gate VOIDs naming
    which arm it was, rather than averaging the None away or scoring
    the arm on the blocks that did emit.

    Corrupt: drop the None scan over `block_values` -- `_as_blocks`
    still refuses the value, so the gate still VOIDs, but the reason
    degrades from PILOT_METRIC_ABSENT to INTERVAL_INPUT_INVALID and
    the receipt can no longer say which arm could not emit the metric.
    This test asserts the reason, not only the verdict, and fails.
    """
    proposal = _interval_proposal()
    control = _reading(_blocks(MEAN_S_CV_HALL))

    pilot_blocks = _blocks(MEAN_S_CV_HALL + 3.0 * DELTA_MIN_CV_HALL)
    pilot_blocks[2] = None
    gate = loop_mod.forge_gate(proposal, _reading(pilot_blocks), control)
    assert gate["verdict"] == "VOID"
    assert gate["stage2"] is None
    assert gate["reason"] == "PILOT_METRIC_ABSENT"

    control_blocks = _blocks(MEAN_S_CV_HALL)
    control_blocks[0] = None
    gate = loop_mod.forge_gate(
        proposal, _reading(_blocks(MEAN_S_CV_HALL + 3.0 * DELTA_MIN_CV_HALL)),
        _reading(control_blocks))
    assert gate["verdict"] == "VOID"
    assert gate["reason"] == "CONTROL_METRIC_ABSENT"


def test_a_proposal_registering_delta_min_never_falls_back_to_the_threshold():
    """A proposal frozen under the interval rule, handed the scalar
    readings the threshold rule takes: VOID, naming the arm whose block
    series is missing. A proposal is judged by the rule it registered
    before its pilot or it is not judged at all.

    Corrupt: fall back to the threshold rule when `block_values` is
    absent -- these readings (pilot 100, control 10, no threshold
    registered so it defaults to 0) read MECHANISM_VALIDATED off a
    delta of 90 that the registered rule never asked for, and this
    fails.
    """
    proposal = _interval_proposal()
    pilot = {"n_obs": 5, "metric_value": 100, "stage3_true": False}
    control = {"n_obs": 5, "metric_value": 10, "stage3_true": False}

    gate = loop_mod.forge_gate(proposal, pilot, control)

    assert gate["verdict"] == "VOID"
    assert gate["stage2"] is None
    assert gate["reason"] == "PILOT_BLOCK_VALUES_ABSENT"
    assert "stage2_interval" not in gate

    # The pool is the grant's arms, not the pair: a third arm handed in
    # with no block series is the same refusal, under its own reason.
    gate = loop_mod.forge_gate(
        proposal, _reading(_blocks(MEAN_S_CV_HALL + 3.0 * DELTA_MIN_CV_HALL)),
        _reading(_blocks(MEAN_S_CV_HALL)),
        pooled_readings=[_reading(_blocks(MEAN_S_CV_HALL)), control])
    assert gate["verdict"] == "VOID"
    assert gate["reason"] == "POOLED_BLOCK_VALUES_ABSENT"


def test_a_registered_pool_arm_reaches_the_interval_rule_through_its_own_proposal():
    """End to end across the seam the grant 2 pieces met at. The
    registry's `ortho` entry (`gate_fn="cells>=179.1"`) becomes, through
    `proposal.design_proposals`, a frozen stage 2 registering the
    interval rule with delta_min 179.1, and `forge_gate` reads that
    proposal under the interval rule: a 3 sigma gap over 7 blocks an arm
    is MECHANISM_VALIDATED with `stage2_interval["delta_min"]` 179.1,
    and the same proposal handed scalar readings is VOID at
    PILOT_BLOCK_VALUES_ABSENT rather than an end-of-block `cells` delta
    against 179.1, a comparison the grant never registered. An arm whose
    metric is outside `registry.INTERVAL_GATE_METRICS` (this file's own
    FIXTURE_ARM, `ortho_cols_improved>=8`) still designs a threshold-rule
    proposal and still reads the threshold rule.

    Corrupt: make `registry.gate_rule` return the threshold rule for
    every metric -- the designed proposal carries `threshold: 179.1` and
    no `delta_min`, the block readings' missing `metric_value` coerces
    to a delta of 0 under the threshold rule, and the first verdict
    reads MECHANISM_FAIL instead of MECHANISM_VALIDATED.
    """
    ortho = ARMS[0]
    assert ortho.name == "ortho" and ortho.gate_fn == "cells>=179.1"
    prop = proposal_mod.design_proposals(BUNDLE, ortho, 0, "cv_hall", k=1,
                                         budget=BUDGET)[0]
    stage2 = prop["gate"]["stage2"]
    assert stage2["rule"] == loop_mod.STAGE2_RULE_INTERVAL
    assert stage2["delta_min"] == 179.1
    assert "threshold" not in stage2
    assert proposal_mod.refute_proposal(prop, budget=BUDGET)["rejected"] is False

    pilot = _reading(_blocks(MEAN_S_CV_HALL + 3.0 * DELTA_MIN_CV_HALL))
    control = _reading(_blocks(MEAN_S_CV_HALL))
    gate = loop_mod.forge_gate(prop, pilot, control)
    assert gate["verdict"] == "MECHANISM_VALIDATED"
    assert gate["stage2_interval"]["delta_min"] == 179.1
    assert gate["stage2_interval"]["ci_low"] > 179.1

    scalar_pilot = {"n_obs": 5, "metric_value": 4800, "stage3_true": False}
    scalar_control = {"n_obs": 5, "metric_value": 4200, "stage3_true": False}
    gate = loop_mod.forge_gate(prop, scalar_pilot, scalar_control)
    assert gate["verdict"] == "VOID"
    assert gate["reason"] == "PILOT_BLOCK_VALUES_ABSENT"

    # The null candidate for the same arm registers the same rule and
    # still reads VOID at stage 1 on an inert counter, as it must.
    null = proposal_mod.null_candidate(ortho, "cv_hall", BUDGET)
    assert null["gate"]["stage2"]["rule"] == loop_mod.STAGE2_RULE_INTERVAL
    inert = {"n_obs": 0, "block_values": _blocks(MEAN_S_CV_HALL),
             "stage3_true": False}
    assert loop_mod.forge_gate(null, inert, inert)["verdict"] == "VOID"

    # A metric outside the interval set keeps the threshold rule.
    threshold_prop = proposal_mod.design_proposals(
        BUNDLE, FIXTURE_ARM, 0, "cv_hall", k=1, budget=BUDGET)[0]
    assert threshold_prop["gate"]["stage2"] == {
        "metric": "ortho_cols_improved", "threshold": 8.0,
        "vs": "matched_control"}
    gate = loop_mod.forge_gate(threshold_prop, scalar_pilot, scalar_control)
    assert gate["verdict"] == "MECHANISM_VALIDATED"
    assert "stage2_interval" not in gate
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

    Attended hours are summed across blocks under Clause E (spec
    addendum of 2026-09-07): each block carries its own prorated share
    of the declaration covering it, and the shares of one declaration
    add back up to the minutes declared.

    Revert-verify (live, this session): make ``forge_cycle``'s
    ``_finish`` return ``result`` without calling
    ``write_cycle_receipt`` and this fails by name on the first
    assertion -- the file does not exist. Second corruption: sum the
    blocks' attended hours instead of taking the max, and the
    ``attended_hours == 0.05`` assertion fails at 0.0125 -- one block's
    share standing in for four. Both restored, re-passed.
    """
    runner = _receipt_writing_block_runner(tmp_path)

    def inert_reading(receipt, *, arm, prop, out_dir):
        return {"n_obs": 0, "metric_value": 0, "stage3_true": False}

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_receipt",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=inert_reading,
        grant_entry="CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01",
        grant_blocks_allowed=5,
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
    assert receipt["attended_hours"] == 0.05      # four shares, summed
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
    assert pilot["receipt"]["attended_hours"] == 0.0125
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


def test_default_reading_fn_returns_none_when_progress_row_lacks_the_metric_key(
    tmp_path,
):
    """A progress.jsonl row that never carried the metric key -- the
    shape of every row in
    docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/
    positive_control/progress.jsonl (2 rows, `grep -c ortho` returns 0,
    because the positive control's config never lights the ortho knob)
    -- must read metric_value None, not 0. Corrupt: restore
    `row.get(metric_name, 0)` in place of the None branch at
    loop.py:318 -- metric_value reads 0 for a row that never logged the
    key, indistinguishable from a row that logged it at zero, failing
    this test.
    """
    progress = tmp_path / "progress.jsonl"
    progress.write_text(
        json.dumps({"schema_version": 1, "elapsed_s": 60, "cells": 611}) + "\n"
        + json.dumps({"schema_version": 1, "elapsed_s": 61, "cells": 629}) + "\n"
    )
    prop = _gate_proposal(metric="ortho_cols_improved")

    reading = loop_mod._default_reading_fn(
        {}, arm=FIXTURE_ARM, prop=prop, out_dir=tmp_path
    )

    assert reading["metric_value"] is None


def test_gate_voids_a_control_that_cannot_emit_the_metric(tmp_path):
    """A control reading built (via `_default_reading_fn`) from a
    progress row lacking the metric key must VOID the gate, not read as
    a zero-metric control the pilot beats. Corrupt: drop the None check
    ahead of the `or 0` coercion in `forge_gate` (loop.py:217-218) --
    the control's metric_value None folds to 0, delta becomes
    100 - 0 = 100 >= threshold 8, and this reads MECHANISM_VALIDATED
    instead of VOID, failing this test.
    """
    progress = tmp_path / "progress.jsonl"
    progress.write_text(
        json.dumps({"schema_version": 1, "elapsed_s": 60, "cells": 611}) + "\n"
        + json.dumps({"schema_version": 1, "elapsed_s": 61, "cells": 629}) + "\n"
    )
    prop = _gate_proposal(threshold=8, metric="ortho_cols_improved")
    control = loop_mod._default_reading_fn(
        {}, arm=FIXTURE_ARM, prop=prop, out_dir=tmp_path
    )
    pilot = {"n_obs": 5, "metric_value": 100, "stage3_true": False}

    gate = loop_mod.forge_gate(prop, pilot, control)

    assert gate["verdict"] == "VOID"
    assert gate["stage2"] is None
    assert gate["reason"] == "CONTROL_METRIC_ABSENT"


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
        grant_blocks_allowed=5,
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
        grant_blocks_allowed=5,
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
        return _receipt(attended_hours=0.25, run_lock_hours=0.25)

    runner = _receipt_writing_block_runner(
        tmp_path, receipt_fn=heavy_attendance,
        control_fn=lambda plan: _caught_control_receipt(
            attended_hours=0.25, run_lock_hours=0.25))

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


def test_leverage_reads_the_declaration_written_after_the_blocks(tmp_path):
    """Clause E (Matthew's ruling of 2026-09-04 09:30, spec addendum of
    2026-09-07), at the cycle level. A live block's receipt is written
    before anyone has reviewed the batch, so it reads unreviewed; the
    declaration lands afterwards, and ``leverage`` takes the reading
    from the log rather than from the receipts.

    Four twenty-minute blocks under one ten-minute declaration:
    1.3332 machine-hours over 0.1667 attended hours is 8.0, clear of the
    6.0 floor. Without the declaration the same four read
    ``leverage_ratio_unmeasured`` and Clause B reads that VOID -- an
    unreviewed block is not a free one, and the cycle names which
    blocks want a review.

    The ratio is 7.9976 rather than exactly 8.0 because the block
    receipts round their hours to four places and this reads them back;
    a block's own reading, taken from the unrounded index, is 8.0 on
    the nose (``tests/test_forge_block.py::
    test_one_declaration_over_four_blocks_reads_eight_to_one``).

    Revert-verify (live, this session): delete the ``attended_log``
    lookup in ``leverage`` so an unreviewed receipt stays unreviewed,
    and this fails by name at ``ratio_ok is True``, reading
    ``leverage_ratio_unmeasured`` after the declaration lands.
    Restored, re-passed.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    blocks = []
    for i in range(4):
        block_id = f"c_lev-pilot_{i}"
        block_mod.append_block_index(
            index, block=block_id, run_lock_hours=1200.0 / 3600.0,
            grant_entry="CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01")
        blocks.append((f"pilot_{i}", _receipt(
            cycle_id=block_id, attended_hours=None, run_lock_hours=0.3333,
            ratio_reason=block_mod.RATIO_REASON_NO_DECLARATION)))

    unreviewed = loop_mod.leverage(blocks, attended_log=log,
                                   block_index=index)
    assert unreviewed["attended_hours"] is None
    assert unreviewed["ratio"] is None
    assert unreviewed["ratio_ok"] is False
    assert unreviewed["ratio_reason"] == block_mod.RATIO_REASON_NO_DECLARATION
    assert unreviewed["unreviewed_blocks"] == [f"pilot_{i}" for i in range(4)]
    assert unreviewed["stop_reason"] == loop_mod.STOP_RATIO_UNMEASURED
    # The machine hours are reported either way: what is missing is the
    # review, not the run.
    assert unreviewed["run_lock_hours"] == 1.3332

    block_mod.append_attended(
        log, author="matthew", minutes=10.0, source="declared",
        covers=[f"c_lev-pilot_{i}" for i in range(4)], block_index=index)

    reviewed = loop_mod.leverage(blocks, attended_log=log, block_index=index)
    assert reviewed["attended_hours"] == 0.1667
    assert reviewed["run_lock_hours"] == 1.3332
    assert reviewed["ratio"] == pytest.approx(8.0, rel=1e-3)
    assert reviewed["ratio_ok"] is True
    assert reviewed["ratio_reason"] is None
    assert reviewed["unreviewed_blocks"] == []
    assert reviewed["stop_reason"] is None


def test_a_machine_written_declaration_does_not_unlock_leverage(tmp_path):
    """BL-5 (Matthew's ruling of 2026-09-08 09:30): the same four
    twenty-minute blocks as
    ``test_leverage_reads_the_declaration_written_after_the_blocks``,
    but the ten-minute declaration covering them is ``writer="machine"``
    rather than a person's. Where a human declaration takes the cycle
    from unreviewed to ``ratio_ok`` True at 8.0, an identical
    machine-written one leaves it exactly where it started: unreviewed,
    ``leverage_ratio_unmeasured``, every block named in
    ``unreviewed_blocks``. Machine hours went up by the same real number
    either way; only the human declaration is a review.

    This is the live BL-5 ledger fix in miniature: appending a
    machine-marked row over an already-run batch must not read as
    review, which is the one thing that would let a validated proposal
    register on the strength of a declaration nobody stood behind.

    Revert-verify (live, this session): pass ``writer=None`` where this
    test passes ``writer=block_mod.ATTENDED_WRITER_MACHINE`` below and
    this fails by name -- ``ratio_ok`` reads True at 8.0 instead of
    unreviewed, reproducing the reviewed half of the sibling test.
    Restored, re-passed.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    blocks = []
    for i in range(4):
        block_id = f"c_mach-pilot_{i}"
        block_mod.append_block_index(
            index, block=block_id, run_lock_hours=1200.0 / 3600.0,
            grant_entry="CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01")
        blocks.append((f"pilot_{i}", _receipt(
            cycle_id=block_id, attended_hours=None, run_lock_hours=0.3333,
            ratio_reason=block_mod.RATIO_REASON_NO_DECLARATION)))

    block_mod.append_attended(
        log, author="orchestrator", minutes=10.0, source="measured",
        covers=[f"c_mach-pilot_{i}" for i in range(4)], block_index=index,
        writer=block_mod.ATTENDED_WRITER_MACHINE)

    result = loop_mod.leverage(blocks, attended_log=log, block_index=index)
    assert result["attended_hours"] is None
    assert result["ratio"] is None
    assert result["ratio_ok"] is False
    assert result["ratio_reason"] == block_mod.RATIO_REASON_NO_DECLARATION
    assert result["unreviewed_blocks"] == [f"pilot_{i}" for i in range(4)]
    assert result["stop_reason"] == loop_mod.STOP_RATIO_UNMEASURED
    # The machine hours are real either way -- what the row failed to
    # buy is the review, not the run.
    assert result["run_lock_hours"] == 1.3332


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
        grant_blocks_allowed=5,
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
    # Nor is the same cycle's next discarded proposal a retry.
    loop_mod._write_discard(discards, dict(row, proposal_index=1))
    rows = [json.loads(l) for l in discards.read_text().splitlines()]
    assert "retry" not in rows[4]


# ---------------------------------------------------------------------
# The grant's block ceiling at the cycle level (PROPOSAL.md line 8 of
# the second cv_hall grant). ``run_block``'s own ceiling is the one that
# binds per block -- tests/test_forge_block.py owns that -- and these
# two prove the cycle refuses before it spends a positive control
# finding out.
# ---------------------------------------------------------------------

CV_HALL_GRANT = "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01"


def _spend_grant(wall_dir: Path, grant_entry: str, blocks: int) -> None:
    """``blocks`` cycle receipts under ``wall_dir``, one granted block
    each: the shape ``src/forge/grant.py::blocks_spent_under_grant``
    sums, and the shape ``write_cycle_receipt`` writes."""
    wall_dir.mkdir(parents=True, exist_ok=True)
    for i in range(blocks):
        cycle = wall_dir / f"spent{i + 1:02d}"
        cycle.mkdir(parents=True, exist_ok=True)
        (cycle / "cycle_receipt.json").write_text(json.dumps({
            "grant_entry": grant_entry, "blocks_under_grant": 1}))


def test_a_cycle_under_a_spent_grant_launches_nothing_at_all(tmp_path):
    """A grant with no room left costs no machine time. The positive
    control runs before every under-grant block and is exempt from the
    ceiling, so without this cycle-level check a cycle under a spent
    grant would still burn a control block to discover it had none.

    Five blocks already spent of five allowed: VOID at
    ``grant_blocks_exhausted``, ``runner.calls`` empty, and the refusal
    is still a receipted cycle naming what it refused against.

    Revert-verify: delete the ceiling block in ``forge_cycle`` -- the
    cycle then runs its control and its null, ``runner.calls`` is
    non-empty and ``stop_reason`` is not ``grant_blocks_exhausted``.
    """
    runner = _counting_block_runner()
    _spend_grant(Path(tmp_path) / "cv_hall", CV_HALL_GRANT, 5)

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_spent",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        grant_entry=CV_HALL_GRANT, grant_blocks_allowed=5,
        root_state_sha="00a93d0aae5b27d2", k=1,
        allow_placeholder_commit=True)

    assert result["cycle_verdict"] == loop_mod.CYCLE_VOID
    assert result["stop_reason"] == loop_mod.STOP_GRANT_EXHAUSTED
    assert runner.calls == []
    assert result["grant_ceiling"]["allowed"] == 5
    assert result["grant_ceiling"]["spent"] == 5
    assert result["grant_ceiling"]["refused"] is True

    receipt = json.loads(Path(result["cycle_receipt_path"]).read_text())
    assert receipt["grant_ceiling"]["refused"] is True
    assert receipt["blocks_under_grant"] == 0

    # Anti-vacuity: four spent of five leaves room, and the same cycle
    # runs. A check that refused every cycle would pass the half above.
    runner2 = _counting_block_runner()
    _room = Path(tmp_path) / "room"
    _spend_grant(_room / "cv_hall", CV_HALL_GRANT, 4)
    result2 = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_room",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=_room, block_runner=runner2, reading_fn=_inert_reading,
        grant_entry=CV_HALL_GRANT, grant_blocks_allowed=5,
        root_state_sha="00a93d0aae5b27d2", k=1,
        allow_placeholder_commit=True)

    assert result2["stop_reason"] != loop_mod.STOP_GRANT_EXHAUSTED
    assert runner2.calls, "a grant with room left must still run its blocks"
    assert result2["grant_ceiling"]["spent"] == 4
    assert result2["grant_ceiling"]["refused"] is False


def test_a_cycle_naming_a_grant_with_no_block_count_refuses(tmp_path):
    """``grant_blocks_allowed`` is required whenever ``grant_entry`` is
    set. The alternative is a cycle running under a grant whose size
    nothing in the process knows, which is the first grant's arrangement
    exactly: "at most 5 blocks" at CLAIMS.md:999 and nowhere in code.

    Revert-verify: default the parameter (``grant_blocks_allowed: int =
    21``) on ``forge_cycle`` -- the cycle runs, ``runner.calls`` is
    non-empty and ``stop_reason`` is not ``grant_ceiling_unset``.
    """
    runner = _counting_block_runner()

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_unset",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        grant_entry=CV_HALL_GRANT,
        root_state_sha="00a93d0aae5b27d2", k=1,
        allow_placeholder_commit=True)

    assert result["cycle_verdict"] == loop_mod.CYCLE_VOID
    assert result["stop_reason"] == loop_mod.STOP_GRANT_CEILING_UNSET
    assert runner.calls == []
    assert result["grant_ceiling"]["allowed"] is None
    assert Path(result["cycle_receipt_path"]).exists()


def test_every_plan_a_cycle_builds_carries_the_grants_block_ceiling(tmp_path):
    """``run_block`` refuses a plan that names a grant with no block
    count, so a cycle that did not carry the ceiling into its plans
    would have every one of its blocks refused. Each plan also carries
    the blocks this cycle has already launched under the grant, which
    is the spend no cycle receipt can show yet: the control is not one
    of them, the null is the first, and the pilot is the third.

    Revert-verify: drop ``**_grant_plan_kwargs()`` from the pilot's
    ``_default_block_plan`` call -- the pilot plan's
    ``grant_blocks_allowed`` reads None and this fails by name.
    """
    runner = _counting_block_runner()

    loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_plans",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        grant_entry=CV_HALL_GRANT, grant_blocks_allowed=5,
        root_state_sha="00a93d0aae5b27d2", k=1,
        allow_placeholder_commit=True)

    assert [p["cycle_id"].rsplit("-", 1)[-1] for p in runner.calls] == [
        "positive_control", "null", "control", "pilot_0"]
    for plan in runner.calls:
        assert plan["grant_blocks_allowed"] == 5
        assert plan["grant_wall_dir"] == str(Path(tmp_path) / "cv_hall")
    # The control counts nothing; each later block counts the ones
    # before it, control excluded.
    assert [p["grant_blocks_in_flight"] for p in runner.calls] == [0, 0, 1, 2]


# ---------------------------------------------------------------------
# A cycle that raises still writes the receipt its own spend is counted
# from (unattended charter of 2026-09-08, risk 8). ``_finish`` writes
# the cycle receipt on every ``return`` out of ``forge_cycle`` and used
# to write none on a ``raise``, and that receipt is the only thing
# ``grant.py::blocks_spent_under_grant`` counts.
# ---------------------------------------------------------------------

def test_a_raising_cycle_still_writes_the_receipt_the_ceiling_counts(tmp_path):
    """A granted block ran and then the cycle raised: the receipt is on
    disk, reads VOID at ``exception:FrozenProposalError``, counts that
    block as spend, and the exception still reaches the caller.

    The raise is injected through ``reading_fn`` because that is the one
    point inside the body a test reaches without mutating a frozen
    proposal. The guard does not look at the type, and the class raised
    here is the one three of the four real sites raise (the three
    ``verify_frozen`` checks; the fourth is the ``VocabularyViolation``
    ``render_entry`` raises out of ``_register``). That those sites fire
    at all is not this test's business:
    ``test_freeze_verify_raises_on_mutation_during_pilot`` and
    ``test_null_candidate_freeze_verify_raises_on_mutation`` already pin
    two of them.

    Corruptions this distinguishes:

    - Delete the ``except BaseException`` guard from ``forge_cycle``
      (the state before this change): no ``cycle_receipt.json`` is
      written at all, so ``path.exists()`` fails, and
      ``blocks_spent_under_grant`` reads 0 with a block already run,
      which is the overrun risk 8 names.
    - Keep the guard and drop the ``raise`` that closes it: the cycle
      returns its VOID result instead of propagating, and
      ``pytest.raises`` fails.
    - Keep the guard and write a fixed stop reason instead of the
      prefix plus the exception's class name: the ``stop_reason``
      assertion fails on the string.
    - Have the handler write the receipt itself, with an empty block
      list, instead of calling ``_finish``: the file exists and the stop
      reason reads right, but the tag assertion reads ``[]`` and
      ``blocks_spent_under_grant`` still reads 0. That is the same
      invisible spend with a receipt sitting on top of it.
    """
    runner = _receipt_writing_block_runner(tmp_path)

    def reading_fn_that_raises(receipt, *, arm, prop, out_dir):
        raise proposal_mod.FrozenProposalError(
            "the reading function refused this block")

    with pytest.raises(proposal_mod.FrozenProposalError,
                       match="the reading function refused this block"):
        loop_mod.forge_cycle(
            "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_raise",
            budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
            out_base=tmp_path, block_runner=runner,
            reading_fn=reading_fn_that_raises,
            grant_entry=CV_HALL_GRANT, grant_blocks_allowed=5,
            root_state_sha="00a93d0aae5b27d2", k=1, commit="a61039c",
            date="2026-09-08")

    # The control and the null block ran, and nothing after them: the
    # first reading taken is the null's, and it raised.
    assert [p["cycle_id"].rsplit("-", 1)[-1] for p in runner.calls] == [
        "positive_control", "null"]

    path = Path(tmp_path) / "cv_hall" / "c_raise" / "cycle_receipt.json"
    assert path.exists(), ("the cycle raised after a block ran and "
                            "left no receipt")
    receipt = json.loads(path.read_text())

    assert receipt["cycle_verdict"] == loop_mod.CYCLE_VOID
    assert receipt["stop_reason"] == "exception:FrozenProposalError"
    assert [b["tag"] for b in receipt["blocks"]] == [
        "positive_control", "null"]
    assert receipt["blocks_under_grant"] == 1   # the null; not the control
    assert receipt["registration"] is None

    # What the receipt is for: the ceiling can now see the block that
    # ran. Read through grant.py itself, not off the field above.
    assert grant_mod.blocks_spent_under_grant(
        Path(tmp_path) / "cv_hall", CV_HALL_GRANT) == 1


def test_a_clean_cycles_receipt_keeps_its_shape_and_its_own_stop_reason(
        tmp_path):
    """The guard is invisible to a cycle that does not raise: the same
    33 receipt keys, the cycle's own verdict and stop reason, and the
    ordinary spend.

    Corruptions this distinguishes:

    - Write the receipt from a bare ``finally`` rather than an
      ``except``: on a clean return no exception is in flight,
      ``type(None).__name__`` is ``NoneType``, and the second
      ``_finish`` rewrites the file with ``stop_reason:
      "exception:NoneType"`` over the verdict the cycle actually
      reached. The ``stop_reason`` and ``cycle_verdict`` assertions
      fail.
    - Have the guard record itself in the receipt (an ``exception`` or
      a ``traceback`` key): the key-set assertion fails. Landed cycle
      receipts are read against a fixed shape, so a key that appears
      only after a crash is a shape change whether or not it is empty.

    The spend assertion is the clean-path reading that the raising
    test's ``== 1`` is read against: the same call, on a cycle that ran
    three granted blocks and returned normally.
    """
    runner = _receipt_writing_block_runner(tmp_path)

    result = loop_mod.forge_cycle(
        "cv_hall", BUNDLE, [FIXTURE_ARM], 0, cycle_id="c_clean",
        budget=BUDGET, cmd_prefix=["python3", "fixture.py"],
        out_base=tmp_path, block_runner=runner, reading_fn=_inert_reading,
        grant_entry=CV_HALL_GRANT, grant_blocks_allowed=5,
        root_state_sha="00a93d0aae5b27d2", k=1, commit="a61039c",
        date="2026-09-08")

    path = Path(tmp_path) / "cv_hall" / "c_clean" / "cycle_receipt.json"
    assert result["cycle_receipt_path"] == str(path)
    receipt = json.loads(path.read_text())

    assert receipt["cycle_verdict"] == loop_mod.CYCLE_ALL_VOID_OR_FAIL
    assert receipt["stop_reason"] == "all_proposals_void_or_fail"

    assert sorted(receipt) == [
        "arm",
        "attended_hours",
        "attended_sources",
        "banked",
        "block_receipt_paths",
        "blocks",
        "blocks_under_grant",
        "blocks_under_grant_tags",
        "commit",
        "control_stop",
        "cycle_id",
        "cycle_verdict",
        "date",
        "fabricated_clears_unretracted",
        "grant_ceiling",
        "grant_entry",
        "null_gate",
        "positive_control",
        "positive_control_block",
        "positive_control_watchdog_trips",
        "proposals",
        "ratio_machine_per_attended",
        "ratio_ok",
        "ratio_reason",
        "registration",
        "root_state_sha",
        "run_lock_hours",
        "stop_reason",
        "unreviewed_blocks",
        "wall_id",
        "watchdog_trips_sum",
        "watchdog_trips_sum_all_blocks",
        "written",
    ]

    assert receipt["blocks_under_grant"] == 3
    assert grant_mod.blocks_spent_under_grant(
        Path(tmp_path) / "cv_hall", CV_HALL_GRANT) == 3


class InjectedKill(BaseException):
    """Stands in for SIGKILL landing in the middle of a receipt write."""


def test_cycle_receipt_killed_mid_write_is_never_half_on_disk(
        tmp_path, monkeypatch):
    """BL-64. ``cycle_receipt.json`` is what ``blocks_spent_under_grant``
    reads through ``json.loads`` with nothing catching a torn file, so
    the write lands by temp file plus ``os.replace``: a kill in the
    middle of the write leaves either the previous whole receipt or
    nothing, never a half-written one.

    Revert-verify: put ``path.write_text(...)`` back in
    ``write_cycle_receipt`` and the first kill leaves a half-written
    ``cycle_receipt.json`` on disk, and the second leaves one
    ``json.loads`` refuses.
    """
    real = Path.write_text
    torn = []

    def half_then_die(self, data, *args, **kwargs):
        real(self, data[: len(data) // 2], *args, **kwargs)
        torn.append(Path(self))
        raise InjectedKill(f"killed mid-write of {self}")

    cycle_dir = tmp_path / "cv_hall" / "c_torn"
    path = cycle_dir / loop_mod.CYCLE_RECEIPT_NAME
    kwargs = dict(grant_entry=CV_HALL_GRANT, root_state_sha="00a93d0aae5b27d2",
                  commit="3e21b65", date="2026-09-13")

    monkeypatch.setattr(Path, "write_text", half_then_die)
    with pytest.raises(InjectedKill):
        loop_mod.write_cycle_receipt({"cycle_id": "c_torn"}, [], cycle_dir,
                                     **kwargs)
    assert torn and torn[0].parent == cycle_dir and torn[0] != path, (
        "the kill did not land in a temp file beside the receipt")
    assert not path.exists(), "a half-written cycle receipt is on disk"
    monkeypatch.undo()

    assert loop_mod.write_cycle_receipt(
        {"cycle_id": "c_torn"}, [], cycle_dir, **kwargs) == path
    before = json.loads(path.read_text())
    assert before["cycle_id"] == "c_torn"
    assert grant_mod.blocks_spent_under_grant(
        tmp_path / "cv_hall", CV_HALL_GRANT) == 0

    torn.clear()
    monkeypatch.setattr(Path, "write_text", half_then_die)
    with pytest.raises(InjectedKill):
        loop_mod.write_cycle_receipt({"cycle_id": "c_rewritten"}, [],
                                     cycle_dir, **kwargs)
    assert torn and torn[0] != path
    assert json.loads(path.read_text()) == before, (
        "a torn rewrite reached the receipt a reader opens")
    assert grant_mod.blocks_spent_under_grant(
        tmp_path / "cv_hall", CV_HALL_GRANT) == 0
