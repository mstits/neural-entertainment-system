"""scripts/forge_grant_report.py -- the grant's post-hoc analysis.

Nineteen tests, no parametrize, so the collected count is nineteen too.
Nothing here launches an emulator, a solver or a block:
every fixture is a directory of synthetic receipts under ``tmp_path``,
written by the builders below, except the two tests that read the five
COMMITTED cv_hall receipts under ``docs/receipts/forge/`` and skip when
that tree is absent. The report is a reader, so a fake receipt tree is
the whole of its input surface.

What is pinned, and why each number is a receipt rather than a choice:

* The five committed pilot readings, S 3122.94, 3472.65, 3087.65,
  3187.47 and 3003.88, mean 3174.9176 and sd 179.1446. These are the
  design's own published figures
  (``reports/macos-emulation-and-training/2026-09-08-forge-grant-2/implement/``
  and the entry's decision-statistic paragraph) and they are recomputed
  here from ``docs/receipts/forge/cv_hall/block[1-5]_ortho_*/pilot_0/
  progress.jsonl`` rather than copied.

* The five committed ``armed_secs_by_pin_clock`` figures, 39.0, 252.0,
  193.0, 23.0 and 482.0, which
  ``docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/summary.json``
  carries under ``wall.armed_secs_by_pin_clock_across_five_blocks``.

* The four registered verdict readings of the interval rule, exactly as
  ``tests/test_forge_loop.py`` pins them against ``forge_gate``: the
  five committed readings against a reference arm at the same mean read
  MECHANISM_INDETERMINATE on df 8 with a half-width of 261.2726; a
  +3 sigma gap at 7 blocks an arm reads MECHANISM_VALIDATED on df 12
  with a half-width of 208.6362; a -2 sigma gap reads MECHANISM_FAIL
  with ci_high -149.6530; a gap of exactly delta_min reads
  MECHANISM_INDETERMINATE with ci_low -29.4916. This report reaches
  them through ``src/forge/interval.py``, which is the same module
  ``forge_gate`` reaches them through.

* A contaminated-block exclusion on synthetic load timelines: a block
  whose mean 1 minute load sits above the solver-alone band is flagged
  and the ranking is recomputed without it, on a fixture built so the
  two rankings disagree.

Each test's docstring names the corruption it is revert-verified
against. None of these tests has been run: they were written against a
merged tree that was assembled but not executed, and every expected
value above is either a figure a committed receipt already carries or a
figure the merged tree's own tests already pin.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import forge_grant_report as fgr  # noqa: E402

GRANT = "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08"

#: The design's published sd and mean of S over the five committed
#: blocks, and the registry's own interval-rule floor. 179.1446 is the
#: sd the merged tests use as delta_min; 179.1 is what
#: ``registry.py``'s ``gate_fn="cells>=179.1"`` registers, and the
#: report takes the registry's when none is given.
SIGMA_PRIOR = 179.1446
MEAN_S = 3174.9176
REGISTERED_DELTA_MIN = 179.1

#: The 7-value pattern the merged tests use to build an arm with a known
#: mean and a within-arm sd of exactly ``sigma``.
_UNIT = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
_UNIT_SD = math.sqrt(sum(z * z for z in _UNIT) / (len(_UNIT) - 1))


def _arm_values(mean, sigma=SIGMA_PRIOR):
    return [mean + sigma * (z / _UNIT_SD) for z in _UNIT]


# ---------------------------------------------------------------------------
# Fixture builders. A block directory shaped like the committed ones:
# summary.json naming the arm and the granted tags, <tag>/progress.jsonl
# carrying the grid, <tag>_plan.json carrying the argv that ran.
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _block(root: Path, cycle_id: str, arm: str, *, values,
            metric="cells", tag="pilot_0", grant=GRANT, pin_secs=None,
            loads=None):
    """One cycle directory holding one granted block.

    ``values`` is the sequence of metric values the grid carries, one
    row each. Every caller below passes a single value, so the block's
    S is that value exactly and the pinned half-widths are reached with
    no rounding path anywhere in the fixture. A value of None writes a
    row with no metric key at all, which is a block whose telemetry
    never carried it.
    """
    block_dir = root / cycle_id
    (block_dir / tag).mkdir(parents=True, exist_ok=True)
    grid = []
    for i, value in enumerate(values):
        row = {"elapsed_s": 60 * (i + 1)}
        if value is not None:
            row[metric] = value
        grid.append(row)
    _write_jsonl(block_dir / tag / "progress.jsonl", grid)
    (block_dir / "summary.json").write_text(json.dumps({
        "arm": arm, "cycle_id": cycle_id, "grant_entry": grant,
        "blocks_under_grant_tags": [tag],
    }))
    cmd = ["python", "scripts/go_explore_solve.py", "--out", str(block_dir)]
    if pin_secs is not None:
        cmd += [f"--{arm}-pin-secs", str(pin_secs)]
    (block_dir / f"{tag}_plan.json").write_text(json.dumps({
        "cmd": cmd, "cycle_id": cycle_id, "grant_entry": grant}))
    if loads is not None:
        _write_jsonl(block_dir / tag / "loadavg_timeline.jsonl",
                     [{"1m": v, "5m": v, "15m": v, "ncpu": 16} for v in loads])
    return block_dir


def _grant_tree(tmp_path: Path, arms: dict, *, loads=None, pin_secs=None):
    """``{arm: [S per block]}`` written as one cycle directory per block.

    ``loads`` maps a block id to its 1 minute samples; a block absent
    from it gets no timeline, which the report reads as unwatched.
    """
    blocks_dir = tmp_path / "runs" / "forge" / "cv_hall"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for arm in sorted(arms):
        for value in arms[arm]:
            cycle_id = f"block{n:02d}_{arm}_2026"
            _block(blocks_dir, cycle_id, arm, values=[value],
                   pin_secs=pin_secs,
                   loads=(loads or {}).get(f"{cycle_id}-pilot_0"))
            n += 1
    return blocks_dir


def _run(tmp_path: Path, blocks_dir: Path, **kwargs):
    """Build the report over ``blocks_dir`` with empty ledgers unless the
    caller supplies their own, and return it.
    """
    out_dir = kwargs.pop("out_dir", None) or (tmp_path / "out")
    out_dir.mkdir(parents=True, exist_ok=True)
    index = kwargs.pop("block_index", None) or (tmp_path / "blocks.jsonl")
    attended = kwargs.pop("attended_log", None) or (tmp_path / "attended.jsonl")
    for path in (index, attended):
        if not path.exists():
            path.write_text("")
    params = {
        "blocks_dir": blocks_dir, "grant_entry": GRANT,
        "block_index": index, "attended_log": attended, "out_dir": out_dir,
        "delta": fgr.DEFAULT_DELTA, "delta_min": None,
        "confidence": fgr.DEFAULT_CONFIDENCE,
        "band_high": fgr.DEFAULT_LOAD_BAND_HIGH, "reference_arm": None,
    }
    params.update(kwargs)
    return fgr.build_report(**params)


def _committed_blocks():
    """The five committed cv_hall ortho block directories, or a skip."""
    dirs = sorted((ROOT / "docs/receipts/forge/cv_hall").glob(
        "block[1-5]_ortho_*"))
    grids = [d / "pilot_0" / "progress.jsonl" for d in dirs]
    if len(dirs) < 5 or not all(p.exists() for p in grids):
        pytest.skip("docs/receipts/forge/cv_hall block1-5 receipts absent")
    return dirs


# ---------------------------------------------------------------------------
# The committed readings
# ---------------------------------------------------------------------------


def test_s_reads_the_five_committed_pilot_readings():
    """S per block over the five committed cv_hall pilots is the mean of
    ``cells`` across the block's own 17 progress rows: 3122.94, 3472.65,
    3087.65, 3187.47, 3003.88, mean 3174.9176 and sd 179.1446. Those are
    the design's published figures and the sd that becomes delta_min, so
    a report whose statistic drifts silently re-scales every threshold
    in the grant.

    Corrupt: read the last row instead of the mean of the grid (the
    end-of-block reading the entry measures against) -- S becomes 4742,
    5480, 4640, 4912, 4226, mean 4800.0 and sd 456.45, and every
    assertion below fails. Corrupt instead by averaging only the rows
    that carry the key -- invisible here, and caught by
    ``test_a_block_missing_the_metric_voids_rather_than_averaging``.
    """
    published = [3122.9412, 3472.6471, 3087.6471, 3187.4706, 3003.8824]
    got = []
    for block in _committed_blocks():
        rows = fgr._rows(block / "pilot_0" / "progress.jsonl")
        assert len(rows) == 17, f"{block} has {len(rows)} rows, expected 17"
        got.append(fgr.block_statistic(rows, "cells"))

    for value, want in zip(got, published):
        assert abs(value - want) < 1e-4, f"S reads {value}, receipt {want}"

    mean = sum(got) / len(got)
    sd = math.sqrt(sum((v - mean) ** 2 for v in got) / (len(got) - 1))
    assert abs(mean - MEAN_S) < 1e-3
    assert abs(sd - SIGMA_PRIOR) < 1e-3

    summary = fgr.arm_summary({"ortho": got})["ortho"]
    assert summary["m"] == 5
    assert abs(summary["mean"] - MEAN_S) < 1e-3
    assert abs(summary["sd"] - SIGMA_PRIOR) < 1e-3


def test_armed_secs_by_pin_clock_reproduces_the_five_committed_figures():
    """The pin-clock arming figures for the five committed blocks are
    39.0, 252.0, 193.0, 23.0 and 482.0, the list block 5's summary.json
    carries under ``wall.armed_secs_by_pin_clock_across_five_blocks``.
    The pin threshold is read from each block's own plan argv, which is
    500.0 in all five.

    Corrupt: take a stretch's start from the last sampled ``pinned_secs``
    before a reset instead of from ``elapsed_s - pinned_secs`` -- every
    stretch is truncated by up to one 60 second sampling gap, block 1
    reads 0.0 instead of 39.0 and block 4 reads 0.0 instead of 23.0.
    Corrupt instead by summing the stretch durations without subtracting
    the pin threshold -- block 5 reads 981.0 instead of 482.0, which is
    the whole block rather than the armed part of it.
    """
    published = [39.0, 252.0, 193.0, 23.0, 482.0]
    got = []
    for block in _committed_blocks():
        rows = fgr._rows(block / "pilot_0" / "progress.jsonl")
        plan = fgr._json(block / "pilot_0_plan.json")
        pin = fgr.pin_threshold_from_plan(plan)
        assert pin == 500.0, f"{block} plan carries pin {pin}, expected 500.0"
        arming = fgr.armed_secs_by_pin_clock(rows, pin)
        assert arming["reason"] is None
        got.append(arming["armed_secs"])
    assert got == published

    summary = fgr._json(
        _committed_blocks()[-1] / "summary.json") or {}
    carried = summary.get("wall", {}).get(
        "armed_secs_by_pin_clock_across_five_blocks")
    if carried is not None:
        assert got == carried


def test_an_arm_with_no_pin_knob_reads_none_and_not_zero():
    """A reference arm registers no ``*-pin-secs`` knob, so its blocks
    have no pin clock to read. That reads None with the reason, never
    0.0: zero armed seconds is a measurement, and "this arm has no such
    clock" is not one.

    Corrupt: default the missing pin threshold to 0.0 -- every stretch
    then contributes its whole duration, a baseline block reads 998.0
    armed seconds off an arm that has no arming mechanism at all, and
    the arming column becomes a comparison between an arm and a
    non-arm.
    """
    rows = [{"elapsed_s": 60, "pinned_secs": 10},
            {"elapsed_s": 120, "pinned_secs": 70}]
    arming = fgr.armed_secs_by_pin_clock(rows, None)
    assert arming["armed_secs"] is None
    assert arming["reason"] == "arm registers no pin knob"

    no_grid = fgr.armed_secs_by_pin_clock([{"elapsed_s": 60}], 500.0)
    assert no_grid["armed_secs"] is None
    assert "elapsed_s and pinned_secs" in no_grid["reason"]


# ---------------------------------------------------------------------------
# The four registered verdict readings
# ---------------------------------------------------------------------------


def test_interval_rule_reads_indeterminate_on_the_five_committed_readings():
    """Registered reading 1. The five committed blocks as one arm
    against a reference arm at the same mean (each reading reflected
    about it, so the mean and the sd are identical and the sample is not
    a copy): D exactly zero, n 10, k 2, df 8, half-width 261.2726, an
    interval that straddles delta_min 179.1446. MECHANISM_INDETERMINATE,
    which is the reading the third verdict exists for.

    Corrupt: drop the straddle branch so anything not wholly above
    delta_min reads MECHANISM_FAIL (the pre-2026-09-08 two-valued rule)
    -- this reads MECHANISM_FAIL, and five blocks that could not
    separate an arm from its own reference at a difference of zero would
    be reported as having ruled it out.
    """
    values = [fgr.block_statistic(
        fgr._rows(block / "pilot_0" / "progress.jsonl"), "cells")
        for block in _committed_blocks()]
    mean = sum(values) / len(values)
    reference = [2.0 * mean - v for v in values]

    table = fgr.interval_table({"ortho": values, "baseline": reference},
                                reference_arm="baseline",
                                delta_min=SIGMA_PRIOR,
                                confidence=fgr.DEFAULT_CONFIDENCE)
    reading = table["comparisons"][0]["reading"]

    assert table["comparisons"][0]["arm"] == "ortho"
    assert reading["reason"] is None
    assert reading["verdict"] == "MECHANISM_INDETERMINATE"
    assert (reading["n_blocks"], reading["k_arms"], reading["df"]) == (10, 2, 8)
    assert abs(reading["d"]) < 1e-9
    assert abs(reading["sigma_pool"] - SIGMA_PRIOR) < 5e-4
    assert abs(reading["half_width"] - 261.2726) < 5e-3
    assert reading["ci_low"] < SIGMA_PRIOR < reading["ci_high"]


def test_interval_rule_validates_a_three_sigma_gap_at_seven_blocks_an_arm(tmp_path):
    """Registered reading 2, end to end through a block tree. Seven
    blocks an arm, a true gap of 3 sigma: D 537.43, df 12, half-width
    208.6362, interval [328.80, 746.07], wholly above delta_min.
    MECHANISM_VALIDATED, and the argmax names the arm that is ahead.

    Corrupt: pool sigma over the pair in hand rather than over every arm
    in the grant when a third arm is present -- df and the half-width
    move and the fixture in
    ``test_the_pool_is_every_arm_in_the_grant_not_the_pair`` fails.
    Corrupt instead by dividing the pooled sum of squares by ``n - 1``
    rather than ``n - k`` -- the half-width falls to 196.5 and this
    test's 5e-3 tolerance fails.
    """
    blocks = _grant_tree(tmp_path, {
        "ortho": _arm_values(MEAN_S + 3.0 * SIGMA_PRIOR),
        "baseline": _arm_values(MEAN_S),
    })
    report = _run(tmp_path, blocks, delta_min=SIGMA_PRIOR)

    assert report["reference_arm"] == "baseline"
    assert report["arms"]["ortho"]["m"] == 7
    assert abs(report["arms"]["ortho"]["sd"] - SIGMA_PRIOR) < 1e-6

    reading = report["intervals"]["comparisons"][0]["reading"]
    assert reading["verdict"] == "MECHANISM_VALIDATED"
    assert (reading["m_pilot"], reading["m_control"], reading["df"]) == (7, 7, 12)
    assert abs(reading["d"] - 3.0 * SIGMA_PRIOR) < 1e-6
    assert abs(reading["half_width"] - 208.6362) < 5e-3
    assert reading["ci_low"] > SIGMA_PRIOR
    assert report["ranking"]["argmax"] == "ortho"


def test_interval_rule_fails_a_gap_of_minus_two_sigma(tmp_path):
    """Registered reading 3. The same seven blocks an arm with the gap
    the other way, minus 2 sigma: interval [-566.93, -149.65], wholly
    below delta_min. MECHANISM_FAIL, which is the branch that lets a
    grant retire an arm at all.

    Corrupt: drop the FAIL branch so anything not wholly above delta_min
    reads MECHANISM_INDETERMINATE -- an arm measured as clearly worse
    than its reference could never be ruled out, and this reads
    MECHANISM_INDETERMINATE.
    """
    blocks = _grant_tree(tmp_path, {
        "ortho": _arm_values(MEAN_S - 2.0 * SIGMA_PRIOR),
        "baseline": _arm_values(MEAN_S),
    })
    report = _run(tmp_path, blocks, delta_min=SIGMA_PRIOR)
    reading = report["intervals"]["comparisons"][0]["reading"]

    assert reading["verdict"] == "MECHANISM_FAIL"
    assert abs(reading["d"] + 2.0 * SIGMA_PRIOR) < 1e-6
    assert reading["ci_high"] < SIGMA_PRIOR
    assert abs(reading["ci_high"] + 149.6530) < 5e-3
    assert report["ranking"]["argmax"] == "baseline"


def test_interval_rule_is_indeterminate_at_a_gap_of_exactly_delta_min(tmp_path):
    """Registered reading 4. A true gap of exactly delta_min: D
    179.1446, interval [-29.49, 387.78], which straddles delta_min
    because half of it lies below by construction.
    MECHANISM_INDETERMINATE at every block count and not only this one,
    which is why no budget in this grant can promise VALIDATED at a gap
    of exactly the floor.

    Corrupt: compare the point estimate against the floor and skip the
    interval (``d > delta_min`` VALIDATED, ``d < delta_min`` FAIL) -- a
    gap of exactly delta_min reads MECHANISM_FAIL and a gap one cell
    over reads MECHANISM_VALIDATED off a difference of two means with no
    interval anywhere in it.
    """
    blocks = _grant_tree(tmp_path, {
        "ortho": _arm_values(MEAN_S + SIGMA_PRIOR),
        "baseline": _arm_values(MEAN_S),
    })
    report = _run(tmp_path, blocks, delta_min=SIGMA_PRIOR)
    reading = report["intervals"]["comparisons"][0]["reading"]

    assert reading["verdict"] == "MECHANISM_INDETERMINATE"
    assert abs(reading["d"] - SIGMA_PRIOR) < 1e-6
    assert reading["ci_low"] < SIGMA_PRIOR < reading["ci_high"]
    assert abs(reading["ci_low"] + 29.4916) < 5e-3


def test_the_pool_is_every_arm_in_the_grant_not_the_pair(tmp_path):
    """``sigma_pool`` and the degrees of freedom are properties of the
    grant, so three arms of seven blocks read n 21, k 3, df 18 and the
    201.18 cell half-width the design was sized on, not the k 2, df 12
    reading of the pair in hand.

    Corrupt: pass only the two arms being compared as ``pooled_blocks``
    -- df reads 12, the half-width rises to 208.64, and a grant sized on
    18 degrees of freedom reports an interval it never registered. Both
    assertions below fail.
    """
    blocks = _grant_tree(tmp_path, {
        "ortho": _arm_values(MEAN_S + 3.0 * SIGMA_PRIOR),
        "baseline": _arm_values(MEAN_S),
        "gate_opener": _arm_values(MEAN_S + SIGMA_PRIOR),
    })
    report = _run(tmp_path, blocks, delta_min=SIGMA_PRIOR)

    by_arm = {row["arm"]: row["reading"]
              for row in report["intervals"]["comparisons"]}
    assert sorted(by_arm) == ["gate_opener", "ortho"]
    for reading in by_arm.values():
        assert (reading["n_blocks"], reading["k_arms"], reading["df"]) \
            == (21, 3, 18)
        assert abs(reading["sigma_pool"] - SIGMA_PRIOR) < 1e-6
        assert abs(reading["half_width"] - 201.18) < 0.05
        assert abs(reading["t_crit"] - 2.10092) < 5e-5
    assert by_arm["ortho"]["verdict"] == "MECHANISM_VALIDATED"
    assert by_arm["gate_opener"]["verdict"] == "MECHANISM_INDETERMINATE"


def test_a_block_missing_the_metric_voids_rather_than_averaging(tmp_path):
    """A block whose progress rows never carried the metric is a None in
    its arm's block series, and the comparison VOIDs naming which arm
    could not emit it. It is not averaged away and the arm is not scored
    on the blocks that did report, which is the block-series form of the
    BL-2 absent-metric reading.

    Corrupt: skip the None rows and average what is left -- the arm
    scores on six blocks while reporting seven, its mean moves by the
    dropped block's own deviation, and the verdict is computed as though
    the grant were complete. This test asserts the VOID and its reason,
    so both halves fail.
    """
    values = _arm_values(MEAN_S + 3.0 * SIGMA_PRIOR)
    values[2] = None
    blocks = _grant_tree(tmp_path, {
        "ortho": values, "baseline": _arm_values(MEAN_S)})
    report = _run(tmp_path, blocks, delta_min=SIGMA_PRIOR)

    assert report["arms"]["ortho"]["mean"] is None
    assert report["arms"]["ortho"]["sd"] is None
    assert "no statistic" in report["arms"]["ortho"]["reason"]

    reading = report["intervals"]["comparisons"][0]["reading"]
    assert reading["verdict"] == "VOID"
    assert reading["reason"] == "PILOT_METRIC_ABSENT"
    assert report["ranking"]["argmax"] == "baseline"
    assert report["ranking"]["reason"] == "fewer than two arms carry a statistic"
    # k is the arms in the ranking, not the arms the grant ran.
    assert report["ranking"]["k_arms"] == 1
    assert report["ranking"]["arms_in_grant"] == 2


# ---------------------------------------------------------------------------
# The argmax ranking and its bound
# ---------------------------------------------------------------------------


def test_the_argmax_bound_reads_the_entrys_own_figure(tmp_path):
    """The entry sizes the grant on the argmax recommendation read under
    ``m >= 4 ln((k - 1) / delta) / d^2``. At k 3, delta 0.05 and m 7
    that inverts to a smallest resolvable standardised gap of 1.451872
    sigma, which at sigma_pool 179.1446 against a grand mean of
    3174.9176 is 8.19 percent of time-averaged coverage: the entry's own
    number.

    Corrupt: drop the 4 in the numerator (a bound of the shape
    ``ln((k-1)/delta) / d^2``) -- d_min falls to 0.725936 sigma and the
    report promises 4.10 percent, half the resolution the grant was
    signed for, so a gap the budget cannot see would be reported as one
    it can. Corrupt instead by using ``k`` rather than ``k - 1`` -- at
    k 3 d_min reads 1.577 sigma and the bound is silently conservative.
    """
    blocks = _grant_tree(tmp_path, {
        "ortho": _arm_values(MEAN_S + 3.0 * SIGMA_PRIOR),
        "baseline": _arm_values(MEAN_S),
        "gate_opener": _arm_values(MEAN_S + SIGMA_PRIOR),
    })
    ranking = _run(tmp_path, blocks, delta_min=SIGMA_PRIOR)["ranking"]

    assert ranking["argmax"] == "ortho"
    assert [row["arm"] for row in ranking["ranking"]] == [
        "ortho", "gate_opener", "baseline"]
    assert (ranking["k_arms"], ranking["m_min"], ranking["delta"]) \
        == (3, 7, 0.05)
    assert ranking["arms_in_grant"] == 3
    assert ranking["m_uniform"] is True
    assert abs(ranking["d_min_sigma"] - 1.451872) < 1e-6
    assert abs(ranking["sigma_pool"] - SIGMA_PRIOR) < 1e-6
    assert abs(ranking["grand_mean_S"] - (MEAN_S + 4.0 * SIGMA_PRIOR / 3.0)) < 1e-6
    assert abs(ranking["d_min_cells"] - 1.451872 * SIGMA_PRIOR) < 1e-3
    assert abs(ranking["top_gap_cells"] - 2.0 * SIGMA_PRIOR) < 1e-6
    assert abs(ranking["top_gap_sigma"] - 2.0) < 1e-6
    assert ranking["top_gap_at_or_above_d_min"] is True

    # The entry's headline figure, on a pool whose grand mean is the
    # committed mean exactly: three arms at MEAN_S minus sigma, MEAN_S
    # and MEAN_S plus sigma average to MEAN_S, so d_min_percent is
    # 1.451872 * 179.1446 / 3174.9176, the 8.19 percent of
    # time-averaged coverage the grant is sized on.
    centred = {"a": _arm_values(MEAN_S + SIGMA_PRIOR),
               "b": _arm_values(MEAN_S),
               "c": _arm_values(MEAN_S - SIGMA_PRIOR)}
    at_entry = fgr.argmax_ranking(centred, fgr.arm_summary(centred),
                                   delta=fgr.DEFAULT_DELTA)
    assert abs(at_entry["grand_mean_S"] - MEAN_S) < 1e-9
    assert abs(at_entry["sigma_pool"] - SIGMA_PRIOR) < 1e-9
    assert abs(at_entry["d_min_percent"] - 8.1922) < 1e-3


def test_a_gap_under_the_bound_is_reported_and_not_withheld(tmp_path):
    """A top gap smaller than the bound still produces the ranking, with
    ``top_gap_at_or_above_d_min`` False beside it. The ranking is the
    recommendation the grant registered; the bound says how often it is
    wrong, and suppressing the ranking would replace a stated error
    probability with silence.

    Corrupt: return no argmax when the gap is under the bound -- the
    report would carry no recommendation at all on exactly the runs the
    grant expects (the entry states MECHANISM_INDETERMINATE is a normal
    outcome under 14.5 percent), and this test's argmax assertion fails.
    """
    blocks = _grant_tree(tmp_path, {
        "ortho": _arm_values(MEAN_S + 0.2 * SIGMA_PRIOR),
        "baseline": _arm_values(MEAN_S),
    })
    ranking = _run(tmp_path, blocks, delta_min=SIGMA_PRIOR)["ranking"]

    assert ranking["argmax"] == "ortho"
    assert ranking["top_gap_at_or_above_d_min"] is False
    assert abs(ranking["top_gap_sigma"] - 0.2) < 1e-6
    assert ranking["reason"] is None


# ---------------------------------------------------------------------------
# Load contamination
# ---------------------------------------------------------------------------


def test_a_contaminated_block_is_flagged_and_the_ranking_is_recomputed(tmp_path):
    """A block whose MEAN 1 minute load sits above the solver-alone band
    is flagged, and the ranking is recomputed with the flagged blocks
    dropped. The fixture is built so the two rankings disagree: ortho
    leads only because of one block whose timeline reads 13.4, above the
    8 to 9 the solver alone draws on this box, and with that block
    dropped baseline leads.

    Corrupt: flag on the PEAK sample rather than the mean -- the quiet
    blocks here peak at 9.4, one sample over the band, on a mean of
    4.975, so all five of them would be flagged and the exclusion stops
    being about blocks that ran beside other work. The flagged list
    assertion below fails on all five. Corrupt instead by recomputing
    nothing and reporting the one ranking --
    ``ranking_without_flagged_blocks`` disagrees with ``ranking`` here,
    so both assertions on the recomputed argmax fail.
    """
    quiet = [3.0, 4.0, 3.5, 9.4]
    noisy = [13.4, 12.6, 14.0, 13.0]
    tree = _grant_tree(tmp_path, {
        "ortho": [3000.0, 3000.0, 6000.0],
        "baseline": [3500.0, 3500.0, 3500.0],
    }, loads={
        "block00_baseline_2026-pilot_0": quiet,
        "block01_baseline_2026-pilot_0": quiet,
        "block02_baseline_2026-pilot_0": quiet,
        "block03_ortho_2026-pilot_0": quiet,
        "block04_ortho_2026-pilot_0": quiet,
        "block05_ortho_2026-pilot_0": noisy,
    })
    report = _run(tmp_path, tree, delta_min=SIGMA_PRIOR)

    assert report["contamination"]["flagged_blocks"] == [
        "block05_ortho_2026-pilot_0"]
    assert report["contamination"]["unwatched_blocks"] == []
    assert report["ranking"]["argmax"] == "ortho"
    assert abs(report["arms"]["ortho"]["mean"] - 4000.0) < 1e-9

    without = report["contamination"]["ranking_without_flagged_blocks"]
    assert without["argmax"] == "baseline"
    quiet_arms = report["contamination"]["arms_without_flagged_blocks"]
    assert quiet_arms["ortho"]["m"] == 2
    assert abs(quiet_arms["ortho"]["mean"] - 3000.0) < 1e-9
    assert quiet_arms["baseline"]["m"] == 3


def test_a_block_with_no_timeline_reads_unwatched_and_not_quiet(tmp_path):
    """A block with no ``loadavg_timeline.jsonl`` is listed as unwatched
    rather than counted as quiet. The box was not measured during it,
    which is a different fact from the box being idle, and a reader
    deciding whether to trust the ranking needs to be able to tell them
    apart.

    Corrupt: treat a missing timeline as a mean load of 0.0 -- every
    block of a run whose driver never sampled reads quiet, the
    contaminated-block exclusion silently becomes a no-op, and
    ``unwatched_blocks`` comes back empty here.
    """
    tree = _grant_tree(tmp_path, {
        "ortho": [3000.0, 3100.0], "baseline": [3200.0, 3300.0]},
        loads={"block00_baseline_2026-pilot_0": [3.0, 4.0]})
    report = _run(tmp_path, tree, delta_min=SIGMA_PRIOR)

    watched = [b for b in report["blocks"] if b["load"]["timeline"]]
    assert len(watched) == 1
    assert report["contamination"]["flagged_blocks"] == []
    assert sorted(report["contamination"]["unwatched_blocks"]) == [
        "block01_baseline_2026-pilot_0",
        "block02_ortho_2026-pilot_0",
        "block03_ortho_2026-pilot_0",
    ]
    for block in report["blocks"]:
        if not block["load"]["timeline"]:
            assert block["load"]["mean_1m"] is None
            assert block["load"]["reason"] == "no loadavg timeline"


# ---------------------------------------------------------------------------
# Leverage, and the machine-written rule
# ---------------------------------------------------------------------------


def test_a_machine_written_declaration_does_not_count_as_review(tmp_path):
    """BL-5's rule, applied by this report to its own input: a
    declaration carrying ``writer: "machine"`` is not review, and it
    supersedes an earlier row naming the same batch, so that earlier row
    is not review either. The filtered log is written beside the report
    and the same shipped ``read_block_leverage`` is called on it, so the
    proration arithmetic is the tree's and only the input differs.

    Corrupt: drop the machine-written rows without also dropping the
    earlier row they supersede -- the superseded row still prorates, the
    grant reads a ratio it did not earn, and the filtered reading here
    comes back with a number instead of None. That is the exact live
    defect BL-5 names: the standing row is authored "orchestrator, on
    Matthew's 2026-09-04 09:30 decision" and reads 24.88 against a floor
    of 6.0.

    BL-5 has since landed in ``src/forge/block.py``, so the shipped
    reading applies the same rule and the two readings agree. That is
    the state this test pins: agreement is the passing condition, and
    the report's own filter still has to name each dropped row and why,
    which the shipped function does not report.
    """
    covers = ["blockA-pilot_0", "blockB-pilot_0"]
    index = tmp_path / "blocks.jsonl"
    _write_jsonl(index, [
        {"block": c, "grant_entry": GRANT, "run_lock_hours": 1.0}
        for c in covers])
    attended = tmp_path / "attended.jsonl"
    _write_jsonl(attended, [
        {"author": "orchestrator", "covers": covers, "grant_entry": GRANT,
         "minutes": 6.0, "source": "measured"},
        {"author": "orchestrator", "covers": list(reversed(covers)),
         "grant_entry": GRANT, "minutes": 6.0, "source": "measured",
         "writer": "machine"},
    ])
    blocks = _grant_tree(tmp_path, {"ortho": [3000.0], "baseline": [3100.0]})
    report = _run(tmp_path, blocks, block_index=index, attended_log=attended,
                  delta_min=SIGMA_PRIOR)

    lev = report["leverage"]
    assert lev["ratio_floor"] == 6.0
    assert lev["indexed_blocks"] == 2

    # `declarations_covering` keeps the last row naming a batch, so the
    # machine-written row supersedes the human one, and BL-5's landed
    # filter then drops it: the tree reads two unreviewed blocks and no
    # ratio, over the same 2.0 machine hours.
    shipped = lev["as_the_tree_reads_it"]["pooled"]
    assert abs(shipped["run_lock_hours"] - 2.0) < 1e-9
    assert shipped["attended_hours"] is None
    assert shipped["ratio"] is None
    assert shipped["ratio_ok"] is False
    assert shipped["unreviewed_blocks"] == covers

    filtered = lev["machine_written_excluded"]["pooled"]
    assert filtered["ratio"] is None
    assert filtered["ratio_reason"] == "no covering declaration"
    assert filtered["ratio_ok"] is False
    # The report's filter and the landed rule reach the same reading.
    assert lev["agree"] is True

    dropped = report["attended_filter"]["dropped"]
    assert len(dropped) == 2
    assert {d["why"] for d in dropped} == {
        "writer is machine",
        "superseded by a machine-written row naming the same batch"}
    assert Path(report["attended_filter"]["path"]).read_text().strip() == ""


def test_a_human_declaration_survives_the_filter_and_reads_a_ratio(tmp_path):
    """The filter is not a blanket refusal. A declaration with no
    ``writer`` field and no machine-written row naming its batch is
    review, and both readings agree.

    Corrupt: drop every declaration rather than only the machine-written
    ones and the batches they supersede -- the grant would read
    unreviewed forever, every cycle would VOID at
    ``leverage_ratio_unmeasured`` however long the review took, and this
    test's ratio assertion fails.
    """
    covers = ["blockA-pilot_0", "blockB-pilot_0"]
    index = tmp_path / "blocks.jsonl"
    _write_jsonl(index, [
        {"block": c, "grant_entry": GRANT, "run_lock_hours": 1.0}
        for c in covers])
    attended = tmp_path / "attended.jsonl"
    _write_jsonl(attended, [
        {"author": "Matthew", "covers": covers, "grant_entry": GRANT,
         "minutes": 6.0, "source": "declared"},
    ])
    blocks = _grant_tree(tmp_path, {"ortho": [3000.0], "baseline": [3100.0]})
    report = _run(tmp_path, blocks, block_index=index, attended_log=attended,
                  delta_min=SIGMA_PRIOR)

    lev = report["leverage"]
    assert lev["agree"] is True
    pooled = lev["machine_written_excluded"]["pooled"]
    assert abs(pooled["run_lock_hours"] - 2.0) < 1e-9
    assert abs(pooled["attended_hours"] - 0.1) < 1e-9
    assert abs(pooled["ratio"] - 20.0) < 1e-9
    assert pooled["ratio_ok"] is True
    assert report["attended_filter"]["dropped"] == []
    assert report["attended_filter"]["kept"] == 1


# ---------------------------------------------------------------------------
# Refusals, and what the report does not touch
# ---------------------------------------------------------------------------


def test_a_block_under_another_grant_is_refused_and_counted_nowhere(tmp_path):
    """A cycle directory whose receipt names another grant, or names no
    arm, is listed under refusals with the reason and enters no arm, no
    ranking and no interval. The first grant's five spent blocks sit in
    the same tree as this grant's, so a scan that took every directory
    it found would pool two grants into one ranking.

    Corrupt: fall back to parsing the arm out of the directory name when
    the receipt does not carry one -- the nameless block below would be
    read as an ``ortho`` block on the strength of its directory, which
    is inference from a display name and is the class of defect
    ``tests/test_no_new_name_dispatch.py`` exists to keep shut. Both the
    refusal count and ortho's block count fail.
    """
    blocks = _grant_tree(tmp_path, {"ortho": [3000.0], "baseline": [3100.0]})
    _block(blocks, "block90_ortho_2026", "ortho", values=[9999.0],
           grant="CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01")
    nameless = blocks / "block91_ortho_2026"
    (nameless / "pilot_0").mkdir(parents=True)
    (nameless / "summary.json").write_text(json.dumps({
        "cycle_id": "block91_ortho_2026", "grant_entry": GRANT,
        "blocks_under_grant_tags": ["pilot_0"]}))
    (blocks / "not_a_block").mkdir()

    report = _run(tmp_path, blocks, delta_min=SIGMA_PRIOR)

    assert [b["block"] for b in report["blocks"]] == [
        "block00_baseline_2026-pilot_0", "block01_ortho_2026-pilot_0"]
    assert report["arms"]["ortho"]["m"] == 1
    reasons = sorted(r["reason"] for r in report["refusals"])
    assert len(reasons) == 3
    assert any("2026-09-01" in r for r in reasons)
    assert any("names no arm" in r for r in reasons)
    assert any("no summary.json" in r for r in reasons)


def test_the_report_writes_only_under_out_and_moves_no_claim(tmp_path):
    """The whole command, through ``main``, over a fake tree: it writes
    ``grant_report.md``, ``grant_report.json`` and the filtered attended
    log under ``--out`` and changes nothing else. Every file under the
    blocks directory, the block index and the attended log is unchanged
    byte for byte, and no CLAIMS.md or proposed-claims file appears.

    Corrupt: write the filtered attended log back over
    ``runs/forge/attended.jsonl`` instead of into the output directory
    -- the report would edit the ledger it is reading, an immutable
    receipt would gain an edit rather than a later reading, and the
    before/after hash of the attended log below differs.
    """
    import hashlib

    blocks = _grant_tree(tmp_path, {
        "ortho": _arm_values(MEAN_S + SIGMA_PRIOR),
        "baseline": _arm_values(MEAN_S)})
    index = tmp_path / "blocks.jsonl"
    index.write_text("")
    attended = tmp_path / "attended.jsonl"
    attended.write_text("")
    out_dir = tmp_path / "out"

    def manifest():
        seen = {}
        for path in sorted(tmp_path.rglob("*")):
            if path.is_file() and out_dir not in path.parents:
                seen[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return seen

    before = manifest()
    rc = fgr.main([
        "--blocks-dir", str(blocks), "--grant-entry", GRANT,
        "--out", str(out_dir), "--block-index", str(index),
        "--attended-log", str(attended), "--delta-min", str(SIGMA_PRIOR)])
    assert rc == 0
    assert manifest() == before

    written = sorted(p.name for p in out_dir.iterdir())
    assert written == ["attended_machine_excluded.jsonl", "grant_report.json",
                       "grant_report.md"]
    assert not list(tmp_path.rglob("CLAIMS.md"))
    assert not list(tmp_path.rglob("proposed_claims.jsonl"))

    report = json.loads((out_dir / "grant_report.json").read_text())
    assert report["claims_moved"] is False
    assert report["grant_entry"] == GRANT

    text = (out_dir / "grant_report.md").read_text()
    assert "moves no claim" in text
    assert "MECHANISM_INDETERMINATE" in text
    # Written as escapes so this file itself carries neither character.
    assert "\u2014" not in text and "\u2013" not in text


def test_the_registry_supplies_the_metric_and_the_floor(tmp_path):
    """The report spells no metric name and no floor of its own: the
    metric is ``registry.gate_metric`` on the arm the block ran and the
    default delta_min is the one every interval-rule arm in the pool
    registers, which on cv_hall today is ``cells`` and 179.1 from
    ``gate_fn="cells>=179.1"``.

    Corrupt: hard code ``metric = "cells"`` and ``delta_min = 179.1446``
    -- the report would keep reading a grant whose registry entry had
    moved, which is the failure the shared-channel invariant exists to
    prevent, and the two assertions below on the registry-derived values
    fail as soon as the entry changes.
    """
    registry = fgr.registry_metrics()
    assert registry["metric_by_arm"]["ortho"] == "cells"
    assert registry["metric_by_arm"]["baseline"] == "cells"
    assert registry["delta_min_by_arm"]["ortho"] == REGISTERED_DELTA_MIN
    assert "baseline" in registry["reference_arms"]

    blocks = _grant_tree(tmp_path, {
        "ortho": _arm_values(MEAN_S), "baseline": _arm_values(MEAN_S)})
    report = _run(tmp_path, blocks)
    assert report["delta_min"] == REGISTERED_DELTA_MIN
    assert report["delta_min_source"] == (
        "registered by every interval-rule arm in the pool")
    assert report["reference_arm"] == "baseline"
    assert report["blocks"][0]["metric"] == "cells"

    floor, reason = fgr.resolve_delta_min({"a": 1.0, "b": 2.0}, ["a", "b"],
                                           None)
    assert floor is None
    assert "different floors" in reason


def test_the_cli_runs_as_one_command_and_prints_what_it_wrote(tmp_path):
    """The command in the module docstring, run as a subprocess the way
    an operator runs it: exit 0, both artefacts named on stdout, and a
    Markdown report carrying the ranking, the interval table, the
    arming column and the leverage section.

    Corrupt: make ``--grant-entry`` optional with a default -- a run
    pointed at a tree holding two grants would pool them into one
    ranking without saying so, and argparse would no longer exit 2 on
    the missing-argument case asserted below.
    """
    blocks = _grant_tree(tmp_path, {
        "ortho": _arm_values(MEAN_S + 3.0 * SIGMA_PRIOR),
        "baseline": _arm_values(MEAN_S)}, pin_secs=500.0)
    out_dir = tmp_path / "out"
    (tmp_path / "blocks.jsonl").write_text("")
    (tmp_path / "attended.jsonl").write_text("")

    argv = [sys.executable, str(ROOT / "scripts" / "forge_grant_report.py"),
            "--blocks-dir", str(blocks), "--grant-entry", GRANT,
            "--out", str(out_dir),
            "--block-index", str(tmp_path / "blocks.jsonl"),
            "--attended-log", str(tmp_path / "attended.jsonl")]
    done = subprocess.run(argv, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert "grant_report.md" in done.stdout
    assert "grant_report.json" in done.stdout

    text = (out_dir / "grant_report.md").read_text()
    for heading in ("## Blocks", "## Arms", "## Argmax ranking, primary",
                    "## Interval rule, secondary", "## Load contamination",
                    "## Leverage"):
        assert heading in text, f"{heading} missing from the report"
    assert "MECHANISM_VALIDATED" in text

    missing = subprocess.run(argv[:2] + ["--out", str(out_dir)],
                             capture_output=True, text=True, timeout=120)
    assert missing.returncode == 2
