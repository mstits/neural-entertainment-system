"""src/forge/interval.py -- the registered stage-2 interval rule.

Five tests, on the arithmetic the rule stands or falls on rather than
on the gate wiring around it (``tests/test_forge_loop.py`` covers that).

The first pins the Student t quantile against published values,
because the module computes it rather than importing scipy and the
verdict flips on the fourth decimal. The second reproduces the grant 2
design's own half-width from its own numbers, which is the end-to-end
check that ``pooled_sigma`` pools within arms on ``n - k`` degrees of
freedom and not on something else that happens to be close at k = 2.
The third prices the design's "blocks are the unit of replication,
never rows" claim: the same underlying data, presented as rows,
validates a mechanism the block-level rule says is INDETERMINATE.
The fourth scores a three-arm pool through ``interval_verdicts`` and
pins each row to the pairwise rule it wraps. The fifth hands the rule
an odd split and checks it reports the arithmetic without reading a
verdict off it.

Each test's own docstring names the corruption it is revert-verified
against.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.forge.interval import (  # noqa: E402
    IntervalInputError, interval_verdict, interval_verdicts, pooled_sigma,
    student_t_quantile)

#: sd of the time-averaged `cells` statistic across the five committed
#: cv_hall ortho blocks, and the mean it is 5.6425 percent of. Both are
#: recomputed from the receipts themselves in
#: tests/test_forge_loop.py::test_interval_rule_reads_indeterminate_on_
#: the_five_committed_readings; here they are the design's published
#: figures, used as fixed inputs to the arithmetic under test.
SIGMA_PRIOR = 179.1446
MEAN_S = 3174.9176

#: A 7-value pattern whose sample mean is 0. Scaled by its own sample
#: sd it has sample sd exactly 1, so `_arm(mean, sigma)` below builds
#: an arm of 7 blocks with a known mean and a known within-arm sd, and
#: the pooled sigma of two such arms is that sigma exactly.
_UNIT = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
_UNIT_SD = math.sqrt(sum(z * z for z in _UNIT) / (len(_UNIT) - 1))


def _arm(mean, sigma=SIGMA_PRIOR, m=len(_UNIT)):
    """``m`` blocks with sample mean exactly ``mean`` and sample sd
    exactly ``sigma``: the integers centred on zero, scaled by their own
    sd. ``m`` 7 is the design's block count an arm; 11 and 9 below are
    the odd split a 20-block grant leaves when it stops at block 19."""
    if m == len(_UNIT):
        unit = _UNIT
    else:
        half = (m - 1) / 2.0
        unit = tuple(i - half for i in range(m))
    unit_sd = math.sqrt(sum(z * z for z in unit) / (len(unit) - 1))
    return [mean + sigma * (z / unit_sd) for z in unit]


def test_student_t_quantile_matches_the_published_two_sided_table():
    """``t(0.975, df)`` against values printed in every statistics
    table, plus the two the grant 2 design turns on: 2.10092 at df 18
    (21 blocks, k = 3, the budget being signed) and 1.97042 at df 228.

    Corrupt: drop the ``0.5 * (1.0 + confidence)`` two-sided conversion
    in ``interval_verdict`` and pass ``confidence`` straight to
    ``student_t_quantile`` -- the multiplier at df 18 falls from
    2.10092 to 1.73406 (the 0.95 quantile), the half-width shrinks by
    17.5 percent, and this test still passes because it calls the
    quantile directly. That corruption is caught by
    ``test_pooled_sigma_and_t_reproduce_the_designs_half_width`` below,
    which is why the two tests are separate: this one pins the
    quantile, that one pins its use.
    """
    published = {
        1: 12.70620, 2: 4.30265, 8: 2.30600, 12: 2.17881,
        18: 2.10092, 57: 2.00247, 228: 1.97042,
    }
    for df, want in published.items():
        got = student_t_quantile(0.975, df)
        assert abs(got - want) < 5e-5, f"t(0.975, {df}) = {got}, published {want}"

    # Monotone in df, and above the normal quantile it converges to.
    quantiles = [student_t_quantile(0.975, df) for df in (1, 2, 8, 12, 18, 57, 228)]
    assert quantiles == sorted(quantiles, reverse=True)
    assert quantiles[-1] > 1.95996

    with pytest.raises(ValueError):
        student_t_quantile(0.975, 0)
    with pytest.raises(ValueError):
        student_t_quantile(1.0, 18)


def test_pooled_sigma_and_t_reproduce_the_designs_half_width():
    """Three arms of 7 blocks, each with within-arm sd exactly
    ``sigma_prior``: the pool must read n 21, k 3, df 18, and the
    interval's half-width must come out at the 201.18 cells the design
    publishes (``design-r2.md`` section 3: SE 95.76 cells = 0.53452
    sigma, t 2.10092, h 201.18 cells = 1.12299 sigma).

    Corrupt: divide the pooled sum of squares by ``n - 1`` instead of
    ``n - k`` in ``pooled_sigma`` -- df reads 20, sigma_pool falls to
    169.95 and the half-width to 189.50 cells, failing this test on
    both the df assertion and the 0.05-cell tolerance. Corrupt instead
    the two-sided conversion named in the test above -- t falls to
    1.73406 and h to 166.05 cells, failing here.
    """
    arms = [_arm(MEAN_S + 3.0 * SIGMA_PRIOR), _arm(MEAN_S),
            _arm(MEAN_S + 1.0 * SIGMA_PRIOR)]
    pool = pooled_sigma(arms)
    assert pool["n_blocks"] == 21
    assert pool["k_arms"] == 3
    assert pool["df"] == 18
    assert abs(pool["sigma"] - SIGMA_PRIOR) < 1e-9

    reading = interval_verdict(arms[0], arms[1], SIGMA_PRIOR, pooled_blocks=arms)
    assert reading["df"] == 18
    assert abs(reading["se"] - 95.76) < 0.05
    assert abs(reading["t_crit"] - 2.10092) < 5e-5
    assert abs(reading["half_width"] - 201.18) < 0.05
    assert abs(reading["se"] / SIGMA_PRIOR - 0.53452) < 5e-5
    assert abs(reading["half_width"] / SIGMA_PRIOR - 1.12299) < 5e-5

    # The same pair with no pool given is the k = 2 reading of the same
    # formula, df 12, and says so rather than reporting the grant's df.
    pair = interval_verdict(arms[0], arms[1], SIGMA_PRIOR)
    assert (pair["k_arms"], pair["df"], pair["n_blocks"]) == (2, 12, 14)
    assert pair["half_width"] > reading["half_width"]

    with pytest.raises(IntervalInputError):
        pooled_sigma([[1.0], [2.0]])


def test_rows_are_not_the_unit_of_replication():
    """The design's section 2: the progress rows inside a block are one
    decaying cumulative series, not replicates, so counting them as
    observations inflates the degrees of freedom by 16x and shrinks the
    standard error by the square root of the same. Priced here on a
    1.5 sigma gap with 7 blocks an arm: read over blocks it is
    INDETERMINATE (this budget needs 2.16 sigma), and read over the 17
    rows a block writes it validates. The sigma barely moves (166.6
    against 179.1); what moves is the count, 119 rows standing in for
    7 blocks, which drops the half-width from 208.6 cells to 42.5 and
    puts the whole interval above delta_min.

    This is the corruption the test guards, and it is a caller's
    corruption rather than this module's: hand ``interval_verdict`` the
    rows a block wrote instead of the one number the block averaged to,
    and a mechanism that is block-to-block scatter reads
    MECHANISM_VALIDATED. The module cannot tell rows from blocks, which
    is why the claim is pinned as arithmetic here and as a contract in
    the module docstring.
    """
    gap = 1.5 * SIGMA_PRIOR
    arm_a = _arm(MEAN_S + gap)
    arm_b = _arm(MEAN_S)

    by_block = interval_verdict(arm_a, arm_b, SIGMA_PRIOR)
    assert by_block["verdict"] == "MECHANISM_INDETERMINATE"
    assert by_block["df"] == 12
    assert by_block["ci_low"] < SIGMA_PRIOR < by_block["ci_high"]

    # Each block expanded to the 17 rows the grant's progress grid
    # writes, spread by a cell either side of the block's own mean:
    # the same block means and the same D, counted 17 times over.
    def _rows(arm):
        out = []
        for value in arm:
            for i in range(17):
                out.append(value + (i - 8) / 8.0)
        return out

    by_row = interval_verdict(_rows(arm_a), _rows(arm_b), SIGMA_PRIOR)
    assert by_row["n_blocks"] == 238
    assert by_row["df"] == 236
    assert abs(by_row["d"] - by_block["d"]) < 1e-9
    assert by_row["half_width"] < by_block["half_width"] / 4.0
    assert by_row["verdict"] == "MECHANISM_VALIDATED"
    assert by_row["ci_low"] > SIGMA_PRIOR


def test_a_three_arm_pool_scores_every_treatment_against_the_reference():
    """BL-67. Three arms of 7 blocks, ``baseline`` the reference,
    ``ortho`` at +3 sigma and ``gate_opener`` at +1 sigma: one row per
    treatment, in the order handed in, each the pairwise rule over the
    grant's own pool (n 21, k 3, df 18, half-width 201.18), and each
    field for field what ``interval_verdict`` returns for that pair
    with the same three-arm pool. ortho reads VALIDATED and gate_opener
    INDETERMINATE, the same two readings
    ``tests/test_forge_grant_report.py::test_the_pool_is_every_arm_in_
    the_grant_not_the_pair`` gets from the report's own loop.

    Corrupt: default ``pooled_blocks`` to the pair in hand instead of
    the whole pool -- both rows read df 12 and a 208.64 half-width, and
    the pool assertions fail. Corrupt instead by putting the reference
    as the pilot -- ``d`` flips sign on both rows, ortho reads FAIL,
    and the field-for-field comparison fails.
    """
    baseline = _arm(MEAN_S)
    ortho = _arm(MEAN_S + 3.0 * SIGMA_PRIOR)
    gate_opener = _arm(MEAN_S + 1.0 * SIGMA_PRIOR)
    pool = [baseline, ortho, gate_opener]

    rows = interval_verdicts(baseline, {"ortho": ortho, "gate_opener": gate_opener},
                             SIGMA_PRIOR)
    assert list(rows) == ["ortho", "gate_opener"]
    for name, treatment in (("ortho", ortho), ("gate_opener", gate_opener)):
        row = rows[name]
        assert (row["n_blocks"], row["k_arms"], row["df"]) == (21, 3, 18)
        assert abs(row["half_width"] - 201.18) < 0.05
        assert abs(row["t_crit"] - 2.10092) < 5e-5
        assert row["m_balanced"] is True
        assert row["unbalanced_reason"] is None
        assert row == interval_verdict(treatment, baseline, SIGMA_PRIOR,
                                       pooled_blocks=pool)
    assert abs(rows["ortho"]["d"] - 3.0 * SIGMA_PRIOR) < 1e-9
    assert rows["ortho"]["verdict"] == "MECHANISM_VALIDATED"
    assert rows["gate_opener"]["verdict"] == "MECHANISM_INDETERMINATE"

    # The output shape is pinned: a reader of the grant report can rely
    # on every row carrying the same keys as a pairwise verdict.
    want_keys = {"verdict", "m_balanced", "unbalanced_reason", "d", "delta_min",
                 "sigma_pool", "se", "t_crit", "half_width", "ci_low", "ci_high",
                 "m_pilot", "m_control", "n_blocks", "k_arms", "df", "confidence"}
    for row in rows.values():
        assert set(row) == want_keys

    with pytest.raises(IntervalInputError):
        interval_verdicts(baseline, {}, SIGMA_PRIOR)
    with pytest.raises(IntervalInputError, match="treatment 'ortho'"):
        interval_verdicts(baseline, {"ortho": [None] * 7}, SIGMA_PRIOR)


def test_an_odd_split_reads_unbalanced_not_scored():
    """BL-68. ``round_robin_pick`` needs equal m per arm and the driver
    can stop a grant at any block, so a 20-block k = 2 grant that stops
    at block 19 leaves 11 against 9. Grant 2's own gap and sigma
    (D 94.2705 cells, sigma_pool 109.2691 on df 18) at that split
    report the full arithmetic, ``m_balanced`` false, a stated reason,
    and INDETERMINATE. A +3 sigma gap at the same split has an interval
    wholly above delta_min and still reads INDETERMINATE, where the
    same gap at 10 against 10 reads VALIDATED: the verdict is withheld
    for the split, not for the interval. A three-arm pool stopped one
    block short (7, 7, 6) reads balanced on the pair that is and
    unbalanced on the pair that is not.

    Corrupt: drop the ``m_balanced`` branch and read the verdict off
    the interval alone -- the +3 sigma split reads VALIDATED off a
    design nobody sized, and the first assertion on it fails.
    """
    sigma_g2 = 109.2691
    d_g2 = 94.2705
    pilot = _arm(MEAN_S + d_g2, sigma_g2, m=11)
    control = _arm(MEAN_S, sigma_g2, m=9)

    reading = interval_verdict(pilot, control, SIGMA_PRIOR)
    assert (reading["m_pilot"], reading["m_control"], reading["df"]) == (11, 9, 18)
    assert reading["m_balanced"] is False
    assert "m_pilot 11 against m_control 9" in reading["unbalanced_reason"]
    assert reading["verdict"] == "MECHANISM_INDETERMINATE"
    # The arithmetic is still reported in full for the split in hand.
    assert abs(reading["d"] - d_g2) < 1e-9
    assert abs(reading["sigma_pool"] - sigma_g2) < 1e-9
    assert abs(reading["se"] - sigma_g2 * math.sqrt(1.0 / 11 + 1.0 / 9)) < 1e-9
    assert reading["ci_low"] < SIGMA_PRIOR < reading["ci_high"]

    gap = 3.0 * sigma_g2
    odd = interval_verdict(_arm(MEAN_S + gap, sigma_g2, m=11),
                           _arm(MEAN_S, sigma_g2, m=9), SIGMA_PRIOR)
    assert odd["ci_low"] > SIGMA_PRIOR
    assert odd["verdict"] == "MECHANISM_INDETERMINATE"
    assert odd["m_balanced"] is False

    even = interval_verdict(_arm(MEAN_S + gap, sigma_g2, m=10),
                            _arm(MEAN_S, sigma_g2, m=10), SIGMA_PRIOR)
    assert even["ci_low"] > SIGMA_PRIOR
    assert even["verdict"] == "MECHANISM_VALIDATED"
    assert even["m_balanced"] is True
    assert even["unbalanced_reason"] is None

    baseline = _arm(MEAN_S)
    rows = interval_verdicts(baseline, {
        "ortho": _arm(MEAN_S + 3.0 * SIGMA_PRIOR),
        "gate_opener": _arm(MEAN_S + 3.0 * SIGMA_PRIOR, m=6),
    }, SIGMA_PRIOR)
    assert (rows["ortho"]["m_balanced"], rows["ortho"]["verdict"]) \
        == (True, "MECHANISM_VALIDATED")
    assert (rows["gate_opener"]["m_balanced"], rows["gate_opener"]["verdict"]) \
        == (False, "MECHANISM_INDETERMINATE")
    assert (rows["gate_opener"]["n_blocks"], rows["gate_opener"]["df"]) == (20, 17)
