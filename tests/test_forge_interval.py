"""src/forge/interval.py -- the registered stage-2 interval rule.

Three tests, on the arithmetic the rule stands or falls on rather than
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
    IntervalInputError, interval_verdict, pooled_sigma, student_t_quantile)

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


def _arm(mean, sigma=SIGMA_PRIOR):
    return [mean + sigma * (z / _UNIT_SD) for z in _UNIT]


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
