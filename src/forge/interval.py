"""The registered stage-2 interval rule, and the third verdict it needs.

``forge_gate`` (``src/forge/loop.py``) has had two stage-2 readings
since it was written: the pre-registered metric beats a matched
control by a pre-registered threshold, or it does not. A grant that
runs its blocks and lands between the two has no word for what
happened, so it reports MECHANISM_FAIL, which says the mechanism was
ruled out, or the cycle reads VOID, which says nothing was measured.
Both are false readings of a grant that measured cleanly and did not
settle the question. The grant 2 design registers the rule that says
so (``reports/macos-emulation-and-training/2026-09-08-forge-grant-2/
design.md`` section 2 "The replacement rule", amended by
``design-r2.md`` sections 1 to 3):

    D    = mean(S_a) - mean(S_b)                over BLOCKS
    SE   = sigma_pool * sqrt(1/m_a + 1/m_b)
    CI   = D  plus or minus  t(0.975, n - k) * SE

    MECHANISM_VALIDATED     iff the interval lies wholly above delta_min
    MECHANISM_FAIL          iff it lies wholly below delta_min
    MECHANISM_INDETERMINATE iff it straddles delta_min

``sigma_pool`` is the pooled WITHIN-ARM standard deviation of the
per-block statistic on ``n - k`` degrees of freedom, where ``n`` is
the grant's block count and ``k`` its arm count.

**Blocks are the unit of replication, never rows.** The design's
section 2 measures why: the 17 progress rows inside a block are one
decaying cumulative series, not 17 replicates. The per-row ``cells``
increment falls from about 595 in the first window to about 60 in the
last, and the pooled within-block sd of that increment is 136.6 on 75
degrees of freedom against a between-block sd of the block mean
increment of only 28.9. Feeding rows to ``pooled_sigma`` would
understate sigma by roughly the ratio of those two numbers and inflate
the degrees of freedom by 16x, so the half-width would shrink and the
rule would validate mechanisms that are block-to-block scatter. This
module takes one number per block and has no way to accept a row; the
caller does the time-averaging that turns a block's rows into its
``S``. ``tests/test_forge_interval.py::test_rows_are_not_the_unit_of_
replication`` prices the difference on the registered numbers.

``delta_min`` is the grant's own pre-registered floor, declared in its
CLAIMS.md entry before the first block runs, and is passed in rather
than defaulted here: this module knows the rule, not the grant. For
FORGE-GRANT-cv_hall the design sets it at 1.0 ``sigma_prior``, 179.1
cells, 5.6425 percent of the time-averaged mean of 3174.9176 measured
over ``docs/receipts/forge/cv_hall/block{1..5}_ortho_*/pilot_0/
progress.jsonl``.

The rule is pairwise, and two things around that are stated here
rather than left to the caller. ``interval_verdicts`` scores every
treatment arm in a k-arm pool against one shared reference, one
``interval_verdict`` result per arm, with no multiple-comparison
correction: a grant that reports more than one such comparison in a
single entry says so in its own text. And ``interval_verdict`` refuses
to read VALIDATED or FAIL off an unbalanced pair. The design's sizing
(``design-r2.md`` section 1, ``g3_sizing.py``) assumes equal ``m`` per
arm, which ``registry.py::round_robin_pick`` gives only when the block
count is a multiple of the pool size, and the driver can stop a grant
at any block. A pair whose counts differ reports its arithmetic in
full and reads INDETERMINATE with the reason in ``unbalanced_reason``.

The Student t quantile is computed here rather than imported. scipy is
in ``requirements.txt`` but nothing under ``src/forge/`` imports it,
and the gate's verdict turns on the fourth decimal of
``t(0.975, 18) = 2.10092``, so the quantile is inverted from the
incomplete beta by bisection to machine precision instead of being
approximated. The published values it reproduces are pinned in
``tests/test_forge_interval.py``.
"""
from __future__ import annotations

import math
from typing import Mapping, Optional, Sequence

#: The three stage-2 verdicts. ``src/forge/loop.py`` imports all three
#: from here rather than re-declaring the strings, so the module that
#: returns a verdict is the one place its spelling lives. The first two
#: are the one-way-door words of FORGE_SPEC_2026-09-01.md Section 6;
#: the third is added beside them by the addendum of 2026-09-08 and
#: renames neither.
VERDICT_VALIDATED = "MECHANISM_VALIDATED"
VERDICT_FAIL = "MECHANISM_FAIL"
VERDICT_INDETERMINATE = "MECHANISM_INDETERMINATE"

#: Two-sided coverage of the reported interval. 0.95 is the design's,
#: giving the 0.975 quantile the rule is written against.
DEFAULT_CONFIDENCE = 0.95


class IntervalInputError(ValueError):
    """Raised when the readings handed in cannot carry the rule: an arm
    with no blocks, a non-numeric block value, or a pool that leaves no
    degrees of freedom. Never returned as a verdict -- ``forge_gate``
    catches it and reads VOID, because a rule that could not be
    evaluated has not failed, it has not been run.
    """


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _beta_continued_fraction(a: float, b: float, x: float,
                              max_iter: int = 400) -> float:
    """The Lentz continued fraction for the incomplete beta, the
    standard evaluation used because the series form converges slowly
    for the argument range the t distribution reaches. Pure arithmetic:
    no state, no I/O, deterministic in its inputs.
    """
    tiny = 1e-300
    eps = 3e-16
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """``I_x(a, b)``, the regularized incomplete beta function."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(a * math.log(x) + b * math.log1p(-x) - _log_beta(a, b))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_continued_fraction(a, b, x) / a
    return 1.0 - front * _beta_continued_fraction(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    """``P(T_df <= t)``, from the incomplete beta identity."""
    if df <= 0:
        raise ValueError(f"degrees of freedom must be positive, got {df!r}")
    x = df / (df + t * t)
    half_tail = 0.5 * regularized_incomplete_beta(df / 2.0, 0.5, x)
    return 1.0 - half_tail if t > 0 else half_tail


def student_t_quantile(p: float, df: float) -> float:
    """The inverse of ``student_t_cdf`` by bisection.

    Bisection rather than a closed-form approximation because the
    approximations in circulation (Hill's, the Cornish-Fisher
    expansion) are accurate to a few decimal places at small ``df``,
    and the gate's own verdict flips on the fourth decimal of
    ``t(0.975, 18) = 2.10092``. 200 halvings of a bracket under 4096
    wide leave a residual far under floating-point resolution, so the
    result is the CDF's own inverse to machine precision and the only
    error left is the CDF's.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must lie strictly inside (0, 1), got {p!r}")
    if df <= 0:
        raise ValueError(f"degrees of freedom must be positive, got {df!r}")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_quantile(1.0 - p, df)
    lo = 0.0
    hi = 1.0
    while student_t_cdf(hi, df) < p:
        hi *= 2.0
        if hi > 1e12:
            break
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _as_blocks(values: Sequence, label: str) -> list:
    """One float per block, or ``IntervalInputError``.

    ``None`` is rejected by name rather than coerced, for the reason
    ``forge_gate``'s own absent-metric check exists (BL-2, commit
    8bda65b): a progress row that never carried the metric key is not
    a block that scored zero, and folding the two together lets an arm
    that cannot emit the metric at all score against one that can.
    """
    if values is None:
        raise IntervalInputError(f"{label} arm has no block values")
    blocks = list(values)
    if not blocks:
        raise IntervalInputError(f"{label} arm has no block values")
    out = []
    for i, value in enumerate(blocks):
        if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
            raise IntervalInputError(
                f"{label} arm block {i} is {value!r}, not a number")
        out.append(float(value))
    return out


def pooled_sigma(arms: Sequence[Sequence[float]]) -> dict:
    """The pooled within-arm sd of the per-block statistic, on
    ``n - k`` degrees of freedom.

    ``arms`` is one sequence of block values per arm IN THE GRANT, not
    only the two arms being compared: ``k`` and the degrees of freedom
    are properties of the grant, and the design's 21-block figures
    (``df`` 18, half-width 201.18 cells at ``m`` 7) are k = 3 numbers.
    Pooling only the pair in hand is the k = 2 reading, df 12, and it
    is what this function returns when it is handed only the pair --
    correct arithmetic on a smaller pool, and reported as such through
    ``k_arms`` and ``df`` rather than left for the reader to assume.

    An arm contributes ``len(arm) - 1`` degrees of freedom, so a
    one-block arm contributes no spread and no df, which is the
    behaviour a pooled estimate should have and not a special case.
    """
    pool = [_as_blocks(arm, f"pooled arm {i}") for i, arm in enumerate(arms)]
    if not pool:
        raise IntervalInputError("no arms to pool")
    total_ss = 0.0
    n_blocks = 0
    for blocks in pool:
        mean = sum(blocks) / len(blocks)
        total_ss += sum((x - mean) ** 2 for x in blocks)
        n_blocks += len(blocks)
    k_arms = len(pool)
    df = n_blocks - k_arms
    if df < 1:
        raise IntervalInputError(
            f"pooled sigma needs at least one degree of freedom: "
            f"{n_blocks} block(s) over {k_arms} arm(s) leaves {df}")
    return {"sigma": math.sqrt(total_ss / df), "n_blocks": n_blocks,
            "k_arms": k_arms, "df": df}


def interval_verdict(pilot_blocks: Sequence[float],
                      control_blocks: Sequence[float],
                      delta_min: float, *,
                      pooled_blocks: Optional[Sequence[Sequence[float]]] = None,
                      confidence: float = DEFAULT_CONFIDENCE) -> dict:
    """The registered rule, returned whole: the verdict and every
    number it was read off.

    ``pilot_blocks``/``control_blocks``: one per-block statistic per
    block for arm a and arm b. ``pooled_blocks``: every arm's blocks in
    the grant, for ``sigma_pool`` and the degrees of freedom; defaults
    to the two arms in hand.

    The comparisons are strict on both sides. An interval whose lower
    limit sits exactly on ``delta_min`` does not lie wholly above it,
    so it reads INDETERMINATE, which is the same boundary the design's
    power arithmetic uses (``design-r2.md`` section 1: a true gap of
    exactly ``delta_min`` validates 2.5 percent of the time at every
    block count, because that is the size of the test at its own null).

    ``m_balanced`` is ``len(arm_a) == len(arm_b)``. When it is false
    the interval is still computed and reported, since the arithmetic
    is valid for the counts in hand, but the verdict reads
    INDETERMINATE whatever the interval says and ``unbalanced_reason``
    names the split. The design's power table is an equal-m table, so
    a grant that stopped at an odd block ran a design nobody sized;
    VALIDATED and FAIL are one-way-door words and neither is read off
    a design that was not the registered one.
    """
    arm_a = _as_blocks(pilot_blocks, "pilot")
    arm_b = _as_blocks(control_blocks, "control")
    if delta_min is None or isinstance(delta_min, bool) or not isinstance(delta_min, (int, float)):
        raise IntervalInputError(f"delta_min is {delta_min!r}, not a number")
    if not 0.0 < confidence < 1.0:
        raise IntervalInputError(
            f"confidence must lie strictly inside (0, 1), got {confidence!r}")

    pool = pooled_sigma(pooled_blocks if pooled_blocks is not None
                         else [arm_a, arm_b])
    d = sum(arm_a) / len(arm_a) - sum(arm_b) / len(arm_b)
    se = pool["sigma"] * math.sqrt(1.0 / len(arm_a) + 1.0 / len(arm_b))
    t_crit = student_t_quantile(0.5 * (1.0 + confidence), pool["df"])
    half_width = t_crit * se
    ci_low = d - half_width
    ci_high = d + half_width

    m_balanced = len(arm_a) == len(arm_b)
    unbalanced_reason = None
    if not m_balanced:
        unbalanced_reason = (
            f"unbalanced pair: m_pilot {len(arm_a)} against m_control "
            f"{len(arm_b)}; the design is sized for equal m per arm, so "
            f"the interval is reported and the verdict is not read off it")
        verdict = VERDICT_INDETERMINATE
    elif ci_low > delta_min:
        verdict = VERDICT_VALIDATED
    elif ci_high < delta_min:
        verdict = VERDICT_FAIL
    else:
        verdict = VERDICT_INDETERMINATE

    return {
        "verdict": verdict,
        "m_balanced": m_balanced,
        "unbalanced_reason": unbalanced_reason,
        "d": d,
        "delta_min": float(delta_min),
        "sigma_pool": pool["sigma"],
        "se": se,
        "t_crit": t_crit,
        "half_width": half_width,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "m_pilot": len(arm_a),
        "m_control": len(arm_b),
        "n_blocks": pool["n_blocks"],
        "k_arms": pool["k_arms"],
        "df": pool["df"],
        "confidence": float(confidence),
    }


def interval_verdicts(reference_blocks: Sequence[float],
                       treatment_blocks: Mapping[str, Sequence[float]],
                       delta_min: float, *,
                       pooled_blocks: Optional[Sequence[Sequence[float]]] = None,
                       confidence: float = DEFAULT_CONFIDENCE) -> dict:
    """Every treatment arm against one shared reference: the rule above,
    once per arm, over a k-arm pool.

    ``reference_blocks``: the reference arm's per-block statistics.
    ``treatment_blocks``: every other eligible arm's blocks, keyed by
    arm name, in the order the results are wanted. ``pooled_blocks``
    defaults to the reference plus every treatment, which is the
    grant's own ``sigma_pool`` on ``n - k`` degrees of freedom; a
    caller pooling something else passes it explicitly, as with
    ``interval_verdict``.

    Returns ``{arm_name: interval_verdict(...)}`` with each treatment
    as the pilot and the reference as the control, so ``d`` is
    treatment minus reference for every row.

    What this is not. It applies no multiple-comparison correction:
    each row is the registered pairwise rule at the registered
    confidence, and a grant that reports more than one such comparison
    in a single entry says so in its own text, the same way this module
    already says its comparisons are pairwise. It does not rank the
    arms (``scripts/forge_grant_report.py`` does, under the argmax
    bound). And it does not decide which arm is the reference; that
    is the grant's entry.
    """
    if not treatment_blocks:
        raise IntervalInputError("no treatment arms to score")
    reference = _as_blocks(reference_blocks, "reference")
    treatments = {name: _as_blocks(blocks, f"treatment {name!r}")
                  for name, blocks in treatment_blocks.items()}
    pool = (list(pooled_blocks) if pooled_blocks is not None
            else [reference, *treatments.values()])
    return {name: interval_verdict(blocks, reference, delta_min,
                                   pooled_blocks=pool, confidence=confidence)
            for name, blocks in treatments.items()}
