"""Replication statistics shared by every bench script.

One place for the reduction of N repeated timings to mean, sample
standard deviation, coefficient of variation and a 95 percent
confidence interval, for the printed form of that interval, and for
the comparison of two intervals a regression gate makes. bench.py,
bench_throughput.py and the drill-down benches import from here so
the same numbers mean the same thing in every printout.

The interval is the t interval from Jain ch13: mean plus or minus
t(0.975, n - 1) * sd / sqrt(n). With one rep the interval is the point
itself, and the caller can see that from n_reps.

Pure module: no I/O beyond the print in print_summary, no numpy, so a
test can drive every function with fake timings.
"""
from __future__ import annotations

import math

CONFIDENCE = 0.95

# Two-sided 95 percent t quantiles, indexed by degrees of freedom 1..30.
# Past 30 the normal quantile is close enough for a bench printout.
_T95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)
_Z95 = 1.960


def t95(df: float) -> float:
    """Two-sided 95 percent t quantile for df degrees of freedom."""
    d = int(math.floor(df))
    if d < 1:
        return _T95[0]
    if d > len(_T95):
        return _Z95
    return _T95[d - 1]


def summarize_reps(values: list) -> dict:
    """Reduce a list of repeated measurements to reps/mean/sd/cov/
    n_reps/ci_lo/ci_hi. sd is the sample standard deviation (n-1
    denominator); cov is sd / mean (0.0 when mean is 0, to avoid a
    ZeroDivisionError). ci_lo and ci_hi bound the 95 percent t interval
    for the mean; with one rep both equal the mean. Pure: no I/O,
    deterministic in the input list."""
    n = len(values)
    mean = sum(values) / n
    if n > 1:
        variance = sum((v - mean) ** 2 for v in values) / (n - 1)
        sd = variance ** 0.5
        half = t95(n - 1) * sd / math.sqrt(n)
    else:
        sd = 0.0
        half = 0.0
    cov = (sd / mean) if mean else 0.0
    return {
        "reps": list(values),
        "mean": mean,
        "sd": sd,
        "cov": cov,
        "n_reps": n,
        "ci_lo": mean - half,
        "ci_hi": mean + half,
    }


def format_summary(summary: dict, unit: str = "", digits: int = 1) -> str:
    """The one printed form of a summary: mean, sd, the interval, n and
    the rep list. unit is appended to the mean when given."""
    fmt = f"{{:.{digits}f}}"
    mean = fmt.format(summary["mean"])
    sd = fmt.format(summary["sd"])
    lo = fmt.format(summary["ci_lo"])
    hi = fmt.format(summary["ci_hi"])
    reps = ", ".join(fmt.format(v) for v in summary["reps"])
    unit_s = f" {unit}" if unit else ""
    return (f"mean {mean}{unit_s}, sd {sd}, 95% CI [{lo}, {hi}], "
            f"n={summary['n_reps']}, reps [{reps}]")


def print_summary(label: str, summary: dict, unit: str = "",
                  digits: int = 1, width: int = 22) -> None:
    print(f"{label:{width}}{format_summary(summary, unit, digits)}")


def difference_interval(cand: dict, base: dict) -> tuple:
    """95 percent interval for the difference of means cand - base, two
    independent samples, Welch's standard error and degrees of freedom.
    Each argument is a summarize_reps dict. When both sides have one rep
    the interval is the point difference."""
    n_c, n_b = cand["n_reps"], base["n_reps"]
    var_c = cand["sd"] ** 2 / n_c
    var_b = base["sd"] ** 2 / n_b
    diff = cand["mean"] - base["mean"]
    se = math.sqrt(var_c + var_b)
    if se == 0.0:
        return diff, diff
    num = (var_c + var_b) ** 2
    den = 0.0
    if n_c > 1:
        den += var_c ** 2 / (n_c - 1)
    if n_b > 1:
        den += var_b ** 2 / (n_b - 1)
    df = num / den if den > 0 else 1.0
    half = t95(df) * se
    return diff - half, diff + half


def compare_intervals(cand: dict, base: dict, tol: float) -> dict:
    """The regression verdict between a candidate and a baseline
    summary. The candidate has regressed when the whole 95 percent
    interval for cand - base lies below -tol * base mean: the drop is
    larger than the tolerance and the intervals say so. When the
    difference interval contains zero the two are indistinguishable
    at this n, and that is reported as such rather than as a pass on
    the point ratio."""
    lo, hi = difference_interval(cand, base)
    base_mean = base["mean"]
    ratio = (cand["mean"] / base_mean) if base_mean else 0.0
    floor = -tol * base_mean
    regressed = hi < floor
    indistinguishable = lo <= 0.0 <= hi
    return {
        "ratio": ratio,
        "diff_lo": lo,
        "diff_hi": hi,
        "floor": floor,
        "regressed": regressed,
        "indistinguishable": indistinguishable,
    }


def coerce_summary(value) -> dict:
    """Accept a bare number from an older baseline file as a one-rep
    summary, and pass a summary dict through unchanged."""
    if isinstance(value, dict) and "reps" in value:
        return summarize_reps(list(value["reps"]))
    return summarize_reps([float(value)])
