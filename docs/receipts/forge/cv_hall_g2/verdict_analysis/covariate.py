"""The dose covariate on grant 2's ten ortho blocks.

Each ortho block armed the mechanism for a different number of seconds
(`armed_secs_by_pin_clock` in the committed run record, 0 to 481 of a
1000 second block on the same frozen proposal), and the interval rule
pooled the ten as replicates of one arm. This script reads the ten
(armed seconds, S) pairs off the run record, checks each S against the
block's own committed cycle receipt, and prints the pairs, the Pearson
and Spearman correlations, the least-squares slope with its standard
error, and what a two-sided test at n = 10 could have resolved. It
reads committed receipts only and writes nothing.

Companion to analyse.py in the same directory, same read-only
convention. Optional argument: the cv_hall_g2 receipts directory, for
running the same check against a copy.
"""
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
sys.path.insert(0, str(REPO))

from src.forge.interval import student_t_quantile  # noqa: E402

G2 = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent
ARM = "ortho"

summary = json.loads((G2 / "run_record" / "run_summary.json").read_text())
max_secs = float(summary["budget"]["max_secs"])
pin_secs = summary["frozen_proposals"][ARM]["pin_secs"]

rows = []
for b in summary["blocks"]:
    if b["arm_id"] != ARM:
        continue
    armed = b["armed_secs_by_pin_clock"]
    if armed is None:
        sys.exit(f"{b['cycle_id']}: armed_secs_by_pin_clock is null "
                 f"({b['armed_secs_reason']}), no dose to read")
    receipt = json.loads((G2 / b["cycle_id"] / "cycle_receipt.json").read_text())
    s_receipt = receipt["proposals"][0]["receipt"]["S"]
    if round(s_receipt, 4) != round(b["S"], 4):
        sys.exit(f"{b['cycle_id']}: S in run_summary.json is {b['S']} but the "
                 f"block's cycle_receipt.json says {s_receipt}")
    rows.append({
        "block_number": b["block_number"],
        "cycle_id": b["cycle_id"],
        "armed_secs": float(armed),
        "S": float(b["S"]),
    })

n = len(rows)
if n < 3:
    sys.exit(f"only {n} {ARM} blocks in the run record, nothing to correlate")

x = [r["armed_secs"] for r in rows]
y = [r["S"] for r in rows]


def ranks(values):
    # average rank on ties, so a repeated armed count does not bias rho
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            out[order[k]] = mean_rank
        i = j + 1
    return out


pearson = statistics.correlation(x, y)
spearman = statistics.correlation(ranks(x), ranks(y))
fit = statistics.linear_regression(x, y)
resid = [yi - (fit.intercept + fit.slope * xi) for xi, yi in zip(x, y)]
df = n - 2
sxx = sum((xi - statistics.mean(x)) ** 2 for xi in x)
slope_se = math.sqrt(sum(e * e for e in resid) / df / sxx)
t_slope = fit.slope / slope_se
t_crit = student_t_quantile(0.975, df)
r_crit = t_crit / math.sqrt(df + t_crit ** 2)

print(f"== {ARM} blocks: armed seconds by pin clock against S ==")
print(f"pin_secs={pin_secs} max_secs={max_secs} n={n}")
for r in rows:
    pct = 100.0 * r["armed_secs"] / max_secs
    print(f"block {r['block_number']:2d} {r['cycle_id']:36s} "
          f"armed_s={r['armed_secs']:6.1f} ({pct:5.1f}% of block) "
          f"S={r['S']:10.4f}")
print(f"armed_s: min={min(x):.1f} max={max(x):.1f} mean={statistics.mean(x):.1f} "
      f"({100.0 * statistics.mean(x) / max_secs:.1f}% of the block)")
print(f"S: mean={statistics.mean(y):.4f} sd={statistics.stdev(y):.4f}")

print("\n== correlation of S with the dose ==")
print(f"pearson_r={pearson:.4f}")
print(f"spearman_rho={spearman:.4f}")
print(f"ols_slope={fit.slope:.4f} cells per armed second, "
      f"se={slope_se:.4f}, t={t_slope:.4f} on df={df}")
print(f"slope over the observed dose range: "
      f"{fit.slope * (max(x) - min(x)):.1f} cells from {min(x):.0f}s to {max(x):.0f}s")

print("\n== what n = 10 can resolve ==")
print(f"two-sided 5 percent at df={df} needs |t| >= {t_crit:.4f}, "
      f"which is |r| >= {r_crit:.4f} at n={n}")
if abs(t_slope) >= t_crit:
    print(f"reading: |r| = {abs(pearson):.4f} clears that bar; "
          f"the sign is {'negative' if pearson < 0 else 'positive'}")
else:
    print(f"reading: |r| = {abs(pearson):.4f} does not clear that bar, so "
          f"the correlation is not distinguishable from zero at n={n}; "
          f"the point estimate's sign is "
          f"{'negative' if pearson < 0 else 'positive'} "
          f"(more armed seconds, {'lower' if pearson < 0 else 'higher'} S)")
