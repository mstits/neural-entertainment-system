"""The post-hoc analysis of a Forge grant, in one command.

Reads a grant's block directories and writes one Markdown report and one
JSON beside it. It moves no claim: nothing here writes ``CLAIMS.md``,
appends to ``runs/engine/proposed_claims.jsonl``, touches a receipt, or
edits anything under the blocks directory. The only paths it creates are
under ``--out``.

    python scripts/forge_grant_report.py \\
        --grant-entry "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08" \\
        --out runs/forge/cv_hall_grant2_report

What it computes, and where each rule comes from:

* ``S`` per block, the decision statistic FORGE-GRANT-cv_hall-2026-09-08
  declares before its first block: the mean of the ``cells`` field over
  the block's own progress grid. On the first grant's five committed
  blocks that reads 3122.94, 3472.65, 3087.65, 3187.47 and 3003.88,
  mean 3174.9176 and sd 179.1446
  (``docs/receipts/forge/cv_hall/block{1..5}_ortho_*/pilot_0/progress.jsonl``).
  The metric name is not hard coded: it comes from the registry, through
  ``registry.gate_metric`` on the arm the block ran.

* Per-arm mean and sample sd of ``S``, blocks the unit of replication.
  A block whose statistic could not be read stays in the arm's series as
  ``None`` and voids the arm rather than being averaged away, which is
  the block-series form of the BL-2 absent-metric reading
  (``src/forge/loop.py`` REASON_PILOT_METRIC_ABSENT, commit 8bda65b).

* The argmax ranking with the grant entry's own error bound. The
  recommendation is ``argmax_i mean(S_i)`` under uniform exploration,
  read under the identification form the entry cites,
  ``m >= 4 ln((k - 1) / delta) / d^2``, inverted here to the smallest
  standardised gap the budget resolves,
  ``d_min = sqrt(4 ln((k - 1) / delta) / m)``. At k 3, delta 0.05 and
  m 7 that is 1.451872 sigma, which at sigma_pool 179.1446 against a
  grand mean of 3174.9176 is 8.19 percent of time-averaged coverage,
  the entry's own figure.

* The three-verdict interval rule, through ``src/forge/interval.py``,
  read the way the merged ``src/forge/loop.py::forge_gate`` reads it:
  blocks are the unit, ``sigma_pool`` is pooled within-arm on ``n - k``
  degrees of freedom over EVERY arm in the grant, and the multiplier is
  ``t(0.975, n - k)``. Every guard ``loop._stage2_interval`` applies
  before it calls the module is applied here in the same order and with
  the same reason strings, so a comparison this report reads VOID is a
  comparison the gate reads VOID.

* ``armed_secs_by_pin_clock`` per block, the figure block 4's receipt
  landed and blocks 1 to 5 cite: the arm is live exactly while
  ``pinned_secs`` is at or past the block's ``*-pin-secs`` knob, a
  stretch starts at ``elapsed_s - pinned_secs`` (constant inside a
  stretch, so it survives the 60 second row sampling), and armed seconds
  are ``max(0, duration - pin threshold)`` summed over the stretches.
  Over the five committed blocks this returns 39.0, 252.0, 193.0, 23.0
  and 482.0, the five figures
  ``docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/summary.json``
  carries under ``wall.armed_secs_by_pin_clock_across_five_blocks``.

* The leverage reading after a declaration, from
  ``runs/forge/attended.jsonl`` and ``runs/forge/blocks.jsonl``, per
  block through ``block.read_block_leverage`` and pooled over the grant
  through ``loop.leverage``. Machine-written declarations are excluded
  under BL-5's rule (Matthew, 2026-09-08 09:30): a row carrying
  ``writer: "machine"`` is not review, and it SUPERSEDES an earlier row
  naming the same ``(covers set, grant_entry)`` batch, so that earlier
  row is not review either. This report applies that rule by filtering
  the log into ``<out>/attended_machine_excluded.jsonl`` and calling the
  same shipped functions again on it, rather than reimplementing the
  proration. Both readings are printed side by side. BL-5 is landed in
  ``src/forge/block.py``, so they agree; the report says whether they do,
  and a disagreement means one of the two has drifted from the other.

* Load contamination. Nothing on this box stops a cargo build or a
  pytest run from sharing the machine with a block, and ``S`` is a
  throughput statistic, so a noisy block biases the ranking
  (``MISTAKES.md`` 2026-09-08: peaks of 12.37 and 13.43 against 8 to 9
  for the solver alone on a 16 core box, costing 62,824 steps, 1.14
  percent of an hour). Each block's ``loadavg_timeline.jsonl`` is read,
  a block whose MEAN 1 minute load exceeds ``--load-band-high``
  (default 9.0, the top of the solver-alone band) is flagged, and the
  whole ranking and every interval verdict are recomputed with the
  flagged blocks dropped. Both rankings are reported. Neither is
  described as the true one: a flag is a fact about the box, and which
  ranking to cite is the reader's call.

Refusals are loud and never silent defaults. A block directory with no
readable arm, no granted tag list, or a grant entry other than
``--grant-entry`` is listed in the report's refusals section with the
reason, and is not counted anywhere else.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.forge.block import (  # noqa: E402
    DEFAULT_ATTENDED_LOG, DEFAULT_BLOCK_INDEX, RATIO_FLOOR,
    read_block_leverage)
from src.forge.interval import (  # noqa: E402
    DEFAULT_CONFIDENCE, IntervalInputError, interval_verdict, pooled_sigma)
from src.forge.loop import (  # noqa: E402
    REASON_CONTROL_BLOCKS_ABSENT, REASON_CONTROL_METRIC_ABSENT,
    REASON_DELTA_MIN_ABSENT, REASON_INTERVAL_INPUT,
    REASON_PILOT_BLOCKS_ABSENT, REASON_PILOT_METRIC_ABSENT,
    REASON_POOLED_BLOCKS_ABSENT, VERDICT_VOID)
from src.forge.loop import leverage as cycle_leverage  # noqa: E402
from src.forge.registry import (  # noqa: E402
    ARMS, GATE_RULE_INTERVAL, REFERENCE_KIND, gate_metric, gate_rule,
    gate_threshold)

#: Top of the solver-alone 1 minute load band on this 16 core box, from
#: MISTAKES.md's 2026-09-08 measurement (8 to 9 with only the solver
#: running; 12.37 and 13.43 with cargo and pytest beside it). A default,
#: overridable with --load-band-high, and never a refusal: a flagged
#: block is reported, not dropped from the record.
DEFAULT_LOAD_BAND_HIGH = 9.0

#: The pre-registered identification-error probability of the argmax
#: recommendation, FORGE-GRANT-cv_hall-2026-09-08's `delta = 0.05`.
DEFAULT_DELTA = 0.05

#: Keys a loadavg timeline row may carry its 1 minute sample under. The
#: first is the shape every Forge receipt already writes (`loadavg_before`
#: and `loadavg_after` in a block summary.json); the rest are accepted so
#: a driver that spells it differently is read rather than silently
#: producing an unflagged run.
LOAD_1M_KEYS = ("1m", "load_1m", "loadavg_1m", "one_minute")

#: Where a block directory keeps its timeline, in preference order. The
#: .txt shape is the one the Zelda run receipts use
#: (`docs/receipts/zelda_l1/run6/cell1/loadavg_timeline.txt`,
#: `<stamp> { 1m 5m 15m }`).
TIMELINE_NAMES = ("loadavg_timeline.jsonl", "loadavg_timeline.txt")


def _rows(path: Path) -> list:
    """Every well-formed JSON object in a JSONL file, in file order. A
    missing file reads as no rows; an unparseable line is skipped. Used
    for progress grids and timelines, neither of which may refuse a
    report by being absent.
    """
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def _json(path: Path) -> Optional[dict]:
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _number(value) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def block_statistic(rows: list, metric: str) -> Optional[float]:
    """``S`` for one block: the mean of ``metric`` over the block's own
    progress grid, one number per block.

    Returns None when the grid is empty or when ANY row is missing the
    metric or carries a non-number under it. It does not average over
    the rows that did carry it: a grid where the key appears half the
    time is a block whose telemetry changed mid-run, and a mean over the
    half that survived is a number with no defined window behind it.
    The None then travels into the arm's block series and voids the
    comparison, which is the reading ``src/forge/loop.py`` makes at
    REASON_PILOT_METRIC_ABSENT.
    """
    if not rows:
        return None
    values = []
    for row in rows:
        value = _number(row.get(metric))
        if value is None:
            return None
        values.append(value)
    return sum(values) / len(values)


def pin_threshold_from_plan(plan: Optional[dict]) -> Optional[float]:
    """The ``*-pin-secs`` value out of a block plan's ``cmd`` argv, which
    is what the child actually ran with
    (``docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/pilot_0_plan.json``
    carries ``--ortho-pin-secs 500.0``).

    Read off the argv rather than off the frozen proposal's knobs
    because the two can differ: that same block's ``summary.json``
    carries ``selection.knobs['--ortho-pin-secs'] = 3541`` from the
    bundle's window while the proposal froze 500.0, and the arm arms on
    the number the process was given.
    """
    if not plan:
        return None
    cmd = plan.get("cmd")
    if not isinstance(cmd, (list, tuple)):
        return None
    for i, token in enumerate(cmd):
        if (isinstance(token, str) and token.startswith("--")
                and token.endswith("-pin-secs") and i + 1 < len(cmd)):
            value = cmd[i + 1]
            return _number(value) if not isinstance(value, str) \
                else _parse_float(value)
    return None


def _parse_float(text) -> Optional[float]:
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def armed_secs_by_pin_clock(rows: list, pin_threshold: Optional[float]) -> dict:
    """Seconds this block's arm spent live, off the pin clock.

    The arm is live exactly while ``pinned_secs`` is at or past the
    block's ``*-pin-secs`` knob, and the frontier moving resets that
    clock. A stretch's start is ``elapsed_s - pinned_secs``, constant
    inside a stretch, so the roughly 60 second row sampling cannot move
    it; a row whose start has jumped forward is the first row after a
    reset and its own start is the instant the frontier moved. Armed
    seconds are ``max(0, duration - pin threshold)`` summed over the
    stretches. This is block 4's arithmetic
    (``docs/receipts/forge/cv_hall/block4_ortho_20260907T175424/driver.py``),
    kept here so the grant's blocks stay comparable with the first
    grant's five.

    Returns ``{"armed_secs", "pin_threshold_secs", "stretches",
    "resets_at_elapsed_s", "reason"}``. ``armed_secs`` is None with a
    reason when the block registers no pin knob (a reference arm has
    none) or when the grid carries no usable ``elapsed_s`` and
    ``pinned_secs`` pair, never 0.0: an arm with no pin clock did not
    spend zero seconds armed, it has no such clock to read.
    """
    if pin_threshold is None:
        return {"armed_secs": None, "pin_threshold_secs": None,
                "stretches": [], "resets_at_elapsed_s": [],
                "reason": "arm registers no pin knob"}

    def start_of(row):
        elapsed = _number(row.get("elapsed_s"))
        pinned = _number(row.get("pinned_secs"))
        if elapsed is None or pinned is None:
            return None
        return elapsed - pinned

    usable = [row for row in rows if start_of(row) is not None]
    if not usable:
        return {"armed_secs": None, "pin_threshold_secs": pin_threshold,
                "stretches": [], "resets_at_elapsed_s": [],
                "reason": "no row carries both elapsed_s and pinned_secs"}

    resets = []
    stretches = []
    current = start_of(usable[0])
    for prev, nxt in zip(usable, usable[1:]):
        start_a, start_b = start_of(prev), start_of(nxt)
        pinned_a = _number(prev.get("pinned_secs"))
        pinned_b = _number(nxt.get("pinned_secs"))
        if (start_b > start_a and pinned_a is not None
                and pinned_b is not None and pinned_b < pinned_a):
            resets.append(_number(nxt.get("elapsed_s")))
            stretches.append({"start_s": current, "end_s": start_b,
                              "duration_s": start_b - current})
            current = start_b
    last_elapsed = _number(usable[-1].get("elapsed_s"))
    if last_elapsed is not None:
        stretches.append({"start_s": current, "end_s": last_elapsed,
                          "duration_s": last_elapsed - current})
    armed = sum(max(0.0, s["duration_s"] - pin_threshold) for s in stretches)
    return {"armed_secs": round(armed, 2), "pin_threshold_secs": pin_threshold,
            "stretches": stretches, "resets_at_elapsed_s": resets,
            "reason": None}


def _timeline_samples(path: Path) -> list:
    """1 minute load samples out of a timeline file, accepting both
    shapes in the tree: JSONL rows carrying one of LOAD_1M_KEYS (or a
    bare number), and the ``<stamp> { 1m 5m 15m }`` text the Zelda run
    receipts write.
    """
    try:
        text = Path(path).read_text()
    except OSError:
        return []
    samples = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("{") or line.startswith("["):
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            if isinstance(row, dict):
                for key in LOAD_1M_KEYS:
                    value = _number(row.get(key))
                    if value is not None:
                        samples.append(value)
                        break
                continue
        bare = _parse_float(line)
        if bare is not None:
            samples.append(bare)
            continue
        if "{" in line and "}" in line:
            inside = line[line.index("{") + 1:line.index("}")].split()
            if inside:
                value = _parse_float(inside[0])
                if value is not None:
                    samples.append(value)
    return samples


def load_reading(block_dir: Path, tag: str, band_high: float) -> dict:
    """This block's load contamination reading.

    Looks for a timeline beside the block's own child directory first
    (``<block_dir>/<tag>/loadavg_timeline.jsonl``, where a driver that
    samples during the block writes it) and then in the block directory
    itself. Flags the block when the MEAN 1 minute load over the block
    exceeds ``band_high``. The mean rather than the peak, because one
    spike while a build finishes is not the same fact as a whole block
    run beside another workload, and the grant's statistic is an average
    over the block.

    A block with no timeline reads ``flagged`` False with
    ``"no loadavg timeline"``, which is a statement that the box was not
    watched, not a statement that it was quiet. The report prints the
    count of unwatched blocks beside the flagged ones for exactly that
    reason.
    """
    candidates = []
    for name in TIMELINE_NAMES:
        candidates.append(block_dir / tag / name)
        candidates.append(block_dir / name)
    for path in candidates:
        samples = _timeline_samples(path)
        if samples:
            mean_1m = sum(samples) / len(samples)
            return {
                "timeline": str(path), "samples": len(samples),
                "mean_1m": mean_1m, "max_1m": max(samples),
                "band_high": band_high,
                "flagged": mean_1m > band_high,
                "reason": None,
            }
    return {"timeline": None, "samples": 0, "mean_1m": None, "max_1m": None,
            "band_high": band_high, "flagged": False,
            "reason": "no loadavg timeline"}


def read_block_dir(block_dir: Path, *, grant_entry: str, metric_by_arm: dict,
                    band_high: float) -> tuple:
    """Every granted block in one cycle directory, as
    ``(readings, refusals)``.

    A cycle directory names its arm and its granted tags in its own
    ``summary.json`` (falling back to ``cycle_receipt.json``), and this
    reads both rather than parsing the directory name: a name is a
    convention and the receipt is the record. A directory that cannot
    say which arm it ran, which tags the grant paid for, or that names
    another grant is refused with the reason and contributes to nothing.
    """
    summary = _json(block_dir / "summary.json") or {}
    receipt = _json(block_dir / "cycle_receipt.json") or {}
    if not summary and not receipt:
        return [], [{"block_dir": str(block_dir),
                     "reason": "no summary.json and no cycle_receipt.json"}]

    seen_grant = summary.get("grant_entry") or receipt.get("grant_entry")
    if seen_grant != grant_entry:
        return [], [{"block_dir": str(block_dir),
                     "reason": f"grant_entry is {seen_grant!r}, "
                               f"not {grant_entry!r}"}]

    arm = summary.get("arm") or receipt.get("arm")
    if not isinstance(arm, str) or not arm.strip():
        return [], [{"block_dir": str(block_dir),
                     "reason": "receipt names no arm"}]

    tags = summary.get("blocks_under_grant_tags")
    if not isinstance(tags, (list, tuple)) or not tags:
        tags = receipt.get("blocks_under_grant_tags")
    if not isinstance(tags, (list, tuple)) or not tags:
        return [], [{"block_dir": str(block_dir),
                     "reason": "receipt names no blocks_under_grant_tags"}]

    cycle_id = (summary.get("cycle_id") or receipt.get("cycle_id")
                or block_dir.name)
    metric = metric_by_arm.get(arm)
    readings, refusals = [], []
    for tag in tags:
        if not isinstance(tag, str) or not tag.strip():
            refusals.append({"block_dir": str(block_dir),
                             "reason": f"granted tag {tag!r} is not a name"})
            continue
        if metric is None:
            refusals.append({"block_dir": str(block_dir),
                             "reason": f"arm {arm!r} registers no gate "
                                       f"metric, so it has no statistic"})
            continue
        rows = _rows(block_dir / tag / "progress.jsonl")
        plan = _json(block_dir / f"{tag}_plan.json")
        readings.append({
            "block": f"{cycle_id}-{tag}",
            "block_dir": str(block_dir),
            "cycle_id": cycle_id,
            "tag": tag,
            "arm": arm,
            "metric": metric,
            "rows": len(rows),
            "S": block_statistic(rows, metric),
            "arming": armed_secs_by_pin_clock(
                rows, pin_threshold_from_plan(plan)),
            "load": load_reading(block_dir, tag, band_high),
        })
    return readings, refusals


def arm_series(readings: list) -> dict:
    """``{arm: [S per block in block order]}``, Nones kept.

    A None is a block whose statistic could not be read, and it stays in
    the series so the comparison voids on it. Dropping it here would
    score the arm on the blocks that happened to report, which is the
    coercion ``interval._as_blocks`` refuses by name.
    """
    series: dict = {}
    for reading in readings:
        series.setdefault(reading["arm"], []).append(reading["S"])
    return series


def arm_summary(series: dict) -> dict:
    """Per arm: block count, mean and sample sd of ``S``, or None with a
    reason when any block of the arm has no statistic.
    """
    out = {}
    for arm, values in sorted(series.items()):
        if any(value is None for value in values):
            out[arm] = {"m": len(values), "mean": None, "sd": None,
                        "reason": "one or more blocks carry no statistic"}
            continue
        mean = sum(values) / len(values)
        sd = None
        if len(values) > 1:
            sd = math.sqrt(sum((v - mean) ** 2 for v in values)
                           / (len(values) - 1))
        out[arm] = {"m": len(values), "mean": mean, "sd": sd,
                    "reason": None if len(values) > 1
                    else "one block, no within-arm spread"}
    return out


def argmax_ranking(series: dict, summary: dict, *, delta: float) -> dict:
    """The primary verdict: ``argmax_i mean(S_i)``, with the grant
    entry's own error bound beside it.

    The bound is the identification form the entry cites from ch33 of
    the bandit-algorithms knowledge base, ``m >= 4 ln((k - 1) / delta)
    / d^2``, inverted to the smallest standardised gap this budget
    resolves at error probability ``delta``:
    ``d_min = sqrt(4 ln((k - 1) / delta) / m)``. ``m`` is the SMALLEST
    per-arm block count, because uniform exploration's guarantee is the
    weakest arm's, and ``m_uniform`` says whether the counts were equal
    at all.

    ``sigma_pool`` is the grant's own pooled within-arm sd on ``n - k``
    degrees of freedom, so ``d_min_cells`` and ``d_min_percent`` are
    measured on this grant rather than on the prior. The reading is
    reported whether or not the observed gap clears it:
    ``top_gap_sigma`` under ``d_min_sigma`` means the ranking is the
    recommendation the grant registered and its error probability is
    larger than delta, which is a statement about the budget and not a
    reason to withhold the ranking.

    ``k_arms`` is the number of arms that CARRY a statistic and are
    therefore in the ranking, and it is the same k the pooled sigma is
    computed on. ``arms_in_grant`` is the number the grant ran. They
    differ when an arm has a block whose statistic could not be read,
    and reporting the larger number as k would size the bound on arms
    the ranking does not contain.
    """
    ranked = [(arm, summary[arm]["mean"]) for arm in summary
              if summary[arm]["mean"] is not None]
    ranked.sort(key=lambda pair: pair[1], reverse=True)
    out = {
        "ranking": [{"arm": arm, "mean_S": mean} for arm, mean in ranked],
        "argmax": ranked[0][0] if ranked else None,
        "delta": delta,
        "k_arms": len(ranked),
        "arms_in_grant": len(series),
        "m_min": None, "m_uniform": None,
        "d_min_sigma": None, "d_min_cells": None, "d_min_percent": None,
        "sigma_pool": None, "grand_mean_S": None,
        "top_gap_cells": None, "top_gap_sigma": None,
        "top_gap_at_or_above_d_min": None,
        "reason": None,
    }
    counts = [summary[arm]["m"] for arm, _mean in ranked]
    if counts:
        out["m_min"] = min(counts)
        out["m_uniform"] = len(set(counts)) == 1
    if len(ranked) < 2:
        out["reason"] = "fewer than two arms carry a statistic"
        return out

    complete = [values for arm, values in series.items()
                if summary.get(arm, {}).get("mean") is not None]
    try:
        pool = pooled_sigma(complete)
    except IntervalInputError as exc:
        out["reason"] = f"no pooled sigma: {exc}"
        return out
    out["sigma_pool"] = pool["sigma"]
    flat = [v for values in complete for v in values]
    out["grand_mean_S"] = sum(flat) / len(flat)
    out["top_gap_cells"] = ranked[0][1] - ranked[1][1]

    k = out["k_arms"]
    m = out["m_min"]
    if k < 2:
        out["reason"] = "the bound needs at least two arms"
        return out
    if not m or m < 1:
        out["reason"] = "the bound needs at least one block an arm"
        return out
    d_min = math.sqrt(4.0 * math.log((k - 1) / delta) / m)
    out["d_min_sigma"] = d_min
    out["d_min_cells"] = d_min * pool["sigma"]
    if out["grand_mean_S"]:
        out["d_min_percent"] = out["d_min_cells"] / out["grand_mean_S"] * 100.0
    if pool["sigma"] > 0:
        out["top_gap_sigma"] = out["top_gap_cells"] / pool["sigma"]
        out["top_gap_at_or_above_d_min"] = out["top_gap_sigma"] >= d_min
    return out


def interval_reading(pilot: list, control: list, pooled: list, *,
                      delta_min: Optional[float], confidence: float) -> dict:
    """One arm against the reference under the registered interval rule.

    Every guard ``src/forge/loop.py::_stage2_interval`` applies before it
    calls ``interval_verdict`` is applied here, in the same order and
    under the same reason strings imported from that module: an absent
    ``delta_min``, an empty pilot or control series, a None anywhere in
    either, a pooled arm that is empty or carries a None, and finally an
    ``IntervalInputError``. So a comparison this reports VOID is a
    comparison the gate reports VOID, for the same reason, and the
    verdict itself comes from ``src/forge/interval.py`` rather than from
    arithmetic repeated here.
    """
    if delta_min is None:
        return {"verdict": VERDICT_VOID, "reason": REASON_DELTA_MIN_ABSENT}
    if not pilot:
        return {"verdict": VERDICT_VOID, "reason": REASON_PILOT_BLOCKS_ABSENT}
    if not control:
        return {"verdict": VERDICT_VOID, "reason": REASON_CONTROL_BLOCKS_ABSENT}
    if any(value is None for value in pilot):
        return {"verdict": VERDICT_VOID, "reason": REASON_PILOT_METRIC_ABSENT}
    if any(value is None for value in control):
        return {"verdict": VERDICT_VOID, "reason": REASON_CONTROL_METRIC_ABSENT}
    for arm in pooled:
        if not arm or any(value is None for value in arm):
            return {"verdict": VERDICT_VOID,
                    "reason": REASON_POOLED_BLOCKS_ABSENT}
    try:
        reading = interval_verdict(pilot, control, delta_min,
                                    pooled_blocks=pooled,
                                    confidence=confidence)
    except IntervalInputError as exc:
        return {"verdict": VERDICT_VOID, "reason": REASON_INTERVAL_INPUT,
                "error": str(exc)}
    reading["reason"] = None
    return reading


def interval_table(series: dict, *, reference_arm: str,
                    delta_min: Optional[float], confidence: float) -> dict:
    """Every non-reference arm against the reference arm, pooled over
    every arm in the grant.

    The pool is the grant's arms and not the pair in hand, because
    ``k`` and the degrees of freedom are properties of the grant: at
    21 blocks over 3 arms that is df 18 and the half-width the design
    was sized on, and pooling only the pair would report df 12 and a
    wider interval than the grant registered.
    """
    pooled = [values for values in series.values() if values]
    rows = []
    for arm in sorted(series):
        if arm == reference_arm:
            continue
        rows.append({
            "arm": arm, "reference": reference_arm,
            "reading": interval_reading(series.get(arm, []),
                                         series.get(reference_arm, []),
                                         pooled, delta_min=delta_min,
                                         confidence=confidence),
        })
    return {"reference_arm": reference_arm, "delta_min": delta_min,
            "confidence": confidence, "comparisons": rows,
            "reference_present": bool(series.get(reference_arm))}


def machine_excluded_log(attended_log: Path, dest: Path) -> dict:
    """Write BL-5's view of an attended log to ``dest`` and say what it
    dropped.

    BL-5 (Matthew, 2026-09-08 09:30): a machine-written declaration does
    not count as review, and it supersedes an earlier row naming the
    same batch, matched on ``(frozenset(covers), grant_entry)`` rather
    than on list order. Both halves are applied here, on the input,
    so the ratio arithmetic that reads the filtered file is still
    ``src/forge/block.py``'s own and nothing about proration is
    repeated in this file.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows, kept, dropped = [], [], []
    try:
        lines = Path(attended_log).read_text().splitlines()
    except OSError:
        lines = []
    for line in lines:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        rows.append((line, row if isinstance(row, dict) else {}))

    def batch_key(row):
        covers = row.get("covers")
        if not isinstance(covers, (list, tuple)):
            return None
        return (frozenset(str(c) for c in covers), row.get("grant_entry"))

    machine_batches = {batch_key(row) for _line, row in rows
                       if row.get("writer") == "machine"}
    machine_batches.discard(None)
    for line, row in rows:
        if row.get("writer") == "machine":
            dropped.append({"row": line, "why": "writer is machine"})
            continue
        key = batch_key(row)
        if key is not None and key in machine_batches:
            dropped.append({"row": line,
                            "why": "superseded by a machine-written row "
                                   "naming the same batch"})
            continue
        kept.append(line)
    dest.write_text("\n".join(kept) + ("\n" if kept else ""))
    return {"path": str(dest), "kept": len(kept), "dropped": dropped}


def index_rows_for_grant(block_index: Path, grant_entry: str) -> list:
    """``[{"block", "run_lock_hours"}]`` for every row of
    ``runs/forge/blocks.jsonl`` under this grant, in file order.

    An inventory read only. The ratio arithmetic over these ids is
    ``block.read_block_leverage`` and ``loop.leverage``, which do their
    own filtering of the same file; nothing about proration is decided
    here.
    """
    out = []
    for row in _rows(block_index):
        if row.get("grant_entry") != grant_entry:
            continue
        block = row.get("block")
        hours = _number(row.get("run_lock_hours"))
        if isinstance(block, str) and block.strip() and hours is not None:
            out.append({"block": block, "run_lock_hours": hours})
    return out


def leverage_section(*, block_index: Path, attended_log: Path,
                      filtered_log: Path, grant_entry: str) -> dict:
    """The grant's leverage, read twice: as the tree computes it today,
    and with BL-5's machine-written rows excluded.

    Per block through ``block.read_block_leverage`` and pooled over the
    grant through ``loop.leverage``, which are the shipped functions;
    the only difference between the two readings is which attended log
    they are pointed at. ``agree`` says whether the two pooled readings
    match, which they do once BL-5 has landed in
    ``src/forge/block.py`` and the filter has nothing left to do.
    """
    index_rows = index_rows_for_grant(block_index, grant_entry)
    blocks = [(row["block"], {"cycle_id": row["block"],
                              "run_lock_hours": row["run_lock_hours"]})
              for row in index_rows]

    def read(log: Path) -> dict:
        return {
            "per_block": [read_block_leverage(row["block"], attended_log=log,
                                              block_index=block_index)
                          for row in index_rows],
            "pooled": cycle_leverage(blocks, attended_log=log,
                                      block_index=block_index),
        }

    shipped = read(attended_log)
    filtered = read(filtered_log)
    return {
        "ratio_floor": RATIO_FLOOR,
        "indexed_blocks": len(index_rows),
        "as_the_tree_reads_it": shipped,
        "machine_written_excluded": filtered,
        "agree": shipped["pooled"] == filtered["pooled"],
    }


def registry_metrics(arms=ARMS) -> dict:
    """``{arm name: gate metric or None}`` and the interval-rule floor
    each arm registers, straight off ``src/forge/registry.py`` through
    ``gate_metric``, ``gate_rule`` and ``gate_threshold``. The report
    never spells a metric name or a floor of its own: the registry entry
    is what the grant pre-registered and what ``proposal._stage2_from_arm``
    stamps onto a frozen proposal.
    """
    metrics, floors = {}, {}
    for arm in arms:
        metrics[arm.name] = gate_metric(arm)
        if gate_rule(arm) == GATE_RULE_INTERVAL:
            floors[arm.name] = gate_threshold(arm, None)
    return {"metric_by_arm": metrics, "delta_min_by_arm": floors,
            "reference_arms": [a.name for a in arms
                               if a.kind == REFERENCE_KIND]}


def resolve_delta_min(floors: dict, arms_in_grant: list,
                       override: Optional[float]) -> tuple:
    """``(delta_min, reason)``. The override wins. Otherwise every arm
    in the grant that registers an interval-rule floor must register the
    SAME one, because one interval is being read against one floor; two
    floors in a pool is a refusal, not an average.
    """
    if override is not None:
        return override, "given on the command line"
    seen = {floors[arm] for arm in arms_in_grant if arm in floors}
    if not seen:
        return None, "no arm in this grant registers an interval-rule floor"
    if len(seen) > 1:
        return None, f"arms register different floors: {sorted(seen)}"
    return seen.pop(), "registered by every interval-rule arm in the pool"


def build_report(*, blocks_dir: Path, grant_entry: str, block_index: Path,
                  attended_log: Path, out_dir: Path, delta: float,
                  delta_min: Optional[float], confidence: float,
                  band_high: float, reference_arm: Optional[str]) -> dict:
    """The whole analysis as one dict, which is also the JSON written."""
    registry = registry_metrics()
    children = []
    if blocks_dir.is_dir():
        children = sorted(p for p in blocks_dir.iterdir() if p.is_dir())
    readings, refusals = [], []
    for child in children:
        got, refused = read_block_dir(
            child, grant_entry=grant_entry,
            metric_by_arm=registry["metric_by_arm"], band_high=band_high)
        readings.extend(got)
        refusals.extend(refused)

    series = arm_series(readings)
    summary = arm_summary(series)
    if reference_arm is None:
        present = [name for name in registry["reference_arms"]
                   if name in series]
        reference_arm = present[0] if present else (
            registry["reference_arms"][0] if registry["reference_arms"]
            else None)
    floor, floor_reason = resolve_delta_min(
        registry["delta_min_by_arm"], sorted(series), delta_min)

    flagged = [r["block"] for r in readings if r["load"]["flagged"]]
    quiet = [r for r in readings if not r["load"]["flagged"]]
    quiet_series = arm_series(quiet)
    quiet_summary = arm_summary(quiet_series)

    filtered = machine_excluded_log(
        attended_log, out_dir / "attended_machine_excluded.jsonl")

    return {
        "grant_entry": grant_entry,
        "blocks_dir": str(blocks_dir),
        "block_index": str(block_index),
        "attended_log": str(attended_log),
        "registry": registry,
        "reference_arm": reference_arm,
        "delta_min": floor,
        "delta_min_source": floor_reason,
        "confidence": confidence,
        "load_band_high": band_high,
        "blocks": readings,
        "refusals": refusals,
        "arms": summary,
        "ranking": argmax_ranking(series, summary, delta=delta),
        "intervals": interval_table(series, reference_arm=reference_arm,
                                     delta_min=floor, confidence=confidence),
        "contamination": {
            "band_high": band_high,
            "flagged_blocks": flagged,
            "unwatched_blocks": [r["block"] for r in readings
                                 if r["load"]["reason"]],
            "arms_without_flagged_blocks": quiet_summary,
            "ranking_without_flagged_blocks": argmax_ranking(
                quiet_series, quiet_summary, delta=delta),
            "intervals_without_flagged_blocks": interval_table(
                quiet_series, reference_arm=reference_arm, delta_min=floor,
                confidence=confidence),
        },
        "leverage": leverage_section(
            block_index=block_index, attended_log=attended_log,
            filtered_log=Path(filtered["path"]), grant_entry=grant_entry),
        "attended_filter": filtered,
        "claims_moved": False,
    }


def _fmt(value, digits=4) -> str:
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _ranking_lines(ranking: dict) -> list:
    lines = ["| arm | mean S |", "|---|---|"]
    for row in ranking["ranking"]:
        lines.append(f"| {row['arm']} | {_fmt(row['mean_S'])} |")
    lines += [
        "",
        f"argmax: {_fmt(ranking['argmax'])}; k {_fmt(ranking['k_arms'])} "
        f"of {_fmt(ranking['arms_in_grant'])} arms in the grant, "
        f"m {_fmt(ranking['m_min'])} (uniform: {_fmt(ranking['m_uniform'])}), "
        f"delta {_fmt(ranking['delta'])}",
        f"sigma_pool {_fmt(ranking['sigma_pool'])} cells; grand mean "
        f"{_fmt(ranking['grand_mean_S'])} cells",
        f"smallest standardised gap this budget resolves: "
        f"{_fmt(ranking['d_min_sigma'], 6)} sigma = "
        f"{_fmt(ranking['d_min_cells'])} cells = "
        f"{_fmt(ranking['d_min_percent'])} percent of the grand mean",
        f"observed top gap: {_fmt(ranking['top_gap_cells'])} cells = "
        f"{_fmt(ranking['top_gap_sigma'])} sigma; at or above the bound: "
        f"{_fmt(ranking['top_gap_at_or_above_d_min'])}",
    ]
    if ranking["reason"]:
        lines.append(f"not fully read: {ranking['reason']}")
    return lines


def _interval_lines(table: dict) -> list:
    lines = [
        f"reference arm: {_fmt(table['reference_arm'])}; delta_min "
        f"{_fmt(table['delta_min'])}; confidence {_fmt(table['confidence'])}",
        "",
        "| arm | verdict | D | sigma_pool | SE | t | interval | df | reason |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in table["comparisons"]:
        r = row["reading"]
        interval = "none"
        if r.get("ci_low") is not None:
            interval = f"[{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]"
        lines.append(
            f"| {row['arm']} | {r['verdict']} | {_fmt(r.get('d'))} | "
            f"{_fmt(r.get('sigma_pool'))} | {_fmt(r.get('se'))} | "
            f"{_fmt(r.get('t_crit'), 5)} | {interval} | "
            f"{_fmt(r.get('df'))} | {_fmt(r.get('reason'))} |")
    return lines


def render_markdown(report: dict) -> str:
    """The human-read half. Every number in it is in the JSON beside it,
    under the same name.
    """
    lines = [
        f"# Grant report: {report['grant_entry']}",
        "",
        "Post-hoc analysis only. This report moves no claim: it writes "
        "nothing outside its own output directory, and it registers, "
        "banks and retracts nothing.",
        "",
        f"- blocks directory: `{report['blocks_dir']}`",
        f"- block index: `{report['block_index']}`",
        f"- attended log: `{report['attended_log']}`",
        f"- decision statistic S: the mean of the arm's registered gate "
        f"metric over a block's own progress grid",
        f"- delta_min: {_fmt(report['delta_min'])} "
        f"({report['delta_min_source']})",
        f"- load band high: {_fmt(report['load_band_high'])} "
        f"(1 minute load, solver alone reads 8 to 9 on this box)",
        "",
        "## Blocks",
        "",
        "| block | arm | rows | S | armed secs by pin clock | mean 1m load | "
        "flagged |",
        "|---|---|---|---|---|---|---|",
    ]
    for block in report["blocks"]:
        lines.append(
            f"| {block['block']} | {block['arm']} | {block['rows']} | "
            f"{_fmt(block['S'])} | {_fmt(block['arming']['armed_secs'], 2)} | "
            f"{_fmt(block['load']['mean_1m'], 2)} | "
            f"{_fmt(block['load']['flagged'])} |")

    lines += ["", "## Arms", "",
              "| arm | blocks | mean S | sd S | note |", "|---|---|---|---|---|"]
    for arm, stats in report["arms"].items():
        lines.append(f"| {arm} | {stats['m']} | {_fmt(stats['mean'])} | "
                     f"{_fmt(stats['sd'])} | {_fmt(stats['reason'])} |")

    lines += ["", "## Argmax ranking, primary", ""]
    lines += _ranking_lines(report["ranking"])
    lines += ["", "## Interval rule, secondary "
                  "(src/forge/interval.py, blocks the unit)", ""]
    lines += _interval_lines(report["intervals"])

    contamination = report["contamination"]
    lines += [
        "", "## Load contamination", "",
        f"flagged blocks (mean 1 minute load above "
        f"{_fmt(contamination['band_high'])}): "
        f"{contamination['flagged_blocks'] or 'none'}",
        f"blocks with no timeline, so unwatched rather than quiet: "
        f"{contamination['unwatched_blocks'] or 'none'}",
        "", "### Ranking with the flagged blocks dropped", "",
    ]
    lines += _ranking_lines(contamination["ranking_without_flagged_blocks"])
    lines += ["", "### Interval rule with the flagged blocks dropped", ""]
    lines += _interval_lines(contamination["intervals_without_flagged_blocks"])

    lev = report["leverage"]
    lines += [
        "", "## Leverage", "",
        f"floor {_fmt(lev['ratio_floor'])} machine hours per attended hour; "
        f"{lev['indexed_blocks']} indexed blocks under this grant",
        "",
        "| reading | attended hours | machine hours | ratio | ratio_ok | "
        "reason |",
        "|---|---|---|---|---|---|",
    ]
    for name in ("as_the_tree_reads_it", "machine_written_excluded"):
        pooled = lev[name]["pooled"]
        lines.append(
            f"| {name} | {_fmt(pooled['attended_hours'])} | "
            f"{_fmt(pooled['run_lock_hours'])} | {_fmt(pooled['ratio'])} | "
            f"{_fmt(pooled['ratio_ok'])} | {_fmt(pooled['ratio_reason'])} |")
    lines += [
        "",
        f"the two readings agree: {_fmt(lev['agree'])}. BL-5's "
        f"machine-written rule is landed in `src/forge/block.py`, so a "
        f"disagreement here means one of the two has drifted from the "
        f"other; the filtered log is at "
        f"`{report['attended_filter']['path']}` and dropped "
        f"{len(report['attended_filter']['dropped'])} row(s).",
    ]

    if report["refusals"]:
        lines += ["", "## Refusals", ""]
        for refusal in report["refusals"]:
            lines.append(f"- `{refusal['block_dir']}`: {refusal['reason']}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Post-hoc analysis of a Forge grant. Reads block "
                    "directories, writes one Markdown report and one JSON. "
                    "Moves no claim.")
    parser.add_argument("--blocks-dir", default=str(ROOT / "runs/forge/cv_hall"),
                        help="directory holding the grant's cycle directories")
    parser.add_argument("--grant-entry", required=True,
                        help="the grant anchor every counted block must carry")
    parser.add_argument("--out", required=True,
                        help="output directory; the only path this writes")
    parser.add_argument("--block-index", default=str(DEFAULT_BLOCK_INDEX))
    parser.add_argument("--attended-log", default=str(DEFAULT_ATTENDED_LOG))
    parser.add_argument("--delta", type=float, default=DEFAULT_DELTA,
                        help="identification error probability for the argmax "
                             "bound")
    parser.add_argument("--delta-min", type=float, default=None,
                        help="interval-rule floor; default is the one every "
                             "interval-rule arm in the pool registers")
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--load-band-high", type=float,
                        default=DEFAULT_LOAD_BAND_HIGH)
    parser.add_argument("--reference-arm", default=None,
                        help="default is the registry's own reference arm")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = build_report(
        blocks_dir=Path(args.blocks_dir), grant_entry=args.grant_entry,
        block_index=Path(args.block_index),
        attended_log=Path(args.attended_log), out_dir=out_dir,
        delta=args.delta, delta_min=args.delta_min,
        confidence=args.confidence, band_high=args.load_band_high,
        reference_arm=args.reference_arm)

    (out_dir / "grant_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    (out_dir / "grant_report.md").write_text(render_markdown(report))
    print(f"wrote {out_dir / 'grant_report.md'}")
    print(f"wrote {out_dir / 'grant_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
