"""The Forge loop: propose, pilot, gate, review (FORGE_SPEC_2026-09-01.md
Section 3). Piece (d) calls piece (f)'s ``run_block`` for every pilot;
``run_block`` never calls back into this module.

``forge_gate`` is the deterministic three-stage split-verdict gate
(never a model): stage 1 ARMED/VOID on the arm's own activity counter,
stage 2 on the pre-registered metric read against a matched control,
stage 3 PREMISE_CROSSED/PREMISE_STALE reported but never required for
registration. ``forge_cycle`` orchestrates one cycle over a wall's
registry selection: a null candidate (in-situ negative control, must
read VOID or the whole cycle is VOID), up to ``k`` designed proposals
each refuted/repaired/piloted/gated, and registration of the first
MECHANISM_VALIDATED survivor.

Stage 2 reads one of two rules, and the proposal's own registration
says which. The threshold rule is the original: one pilot reading
against one control reading, MECHANISM_VALIDATED when the delta
clears the pre-registered threshold and MECHANISM_FAIL when it does
not. The interval rule is the grant 2 registration
(``src/forge/interval.py``, spec addendum of 2026-09-08): a confidence
interval on the difference of per-block arm means against the grant's
pre-registered ``delta_min``, which reads MECHANISM_VALIDATED wholly
above it, MECHANISM_FAIL wholly below it, and MECHANISM_INDETERMINATE
when it straddles. The third verdict is the one a grant needs to say
"these blocks did not settle it": under the threshold rule that
reading came out as MECHANISM_FAIL, which claims the mechanism was
ruled out, and no budget makes a two-valued rule able to say
otherwise. A proposal that registers ``delta_min`` (or
``rule: "interval"``) and hands the gate scalar readings reads VOID
rather than falling back to the threshold rule, for the reason the
absent-metric check exists: a rule that was not run has not failed.

Every proposal is frozen (``proposal.freeze_proposal``) immediately
before its pilot and re-verified (``proposal.verify_frozen``)
immediately after -- a mismatch is the Section 4 row (d) FAIL
condition ("a proposal edited after pilot start") and raises rather
than silently gating a proposal that was not the one piloted.

Every cycle opens with its OWN positive-control block
(``POSITIVE_CONTROL_TAG``), before the null candidate: a bounded block
with its own out directory and its own sandboxed root-state copy, whose
plan carries ``inject_wrongful_reset: True``. The runner corrupts that
copy under a live child and the watchdog is meant to trip on it, so the
abort is the expected outcome, and this block alone skips the
aborted/watchdog checks that void the cycle for every other block. The
cycle re-derives ``caught`` from the receipt's own
``injected_done``/``abort_reason``/``injected_sha``/``root_sha_at_trip``
(``check_positive_control``) rather than trusting the field, and refuses
to launch a single further block when the control did not catch or when
the receipt disagrees with its own fields. The control does not count
against the grant's block allowance (``blocks_under_grant`` in the cycle
receipt, and the CLAIMS.md addendum of 2026-09-03). Before this,
``_default_block_plan`` hardcoded the flag to False and was the only
plan builder in the tree, so no cycle could ever run the control its
receipts recorded, and a working one would have voided the cycle it was
there to validate.

The leverage ratio is read, not only reported (spec addendum of
2026-09-03, Clause B). ``leverage`` derives machine-hours-under-lock per
attended-hour from the blocks a cycle has run, and ``forge_cycle`` reads
VOID at the two points a cycle would otherwise settle on a verdict:
before a validated proposal registers, and at the end of the proposal
loop. An attended log with nothing in it is an unmeasured ratio, which
reads VOID under its own stop reason rather than passing by default.

The denominator of that ratio is HUMAN minutes, and only a person
states them (spec addendum of 2026-09-04, Clause D), declared once over
a BATCH of blocks (spec addendum of 2026-09-07, Clause E). ``leverage``
reads the declarations covering the cycle's blocks rather than a column
of the receipts: run-lock hours summed, attended hours summed from each
block's prorated share of the declaration covering it, machine hours
divided by attended hours, floor unchanged at 6.0. Summed, not the
maximum Clause D took, because a block's share is now its own and the
shares of one declaration add back up to the minutes declared -- under
Clause D every block read the whole log, so summing would have
multiplied one operator's hours by the block count.

A block no declaration covers reads unreviewed, and one unreviewed
block makes the cycle unreviewed: its machine hours are real and its
attended hours are unknown, so a ratio over the rest would count the
machine time and drop the review. That reads ``leverage_ratio_unmeasured``
and Clause B reads it VOID, which is the same treatment an empty log
already had.

Declarations are normally written after the blocks they cover, so a
cycle that settles before anyone has reviewed it reads unreviewed and
registers nothing. That is a real consequence of the ruling and is
named in the Clause E addendum, not worked around here. Block 1 of the
cv_hall grant read 1.1371 because its driver logged the block's
duration as attended time; under Clause D's retired per-block default
it reads 1.7714; under Clause E it reads unreviewed, and all three are
VOID.

``forge_cycle`` writes ``runs/forge/<wall>/<cycle>/cycle_receipt.json``
on every path that returns a result, naming every block receipt's own
path and the cycle's verdicts (spec Section 4, live-validation point
4). It also carries each block's whole receipt into the returned
result rather than four fields of it: the grant judges a cycle on
attended hours beside run-lock hours, the watchdog-trip sum, the
positive control and the banked list, and dropping those here left a
cycle unable to answer for itself.

Nothing here writes CLAIMS.md. Registration of a validated ``arm``
proposal renders a FORGE ledger entry (piece (e)) to
``runs/forge/<wall>/<cycle>/CLAIMS_ENTRY.md``; landing that text into
CLAIMS.md is a separate commit under the owner's name (spec Section
2e). Discards -- refuter rejections and non-validated gate readings
alike -- are appended to ``runs/forge/<wall>/<cycle>/discards.jsonl``
with their stage and reason, per spec Section 3's "never silently
retried under a new name."
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from src.forge import grant as grant_mod
from src.forge import proposal as proposal_mod
from src.forge import registry as registry_mod
from src.forge.block import RATIO_FLOOR as _RATIO_FLOOR
from src.forge.block import RATIO_REASON_NO_DECLARATION as _NO_DECLARATION
from src.forge.block import resolve_attended_hours as _resolve_attended_hours
from src.forge.block import positive_control_caught as _positive_control_caught
from src.forge.block import run_block as _real_run_block
from src.forge.block import write_json_atomic as _write_json_atomic
from src.forge.interval import DEFAULT_CONFIDENCE as _DEFAULT_CONFIDENCE
from src.forge.interval import IntervalInputError as _IntervalInputError
from src.forge.interval import VERDICT_FAIL, VERDICT_INDETERMINATE, VERDICT_VALIDATED
from src.forge.interval import interval_verdict as _interval_verdict
from src.forge.ledger import render_entry as _real_render_entry

REPO = Path(__file__).resolve().parent.parent.parent
DEFAULT_FORGE_RUNS_DIR = REPO / "runs" / "forge"

#: Where the review declarations and the block index live by default.
#: One pair per tree, shared by every cycle, because a person's sitting
#: covers whatever blocks it covers and does not stop at a cycle
#: boundary (Clause E, spec addendum of 2026-09-07).
DEFAULT_ATTENDED_LOG = DEFAULT_FORGE_RUNS_DIR / "attended.jsonl"
DEFAULT_BLOCK_INDEX = DEFAULT_FORGE_RUNS_DIR / "blocks.jsonl"
#: Spec Section 2e "Output paths": every FORGE ledger entry lands here
#: too, alongside its CLAIMS_ENTRY.md, as the queue registration feeds
#: (scripts/engine_driver.py's own ``PROPOSED`` constant, same path).
DEFAULT_PROPOSED_CLAIMS_PATH = REPO / "runs" / "engine" / "proposed_claims.jsonl"

#: Stage-3 clause presence does not change registration -- a candidate
#: that crosses stage 3 while its matched control ALSO crosses it is
#: the taxonomy's own falsifier of the wall's classification, reported
#: as such, never credited to the candidate as a pass (spec Section 3;
#: test_gate_reports_control_crossing_as_falsifier).
STAGE3_CROSSED = "PREMISE_CROSSED"
STAGE3_STALE = "PREMISE_STALE"
#: A reading whose extractor evaluated no stage-3 clause. STALE is a
#: measured negative -- the premise was evaluated and did not hold --
#: and reporting it for a reading that was never evaluated is the
#: constructed-signal defect class in stage-3 clothing. Spec Section 3
#: keeps stage 3 "reported, never required", so UNMEASURED changes no
#: registration outcome; it changes what the receipt claims.
STAGE3_UNMEASURED = "PREMISE_UNMEASURED"

VERDICT_VOID = "VOID"
#: VERDICT_VALIDATED, VERDICT_FAIL and VERDICT_INDETERMINATE are
#: imported from ``src/forge/interval.py`` rather than re-declared
#: here: the module that decides a stage-2 verdict is the one place
#: its spelling lives, so a third verdict cannot arrive under two
#: names. VOID stays here because it is this module's own reading, set
#: at stage 1 and on every rule-not-run path, never by the rule.

#: The stage-2 verdicts a gate can return, in one tuple a receipt
#: writer or a caller can check membership against. Three since the
#: spec addendum of 2026-09-08; the threshold rule still returns only
#: the first two, and INDETERMINATE reaches a receipt only from a
#: proposal that registered the interval rule.
STAGE2_VERDICTS = (VERDICT_VALIDATED, VERDICT_FAIL, VERDICT_INDETERMINATE)

#: The key a reading carries its per-block statistic under, one number
#: per block, for the interval rule. Blocks are the unit of
#: replication and rows are not (``src/forge/interval.py``), so this
#: is a list with one entry per block and never one per progress row.
BLOCK_VALUES_KEY = "block_values"

#: The ``gate.stage2.rule`` spelling that registers the interval rule.
#: A registered ``delta_min`` also selects it, because a proposal that
#: names a floor has registered the rule that uses one. The spelling is
#: the registry's (``registry.GATE_RULE_INTERVAL``): ``proposal.py``
#: stamps it from ``registry.gate_rule``, so the string a proposal
#: registers and the string this gate matches are one constant.
STAGE2_RULE_INTERVAL = registry_mod.GATE_RULE_INTERVAL

#: Reasons for a VOID the interval rule reads before it runs. Separate
#: strings from the absent-metric pair below, because "this arm's
#: progress rows never carried the metric" and "this proposal
#: registered the interval rule and was handed a scalar reading" are
#: different defects with different owners: the first is the solver's
#: telemetry, the second is the runner that assembled the readings.
REASON_PILOT_BLOCKS_ABSENT = "PILOT_BLOCK_VALUES_ABSENT"
REASON_CONTROL_BLOCKS_ABSENT = "CONTROL_BLOCK_VALUES_ABSENT"
REASON_POOLED_BLOCKS_ABSENT = "POOLED_BLOCK_VALUES_ABSENT"
REASON_DELTA_MIN_ABSENT = "INTERVAL_DELTA_MIN_ABSENT"
REASON_INTERVAL_INPUT = "INTERVAL_INPUT_INVALID"

#: Reasons for a VOID on an absent metric (BL-2, commit 8bda65b).
#: Read by both stage-2 rules: under the threshold rule a scalar
#: ``metric_value`` of None is the progress row lacking the key, and
#: under the interval rule a None anywhere in ``block_values`` is the
#: same defect in one of the blocks.
REASON_PILOT_METRIC_ABSENT = "PILOT_METRIC_ABSENT"
REASON_CONTROL_METRIC_ABSENT = "CONTROL_METRIC_ABSENT"

CYCLE_VALIDATED = "MECHANISM_VALIDATED"
CYCLE_ALL_VOID_OR_FAIL = "ALL_VOID_OR_FAIL"
CYCLE_VOID = "VOID"

#: The tag of the cycle's own positive-control block. Every other block
#: in a cycle runs under the grant's block count; this one does not (see
#: ``blocks_under_grant`` in ``write_cycle_receipt`` and the CLAIMS.md
#: addendum of 2026-09-03 under FORGE-GRANT-cv_hall-2026-09-01). It is
#: also the one block whose abort is the expected outcome, so the
#: aborted/watchdog checks that void a cycle deliberately skip it.
POSITIVE_CONTROL_TAG = "positive_control"

#: The control block's own clock ceiling, in seconds. Spec Section 4 row
#: (f) states the shape the control takes against a real child:
#: ``inject_wrongful_reset:true`` on a three-minute block. The control
#: exists to show the watchdog firing, not to search, so it takes the
#: smaller of this and whatever the cycle's budget asked for.
POSITIVE_CONTROL_MAX_SECS = 180.0

#: Stop reasons this module sets on a cycle the positive control voids.
#: Three separate strings, because the three cases a reader has to tell
#: apart are "the control block left no positive_control mapping at
#: all", "it ran and the watchdog did not catch the injection", and "the
#: receipt's own fields do not re-derive to the verdict it reports".
STOP_CONTROL_MISSING = "positive_control_receipt_missing"
STOP_CONTROL_NOT_CAUGHT = "positive_control_not_caught"
STOP_CONTROL_DISAGREES = "positive_control_receipt_disagrees"

#: Stop reasons for the leverage ratio (spec Section 4 live-validation
#: point 4, and the dated Clause B addendum of 2026-09-03). Separate
#: strings for "nobody logged an attended hour" and "the hours were
#: logged and the ratio is under the floor": one is a missing reading,
#: the other is a reading that failed, and a cycle receipt that cannot
#: tell them apart cannot be acted on.
STOP_RATIO_UNMEASURED = "leverage_ratio_unmeasured"
STOP_RATIO_BELOW_FLOOR = "leverage_ratio_below_floor"

#: Stop reason for a cycle run with ``stop_after_positive_control=True``:
#: the control ran and caught, and the cycle then ended with no block
#: launched under the grant. It is a separate string from every other
#: stop reason here because the thing a reader has to be able to tell
#: apart is "this cycle stopped by request after showing the watchdog
#: fire" from "this cycle stopped because something went wrong", and the
#: two land on the same verdict.
STOP_CONTROL_ONLY = "stopped_after_positive_control"

#: Stop reasons for the grant's block ceiling (FORGE-GRANT addenda; the
#: second cv_hall grant's "at most 21 blocks"). Two strings, because the
#: two states a reader has to tell apart are "this cycle runs under a
#: grant and nobody told it the grant's size" and "the grant's blocks
#: are spent". The first is a caller defect and costs nothing; the
#: second is the ceiling doing its job.
STOP_GRANT_CEILING_UNSET = "grant_ceiling_unset"
STOP_GRANT_EXHAUSTED = "grant_blocks_exhausted"

#: Prefix on the stop reason of a cycle whose body raised; the
#: exception's class name is appended, so a cycle killed by a freeze
#: check reads ``exception:FrozenProposalError``. It exists because the
#: grant's ceiling is counted from cycle receipts
#: (``grant.py::blocks_spent_under_grant``) and a ``raise`` used to skip
#: the write, so a block that had already run was spend nobody could
#: see. A separate string from every other stop reason here for the
#: usual reason: "this cycle crashed" and "this cycle refused" are
#: different states, and a receipt that cannot tell them apart cannot be
#: acted on.
STOP_EXCEPTION_PREFIX = "exception:"


def _stage2_registers_interval(stage2_cfg: Mapping[str, Any]) -> bool:
    """True when the proposal's own frozen stage 2 registers the
    interval rule, by either spelling: ``rule: "interval"``, or a
    ``delta_min`` (a proposal that pre-registers a floor has registered
    the rule that reads one). Read off the frozen proposal and never
    off the readings, so which rule a gate ran is fixed before the
    pilot launches rather than by what the runner happened to hand it.
    """
    return (stage2_cfg.get("rule") == STAGE2_RULE_INTERVAL
            or stage2_cfg.get("delta_min") is not None)


def _stage2_threshold(stage2_cfg: Mapping[str, Any],
                       pilot_reading: Mapping[str, Any],
                       control_reading: Mapping[str, Any]) -> tuple:
    """The original stage-2 rule, unchanged: one scalar pilot reading
    against one scalar control reading, MECHANISM_VALIDATED iff the
    delta clears the pre-registered threshold. Returns
    ``(stage2, interval, reason)`` where ``interval`` is always None
    and a None ``stage2`` means VOID with that reason.
    """
    threshold = stage2_cfg.get("threshold", 0)
    pilot_metric_value = pilot_reading.get("metric_value", 0)
    control_metric_value = control_reading.get("metric_value", 0)
    # A reading whose metric_value is None means the progress row never
    # carried the metric key at all -- distinct from a real zero. Caught
    # here, before the "or 0" coercion below would silently fold it into
    # a zero delta and let a control that cannot emit the metric score
    # as MECHANISM_VALIDATED against an unrelated pilot reading.
    if pilot_metric_value is None or control_metric_value is None:
        reason = (REASON_PILOT_METRIC_ABSENT if pilot_metric_value is None
                   else REASON_CONTROL_METRIC_ABSENT)
        return None, None, reason
    pilot_metric = pilot_metric_value or 0
    control_metric = control_metric_value or 0
    delta = pilot_metric - control_metric
    if isinstance(threshold, (int, float)) and delta >= threshold:
        return VERDICT_VALIDATED, None, None
    return VERDICT_FAIL, None, None


def _stage2_interval(stage2_cfg: Mapping[str, Any],
                      pilot_reading: Mapping[str, Any],
                      control_reading: Mapping[str, Any],
                      pooled_readings: Optional[Sequence[Mapping[str, Any]]]) -> tuple:
    """The registered interval rule (``src/forge/interval.py``): a
    confidence interval on ``mean(S_a) - mean(S_b)`` over BLOCKS against
    the grant's ``delta_min``, reading MECHANISM_VALIDATED wholly above
    it, MECHANISM_FAIL wholly below it and MECHANISM_INDETERMINATE when
    it straddles. Returns ``(stage2, interval, reason)``; a None
    ``stage2`` means VOID with that reason.

    Every VOID path here is a rule that could not be read, never a
    mechanism that failed. A missing ``delta_min``, a reading with no
    ``block_values``, a None inside them, or a pool with no degrees of
    freedom all read VOID rather than falling back to the threshold
    rule, because a proposal registered under one rule and judged under
    another has been judged by a rule it never pre-registered.
    """
    delta_min = stage2_cfg.get("delta_min")
    if delta_min is None:
        return None, None, REASON_DELTA_MIN_ABSENT
    confidence = stage2_cfg.get("confidence", _DEFAULT_CONFIDENCE)

    pilot_blocks = pilot_reading.get(BLOCK_VALUES_KEY)
    control_blocks = control_reading.get(BLOCK_VALUES_KEY)
    if not pilot_blocks:
        return None, None, REASON_PILOT_BLOCKS_ABSENT
    if not control_blocks:
        return None, None, REASON_CONTROL_BLOCKS_ABSENT
    # The BL-2 absent-metric reading (commit 8bda65b), on the block
    # series rather than a scalar: one block whose progress rows never
    # carried the metric key is a None in this list, and averaging it
    # away would be the same silent coercion in a longer form.
    if any(value is None for value in pilot_blocks):
        return None, None, REASON_PILOT_METRIC_ABSENT
    if any(value is None for value in control_blocks):
        return None, None, REASON_CONTROL_METRIC_ABSENT

    pooled_blocks = None
    if pooled_readings is not None:
        pooled_blocks = [reading.get(BLOCK_VALUES_KEY)
                          for reading in pooled_readings]
        for blocks in pooled_blocks:
            if not blocks or any(value is None for value in blocks):
                return None, None, REASON_POOLED_BLOCKS_ABSENT

    try:
        interval = _interval_verdict(pilot_blocks, control_blocks, delta_min,
                                      pooled_blocks=pooled_blocks,
                                      confidence=confidence)
    except _IntervalInputError as exc:
        return None, {"error": str(exc)}, REASON_INTERVAL_INPUT
    return interval["verdict"], interval, None


def forge_gate(proposal: Mapping[str, Any], pilot_reading: Mapping[str, Any],
                control_reading: Mapping[str, Any], *,
                auditable: bool = True,
                pooled_readings: Optional[Sequence[Mapping[str, Any]]] = None) -> dict:
    """The three-stage split verdict (spec Section 3).

    ``pilot_reading``/``control_reading``: ``{"n_obs": int,
    "metric_value": number, "stage3_true": bool|None}`` under the threshold
    rule, and ``{"n_obs": int, "block_values": [number, ...],
    "stage3_true": bool|None}`` under the interval rule -- readings this
    function treats as already-extracted telemetry (never itself reads
    a file); ``forge_cycle`` below is what extracts them from a block
    receipt. ``block_values`` carries one number per BLOCK, never one
    per progress row (``src/forge/interval.py``).

    ``pooled_readings``: every arm's reading in the grant, used only
    for the interval rule's ``sigma_pool`` and its ``n - k`` degrees of
    freedom. Left None, the pool is the two arms in hand, which is the
    k = 2 reading of the same formula and is reported as such in
    ``stage2_interval["k_arms"]`` and ``["df"]``. The grant's own
    figures are k = 3 numbers, so a runner comparing two of three arms
    passes all three here or reports a wider interval than the grant
    was sized for.

    ``stage3_true`` is three-valued. None, or the key left out, means
    the extractor evaluated no premise clause, and the gate reports
    ``PREMISE_UNMEASURED``: ``PREMISE_STALE`` is a measured negative,
    and only an explicit False asserts one. A ``metric_value`` of None
    means that side never measured the stage-2 metric, which voids the
    comparison rather than standing in for a zero.

    ``auditable=False`` (the arm has no ``activity_counter`` to read at
    all -- registry.py's UNAUDITABLE) forces stage 1 VOID before
    ``n_obs`` is even consulted, the same category error
    ``check_mechanism_receipt.py`` exists to catch: an arming clock
    ticking, or a knob simply being set, is not evidence of activity.

    Returns ``{"stage1": "ARMED"|"VOID", "stage2": ...|None,
    "stage3": ...|None, "control_crossed": bool|None, "falsifier": bool,
    "verdict": "VOID"|"MECHANISM_VALIDATED"|"MECHANISM_FAIL"|
    "MECHANISM_INDETERMINATE"}``, plus ``"stage2_interval"`` carrying
    D, ``sigma_pool``, SE, the t multiplier, the interval and the
    block/arm/df counts whenever the interval rule ran.
    """
    n_obs = pilot_reading.get("n_obs", 0)
    if not auditable or not isinstance(n_obs, (int, float)) or n_obs <= 0:
        return {
            "stage1": VERDICT_VOID, "stage2": None, "stage3": None,
            "control_crossed": False, "falsifier": False,
            "verdict": VERDICT_VOID,
            "reason": "UNAUDITABLE" if not auditable else "INERT",
        }
    stage1 = "ARMED"

    stage2_cfg = proposal.get("gate", {}).get("stage2", {})
    if _stage2_registers_interval(stage2_cfg):
        stage2, interval, reason = _stage2_interval(
            stage2_cfg, pilot_reading, control_reading, pooled_readings)
    else:
        stage2, interval, reason = _stage2_threshold(
            stage2_cfg, pilot_reading, control_reading)

    if stage2 is None:
        void = {
            "stage1": stage1, "stage2": None, "stage3": None,
            "control_crossed": False, "falsifier": False,
            "verdict": VERDICT_VOID, "reason": reason,
        }
        if interval is not None:
            void["stage2_interval"] = interval
        return void
    verdict = stage2

    # Three-valued: True/False when the extractor evaluated the premise,
    # None when it did not (see STAGE3_UNMEASURED above).
    pilot_s3 = pilot_reading.get("stage3_true")
    control_s3 = control_reading.get("stage3_true")
    pilot_crossed = None if pilot_s3 is None else bool(pilot_s3)
    control_crossed = None if control_s3 is None else bool(control_s3)
    if pilot_crossed is None:
        stage3 = STAGE3_UNMEASURED
    else:
        stage3 = STAGE3_CROSSED if pilot_crossed else STAGE3_STALE
    # A crossing the matched control also produces is the taxonomy's own
    # falsifier -- reported, and it never upgrades `verdict` above,
    # which is derived from stage 2 alone. Unmeasured readings are
    # never crossings, so they can never manufacture a falsifier.
    falsifier = bool(pilot_crossed) and bool(control_crossed)

    result = {
        "stage1": stage1, "stage2": stage2, "stage3": stage3,
        "control_crossed": control_crossed, "falsifier": falsifier,
        "verdict": verdict, "reason": reason,
    }
    if interval is not None:
        result["stage2_interval"] = interval
    return result


def _now_iso() -> str:
    # 2026-12-17 (F7): the suffix is load-bearing, not decoration. The
    # UTC hour was already right here (gmtime), but the bare string read
    # as local time next to stall.py's naive-local ``_now_iso`` -- two
    # clocks one suffix apart, so a stall verdict timestamped an hour
    # off a cycle receipt could not be told from a timezone bug. Every
    # forge timestamp now carries an explicit zone; UTC is the forge's
    # one clock.
    return time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a same-directory tmp file, fsync,
    then ``os.replace`` -- the shape ``src/gui/play_window.py``'s save
    paths use. 2026-12-17 (F6): the receipt writes here were bare
    ``Path.write_text``, so a crash mid-write left a TRUNCATED receipt
    that reads as a shorter-but-valid document -- a half-written cycle
    receipt is worse than none, because a reader cannot tell it from a
    complete one. ``os.replace`` is atomic within a filesystem, so
    ``path`` only ever holds the old complete file or the new complete
    one. The fsync is wrapped: a filesystem that cannot fsync still
    gets the rename, which alone removes the truncation window."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    except OSError:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _append_line_fsynced(path: Path, line: str) -> None:
    """Append one already-serialized line to ``path`` and fsync before
    closing. 2026-12-17 (F6): the jsonl appends here (discards, the
    proposed-claims queue) are append-only LEDGERS -- a row lost to a
    crash-buffered in a dead process's page cache is a row that never
    existed, and unlike the receipts above there is no rewrite to
    recover it from. Opened ``"a"`` so the append stays atomic with
    respect to other appenders regardless."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(line)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


#: A commit anchor a reader can act on: a full 40-hex sha, or an
#: explicit short sha (git's own minimum abbreviation is 7). Anything
#: else -- a branch name, a date, the empty string -- names nothing a
#: checkout can be pinned to.
_COMMIT_SHA_RE = re.compile(r"\A[0-9a-fA-F]{7,40}\Z")

#: The placeholder the ``commit`` parameter defaults to. Not a sha: a
#: receipt or ledger entry carrying it asserts a provenance anchor no
#: mechanism ever measured.
COMMIT_PLACEHOLDER = "PENDING"


def validate_commit(commit: str, *, allow_placeholder: bool = False) -> str:
    """Refuse a ``commit`` value that is not a real anchor before it can
    reach a cycle receipt or a rendered ledger entry. 2026-12-17 (F14):
    ``commit`` defaulted to ``"PENDING"`` and was written into
    ``cycle_receipt.json`` and the FORGE entry header (``commit
    `PENDING``` -- ledger.py's render) with no check anywhere, so a
    caller that forgot to pass the sha shipped receipts whose
    provenance line was a placeholder and nothing flagged it. Valid:
    40 hex chars (a full sha) or 7-40 hex chars (an explicit short
    sha). ``COMMIT_PLACEHOLDER`` passes ONLY behind the explicit
    ``allow_placeholder`` flag -- fixtures and dry exploration may name
    it, but the flag has to be in the call, so no receipt carries the
    placeholder by accident."""
    if isinstance(commit, str) and _COMMIT_SHA_RE.match(commit):
        return commit
    if commit == COMMIT_PLACEHOLDER and allow_placeholder:
        return commit
    raise ValueError(
        f"commit {commit!r} is not a commit anchor the forge can cite: "
        f"pass a full 40-hex sha or a short sha of 7-40 hex chars; the "
        f"placeholder {COMMIT_PLACEHOLDER!r} is accepted only with "
        f"allow_placeholder=True (2026-12-17, F14)")


def _out_dir_for(wall_id: str, cycle_id: str, tag: str, base: Path) -> Path:
    return base / wall_id / cycle_id / tag


def _default_block_plan(*, wall_id: str, cycle_id: str, tag: str,
                         arm, prop: dict, budget: Mapping[str, Any],
                         grant_entry: Optional[str], root_state_sha: Optional[str],
                         out_dir: Path, cmd_prefix: Sequence[str],
                         inject_wrongful_reset: bool = False,
                         attended_log: Optional[Path] = None,
                         block_index: Optional[Path] = None,
                         grant_blocks_allowed: Optional[int] = None,
                         grant_wall_dir: Optional[Path] = None,
                         grant_blocks_in_flight: int = 0) -> dict:
    """The block plan for one pilot/control/null run. ``cmd_prefix`` is
    the caller-supplied solver invocation (script path, ``--config``,
    ``--root-state``, ``--seed``) this function appends the arm's flag
    and the proposal's knob values to -- callers own everything
    game/wall-specific; this function only knows the registry/proposal
    shapes.

    ``inject_wrongful_reset`` was a hardcoded ``False`` here, which is
    what made ``run_block``'s positive control unreachable from a cycle:
    the runner reads the flag out of the plan, and this is the only plan
    builder in the tree. It is a parameter now, and exactly one caller
    passes True -- ``forge_cycle``'s own control block, which runs
    before any block whose result the grant reads.

    The three ``grant_*`` parameters are the grant's block ceiling,
    carried into the plan because ``run_block`` is what refuses a block
    that would exceed it and a plan is all it gets. ``forge_cycle``
    passes its own running count of under-grant blocks as
    ``grant_blocks_in_flight``, because this cycle's spend is not in a
    cycle receipt until the cycle ends.
    """
    cmd = list(cmd_prefix) + ["--out", str(out_dir)]
    mode = prop.get("knobs", {}).get(proposal_mod.MODE_KEY)
    if mode is not None and mode != arm.off_value:
        cmd += [arm.flag, str(mode)]
    for flag, value in prop.get("knobs", {}).items():
        if flag == proposal_mod.MODE_KEY:
            continue
        cmd += [flag, str(value)]
    return {
        "wall_id": wall_id, "cycle_id": f"{cycle_id}-{tag}",
        "cmd": cmd, "root_state_sha": root_state_sha,
        "max_secs": budget.get("max_secs", 1200),
        "max_steps": budget.get("max_steps", 2_000_000),
        "grant_entry": grant_entry,
        "attended_log": str(attended_log or DEFAULT_ATTENDED_LOG),
        # Where ``run_block`` records that this block ran and for how
        # long under the lock. A declaration can only name blocks that
        # are in here, so the two files travel together.
        "block_index": str(block_index or DEFAULT_BLOCK_INDEX),
        "inject_wrongful_reset": bool(inject_wrongful_reset),
        # The grant's block count and where its spend is recorded, read
        # by ``run_block``'s pre-launch ceiling refusals. None here is
        # not "unlimited": a plan that names a grant_entry with no
        # allowance is refused ``grant_blocks_unbounded`` before launch.
        "grant_blocks_allowed": grant_blocks_allowed,
        "grant_wall_dir": (str(grant_wall_dir)
                            if grant_wall_dir is not None else None),
        "grant_blocks_in_flight": int(grant_blocks_in_flight),
    }


def _default_reading_fn(block_receipt: dict, *, arm, prop: dict,
                         out_dir: Path) -> dict:
    """Real-use default: reads ``<out_dir>/progress.jsonl`` for the
    arm's ``activity_counter`` and the proposal's ``stage2.metric``
    field. Never consulted by the pure gate-logic tests below, which
    hand-build readings directly; exists so ``forge_cycle`` is usable
    against a real solver child once a grant exists, without every
    caller having to write its own extractor.

    It returns a scalar ``metric_value`` from the block's own rows and
    no ``block_values``, so a proposal that registers the interval rule
    (every arm carrying ``cells>=179.1`` in ``registry.ARMS``) reads
    VOID at ``PILOT_BLOCK_VALUES_ABSENT`` through this function rather
    than an end-of-block threshold verdict. That is the named gap of
    spec Clause F, stated here where the reading is made: the grant 2
    runner assembles one time-averaged ``S`` per block and passes the
    series, and nothing in the tree does so yet.

    ``metric_value`` is the last number the metric took in the trailing
    contiguous segment, and None when that segment never carried it.

    ``stage3_true`` is None whenever nothing was evaluated. The premise
    clauses are free text and no generic extractor can read them. What
    this one can read is the numeric clause the proposal registered:
    ``stage2.metric`` reaching ``stage2.threshold`` in any row of the
    same segment. ``stage3_basis`` records that arithmetic in the
    receipt. A proposal that registers no threshold (the interval rule)
    has no such clause and reads None.
    """
    progress = out_dir / "progress.jsonl"
    rows: list[dict] = []
    try:
        for line in Path(progress).read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        rows = []
    row = rows[-1] if rows else {}
    n_obs = row.get(arm.activity_counter, 0) if arm.activity_counter else 0
    stage2_cfg = prop.get("gate", {}).get("stage2", {})
    metric_name = stage2_cfg.get("metric")
    threshold = stage2_cfg.get("threshold")
    # Only the trailing contiguous segment is this block's evidence, the
    # definition registry.trailing_segment_span uses for the pin-secs
    # span. progress.jsonl is append-mode and a resumed process restarts
    # elapsed_s near 0, so rows before a restart belong to another process.
    seg_start = max(len(rows) - 1, 0)
    i = seg_start
    while i > 0:
        prev_t = rows[i - 1].get("elapsed_s")
        cur_t = rows[i].get("elapsed_s")
        if not isinstance(prev_t, (int, float)) or \
                not isinstance(cur_t, (int, float)):
            break
        if prev_t > cur_t:
            break
        i -= 1
        seg_start = i
    seg_rows = rows[seg_start:]
    metric_values = [r[metric_name] for r in seg_rows
                     if metric_name and isinstance(r.get(metric_name),
                                                   (int, float))]
    # None, not 0, when the metric was never emitted: forge_gate voids on
    # None and reads 0 as a real delta.
    if not metric_name:
        metric_value = 0
    else:
        metric_value = metric_values[-1] if metric_values else None
    if not metric_values:
        stage3_true = None
        stage3_basis = ("no stage2 metric measured; the proposal's "
                        "stage3 text clauses are not evaluated by this "
                        "extractor")
    elif not isinstance(threshold, (int, float)):
        # Nothing to compare against. False here would be a measured
        # negative for arithmetic that never ran.
        stage3_true = None
        stage3_basis = (f"stage2 threshold is {threshold!r}, not a "
                        f"number; the numeric clause cannot be "
                        f"evaluated and the proposal's stage3 text "
                        f"clauses are not evaluated by this extractor")
    else:
        stage3_true = max(metric_values) >= threshold
        stage3_basis = (f"max {metric_name} over the trailing segment's "
                        f"progress rows ({max(metric_values)}) vs stage2 "
                        f"threshold ({threshold}); the proposal's "
                        f"stage3 text clauses are not evaluated by this "
                        f"extractor")
    return {"n_obs": n_obs, "metric_value": metric_value,
            "stage3_true": stage3_true,
            "stage3_basis": stage3_basis}


def _write_discard(discards_path: Path, row: dict) -> None:
    """Appends one FORGE-VOID row (spec Section 3: "Discards are logged
    as FORGE-VOID rows with stage and reason") -- the ``status`` field
    is set here, once, so every call site gets it and none can forget
    it.

    A cycle re-run under the same ``cycle_id`` appends its discards
    again, and this file has no single slot to overwrite the way the
    cycle receipt does. The repeat is marked instead: a prior row with
    the same ``(wall_id, cycle_id, arm, proposal_index)`` adds
    ``retry: true`` and ``prior_rows``. The proposal index is part of
    the identity because one cycle can discard several proposals, and
    the second of those is not a retry of the first."""
    discards_path.parent.mkdir(parents=True, exist_ok=True)
    row = {"status": "FORGE-VOID", **row}
    keys = ("wall_id", "cycle_id", "arm", "proposal_index")
    identity = tuple(row.get(key) for key in keys)
    prior = 0
    if discards_path.exists():
        for line in discards_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                old = json.loads(line)
            except ValueError:
                continue  # a torn row from a crash is not an identity match
            if tuple(old.get(key) for key in keys) == identity:
                prior += 1
    if prior:
        row["retry"] = True
        row["prior_rows"] = prior
    _append_line_fsynced(discards_path, json.dumps(row, sort_keys=True) + "\n")


CYCLE_RECEIPT_NAME = "cycle_receipt.json"


def _block_row(tag: str, receipt: Mapping[str, Any]) -> dict:
    """One row of the cycle receipt's ``blocks`` list: the tag, the
    block receipt's own path on disk, and the fields the grant judges a
    cycle on. ``receipt_path`` is None for a caller-supplied
    ``block_runner`` that writes no receipt of its own -- reported as
    None, never silently omitted, so a cycle receipt cannot read as if
    every block had left one."""
    return {
        "tag": tag,
        "receipt_path": receipt.get("receipt_path"),
        "cycle_id": receipt.get("cycle_id"),
        "stop": receipt.get("stop"),
        "aborted": receipt.get("aborted"),
        # Without this the cycle receipt cannot tell a block refused
        # before launch from one killed on a real wrongful reset, and it
        # cannot re-derive the positive control's verdict from its own
        # row: `abort_reason` is the trip reason
        # `positive_control_caught` needs.
        "abort_reason": receipt.get("abort_reason"),
        "watchdog_trips": receipt.get("watchdog_trips"),
        "attended_hours": receipt.get("attended_hours"),
        # Where the denominator came from (spec Clause D addendum of
        # 2026-09-04, Clause E addendum of 2026-09-07): the declaration
        # covering this block, both kinds of declaration at once, or
        # nothing, which reads "unreviewed". Without it a cycle receipt
        # cannot tell a leverage ratio somebody attested to from one
        # nobody did.
        "attended_source": receipt.get("attended_source"),
        "run_lock_hours": receipt.get("run_lock_hours"),
        "ratio_machine_per_attended": receipt.get(
            "ratio_machine_per_attended"),
        "ratio_ok": receipt.get("ratio_ok"),
        # Null when the block has a ratio. "no covering declaration" is
        # the reading Clause E gives a block nobody has reviewed, and it
        # is what ``leverage`` keys the cycle's own unreviewed reading
        # on -- a block refused before launch has neither.
        "ratio_reason": receipt.get("ratio_reason"),
        "positive_control": receipt.get("positive_control"),
        "banked": receipt.get("banked"),
        "fabricated_clears_unretracted": receipt.get(
            "fabricated_clears_unretracted"),
        "root_state_sha256_before": receipt.get("root_state_sha256_before"),
        "root_state_sha256_after": receipt.get("root_state_sha256_after"),
    }


def _num(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) else 0.0


def check_positive_control(receipt: Mapping[str, Any]) -> dict:
    """Re-derive the control block's verdict from the receipt's OWN
    fields and say whether the cycle may proceed.

    Public and pure so the decision a whole cycle now hangs on can be
    exercised one input at a time. It reads four values, and the
    reported ``caught`` is not one of the four: ``injected_done``,
    ``injected_sha`` and ``root_sha_at_trip`` from the receipt's
    ``positive_control`` mapping, and ``abort_reason`` from the receipt
    itself (which ``run_block`` sets to the tripped condition's name on
    the abort path, and to a refusal reason on every refusal path --
    neither of which is ``root_state_mismatch`` unless the watchdog
    really tripped on one). Those four go to
    ``block.positive_control_caught``, the same function the runner
    used, and the answer is compared against what the receipt reports.

    Returns ``{"derived_caught": bool, "reported_caught": Any,
    "trip_reason": str|None, "stop_reason": str|None}``. A
    ``stop_reason`` that is not None is the cycle's refusal:

      * ``positive_control_receipt_missing`` -- no ``positive_control``
        mapping at all, so there is nothing to re-derive from.
      * ``positive_control_receipt_disagrees`` -- the four fields
        re-derive to one verdict and the receipt reports the other.
        Refused in BOTH directions: a receipt claiming a catch its own
        fields do not support is the obvious fabrication, and a receipt
        whose fields show a catch it reports as a miss is a runner that
        has stopped agreeing with itself, which is not a receipt a cycle
        may then read the other fields of.
      * ``positive_control_not_caught`` -- the fields re-derive to
        False and the receipt agrees. The watchdog was asked to catch a
        reset this runner manufactured and did not.

    Trusting the receipt's own ``caught`` instead of re-deriving it
    would make the whole control a self-report: the one field a broken
    or edited runner would get wrong is exactly the field the cycle
    would be reading.
    """
    control = receipt.get("positive_control")
    if not isinstance(control, Mapping):
        return {"derived_caught": False, "reported_caught": None,
                "trip_reason": receipt.get("abort_reason"),
                "stop_reason": STOP_CONTROL_MISSING}
    trip_reason = receipt.get("abort_reason")
    derived = _positive_control_caught(
        injected_done=bool(control.get("injected_done")),
        trip_reason=trip_reason,
        injected_sha=control.get("injected_sha"),
        root_sha_at_trip=control.get("root_sha_at_trip"),
    )
    reported = control.get("caught")
    verdict = {"derived_caught": derived, "reported_caught": reported,
               "trip_reason": trip_reason, "stop_reason": None}
    if bool(reported) != derived:
        verdict["stop_reason"] = STOP_CONTROL_DISAGREES
    elif not derived:
        verdict["stop_reason"] = STOP_CONTROL_NOT_CAUGHT
    return verdict


def leverage(blocks: Sequence[tuple], *,
              attended_log: Optional[Path] = None,
              block_index: Optional[Path] = None) -> dict:
    """The cycle's machine-hours-under-lock per attended-hour, from the
    block receipts run so far and the review declarations covering them.

    Run-lock hours are the SUM, as they always were: that really is
    separate machine time. Attended hours are now the SUM too, which is
    the change Clause E makes (spec addendum of 2026-09-07). Under
    Clause D every block read the whole attended log, so summing would
    have multiplied one operator's hours by the block count and the
    maximum was the honest reading. Under Clause E a block carries only
    its own prorated share of the declaration covering it, and the
    shares of one declaration add back up to the minutes declared, so
    the sum is the declaration and the maximum would be a fraction of
    it. The control block's own minutes count on both sides: they are
    machine time under the lock like any other, and hiding them would
    overstate the leverage.

    Where a block's attended hours come from: its receipt when the
    receipt carries a number, and otherwise the declarations in
    ``attended_log`` prorated by the block index. A receipt is written
    before anyone has reviewed the batch, so in a live cycle the second
    path is the usual one.

    One unreviewed block makes the whole cycle unreviewed. Its machine
    hours are real and its attended hours are unknown, so a ratio taken
    over the rest would count that block's machine time and drop its
    review -- the same shape of error as reading an absent measurement
    as a pass. That returns ``ratio: None`` under
    ``leverage_ratio_unmeasured``, which Clause B reads VOID.

    Returns ``{"attended_hours", "run_lock_hours", "ratio", "ratio_ok",
    "ratio_reason", "unreviewed_blocks", "stop_reason"}``.
    """
    run_lock_hours = round(
        sum(_num(r.get("run_lock_hours")) for _tag, r in blocks), 4)
    per_block = []
    for tag, receipt in blocks:
        hours = receipt.get("attended_hours")
        if isinstance(hours, bool) or not isinstance(hours, (int, float)):
            block_id = receipt.get("cycle_id")
            if attended_log is not None and block_id:
                hours = _resolve_attended_hours(
                    attended_log, block=str(block_id),
                    block_index=block_index)[0]
            else:
                hours = None
        per_block.append((tag, hours))
    unreviewed = [tag for tag, hours in per_block if hours is None]
    if unreviewed:
        return {"attended_hours": None, "run_lock_hours": run_lock_hours,
                "ratio": None, "ratio_ok": False,
                "ratio_reason": _NO_DECLARATION,
                "unreviewed_blocks": unreviewed,
                "stop_reason": STOP_RATIO_UNMEASURED}
    attended_hours = round(sum(float(h) for _tag, h in per_block), 4)
    if attended_hours <= 0:
        return {"attended_hours": attended_hours,
                "run_lock_hours": run_lock_hours, "ratio": None,
                "ratio_ok": False, "ratio_reason": None,
                "unreviewed_blocks": [],
                "stop_reason": STOP_RATIO_UNMEASURED}
    ratio = round(run_lock_hours / attended_hours, 4)
    ok = ratio >= _RATIO_FLOOR
    return {"attended_hours": attended_hours,
            "run_lock_hours": run_lock_hours, "ratio": ratio,
            "ratio_ok": ok, "ratio_reason": None, "unreviewed_blocks": [],
            "stop_reason": None if ok else STOP_RATIO_BELOW_FLOOR}


def write_cycle_receipt(result: Mapping[str, Any], blocks: Sequence[tuple],
                         cycle_dir: Path, *, grant_entry: Optional[str],
                         root_state_sha: Optional[str], commit: str,
                         date: str,
                         leverage_reading: Optional[Mapping[str, Any]] = None,
                         allow_placeholder: bool = False) -> Path:
    """Write ``<cycle_dir>/cycle_receipt.json`` and return its path.

    ``commit`` is validated here, at the receipt site (2026-12-17, F14
    -- see ``validate_commit``): an unanchored commit used to reach
    this file unexamined.

    Section 4's live-validation point 4 names this file and what it must
    carry: attended hours beside run-lock hours with the ratio check,
    the watchdog-trip sum, the positive control, zero unretracted
    fabricated clears, and the grant anchor. It also names every block
    receipt's own path, so the cycle receipt is an index into the block
    receipts rather than a summary that replaces them.

    The leverage numbers are not recomputed here. ``leverage_reading``
    is the dict ``leverage`` returned, passed in by ``forge_cycle`` so
    the receipt cannot print a ratio that disagrees with the one Clause
    B read to settle the verdict beside it -- they were separate
    arithmetic before, and separate arithmetic drifts. A caller with no
    reading in hand gets one from the block receipts alone.

    Grant accounting (CLAIMS.md addendum of 2026-09-03 under
    FORGE-GRANT-cv_hall-2026-09-01): the cycle's positive-control block
    is not one of the grant's blocks. ``blocks_under_grant`` counts the
    rows that ARE, by excluding the ``positive_control`` tag, and it is
    the number a reader checks the grant's "at most 5 blocks" against.
    ``watchdog_trips_sum`` follows the same split for the same reason:
    the control block trips by construction, so summing it in would make
    every healthy cycle read as though a wrongful reset had happened
    under the grant. The control's own trip is reported separately, in
    ``positive_control_watchdog_trips``, and the unsplit total stays
    available as ``watchdog_trips_sum_all_blocks`` so nothing is hidden,
    only labelled. ``grant_ceiling`` is the other half of that
    accounting: what the grant allowed and what was already spent when
    this cycle opened, so ``blocks_under_grant`` can be read against the
    bound it was actually checked against rather than against a number
    in prose.
    """
    rows = [_block_row(tag, receipt) for tag, receipt in blocks]
    commit = validate_commit(commit, allow_placeholder=allow_placeholder)
    under_grant = [r for r in rows if r["tag"] != POSITIVE_CONTROL_TAG]
    control_rows = [r for r in rows if r["tag"] == POSITIVE_CONTROL_TAG]
    lev = (dict(leverage_reading) if leverage_reading is not None
           else leverage(blocks))
    run_lock_hours = lev["run_lock_hours"]
    attended_hours = lev["attended_hours"]
    ratio = lev["ratio"]
    receipt = {
        "wall_id": result.get("wall_id"),
        "cycle_id": result.get("cycle_id"),
        "arm": result.get("arm"),
        "grant_entry": grant_entry,
        "root_state_sha": root_state_sha,
        "commit": commit,
        "date": date,
        "written": _now_iso(),
        "blocks": rows,
        "block_receipt_paths": [r["receipt_path"] for r in rows],
        "attended_hours": attended_hours,
        # One entry per block, so a reader can see at a glance whether
        # the cycle's denominator rests on a declaration somebody wrote
        # or on nothing at all (Clause D, spec addendum of 2026-09-04;
        # Clause E, spec addendum of 2026-09-07).
        "attended_sources": [
            {"tag": r["tag"], "attended_source": r["attended_source"]}
            for r in rows],
        "run_lock_hours": run_lock_hours,
        "ratio_machine_per_attended": ratio,
        "ratio_ok": bool(lev["ratio_ok"]),
        # Null when the cycle has a ratio. "no covering declaration"
        # means at least one block in it is unreviewed, and
        # ``unreviewed_blocks`` names which -- a cycle reading VOID for
        # want of a review should say which block wants one.
        "ratio_reason": lev["ratio_reason"],
        "unreviewed_blocks": lev["unreviewed_blocks"],
        "blocks_under_grant": len(under_grant),
        "blocks_under_grant_tags": [r["tag"] for r in under_grant],
        # The ceiling this cycle opened on: allowed, already spent
        # before it, and whether it was refused. None on a cycle run
        # outside any grant. Without it a receipt reading
        # ``blocks_under_grant: 0`` cannot say whether the cycle was
        # refused by the ceiling or never asked to spend anything.
        "grant_ceiling": result.get("grant_ceiling"),
        "positive_control_block": (control_rows[0] if control_rows else None),
        "watchdog_trips_sum": sum(
            int(_num(r["watchdog_trips"])) for r in under_grant),
        "positive_control_watchdog_trips": sum(
            int(_num(r["watchdog_trips"])) for r in control_rows),
        "watchdog_trips_sum_all_blocks": sum(
            int(_num(r["watchdog_trips"])) for r in rows),
        "fabricated_clears_unretracted": sum(
            int(_num(r["fabricated_clears_unretracted"])) for r in rows),
        "banked": [b for r in rows for b in (r["banked"] or [])],
        "positive_control": [
            {"tag": r["tag"], "positive_control": r["positive_control"]}
            for r in rows],
        "cycle_verdict": result.get("cycle_verdict"),
        "stop_reason": result.get("stop_reason"),
        "null_gate": (result.get("null") or {}).get("gate"),
        "control_stop": (result.get("control") or {}).get("stop"),
        "proposals": result.get("proposals"),
        "registration": result.get("registration"),
    }
    # A cycle that stops before its first block has no directory yet.
    cycle_dir = Path(cycle_dir)
    cycle_dir.mkdir(parents=True, exist_ok=True)
    path = cycle_dir / CYCLE_RECEIPT_NAME
    # Temp file plus os.replace: blocks_spent_under_grant parses this
    # file live with nothing catching a torn read.
    return _write_json_atomic(path, receipt)


def _write_proposal_file(base: Path, wall_id: str, cycle_id: str, index: int,
                          prop: dict, frozen_sha256: str) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"proposal_{index}.md"
    path.write_text(proposal_mod.render_proposal_markdown(
        prop, wall_id=wall_id, cycle_id=cycle_id, index=index,
        frozen_sha256=frozen_sha256))
    return path


def forge_cycle(
    wall_id: str,
    bundle: Mapping[str, Any],
    arms: Sequence[Any],
    arm_index: int,
    *,
    cycle_id: str,
    budget: Mapping[str, Any],
    cmd_prefix: Sequence[str],
    grant_entry: Optional[str] = None,
    grant_blocks_allowed: Optional[int] = None,
    root_state_sha: Optional[str] = None,
    arms_tried: Sequence[Mapping[str, Any]] = (),
    k: int = 3,
    max_repair_rounds: int = 2,
    stop_after_positive_control: bool = False,
    out_base: Optional[Path] = None,
    claims_path: Optional[Path] = None,
    proposed_claims_path: Optional[Path] = None,
    grant_state_path: Optional[Path] = None,
    attended_log: Optional[Path] = None,
    block_index: Optional[Path] = None,
    block_runner: Optional[Callable[[dict], dict]] = None,
    reading_fn: Optional[Callable[..., dict]] = None,
    commit: str = COMMIT_PLACEHOLDER,
    date: Optional[str] = None,
    allow_placeholder_commit: bool = False,
) -> dict:
    """Runs one full propose→pilot→gate→refute cycle against
    ``arms[arm_index]`` for ``wall_id``. Returns a JSON-safe result:

    ``{"wall_id", "cycle_id", "arm": name, "cycle_verdict":
    "MECHANISM_VALIDATED"|"ALL_VOID_OR_FAIL"|"VOID",
    "stop_reason": str, "null": {...}, "control": {...},
    "proposals": [{"index", "frozen_sha256", "repair_rounds",
    "gate": {...}|None, "discard_stage": str|None, "receipt": {...},
    "receipt_path": str|None}, ...],
    "registration": {...}|None, "cycle_receipt_path": str}``

    Stop conditions (spec Section 3): (1) a proposal reads
    MECHANISM_VALIDATED -- stop, register, return. (2) every proposal
    is VOID/FAIL after its repair rounds -- ``ALL_VOID_OR_FAIL``. (3)
    any block reports ``watchdog_trips>0`` or ``aborted:true`` -- the
    cycle is VOID, nothing registers, no later proposal is piloted.
    (5, folded into 3) ``grant_state.json`` reading ``GRANT_ENDED`` is
    exactly a block that refuses and reports ``aborted:true`` --
    ``run_block`` already encodes this, so no separate check is needed
    here. The null candidate not reading VOID is a distinct anti-vacuity
    failure of the cycle itself, checked first, before any proposal is
    even designed.

    Three more, added 2026-09-03 and all of them VOID: (6) the
    positive-control block did not catch this runner's own injection
    (``positive_control_not_caught``), or left no ``positive_control``
    mapping (``positive_control_receipt_missing``), or reported a
    verdict its own four fields do not re-derive to
    (``positive_control_receipt_disagrees``). Any of the three stops the
    cycle with NO other block launched -- the control runs first
    precisely so a dead watchdog costs one block and not a wall's worth
    of unguarded ones. Condition (3) deliberately does not apply to the
    control block: its abort is the expected outcome. (7) the leverage
    ratio is under ``RATIO_FLOOR`` (``leverage_ratio_below_floor``) or
    was never measured because nothing wrote the attended log
    (``leverage_ratio_unmeasured``), checked before registration and at
    the end of the proposal loop.

    Two things a live caller has to supply for (6) to be satisfiable,
    and both are the caller's, not this function's. ``cmd_prefix`` must
    name a ``--root-state``: ``run_block`` can only manufacture the
    root-mismatch condition, so with no root state in the command the
    injection cannot fire and the control cannot be caught.
    ``root_state_sha`` must be the grant's recorded value: ``run_block``
    only injects when the plan carries one, and it is also the value the
    pre-launch staleness refusal compares against. A cycle invoked
    without either reads VOID under ``positive_control_not_caught``,
    which is the safe direction -- it refuses to run rather than running
    with an unexercised watchdog -- and it is also why the grant's sha
    is no longer optional in practice.

    ``stop_after_positive_control`` ends the cycle immediately after the
    control block has run AND passed ``check_positive_control``, with no
    null block, no matched control and no pilot: the verdict is VOID,
    the stop reason is ``STOP_CONTROL_ONLY``, and ``blocks_under_grant``
    in the cycle receipt is 0, because the control is not one of the
    grant's blocks. It exists so the control can be exercised through
    this function, on a real grant's own root state, without spending
    any of that grant's block allowance on search nobody asked for. The
    flag is deliberately read AFTER the control's verdict, not before:
    it can end a cycle early, it can never let one past a control that
    did not catch, and a cycle stopped this way registers nothing and
    banks nothing for the same reason every other VOID path does.

    ``commit`` is validated before any block launches and again at both
    sites it is written to, the cycle receipt and the rendered ledger
    entry: 7 to 40 hex chars, with the ``"PENDING"`` placeholder passing
    only under ``allow_placeholder_commit=True``. Checking first matters
    because a refusal at the receipt write would lose the record of
    blocks already run, which is what the grant's ceiling counts.

    ``grant_blocks_allowed`` is the grant's block count and is required
    whenever ``grant_entry`` is set (VOID, ``grant_ceiling_unset``, with
    no block launched). A cycle with no room left for even one
    under-grant block is VOID at ``grant_blocks_exhausted`` before the
    positive control runs, so an exhausted grant costs no machine time
    at all; the ceiling is then re-checked per block by ``run_block``
    itself, which is what refuses the block a mid-cycle overrun would
    launch (that reads as an aborted block and voids the cycle the way
    any other pre-launch refusal does). The two levels are deliberate:
    the cycle's check saves the control block, the runner's check is the
    one that binds, including on a driver that calls ``run_block``
    directly the way all five blocks of the first grant did.

    Any exception out of the body below -- the three
    ``FrozenProposalError`` freeze checks, the ``VocabularyViolation``
    that ``render_entry`` raises out of ``_register``, or anything else
    -- writes the cycle receipt on the way out, with ``cycle_verdict``
    VOID and ``stop_reason`` ``exception:<class name>``, and then
    propagates unchanged. The receipt is what the grant's ceiling
    counts, so without this a crash after a block had already run left
    that block's spend invisible to
    ``grant.py::blocks_spent_under_grant`` and the grant could overrun
    its own pre-registration by one block per crash. A cycle that ends
    this way registers nothing, exactly like every other VOID.
    """
    block_runner = block_runner or _real_run_block
    reading_fn = reading_fn or _default_reading_fn
    commit = validate_commit(
        commit, allow_placeholder=allow_placeholder_commit)
    out_base = Path(out_base) if out_base is not None else DEFAULT_FORGE_RUNS_DIR
    proposed_claims_path = (Path(proposed_claims_path) if proposed_claims_path
                             is not None else DEFAULT_PROPOSED_CLAIMS_PATH)
    cycle_dir = out_base / wall_id / cycle_id
    discards_path = cycle_dir / "discards.jsonl"
    arm = arms[arm_index]

    #: Where this grant's spend is recorded: one cycle receipt per
    #: cycle directory under it. The same directory this cycle writes
    #: its own receipt into, so the ceiling is read from the file the
    #: spend is written to.
    grant_wall_dir = out_base / wall_id

    result: dict = {
        "wall_id": wall_id, "cycle_id": cycle_id, "arm": arm.name,
        "cycle_verdict": None, "stop_reason": None,
        "positive_control": None,
        "null": None, "control": None, "proposals": [],
        "registration": None, "cycle_receipt_path": None,
        "leverage": None,
        # The ceiling reading this cycle opened on, or the refusal it
        # hit. Carried into the cycle receipt, so a cycle that refused
        # to start says on disk what it refused against.
        "grant_ceiling": None,
    }

    # The declaration log and the block index the cycle's blocks write
    # to and the cycle's own leverage reading comes back out of. They
    # default together, because a plan pointed at one file and a reading
    # taken from another is a ratio nobody can check (Clause E, spec
    # addendum of 2026-09-07).
    attended_log = Path(attended_log) if attended_log is not None \
        else DEFAULT_ATTENDED_LOG
    block_index = Path(block_index) if block_index is not None \
        else DEFAULT_BLOCK_INDEX

    #: (tag, block receipt) for every block this cycle ran, in order.
    #: The cycle receipt is built from these, so a cycle that stops
    #: early still names the blocks that did run.
    blocks: list = []

    def _grant_plan_kwargs() -> dict:
        """The grant-ceiling fields every plan this cycle builds carries.
        ``grant_blocks_in_flight`` is recomputed at each call from the
        blocks already launched, excluding the positive control, which
        is not one of the grant's blocks: it is the spend ``run_block``
        cannot see, because this cycle's receipt is written once, after
        its blocks have run."""
        in_flight = len([t for t, _r in blocks if t != POSITIVE_CONTROL_TAG])
        return {"grant_blocks_allowed": grant_blocks_allowed,
                "grant_wall_dir": grant_wall_dir,
                "grant_blocks_in_flight": in_flight}

    def _finish() -> dict:
        result["leverage"] = leverage(
            blocks, attended_log=attended_log, block_index=block_index)
        path = write_cycle_receipt(
            result, blocks, cycle_dir, grant_entry=grant_entry,
            root_state_sha=root_state_sha, commit=commit,
            date=date or time.strftime("%Y-%m-%d"),
            leverage_reading=result["leverage"],
            allow_placeholder=allow_placeholder_commit)
        result["cycle_receipt_path"] = str(path)
        return result

    def _leverage_stop() -> Optional[str]:
        """The Clause B check, applied at the two points a cycle is
        about to settle on a verdict that is not already VOID: just
        before a validated proposal registers, and at the end of the
        proposal loop. It is deliberately not a pre-launch refusal --
        the ratio cannot be known until the blocks have run, and the
        ruling judges a cycle on its receipt, not on a block. A cycle
        whose leverage is unmeasured or under the floor reads VOID and
        registers nothing. It reads the declarations as they stand at
        the moment it is called, so a review declared while the cycle is
        still running is seen and one declared afterwards is not."""
        return leverage(blocks, attended_log=attended_log,
                        block_index=block_index)["stop_reason"]

    try:
        # --- the grant's block ceiling: refused before any block launches --
        # First of the two pre-launch refusals, because it is the question
        # of whether this cycle may run at all: an arm's auditability is a
        # property of the arm, the ceiling is the grant's own authority.
        # "At most 5 blocks" lived at CLAIMS.md:999 and nowhere in src/ or
        # scripts/, and held five times out of five from a script copied
        # into a receipt directory. `src/forge/grant.py` holds the
        # arithmetic; this is the cycle-level call, and `run_block`'s own
        # (block.py, before its launch) is the one that binds per block.
        #
        # Checked here as well as there for one reason: the positive control
        # runs before every under-grant block and is exempt from the ceiling
        # (it is not one of the grant's blocks), so without this a cycle
        # under a spent grant would still burn a control block to find out.
        if grant_entry is not None:
            if grant_blocks_allowed is None:
                result["cycle_verdict"] = CYCLE_VOID
                result["stop_reason"] = STOP_GRANT_CEILING_UNSET
                result["grant_ceiling"] = {
                    "grant_entry": grant_entry, "allowed": None,
                    "spent": None, "spending": 1,
                    "wall_dir": str(grant_wall_dir), "refused": True,
                }
                return _finish()
            # The runner is the writer of this directory (its own cycle
            # receipt lands under it), so "not created yet" is the first
            # cycle on this wall and reads 0 spent. `blocks_spent_under_grant`
            # raises on a missing directory for every other caller on
            # purpose -- see its module docstring.
            grant_wall_dir.mkdir(parents=True, exist_ok=True)
            try:
                spent = grant_mod.assert_grant_has_room(
                    grant_wall_dir, grant_entry,
                    allowed=int(grant_blocks_allowed), spending=1)
            except grant_mod.GrantExhausted as exc:
                result["cycle_verdict"] = CYCLE_VOID
                result["stop_reason"] = STOP_GRANT_EXHAUSTED
                result["grant_ceiling"] = {
                    "grant_entry": exc.grant_entry, "allowed": exc.allowed,
                    "spent": exc.spent, "spending": exc.spending,
                    "wall_dir": str(grant_wall_dir), "refused": True,
                }
                return _finish()
            result["grant_ceiling"] = {
                "grant_entry": grant_entry, "allowed": int(grant_blocks_allowed),
                "spent": spent, "spending": 1,
                "wall_dir": str(grant_wall_dir), "refused": False,
            }

        # --- arm auditability: refused before any block launches -----------
        # ``forge_gate(auditable=False)`` returns VOID before ``n_obs`` is
        # consulted, so the null candidate's "must read VOID" check below
        # cannot fail on an unauditable arm: the control is vacuous on
        # exactly the arms it exists to catch. The registry owns the
        # predicate (both halves, per ``is_auditable``), and the refusal
        # lands here so no block is launched against an arm whose readings
        # cannot be audited.
        auditable = registry_mod.is_auditable(arm) == "AUDITABLE"
        if not auditable:
            result["cycle_verdict"] = CYCLE_VOID
            result["stop_reason"] = "arm_unauditable"
            return _finish()

        # --- positive control: the watchdog, shown working, in THIS cycle --
        # A dedicated block with its own tag, its own --out directory (so
        # its own sandboxed root-state copy and its own quarantined
        # solutions dir), and `inject_wrongful_reset: True`. The runner
        # corrupts that copy under a live child and the watchdog is meant to
        # trip on it; the abort IS the expected outcome here, so this block
        # deliberately skips the aborted/watchdog_trips checks that void the
        # cycle for every other block, and it does not count against the
        # grant's block allowance (see `write_cycle_receipt`'s
        # `blocks_under_grant` and the CLAIMS.md addendum of 2026-09-03).
        #
        # It runs FIRST, before the null block, because its whole purpose is
        # to refuse the cycle when the watchdog is not working: a null block
        # launched after a dead watchdog is a block running unguarded, and
        # the point of the control is that no such block starts.
        #
        # `prop={"knobs": {}}` is the arm at its off value with no knob
        # overrides, so the control's command is the caller's own solver
        # invocation plus `--out`. The control measures the runner, not the
        # arm, and giving it the arm's knobs would only make it a different
        # child for no gain.
        pc_out = _out_dir_for(wall_id, cycle_id, POSITIVE_CONTROL_TAG, out_base)
        pc_budget = dict(budget)
        pc_budget["max_secs"] = min(
            _num(budget.get("max_secs", POSITIVE_CONTROL_MAX_SECS))
            or POSITIVE_CONTROL_MAX_SECS,
            POSITIVE_CONTROL_MAX_SECS)
        pc_plan = _default_block_plan(
            wall_id=wall_id, cycle_id=cycle_id, tag=POSITIVE_CONTROL_TAG,
            arm=arm, prop={"knobs": {}}, budget=pc_budget,
            grant_entry=grant_entry, root_state_sha=root_state_sha,
            out_dir=pc_out, cmd_prefix=cmd_prefix,
            attended_log=attended_log, block_index=block_index,
            inject_wrongful_reset=True, **_grant_plan_kwargs())
        pc_receipt = block_runner(pc_plan)
        blocks.append((POSITIVE_CONTROL_TAG, pc_receipt))
        pc_check = check_positive_control(pc_receipt)
        result["positive_control"] = dict(pc_receipt)
        result["positive_control"]["check"] = pc_check
        if pc_check["stop_reason"] is not None:
            result["cycle_verdict"] = CYCLE_VOID
            result["stop_reason"] = pc_check["stop_reason"]
            return _finish()

        # Control-only run, requested by the caller: the watchdog has been
        # shown firing inside a cycle and the cycle ends here, with nothing
        # launched under the grant. Read after the control's verdict on
        # purpose -- see the flag's paragraph in the docstring above.
        if stop_after_positive_control:
            result["cycle_verdict"] = CYCLE_VOID
            result["stop_reason"] = STOP_CONTROL_ONLY
            return _finish()

        # --- null candidate: in-situ negative control ----------------------
        # Frozen before its pilot exactly like a designed proposal (spec
        # Section 4 row (d) PASS: "every proposal frozen before its pilot"
        # -- null_candidate() returns a kind:"knob" proposal too).
        null_prop = proposal_mod.null_candidate(arm, wall_id, budget)
        null_frozen_sha256 = proposal_mod.freeze_proposal(null_prop)
        _write_proposal_file(cycle_dir, wall_id, cycle_id, "null", null_prop,
                              null_frozen_sha256)
        null_out = _out_dir_for(wall_id, cycle_id, "null", out_base)
        null_plan = _default_block_plan(
            wall_id=wall_id, cycle_id=cycle_id, tag="null", arm=arm,
            prop=null_prop, budget=budget, grant_entry=grant_entry,
            root_state_sha=root_state_sha, out_dir=null_out,
            cmd_prefix=cmd_prefix,
            attended_log=attended_log, block_index=block_index,
            **_grant_plan_kwargs())
        null_receipt = block_runner(null_plan)
        blocks.append(("null", null_receipt))
        if not proposal_mod.verify_frozen(null_prop, null_frozen_sha256):
            raise proposal_mod.FrozenProposalError(
                f"null candidate proposal was mutated during its pilot "
                f"(sha256 no longer matches {null_frozen_sha256})")
        # The whole block receipt, not four fields of it: everything the
        # grant fixes -- attended and run-lock hours, the ratio, the
        # positive control, banked, the root-state digests -- was dropped
        # here before, so a cycle result could not answer the questions the
        # grant asks even when the block had answered them.
        result["null"] = dict(null_receipt)
        result["null"].update({"receipt_stop": null_receipt.get("stop"),
                                "frozen_sha256": null_frozen_sha256})
        if null_receipt.get("aborted") or (null_receipt.get("watchdog_trips") or 0) > 0:
            result["cycle_verdict"] = CYCLE_VOID
            result["stop_reason"] = "null_block_aborted"
            return _finish()

        null_reading = reading_fn(null_receipt, arm=arm, prop=null_prop,
                                   out_dir=null_out)
        null_gate = forge_gate(null_prop, null_reading, null_reading,
                                auditable=auditable)
        result["null"]["gate"] = null_gate
        if null_gate["verdict"] != VERDICT_VOID:
            result["cycle_verdict"] = CYCLE_VOID
            result["stop_reason"] = "null_candidate_not_void"
            return _finish()

        # --- shared matched control (flag at off_value, same seed/budget) --
        # Pilots the same frozen proposal object as the null candidate (the
        # control IS the arm held at off_value); frozen and verified again
        # around its own, separate pilot.
        control_frozen_sha256 = proposal_mod.freeze_proposal(null_prop)
        _write_proposal_file(cycle_dir, wall_id, cycle_id, "control", null_prop,
                              control_frozen_sha256)
        control_out = _out_dir_for(wall_id, cycle_id, "control", out_base)
        control_plan = _default_block_plan(
            wall_id=wall_id, cycle_id=cycle_id, tag="control", arm=arm,
            prop=null_prop, budget=budget, grant_entry=grant_entry,
            root_state_sha=root_state_sha, out_dir=control_out,
            cmd_prefix=cmd_prefix,
            attended_log=attended_log, block_index=block_index,
            **_grant_plan_kwargs())
        control_receipt = block_runner(control_plan)
        blocks.append(("control", control_receipt))
        if not proposal_mod.verify_frozen(null_prop, control_frozen_sha256):
            raise proposal_mod.FrozenProposalError(
                f"matched control proposal was mutated during its pilot "
                f"(sha256 no longer matches {control_frozen_sha256})")
        result["control"] = dict(control_receipt)
        result["control"].update({"receipt_stop": control_receipt.get("stop"),
                                   "frozen_sha256": control_frozen_sha256})
        if control_receipt.get("aborted") or (control_receipt.get("watchdog_trips") or 0) > 0:
            result["cycle_verdict"] = CYCLE_VOID
            result["stop_reason"] = "control_block_aborted"
            return _finish()
        control_reading = reading_fn(control_receipt, arm=arm, prop=null_prop,
                                      out_dir=control_out)

        # --- designed proposals ---------------------------------------------
        proposals = proposal_mod.design_proposals(bundle, arm, arm_index,
                                                   wall_id, k=k, budget=budget)

        # Redundancy is checked against BOTH sources spec Section 3 names:
        # the bundle's own arms_tried (populated by piece (b)) AND the
        # registry entry's own `history` (populated at seed time,
        # independent of any given bundle -- registry.py's
        # `_redundant_with` already reads both; the refuter previously read
        # only `arms_tried`, silently missing a real prior trial recorded
        # solely in `arm.history`, e.g. the seeded ortho `CLAIMS.md:223-242`
        # entry when a bundle carries no `arms_tried` of its own).
        history_as_tried = [{"arm": arm.name, "knobs": h.get("knobs", {})}
                             for h in arm.history]
        combined_tried = list(arms_tried) + history_as_tried

        for index, prop in enumerate(proposals):
            rounds = 0
            while True:
                refute = proposal_mod.refute_proposal(
                    prop, arms_tried=combined_tried, budget=budget,
                    arm_name=arm.name)
                if not refute["rejected"]:
                    break
                rounds += 1
                if rounds > max_repair_rounds:
                    entry = {"proposal_index": index, "stage": "refuter",
                             "reason": refute["reasons"], "rounds": rounds,
                             "wall_id": wall_id, "cycle_id": cycle_id,
                             "arm": arm.name, "t": _now_iso()}
                    _write_discard(discards_path, entry)
                    result["proposals"].append({
                        "index": index, "frozen_sha256": None,
                        "repair_rounds": rounds, "gate": None,
                        "discard_stage": "refuter",
                        "discard_reason": refute["reasons"],
                    })
                    prop = None
                    break
                prop = proposal_mod.repair_proposal(prop, refute["reasons"])

            if prop is None:
                continue  # exhausted repair rounds; next proposal

            # Frozen immediately before the pilot, per spec Section 3.
            frozen_sha256 = proposal_mod.freeze_proposal(prop)
            _write_proposal_file(cycle_dir, wall_id, cycle_id, index, prop,
                                  frozen_sha256)

            if prop.get("kind") == "arm":
                # Presence-only precheck (spec Section 3: "must pass
                # default-off byte-identity and the inertness mirror before
                # any pilot" -- schema-supported and fixture-tested
                # tonight, per Section 3's own "live only if Section 5
                # finishes early": this never RUNS the named inertness
                # test or a byte-identity diff, it only refuses to pilot a
                # kind:"arm" proposal missing any of the three fields that
                # would make either check meaningful). A missing `patch`
                # blocks the pilot exactly like a missing mirror or empty
                # `tests_added` -- an arm proposal with no patch at all has
                # nothing for either check to run against, so it must not
                # skip the precheck and reach a pilot by default.
                missing_mirror = not prop.get("inertness_mirror")
                no_tests = not prop.get("tests_added")
                no_patch = not prop.get("patch")
                if no_patch or missing_mirror or no_tests:
                    entry = {"proposal_index": index, "stage": "arm_precheck",
                              "reason": ["arm proposal missing patch, inertness "
                                         "mirror, or tests_added before pilot"],
                              "rounds": rounds,
                              "wall_id": wall_id, "cycle_id": cycle_id,
                              "arm": arm.name, "t": _now_iso()}
                    _write_discard(discards_path, entry)
                    result["proposals"].append({
                        "index": index, "frozen_sha256": frozen_sha256,
                        "repair_rounds": rounds, "gate": None,
                        "discard_stage": "arm_precheck",
                        "discard_reason": entry["reason"],
                    })
                    continue

            pilot_out = _out_dir_for(wall_id, cycle_id, f"pilot_{index}", out_base)
            pilot_plan = _default_block_plan(
                wall_id=wall_id, cycle_id=cycle_id, tag=f"pilot_{index}",
                arm=arm, prop=prop, budget=budget, grant_entry=grant_entry,
                root_state_sha=root_state_sha, out_dir=pilot_out,
                cmd_prefix=cmd_prefix,
                attended_log=attended_log, block_index=block_index,
                **_grant_plan_kwargs())
            pilot_receipt = block_runner(pilot_plan)
            blocks.append((f"pilot_{index}", pilot_receipt))

            # Defense-in-depth, not (yet) reachable through the default
            # block_runner/reading_fn pair (block.py's real run_block gets
            # only `pilot_plan` -- a dict of cmd/paths/budget derived from
            # `prop`, never `prop` itself -- and nothing re-reads
            # proposal_<k>.md after this point), per the Section 4 row (d)
            # FAIL condition ("a proposal edited after pilot start (hash
            # mismatch)"): a caller-supplied block_runner or reading_fn
            # that DOES hold a reference into the same object graph
            # design_proposals returned (see
            # test_freeze_verify_raises_on_mutation_during_pilot) is caught
            # here rather than silently gating a proposal that was not the
            # one piloted.
            if not proposal_mod.verify_frozen(prop, frozen_sha256):
                raise proposal_mod.FrozenProposalError(
                    f"proposal {index} was mutated after freeze "
                    f"(sha256 no longer matches {frozen_sha256})")

            if pilot_receipt.get("aborted") or (pilot_receipt.get("watchdog_trips") or 0) > 0:
                result["cycle_verdict"] = CYCLE_VOID
                result["stop_reason"] = f"proposal_{index}_block_aborted"
                result["proposals"].append({
                    "index": index, "frozen_sha256": frozen_sha256,
                    "repair_rounds": rounds, "gate": None,
                    "discard_stage": "block_abort", "discard_reason": None,
                    "receipt": dict(pilot_receipt),
                    "receipt_path": pilot_receipt.get("receipt_path"),
                })
                return _finish()

            pilot_reading = reading_fn(pilot_receipt, arm=arm, prop=prop,
                                        out_dir=pilot_out)
            gate = forge_gate(prop, pilot_reading, control_reading,
                               auditable=auditable)

            entry_row = {
                "index": index, "frozen_sha256": frozen_sha256,
                "repair_rounds": rounds, "gate": gate,
                "discard_stage": None, "discard_reason": None,
                "receipt": dict(pilot_receipt),
                "receipt_path": pilot_receipt.get("receipt_path"),
            }
            result["proposals"].append(entry_row)

            if gate["verdict"] == VERDICT_VALIDATED:
                # Clause B: a validated proposal in a cycle whose leverage
                # ratio is unmeasured or under the floor registers nothing.
                # Checked HERE, before `_register` writes CLAIMS_ENTRY.md and
                # queues a proposed-claims row, because a VOID cycle that has
                # already queued a registration has done the thing the
                # verdict says it may not do.
                ratio_stop = _leverage_stop()
                if ratio_stop is not None:
                    result["cycle_verdict"] = CYCLE_VOID
                    result["stop_reason"] = ratio_stop
                    return _finish()
                registration = _register(
                    prop, arm, arm_index, gate, wall_id=wall_id,
                    cycle_id=cycle_id, cycle_dir=cycle_dir, commit=commit,
                    date=date or time.strftime("%Y-%m-%d"),
                    frozen_sha256=frozen_sha256,
                    proposed_claims_path=proposed_claims_path)
                result["registration"] = registration
                result["cycle_verdict"] = CYCLE_VALIDATED
                result["stop_reason"] = f"proposal_{index}_validated"
                return _finish()

            stage = "gate"
            entry_row["discard_stage"] = stage
            # A MECHANISM_INDETERMINATE proposal discards here beside VOID
            # and MECHANISM_FAIL: the cycle registers a MECHANISM_VALIDATED
            # survivor and nothing else, and "these blocks did not settle
            # it" is not one. The reason carried into the discards row is
            # the verdict itself, so the row says which of the three it
            # was. The cycle-level stop string below still reads
            # ALL_VOID_OR_FAIL, which is the pre-2026-09-08 vocabulary and
            # is cited in landed receipts; renaming it is a separate
            # ruling, not an edit (spec Section 6, one-way doors).
            entry_row["discard_reason"] = [gate.get("reason") or gate["verdict"]]
            _write_discard(discards_path, {
                "proposal_index": index, "stage": stage,
                "reason": entry_row["discard_reason"],
                "frozen_sha256": frozen_sha256,
                "wall_id": wall_id, "cycle_id": cycle_id,
                "arm": arm.name, "t": _now_iso(),
            })

        ratio_stop = _leverage_stop()
        if ratio_stop is not None:
            result["cycle_verdict"] = CYCLE_VOID
            result["stop_reason"] = ratio_stop
            return _finish()

        result["cycle_verdict"] = CYCLE_ALL_VOID_OR_FAIL
        result["stop_reason"] = "all_proposals_void_or_fail"
        return _finish()
    except BaseException as exc:
        # The grant's spend is counted from cycle receipts:
        # ``grant.py::blocks_spent_under_grant`` sums
        # ``blocks_under_grant`` over ``<wall_dir>/*/cycle_receipt.json``,
        # and every ``return`` above reaches ``_finish``, which writes
        # one. A ``raise`` did not. The three ``FrozenProposalError``
        # sites above and the ``VocabularyViolation`` out of
        # ``_register`` left the blocks that had already run with no
        # receipt at all, so a grant could overrun its own
        # pre-registration by one block per crash and still read as
        # unspent.
        #
        # ``BaseException`` rather than ``Exception``: a
        # KeyboardInterrupt or a SystemExit arriving mid-cycle spends
        # the same machine time a bug does, and an unattended driver is
        # exactly where those arrive.
        #
        # The receipt is best effort and the exception is not. ``_finish``
        # runs under its own guard, so a second failure while writing the
        # receipt cannot replace the exception the caller has to see.
        # That is also why this is ``except``/``raise`` rather than a
        # bare ``finally``: a ``finally`` that wrote unconditionally
        # would overwrite a clean cycle's own stop reason on the way out.
        # Nothing registers here -- the verdict is VOID, and on every
        # raising path above ``result["registration"]`` is still None
        # (``render_entry`` raises before ``_register`` writes anything).
        result["cycle_verdict"] = CYCLE_VOID
        result["stop_reason"] = f"{STOP_EXCEPTION_PREFIX}{type(exc).__name__}"
        try:
            _finish()
        except Exception:
            pass
        raise


def _register(prop: dict, arm, arm_index: int, gate: dict, *,
              wall_id: str, cycle_id: str, cycle_dir: Path, commit: str,
              date: str, frozen_sha256: str,
              proposed_claims_path: Path = DEFAULT_PROPOSED_CLAIMS_PATH,
              allow_placeholder: bool = False,
              render_entry_fn: Optional[Callable[[Mapping[str, Any]], str]] = None) -> dict:
    """Renders the FORGE ledger entry for a MECHANISM_VALIDATED
    proposal via piece (e) and writes it to
    ``runs/forge/<wall>/<cycle>/CLAIMS_ENTRY.md`` -- never to
    CLAIMS.md itself (spec Section 2e: landing is a separate commit
    under the owner's name). The same entry is also appended as one
    row to ``proposed_claims_path`` (default
    ``runs/engine/proposed_claims.jsonl``, spec Section 2e "Output
    paths"), the queue the engine's own landing step reads
    (``scripts/engine_driver.py``'s ``PROPOSED`` constant names the
    same path). A ``kind:"arm"`` proposal is additionally recorded as
    an ``ARMS`` registry entry appendix (``registration["arms_entry"]``)
    for the landing step to apply. A ``kind:"knob"`` proposal's
    ``history`` addendum is written to a receipt file,
    ``runs/forge/<wall>/<cycle>/knob_history_receipt.json`` (spec
    Section 3: "a knob proposal appends its setting to the registry
    entry's history and the run's receipt") -- ``Arm`` is a frozen
    dataclass (registry.py), so nothing in this process can mutate
    ``arm.history`` in place, and the receipt file is what stands in
    for the append. Correction of 2026-12-17 (F8): an earlier version
    of this paragraph claimed "a later landing step reads it to
    actually apply the addendum". No such reader exists -- exhaustive
    grep over src/, scripts/ and tests/ finds no consumer of
    ``knob_history_receipt.json``, and no ``Arm.history`` grows from a
    knob trial, so registry redundancy-vs-history never gains an
    entry from a knob trial: nothing feeds it back. The file is
    written for a future
    landing step to consume; until one exists it is write-only, and
    the sentence above described machinery that was never built. A
    ``kind:"knob"`` proposal never
    reaches the ledger writer at all (returns before ``render_entry_fn``
    below), so it never queues a row here either -- there is no
    rendered entry for it to match.
    """
    registration: dict = {
        "kind": prop.get("kind"), "arm": arm.name, "gate": gate,
        "frozen_sha256": frozen_sha256,
    }
    if prop.get("kind") == "knob":
        history_entry = {
            "wall_id": wall_id, "knobs": prop.get("knobs", {}),
            "verdict": gate["stage1"],
            "outcome": f"{gate['stage2']}/{gate['stage3']}",
            "receipt": f"runs/forge/{wall_id}/{cycle_id}/",
        }
        cycle_dir.mkdir(parents=True, exist_ok=True)
        receipt_path = cycle_dir / "knob_history_receipt.json"
        # NAMED GAP (2026-12-17, F8): this file has no consumer. The
        # docstring above used to claim a later landing step reads it to
        # apply the addendum to ``arm.history``; no such step exists in
        # src/ or scripts/, so knob trials never reach the registry's
        # history and the selector's redundancy check never sees them.
        # The receipt is written anyway -- it is the honest record of
        # what the trial measured -- but a reader must not mistake it
        # for applied state. Building the consumer is future work, not
        # something to invent silently here.
        #
        # 2026-12-17 (F6): atomic tmp+fsync+os.replace, same reason as
        # the cycle receipt -- a torn knob_history_receipt.json must not
        # be confusable with a complete one.
        _atomic_write_text(receipt_path, json.dumps({
            "arm": arm.name, "history_entry": history_entry,
            "frozen_sha256": frozen_sha256,
        }, sort_keys=True, indent=2) + "\n")
        registration["history_entry"] = history_entry
        registration["history_receipt_path"] = str(receipt_path)
        return registration

    # 2026-12-17 (F14): the commit anchor is validated here, at the
    # ledger-entry site, as well as at the cycle-receipt site -- the
    # header line ``commit `...``` lands in CLAIMS.md itself once this
    # entry lands, so an unvalidated placeholder costs more here than
    # anywhere.
    commit = validate_commit(commit, allow_placeholder=allow_placeholder)
    render_entry_fn = render_entry_fn or _real_render_entry
    telemetry = [wall_id, arm.activity_counter or "n/a",
                 prop.get("gate", {}).get("stage2", {}).get("metric", "n/a")]
    entry_fields = {
        "status": "FORGE-VALIDATED-MECHANISM",
        "arm": arm.name, "flag": arm.flag, "commit": commit, "date": date,
        "detection": f"telemetry read for {wall_id}; {arm.name} selected "
                      f"by registry.select_arm on the wall's bundle.",
        "mechanism": f"knobs {prop.get('knobs', {})}",
        "review": "refuter checks (purity, redundancy, vacuity, budget) "
                  "passed before this proposal was frozen and piloted; "
                  "the inertness mirror was presence-checked only "
                  "(PRESENCE-ONLY below), never executed in this cycle "
                  "(2026-12-17).",
        # 2026-12-17 (F9): the cycle's precheck for a kind:"arm"
        # proposal is PRESENCE-ONLY -- it confirms the proposal CARRIES
        # an inertness_mirror field and never runs the named test (its
        # own comment says so; forge_gate does not execute it either).
        # The bare form below read as if the mirror had been verified,
        # which is a receipt asserting a fact no mechanism measured --
        # the constructed-signal defect class in ledger clothing. The
        # marker follows the stage3_basis precedent of naming the
        # arithmetic (here: the absence of it) a claim stands on.
        "gate": f"stage1={gate['stage1']} stage2={gate['stage2']} "
               f"inertness_mirror=PRESENCE-ONLY("
               f"{prop.get('inertness_mirror')})",
        "telemetry": telemetry,
        "gate_met": True,
        # Rule-aware: the threshold rule's "metric >= threshold vs
        # matched control", or the interval rule's interval against
        # delta_min (proposal.stage2_measure owns both spellings).
        "gate_measure": proposal_mod.stage2_measure(
            prop.get("gate", {}).get("stage2", {})),
        "citable_as": f"{arm.name} MECHANISM_VALIDATED on {wall_id}; no "
                      f"clear may be attributed to it.",
        "addenda": [],
    }
    entry_text = render_entry_fn(entry_fields)
    entry_path = cycle_dir / "CLAIMS_ENTRY.md"

    # Spec Section 2e "Output paths": the rendered entry also queues as
    # one row here, alongside the CLAIMS_ENTRY.md file below -- the
    # queue registration feeds (scripts/engine_driver.py's own
    # PROPOSED constant names this same path). Landing into CLAIMS.md
    # itself stays the separate human commit named above; this row is
    # what puts the entry in front of that landing step at all.
    #
    # 2026-12-17 (F5): the queue append happens BEFORE the entry file
    # is written, deliberately. A crash between the two used to leave
    # an orphaned rendered CLAIMS_ENTRY.md with no queue row behind it
    # -- and the queue is the ONLY thing the engine's landing step
    # reads, so nothing could ever surface that entry again. In this
    # order a crash instead leaves a queue row whose entry file is
    # missing: the row itself is the durable record that a validated
    # registration happened here, recoverable by re-rendering from the
    # proposal file in the same cycle directory (or at minimum by a
    # human reading the queue), whereas a rendered file no queue row
    # points at is unrecoverable by any reader in the tree.
    queue_row = dict(entry_fields)
    queue_row.update({
        "wall_id": wall_id, "cycle_id": cycle_id,
        "arm_index": arm_index, "frozen_sha256": frozen_sha256,
        "entry_path": str(entry_path),
    })
    _append_line_fsynced(proposed_claims_path,
                         json.dumps(queue_row, sort_keys=True) + "\n")

    # Second, the rendered entry itself (see the ordering comment
    # above for why this is not first).
    cycle_dir.mkdir(parents=True, exist_ok=True)
    # 2026-12-17 (F6): atomic tmp+fsync+os.replace -- a torn
    # CLAIMS_ENTRY.md queued to the landing step must not be
    # confusable with a complete one.
    _atomic_write_text(entry_path, entry_text)
    registration["entry_path"] = str(entry_path)

    registration["arms_entry"] = {
        "name": arm.name, "history_addendum": {
            "wall_id": wall_id, "knobs": prop.get("knobs", {}),
            "verdict": gate["stage1"],
            "outcome": f"{gate['stage2']}/{gate['stage3']}",
            "receipt": str(entry_path),
        },
    }
    return registration
