"""The Forge loop: propose, pilot, gate, review (FORGE_SPEC_2026-09-01.md
Section 3). Piece (d) calls piece (f)'s ``run_block`` for every pilot;
``run_block`` never calls back into this module.

``forge_gate`` is the deterministic three-stage split-verdict gate
(never a model): stage 1 ARMED/VOID on the arm's own activity counter,
stage 2 MECHANISM_VALIDATED/MECHANISM_FAIL on the pre-registered metric
beating a matched control by a pre-registered threshold, stage 3
PREMISE_CROSSED/PREMISE_STALE reported but never required for
registration. ``forge_cycle`` orchestrates one cycle over a wall's
registry selection: a null candidate (in-situ negative control, must
read VOID or the whole cycle is VOID), up to ``k`` designed proposals
each refuted/repaired/piloted/gated, and registration of the first
MECHANISM_VALIDATED survivor.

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
states them (spec addendum of 2026-09-04, Clause D). ``leverage`` is
unchanged in form -- run-lock hours summed, attended hours as the
maximum across blocks, machine hours divided by attended hours -- and
what changed is underneath it, in ``src/forge/block.py``: attended rows
carry declared minutes, a block cannot write its own wall clock into
the log, and each block row here carries the ``attended_source`` its
receipt recorded. Block 1 of the cv_hall grant read 1.1371 because its
driver logged the block's duration as attended time; on the grant's own
five-minute-per-block declaration the same cycle reads 1.7714, still
VOID, because 0.2953 machine-hours under lock is not six times anybody's
five minutes.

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

from src.forge import proposal as proposal_mod
from src.forge import registry as registry_mod
from src.forge.block import RATIO_FLOOR as _RATIO_FLOOR
from src.forge.block import positive_control_caught as _positive_control_caught
from src.forge.block import run_block as _real_run_block
from src.forge.ledger import render_entry as _real_render_entry

REPO = Path(__file__).resolve().parent.parent.parent
DEFAULT_FORGE_RUNS_DIR = REPO / "runs" / "forge"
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
VERDICT_VALIDATED = "MECHANISM_VALIDATED"
VERDICT_FAIL = "MECHANISM_FAIL"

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


def forge_gate(proposal: Mapping[str, Any], pilot_reading: Mapping[str, Any],
                control_reading: Mapping[str, Any], *,
                auditable: bool = True) -> dict:
    """The three-stage split verdict (spec Section 3).

    ``pilot_reading``/``control_reading``: ``{"n_obs": int,
    "metric_value": number, "stage3_true": bool|None,
    "metric_present": bool}`` -- readings this function treats as
    already-extracted telemetry (never itself reads a file);
    ``forge_cycle`` below is what extracts them from a block receipt.
    Two fields are three-valued at this boundary and the honest
    reading of each changed a silent default:

    ``stage3_true=None`` means the extractor evaluated no premise
    clause; the gate reports ``PREMISE_UNMEASURED`` rather than
    ``PREMISE_STALE``, because STALE is a measured negative and
    reporting it for an unevaluated premise is a constructed signal.
    A reading that OMITS the key reads the same way -- absence of a
    stage-3 claim is absence of a claim, not a measured negative;
    passing ``stage3_true=False`` explicitly is what asserts one.

    ``metric_present is False`` (on either reading) means that side
    measured no stage-2 metric at all -- which is not the same as
    measuring zero. Stage 2 then reads MECHANISM_FAIL -- reasons
    ``PILOT_METRIC_UNMEASURED`` / ``MATCHED_CONTROL_UNMEASURED`` --
    instead of validating against the most favorable baseline there is.

    ``auditable=False`` (the arm has no ``activity_counter`` to read at
    all -- registry.py's UNAUDITABLE) forces stage 1 VOID before
    ``n_obs`` is even consulted, the same category error
    ``check_mechanism_receipt.py`` exists to catch: an arming clock
    ticking, or a knob simply being set, is not evidence of activity.

    Returns ``{"stage1": "ARMED"|"VOID", "stage2": ...|None,
    "stage3": ...|None, "control_crossed": bool|None, "falsifier": bool,
    "verdict": "VOID"|"MECHANISM_VALIDATED"|"MECHANISM_FAIL"}``.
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
    threshold = stage2_cfg.get("threshold", 0)
    pilot_metric = pilot_reading.get("metric_value", 0) or 0
    control_metric = control_reading.get("metric_value", 0) or 0
    delta = pilot_metric - control_metric
    # A reading that measured no metric (it carries
    # ``metric_present: False`` -- see ``_default_reading_fn``) is not a
    # reading that measured zero. Reading the absence as 0 hands stage 2
    # the most favorable baseline there is and validates on raw
    # arithmetic over a comparison that never happened -- the pilot's
    # side too, not just the control's: a pilot that measured nothing
    # against an honest zero control would otherwise read VALIDATED
    # whenever the threshold defaulted to 0. The honest reading fails
    # stage 2 on either side -- the comparison the gate exists to make
    # was not made.
    if pilot_reading.get("metric_present") is False:
        stage2 = VERDICT_FAIL
        verdict = stage2
        reason = "PILOT_METRIC_UNMEASURED"
    elif control_reading.get("metric_present") is False:
        stage2 = VERDICT_FAIL
        verdict = stage2
        reason = "MATCHED_CONTROL_UNMEASURED"
    elif isinstance(threshold, (int, float)) and delta >= threshold:
        stage2 = VERDICT_VALIDATED
        verdict = stage2
        reason = None
    else:
        stage2 = VERDICT_FAIL
        verdict = stage2
        reason = None

    # ``stage3_true`` is three-valued at this boundary: True/False when
    # the extractor evaluated the premise, None when it did not. STALE
    # is a measured negative and must not be reported for a reading
    # nothing was measured about (see STAGE3_UNMEASURED above).
    pilot_s3 = pilot_reading.get("stage3_true")
    control_s3 = control_reading.get("stage3_true")
    pilot_crossed = bool(pilot_s3) if pilot_s3 is not None else None
    control_crossed = bool(control_s3) if control_s3 is not None else None
    if pilot_crossed is None:
        stage3 = STAGE3_UNMEASURED
    else:
        stage3 = STAGE3_CROSSED if pilot_crossed else STAGE3_STALE
    # A crossing the matched control also produces is the taxonomy's own
    # falsifier -- reported, and it never upgrades `verdict` above,
    # which is derived from stage 2 alone. Unmeasured readings are
    # never crossings, so they can never manufacture a falsifier.
    falsifier = bool(pilot_crossed) and bool(control_crossed)

    return {
        "stage1": stage1, "stage2": stage2, "stage3": stage3,
        "control_crossed": control_crossed, "falsifier": falsifier,
        "verdict": verdict, "reason": reason,
    }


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
                         inject_wrongful_reset: bool = False) -> dict:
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
        "attended_log": str(DEFAULT_FORGE_RUNS_DIR / "attended.jsonl"),
        "inject_wrongful_reset": bool(inject_wrongful_reset),
    }


def _default_reading_fn(block_receipt: dict, *, arm, prop: dict,
                         out_dir: Path) -> dict:
    """Real-use default: reads ``<out_dir>/progress.jsonl`` for the
    arm's ``activity_counter``, the proposal's ``stage2.metric`` field,
    and the stage-3 crossing. Never consulted by the pure gate-logic
    tests below, which hand-build readings directly; exists so
    ``forge_cycle`` is usable against a real solver child once a grant
    exists, without every caller having to write its own extractor.

    Two honesty contracts here, both load-bearing:

    ``metric_present`` is False whenever the metric field never appears
    as a number in any row -- including the file being absent entirely.
    The old version read a missing metric as ``0``, and 0 is the most
    favorable baseline a matched control can offer a pilot: stage 2
    then validated on the pilot's raw metric alone, which is the
    matched control rendered vacuous by a missing file rather than by
    an honest zero. ``forge_gate`` refuses VALIDATED on
    ``metric_present is False``; a control that measured nothing is not
    a control that measured zero.

    ``stage3_true`` is None (not False) whenever nothing was measured.
    The old version hardcoded False, so every real cycle's stage 3 read
    PREMISE_STALE -- a measured negative -- when nothing had been
    evaluated at all. The premise clauses are free text
    (``"G1a frontier>prior_best replay-verified"``); no generic
    extractor can evaluate them, and pretending otherwise would be
    inventing a verdict. What this extractor CAN evaluate is the
    pre-registered numeric clause the proposal already carries:
    ``stage2.metric`` reaching ``stage2.threshold`` in any row of the
    trailing contiguous segment (rows before an ``elapsed_s`` restart
    belong to a previous process, not this block). That is
    the basis this reading reports -- ``stage3_basis`` names it, and
    says the text clauses were not evaluated -- so a PREMISE_CROSSED in
    a receipt is traceable to the arithmetic that produced it, and
    stage 3 is reachable in real use without being manufactured.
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
    threshold = stage2_cfg.get("threshold", 0)
    # The metric scan is the trailing CONTIGUOUS segment only -- the
    # same definition registry.trailing_segment_span enforces for the
    # pin-secs span. progress.jsonl is append-mode and a resumed
    # process restarts elapsed_s at ~0, so a crossing row from a
    # PREVIOUS process in the same out directory is not this block's
    # evidence; claiming it would be the resume-boundary disease in
    # stage-3 clothing.
    seg_start = len(rows) - 1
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
    metric_present = bool(metric_values)
    metric_value = metric_values[-1] if metric_present else 0
    if not metric_present:
        stage3_true = None
        stage3_basis = ("no stage2 metric measured; the proposal's "
                        "stage3 text clauses are not evaluated by this "
                        "extractor")
    elif not isinstance(threshold, (int, float)):
        # A present metric against a non-numeric threshold (explicit
        # null in the gate config) cannot be compared -- and False here
        # would be a measured negative for arithmetic that never ran.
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
            "stage3_true": stage3_true, "metric_present": metric_present,
            "stage3_basis": stage3_basis}


def _write_discard(discards_path: Path, row: dict) -> None:
    """Appends one FORGE-VOID row (spec Section 3: "Discards are logged
    as FORGE-VOID rows with stage and reason") -- the ``status`` field
    is set here, once, so every call site gets it and none can forget
    it.

    2026-12-17 (F15): a retried cycle (same ``cycle_id`` re-run after a
    crash) used to re-append rows byte-identical to the first attempt's
    except for ``t``, so a reader could not tell a genuinely repeated
    discard from a retry's copy of one. Cycle receipts handle a retry
    by OVERWRITING their file (one receipt per cycle_id, latest wins);
    discards have no such single slot, so they stay append-only and the
    retry is MARKED instead: before appending, the file is scanned for
    prior rows with the same ``(wall_id, cycle_id, arm)`` identity, and
    a match adds ``retry: true`` plus ``prior_rows`` (the count of those
    prior rows) so a reader can dedupe (keep the unmarked row, drop its
    retried copies) the way a receipt reader just re-reads the file."""
    discards_path.parent.mkdir(parents=True, exist_ok=True)
    row = {"status": "FORGE-VOID", **row}
    identity = (row.get("wall_id"), row.get("cycle_id"), row.get("arm"))
    prior = 0
    if discards_path.exists():
        for line in discards_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                old = json.loads(line)
            except ValueError:
                continue  # a torn row from a crash is not an identity match
            if (old.get("wall_id"), old.get("cycle_id"),
                    old.get("arm")) == identity:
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
        # 2026-09-04): an operator's declared or measured row, or the
        # grant's standing per-block declaration standing in for one.
        # Without it a cycle receipt cannot tell a leverage ratio
        # somebody attested to from one nobody did.
        "attended_source": receipt.get("attended_source"),
        "run_lock_hours": receipt.get("run_lock_hours"),
        "ratio_ok": receipt.get("ratio_ok"),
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


def leverage(blocks: Sequence[tuple]) -> dict:
    """The cycle's machine-hours-under-lock per attended-hour, from the
    block receipts run so far.

    Attended hours are the MAXIMUM across blocks and run-lock hours the
    SUM, for the reason ``write_cycle_receipt`` states: every block in a
    cycle reads the same attended log, so summing that column would
    multiply one operator's hours by the block count, while the lock
    hours really are separate machine time. The control block's own
    minutes count here: they are machine time under the lock like any
    other, and hiding them would overstate the leverage.

    Returns ``{"attended_hours", "run_lock_hours", "ratio", "ratio_ok",
    "stop_reason"}``. ``ratio`` is None when no attended hour was
    logged, and that case reads ``leverage_ratio_unmeasured``, not
    "fine": see the Clause B addendum of 2026-09-03 in
    ``docs/proposals/FORGE_SPEC_2026-09-01.md``.
    """
    run_lock_hours = round(
        sum(_num(r.get("run_lock_hours")) for _tag, r in blocks), 4)
    attended_hours = max(
        [_num(r.get("attended_hours")) for _tag, r in blocks] or [0.0])
    if attended_hours <= 0:
        return {"attended_hours": attended_hours,
                "run_lock_hours": run_lock_hours, "ratio": None,
                "ratio_ok": False, "stop_reason": STOP_RATIO_UNMEASURED}
    ratio = round(run_lock_hours / attended_hours, 4)
    ok = ratio >= _RATIO_FLOOR
    return {"attended_hours": attended_hours,
            "run_lock_hours": run_lock_hours, "ratio": ratio,
            "ratio_ok": ok,
            "stop_reason": None if ok else STOP_RATIO_BELOW_FLOOR}


def write_cycle_receipt(result: Mapping[str, Any], blocks: Sequence[tuple],
                         cycle_dir: Path, *, grant_entry: Optional[str],
                         root_state_sha: Optional[str], commit: str,
                         date: str,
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

    Attended hours are taken as the MAXIMUM across the blocks, not the
    sum: every block in a cycle reads the same ``attended_log``, so
    summing would multiply one operator's hours by the block count. The
    maximum is that log's latest reading.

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
    only labelled.
    """
    rows = [_block_row(tag, receipt) for tag, receipt in blocks]
    commit = validate_commit(commit, allow_placeholder=allow_placeholder)
    under_grant = [r for r in rows if r["tag"] != POSITIVE_CONTROL_TAG]
    control_rows = [r for r in rows if r["tag"] == POSITIVE_CONTROL_TAG]
    run_lock_hours = round(sum(_num(r["run_lock_hours"]) for r in rows), 4)
    attended_hours = max([_num(r["attended_hours"]) for r in rows] or [0.0])
    ratio = (round(run_lock_hours / attended_hours, 4)
             if attended_hours > 0 else None)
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
        # the cycle's denominator rests on rows an operator wrote or on
        # the grant's standing per-block declaration (Clause D, spec
        # addendum of 2026-09-04).
        "attended_sources": [
            {"tag": r["tag"], "attended_source": r["attended_source"]}
            for r in rows],
        "run_lock_hours": run_lock_hours,
        "ratio_machine_per_attended": ratio,
        "ratio_ok": bool(ratio is not None and ratio >= _RATIO_FLOOR),
        "blocks_under_grant": len(under_grant),
        "blocks_under_grant_tags": [r["tag"] for r in under_grant],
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
    cycle_dir = Path(cycle_dir)
    path = cycle_dir / CYCLE_RECEIPT_NAME
    # 2026-12-17 (F6): atomic via tmp+fsync+os.replace (_atomic_write_text);
    # a crash-truncated cycle_receipt.json used to read as a complete,
    # merely shorter receipt. Retry semantics unchanged: same cycle_id,
    # same path, overwritten.
    _atomic_write_text(
        path, json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return path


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
    root_state_sha: Optional[str] = None,
    arms_tried: Sequence[Mapping[str, Any]] = (),
    k: int = 3,
    max_repair_rounds: int = 2,
    stop_after_positive_control: bool = False,
    out_base: Optional[Path] = None,
    claims_path: Optional[Path] = None,
    proposed_claims_path: Optional[Path] = None,
    grant_state_path: Optional[Path] = None,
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

    ``commit`` is validated at both sites it is written to -- the cycle
    receipt and, on a validated proposal, the rendered ledger entry
    (2026-12-17, F14): a full 40-hex sha or a short sha of 7-40 hex
    chars is required, and the ``"PENDING"`` placeholder passes only
    with ``allow_placeholder_commit=True``, so no receipt or entry
    carries an unanchored provenance line by accident.
    """
    block_runner = block_runner or _real_run_block
    reading_fn = reading_fn or _default_reading_fn
    out_base = Path(out_base) if out_base is not None else DEFAULT_FORGE_RUNS_DIR
    proposed_claims_path = (Path(proposed_claims_path) if proposed_claims_path
                             is not None else DEFAULT_PROPOSED_CLAIMS_PATH)
    cycle_dir = out_base / wall_id / cycle_id
    discards_path = cycle_dir / "discards.jsonl"
    arm = arms[arm_index]

    result: dict = {
        "wall_id": wall_id, "cycle_id": cycle_id, "arm": arm.name,
        "cycle_verdict": None, "stop_reason": None,
        "positive_control": None,
        "null": None, "control": None, "proposals": [],
        "registration": None, "cycle_receipt_path": None,
        "leverage": None,
    }

    #: (tag, block receipt) for every block this cycle ran, in order.
    #: The cycle receipt is built from these, so a cycle that stops
    #: early still names the blocks that did run.
    blocks: list = []

    def _finish() -> dict:
        result["leverage"] = leverage(blocks)
        path = write_cycle_receipt(
            result, blocks, cycle_dir, grant_entry=grant_entry,
            root_state_sha=root_state_sha, commit=commit,
            date=date or time.strftime("%Y-%m-%d"),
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
        registers nothing."""
        return leverage(blocks)["stop_reason"]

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
        inject_wrongful_reset=True)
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
        cmd_prefix=cmd_prefix)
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
        cmd_prefix=cmd_prefix)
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
                # wall_id/cycle_id/arm on every row: _write_discard's
                # retry marking (2026-12-17, F15) keys a retried cycle's
                # duplicate rows on this triple, and the discards file
                # is the one ledger here that cannot be re-derived from
                # a receipt, so the identity has to ride on the row.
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
                          # retry-marking identity, see the refuter site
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
            cmd_prefix=cmd_prefix)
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
                proposed_claims_path=proposed_claims_path,
                allow_placeholder=allow_placeholder_commit)
            result["registration"] = registration
            result["cycle_verdict"] = CYCLE_VALIDATED
            result["stop_reason"] = f"proposal_{index}_validated"
            return _finish()

        stage = "gate"
        entry_row["discard_stage"] = stage
        entry_row["discard_reason"] = [gate.get("reason") or gate["verdict"]]
        _write_discard(discards_path, {
            "proposal_index": index, "stage": stage,
            "reason": entry_row["discard_reason"],
            "frozen_sha256": frozen_sha256,
            # retry-marking identity, see the refuter site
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
        "gate_measure": f"{prop.get('gate', {}).get('stage2', {}).get('metric')} "
                        f">= {prop.get('gate', {}).get('stage2', {}).get('threshold')} "
                        f"vs matched control",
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
