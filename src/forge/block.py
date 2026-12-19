"""The block runner (FORGE_SPEC_2026-09-01.md Section 2f).

The only way a Forge pilot touches the emulator: a bounded, watchdog-gated
unattended block with hard abort, per the phase-3 ruling (``PROGRESS.md``).
Piece (d) calls ``run_block``; ``run_block`` never calls piece (d).

``wrongful_reset`` is the one check, four conditions, evaluated in this
fixed order between consecutive progress-file reads or lock reads:

  1. ``cells`` went down since the previous read.
  2. ``solutions`` went down since the previous read.
  3. the child's root-state hash differs from the granted ``root_state_sha``.
  4. the child's own run-lock (``<out>/.run.lock``, written by the
     solver itself -- the ``solver_lock_path`` helper,
     ``scripts/go_explore_solve.py:4081``, with the acquire/release
     logic in ``src/utils/run_lock.py``) is held by a pid other than
     the child's.

Each comparison is strict ``<``, never ``<=``: two consecutive polls that
land on the SAME unwritten row (the runner polls faster than the child's
60-s progress cadence) must read as flat, not as a decrease -- a ``<=``
regression trips on that flat pair and never reaches the real decrease it
exists to catch (test_forge_block.py's own revert-verify for
``test_positive_control_injected_reset_is_caught``).

``run_block(plan)`` launches ``plan["cmd"]`` the way the engine launches
every other action (``scripts/detach.py``, ``start_new_session=True`` so
the child leads its own process group) and polls it at ``poll_interval``
until one of: a wrongful reset trips (``stop:"abort"``), the block's own
``max_secs``/``max_steps`` bound is reached (``stop:"budget"``), or the
child exits on its own (``stop:"complete"``). A trip runs the hard abort
(SIGTERM the child's process GROUP via ``os.killpg`` -- ``pgid == pid`` by
construction of ``start_new_session`` -- then SIGKILL if it is still alive
after ``term_grace_s``), releases the child's own ``.run.lock`` (the
child's atexit unlink never fires under SIGKILL, so the runner does it),
and returns with ``banked: []``: banking only happens after a clean stop
with ``watchdog_trips: 0``, so an aborted block has nothing to bank by
construction. That last sentence is about ONE receipt, and ``<--out>`` is
reused across blocks (``mkdir(exist_ok=True)``; ``loop._out_dir_for``
keys the directory on ``cycle_id``, so a retried cycle is the same
path), so the abort also MOVES ``<--out>/solutions/`` to
``<--out>/quarantine/solutions-<started>/`` and records the destination
in ``quarantined_solutions``: otherwise the next block on that directory
banks the aborted block's artifacts under its own ``watchdog_trips: 0``,
and the grant-ending condition (one wrongful reset that banks an
artifact) is unreachable because no single receipt carries both halves.
Banking is independently floored at the block's own launch: a marker
file written before launch supplies the mtime below which an artifact
was not produced by this block, so leftovers survive neither guard. The root-state hash (condition 3) is re-read from disk on
EVERY poll, never cached from before launch -- a wrongful reset that
swaps the root file mid-block, not only a plan whose ``root_state_sha``
was wrong to begin with, must be reachable.

``_hard_abort`` ANSWERS whether the child was confirmed dead, and that
answer is the receipt's ``child_confirmed_dead``. False means the process
group outlived ``term_grace_s + kill_grace_s``, so a solver is still
holding the emulator pool lock (``scripts/go_explore_solve.py:4081-4088``)
and the next block's child exits on that lock about two seconds after
launch -- which this runner reads as ``stop:"complete"``,
``aborted:false``, ``watchdog_trips:0``, a block that counts under the
grant and shows nothing. So a False answer sets ``aborted: true`` on the
block that failed to kill its own child, which is the block the failure
belongs to, and the cycle voids there
(``src/forge/loop.py:1203``/``:1242``/``:1355`` read ``aborted``).
``abort_reason`` becomes ``"abort_incomplete"`` only where the block had
no abort reason of its own; on the trip path the tripped condition's name
stays, because ``forge_cycle`` re-derives the positive control's verdict
from ``abort_reason`` (``src/forge/loop.py:665``, feeding condition 2 of
``positive_control_caught`` below), and overwriting a
``root_state_mismatch`` there would turn a control that caught its own
injection into ``positive_control_receipt_disagrees`` -- a receipt read as
fabricated rather than as a kill that did not finish. None means no abort
was attempted at all: the child was already gone, or the block was refused
before launch.

Before launch, if the plan's ``cmd`` names a ``--root-state``, that file
is copied once into ``<child_out>/sandbox/`` and the child's own command
is rewritten to read the copy -- never the path the plan named. For a
real block that path is a shared archive under ``runs/`` (other blocks,
other walls, and the grant itself all read it), so nothing this runner
does past that one read may write to it. If the plan also carries a
``root_state_sha`` (the grant's recorded value), it is checked against
the bytes just read from that shared file before the copy is trusted
for anything -- a plan whose sha has drifted from what is actually on
disk is refused (``root_state_sha_mismatch``) before launch, never
silently accepted. ``root_state_sha`` for the mid-poll comparison below
is then recomputed from the copy's own bytes at the moment it is taken,
not the plan's value carried forward.

``plan["inject_wrongful_reset"]`` is not cosmetic: when set, ``run_block``
itself corrupts the child's on-disk root-state file -- the sandboxed
copy described above, not the file the plan named -- shortly after
confirming the child is alive and has produced at least one real signal
of being up, so the watchdog catches a reset the runner manufactured
against a live child -- regardless of whether that particular child's
own telemetry would ever have decreased on its own. This is what lets
the positive control mean something against an arbitrary well-behaved
child, synthetic or real, not only a fixture that is scripted to
misbehave, and it is what keeps that same injection from ever touching
the file other blocks depend on. ``positive_control.caught`` in the
receipt is a CAUSAL verdict, never a copy of the request: it is true
only when this runner's own injection wrote bytes (``injected_done``),
the watchdog then tripped on ``root_state_mismatch``, and the
root-state fingerprint the watchdog read at that trip is exactly the
one the injection left behind (``root_sha_at_trip == injected_sha``).
All four inputs are written to the receipt beside the verdict, so a
reader re-derives it from the receipt alone instead of trusting the
field. ``injected`` stays what it always was, the plan's request. An
uninjected block that trips (a genuine wrongful reset against a real
run) reports ``injected:false, caught:false``, and so does an injected
block whose injection was inert or whose trip had another cause -- a
positive control the runner cannot show it caused is never credited as
caught.
``banked_from_reset`` counts artifacts banked as part of that reset,
which is always 0 on the abort path (``banked`` is fixed to ``[]``
first) -- never a progress-row field a downstream reader could mistake
for "something was banked".

Nothing here touches CLAIMS.md except reading it once, to confirm the
plan's ``grant_entry`` anchor is present (LG rule 9's refusal). Nothing
here writes an EXHIBITION or FORGE ledger entry -- piece (e) does that,
from this block's own receipt.

That receipt is written to ``<child_out>/block_receipt.json`` on every
exit path that got as far as reading the plan's ``--out`` flag, refusals
included, and its path comes back in the returned dict as
``receipt_path``. ``write_block_receipt`` refuses a receipt missing any
field the two FORGE-GRANT entries fix, so a partial receipt never
reaches disk. Alongside the grant's fields it records the SHARED root
state's full sha256 before launch and after the block ends -- the
reading ruling 17 judges a control on -- which is a different value from
the 16-character fingerprint the poll loop compares. ``append_attended``
is the hook that puts rows in the ``attended_log`` the ratio divides by:
without it every live block divides by zero and reports ``ratio_ok:
false`` regardless of who sat with the run.

Attended time is HUMAN minutes, and only a person can state them (spec
addendum of 2026-09-04, Clause D), and a person declares those minutes
once over a BATCH of blocks (spec addendum of 2026-09-07, Clause E).
``append_attended`` writes one declaration,
``{author, minutes, source, covers, written_at}``, where ``covers``
lists the block ids that one sitting of review covered. It refuses the
superseded interval (``start``/``end``, Clause D) and the superseded
per-block row (``block``, Clause E) with ``AttendedSourceError``, and
it refuses a declaration naming a block id the forge never ran, read
from the block index ``run_block`` appends a row to for every block
that reaches its receipt.

``resolve_attended_hours`` gives a block the declaration covering it,
prorated by that block's share of the covered blocks' machine hours, so
every block one declaration covers reads the same ratio: the covered
machine hours over the declared hours. Four twenty-minute blocks under
one ten-minute declaration each read 8.0.

A block no declaration covers reads UNREVIEWED -- ``attended_hours``
null, ``ratio_machine_per_attended`` null, ``ratio_ok`` false,
``ratio_reason`` "no covering declaration" -- and never a default.
Clause D's five-minutes-a-block fallback is retired: at this grant's
1200-second block ceiling it pinned the ratio at exactly 4.0 for every
block however the block ran, which is a fact about the arithmetic and
not about the run.

A declaration is normally written AFTER the blocks it covers, so a
receipt ``run_block`` writes usually reads unreviewed, and the reading
is taken later from the log by ``read_block_leverage`` (one block) or
``src/forge/loop.py::leverage`` (a cycle). Receipts are not edited when
a declaration lands; a later reading is a new reading.

This is what block 1 of the cv_hall grant got wrong twice over. Its
driver logged the block's own duration as attended time, so the ratio
divided machine hours by machine hours and read 1.1371 against a floor
of 6; re-read under Clause D's per-block default it read 1.7714; and
under Clause E it reads unreviewed, because nobody has declared minutes
covering it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import sys
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from src.forge import grant as grant_mod
from src.utils import parity_gate, run_lock

REPO = Path(__file__).resolve().parent.parent.parent

DEFAULT_CLAIMS_PATH = REPO / "CLAIMS.md"
DEFAULT_GRANT_STATE_PATH = REPO / "runs" / "forge" / "grant_state.json"
DEFAULT_ATTENDED_LOG = REPO / "runs" / "forge" / "attended.jsonl"
DEFAULT_BLOCK_INDEX = REPO / "runs" / "forge" / "blocks.jsonl"

#: Machine-hours-under-lock per attended-hour the ruling requires
#: (PROGRESS.md's phase-3 ruling: "logged attended hours beside run-lock
#: hours at ≥6 machine-h per attended-h"). Reported via `ratio_ok`, never
#: enforced as a refusal (LG open question 2): the grant is judged on the
#: cycle receipt, not the block.
RATIO_FLOOR = 6.0

#: The two values an attended row's ``source`` may take, and both name a
#: person's own statement of the minutes they spent: ``declared`` is an
#: estimate the operator stands behind, ``measured`` is a number they
#: took off their own clock. Neither is a clock the block read for
#: itself, which is the whole point of the pair existing.
ATTENDED_SOURCES = ("declared", "measured")

#: The declaration shape ``append_attended`` writes and
#: ``_attended_rows`` reads (spec addendum of 2026-09-07, Clause E,
#: superseding the per-block row of Clause D). Minutes are carried as a
#: number, never as two timestamps to be subtracted, because a
#: subtraction is exactly how a block's own wall clock got into the
#: attended column of block 1 under FORGE-GRANT-cv_hall-2026-09-01.
#: ``covers`` is a list of block ids, because a person reviews a batch
#: in one sitting and states those minutes once. ``grant_entry`` is the
#: grant every covered block ran under, resolved from the block index
#: and refused when the covers list spans two of them (Clause E
#: amendment of 2026-09-07): proration divides a person's minutes by
#: the covered machine hours, so a covers list reaching into a second
#: grant shrinks a block's share of a review that never looked at it.
ATTENDED_ROW_FIELDS = ("author", "minutes", "source", "covers",
                       "grant_entry", "written_at")

#: ``writer`` is additive to ``ATTENDED_ROW_FIELDS``, not part of it: a
#: row with no ``writer`` key is read exactly as every row was before
#: this existed, and every field above stays required. The one value it
#: may hold marks a declaration an automated process wrote rather than
#: a person declaring their own review minutes (BL-5, Matthew's ruling
#: of 2026-09-08 09:30: "a machine-written attendance declaration does
#: not count as review"). ``append_attended`` refuses any other value.
#: ``_attended_rows`` reads it two ways: a row it is set on never
#: counts as a review in ``resolve_attended_hours`` (see
#: ``RATIO_REASON_MACHINE_WRITTEN``), and it SUPERSEDES an earlier row
#: naming the exact same ``covers`` -- the correction for a
#: machine-written row that predates this field and cannot be edited in
#: place (the log is git-tracked and hash-pinned by a committed
#: receipt) is a new row naming the same batch, not a rewrite of the
#: old one.
ATTENDED_WRITER_MACHINE = "machine"
ATTENDED_WRITERS = (ATTENDED_WRITER_MACHINE,)

#: The row ``run_block`` appends to the block index for every block that
#: reaches its receipt: which block, the machine-hours it held the run
#: lock, the grant entry it ran under, and where its receipt is. Machine
#: fact, not human declaration, which is why it is a separate file from
#: the attended log. Three things read it -- ``append_attended``, to
#: refuse a declaration naming a block the forge never ran and to refuse
#: one whose blocks do not share a grant; ``resolve_attended_hours``, to
#: prorate a declaration across the covered blocks OF ITS OWN GRANT; and
#: ``read_block_leverage``, for the machine hours and the grant it
#: scoped the reading to.
BLOCK_INDEX_ROW_FIELDS = ("block", "run_lock_hours", "grant_entry",
                          "receipt_path", "written_at")

#: ``attended_source`` values that are not one of ``ATTENDED_SOURCES``:
#: both kinds of declaration contributed, no declaration covers the
#: block at all, or a caller supplied the hours directly through
#: ``attended_hours_fn`` (the test seam). Clause D's ``"grant_default"``
#: is gone with the per-block default it labelled; no receipt on disk
#: ever carried it, because no block ran between Clause D and Clause E.
ATTENDED_SOURCE_MIXED = "mixed"
ATTENDED_SOURCE_UNREVIEWED = "unreviewed"
ATTENDED_SOURCE_OVERRIDE = "attended_hours_fn"

#: Why a block carries no ratio. ``ratio_reason`` is null on a block
#: whose ratio was computed: a block reading unreviewed is not a block
#: reading zero, and the receipt has to be able to say which.
RATIO_REASON_NO_DECLARATION = "no covering declaration"
RATIO_REASON_ZERO_MINUTES = "covering declaration is zero minutes"
#: The declaration is real and this block took none of it, because it
#: held the run lock for no measurable time. Distinct from the two
#: above: a reason that named the wrong cause would send a reader
#: looking for a missing review that is not missing.
RATIO_REASON_ZERO_SHARE = "block took no share of the covering declaration"
#: A declaration exists, names this block, and was written by a machine
#: (BL-5). Distinct from ``RATIO_REASON_NO_DECLARATION``: that reason
#: says no row names this block at all, this one says a row does and it
#: does not count, which sends a reader to the right question --
#: "who reviewed this" rather than "did anyone write anything down".
RATIO_REASON_MACHINE_WRITTEN = "covering declaration is machine-written"

POLL_INTERVAL_S = 0.5
TERM_GRACE_S = 10.0
KILL_GRACE_S = 10.0
_KILL_POLL_S = 0.02

#: Every FORGE-GRANT entry in CLAIMS.md fixes these two numbers as the
#: block's bounds ("Block bounds: max_secs 1200 and max_steps 2000000
#: per block"). They were also the code's ONLY defaults -- a plan that
#: asked for more than the grant allowed got more, silently, because
#: nothing compared the plan's value against the grant's. These are the
#: ceiling now, enforced below regardless of what the plan requests.
GRANT_MAX_SECS = 1200.0
GRANT_MAX_STEPS = 2_000_000

_STOP_VALUES = ("budget", "stalled", "abort", "complete")

#: ``abort_reason`` on a block whose child outlived the hard abort.
#: ``_hard_abort`` returns False when the process group is still alive
#: after ``term_grace_s + kill_grace_s``, and the survivor still holds
#: the emulator pool lock. Written only where the block carries no abort
#: reason of its own: a budget or complete stop whose kill did not
#: finish. A tripped block keeps the tripped condition's name, which is
#: the value ``forge_cycle`` re-derives the positive control from.
ABORT_REASON_INCOMPLETE = "abort_incomplete"

#: ``run_block``'s refusals that happen BEFORE it launches a child, in
#: the order the checks run. A block refused on one of these ran
#: nothing: it is not one of the grant's blocks, and
#: ``scripts/forge_grant_driver.py::refused_before_launch`` reads these
#: same tuples to decide that no cycle receipt is written for it. They
#: live here and nowhere else so a refusal added to ``run_block`` cannot
#: be missing from the driver's list; the driver's test walks every
#: ``_refuse`` call site in this file against them. Two are prefixes
#: because the runner appends the underlying error after the colon.
REFUSAL_NO_GRANT_ANCHOR = "no_grant_anchor"
REFUSAL_GRANT_ENDED = "grant_ended"
REFUSAL_CMD_MISSING_OUT_FLAG = "cmd_missing_out_flag"
REFUSAL_GRANT_BLOCKS_UNBOUNDED = "grant_blocks_unbounded"
REFUSAL_GRANT_BLOCKS_EXHAUSTED = "grant_blocks_exhausted"
REFUSAL_BANK_FLOOR_UNWRITABLE = "bank_floor_unwritable"
REFUSAL_ROOT_STATE_SHA_MISMATCH = "root_state_sha_mismatch"
REFUSAL_ROOT_STATE_UNREADABLE_PREFIX = "root_state_unreadable:"
REFUSAL_LAUNCH_FAILED_PREFIX = "launch_failed:"

PRE_LAUNCH_REFUSALS = (
    REFUSAL_NO_GRANT_ANCHOR, REFUSAL_GRANT_ENDED,
    REFUSAL_CMD_MISSING_OUT_FLAG, REFUSAL_GRANT_BLOCKS_UNBOUNDED,
    REFUSAL_GRANT_BLOCKS_EXHAUSTED, REFUSAL_BANK_FLOOR_UNWRITABLE,
    REFUSAL_ROOT_STATE_SHA_MISMATCH)
PRE_LAUNCH_REFUSAL_PREFIXES = (
    REFUSAL_ROOT_STATE_UNREADABLE_PREFIX, REFUSAL_LAUNCH_FAILED_PREFIX)

#: The file every block writes its own receipt to, inside the block's
#: own ``--out`` directory. The grant entries fix the receipt's FIELDS
#: and say the runner writes it; before this, ``run_block`` returned the
#: dict and wrote nothing, so a live block left no receipt on disk at
#: all (the 2026-09-02 cv_hall dry run's first blocker).
BLOCK_RECEIPT_NAME = "block_receipt.json"

#: Every field the two FORGE-GRANT entries fix for a block receipt
#: (``CLAIMS.md``'s "Receipt fields, fixed by the ruling and written by
#: ``src/forge/block.py::run_block``", spec Section 2f). Presence is
#: what is checked, not truthiness: ``abort_reason: null`` on a clean
#: block is a recorded field, an ABSENT ``abort_reason`` is a receipt
#: that cannot answer the question the grant asks of it.
GRANT_RECEIPT_FIELDS = (
    "wall_id", "cycle_id", "grant_entry", "started", "ended", "stop",
    "attended_hours", "attended_source", "run_lock_hours",
    "ratio_machine_per_attended",
    "ratio_ok", "ratio_reason", "watchdog_trips", "positive_control",
    "fabricated_clears_unretracted", "banked", "aborted", "abort_reason",
)

#: The three sub-fields the grant fixes inside ``positive_control``.
GRANT_POSITIVE_CONTROL_FIELDS = ("injected", "caught", "banked_from_reset")


class ReceiptFieldError(ValueError):
    """Raised by ``write_block_receipt`` when a receipt is missing a
    field the grant requires. Carries the full list, not just the
    first, and is raised BEFORE any byte is written, so a partial
    receipt never reaches disk to be read later as if it were whole."""

    def __init__(self, missing):
        self.missing = list(missing)
        super().__init__(
            "block receipt missing grant-required field(s): "
            + ", ".join(self.missing))


def write_json_atomic(path: Path, obj) -> Path:
    """Write ``obj`` as JSON through a temp file in the same directory
    and ``os.replace`` it into place, so a reader that opens ``path``
    while it is being written or rewritten sees the previous whole file
    or the new whole file, never a torn one. Same pattern as
    ``scripts/forge_grant_driver.py::write_json``; the receipts this
    module and ``loop.py`` write are read live by the close script and
    by ``grant.py::blocks_spent_under_grant``, which parses them with
    nothing catching a half-written record."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return path


def write_block_receipt(receipt: dict, out_dir: Path) -> Path:
    """Write ``receipt`` to ``<out_dir>/block_receipt.json`` and return
    the path, after checking it carries every field the grant fixes.

    Refuses (``ReceiptFieldError``) rather than writing a receipt that
    is missing one: a receipt is the only thing a later reader has, so
    one that silently omits ``attended_hours`` or ``watchdog_trips``
    would be indistinguishable from a block that recorded them as
    absent. ``receipt["receipt_path"]`` is set to the path before the
    write, so the file names itself and the returned dict carries the
    same string. The write is atomic (``write_json_atomic``): the
    driver rewrites this file after ``run_block`` wrote it, and a
    reader in between must never see half of either.
    """
    missing = [f for f in GRANT_RECEIPT_FIELDS if f not in receipt]
    control = receipt.get("positive_control")
    if isinstance(control, dict):
        missing += [f"positive_control.{f}"
                    for f in GRANT_POSITIVE_CONTROL_FIELDS if f not in control]
    elif "positive_control" not in missing:
        missing.append("positive_control (not a mapping)")
    if missing:
        raise ReceiptFieldError(missing)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / BLOCK_RECEIPT_NAME
    receipt["receipt_path"] = str(path)
    return write_json_atomic(path, receipt)


class AttendedSourceError(ValueError):
    """Raised by ``append_attended`` when a caller tries to put anything
    but an operator-declared number of minutes into the attended log.

    The two shapes it refuses are an interval (``start``/``end``, which
    is how a block's own wall clock reached the attended column of
    block 1 under FORGE-GRANT-cv_hall-2026-09-01) and a row whose
    author, minutes or source is missing or malformed. It is a refusal
    and not a warning because the number this file carries is the
    denominator of the grant's leverage ratio: a wrong one does not
    look wrong, it looks like a result.
    """


def append_block_index(index_path: Path, *, block: str,
                        run_lock_hours: float,
                        grant_entry: Optional[str] = None,
                        receipt_path: Optional[str] = None,
                        written_at: Optional[str] = None,
                        now_fn: Optional[Callable[[], str]] = None) -> Path:
    """Append one row to the block index and return its path:
    ``{block, run_lock_hours, grant_entry, receipt_path, written_at}``.

    The index is the list of blocks that actually ran, with the machine
    hours each held the run lock and the grant each ran under. It is
    machine fact and no part of it is anybody's statement, which is why
    it is a different file from the attended log. ``append_attended``
    refuses a declaration naming a block that is not in here and one
    whose named blocks do not all carry the same ``grant_entry``, and
    ``resolve_attended_hours`` prorates a declaration across the covered
    blocks of its own grant by the hours in here.

    ``grant_entry`` is REQUIRED and is the CLAIMS.md grant anchor from
    the block's plan (Clause E amendment of 2026-09-07). Before it, the
    index was one flat namespace across every grant and every wall, and
    a covers list could reach across it: padding a real ten-minute
    review of a 1.0-machine-hour block with one already-run 50.0-hour
    block from a different grant took that block's reading from 6.0 to
    306.0 with no additional minute of review spent on it. The grant on
    the row is what makes that covers list refusable.
    ``tests/test_forge_block.py::test_every_block_index_row_names_its_grant``
    fails by name when the requirement is removed.

    A later row for the same block supersedes an earlier one, so a
    re-run block's own hours and grant are the ones a declaration
    prorates by.
    """
    if not isinstance(block, str) or not block.strip():
        raise AttendedSourceError(
            f"block index row needs a non-empty block, got {block!r}")
    if isinstance(run_lock_hours, bool) or not isinstance(
            run_lock_hours, (int, float)):
        raise AttendedSourceError(
            "block index row needs numeric run_lock_hours, got "
            f"{run_lock_hours!r}")
    if run_lock_hours < 0:
        raise AttendedSourceError(
            f"run_lock_hours cannot be negative, got {run_lock_hours!r}")
    if not isinstance(grant_entry, str) or not grant_entry.strip():
        raise AttendedSourceError(
            "block index row needs the grant entry the block ran under, got "
            f"grant_entry={grant_entry!r}. A row with no grant cannot be "
            "shown to belong with the other blocks a declaration covers, and "
            "proration across a covers list that silently spans two grants "
            "is what the Clause E amendment of 2026-09-07 refuses (spec "
            "FORGE_SPEC_2026-09-01.md).")
    now_fn = now_fn or (
        lambda: time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()))
    path = Path(index_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"block": block, "run_lock_hours": float(run_lock_hours),
           "grant_entry": grant_entry,
           "receipt_path": receipt_path,
           "written_at": written_at or now_fn()}
    with open(path, "a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def _index_rows(index_path: Path) -> dict:
    """``{block id: {"run_lock_hours": float, "grant_entry": str}}`` from
    the block index, later rows winning over earlier ones.

    A row with no usable ``grant_entry`` is DROPPED, not kept with a
    null grant. A block whose grant cannot be established cannot be
    shown to belong with the others in a covers list, and the whole
    point of the 2026-09-07 amendment is that membership of a covers
    list has to be provable rather than assumed. Dropping it makes the
    block read unreviewed, which is the conservative direction: a
    missing review is never mistaken for a passing ratio.

    A missing file, an unparseable line or a malformed row contributes
    nothing and never raises: an index read is telemetry for the ratio,
    not a gate input that can refuse a block.
    """
    try:
        lines = Path(index_path).read_text().splitlines()
    except OSError:
        return {}
    out: dict = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        block = row.get("block")
        hours = row.get("run_lock_hours")
        grant = row.get("grant_entry")
        if not isinstance(block, str) or not block.strip():
            continue
        if isinstance(hours, bool) or not isinstance(hours, (int, float)):
            continue
        if hours < 0:
            continue
        if not isinstance(grant, str) or not grant.strip():
            continue
        out[block] = {"run_lock_hours": float(hours), "grant_entry": grant}
    return out


def _block_index(index_path: Path) -> dict:
    """``{block id: run_lock_hours}`` from the block index: the machine
    hours half of ``_index_rows``, for the callers that only divide.
    """
    return {b: r["run_lock_hours"] for b, r in _index_rows(index_path).items()}


def _block_grants(index_path: Path) -> dict:
    """``{block id: grant_entry}`` from the block index: the grant half
    of ``_index_rows``, for the callers that only scope.
    """
    return {b: r["grant_entry"] for b, r in _index_rows(index_path).items()}


def append_attended(attended_log: Path, *, author: Optional[str] = None,
                     minutes: Optional[float] = None,
                     source: Optional[str] = None,
                     covers: Optional[Sequence[str]] = None,
                     grant_entry: Optional[str] = None,
                     written_at: Optional[str] = None,
                     now_fn: Optional[Callable[[], str]] = None,
                     block_index: Optional[Path] = None,
                     start: Optional[str] = None,
                     end: Optional[str] = None,
                     who: Optional[str] = None,
                     checked: Optional[str] = None,
                     block: Optional[str] = None,
                     writer: Optional[str] = None) -> Path:
    """Append one review declaration to ``attended_log`` and return its
    path.

    Attended time is HUMAN minutes (Matthew's ruling of 2026-09-04,
    spec Clause D) and a person declares them once over a batch of
    blocks (Matthew's ruling of 2026-09-04 09:30, spec Clause E). The
    row is ``{author, minutes, source, covers, grant_entry,
    written_at}``, plus ``writer`` when given (BL-5, additive --
    ``ATTENDED_WRITERS`` names the one value it may hold and a row that
    omits it reads exactly as it always has): ``author`` is the person
    the minutes belong to, ``minutes`` is their own number for the
    whole sitting, ``source`` is
    ``"declared"`` or ``"measured"``, ``covers`` lists the block ids
    that sitting covered, ``grant_entry`` is the one grant all of them
    ran under, and ``written_at`` stamps when the row was written -- a
    stamp for the audit trail, never an input to the arithmetic.

    **What this function cannot check.** ``author`` is a string a caller
    supplies. Nothing here distinguishes a person typing their own
    minutes from a script writing the same bytes, and nothing here can:
    a library function has no view of who invoked it. The human-facing
    door is ``src/forge/attend.py`` (``python -m src.forge.attend``),
    which refuses a non-interactive caller unless it passes
    ``--i-am-a-human-reviewing``, and that flag is a statement, not an
    authentication. A declaration is a human's claim and the code
    verifies its SHAPE, never its truth (spec Clause E amendment of
    2026-09-07).

    Four refusals, and each is a guard rather than a validation.

      ``start``, ``end``, ``who`` and ``checked`` are the superseded
      interval shape (Clause D). Block 1's driver passed
      ``start=<the block's own t0>`` and let ``end`` default to the
      clock, so the attended column became the block's duration and the
      ratio divided machine hours by machine hours.
      ``tests/test_forge_block.py::test_attended_row_refuses_an_interval_from_the_block_clock``
      fails by name when this refusal is removed.

      ``block`` is the superseded per-block shape (Clause E). A single
      block id is now ``covers=[block_id]``, and the keyword is kept in
      the signature only so a caller using the old shape gets a refusal
      naming the rule instead of a ``TypeError`` naming a keyword.

      A block id nothing has run is refused against the block index,
      which is the only authority on which blocks exist: a declaration
      prorates its minutes across the blocks it names, so an id no
      block ever wrote would take a real share of a person's review and
      hand it to nothing.
      ``tests/test_forge_block.py::test_declaration_naming_an_unknown_block_is_refused``
      fails by name when this refusal is removed.

      A covers list whose blocks did not all run under the SAME grant
      is refused, and so is one whose grant is not the ``grant_entry``
      the caller named. Proration divides the sitting's minutes by the
      covered machine hours, so every block a covers list reaches into
      shrinks every other block's share. Reaching into a second grant
      shrinks a block's share using machine time from a run the sitting
      never looked at: a genuine ten-minute review of one
      1.0-machine-hour block reads 6.0 alone and 306.0 once one
      already-run 50.0-hour block from another grant is added to the
      list, with not one further minute of review spent.
      ``tests/test_forge_block.py::test_a_declaration_cannot_span_two_grants``
      fails by name when this refusal is removed.

    The unknown-block refusal is also why a declaration is written
    AFTER the blocks it covers: they have to have run to be in the
    index. That is the order the ruling describes -- a person reviews a
    batch in one sitting, then states the minutes.
    """
    legacy = [name for name, value in (("start", start), ("end", end),
                                       ("who", who), ("checked", checked))
              if value is not None]
    if legacy:
        raise AttendedSourceError(
            "attended rows carry declared minutes, never an interval; "
            "refused keyword(s): " + ", ".join(legacy)
            + ". Attended time is the minutes a person spent, so a block "
            "or a cycle cannot write its own wall clock here (spec "
            "FORGE_SPEC_2026-09-01.md, Clause D addendum of 2026-09-04).")
    if block is not None:
        raise AttendedSourceError(
            "an attended declaration covers a BATCH of blocks and names "
            f"them in `covers`; refused keyword: block={block!r}. One "
            "review states its minutes once and lists the blocks it "
            "covered, so a single block is covers=[block_id] (spec "
            "FORGE_SPEC_2026-09-01.md, Clause E addendum of 2026-09-07).")
    if not isinstance(author, str) or not author.strip():
        raise AttendedSourceError(
            f"attended declaration needs a non-empty author, got {author!r}")
    if isinstance(covers, str) or not isinstance(covers, (list, tuple)) \
            or not covers:
        raise AttendedSourceError(
            "attended declaration needs a non-empty list of block ids in "
            f"covers, got {covers!r}")
    bad = [c for c in covers if not isinstance(c, str) or not c.strip()]
    if bad:
        raise AttendedSourceError(
            f"covers must hold non-empty block ids, got {bad!r}")
    if len(set(covers)) != len(covers):
        raise AttendedSourceError(
            f"covers names the same block twice, got {list(covers)!r}")
    if source not in ATTENDED_SOURCES:
        raise AttendedSourceError(
            f"attended declaration source must be one of {ATTENDED_SOURCES}, "
            f"got {source!r}")
    if isinstance(minutes, bool) or not isinstance(minutes, (int, float)):
        raise AttendedSourceError(
            f"attended declaration needs numeric minutes, got {minutes!r}")
    if minutes < 0:
        raise AttendedSourceError(
            f"attended minutes cannot be negative, got {minutes!r}")
    if grant_entry is not None and (not isinstance(grant_entry, str)
                                     or not grant_entry.strip()):
        raise AttendedSourceError(
            "attended declaration grant_entry must be a non-empty grant "
            f"anchor when given, got {grant_entry!r}")
    if writer is not None and writer not in ATTENDED_WRITERS:
        raise AttendedSourceError(
            f"attended declaration writer must be one of {ATTENDED_WRITERS} "
            f"when given, got {writer!r}. Omit it entirely for a human "
            "declaration -- there is no value that means that.")
    grants_by_block = _block_grants(block_index or DEFAULT_BLOCK_INDEX)
    unknown = [c for c in covers if c not in grants_by_block]
    if unknown:
        raise AttendedSourceError(
            "attended declaration names block id(s) the block index has "
            "never heard of: " + ", ".join(repr(u) for u in unknown)
            + ". `run_block` indexes every block that reaches its receipt, "
            "so an id that is not in there never ran under this tree; "
            "prorating a person's minutes across it would take a share of "
            "their review and give it to nothing (spec "
            "FORGE_SPEC_2026-09-01.md, Clause E addendum of 2026-09-07).")
    covered_grants = sorted({grants_by_block[c] for c in covers})
    if len(covered_grants) > 1:
        detail = "; ".join(
            f"{g}: " + ", ".join(repr(c) for c in covers
                                 if grants_by_block[c] == g)
            for g in covered_grants)
        raise AttendedSourceError(
            "an attended declaration covers ONE grant's blocks and this "
            f"covers list spans {len(covered_grants)} -- {detail}. One "
            "sitting's minutes are prorated by the covered machine hours, "
            "so a block from another grant in the list shrinks every other "
            "block's share using machine time the sitting never reviewed, "
            "which RAISES their ratios without a further minute spent (spec "
            "FORGE_SPEC_2026-09-01.md, Clause E amendment of 2026-09-07).")
    covered_grant = covered_grants[0]
    if grant_entry is not None and grant_entry != covered_grant:
        raise AttendedSourceError(
            f"attended declaration names grant_entry={grant_entry!r} but "
            f"every block it covers ran under {covered_grant!r}. The index "
            "is the authority on which grant a block ran under, so a "
            "declaration disagreeing with it is refused rather than "
            "quietly rescoped (spec FORGE_SPEC_2026-09-01.md, Clause E "
            "amendment of 2026-09-07).")

    now_fn = now_fn or (
        lambda: time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()))
    path = Path(attended_log)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"author": author, "minutes": float(minutes), "source": source,
           "covers": list(covers), "grant_entry": covered_grant,
           "written_at": written_at or now_fn()}
    if writer is not None:
        row["writer"] = writer
    with open(path, "a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")
    return path


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())


def _pid_alive(pid: int) -> bool:
    """True iff `pid` is still running. `run_block` launches the child
    directly (via `scripts/detach.py`'s `subprocess.Popen`), so it is
    OUR waitpid-able child even though `start_new_session=True` moves
    it into its own process GROUP -- an exited-but-unreaped child stays
    a zombie, and a bare `os.kill(pid, 0)` keeps reporting a zombie as
    alive until something reaps it. The `waitpid(WNOHANG)` reap below
    is what turns a real "complete" stop into a fast one instead of a
    wait for `max_secs` to time it out."""
    try:
        reaped_pid, _status = os.waitpid(pid, os.WNOHANG)
        if reaped_pid == pid:
            return False
    except (ChildProcessError, OSError):
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _sha_of_file(path: Path) -> Optional[str]:
    """First 16 hex chars of the file's sha256, or None if it can't be
    read (missing, permission). A short fingerprint, not the full hash:
    ``root_state_sha`` is compared for equality only, never displayed as
    a full digest anywhere a human reads it."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def _full_sha_of_file(path: Optional[Path]) -> Optional[str]:
    """The file's whole sha256 as hex, or None if it can't be read. The
    grant records the shared root state's FULL digest, and the ruling 17
    control is judged on that digest reading the same before and after a
    block -- ``_sha_of_file`` above returns the 16-character fingerprint
    the poll loop compares, which is not the value the grant names."""
    if path is None:
        return None
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _bank_rom_sha256(cmd: list, repo: Path) -> Optional[str]:
    """The full sha256 of the ROM the child solved against, for the
    parity gate's rom cross-check (``parity_gate.require_parity_receipt``
    refuses a receipt recorded against a different ROM). Resolved from
    the child's own config, in the order the solver itself resolves it:
    an explicit ``--rom`` flag wins, else the ``rom:`` key of the
    ``--profile`` file. ``None`` means this runner genuinely cannot know
    the ROM (no flags naming one, or the profile does not pin one) --
    the gate then records a DEGRADED verdict instead of skipping the
    check silently, so never treat None as a verified pass."""
    rom = _flag_value(cmd, "--rom")
    if rom is None:
        profile = _flag_value(cmd, "--profile")
        if profile is None:
            return None
        try:
            import yaml as _yaml
            cfg = _yaml.safe_load(Path(profile).read_text()) or {}
        except (OSError, ValueError):
            return None
        rom = cfg.get("rom")
        if not rom:
            return None
    return _full_sha_of_file(_resolve(repo, str(rom)))


def _corrupt_root_state(path: Path) -> bool:
    """Best-effort mid-block wrongful-reset injection: appends
    distinguishing bytes to whatever file `path` names so its sha256
    changes under it. Returns True iff the write happened. This is what
    makes ``inject_wrongful_reset`` a real action against whatever child
    is running -- synthetic fixture or the real solver -- rather than a
    description the child's own script has to act out. `run_block` never
    calls this with the path a plan named directly: by the time it is
    reachable, `root_state_path` has already been reassigned to this
    block's own sandboxed copy (row 0b correction), so a write here can
    only ever land on that copy, never on a file other blocks or walls
    depend on. Never raises: a failed injection is reported by the trip
    never firing, which the positive-control test reads directly
    (``caught`` stays False), not by an exception escaping the poll
    loop."""
    try:
        with open(path, "ab") as f:
            f.write(b"\x00FORGE_INJECTED_WRONGFUL_RESET\x00")
        return True
    except OSError:
        return False


def _flag_value(cmd: list, flag: str) -> Optional[str]:
    for i, tok in enumerate(cmd):
        if tok == flag and i + 1 < len(cmd):
            return str(cmd[i + 1])
    return None


def _set_flag_value(cmd: list, flag: str, new_value: str) -> list:
    """A new cmd list with `flag`'s value replaced by `new_value`. Used
    to point the launched child at this block's own sandboxed copy of
    `--root-state`, never at the path the plan named directly."""
    out = list(cmd)
    for i, tok in enumerate(out):
        if tok == flag and i + 1 < len(out):
            out[i + 1] = str(new_value)
            break
    return out


def _resolve(repo: Path, value: Optional[str]) -> Optional[Path]:
    if value is None:
        return None
    p = Path(value)
    return p if p.is_absolute() else (repo / p)


def _tail_row(progress_path: Path) -> Optional[dict]:
    """The last well-formed JSON row in a progress.jsonl-shaped file, or
    None if the file is absent, empty, or every line is unparseable (a
    read racing the child's own single ``f.write(json.dumps(line) +
    "\\n")`` call -- go_explore_solve.py:8645 -- so a torn tail is read
    as "no new row yet", never as a decrease)."""
    try:
        lines = Path(progress_path).read_text().splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            return json.loads(line)
        except ValueError:
            continue
    return None


def wrongful_reset(
    prev_row: Optional[dict],
    cur_row: Optional[dict],
    *,
    root_state_sha: Optional[str] = None,
    current_root_sha: Optional[str] = None,
    lock_holder_pid: Optional[int] = None,
    child_pid: Optional[int] = None,
    root_state_seen: bool = False,
    lock_unreadable: bool = False,
) -> dict:
    """``{"reason": <str>}`` naming the first tripped condition (checked
    in the module docstring's fixed order), else ``{"reason": None}``.

    Every comparison here is independently gated on both sides being
    present and numeric/comparable -- a missing or malformed field reads
    as "nothing to compare", never as a trip, so a torn read or an
    absent lock file cannot itself manufacture a wrongful-reset verdict.

    Two exceptions, and they are the point of FORGE-FIX-4: a watchdog
    that reads its own blindness as "no evidence of a reset" is the one
    shape of failure a wrongful-reset watchdog may not have.
    ``_sha_of_file`` and ``run_lock.read_lock`` both return ``None`` on
    a file they cannot read, so deleting or chmod-ing the root state
    mid-block, or truncating the child's ``.run.lock``, switched that
    condition OFF for the rest of the block.

    ``root_state_seen`` is the caller's statement that this file HAS
    been read (``run_block`` writes the sandbox copy itself before
    launch, so it knows): a ``None`` reading under it is a loss, not an
    absence, and trips ``root_state_lost``. ``lock_unreadable`` is the
    caller's statement that the lock FILE is present and did not parse,
    which trips ``lock_unreadable``. A lock that is simply GONE is
    deliberately not a trip on either flag: a child releases its own
    lock as it exits, so "missing" cannot be told apart from a clean
    stop without racing that exit. Both default False, so a caller that
    has read neither file keeps the old "nothing to compare" reading.
    """
    if prev_row is not None and cur_row is not None:
        pc, cc = prev_row.get("cells"), cur_row.get("cells")
        if isinstance(pc, (int, float)) and isinstance(cc, (int, float)) \
                and cc < pc:
            return {"reason": "cells_decreased"}
        ps, cs = prev_row.get("solutions"), cur_row.get("solutions")
        if isinstance(ps, (int, float)) and isinstance(cs, (int, float)) \
                and cs < ps:
            return {"reason": "solutions_decreased"}
    if root_state_seen and current_root_sha is None:
        return {"reason": "root_state_lost"}
    if root_state_sha is not None and current_root_sha is not None \
            and current_root_sha != root_state_sha:
        return {"reason": "root_state_mismatch"}
    if lock_unreadable:
        return {"reason": "lock_unreadable"}
    if lock_holder_pid is not None and child_pid is not None \
            and lock_holder_pid != child_pid:
        return {"reason": "lock_holder_mismatch"}
    return {"reason": None}


def positive_control_caught(
    *,
    injected_done: bool,
    trip_reason: Optional[str],
    injected_sha: Optional[str],
    root_sha_at_trip: Optional[str],
) -> bool:
    """True iff this runner's OWN positive-control injection is what
    tripped the watchdog. Public and pure so the field every
    FORGE-GRANT block gates on can be exercised directly, one input at
    a time, rather than only through a live block whose timing decides
    which combinations are reachable at all.

    Three separate facts have to hold, and not one of them is the
    plan's ``inject_wrongful_reset`` request flag:

    1. ``injected_done`` -- ``_corrupt_root_state`` actually wrote its
       bytes. A plan that asks for an injection it could not perform
       (no ``--root-state`` in the cmd, no ``root_state_sha`` to
       compare against, an unwritable copy, or a block that tripped or
       ended before the injection point was reached) has nothing to be
       credited for.
    2. ``trip_reason == "root_state_mismatch"`` -- the injection can
       only trip condition 3 of the four. A block that aborted on
       ``cells_decreased``, ``solutions_decreased`` or
       ``lock_holder_mismatch`` was tripped by the child or by the
       lock, not by this runner.
    3. ``root_sha_at_trip == injected_sha`` -- the fingerprint the
       watchdog read at the trip is the one the injection left behind,
       not some third value. This separates "our injection fired and a
       root mismatch tripped" (a coincidence an outside actor swapping
       the same file in the same window would satisfy) from "the
       mismatch the watchdog caught is the one we wrote".
    """
    if not injected_done:
        return False
    if trip_reason != "root_state_mismatch":
        return False
    if injected_sha is None or root_sha_at_trip is None:
        return False
    return root_sha_at_trip == injected_sha


def _grant_anchor_present(grant_entry: Optional[str], claims_path: Path,
                          wall_id: Optional[str] = None) -> bool:
    """True only when ``grant_entry``'s fragment names this wall and is a
    real Markdown HEADING in ``claims_path`` reading exactly that
    fragment. Two clauses beyond the old bare ``anchor in text``
    substring test, one per hole that test left open:

      1. **Foreign, truncated or empty fragment.** ``FORGE-GRANT-cv`` is
         a substring of ``FORGE-GRANT-cv_hall-2026-09-01``, so a plan on
         ``contra_wall`` naming the ``cv_hall`` anchor read as granted.
         The grants are per wall (CLAIMS.md:1001, :1064), so the
         fragment has to carry the plan's own ``wall_id``. The same
         clause closes the empty fragment: ``"#"`` and ``"CLAIMS.md#"``
         both split to ``""``, which is a substring of every file, so a
         CLAIMS.md holding no grant at all admitted the block -- and no
         non-empty ``wall_id`` is a substring of ``""``. A separate
         ``if not anchor`` guard would have no case left of its own, so
         there is not one.
      2. **A body citation instead of a heading.** Every landed grant
         quotes its own ``grant_entry`` string inside its prose
         (CLAIMS.md:1001-1002, :1064-1065), so deleting the heading to
         withdraw a grant left the quoted copy behind and a substring
         test kept passing on it. The anchor has to be a heading, which
         is what a ``CLAIMS.md#...`` fragment means and the only line
         that withdrawing the entry actually removes.

    The heading form accepted is CommonMark ATX with up to three leading
    spaces and no closing hash run, which is what both landed grants use
    (``#### FORGE-GRANT-cv_hall-2026-09-01``).
    """
    if not grant_entry:
        return False
    anchor = grant_entry.split("#", 1)[-1] if "#" in grant_entry else grant_entry
    if not wall_id or wall_id not in anchor:
        return False
    try:
        text = Path(claims_path).read_text()
    except OSError:
        return False
    heading = re.compile(r"^ {0,3}#{1,6}[ \t]+" + re.escape(anchor) + r"[ \t]*$",
                         re.MULTILINE)
    return heading.search(text) is not None


def _grant_ended(grant_state_path: Path) -> bool:
    try:
        data = json.loads(Path(grant_state_path).read_text())
    except (OSError, ValueError):
        return False
    return data.get("status") == "GRANT_ENDED"


def _mark_grant_ended(grant_state_path: Path, wall_id: str, cycle_id: str,
                       reason: str) -> None:
    """Writes GRANT_ENDED, per the ruling: "the moment a wrongful reset
    banks an artifact, the runner writes GRANT_ENDED to
    runs/forge/grant_state.json and refuses every later block." Called
    only from the defensive check in `run_block` below -- an aborted
    block never banks by construction, so this should never fire in
    correct operation; it exists as the backstop if that invariant is
    ever broken."""
    grant_state_path.parent.mkdir(parents=True, exist_ok=True)
    grant_state_path.write_text(json.dumps({
        "status": "GRANT_ENDED", "wall_id": wall_id, "cycle_id": cycle_id,
        "reason": reason, "t": _now_iso(),
    }, indent=2) + "\n")


def _attended_rows(attended_log: Path) -> list:
    """Every well-formed DECLARATION in ``attended_log``, in file order.
    A row counts only when it carries a non-empty ``author``, a
    non-negative numeric ``minutes``, a ``source`` in
    ``ATTENDED_SOURCES``, a ``covers`` list of non-empty block ids and a
    non-empty ``grant_entry``.

    Everything else is ignored, and three superseded shapes are what
    that filter is for. The Clause D interval ``{"start": iso, "end":
    iso}`` has no ``minutes``, so a wall-clock row written past
    ``append_attended`` contributes zero hours rather than the duration
    between its stamps -- the four legacy rows in
    ``runs/forge/attended.jsonl`` are of that shape. The Clause D
    per-block row ``{"author", "minutes", "source", "block"}`` has no
    ``covers``, so a row written under the retired per-block rule
    cannot bring the retired per-block default back through the log.
    The unamended Clause E row has no ``grant_entry``, so a hand-written
    row cannot dodge grant scoping by leaving the field off; it reads as
    no declaration at all, which makes the blocks it names unreviewed
    rather than free.
    ``tests/test_forge_block.py::test_attended_hours_ignore_a_wall_clock_row_written_past_the_api``
    fails by name when this filter is loosened.

    A row whose ``writer`` key is present and not one of
    ``ATTENDED_WRITERS`` is ignored the same way; one that is absent
    reads as a human declaration, exactly as it always has.

    A missing file or an unparseable line contributes nothing and never
    raises: an attended-log read is telemetry for the ratio, not a gate
    input that can refuse a block (see ``run_block``'s ratio handling).

    **A machine-written row SUPERSEDES an earlier row naming the exact
    same batch** (BL-5). ``covers`` is not a natural key on disk --
    nothing stops the same batch being named twice -- and an ordinary
    second declaration over an unchanged batch really is a second
    review, so it is summed rather than replacing the first (see the
    zero-minute row in
    ``test_attended_hook_records_a_declaration_and_the_blocks_it_covers``,
    which still counts after an identical-``covers`` row precedes it).
    A machine-written row is different: it exists to correct a row that
    predates ``writer`` and cannot be edited in place (the log is
    git-tracked and hash-pinned by a committed receipt), so the honest
    fix is a new row naming the same ``covers``, and that new row
    replaces the old one's standing rather than adding a second review
    beside it. The match is on ``(covers as a set, grant_entry)``, not
    list order, so the append does not have to reproduce the original
    row's block ordering.
    ``tests/test_forge_block.py::test_a_machine_written_row_supersedes_the_declaration_it_names``
    fails by name when this collapse is removed.
    """
    try:
        lines = Path(attended_log).read_text().splitlines()
    except OSError:
        return []
    rows = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        minutes = row.get("minutes")
        if isinstance(minutes, bool) or not isinstance(minutes, (int, float)):
            continue
        if minutes < 0:
            continue
        if row.get("source") not in ATTENDED_SOURCES:
            continue
        author = row.get("author")
        if not isinstance(author, str) or not author.strip():
            continue
        covers = row.get("covers")
        if isinstance(covers, str) or not isinstance(covers, (list, tuple)):
            continue
        if not covers or not all(
                isinstance(c, str) and c.strip() for c in covers):
            continue
        grant = row.get("grant_entry")
        if not isinstance(grant, str) or not grant.strip():
            continue
        writer = row.get("writer")
        if writer is not None and writer not in ATTENDED_WRITERS:
            continue
        row["covers"] = list(covers)
        rows.append(row)

    def _batch_key(r):
        return (frozenset(r["covers"]), r["grant_entry"])

    machine_batches = {_batch_key(r) for r in rows
                       if r.get("writer") == ATTENDED_WRITER_MACHINE}
    if machine_batches:
        rows = [r for r in rows
                if r.get("writer") == ATTENDED_WRITER_MACHINE
                or _batch_key(r) not in machine_batches]
    return rows


def _attended_hours(attended_log: Path) -> float:
    """Total DECLARED hours in ``attended_log``: every valid
    declaration's ``minutes``, divided by 60.

    This is the log's own total and nothing in the ratio path reads it.
    A block reads only the declarations that cover it, prorated by its
    share of their machine hours (``resolve_attended_hours``), because
    Clause E makes the minutes belong to a batch rather than to the
    log. Kept as the one-line answer to "how much declared review is in
    this file", which is what a reader checking a cycle wants first.
    """
    return sum(float(row["minutes"]) for row in _attended_rows(attended_log)) / 60.0


def declarations_covering(attended_log: Path, block: str) -> list:
    """Every declaration in ``attended_log`` whose ``covers`` names
    ``block``, in file order. None, usually one, and more than one when
    the same batch was reviewed twice -- each then contributes its own
    prorated share, because two sittings really are two sittings.
    """
    return [row for row in _attended_rows(attended_log)
            if block in row["covers"]]


def resolve_attended_hours(attended_log: Path, *, block: str,
                            block_index: Optional[Path] = None,
                            machine_hours: Optional[dict] = None,
                            grant_entry: Optional[str] = None) -> tuple:
    """Attended hours for one block, the source string its receipt
    records, and the reason it carries no ratio: ``(hours, source,
    reason)``.

    Clause E (Matthew's ruling of 2026-09-04 09:30, spec addendum of
    2026-09-07): a person reviews a batch of blocks in one sitting and
    declares those minutes once, so the minutes belong to the batch and
    not to any one block in it. A block's share of them is its share of
    the covered blocks' machine hours::

        attended_i = declared_hours * h_i / sum(h_c for c in covers)

    which makes every block a declaration covers read the same ratio,
    the covered machine hours over the declared hours, however the
    machine hours are distributed inside the batch. Four twenty-minute
    blocks under one ten-minute declaration each read 8.0 against the
    6.0 floor.

    A block no declaration covers reads ``(None, "unreviewed", "no
    covering declaration")``. It does not read zero and it does not
    take a default. Clause D's five-minutes-a-block fallback pinned the
    ratio at exactly 4.0 at this grant's 1200-second block ceiling, for
    every block, forever, which is a fact about the arithmetic and not
    about the run.
    ``tests/test_forge_block.py::test_a_block_with_no_declaration_takes_no_default``
    fails by name when a per-block default comes back.

    Machine hours come from the block index ``run_block`` appends to,
    with ``machine_hours`` overriding it for the block being written
    right now, whose index row is not written until its receipt is.
    A covered id the index has never heard of contributes zero to the
    denominator of the share, which makes this block's share LARGER and
    its ratio SMALLER -- the conservative direction, and unreachable
    through ``append_attended``, which refuses a declaration naming a
    block that never ran.

    **Proration is scoped to one grant** (Clause E amendment of
    2026-09-07). A declaration is read only when its ``grant_entry``
    matches this block's, taken from the index and overridable through
    ``grant_entry`` for the block being written right now. Inside a
    declaration, only covered blocks of that same grant enter the
    denominator. ``append_attended`` already refuses a covers list
    spanning two grants, so this is the second half of the same rule
    and covers a row hand-written past the API: the foreign block
    contributes nothing, the target keeps its whole share of the
    declaration, and the ratio falls to what the review actually bought
    instead of the inflated number padding would have produced.
    ``tests/test_forge_block.py::test_proration_counts_only_the_declarations_own_grant``
    fails by name when this scoping is removed.

    **A machine-written declaration does not count as review** (BL-5,
    Matthew's ruling of 2026-09-08 09:30). Filtered out here, after
    grant scoping and before the share arithmetic: a block covered only
    by ``writer="machine"`` rows reads ``(None, "unreviewed",
    RATIO_REASON_MACHINE_WRITTEN)`` rather than
    ``RATIO_REASON_NO_DECLARATION`` -- the two are different facts, one
    row-on-disk-that-does-not-count and one no-row-at-all, and the
    reason says which. A block covered by both kinds reads only the
    human ones; the machine rows contribute nothing to the sum below.
    ``tests/test_forge_block.py::test_a_machine_written_row_supersedes_the_declaration_it_names``
    fails by name when this filter is removed.
    """
    decls = declarations_covering(attended_log, block)
    if not decls:
        return None, ATTENDED_SOURCE_UNREVIEWED, RATIO_REASON_NO_DECLARATION
    rows_by_block = _index_rows(block_index or DEFAULT_BLOCK_INDEX)
    hours_by_block = {b: r["run_lock_hours"] for b, r in rows_by_block.items()}
    grants_by_block = {b: r["grant_entry"] for b, r in rows_by_block.items()}
    hours_by_block.update(machine_hours or {})
    if grant_entry is not None:
        grants_by_block[block] = grant_entry
    my_grant = grants_by_block.get(block)
    # A block whose grant cannot be established is not a block a
    # declaration can be shown to cover, so it reads unreviewed rather
    # than taking a share on the strength of the id matching.
    decls = [row for row in decls if row["grant_entry"] == my_grant] \
        if my_grant is not None else []
    if not decls:
        return None, ATTENDED_SOURCE_UNREVIEWED, RATIO_REASON_NO_DECLARATION
    machine_decls = [row for row in decls
                     if row.get("writer") == ATTENDED_WRITER_MACHINE]
    if machine_decls:
        decls = [row for row in decls if row not in machine_decls]
        if not decls:
            return (None, ATTENDED_SOURCE_UNREVIEWED,
                    RATIO_REASON_MACHINE_WRITTEN)
    mine = float(hours_by_block.get(block, 0.0))
    hours = 0.0
    for row in decls:
        same_grant = [c for c in row["covers"]
                      if grants_by_block.get(c) == my_grant]
        covered = sum(float(hours_by_block.get(c, 0.0)) for c in same_grant)
        # Every covered block at zero machine hours has no share to
        # take, so the declaration splits evenly rather than dividing by
        # zero. It is the only case where the split is not by hours.
        share = (mine / covered) if covered > 0 else 1.0 / len(same_grant)
        hours += float(row["minutes"]) / 60.0 * share
    sources = {row["source"] for row in decls}
    source = sources.pop() if len(sources) == 1 else ATTENDED_SOURCE_MIXED
    if hours > 0:
        return hours, source, None
    # Zero hours has two causes and they are not the same fact: nobody
    # declared any minutes, or minutes were declared and this block's
    # share of them is zero because it held the lock for no measurable
    # time. Naming the wrong one sends a reader hunting for a review
    # that is not missing.
    declared = sum(float(row["minutes"]) for row in decls)
    return hours, source, (RATIO_REASON_ZERO_MINUTES if declared <= 0
                           else RATIO_REASON_ZERO_SHARE)


def read_block_leverage(block: str, *, attended_log: Path,
                         block_index: Optional[Path] = None) -> dict:
    """One block's leverage READING as the declarations stand now:
    ``{"block", "grant_entry", "attended_hours", "attended_source",
    "run_lock_hours", "ratio", "ratio_ok", "ratio_reason"}``.

    A declaration is normally written after the blocks it covers, so
    the receipt ``run_block`` wrote usually says unreviewed and this is
    where the reviewed number comes from. It never edits that receipt:
    receipts are immutable, and a declaration landing later is a new
    reading of the same block, not a correction of the record of what
    the block did.

    ``run_lock_hours`` and ``grant_entry`` are the block's own row in
    the index, so a block the index has never heard of reads unreviewed
    here whatever the log says. The grant is carried out to the caller
    because it is what the proration was scoped to (Clause E amendment
    of 2026-09-07): a reading that does not say which grant it prorated
    within cannot be checked against the declaration that produced it.
    """
    rows_by_block = _index_rows(block_index or DEFAULT_BLOCK_INDEX)
    row = rows_by_block.get(block)
    rl_hours = None if row is None else row["run_lock_hours"]
    at_hours, source, reason = resolve_attended_hours(
        attended_log, block=block, block_index=block_index)
    ratio = (rl_hours / at_hours
             if rl_hours is not None and at_hours is not None and at_hours > 0
             else None)
    return {
        "block": block,
        "grant_entry": None if row is None else row["grant_entry"],
        "attended_hours": at_hours,
        "attended_source": source,
        "run_lock_hours": rl_hours,
        "ratio": None if ratio is None else round(ratio, 4),
        "ratio_ok": bool(ratio is not None and ratio >= RATIO_FLOOR),
        "ratio_reason": reason,
    }


BANK_FLOOR_NAME = ".block_start"
QUARANTINE_DIR_NAME = "quarantine"


def _make_bank_floor(child_out: Path) -> Optional[float]:
    """Writes ``<child_out>/.block_start`` and returns its own mtime, the
    only timestamp ``_bank_solutions`` is allowed to compare against.

    Taken from the FILESYSTEM's clock, by writing a file and reading the
    mtime back, never from ``time.time()`` or the injectable
    ``wall_clock_fn``: the values it is compared against are ``st_mtime``
    of the child's own artifacts, and on a filesystem that truncates
    mtime to whole seconds a wall-clock floor read half a second into
    that second excludes artifacts the child wrote AFTER launch. A
    marker written through the same filesystem is truncated the same
    way, so the comparison stays on one clock at one resolution.

    Returns None only if the marker cannot be written; the caller
    refuses the block rather than banking with no floor."""
    marker = Path(child_out) / BANK_FLOOR_NAME
    try:
        marker.write_bytes(b"")
        return marker.stat().st_mtime
    except OSError:
        return None


def _quarantine_solutions(child_out: Path, stamp: str) -> Optional[str]:
    """Moves ``<child_out>/solutions/`` aside, out of the directory
    ``_bank_solutions`` reads, and returns the destination path (or None
    if there was nothing there).

    The abort path fixes ``banked`` to ``[]`` in the receipt, but that is
    an in-memory statement about ONE block. ``<child_out>`` is reused
    (``mkdir(exist_ok=True)``, and ``loop._out_dir_for`` keys the
    directory on ``cycle_id``, so a retried cycle lands on exactly the
    same path), so an aborted block's artifacts left in ``solutions/``
    are read by the NEXT block on that ``--out`` -- which has its own
    ``watchdog_trips: 0`` and banks them. The grant's "one wrongful reset
    that banks an artifact ends the grant" (CLAIMS.md:1014-1015) is then
    unreachable: no single receipt shows both the trip and the bank.

    Moved, never deleted: the artifacts of a wrongful reset are the
    evidence a later reader needs to see, and destroying them would make
    the abort unauditable. They just may not sit where banking looks."""
    src_dir = Path(child_out) / "solutions"
    if not src_dir.is_dir():
        return None
    quarantine_root = Path(child_out) / QUARANTINE_DIR_NAME
    quarantine_root.mkdir(parents=True, exist_ok=True)
    dest = quarantine_root / f"solutions-{stamp}"
    n = 1
    while dest.exists():
        n += 1
        dest = quarantine_root / f"solutions-{stamp}-{n}"
    shutil.move(str(src_dir), str(dest))
    return str(dest)


def _bank_solutions(child_out: Path, repo: Path,
                    since: Optional[float] = None,
                    frame_skip: int = 1,
                    rom_sha256: Optional[str] = None,
                    parity_roots: Optional[list] = None) -> list:
    """Copies every file under ``<child_out>/solutions/`` that this block
    itself produced into ``<child_out>/sandbox/`` and returns the copies'
    repo-relative paths. Called only after a clean stop with
    `watchdog_trips == 0` -- never on the abort path, so `banked` is
    `[]` by construction whenever a wrongful reset was caught.

    ``since`` is the bank floor (``_make_bank_floor``): a file whose
    mtime predates this block's own launch was not produced by this
    block and is not this block's to bank. That is the second,
    independent guard on the same hole ``_quarantine_solutions`` closes
    -- an earlier aborted block on this same ``--out`` whose artifacts
    were left behind (by a crash between the abort and the quarantine,
    or by anything else that wrote into the directory) is excluded here
    on the artifact's own timestamp, without depending on that earlier
    block having run its own cleanup.

    THE PARITY GATE RUNS BEFORE ANYTHING IS COPIED. Every ``.npy`` tape
    in the eligible set must have a full-length Mesen parity receipt for
    its own sha256 (``src/utils/parity_gate.py``); without one this
    raises ``ParityReceiptError`` naming that hash and NOTHING is
    copied. Gating before the copy rather than after it matters: a
    half-filled ``sandbox/`` is itself a bank, and a later reader cannot
    tell a refused block from a crashed one. ``rom_sha256`` further pins
    WHICH cartridge the receipt must have run on -- the tape hash covers
    the action array, not the replay, so a receipt recorded against a
    different ROM must not bank a tape destined for this one. None here
    means the runner could not resolve the ROM, and the gate then marks
    the verdict DEGRADED on the returned receipt instead of passing
    silently.

    ``frame_skip`` turns a solver tape's action count into real frames.
    It is a FLOOR, not an assertion: a caller that does not know its
    profile's frame_skip passes 1 and a receipt then has to cover at
    least the action count. ``scripts/mesen_parity.py`` always records
    ``actions x frame_skip``, so a genuine receipt over-covers."""
    src_dir = Path(child_out) / "solutions"
    if not src_dir.is_dir():
        return []
    eligible = []
    for f in sorted(src_dir.iterdir()):
        if not f.is_file():
            continue
        if since is not None:
            try:
                if f.stat().st_mtime < since:
                    continue
            except OSError:
                continue
        eligible.append(f)
    # Refuses by raising, before the first copy2 below. `rom_sha256`
    # pins WHICH cartridge the receipts must have run on; None (this
    # runner could not resolve the child's ROM) degrades the verdict on
    # each returned receipt rather than skipping the check silently.
    parity_gate.gate_bank_files(eligible, frame_skip=frame_skip,
                                label="forge solution",
                                rom_sha256=rom_sha256,
                                extra_roots=parity_roots)
    dest_dir = Path(child_out) / "sandbox"
    dest_dir.mkdir(parents=True, exist_ok=True)
    banked = []
    for f in eligible:
        dest = dest_dir / f.name
        shutil.copy2(f, dest)
        try:
            rel = dest.relative_to(repo)
        except ValueError:
            rel = dest
        banked.append(str(rel).replace(os.sep, "/"))
    return banked


def _default_launch(cmd: list, log_path: Path, cwd: Path) -> int:
    """Launches `cmd` the way the engine launches every action
    (`scripts/engine_driver.py:1073-1081`): via `scripts/detach.py`, in
    its own session, so its pgid equals its pid and a later
    `os.killpg` reaches the whole group, not one pid."""
    import sys as _sys
    if str(REPO) not in _sys.path:
        _sys.path.insert(0, str(REPO))
    from scripts.detach import launch as _detach_launch
    return _detach_launch([str(c) for c in cmd], log_path, cwd=cwd)


def _hard_abort(pid: int, *, term_grace_s: float = TERM_GRACE_S,
                 kill_grace_s: float = KILL_GRACE_S,
                 sleep_fn: Callable[[float], None] = time.sleep,
                 wall_clock_fn: Callable[[], float] = time.time,
                 poll_s: float = _KILL_POLL_S) -> bool:
    """SIGTERM the child's process GROUP, then SIGKILL if it is still
    alive after `term_grace_s`. Returns True iff the child was
    confirmed dead within `term_grace_s + kill_grace_s`. `os.killpg`,
    never a bare `os.kill` -- the child launches detached in its OWN
    session (`start_new_session=True`), so `pgid == pid` and a bare
    `os.kill` would miss any descendant the child itself spawned."""
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except PermissionError:
        pass
    deadline = wall_clock_fn() + term_grace_s
    while _pid_alive(pid) and wall_clock_fn() < deadline:
        sleep_fn(poll_s)
    if not _pid_alive(pid):
        return True
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    deadline = wall_clock_fn() + kill_grace_s
    while _pid_alive(pid) and wall_clock_fn() < deadline:
        sleep_fn(poll_s)
    return not _pid_alive(pid)


def run_block(
    plan: dict,
    *,
    repo: Path = REPO,
    claims_path: Optional[Path] = None,
    grant_state_path: Optional[Path] = None,
    poll_interval: float = POLL_INTERVAL_S,
    term_grace_s: float = TERM_GRACE_S,
    kill_grace_s: float = KILL_GRACE_S,
    launch_fn: Optional[Callable[[list, Path, Path], int]] = None,
    attended_hours_fn: Optional[Callable[[], float]] = None,
    run_lock_hours_fn: Optional[Callable[[], float]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    wall_clock_fn: Callable[[], float] = time.time,
) -> dict:
    """Runs one bounded, watchdog-gated block per `plan` (the input
    shape FORGE_SPEC_2026-09-01.md Section 2f fixes: `wall_id`,
    `cycle_id`, `cmd`, `root_state_sha`, `max_secs`, `max_steps`,
    `grant_entry`, `attended_log`, `inject_wrongful_reset`) and returns
    the block receipt (the JSON shape the same section fixes),
    having first written that receipt to
    ``<--out>/block_receipt.json`` and recorded its path in the
    dict's own ``receipt_path``.

    Three plan fields beyond that list carry the grant's block ceiling
    (FORGE-GRANT addenda; the second cv_hall grant's "at most 21
    blocks"). ``grant_blocks_allowed`` is the count CLAIMS.md grants and
    is REQUIRED of any plan naming a ``grant_entry``: a plan without it
    is refused ``grant_blocks_unbounded`` before launch.
    ``grant_wall_dir`` is where that grant's cycle receipts live
    (default ``<repo>/runs/forge/<wall_id>``), and
    ``grant_blocks_in_flight`` is how many blocks the calling cycle has
    already launched under the grant whose spend is not on disk yet
    (default 0). A block that would take the running total past the
    ceiling is refused ``grant_blocks_exhausted``, again before launch.

    `repo`, `claims_path`, `grant_state_path`, `launch_fn`,
    `attended_hours_fn`, `run_lock_hours_fn`, `sleep_fn` and
    `wall_clock_fn` all default to the real repo / real clock / real
    subprocess launch; tests override them to run in milliseconds
    against synthetic fixtures without waiting on real wall-clock hours
    or spawning the real emulator.
    """
    repo = Path(repo)
    claims_path = Path(claims_path) if claims_path is not None else DEFAULT_CLAIMS_PATH
    grant_state_path = (Path(grant_state_path) if grant_state_path is not None
                        else DEFAULT_GRANT_STATE_PATH)

    wall_id = plan["wall_id"]
    cycle_id = plan["cycle_id"]
    cmd = [str(c) for c in plan["cmd"]]
    grant_entry = plan.get("grant_entry")
    root_state_sha = plan.get("root_state_sha")
    # min(): the plan's value is a REQUEST, the grant's is the ceiling.
    # A plan asking for more than the grant allows gets the grant's
    # bound, never its own -- there is no path to a wider budget than
    # what CLAIMS.md actually grants.
    max_secs = min(float(plan.get("max_secs", GRANT_MAX_SECS)), GRANT_MAX_SECS)
    max_steps = min(int(plan.get("max_steps", GRANT_MAX_STEPS)), GRANT_MAX_STEPS)
    injected = bool(plan.get("inject_wrongful_reset", False))
    attended_log = _resolve(repo, plan.get("attended_log")) or DEFAULT_ATTENDED_LOG
    block_index = _resolve(repo, plan.get("block_index")) or DEFAULT_BLOCK_INDEX
    # The grant's own block count, and where its spend is recorded. The
    # count is not defaulted: a plan that names a grant must state it
    # (see the ceiling refusals below), because a default here would be
    # this runner inventing a bound CLAIMS.md did not grant.
    grant_blocks_allowed = plan.get("grant_blocks_allowed")
    grant_wall_dir = (_resolve(repo, plan.get("grant_wall_dir"))
                      or (repo / "runs" / "forge" / str(wall_id)))
    # Blocks this cycle has already launched under the grant whose spend
    # is not on disk yet: a cycle receipt is written once, after its
    # blocks have run, so the sum over receipts cannot see the cycle
    # that is still running. `forge_cycle` passes its own running count;
    # a driver launching one block at a time leaves it 0, which is what
    # it is.
    grant_blocks_in_flight = int(plan.get("grant_blocks_in_flight", 0) or 0)

    started = _now_iso()
    receipt = {
        "wall_id": wall_id, "cycle_id": cycle_id, "grant_entry": grant_entry,
        "started": started, "ended": None, "stop": None,
        # None, not 0.0: a block nobody has declared minutes for is
        # unreviewed, and unreviewed is not zero (Clause E). A block
        # refused before launch never reaches the reading at all and
        # keeps these as written here.
        "attended_hours": None, "attended_source": None,
        "run_lock_hours": 0.0,
        "ratio_machine_per_attended": None, "ratio_ok": False,
        "ratio_reason": None,
        "watchdog_trips": 0,
        # `injected` is the plan's REQUEST and stays that. `caught` is
        # the causal verdict `positive_control_caught` derives; the
        # three fields between them are its inputs, written out so a
        # reader re-derives the verdict from the receipt alone.
        "positive_control": {
            "injected": injected,
            "injected_done": False,
            "injected_sha": None,
            "root_sha_at_trip": None,
            "caught": False,
            "banked_from_reset": 0,
        },
        "fabricated_clears_unretracted": 0, "banked": [],
        "aborted": False, "abort_reason": None,
        # What ``_hard_abort`` answered, three-valued on purpose. True:
        # the child was confirmed dead inside the two graces. False: it
        # outlived them and is still holding the emulator pool lock, so
        # the next block launches into a refusal. None: no kill was
        # attempted, because the child was already gone or the block was
        # refused before launch. Discarding this answer is what let a
        # survivor read as a clean block (charter 2.9).
        "child_confirmed_dead": None,
        # Beyond the grant's fixed field list: the SHARED root state's
        # full digest, read from the file the plan named (never the
        # sandbox copy), before launch and again after the block ends.
        # Ruling 17 judges a control on those two reading the same and
        # both equalling the grant's; a receipt that omits them cannot
        # settle that question later.
        # Where an abort's `solutions/` was moved to, so the receipt
        # names the evidence instead of leaving it to be found. None on
        # every path that did not move one.
        "quarantined_solutions": None,
        # The grant ceiling this block ran under, or the refusal it hit:
        # allowed, already spent, and how many this launch was spending.
        # None on a block whose plan named no ceiling and on the
        # positive control, which is not one of the grant's blocks.
        "grant_ceiling": None,
        "root_state_path": None,
        "root_state_sha256_before": None,
        "root_state_sha256_after": None,
        "receipt_path": None,
    }

    #: Set as soon as the block's own --out directory is known; the
    #: receipt is written there on EVERY exit path from here on,
    #: refusals included. A refusal that precedes the --out flag being
    #: read (no grant anchor, ended grant, no --out at all) has no
    #: directory of its own to write to and is returned unwritten.
    out_state: dict = {"dir": None}

    def _finish(rcpt: dict) -> dict:
        if out_state["dir"] is not None:
            write_block_receipt(rcpt, out_state["dir"])
        return rcpt

    def _refuse(reason: str) -> dict:
        receipt["ended"] = _now_iso()
        receipt["stop"] = "abort"
        receipt["aborted"] = True
        receipt["abort_reason"] = reason
        return _finish(receipt)

    # ---- grant checks, before anything launches (LG rule 9) ----------
    if not _grant_anchor_present(grant_entry, claims_path, wall_id):
        return _refuse(REFUSAL_NO_GRANT_ANCHOR)
    if _grant_ended(grant_state_path):
        return _refuse(REFUSAL_GRANT_ENDED)

    out_value = _flag_value(cmd, "--out")
    if out_value is None:
        return _refuse(REFUSAL_CMD_MISSING_OUT_FLAG)
    child_out = _resolve(repo, out_value)
    child_out.mkdir(parents=True, exist_ok=True)
    out_state["dir"] = child_out

    # ---- the grant's block ceiling, before anything launches ---------
    # CLAIMS.md fixes a block count per grant -- "at most 5 blocks" for
    # the first cv_hall grant (CLAIMS.md:999) -- and until now nothing
    # in src/ or scripts/ read it: five hand-rolled drivers each summed
    # the spend for themselves and each asserted it by hand
    # (docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/
    # driver.py:305, :672, :695-700). It held five times out of five
    # from a script copied into a receipt directory, which is a bet, not
    # a bound. `src/forge/grant.py` holds that arithmetic in one place;
    # these two refusals are what make it bind on the runner that
    # launches the block.
    #
    # Placed after the --out flag is read, unlike the two grant checks
    # above, so a refusal here leaves a block receipt on disk saying so
    # rather than only in the returned dict. Still before the bank
    # floor, the root-state copy and the launch: no child starts.
    #
    # `grant_blocks_allowed` is required, not defaulted. A plan naming a
    # grant with no block count stated is refused, because the failure
    # it prevents is a driver forgetting to pass the ceiling, and a
    # default would make that silent -- the exact shape of the defect
    # this whole check exists to close.
    if grant_blocks_allowed is None:
        return _refuse(REFUSAL_GRANT_BLOCKS_UNBOUNDED)
    # The positive control is exempt from the room check and from that
    # alone: it is not one of the grant's blocks (`blocks_under_grant`
    # in `loop.write_cycle_receipt`, CLAIMS.md addendum of 2026-09-03),
    # so it cannot take the running total over the ceiling. Keyed on the
    # plan's own `inject_wrongful_reset` rather than on a tag, for the
    # same reason the cycle's own tests are: a tag is a label a caller
    # writes, the injection is what makes this block the control.
    if not injected:
        # The runner is the writer of this directory, so "not created
        # yet" is the first cycle on this wall and reads 0 spent by
        # construction. `blocks_spent_under_grant` raises on a missing
        # directory instead, on purpose, for every caller that is NOT
        # about to write into it (a clean-clone audit must not read
        # "gitignored and absent" as "grant untouched").
        grant_wall_dir.mkdir(parents=True, exist_ok=True)
        try:
            spent = grant_mod.assert_grant_has_room(
                grant_wall_dir, grant_entry, allowed=int(grant_blocks_allowed),
                spending=grant_blocks_in_flight + 1)
        except grant_mod.GrantExhausted as exc:
            receipt["grant_ceiling"] = {
                "grant_entry": exc.grant_entry, "allowed": exc.allowed,
                "spent": exc.spent, "spending": exc.spending,
                "wall_dir": str(grant_wall_dir), "refused": True,
            }
            return _refuse(REFUSAL_GRANT_BLOCKS_EXHAUSTED)
        receipt["grant_ceiling"] = {
            "grant_entry": grant_entry, "allowed": int(grant_blocks_allowed),
            "spent": spent, "spending": grant_blocks_in_flight + 1,
            "wall_dir": str(grant_wall_dir), "refused": False,
        }

    # Before launch, so every artifact the child writes is strictly
    # after it. A directory that cannot take this marker cannot be
    # banked from safely, and refusing says so instead of falling back
    # to banking whatever it finds.
    bank_floor = _make_bank_floor(child_out)
    if bank_floor is None:
        return _refuse(REFUSAL_BANK_FLOOR_UNWRITABLE)

    root_state_path = _resolve(repo, _flag_value(cmd, "--root-state"))
    # Kept pointing at the file the PLAN named, across the sandbox
    # rewrite below that moves `root_state_path` to this block's own
    # copy: the before/after digests the receipt records are about the
    # shared file, which nothing this runner does may change.
    shared_root_path = root_state_path
    receipt["root_state_path"] = (str(shared_root_path)
                                  if shared_root_path is not None else None)

    # Row 0b correction: the child is never pointed at the file the plan
    # names directly. For a real block that file is a shared archive
    # under runs/ (e.g. the cv_hall wall's entrance state) -- other
    # blocks, other walls, and the grant itself all read it. Copy it
    # once, before launch, into this block's own sandbox; rewrite the
    # child's own command to read the copy; every later reference to
    # `root_state_path` below -- the mid-poll re-read and the injection
    # in `_corrupt_root_state` -- then acts on that copy alone. The path
    # the plan named is opened here only for reading, exactly once. The
    # plan's own `root_state_sha` (the grant's recorded value) is still
    # enforced here, against the bytes just read from the file the plan
    # named, before the copy is trusted for anything: a shared root that
    # has drifted from the grant's sha must refuse before launch, not
    # go unnoticed because the runner started comparing against its own
    # copy instead.
    if root_state_path is not None:
        try:
            _original_root_bytes = Path(root_state_path).read_bytes()
        except OSError as exc:
            return _refuse(REFUSAL_ROOT_STATE_UNREADABLE_PREFIX + str(exc))
        receipt["root_state_sha256_before"] = hashlib.sha256(
            _original_root_bytes).hexdigest()
        _computed_root_sha = receipt["root_state_sha256_before"][:16]
        if root_state_sha is not None and root_state_sha != _computed_root_sha:
            return _refuse(REFUSAL_ROOT_STATE_SHA_MISMATCH)
        sandbox_dir = child_out / "sandbox"
        sandbox_dir.mkdir(parents=True, exist_ok=True)
        root_state_copy = sandbox_dir / f"root_state{Path(root_state_path).suffix}"
        root_state_copy.write_bytes(_original_root_bytes)
        cmd = _set_flag_value(cmd, "--root-state", str(root_state_copy))
        root_state_path = root_state_copy
        # Already checked equal to the plan's value above (or the plan
        # supplied none, in which case there was nothing to enforce).
        # Reassigned here only so the mid-poll re-read below always
        # compares the copy against its own known-good starting sha.
        root_state_sha = _computed_root_sha

    launch_fn = launch_fn or _default_launch
    t_start = wall_clock_fn()
    try:
        child_pid = launch_fn(cmd, child_out / "block.log", repo)
    except OSError as exc:
        return _refuse(REFUSAL_LAUNCH_FAILED_PREFIX + str(exc))

    progress_path = child_out / "progress.jsonl"
    lock_path = child_out / ".run.lock"

    prev_row: Optional[dict] = None
    # The runner WROTE the sandbox copy itself, above, so from launch
    # onward a root state that will not read is a loss, never an
    # absence. No latch needed: this is true at the first poll.
    root_state_seen = root_state_path is not None
    stop: Optional[str] = None
    tripped = {"reason": None}
    injected_done = False
    injected_sha: Optional[str] = None
    root_sha_at_trip: Optional[str] = None

    while True:
        cur_row = _tail_row(progress_path)
        holder = run_lock.read_lock(lock_path)
        holder_pid = holder.pid if holder is not None else None
        # Present but unparseable: a live child never truncates or
        # rewrites its own lock, so this is a trip. Missing entirely is
        # NOT, deliberately: a child unlinks its own lock as it exits
        # (atexit), and no ordering of these two reads can tell that
        # apart from a reset without racing the child's own teardown.
        lock_unreadable = holder is None and lock_path.exists()
        # Re-read every poll, never cached from before launch: a
        # wrongful reset that swaps the root file mid-block (including
        # the one this loop injects below) must be reachable, not only
        # a plan whose sha was wrong from the start.
        current_root_sha = _sha_of_file(root_state_path) if root_state_path else None

        check = wrongful_reset(
            prev_row, cur_row,
            root_state_sha=root_state_sha, current_root_sha=current_root_sha,
            lock_holder_pid=holder_pid, child_pid=child_pid,
            root_state_seen=root_state_seen, lock_unreadable=lock_unreadable,
        )
        if check["reason"] is not None:
            tripped = check
            # The fingerprint THIS poll read, kept at the trip:
            # `positive_control_caught` compares it against what the
            # injection wrote, so the receipt can tell this runner's
            # own injection apart from any other mid-block change to
            # the same file.
            root_sha_at_trip = current_root_sha
            receipt["watchdog_trips"] = 1
            stop = "abort"
            break

        if cur_row is not None:
            prev_row = cur_row
            steps = cur_row.get("steps")
            if isinstance(steps, (int, float)) and steps >= max_steps:
                stop = "budget"
                break

        if (wall_clock_fn() - t_start) >= max_secs:
            stop = "budget"
            break

        if not _pid_alive(child_pid):
            stop = "complete"
            break

        # Positive-control injection: only after a real progress row
        # has been observed (proof the child is genuinely up and
        # progress.jsonl has actually been parsed, not an instant
        # pre-launch trip), and only once. Requires the plan to name a
        # root state (`root_state_path`) and a `root_state_sha` to
        # compare against -- the only condition of the four this
        # runner can manufacture against an arbitrary child without
        # needing that child's cooperation.
        if (injected and not injected_done and root_state_path is not None
                and root_state_sha is not None and prev_row is not None):
            injected_done = _corrupt_root_state(root_state_path)
            if injected_done:
                # Read back immediately after the write: this is the
                # value the next poll has to see for the trip to be
                # attributable to this injection and to nothing else.
                injected_sha = _sha_of_file(root_state_path)

        sleep_fn(poll_interval)

    # None until a kill is actually attempted; then whatever
    # `_hard_abort` answered. Not a bool default: "no kill was needed"
    # and "the kill failed" are different facts about the box, and a
    # receipt that reported both as False would send a reader looking
    # for a survivor that never existed.
    child_confirmed_dead: Optional[bool] = None

    if stop == "abort":
        child_confirmed_dead = _hard_abort(
            child_pid, term_grace_s=term_grace_s,
            kill_grace_s=kill_grace_s, sleep_fn=sleep_fn,
            wall_clock_fn=wall_clock_fn)
        # The lock was the child's and this watcher does not hold it, so
        # release() leaves it alone while that PID still reads live. The
        # next acquirer reclaims it once the holder is dead.
        if not run_lock.release(lock_path):
            print(f"[forge] {wall_id}/{cycle_id}: {lock_path} was left "
                  "in place on abort (it names a live PID that is not "
                  "this watcher); the next acquirer will reclaim it if "
                  "the holder is dead.", file=sys.stderr)
        receipt["aborted"] = True
        receipt["banked"] = []
        receipt["abort_reason"] = tripped["reason"]
        # `banked: []` above is in-memory only. Move the artifacts
        # themselves out of the directory the NEXT block on this same
        # `--out` banks from, or that block reports them as its own with
        # `watchdog_trips: 0` and the grant never ends.
        receipt["quarantined_solutions"] = _quarantine_solutions(
            child_out, started.replace(":", ""))
        # Defensive backstop (module docstring on _mark_grant_ended):
        # an aborted block banks nothing above, so this branch should
        # be unreachable in correct operation.
        if receipt["watchdog_trips"] > 0 and receipt["banked"]:
            _mark_grant_ended(grant_state_path, wall_id, cycle_id,
                             reason="banked_artifact_from_wrongful_reset")
    else:
        if _pid_alive(child_pid):
            child_confirmed_dead = _hard_abort(
                child_pid, term_grace_s=term_grace_s,
                kill_grace_s=kill_grace_s, sleep_fn=sleep_fn,
                wall_clock_fn=wall_clock_fn)
        # A parity refusal is a RESULT of the block, not a crash of it:
        # recorded in this block's own receipt, with the tape sha in the
        # message, so a reader can tell "refused for want of a
        # full-length Mesen receipt" from "died before banking". The ROM
        # sha is threaded from the child's own config (--rom flag, else
        # the --profile file's rom: key) so the gate can cross-check the
        # receipt's rom_sha256; recorded here either way, because a
        # receipt banked WITHOUT a known ROM (None -> the gate's
        # DEGRADED verdict) must stay distinguishable from a verified
        # one.
        rom_sha = _bank_rom_sha256(cmd, repo)
        receipt["parity_rom_sha256"] = rom_sha
        try:
            receipt["banked"] = _bank_solutions(child_out, repo,
                                                since=bank_floor,
                                                rom_sha256=rom_sha)
        except parity_gate.ParityReceiptError as exc:
            receipt["banked"] = []
            receipt["bank_refused"] = str(exc)

    # The hard abort's own answer, recorded on every path that attempted
    # one. A child that outlived both graces keeps the emulator pool
    # lock, so the next block's solver exits on that lock about two
    # seconds after launch and reads `complete` -- an empty block that
    # spends the grant. The failure belongs to THIS block, so this block
    # aborts: `aborted: true` is what the cycle voids on
    # (`src/forge/loop.py:1203`, `:1242`, `:1355`) and what a driver's
    # consecutive-VOID breaker counts. `abort_reason` is only filled in
    # where the block has none of its own; the trip path keeps the
    # tripped condition's name, which `forge_cycle` re-derives the
    # positive control's verdict from (`src/forge/loop.py:665`).
    receipt["child_confirmed_dead"] = child_confirmed_dead
    if child_confirmed_dead is False:
        receipt["aborted"] = True
        if receipt["abort_reason"] is None:
            receipt["abort_reason"] = ABORT_REASON_INCOMPLETE

    # The positive control is settled once, on every exit path, from
    # what the block DID -- never inside the abort branch, where the
    # only thing in scope was `injected`, the plan's own request.
    # `banked_from_reset` still counts artifacts banked as part of a
    # reset, so it reads the abort path's `banked` (fixed to `[]`
    # above) and is 0 everywhere else by definition.
    receipt["positive_control"]["injected_done"] = injected_done
    receipt["positive_control"]["injected_sha"] = injected_sha
    receipt["positive_control"]["root_sha_at_trip"] = root_sha_at_trip
    receipt["positive_control"]["caught"] = positive_control_caught(
        injected_done=injected_done,
        trip_reason=tripped["reason"],
        injected_sha=injected_sha,
        root_sha_at_trip=root_sha_at_trip,
    )
    receipt["positive_control"]["banked_from_reset"] = (
        len(receipt["banked"]) if stop == "abort" else 0)

    receipt["ended"] = _now_iso()
    receipt["stop"] = stop

    # Hours are rounded ONCE, into the receipt, and the ratio is taken
    # from the unrounded values: rounding both sides first and dividing
    # afterwards makes a receipt whose own two numbers do not divide to
    # the ratio printed beside them.
    rl_hours = (run_lock_hours_fn() if run_lock_hours_fn is not None
               else (wall_clock_fn() - t_start) / 3600.0)
    # This block's own hours and grant reach the reader directly: its
    # index row is not on disk yet (it goes down after the receipt, see
    # the end of this function), and a row for the block being written
    # is the one thing the index cannot be asked for.
    if attended_hours_fn is not None:
        at_hours, at_source, at_reason = (
            attended_hours_fn(), ATTENDED_SOURCE_OVERRIDE, None)
    else:
        at_hours, at_source, at_reason = resolve_attended_hours(
            attended_log, block=str(cycle_id), block_index=block_index,
            machine_hours={str(cycle_id): rl_hours},
            grant_entry=grant_entry)
    receipt["run_lock_hours"] = round(rl_hours, 4)
    receipt["attended_hours"] = (None if at_hours is None
                                 else round(at_hours, 4))
    # Which reading the denominator came from: the declaration covering
    # this block, both kinds of declaration at once, a caller-supplied
    # override, or nothing at all, which reads "unreviewed" and carries
    # its reason beside it. A ratio whose denominator cannot be sourced
    # is not a leverage reading, it is a number.
    receipt["attended_source"] = at_source
    receipt["ratio_reason"] = at_reason
    if at_hours is not None and at_hours > 0:
        ratio = rl_hours / at_hours
        receipt["ratio_machine_per_attended"] = round(ratio, 4)
        receipt["ratio_ok"] = ratio >= RATIO_FLOOR
    else:
        receipt["ratio_machine_per_attended"] = None
        receipt["ratio_ok"] = False
        if at_hours is not None and at_reason is None:
            receipt["ratio_reason"] = RATIO_REASON_ZERO_MINUTES

    # Re-read from the shared file, not from the sandbox copy the poll
    # loop watched: this is the reading that shows the file other blocks
    # and the grant itself depend on came through untouched.
    receipt["root_state_sha256_after"] = _full_sha_of_file(shared_root_path)

    # Receipt first, index row second, and neither write is caught
    # (BL-63). The index row used to go down before the receipt inside
    # `try/except OSError: pass`; a receipt write that then failed
    # halted the night with the slot spent, an index row on disk and
    # nothing behind it, and an index write that failed left no trace
    # at all. In this order a block that fails at the receipt leaves no
    # index row, so an index row always has a receipt behind it, and a
    # block that fails at the index has its receipt on disk and raises,
    # so the driver halts on a block a person can still read. The row
    # carries `grant_entry`, which by here is the anchor
    # `_grant_anchor_present` found in CLAIMS.md: a block with no anchor
    # was refused long before this line, so no index row this function
    # writes can be unscoped.
    _finish(receipt)
    append_block_index(
        block_index, block=str(cycle_id), run_lock_hours=rl_hours,
        grant_entry=grant_entry, receipt_path=receipt["receipt_path"])
    return receipt
