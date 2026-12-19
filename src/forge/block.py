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
addendum of 2026-09-04, Clause D). ``append_attended`` takes a declared
row ``{author, minutes, source, block, written_at}`` and refuses an
interval: hand it ``start``/``end`` and it raises ``AttendedSourceError``
rather than turning two clock stamps into attended hours.
``_attended_hours`` reads declared minutes and nothing else, so a
wall-clock row written past the API by any other writer contributes
zero. A block with no declaration naming it falls back to the grant's
standing declaration of what one block costs a person
(``GRANT_DECLARED_REVIEW_MINUTES_PER_BLOCK``), writes that row itself,
and says so in the receipt's ``attended_source``. This is what block 1
of the cv_hall grant got wrong: its driver logged the block's own
duration as attended time, so the ratio divided machine hours by
machine hours and read 1.14 against a floor of 6.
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
from typing import Callable, Optional

from src.utils import parity_gate, run_lock

REPO = Path(__file__).resolve().parent.parent.parent

DEFAULT_CLAIMS_PATH = REPO / "CLAIMS.md"
DEFAULT_GRANT_STATE_PATH = REPO / "runs" / "forge" / "grant_state.json"
DEFAULT_ATTENDED_LOG = REPO / "runs" / "forge" / "attended.jsonl"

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

#: The row shape ``append_attended`` writes and ``_attended_hours``
#: reads (spec addendum of 2026-09-04, Clause D). Minutes are carried as
#: a number, never as two timestamps to be subtracted, because a
#: subtraction is exactly how a block's own wall clock got into the
#: attended column of block 1 under FORGE-GRANT-cv_hall-2026-09-01.
ATTENDED_ROW_FIELDS = ("author", "minutes", "source", "block", "written_at")

#: The grant's standing declaration of what one block costs a person:
#: five minutes, the launch preflight plus the receipt read after it.
#: Fixed by the CLAIMS.md addendum of 2026-09-04 under
#: FORGE-GRANT-cv_hall-2026-09-01. A block that finds no declared row
#: naming it uses this rather than dividing by nothing, and the receipt
#: records ``attended_source: "grant_default"`` so the fallback is never
#: mistaken for a reading somebody took.
GRANT_DECLARED_REVIEW_MINUTES_PER_BLOCK = 5.0

#: ``attended_source`` values that are not one of ``ATTENDED_SOURCES``:
#: the grant's standing declaration stood in for a missing row, both
#: kinds of declared row contributed, or a caller supplied the hours
#: directly through ``attended_hours_fn`` (the test seam).
ATTENDED_SOURCE_GRANT_DEFAULT = "grant_default"
ATTENDED_SOURCE_MIXED = "mixed"
ATTENDED_SOURCE_OVERRIDE = "attended_hours_fn"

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
    "ratio_ok", "watchdog_trips", "positive_control",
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


def write_block_receipt(receipt: dict, out_dir: Path) -> Path:
    """Write ``receipt`` to ``<out_dir>/block_receipt.json`` and return
    the path, after checking it carries every field the grant fixes.

    Refuses (``ReceiptFieldError``) rather than writing a receipt that
    is missing one: a receipt is the only thing a later reader has, so
    one that silently omits ``attended_hours`` or ``watchdog_trips``
    would be indistinguishable from a block that recorded them as
    absent. ``receipt["receipt_path"]`` is set to the path before the
    write, so the file names itself and the returned dict carries the
    same string.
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
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return path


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


def append_attended(attended_log: Path, *, author: Optional[str] = None,
                     minutes: Optional[float] = None,
                     source: Optional[str] = None,
                     block: Optional[str] = None,
                     written_at: Optional[str] = None,
                     now_fn: Optional[Callable[[], str]] = None,
                     start: Optional[str] = None,
                     end: Optional[str] = None,
                     who: Optional[str] = None,
                     checked: Optional[str] = None) -> Path:
    """Append one declared attended row to ``attended_log`` and return
    its path.

    Attended time is HUMAN minutes (Matthew's ruling of 2026-09-04,
    spec Clause D). The row is ``{author, minutes, source, block,
    written_at}``: ``author`` is the person the minutes belong to,
    ``minutes`` is their own number, ``source`` is ``"declared"`` or
    ``"measured"``, ``block`` names the block those minutes were spent
    on, and ``written_at`` stamps when the row was written -- a stamp
    for the audit trail, never an input to the arithmetic.

    ``start``, ``end``, ``who`` and ``checked`` are the superseded
    interval shape and are accepted only so that a caller still using
    it gets ``AttendedSourceError`` naming the rule, instead of a
    ``TypeError`` naming a keyword. That refusal is the guard: block 1's
    driver passed ``start=<the block's own t0>`` and let ``end`` default
    to the clock, so the attended column became the block's duration and
    the ratio divided machine hours by machine hours.
    ``tests/test_forge_block.py::test_attended_row_refuses_an_interval_from_the_block_clock``
    fails by name when this refusal is removed.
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
    if not isinstance(author, str) or not author.strip():
        raise AttendedSourceError(
            f"attended row needs a non-empty author, got {author!r}")
    if not isinstance(block, str) or not block.strip():
        raise AttendedSourceError(
            f"attended row needs a non-empty block, got {block!r}")
    if source not in ATTENDED_SOURCES:
        raise AttendedSourceError(
            f"attended row source must be one of {ATTENDED_SOURCES}, "
            f"got {source!r}")
    if isinstance(minutes, bool) or not isinstance(minutes, (int, float)):
        raise AttendedSourceError(
            f"attended row needs numeric minutes, got {minutes!r}")
    if minutes < 0:
        raise AttendedSourceError(
            f"attended minutes cannot be negative, got {minutes!r}")

    now_fn = now_fn or (
        lambda: time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()))
    path = Path(attended_log)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"author": author, "minutes": float(minutes), "source": source,
           "block": block, "written_at": written_at or now_fn()}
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
    """Every well-formed DECLARED row in ``attended_log``, in file
    order. A row counts only when it carries a non-empty ``author``, a
    non-negative numeric ``minutes``, a ``source`` in
    ``ATTENDED_SOURCES`` and a non-empty ``block``.

    Everything else is ignored, and the row shape that matters most
    here is the superseded ``{"start": iso, "end": iso}`` interval: it
    has no ``minutes``, so a wall-clock row written past
    ``append_attended`` by any other writer contributes zero hours
    rather than the duration between its two stamps. That is the second
    half of the Clause D guard, and it is what makes the rule hold for
    a file this module did not write.
    ``tests/test_forge_block.py::test_attended_hours_ignore_a_wall_clock_row_written_past_the_api``
    fails by name when this filter is loosened.

    A missing file or an unparseable line contributes nothing and never
    raises: an attended-log read is telemetry for the ratio, not a gate
    input that can refuse a block (see ``run_block``'s ratio handling).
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
        block = row.get("block")
        if not isinstance(author, str) or not author.strip():
            continue
        if not isinstance(block, str) or not block.strip():
            continue
        rows.append(row)
    return rows


def _attended_hours(attended_log: Path) -> float:
    """Hours of DECLARED attended time in ``attended_log``: the sum of
    every valid row's ``minutes``, divided by 60.

    Summed over the whole log rather than filtered to one block, which
    is the reading ``write_cycle_receipt`` and ``loop.leverage`` already
    assume: every block in a cycle reads the same file and the cycle
    takes the maximum across blocks, so the maximum is this log's
    latest total and one operator's minutes are never multiplied by the
    block count. Returned unrounded; ``run_block`` rounds once, in the
    receipt, so the reported ratio does not inherit two roundings.
    """
    return sum(float(row["minutes"]) for row in _attended_rows(attended_log)) / 60.0


def resolve_attended_hours(attended_log: Path, *, block: str,
                            author: str = "grant-default",
                            default_minutes: float =
                            GRANT_DECLARED_REVIEW_MINUTES_PER_BLOCK,
                            now_fn: Optional[Callable[[], str]] = None,
                            ) -> tuple:
    """Attended hours for a block, and the source string the receipt
    records: ``(hours, source)``.

    If no declared row in ``attended_log`` names ``block``, the grant's
    standing declaration of what one block costs a person is written as
    a row for this block and the source reads
    ``"grant_default"``. Writing the row rather than adding the minutes
    to one block's arithmetic is what keeps a multi-block cycle honest:
    each block leaves its own five minutes in the shared log, so the
    cycle's maximum-across-blocks reading grows with the block count
    instead of standing still while the machine hours pile up.

    When rows for ``block`` do exist the source is theirs:
    ``"declared"``, ``"measured"``, or ``"mixed"`` when both kinds
    contributed. Either way the hours returned are the whole log's, per
    ``_attended_hours``.
    """
    rows = _attended_rows(attended_log)
    mine = [r for r in rows if r.get("block") == block]
    if not mine:
        # An unwritable log must not cost the block its receipt. The
        # fallback hours are reported either way; only the durable row
        # is lost, and the receipt still says the number came from the
        # grant default rather than from anybody's reading.
        try:
            append_attended(attended_log, author=author,
                            minutes=float(default_minutes), source="declared",
                            block=block, now_fn=now_fn)
            return _attended_hours(attended_log), ATTENDED_SOURCE_GRANT_DEFAULT
        except OSError:
            hours = _attended_hours(attended_log) + float(default_minutes) / 60.0
            return hours, ATTENDED_SOURCE_GRANT_DEFAULT
    sources = {r["source"] for r in mine}
    source = sources.pop() if len(sources) == 1 else ATTENDED_SOURCE_MIXED
    return _attended_hours(attended_log), source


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

    started = _now_iso()
    receipt = {
        "wall_id": wall_id, "cycle_id": cycle_id, "grant_entry": grant_entry,
        "started": started, "ended": None, "stop": None,
        "attended_hours": 0.0, "attended_source": None,
        "run_lock_hours": 0.0,
        "ratio_machine_per_attended": None, "ratio_ok": False,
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
        return _refuse("no_grant_anchor")
    if _grant_ended(grant_state_path):
        return _refuse("grant_ended")

    out_value = _flag_value(cmd, "--out")
    if out_value is None:
        return _refuse("cmd_missing_out_flag")
    child_out = _resolve(repo, out_value)
    child_out.mkdir(parents=True, exist_ok=True)
    out_state["dir"] = child_out

    # Before launch, so every artifact the child writes is strictly
    # after it. A directory that cannot take this marker cannot be
    # banked from safely, and refusing says so instead of falling back
    # to banking whatever it finds.
    bank_floor = _make_bank_floor(child_out)
    if bank_floor is None:
        return _refuse("bank_floor_unwritable")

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
            return _refuse(f"root_state_unreadable:{exc}")
        receipt["root_state_sha256_before"] = hashlib.sha256(
            _original_root_bytes).hexdigest()
        _computed_root_sha = receipt["root_state_sha256_before"][:16]
        if root_state_sha is not None and root_state_sha != _computed_root_sha:
            return _refuse("root_state_sha_mismatch")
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
        return _refuse(f"launch_failed:{exc}")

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

    if stop == "abort":
        _hard_abort(child_pid, term_grace_s=term_grace_s,
                   kill_grace_s=kill_grace_s, sleep_fn=sleep_fn,
                   wall_clock_fn=wall_clock_fn)
        # Ownership-checked release (src/utils/run_lock.py): this lock
        # was the CHILD's, and this watcher is a non-holder, so if the
        # child's PID still reads live in the lock the release no-ops
        # rather than deleting a live holder's lock. Left in place, the
        # next acquirer on this --out either sees that holder or
        # stale-reclaims a dead one — the same self-healing path an
        # OOM-killed child already relies on.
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
            _hard_abort(child_pid, term_grace_s=term_grace_s,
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
    if attended_hours_fn is not None:
        at_hours, at_source = attended_hours_fn(), ATTENDED_SOURCE_OVERRIDE
    else:
        at_hours, at_source = resolve_attended_hours(
            attended_log, block=str(cycle_id))
    receipt["run_lock_hours"] = round(rl_hours, 4)
    receipt["attended_hours"] = round(at_hours, 4)
    # Which reading the denominator came from: an operator's declared or
    # measured row, both kinds at once, the grant's standing declaration
    # standing in for a missing row, or a caller-supplied override. A
    # ratio whose denominator cannot be sourced is not a leverage
    # reading, it is a number.
    receipt["attended_source"] = at_source
    if at_hours > 0:
        ratio = rl_hours / at_hours
        receipt["ratio_machine_per_attended"] = round(ratio, 4)
        receipt["ratio_ok"] = ratio >= RATIO_FLOOR
    else:
        receipt["ratio_machine_per_attended"] = None
        receipt["ratio_ok"] = False

    # Re-read from the shared file, not from the sandbox copy the poll
    # loop watched: this is the reading that shows the file other blocks
    # and the grant itself depend on came through untouched.
    receipt["root_state_sha256_after"] = _full_sha_of_file(shared_root_path)

    return _finish(receipt)
