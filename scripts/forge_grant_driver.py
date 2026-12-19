"""The unattended driver for FORGE-GRANT-cv_hall-2026-09-08.

One process, no person in the loop, no model call anywhere: it launches
the grant's blocks one after another until the ceiling is reached, the
stop file appears, or something it refuses to run through happens.

Why this file exists. Every block of the first cv_hall grant was
launched by a person running a driver copied into that block's own
receipt directory (``docs/receipts/forge/cv_hall/
block5_ortho_20260907T181926/driver.py``, argv ``<cycle_id>
<block_max_secs>``, one block per invocation). Nothing in the tree
launches the next block after the last one finished:
``grep -rn "run_block\\|forge_cycle" scripts/ src/ --include="*.py"``
returns hits only inside the two defining modules, and
``scripts/engine_driver.py`` runs Forge code only in ``stall_check``,
which journals a verdict and launches nothing. This is that loop.

Six design facts it has to respect, each with the receipt that fixed it.

1. The granted block goes through ``src/forge/block.py::run_block``
   directly, never through ``forge_cycle``. ``forge_cycle``'s smallest
   full cycle is a null block, a matched control and a pilot, which is
   three of the grant's blocks, and a reference-arm block driven through
   it reads VOID at stage 1 because ``_default_reading_fn`` computes
   ``n_obs`` from an activity counter the reference arm does not have
   (``src/forge/loop.py:510-555``). All five blocks of the first grant
   were launched the same way.

2. ``forge_cycle`` IS used for the positive control, with
   ``stop_after_positive_control=True``, so the watchdog is shown firing
   under a live child before each granted block starts. The control is
   not one of the grant's blocks (``blocks_under_grant`` in
   ``loop.write_cycle_receipt``, CLAIMS.md addendum of 2026-09-03).
   Its verdict is re-derived here from the receipt's own four fields
   through ``block.positive_control_caught`` rather than read off the
   ``caught`` field, because the one field a broken runner would get
   wrong is exactly the field a trusting caller would be reading.

3. ONE proposal per arm, designed and frozen once at grant start and
   reused for every block of that arm. The refuter's redundancy check
   would otherwise repair ``ortho``'s pin knob by 1.25x on the first
   ortho block: ``bundle._arms_tried`` reads the five committed
   ``pilot_<n>_plan.json`` files, ``proposal._redundancy_violation``
   rejects a proposal within 1e-6 of one of them, and
   ``repair_proposal`` answers by multiplying the first ``*-pin-secs``
   knob by 1.25. All five spent blocks carry pin 500.0 and the distance
   between any two is exactly 0.0. Seven replicates of one
   configuration per arm is the grant's premise, so the redundancy
   check is waived by the grant and the waiver is recorded in the run
   record and in every block summary.

4. The box has to be quiet before a launch, because the grant's
   statistic is a throughput count. Cargo builds and pytest on the box
   during a registered cell cost 62,824 steps, 1.14 percent of an hour,
   at load peaks of 12.37 and 13.43 against 8 to 9 for the solver alone
   (MISTAKES.md:45, 2026-09-08). The design's detectable gap is 8.19
   percent of S. Nothing in the tree enforces this: ``run_block``
   checks the grant anchor, the grant state, the ``--out`` flag and the
   root sha and nothing about the machine, and the solver's pool lock
   only refuses a second solver.

5. A control that never catches must not spin. ``forge_cycle`` returns
   VOID in about three seconds when the injection never fired, and a
   naive loop would write one cycle directory every three seconds until
   somebody noticed: 132,000 directories, 4.0 GB, and 132,000 rows in
   ``runs/forge/blocks.jsonl``. Hence the breaker and the backoff.

6. It never runs ``git``. ``runs/forge/blocks.jsonl`` and
   ``runs/forge/attended.jsonl`` are tracked, and ``run_block`` appends
   to the first at the end of every block, so the tree is dirty from
   block 1 onward. A driver carrying the first grant's clean-tree
   assert would stop after one block. The commit for a ledger entry is
   read out of ``.git/HEAD`` as a file, which is a read and cannot
   write.

What it does NOT do. It does not survive a reboot and does not restart
itself: a block killed mid-run leaves no receipt and no index row
(``run_block`` writes both at the end), so it is not a block under the
grant, and an automatic relaunch would silently spend one more than the
grant allows. It writes no attended declaration: Clause E puts that in
a person's hands after the sitting that reviewed the blocks, so every
cycle here reads VOID at ``leverage_ratio_unmeasured``, correctly, and
the reading that matters is taken afterwards from the log and the index.
It computes no ranking: the per-block S it records is what the report
piece pools.

argv:
    scripts/forge_grant_driver.py [--grant ANCHOR] [--stop-file PATH]
                                  [--out DIR] [--max-blocks N] [--dry-run]

Run from the repo root.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.forge import block as block_mod  # noqa: E402
from src.forge import grant as grant_mod  # noqa: E402
from src.forge import loop as loop_mod  # noqa: E402
from src.forge import proposal as proposal_mod  # noqa: E402
from src.forge import registry as registry_mod  # noqa: E402
from src.forge.bundle import build_bundle  # noqa: E402
from src.forge.ledger import VocabularyViolation, render_entry  # noqa: E402
from src.forge.stall import campaign_verdict, load_wall_manifest  # noqa: E402
from src.utils import box_lock  # noqa: E402
from src.utils import proc_shape  # noqa: E402
from src.utils.disk_floor import DISK_FLOOR_GB, disk_floor_breach  # noqa: E402

# --------------------------------------------------------------------
# The grant, from its CLAIMS.md entry
# --------------------------------------------------------------------

#: The anchor every plan carries and every cycle receipt is counted
#: under (``grant.blocks_spent_under_grant`` matches on this string).
GRANT = "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08"

WALL = "cv_hall"

#: The wall class the arm pool is read for. cv_hall's bundle classifies
#: KEY_BLIND confirmed_by_receipt (``docs/proposals/
#: gate_opener_arm_2026-08-11.md:139-215``), and ``grant_pool`` filters
#: on it.
WALL_CLASS = "KEY_BLIND"

#: The shared root every block starts from, and the digest the grant
#: recorded for it. ``run_block`` compares the first 16 hex characters
#: against the bytes it reads before launch and refuses on a mismatch.
ROOT_REL = "runs/cv_chain_hw2/entrances/entrance_after_2.state"
ROOT_SHA = "00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11"

#: The solver invocation the five spent blocks used, verbatim
#: (``runs/forge/cv_hall/block5_ortho_20260907T181926/
#: pilot_0_plan.json``). Changing any of it makes this grant's blocks
#: something other than replicates of those.
HW_FLAGS = "reset_alignment,mmio_read_timing,dmc_stall_timing,nmi_poll_timing"
PROFILE = "configs/castlevania.yaml"
CHILD_MINUTES = "20"
WORKERS = "4"
SEED = "0"

#: Block length as planned. ``block.GRANT_MAX_SECS`` (1200) is the
#: ceiling the runner clamps to; 1000 is what the grant registered and
#: what all five spent blocks ran.
BLOCK_SECS = 1000.0
BLOCK_STEPS = 2_000_000

#: The grant's block count, by pool size. k = 3 is the signed pool
#: (baseline, ortho, gate_opener) at seven blocks an arm; k = 2 is the
#: fallback the entry pre-registers for a gate_opener that reads inert,
#: at ten blocks an arm. The pool itself is read from
#: ``registry.grant_pool`` at run time and never assumed here: today
#: gate_opener is still K0-HALTED, so the pool reads k = 2.
GRANT_BLOCKS_BY_K = {3: 21, 2: 20}
BLOCKS_PER_ARM_BY_K = {3: 7, 2: 10}

#: The pool size that is the entry's fallback rather than its signed
#: pool. The entry says the fallback "is landed as a dated addendum to
#: this entry before block 1 rather than run at a pool the entry does
#: not describe". Grant 2 ran all twenty blocks at k = 2 with that
#: addendum written at closeout, seven hours after block 1
#: (MISTAKES.md, 2026-09-09): the k = 3 branch had a lift phase in the
#: night script and the k = 2 branch had no step at all. The step is
#: here now: ``resolve_pool`` reads the addendum off the grant's own
#: CLAIMS.md section before block 1 and refuses the launch without it.
FALLBACK_K = 2

#: The paragraph the addendum-writer lands in the grant's CLAIMS.md
#: section, on its own line under the ``#### <grant>`` heading, before
#: block 1. Its bold lead names the date, ``k = 2`` and the word
#: fallback, the way the 2026-09-08 waiver addendum names its subject
#: in its lead. Only the lead is read, never the body: the waiver
#: addendum's body already says "its k = 2 fallback" in passing, and a
#: body match would have read that as the record the closeout says
#: never landed.
ADDENDUM_LEAD = re.compile(
    r"^ {0,3}\*\*Addendum, (?P<date>\d{4}-\d{2}-\d{2}), "
    r"(?P<lead>[^*\n]+)\*\*", re.MULTILINE)

#: The designed ``--ortho-pin-secs`` all five spent blocks ran, from
#: their own committed plans. The redundancy waiver below says these
#: blocks are replicates of those, so a designer that stops producing
#: this value has broken the premise the waiver rests on, and the run
#: halts with a receipt before block 1 rather than running a different
#: configuration under a waiver written for this one.
GRANT1_ORTHO_PIN_SECS = 500.0

#: Recorded in the run record and in every block summary. The refuter
#: still runs; it is run with an empty ``arms_tried``, so purity,
#: vacuity and budget bind exactly as before and only the redundancy
#: check is waived.
REDUNDANCY_WAIVER = (
    "replicate design, redundancy waived by "
    "FORGE-GRANT-cv_hall-2026-09-08")

#: The two tracked files a block writes. The driver does not check the
#: tree and does not run git; these are named here so the run record
#: says which paths the run dirties by design.
TRACKED_LEDGERS_DIRTIED = (
    "runs/forge/blocks.jsonl", "runs/forge/attended.jsonl")

# --------------------------------------------------------------------
# The gates
# --------------------------------------------------------------------

#: One-minute load average a launch requires. The solver alone runs at
#: 8 to 9, so this is a floor on the box BEFORE our own child is added,
#: not a bound on the block. ``scripts/engine_driver.py`` uses 3.0 for
#: its own hazard benchmark; this number is the grant's.
QUIET_LOAD_MAX = 4.0

#: Process KINDS that refuse a launch outright. The standing rule
#: (2026-09-03-RATIFICATION-DECISION.md, 2026-09-08 11:20) is that no
#: workflow executes pytest, cargo, make or an emulator while a
#: registered block runs. This is that rule, on the machine instead of
#: on people. The kinds are names ``src/utils/proc_shape.py`` assigns by
#: the shape of a real launch, not substrings of a command line: the
#: 2026-09-08 false alarm read one shell whose argument list quoted the
#: word ``go_explore_solve`` as twelve live solvers. The engine is still
#: not imported here, because importing it would put its own scheduler
#: one import away from a run whose whole point is that nothing else
#: touches the box; both now share ``proc_shape`` instead of a copy.
#:
#: ``HEAVY`` is every kind that owns the machine, emulator and toolchain
#: together, which is exactly the rule stated above. It is taken as a
#: group and not copied out as four names: the enumeration that used to
#: sit here said ``suite, build, solver, trainer``, so a block could
#: launch beside ``make bench-hot``, ``make show`` or a campaign and call
#: the resulting throughput a measurement.
BUSY_KINDS = proc_shape.HEAVY

#: What ``busy`` reads when the process table itself cannot be listed.
#: Unknown is busy and never free, so this refuses the block.
PROCESS_TABLE_UNREADABLE = "process table unreadable"

#: How long to wait for a busy box before refusing THE BLOCK, and how
#: often to re-probe while waiting.
QUIET_WAIT_MAX_S = 1800.0
QUIET_POLL_S = 60.0

#: Minutes one block may occupy the box, BLOCK_SECS rounded up to the
#: minute. The hold this run takes is that times the blocks it may
#: launch, so an operator reading the lock sees when the box is due back.
BLOCK_CEILING_MINUTES = 17

#: Consecutive quiet-gate refusals that halt the run. Twelve refusals
#: at the wait above is six hours of a box that never went quiet, which
#: is a person's problem and not something to keep re-probing until
#: Wednesday.
MAX_REFUSED_BLOCKS = 12

#: Consecutive VOID events that halt the run, and the backoff between
#: them. A VOID event is a positive control that did not catch or a
#: granted block that aborted.
VOID_BREAKER = 3
BREAKER_BACKOFF_S = 600.0

#: One sample per minute of the one-minute load, for the whole of every
#: block, written beside the block's own progress rows.
LOADAVG_SAMPLE_S = 60.0
LOADAVG_TIMELINE_NAME = "loadavg_timeline.jsonl"

# --------------------------------------------------------------------
# The statistic
# --------------------------------------------------------------------

#: The grant's decision statistic is the mean of the ``cells`` field
#: over a block's progress grid. The five spent blocks each carry 17
#: rows, first ``elapsed_s`` 60 and last 998, at 60 second spacing.
#: A block whose grid differs is recorded as differing rather than
#: averaged silently: blocks are the unit of replication and an S over
#: a different number of rows is not the same quantity.
S_FIELD = "cells"
GRID_FIELD = "elapsed_s"
GRID_ROWS_EXPECTED = 17
GRID_FIRST_S = 60
GRID_LAST_S = 998
GRID_SPACING_S = 60

#: ``run_block``'s refusals that happen BEFORE it launches a child.
#: A block refused on one of these ran nothing, so it is not one of the
#: grant's blocks and no cycle receipt may be written for it: a receipt
#: carrying ``blocks_under_grant: 1`` for a block that never started
#: would spend the grant on a refusal. Everything else in
#: ``abort_reason`` is a watchdog trip, which is a block that ran.
#: The tuples are ``block.py``'s own, not a copy: a refusal added to
#: ``run_block`` reaches this classifier by the same edit, and
#: ``tests/test_forge_grant_driver.py`` walks every ``_refuse`` call
#: site in ``block.py`` against them.
PRE_LAUNCH_REFUSALS = block_mod.PRE_LAUNCH_REFUSALS
PRE_LAUNCH_REFUSAL_PREFIXES = block_mod.PRE_LAUNCH_REFUSAL_PREFIXES


def refused_before_launch(abort_reason) -> bool:
    """True when ``abort_reason`` is one of ``run_block``'s pre-launch
    refusals, which means no child started and the grant was not
    spent."""
    if not isinstance(abort_reason, str):
        return False
    return (abort_reason in PRE_LAUNCH_REFUSALS
            or abort_reason.startswith(PRE_LAUNCH_REFUSAL_PREFIXES))


#: File names the driver writes under ``--out``.
RUN_SUMMARY_NAME = "run_summary.json"
EVENTS_NAME = "events.jsonl"
HALT_RECEIPT_NAME = "halt_receipt.json"
GRANT_SPENT_NAME = "grant_spent.json"
BLOCKS_DIR_NAME = "blocks"
STOP_FILE_NAME = "STOP"

#: Exit codes. 0 is every clean end (ceiling reached, block cap
#: reached, stop file); 2 is a halt the run took itself; 3 is a
#: preflight refusal with nothing launched.
EXIT_CLEAN = 0
EXIT_HALT = 2
EXIT_REFUSED = 3

#: Notification titles. A halt and a clean finish are both silence on
#: disk until someone runs the close script; on the screen they must
#: never read as the same thing, so the two titles share no words.
HALT_PAGE_TITLE = "forge grant driver halted"
SPENT_PAGE_TITLE = "forge grant driver finished"


# --------------------------------------------------------------------
# Small pure helpers
# --------------------------------------------------------------------

def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _stamp(clock_fn=time.time) -> str:
    return time.strftime("%Y%m%dT%H%M%S", time.localtime(clock_fn()))


def _notify(title: str, message: str) -> None:
    """Push a macOS notification, best-effort. The driver runs a whole
    night with nobody watching; every end it takes, a halt or a spent
    grant, must reach a person's screen and not only the run directory.
    The import is lazy and guarded, the same shape as
    ``engine_driver._notify``, so a missing or broken notifications
    module can never be the reason a halt fails to write its receipt."""
    try:
        from src.training.notifications import notify_macos
        notify_macos(title, message)
    except Exception:  # noqa: BLE001
        pass


def page_message(reason, fields) -> str:
    """The one line a banner shows: the reason, then whichever of
    ``detail`` and ``stop_reasons`` the receipt carries. Anything
    longer is cut, since Notification Center shows a sentence and the
    full record is on disk."""
    parts = [str(reason)]
    if fields.get("detail"):
        parts.append(str(fields["detail"]))
    if fields.get("stop_reasons"):
        parts.append("; ".join(str(r) for r in fields["stop_reasons"]))
    text = ": ".join(parts)
    return text if len(text) <= 240 else text[:237] + "..."


def write_json(path: Path, obj) -> Path:
    """Write ``obj`` as JSON, through a temporary file in the same
    directory, so a reader that opens the file while the driver is
    rewriting it never sees a half-written record. The close script and
    the report both read these while the run is live."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str)
                   + "\n")
    tmp.replace(path)
    return path


def head_commit(repo: Path) -> str | None:
    """The current commit, read out of ``.git`` as files. Never runs
    ``git``: this driver dirties two tracked ledgers by design (see the
    module docstring), so it has no business holding a subprocess that
    could be asked about the tree, and a ledger entry still has to name
    the commit it was written at. Returns None when the layout is not
    one of the two plain cases, and the caller records that rather than
    guessing. In a linked worktree ``.git`` is a file naming the
    worktree's own git dir, and the refs live in the common dir."""
    git_dir = common = Path(repo) / ".git"
    try:
        if git_dir.is_file():
            git_dir = Path(repo) / git_dir.read_text().split(":", 1)[1].strip()
            common = git_dir / (git_dir / "commondir").read_text().strip()
        head = (git_dir / "HEAD").read_text().strip()
    except (OSError, IndexError):
        return None
    if not head.startswith("ref:"):
        return head or None
    ref = head.split(":", 1)[1].strip()
    try:
        return (common / ref).read_text().strip() or None
    except OSError:
        pass
    try:
        packed = (common / "packed-refs").read_text()
    except OSError:
        return None
    for line in packed.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1] == ref:
            return parts[0]
    return None


def stop_file_reason(path: Path | None) -> str | None:
    """The stop file's contents (or a fixed string when it is empty),
    or None when it is not there. Checked before every block, so a
    person ends the run by creating one file and never by finding the
    pid."""
    if path is None:
        return None
    path = Path(path)
    try:
        if not path.exists():
            return None
        text = path.read_text().strip()
    except OSError as exc:
        return f"stop file unreadable: {exc}"
    return text or "stop file present"


def _default_process_rows():
    """``[(pid, command), ...]`` from ``ps``, or ``None`` when the
    process table cannot be read at all. ``None`` is not an empty table
    and the quiet gate does not treat it as one: a driver that cannot
    see the process table must not conclude the box is idle.

    The reading and the continuation-line rejoin both live in
    ``src/utils/proc_shape.py``, which is the same reader the Forge
    launch script and the engine now use."""
    return proc_shape.ps_rows()


def busy_rows(rows, *, kinds=BUSY_KINDS, self_pid=None) -> list[str]:
    """Every ``"<pid> <command>"`` in ``rows`` whose SHAPE is one of
    ``kinds``, excluding this process.

    A shell, a grep or a pgrep whose argument list quotes one of these
    names classifies as nothing at all, which is the whole point: the
    old substring test read one such shell as twelve live solvers.

    The driver's own row classifies as ``driver``, which is not in
    ``BUSY_KINDS``, and the driver's own CHILD is a real solver and does
    match, so this is only ever called BEFORE a launch, while no child
    of ours is up. That is also what makes it useful: the previous
    block's child pickling its 89 MB archive on the way out still shows
    here, and waiting for it is the point."""
    exclude = () if self_pid is None else (self_pid,)
    return [f"{pid} {cmd}"
            for pid, _kind, cmd in proc_shape.busy(rows, kinds=kinds,
                                                   exclude_pids=exclude)]


def load_snapshot(loadavg_fn=os.getloadavg) -> dict:
    """One load-average reading. An unreadable load average reads
    infinite, which is never quiet, for the same reason an unreadable
    process table reads busy."""
    try:
        one, five, fifteen = loadavg_fn()
    except OSError:
        one = five = fifteen = float("inf")
    return {"load1": round(float(one), 2), "load5": round(float(five), 2),
            "load15": round(float(fifteen), 2), "ncpu": os.cpu_count(),
            "t": _now_iso()}


def quiet_gate(*, loadavg_fn=os.getloadavg, ps_fn=_default_process_rows,
               lock_fn=None, sleep_fn=time.sleep, clock_fn=time.time,
               max_wait_s=QUIET_WAIT_MAX_S, poll_s=QUIET_POLL_S,
               load_max=QUIET_LOAD_MAX, kinds=BUSY_KINDS,
               self_pid=None) -> dict:
    """Wait up to ``max_wait_s`` for three things at once: a one-minute
    load under ``load_max``, a process table with nothing heavy in it,
    and a box lock that is either free or held by this very process.

    The third is the one a load average cannot see. A registered cell
    that has taken the box and is between solver launches shows an idle
    table and a low load for a few seconds, and a block launched into
    that window is measured beside somebody else's registered work.

    Returns ``{"quiet", "reason", "waited_s", "probes", "load", "busy",
    "holder"}``. ``quiet`` False is a refusal of THE BLOCK and not of
    the run: the caller records it, does not spend a grant block on it,
    and tries again. ``max_wait_s`` of 0 probes exactly once, which is
    what ``--dry-run`` uses."""
    lock_fn = box_lock.holder if lock_fn is None else lock_fn
    me = os.getpid() if self_pid is None else self_pid
    t0 = clock_fn()
    probes = 0
    while True:
        probes += 1
        load = load_snapshot(loadavg_fn)
        rows = ps_fn()
        if rows is None:
            busy = [PROCESS_TABLE_UNREADABLE]
        else:
            busy = busy_rows(rows, kinds=kinds, self_pid=self_pid)
        held = lock_fn()
        # Our own hold is not somebody else holding the box.
        if held is not None and held.pid == me:
            held = None
        waited = round(clock_fn() - t0, 2)
        if load["load1"] <= load_max and not busy and held is None:
            return {"quiet": True, "reason": None, "waited_s": waited,
                    "probes": probes, "load": load, "busy": [],
                    "holder": None}
        reasons = []
        if load["load1"] > load_max:
            reasons.append(f"one-minute load {load['load1']} over "
                           f"{load_max}")
        if busy == [PROCESS_TABLE_UNREADABLE]:
            reasons.append(PROCESS_TABLE_UNREADABLE)
        elif busy:
            reasons.append(f"{len(busy)} busy process(es): "
                           + "; ".join(busy[:4]))
        if held is not None:
            reasons.append(box_lock.describe(held))
        if waited >= max_wait_s:
            return {"quiet": False, "reason": "; ".join(reasons),
                    "waited_s": waited, "probes": probes, "load": load,
                    "busy": busy,
                    "holder": None if held is None
                    else box_lock.describe(held)}
        sleep_fn(poll_s)


def disk_gate(path: Path, *, free_gb_fn=None) -> dict:
    """``src/utils/disk_floor.py``'s floor, applied before each block.
    Twenty-one blocks are 2.50 GB against 1,142 GB free, so this is
    never expected to fire; it is here because the solver itself has no
    floor and a run that fills the volume surfaces as swallowed
    checkpoint warnings inside the child."""
    kwargs = {} if free_gb_fn is None else {"free_gb_fn": free_gb_fn}
    reason = disk_floor_breach(Path(path), floor_gb=DISK_FLOOR_GB, **kwargs)
    return {"ok": reason is None, "reason": reason,
            "floor_gb": DISK_FLOOR_GB}


# --------------------------------------------------------------------
# The pool, and the one frozen proposal per arm
# --------------------------------------------------------------------

def grant_section(claims_text: str, grant: str) -> str | None:
    """The text of ``grant``'s own entry in CLAIMS.md: from the ATX
    heading reading its fragment to the next heading of any level, or
    None when no such heading exists. The heading form is the one
    ``block._grant_anchor_present`` accepts, so a grant the block runner
    would refuse as unanchored has no section here either."""
    anchor = grant.split("#", 1)[-1] if "#" in grant else grant
    heading = re.compile(
        r"^ {0,3}#{1,6}[ \t]+" + re.escape(anchor) + r"[ \t]*$",
        re.MULTILINE)
    found = heading.search(claims_text)
    if found is None:
        return None
    rest = claims_text[found.end():]
    nxt = re.search(r"^ {0,3}#{1,6}[ \t]+\S", rest, re.MULTILINE)
    return rest if nxt is None else rest[:nxt.start()]


def fallback_addendum(claims_text: str, *, grant: str, k: int,
                      date: str) -> dict | None:
    """The dated addendum recording that ``grant`` runs at the fallback
    pool size ``k``, read off the grant's own section, or None.

    An addendum counts when it matches ``ADDENDUM_LEAD``, its lead names
    ``k = <k>`` and the word fallback, and its date is on or before
    ``date``, the run's start. A line dated after the run started is a
    closeout, not the record the entry requires before block 1."""
    section = grant_section(claims_text, grant)
    if section is None:
        return None
    names_k = re.compile(r"\bk = " + str(int(k)) + r"\b")
    for found in ADDENDUM_LEAD.finditer(section):
        lead = found.group("lead")
        if (names_k.search(lead) and "fallback" in lead.lower()
                and found.group("date") <= date):
            return {"date": found.group("date"), "lead": lead}
    return None


def resolve_pool(*, arms=None, wall_class=WALL_CLASS, grant=None,
                 claims_path=None, date=None) -> dict:
    """The arm pool this grant samples, read from the registry rather
    than written down: ``grant_pool`` puts every reference arm first,
    then every arm registered for the class whose status is not halted.

    Returns ``{"pool", "arm_names", "k", "allowed", "per_arm",
    "fallback_addendum"}``. ``allowed`` is the grant's block count for
    that k, and a k the grant never priced raises: the entry
    pre-registers 21 blocks at k = 3 and 20 at k = 2 and nothing else.

    With ``grant`` given, a pool that resolves to ``FALLBACK_K`` raises
    unless ``claims_path`` carries the dated addendum for it under the
    grant's heading, dated on or before ``date``; the addendum found is
    returned under ``fallback_addendum`` so the start event records it.
    The driver's preflight always passes its grant. Without ``grant``
    the reading is the pool alone, which is what a test of the pool's
    arithmetic asks for and never what a launch asks for."""
    arms = registry_mod.ARMS if arms is None else arms
    pool = registry_mod.grant_pool(wall_class, arms)
    k = len(pool)
    names = [arms[i].name for i in pool]
    if k not in GRANT_BLOCKS_BY_K:
        raise ValueError(
            f"REFUSE: pool size k={k} ({names}) is "
            f"not a size this grant priced; the entry registers "
            f"{sorted(GRANT_BLOCKS_BY_K)} only")
    addendum = None
    if k == FALLBACK_K and grant is not None:
        path = Path(claims_path) if claims_path is not None else (
            REPO / "CLAIMS.md")
        date = date or time.strftime("%Y-%m-%d")
        try:
            text = path.read_text()
        except OSError as exc:
            raise ValueError(
                f"REFUSE: pool resolved to the k = {k} fallback ({names}) "
                f"and {path} could not be read ({exc}); the dated addendum "
                f"that records the fallback lives there, under the "
                f"{grant} heading")
        addendum = fallback_addendum(text, grant=grant, k=k, date=date)
        if addendum is None:
            raise ValueError(
                f"REFUSE: pool resolved to the k = {k} fallback ({names}) "
                f"and {path} carries no dated addendum for it under the "
                f"{grant} heading; the entry requires a line reading "
                f"`**Addendum, YYYY-MM-DD, ... k = {k} ... fallback ...**` "
                f"dated on or before {date}, landed before block 1")
    return {"pool": pool, "arm_names": names,
            "k": k, "allowed": GRANT_BLOCKS_BY_K[k],
            "per_arm": BLOCKS_PER_ARM_BY_K[k],
            "fallback_addendum": addendum}


def pin_secs_of(prop) -> float | None:
    """The ``*-pin-secs`` knob value a proposal carries, or None for an
    arm with no pin knob (the reference arm and gate_opener both have
    empty ``knobs``)."""
    for flag, value in (prop.get("knobs") or {}).items():
        if flag.endswith("-pin-secs") and isinstance(value, (int, float)):
            return float(value)
    return None


def frozen_arm_proposals(bundle, *, arms, pool, wall_id=WALL,
                         budget) -> dict:
    """One frozen proposal per arm in ``pool``, built once, at grant
    start, and reused for every block of that arm.

    The reference arm gets ``proposal.reference_proposal``; every other
    arm gets ``design_proposals(..., k=1)``. Both are then run through
    ``refute_proposal`` with an EMPTY ``arms_tried``: purity, vacuity
    and budget bind exactly as they always did, and the redundancy check
    is the one the grant waives, because seven blocks of one
    configuration per arm is what it registered. Passing the real
    ``arms_tried`` here would repair ortho's pin knob by 1.25x on the
    first ortho block, then again on the second, and the grant's seven
    replicates would be seven different configurations with nothing in
    any receipt saying so except the knob value.

    Raises ``ValueError`` if the refuter still rejects after its repair
    rounds, or if the designed ortho pin is not the value the five spent
    blocks ran: the waiver is written for a replicate of those, so a
    different configuration must not run under it."""
    frozen = {}
    for index in pool:
        arm = arms[index]
        if arm.kind == registry_mod.REFERENCE_KIND:
            prop = proposal_mod.reference_proposal(
                arm, wall_id, budget, arm_index=index)
        else:
            prop = proposal_mod.design_proposals(
                bundle, arm, index, wall_id, k=1, budget=budget)[0]
        rounds = 0
        refute = proposal_mod.refute_proposal(
            prop, arms_tried=(), budget=budget, arm_name=arm.name)
        while refute["rejected"] and rounds < 2:
            prop = proposal_mod.repair_proposal(prop, refute["reasons"])
            rounds += 1
            refute = proposal_mod.refute_proposal(
                prop, arms_tried=(), budget=budget, arm_name=arm.name)
        if refute["rejected"]:
            raise ValueError(
                f"REFUSE: the refuter rejects {arm.name}'s only proposal "
                f"after {rounds} repair round(s): {refute['reasons']}")
        pin = pin_secs_of(prop)
        if pin is not None and pin != GRANT1_ORTHO_PIN_SECS:
            raise ValueError(
                f"REFUSE: designed pin-secs {pin} for {arm.name} is not "
                f"the {GRANT1_ORTHO_PIN_SECS} the five spent blocks ran "
                f"(runs/forge/cv_hall/block5_ortho_20260907T181926/"
                f"pilot_0_plan.json); the redundancy waiver is written "
                f"for a replicate of that configuration")
        frozen[index] = {
            "arm_index": index, "arm_id": arm.name,
            "proposal": prop,
            "frozen_sha256": proposal_mod.freeze_proposal(prop),
            "repair_rounds": rounds,
            "refuter_reasons": refute["reasons"],
            "refuted_against_arms_tried": [],
            "redundancy_waiver": REDUNDANCY_WAIVER,
            "pin_secs": pin,
        }
    return frozen


# --------------------------------------------------------------------
# The statistic, from the block's own progress rows
# --------------------------------------------------------------------

def progress_rows(path: Path) -> list[dict]:
    """Every parseable JSON object in a block's ``progress.jsonl``, in
    file order. A row that will not parse is skipped rather than
    raising: a child killed mid-write can leave a partial last line, and
    that is not a reason to lose the sixteen rows before it."""
    rows = []
    try:
        text = Path(path).read_text()
    except OSError:
        return rows
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return rows


def assemble_s(rows) -> dict:
    """The block's S: the mean of ``cells`` over its progress grid,
    with the grid it was computed from beside it.

    ``grid_ok`` says whether the grid is the one the grant registered
    (17 rows, first ``elapsed_s`` 60, last 998, 60 second spacing up to
    but not including the final row). The last interval is short by
    design and reads 38 seconds on all five spent blocks: the solver
    samples on a 60 second tick and the block stops on its 998 second
    budget wherever that tick happens to be, so a spacing rule applied
    to the final pair would fail every real block. It is reported and
    never silently repaired: S over a different number of rows is a
    different quantity, and a block whose grid drifted has to be
    excluded by the report rather than pooled with the rest. ``S`` is
    None when no row carries both fields, because a block that produced
    no readings has no statistic and zero is a reading."""
    grid = [{GRID_FIELD: r.get(GRID_FIELD), S_FIELD: r.get(S_FIELD)}
            for r in rows
            if isinstance(r.get(GRID_FIELD), (int, float))
            and isinstance(r.get(S_FIELD), (int, float))
            and not isinstance(r.get(S_FIELD), bool)]
    if not grid:
        return {"S": None, "rows": len(rows), "grid": [], "grid_ok": False,
                "grid_reason": "no progress row carries both "
                               f"{GRID_FIELD} and {S_FIELD}",
                "grid_first_s": None, "grid_last_s": None}
    first = grid[0][GRID_FIELD]
    last = grid[-1][GRID_FIELD]
    # The final pair is excluded: the block stops on its budget, not on
    # a sampling tick, so the last interval is short on every block the
    # grant has run.
    spacings = {round(float(b[GRID_FIELD]) - float(a[GRID_FIELD]))
                for a, b in list(zip(grid, grid[1:]))[:-1]}
    reasons = []
    if len(grid) != GRID_ROWS_EXPECTED:
        reasons.append(f"{len(grid)} rows, not {GRID_ROWS_EXPECTED}")
    if first != GRID_FIRST_S:
        reasons.append(f"first {GRID_FIELD} {first}, not {GRID_FIRST_S}")
    if last != GRID_LAST_S:
        reasons.append(f"last {GRID_FIELD} {last}, not {GRID_LAST_S}")
    if spacings - {GRID_SPACING_S}:
        reasons.append(f"spacings {sorted(spacings)}, not "
                       f"[{GRID_SPACING_S}]")
    return {
        "S": round(sum(float(r[S_FIELD]) for r in grid) / len(grid), 4),
        "rows": len(rows),
        "grid": grid,
        "grid_ok": not reasons,
        "grid_reason": "; ".join(reasons) or None,
        "grid_first_s": first,
        "grid_last_s": last,
    }


def armed_secs_by_pin_clock(rows, pin_secs) -> dict:
    """Seconds the arm was live, off the pin clock, and the stretches it
    was live in.

    The arm arms exactly while ``pinned_secs`` is at or past
    ``--ortho-pin-secs``, and the frontier moving resets that clock. A
    stretch's start is ``elapsed_s - pinned_secs``, which is constant
    inside a stretch and so survives the roughly 60 second row sampling;
    the first row after a reset carries, in its own start, the instant
    the frontier moved. Armed seconds are then
    ``max(0, stretch duration - pin threshold)`` summed over the
    stretches. This is block 4's arithmetic, unchanged: run over the
    five spent blocks it returns the figures those receipts cite.

    Returns ``armed_secs_by_pin_clock: None`` with a reason for an arm
    that has no pin clock (the reference arm, gate_opener) or a block
    whose rows carry no ``pinned_secs``. None and 0.0 are different
    claims: one says the arm has no armed clock to read, the other says
    it read as never armed."""
    if pin_secs is None:
        return {"armed_secs_by_pin_clock": None,
                "reason": "arm registers no pin-secs knob",
                "pin_threshold_secs": None, "pin_stretches": []}
    usable = [r for r in rows
              if isinstance(r.get("elapsed_s"), (int, float))
              and isinstance(r.get("pinned_secs"), (int, float))]
    if not usable:
        return {"armed_secs_by_pin_clock": None,
                "reason": "no progress row carries pinned_secs",
                "pin_threshold_secs": pin_secs, "pin_stretches": []}

    def start_of(row):
        return float(row["elapsed_s"]) - float(row["pinned_secs"])

    stretches = []
    cur_start = start_of(usable[0])
    for prev, cur in zip(usable, usable[1:]):
        sa, sb = start_of(prev), start_of(cur)
        if sb > sa and float(cur["pinned_secs"]) < float(prev["pinned_secs"]):
            stretches.append({"start_s": cur_start, "end_s": sb,
                              "duration_s": sb - cur_start})
            cur_start = sb
    stretches.append({"start_s": cur_start,
                      "end_s": float(usable[-1]["elapsed_s"]),
                      "duration_s": float(usable[-1]["elapsed_s"])
                      - cur_start})
    armed = sum(max(0.0, s["duration_s"] - float(pin_secs))
                for s in stretches)
    return {"armed_secs_by_pin_clock": round(armed, 2), "reason": None,
            "pin_threshold_secs": float(pin_secs),
            "pin_stretches": stretches}


# --------------------------------------------------------------------
# The block's own ledger entry
# --------------------------------------------------------------------

def block_entry_fields(*, arm, block_number, arm_block_number, allowed,
                       per_arm, prop, frozen_sha256, commit, date,
                       s_reading, stop_reason) -> dict:
    """The FORGE-VOID entry fields for one granted block.

    Every cycle under this grant reads VOID while it runs: no
    declaration covers a block that has not been reviewed yet, so the
    leverage ratio is unmeasured, which Clause B reads VOID. The entry
    says that and claims nothing else.

    The text is written to keep every digit clear of the ledger's
    rate-word window. ``check_vocabulary`` refuses any digit within four
    words either side of clear, clears, rate, episode(s) or
    protocol(s), and a sentence like "block 7 of 21 on cv_hall; no clear
    may be attributed to it" raises on its own output. The block
    numbers live in Detection, several sentences from the only
    rate-family word in the rendered text, and
    ``tests/test_forge_grant_driver.py`` renders this for every
    registered arm at every block number the grant can reach."""
    metric = (prop.get("gate", {}).get("stage2", {}) or {}).get("metric")
    s_value = s_reading.get("S")
    s_said = "not assembled" if s_value is None else f"{s_value}"
    return {
        "status": "FORGE-VOID",
        "arm": arm.name,
        "flag": arm.flag or "(none, reference arm)",
        "commit": commit or "unrecorded",
        "date": date,
        "detection": (
            f"block {block_number} of the {allowed} this grant allows on "
            f"{WALL}, and sample {arm_block_number} of the {per_arm} for "
            f"this arm. The arm for a block is fixed by "
            f"registry.round_robin_pick over registry.grant_pool, which "
            f"returns an index into the arm registry and never a name."),
        "mechanism": (
            f"knobs {prop.get('knobs', {})}, frozen once at grant start "
            f"and reused for every block of this arm. {REDUNDANCY_WAIVER}."),
        "review": (
            f"the refuter checks purity, vacuity and budget ran against "
            f"this proposal before it was frozen; redundancy is waived by "
            f"the grant, stated above. The frozen sha256 is "
            f"{frozen_sha256}."),
        "gate": (
            f"stage two of this grant is an interval on the difference of "
            f"per-arm means of S, the time-averaged {S_FIELD} over the "
            f"block grid, and it is read once over the whole grant rather "
            f"than per block. This block contributes S {s_said} over "
            f"{s_reading.get('rows')} progress rows; no verdict is "
            f"credited here."),
        "telemetry": [WALL, arm.activity_counter or "no activity counter",
                      metric or "no gate metric"],
        "gate_met": False,
        "gate_measure": (
            f"the leverage ratio for this block was not measured, because "
            f"no declaration covers it while the run is unattended, and "
            f"the cycle reads VOID under {stop_reason}"),
        "citable_as": (
            f"{arm.name} ran one bounded block on {WALL} under the second "
            f"grant; the cycle read VOID and no mechanism is validated "
            f"by it"),
        "addenda": [],
    }


def render_block_entry(**fields) -> str:
    """``ledger.render_entry`` over ``block_entry_fields``. Raises
    ``VocabularyViolation`` on its own output, which the driver catches
    into the run record and stops on rather than dying mid-block."""
    return render_entry(block_entry_fields(**fields))


# --------------------------------------------------------------------
# The load timeline
# --------------------------------------------------------------------

class LoadavgTimeline:
    """Appends one load-average row per interval to
    ``<block out dir>/loadavg_timeline.jsonl`` for the whole of a block.

    The driver owns it rather than the runner: ``run_block`` polls the
    child twice a second and writes nothing about the machine, and the
    reading the report needs is whether OTHER work was on the box while
    a block was measuring throughput. One row a minute for a 1000 second
    block is about seventeen rows, the same order as the block's own
    progress grid.
    """

    def __init__(self, path, *, interval_s=LOADAVG_SAMPLE_S,
                 loadavg_fn=os.getloadavg, clock_fn=time.time):
        self.path = Path(path)
        self.interval_s = float(interval_s)
        self.loadavg_fn = loadavg_fn
        self.clock_fn = clock_fn
        self.rows = 0
        self._t0 = None
        self._stop = threading.Event()
        self._thread = None

    def sample(self, *, tag=None) -> dict:
        """One row, appended. Returns the row so a caller can record the
        reading it took at a named moment (block start, block end)."""
        if self._t0 is None:
            self._t0 = self.clock_fn()
        row = load_snapshot(self.loadavg_fn)
        row["elapsed_s"] = round(self.clock_fn() - self._t0, 2)
        if tag:
            row["tag"] = tag
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        self.rows += 1
        return row

    def _run(self) -> None:
        self.sample(tag="block_start")
        while not self._stop.wait(self.interval_s):
            self.sample()

    def start(self) -> "LoadavgTimeline":
        self._t0 = self.clock_fn()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> int:
        """Stop sampling, take one last reading, and return the row
        count. Safe to call when ``start`` was never called."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 5.0)
            self._thread = None
        self.sample(tag="block_end")
        return self.rows


# --------------------------------------------------------------------
# The driver
# --------------------------------------------------------------------

class GrantDriver:
    """The loop. Everything that touches the machine or the clock is a
    constructor argument, so the whole state machine runs in a test
    against a fake block runner, a fake cycle, a fake process table and
    a fake clock, in milliseconds, with no emulator anywhere."""

    def __init__(self, *, out_dir, grant=GRANT, stop_file=None,
                 max_blocks=None, repo=REPO, wall_id=WALL,
                 wall_class=WALL_CLASS, arms=None,
                 run_block_fn=None, forge_cycle_fn=None, bundle_fn=None,
                 loadavg_fn=os.getloadavg, ps_fn=_default_process_rows,
                 lock_fn=None, box_lock_path=None,
                 sleep_fn=time.sleep, clock_fn=time.time,
                 free_gb_fn=None, timeline_factory=LoadavgTimeline,
                 out_base=None, attended_log=None, block_index=None,
                 claims_path=None, grant_state_path=None, date=None):
        self.repo = Path(repo)
        self.out_dir = Path(out_dir)
        self.grant = grant
        self.stop_file = (Path(stop_file) if stop_file is not None
                          else self.out_dir / STOP_FILE_NAME)
        self.max_blocks = max_blocks
        self.wall_id = wall_id
        self.wall_class = wall_class
        self.arms = registry_mod.ARMS if arms is None else arms
        self.run_block_fn = run_block_fn or block_mod.run_block
        self.forge_cycle_fn = forge_cycle_fn or loop_mod.forge_cycle
        self.bundle_fn = bundle_fn or self._default_bundle
        self.loadavg_fn = loadavg_fn
        self.ps_fn = ps_fn
        self.box_lock_path = (Path(box_lock_path) if box_lock_path is not None
                              else box_lock.DEFAULT_PATH)
        self.lock_fn = (lock_fn if lock_fn is not None
                        else (lambda: box_lock.holder(self.box_lock_path)))
        self.run_id = self.out_dir.name
        self.sleep_fn = sleep_fn
        self.clock_fn = clock_fn
        self.free_gb_fn = free_gb_fn
        self.timeline_factory = timeline_factory
        self.out_base = (Path(out_base) if out_base is not None
                         else self.repo / "runs" / "forge")
        self.attended_log = (Path(attended_log) if attended_log is not None
                             else block_mod.DEFAULT_ATTENDED_LOG)
        self.block_index = (Path(block_index) if block_index is not None
                            else block_mod.DEFAULT_BLOCK_INDEX)
        self.claims_path = claims_path
        self.grant_state_path = (
            Path(grant_state_path) if grant_state_path is not None
            else block_mod.DEFAULT_GRANT_STATE_PATH)
        self.date = date or time.strftime("%Y-%m-%d")
        self.summary_name = RUN_SUMMARY_NAME
        commit = head_commit(self.repo)
        self.commit_short = commit[:7] if commit else "unrecorded"
        self.budget = {"max_secs": BLOCK_SECS, "max_steps": BLOCK_STEPS,
                       "seed": int(SEED), "control": "same seed, flag off"}
        self.record = {
            "driver": "scripts/forge_grant_driver.py",
            "grant_entry": self.grant,
            "wall_id": self.wall_id,
            "started": _now_iso(),
            "ended": None,
            "commit": commit,
            "commit_short": self.commit_short,
            "budget": dict(self.budget),
            "root_state": {"path": ROOT_REL, "sha256": ROOT_SHA,
                           "compared_prefix": ROOT_SHA[:16]},
            "tracked_ledgers_dirtied": list(TRACKED_LEDGERS_DIRTIED),
            "runs_git": False,
            "writes_attended_declaration": False,
            "redundancy_waiver": REDUNDANCY_WAIVER,
            "gates": {"quiet_load_max": QUIET_LOAD_MAX,
                      "busy_kinds": list(BUSY_KINDS),
                      "box_lock_path": str(self.box_lock_path),
                      "quiet_wait_max_s": QUIET_WAIT_MAX_S,
                      "void_breaker": VOID_BREAKER,
                      "breaker_backoff_s": BREAKER_BACKOFF_S,
                      "max_refused_blocks": MAX_REFUSED_BLOCKS,
                      "disk_floor_gb": DISK_FLOOR_GB},
            "pool": None, "frozen_proposals": None,
            "blocks_spent_at_start": None, "blocks_launched": 0,
            "blocks": [], "events": [],
            "exit": None, "exit_reason": None, "exit_code": None,
            "paged": None,
        }

    # -- record keeping -------------------------------------------

    def _default_bundle(self):
        manifest = load_wall_manifest(self.wall_id, self.repo)
        verdict = campaign_verdict(manifest, self.repo)
        return build_bundle(self.wall_id, verdict, repo=self.repo)

    def _event(self, kind, **fields) -> dict:
        row = {"t": _now_iso(), "kind": kind}
        row.update(fields)
        self.record["events"].append(row)
        events_path = self.out_dir / EVENTS_NAME
        events_path.parent.mkdir(parents=True, exist_ok=True)
        with events_path.open("a") as fh:
            fh.write(json.dumps(row, sort_keys=True, default=str) + "\n")
        self._flush()
        return row

    def _flush(self) -> None:
        write_json(self.out_dir / self.summary_name, self.record)

    def _finish(self, exit_kind, reason, code, extra=None) -> int:
        self.record["ended"] = _now_iso()
        self.record["exit"] = exit_kind
        self.record["exit_reason"] = reason
        self.record["exit_code"] = code
        if extra:
            self.record.update(extra)
        self._flush()
        return code

    def _halt(self, reason, **fields) -> int:
        receipt = {"halted": _now_iso(), "grant_entry": self.grant,
                   "reason": reason, "blocks_launched":
                   self.record["blocks_launched"]}
        receipt.update(fields)
        write_json(self.out_dir / HALT_RECEIPT_NAME, receipt)
        self._event("halt", reason=reason, **fields)
        self._page(HALT_PAGE_TITLE, page_message(reason, fields))
        return self._finish("halt", reason, EXIT_HALT,
                            {"halt_receipt": receipt})

    def _exit_spent(self, reason, **fields) -> int:
        """The clean end. Writes ``grant_spent.json``, which is what the
        close script reads to say the grant is finished rather than
        interrupted."""
        spent = self._spent()
        receipt = {
            "grant_entry": self.grant, "reason": reason,
            "ended": _now_iso(),
            "blocks_allowed": (self.record["pool"] or {}).get("allowed"),
            "blocks_spent_on_disk": spent,
            "blocks_spent_at_start": self.record["blocks_spent_at_start"],
            "blocks_launched_this_run": self.record["blocks_launched"],
            "blocks_by_arm": self._blocks_by_arm(),
            "S_by_block": [{"block": b["block_number"],
                            "arm_id": b["arm_id"], "S": b.get("S"),
                            "grid_ok": b.get("grid_ok"),
                            "cycle_id": b["cycle_id"]}
                           for b in self.record["blocks"]],
        }
        receipt.update(fields)
        write_json(self.out_dir / GRANT_SPENT_NAME, receipt)
        self._event("grant_spent", reason=reason,
                    blocks_spent_on_disk=spent)
        self._page(SPENT_PAGE_TITLE, page_message(reason, fields))
        return self._finish("grant_spent", reason, EXIT_CLEAN,
                            {"grant_spent": receipt})

    def _page(self, title, message) -> None:
        """One banner per run end, latched on the record. The latch is
        the ``paged`` field of the summary on disk, so a receipt reader
        can see that the page fired and what it said, and a second end
        on the same driver (there is none today) could not page twice."""
        if self.record.get("paged") is not None:
            return
        self.record["paged"] = {"t": _now_iso(), "title": title,
                                "message": message}
        _notify(title, message)

    def _blocks_by_arm(self) -> dict:
        counts = {}
        for b in self.record["blocks"]:
            counts[b["arm_id"]] = counts.get(b["arm_id"], 0) + 1
        return counts

    def _spent(self) -> int:
        """Blocks already spent under this grant, summed from the cycle
        receipts on disk. The wall directory is created here for the
        same reason ``run_block`` creates it: this driver is the writer,
        so "not there yet" is the first cycle on this wall and reads
        zero, while every reader that is not about to write must keep
        getting ``FileNotFoundError`` instead."""
        wall_dir = self.out_base / self.wall_id
        wall_dir.mkdir(parents=True, exist_ok=True)
        return grant_mod.blocks_spent_under_grant(wall_dir, self.grant)

    # -- the two block-level steps ---------------------------------

    def _cmd_prefix(self) -> list:
        return [str(self.repo / ".venv" / "bin" / "python"),
                str(self.repo / "scripts" / "go_explore_solve.py"),
                "--root-state", ROOT_REL,
                "--profile", PROFILE,
                "--hw-flags", HW_FLAGS,
                "--minutes", CHILD_MINUTES,
                "--workers", WORKERS,
                "--seed", SEED,
                "--strict-config"]

    def _cycle_id(self, block_number, arm_id, attempt=0) -> str:
        """``g2_block07_ortho_20260908T191500``. The attempt suffix
        keeps a retry after a VOID control from landing in the
        directory the refused attempt already wrote a control-only
        cycle receipt into."""
        base = (f"g2_block{block_number:02d}_{arm_id}_"
                f"{_stamp(self.clock_fn)}")
        return f"{base}_retry{attempt}" if attempt else base

    def positive_control(self, *, cycle_id, bundle, arm_index,
                         allowed) -> dict:
        """One control-only cycle through ``forge_cycle``. Returns
        ``{"ok", "stop_reason", "exhausted", "derived_caught",
        "receipt_path", "cycle_verdict"}``.

        ``ok`` is True only when the cycle stopped at
        ``STOP_CONTROL_ONLY`` AND the control receipt's own four fields
        re-derive to a catch AND the receipt reports the same. Anything
        else refuses the cycle and no granted block launches.

        The re-derivation is taken from the receipt ON DISK when the
        cycle left a path to one, not from the dict the call returned:
        the field a broken runner would get wrong is the one a trusting
        caller reads, and re-deriving from the caller's own copy of the
        same dict is one path, not two. ``receipt_source`` says which
        was used."""
        result = self.forge_cycle_fn(
            self.wall_id, bundle, self.arms, arm_index,
            cycle_id=cycle_id, budget=self.budget,
            cmd_prefix=self._cmd_prefix(), grant_entry=self.grant,
            grant_blocks_allowed=allowed, root_state_sha=ROOT_SHA[:16],
            k=1, stop_after_positive_control=True,
            out_base=self.out_base, attended_log=self.attended_log,
            block_index=self.block_index,
            claims_path=self.claims_path,
            grant_state_path=self.grant_state_path,
            commit=self.commit_short, date=self.date)
        stop_reason = result.get("stop_reason")
        returned = result.get("positive_control") or {}
        receipt, source = dict(returned), "forge_cycle return value"
        path = returned.get("receipt_path")
        if path:
            try:
                receipt = json.loads(Path(path).read_text())
                source = str(path)
            except (OSError, ValueError):
                pass
        control = receipt.get("positive_control") or {}
        derived = block_mod.positive_control_caught(
            injected_done=bool(control.get("injected_done")),
            trip_reason=receipt.get("abort_reason"),
            injected_sha=control.get("injected_sha"),
            root_sha_at_trip=control.get("root_sha_at_trip"))
        ok = (stop_reason == loop_mod.STOP_CONTROL_ONLY
              and derived is True
              and bool(control.get("caught")) is True)
        return {"ok": ok, "stop_reason": stop_reason,
                "exhausted": stop_reason == loop_mod.STOP_GRANT_EXHAUSTED,
                "ceiling_unset":
                    stop_reason == loop_mod.STOP_GRANT_CEILING_UNSET,
                "derived_caught": derived,
                "reported_caught": control.get("caught"),
                "abort_reason": receipt.get("abort_reason"),
                "watchdog_trips": receipt.get("watchdog_trips"),
                "cycle_verdict": result.get("cycle_verdict"),
                "receipt": receipt, "receipt_source": source,
                "receipt_path": path,
                "cycle_receipt_path": result.get("cycle_receipt_path")}

    def granted_block(self, *, cycle_id, arm_index, frozen, block_number,
                      arm_block_number, allowed, per_arm,
                      control_receipt) -> dict:
        """One granted block, through ``run_block`` directly.

        In order: build the plan from the frozen proposal, write it
        beside the cycle, start the load timeline, run the block, stop
        the timeline, verify the proposal is still frozen, assemble S
        and the armed seconds, write both plus ``arm_id`` into the block
        receipt, write the cycle receipt so the spend is on disk where
        the ceiling reads it, and render the block's ledger entry."""
        arm = self.arms[arm_index]
        prop = frozen["proposal"]
        cycle_dir = self.out_base / self.wall_id / cycle_id
        pilot_tag = "pilot_0"
        pilot_out = cycle_dir / pilot_tag
        plan = loop_mod._default_block_plan(
            wall_id=self.wall_id, cycle_id=cycle_id, tag=pilot_tag,
            arm=arm, prop=prop, budget=self.budget, grant_entry=self.grant,
            root_state_sha=ROOT_SHA[:16], out_dir=pilot_out,
            cmd_prefix=self._cmd_prefix(), inject_wrongful_reset=False,
            attended_log=self.attended_log, block_index=self.block_index,
            grant_blocks_allowed=allowed,
            grant_wall_dir=self.out_base / self.wall_id,
            grant_blocks_in_flight=0)
        cycle_dir.mkdir(parents=True, exist_ok=True)
        write_json(cycle_dir / f"{pilot_tag}_plan.json", plan)

        timeline = self.timeline_factory(
            pilot_out / LOADAVG_TIMELINE_NAME,
            loadavg_fn=self.loadavg_fn, clock_fn=self.clock_fn)
        timeline.start()
        try:
            receipt = self.run_block_fn(plan)
        finally:
            timeline_rows = timeline.stop()

        frozen_still = proposal_mod.verify_frozen(
            prop, frozen["frozen_sha256"])
        rows = progress_rows(pilot_out / "progress.jsonl")
        s_reading = assemble_s(rows)
        armed = armed_secs_by_pin_clock(rows, frozen["pin_secs"])

        # The four fields the grant's entry adds to the receipt
        # (arm_id, S, the grid S was computed from, and the armed
        # seconds), written by this driver because run_block does not
        # write them and the report has nothing else to read them from.
        receipt["arm_id"] = arm.name
        receipt["arm_index"] = arm_index
        receipt["S"] = s_reading["S"]
        receipt["S_grid"] = s_reading["grid"]
        receipt["S_grid_ok"] = s_reading["grid_ok"]
        receipt["S_grid_reason"] = s_reading["grid_reason"]
        receipt["S_field"] = S_FIELD
        receipt["armed_secs_by_pin_clock"] = armed["armed_secs_by_pin_clock"]
        receipt["armed_secs_reason"] = armed["reason"]
        receipt["pin_stretches"] = armed["pin_stretches"]
        receipt["block_number_under_grant"] = block_number
        receipt["proposal_frozen_sha256"] = frozen["frozen_sha256"]
        receipt["redundancy_waiver"] = REDUNDANCY_WAIVER
        receipt["loadavg_timeline"] = str(
            pilot_out / LOADAVG_TIMELINE_NAME)
        receipt["loadavg_timeline_rows"] = timeline_rows
        receipt_dir = (Path(receipt["receipt_path"]).parent
                       if receipt.get("receipt_path") else pilot_out)
        # run_block already wrote this receipt through the same check,
        # and the lines above only add keys, so a ReceiptFieldError here
        # means run_block's receipt shape changed under the driver. It
        # propagates to the block_runner_raised halt: the cycle receipt
        # below is never written from an in-memory receipt the file on
        # disk cannot reproduce.
        block_mod.write_block_receipt(receipt, receipt_dir)

        abort_reason = receipt.get("abort_reason")
        aborted = (bool(receipt.get("aborted"))
                   or int(receipt.get("watchdog_trips") or 0) > 0)
        exhausted = abort_reason == block_mod.REFUSAL_GRANT_BLOCKS_EXHAUSTED
        refused = refused_before_launch(abort_reason)
        blocks = [(loop_mod.POSITIVE_CONTROL_TAG, control_receipt),
                  (pilot_tag, receipt)]
        lev = loop_mod.leverage(blocks, attended_log=self.attended_log,
                               block_index=self.block_index)
        if refused:
            stop_reason = f"block_refused_before_launch:{abort_reason}"
        elif aborted:
            stop_reason = "granted_block_aborted"
        elif lev["stop_reason"] is not None:
            stop_reason = lev["stop_reason"]
        else:
            stop_reason = "no_matched_control_block_ran"
        # The control-only cycle receipt forge_cycle wrote is kept
        # beside the final one rather than silently overwritten by it.
        # Named so it is not one of the `*/cycle_receipt.json` files
        # the ceiling sums over.
        control_only = cycle_dir / loop_mod.CYCLE_RECEIPT_NAME
        if control_only.exists():
            shutil.copy2(control_only,
                         cycle_dir / "cycle_receipt_after_control.json")

        result = {
            "wall_id": self.wall_id, "cycle_id": cycle_id,
            "arm": arm.name, "cycle_verdict": loop_mod.CYCLE_VOID,
            "stop_reason": stop_reason, "null": None, "control": None,
            "proposals": [{
                "index": 0, "frozen_sha256": frozen["frozen_sha256"],
                "repair_rounds": frozen["repair_rounds"], "gate": None,
                "discard_stage": None, "discard_reason": None,
                "receipt": dict(receipt),
                "receipt_path": receipt.get("receipt_path")}],
            "registration": None,
        }
        # A block refused before launch is not one of the grant's
        # blocks, so it gets no cycle receipt: the ceiling sums
        # `blocks_under_grant` over those files, and writing one here
        # would spend the grant on a block that never started a child.
        cycle_receipt_path = None
        if not refused:
            cycle_receipt_path = loop_mod.write_cycle_receipt(
                result, blocks, cycle_dir, grant_entry=self.grant,
                root_state_sha=ROOT_SHA[:16], commit=self.commit_short,
                date=self.date, leverage_reading=lev)

        # No ledger entry for a block that never ran: the entry says
        # what a block read, and a refusal read nothing.
        entry_text, violations = None, None
        try:
            entry_text = None if refused else render_block_entry(
                arm=arm, block_number=block_number,
                arm_block_number=arm_block_number, allowed=allowed,
                per_arm=per_arm, prop=prop,
                frozen_sha256=frozen["frozen_sha256"],
                commit=self.commit_short,
                date=self.date, s_reading=s_reading,
                stop_reason=stop_reason)
            if entry_text is not None:
                (cycle_dir / "CLAIMS_ENTRY.md").write_text(entry_text)
        except VocabularyViolation as exc:
            violations = list(exc.violations)

        summary = {
            "block_number": block_number, "cycle_id": cycle_id,
            "arm_id": arm.name, "arm_index": arm_index,
            "arm_block_number": arm_block_number,
            "S": s_reading["S"], "grid_ok": s_reading["grid_ok"],
            "grid_reason": s_reading["grid_reason"],
            "grid_rows": len(s_reading["grid"]),
            "armed_secs_by_pin_clock": armed["armed_secs_by_pin_clock"],
            "armed_secs_reason": armed["reason"],
            "stop": receipt.get("stop"),
            "aborted": aborted,
            "abort_reason": receipt.get("abort_reason"),
            "watchdog_trips": receipt.get("watchdog_trips"),
            "banked": receipt.get("banked"),
            "run_lock_hours": receipt.get("run_lock_hours"),
            "attended_source": receipt.get("attended_source"),
            "ratio_reason": receipt.get("ratio_reason"),
            "grant_ceiling": receipt.get("grant_ceiling"),
            "cycle_stop_reason": stop_reason,
            "refused_before_launch": refused,
            "proposal_frozen_sha256": frozen["frozen_sha256"],
            "proposal_frozen_verified_after_block": frozen_still,
            "redundancy_waiver": REDUNDANCY_WAIVER,
            "loadavg_timeline_rows": timeline_rows,
            "block_receipt_path": receipt.get("receipt_path"),
            "cycle_receipt_path": (None if cycle_receipt_path is None
                                   else str(cycle_receipt_path)),
            "claims_entry_written": entry_text is not None,
            "vocabulary_violations": violations,
            "exhausted": exhausted,
        }
        write_json(self.out_dir / BLOCKS_DIR_NAME / f"{cycle_id}.json",
                   summary)
        return summary

    # -- the loop --------------------------------------------------

    def preflight(self) -> dict:
        """Everything that has to be true before a block launches, in
        one place, so a refusal costs no machine time. Returns the pool
        reading; raises ``ValueError`` on a refusal."""
        if (self.out_dir / RUN_SUMMARY_NAME).exists():
            raise ValueError(
                f"REFUSE: {self.out_dir / RUN_SUMMARY_NAME} already "
                f"exists; a second run into the same directory would "
                f"overwrite the first run's record")
        if Path(self.grant_state_path).exists():
            raise ValueError(
                f"REFUSE: {self.grant_state_path} exists, the grant has "
                f"ended")
        claims = (Path(self.claims_path) if self.claims_path is not None
                  else self.repo / "CLAIMS.md")
        pool = resolve_pool(arms=self.arms, wall_class=self.wall_class,
                            grant=self.grant, claims_path=claims,
                            date=self.date)
        return pool

    def _refused(self, exc) -> int:
        """A preflight refusal, recorded to its own file. Never to
        ``run_summary.json``: that file is what preflight refuses on
        when it already exists, and writing the refusal there would
        overwrite the record of the run it was protecting."""
        self.record["exit"] = "refused"
        self.record["exit_reason"] = str(exc)
        self.record["exit_code"] = EXIT_REFUSED
        self.record["ended"] = _now_iso()
        write_json(self.out_dir / f"refused_{_stamp(self.clock_fn)}.json",
                   self.record)
        return EXIT_REFUSED

    def _hold_the_box(self):
        """Take the box lock for this run, or return the refusal.

        The hold is taken BEFORE the pool is resolved and before any
        gate, because the point is that nothing else starts while this
        run owns the machine, and a run that resolves its pool first has
        already spent a minute of somebody else's registered hour. The
        dry run holds too: an operator asking whether the run would
        start wants to be told that the box is somebody else's.

        Returns None when the box is ours, otherwise the exit code of a
        recorded refusal."""
        blocks = (max(GRANT_BLOCKS_BY_K.values()) if self.max_blocks is None
                  else int(self.max_blocks))
        held = box_lock.hold(
            owner=self.run_id, kind="forge-run",
            reason=f"{self.grant}, {blocks} blocks on {self.wall_id}",
            minutes=blocks * BLOCK_CEILING_MINUTES,
            path=self.box_lock_path)
        if held is None:
            self.record["box_lock"] = {
                "path": str(self.box_lock_path), "owner": self.run_id,
                "kind": "forge-run", "held": True}
            return None
        self.record["box_lock"] = {
            "path": str(self.box_lock_path), "owner": self.run_id,
            "kind": "forge-run", "held": False,
            "refused_by": box_lock.describe(held)}
        return self._refused(
            "the box is held: " + box_lock.describe(held))

    def run(self) -> int:
        """Hold the box for the whole run, then launch blocks under it.

        The release is in a ``finally`` so that a halt, a raised block
        runner and a stop file all give the box back; the lock also goes
        stale on its own the moment this process exits, so a driver
        killed outright does not leave the box held forever."""
        refusal = self._hold_the_box()
        if refusal is not None:
            return refusal
        try:
            return self._run_blocks()
        finally:
            box_lock.release(path=self.box_lock_path)

    def dry_run(self) -> int:
        """The dry run under the same hold as the real run."""
        refusal = self._hold_the_box()
        if refusal is not None:
            return refusal
        try:
            return self._dry_run_under_the_lock()
        finally:
            box_lock.release(path=self.box_lock_path)

    def _run_blocks(self) -> int:
        try:
            pool = self.preflight()
        except ValueError as exc:
            return self._refused(exc)
        self.record["pool"] = pool
        allowed, per_arm = pool["allowed"], pool["per_arm"]

        spent = self._spent()
        self.record["blocks_spent_at_start"] = spent
        self._event("start", pool=pool, blocks_spent_at_start=spent,
                    stop_file=str(self.stop_file))

        bundle = self.bundle_fn()
        try:
            frozen = frozen_arm_proposals(
                bundle, arms=self.arms, pool=pool["pool"],
                wall_id=self.wall_id, budget=self.budget)
        except ValueError as exc:
            return self._halt("frozen_proposal_refused", detail=str(exc))
        self.record["frozen_proposals"] = {
            self.arms[i].name: {k: v for k, v in f.items()
                                if k != "proposal"}
            for i, f in frozen.items()}
        self._flush()

        max_blocks = (allowed - spent if self.max_blocks is None
                      else min(int(self.max_blocks), allowed - spent))
        if max_blocks <= 0:
            return self._exit_spent("no room under the ceiling at start")

        launched = 0
        refused_streak = 0
        attempt = 0
        void_streak = []
        block_number = spent
        while launched < max_blocks:
            stop = stop_file_reason(self.stop_file)
            if stop is not None:
                self._event("stop_file", detail=stop)
                return self._finish("stopped", stop, EXIT_CLEAN)
            if block_number >= allowed:
                return self._exit_spent("ceiling reached")

            quiet = quiet_gate(loadavg_fn=self.loadavg_fn, ps_fn=self.ps_fn,
                               lock_fn=self.lock_fn,
                               sleep_fn=self.sleep_fn,
                               clock_fn=self.clock_fn,
                               self_pid=os.getpid())
            if not quiet["quiet"]:
                refused_streak += 1
                attempt += 1
                self._event("block_refused_not_quiet",
                            block_number=block_number, detail=quiet)
                if refused_streak >= MAX_REFUSED_BLOCKS:
                    return self._halt("quiet_gate_refused_repeatedly",
                                      refusals=refused_streak,
                                      detail=quiet["reason"])
                continue
            refused_streak = 0

            disk = disk_gate(self.repo, free_gb_fn=self.free_gb_fn)
            if not disk["ok"]:
                return self._halt("disk_floor", detail=disk["reason"])

            arm_index = registry_mod.round_robin_pick(pool["pool"],
                                                      block_number)
            arm_id = self.arms[arm_index].name
            cycle_id = self._cycle_id(block_number, arm_id, attempt)
            self._event("block_start", block_number=block_number,
                        arm_id=arm_id, cycle_id=cycle_id,
                        quiet=quiet["load"])

            try:
                control = self.positive_control(
                    cycle_id=cycle_id, bundle=bundle, arm_index=arm_index,
                    allowed=allowed)
            except Exception as exc:  # noqa: BLE001
                return self._halt("positive_control_raised",
                                  block_number=block_number,
                                  detail=f"{type(exc).__name__}: {exc}")
            if control["exhausted"]:
                return self._exit_spent(
                    "the cycle read the ceiling as spent",
                    stop_reason=control["stop_reason"])
            if control["ceiling_unset"]:
                return self._halt("grant_ceiling_unset",
                                  detail=control["stop_reason"])
            if not control["ok"]:
                void_streak.append(control["stop_reason"]
                                   or "control_not_ok")
                attempt += 1
                self._event("control_void", block_number=block_number,
                            arm_id=arm_id,
                            stop_reason=control["stop_reason"],
                            derived_caught=control["derived_caught"],
                            reported_caught=control["reported_caught"],
                            receipt_source=control["receipt_source"])
                if len(void_streak) >= VOID_BREAKER:
                    return self._halt(
                        "consecutive_void_breaker",
                        stop_reasons=void_streak[-VOID_BREAKER:],
                        breaker=VOID_BREAKER)
                self.sleep_fn(BREAKER_BACKOFF_S)
                continue

            # The arm's own sample number. The rotation is
            # pool[block_number % k], so the arm at position p takes
            # blocks p, p + k, p + 2k, and its sample index is
            # block_number // k + 1 whatever this run started from.
            arm_block_number = block_number // len(pool["pool"]) + 1
            try:
                summary = self.granted_block(
                    cycle_id=cycle_id, arm_index=arm_index,
                    frozen=frozen[arm_index], block_number=block_number,
                    arm_block_number=arm_block_number, allowed=allowed,
                    per_arm=per_arm, control_receipt=control["receipt"])
            except Exception as exc:  # noqa: BLE001
                return self._halt("block_runner_raised",
                                  block_number=block_number,
                                  cycle_id=cycle_id,
                                  detail=f"{type(exc).__name__}: {exc}")
            if summary["exhausted"]:
                self._event("block_refused_ceiling",
                            block_number=block_number,
                            cycle_id=cycle_id,
                            grant_ceiling=summary["grant_ceiling"])
                return self._exit_spent(
                    "the block runner read the ceiling as spent")
            if summary["refused_before_launch"]:
                # Nothing launched and nothing spent, so the block
                # number does not advance and no cycle receipt was
                # written. It counts against the breaker: a shared root
                # that has drifted, or a bank floor that cannot be
                # written, refuses every block the same way and the run
                # should stop rather than work through the grant one
                # refusal at a time.
                void_streak.append(summary["abort_reason"] or "refused")
                attempt += 1
                self._event("block_refused_before_launch",
                            block_number=block_number, cycle_id=cycle_id,
                            abort_reason=summary["abort_reason"])
                if len(void_streak) >= VOID_BREAKER:
                    return self._halt(
                        "consecutive_void_breaker",
                        stop_reasons=void_streak[-VOID_BREAKER:],
                        breaker=VOID_BREAKER)
                self.sleep_fn(BREAKER_BACKOFF_S)
                continue

            self.record["blocks"].append(summary)
            self.record["blocks_launched"] += 1
            launched += 1
            block_number += 1
            attempt = 0
            self._event("block_done", block_number=summary["block_number"],
                        arm_id=arm_id, S=summary["S"],
                        aborted=summary["aborted"])

            if summary["vocabulary_violations"]:
                return self._halt(
                    "ledger_vocabulary_violation",
                    cycle_id=cycle_id,
                    violations=summary["vocabulary_violations"])
            if summary["aborted"]:
                void_streak.append(summary["abort_reason"] or "aborted")
                if len(void_streak) >= VOID_BREAKER:
                    return self._halt("consecutive_void_breaker",
                                      stop_reasons=void_streak[-VOID_BREAKER:],
                                      breaker=VOID_BREAKER)
                self.sleep_fn(BREAKER_BACKOFF_S)
            else:
                void_streak = []

        if self._spent() >= allowed:
            return self._exit_spent("ceiling reached")
        return self._finish("done", "block cap for this run reached",
                            EXIT_CLEAN)

    def _dry_run_under_the_lock(self) -> int:
        """Resolve the pool, build and freeze one proposal per arm,
        probe the gates once, write the record, and launch nothing. Not
        a rehearsal of the loop: it proves the run would start, and the
        two-block rehearsal on a rehearsal anchor is what proves the
        rest. It writes its record under its own name, so a dry run
        does not leave a ``run_summary.json`` that the real run's
        preflight would then refuse on."""
        self.summary_name = "dry_run_summary.json"
        try:
            pool = self.preflight()
        except ValueError as exc:
            return self._refused(exc)
        self.record["pool"] = pool
        self.record["blocks_spent_at_start"] = self._spent()
        bundle = self.bundle_fn()
        try:
            frozen = frozen_arm_proposals(
                bundle, arms=self.arms, pool=pool["pool"],
                wall_id=self.wall_id, budget=self.budget)
        except ValueError as exc:
            return self._halt("frozen_proposal_refused", detail=str(exc))
        self.record["frozen_proposals"] = {
            self.arms[i].name: {k: v for k, v in f.items()
                                if k != "proposal"}
            for i, f in frozen.items()}
        self.record["dry_run"] = {
            "quiet": quiet_gate(loadavg_fn=self.loadavg_fn,
                                ps_fn=self.ps_fn, lock_fn=self.lock_fn,
                                sleep_fn=self.sleep_fn,
                                clock_fn=self.clock_fn, max_wait_s=0.0,
                                self_pid=os.getpid()),
            "disk": disk_gate(self.repo, free_gb_fn=self.free_gb_fn),
            "stop_file": str(self.stop_file),
            "stop_file_present": stop_file_reason(self.stop_file),
            "arm_order": [self.arms[registry_mod.round_robin_pick(
                pool["pool"], n)].name for n in range(pool["allowed"])],
        }
        return self._finish("dry_run", "nothing launched", EXIT_CLEAN)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run FORGE-GRANT-cv_hall-2026-09-08 unattended.")
    p.add_argument("--grant", default=GRANT,
                   help="the grant anchor every plan carries and every "
                        "cycle receipt is counted under")
    p.add_argument("--stop-file", default=None,
                   help="create this file to end the run before the next "
                        "block; defaults to STOP under --out")
    p.add_argument("--out", default=None,
                   help="the run record directory; defaults to "
                        "runs/forge/grant2_unattended_<stamp>")
    p.add_argument("--max-blocks", type=int, default=None,
                   help="cap the blocks THIS invocation launches; never "
                        "raises the grant ceiling, which binds anyway")
    p.add_argument("--dry-run", action="store_true",
                   help="resolve the pool, freeze one proposal per arm, "
                        "probe the gates, launch nothing")
    return p


def main(argv=None, driver_factory=GrantDriver) -> int:
    args = build_parser().parse_args(argv)
    out = (Path(args.out) if args.out
           else REPO / "runs" / "forge"
           / f"grant2_unattended_{_stamp()}")
    driver = driver_factory(out_dir=out, grant=args.grant,
                            stop_file=args.stop_file,
                            max_blocks=args.max_blocks)
    code = driver.dry_run() if args.dry_run else driver.run()
    print(json.dumps({"out": str(out), "exit": driver.record.get("exit"),
                      "exit_reason": driver.record.get("exit_reason"),
                      "blocks_launched": driver.record["blocks_launched"]},
                     indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
