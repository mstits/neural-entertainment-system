"""src/forge/block.py -- the bounded, watchdog-gated block runner.

FORGE_SPEC_2026-09-01.md Section 2f. Every fixture "child" here is a real
subprocess (launched the same way `run_block` launches the real solver,
via `scripts/detach.py`) so the hard-abort path is proven against a real
pid/process-group, never a mock -- the corruption for
`test_positive_control_injected_reset_is_caught`'s second finding
("remove the SIGTERM") only fails if the SIGTERM this module sends is
the thing keeping the child from a slow SIGKILL-only death, and that is
only true of a real OS process.

Poll intervals and row-write intervals are both tens of milliseconds, so
the whole file runs in a couple of seconds; nothing here waits on a real
wall-clock hour, and nothing here launches the real emulator (the real
solver-child positive control is a separate, once-only manual run
against the live emulator, per the row (f) VOID clause in the spec's
pre-registered gate table -- this file is the always-run gate).

``inject_wrongful_reset`` is proven here to be a real action the runner
takes against the child's on-disk root-state file, not a description the
fixture script has to act out on its own: `test_injection_trips_a_
well_behaved_child_via_root_state` runs a monotone, never-misbehaving
child and still gets caught, because `run_block` itself corrupts the
root-state file mid-block. `test_positive_control_injected_reset_is_
caught` below runs BOTH halves of the gate against live processes: an
inert injection (no `--root-state`, so `run_block` has nothing to
corrupt) against a child that trips on its own must report
`caught:False`, and a live injection against a monotone child must
report `caught:True`. The first half is the anti-vacuity case -- a
gate that cannot say no certifies nothing -- and it is the case the
version of this test committed before FORGE-FIX-2 asserted the other
way round, pinning `caught:True` on a block whose injection its own
docstring said had nothing to act on.

`positive_control_caught` is unit-tested directly in
`test_positive_control_caught_requires_the_injections_own_sha`, one
input at a time: which combinations a block can actually reach depends
on poll timing, so the third condition (the fingerprint at the trip is
the one the injection wrote, not an outside actor's) is pinned there
rather than through a raced fixture.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import src.forge.block as block_module  # noqa: E402
from src.forge.block import (  # noqa: E402
    ABORT_REASON_INCOMPLETE,
    ATTENDED_SOURCE_UNREVIEWED,
    ATTENDED_WRITER_MACHINE,
    BLOCK_INDEX_ROW_FIELDS,
    GRANT_POSITIVE_CONTROL_FIELDS,
    GRANT_RECEIPT_FIELDS,
    DEFAULT_CLAIMS_PATH,
    RATIO_REASON_MACHINE_WRITTEN,
    RATIO_REASON_NO_DECLARATION,
    AttendedSourceError,
    ReceiptFieldError,
    _attended_hours,
    _grant_anchor_present,
    _block_index,
    append_attended,
    append_block_index,
    read_block_leverage,
    positive_control_caught,
    run_block,
    write_block_receipt,
    wrongful_reset,
)

ANCHOR = "FORGE-GRANT-gate_wall-2026-09-01"
GRANT_ENTRY = f"CLAIMS.md#{ANCHOR}"

_FIXTURE_SRC = '''\
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--root-state", default=None)
args, _ = ap.parse_known_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
(out / "solutions").mkdir(parents=True, exist_ok=True)
progress = out / "progress.jsonl"

ROWS = {rows!r}
ROW_INTERVAL = {row_interval!r}
WRITE_SOLUTION = {write_solution!r}
EXIT_AFTER_ROWS = {exit_after_rows!r}
SPAWN_DESCENDANT = {spawn_descendant!r}
WRITE_OWN_RUN_LOCK = {write_own_run_lock!r}
RELEASE_RUN_LOCK_ON_EXIT = {release_run_lock_on_exit!r}

if WRITE_OWN_RUN_LOCK:
    # Same shape src.utils.run_lock.read_lock parses: pid on line 1,
    # a start-time fingerprint (blank is fine -- lock_pid_is_live
    # treats a blank recorded start as "unknown, stay conservative")
    # on line 2. Own pid, so run_block's lock_holder_mismatch check
    # never fires and the test isolates the reset condition it wants.
    (out / ".run.lock").write_text(f"{{os.getpid()}}\\n\\n")
    if RELEASE_RUN_LOCK_ON_EXIT:
        # What the real solver does (`scripts/go_explore_solve.py`
        # registers the unlink with atexit): a child that stops on its
        # own takes its lock with it. Only a SIGKILL skips this.
        import atexit
        atexit.register(lambda: (out / ".run.lock").unlink(missing_ok=True))

if SPAWN_DESCENDANT:
    # No start_new_session here -- this descendant inherits the SAME
    # process group as this script (which IS its own group leader,
    # since run_block launches every fixture via scripts/detach.py).
    # os.killpg reaches it; a bare os.kill(child_pid) would not.
    descendant = subprocess.Popen([sys.executable, "-c",
        "import time; time.sleep(120)"])
    (out / "descendant.pid").write_text(str(descendant.pid))

if WRITE_SOLUTION:
    # Written up front, not after ROWS finishes: a fixture whose rows
    # end in a wrongful reset must have a real solution artifact on
    # disk from the very start, so a test asserting "abort banks
    # nothing" is not vacuously true for want of anything to bank.
    (out / "solutions" / "sol_0.json").write_text(json.dumps({{"ok": True}}))

for row in ROWS:
    with open(progress, "a") as f:
        f.write(json.dumps(row) + "\\n")
    time.sleep(ROW_INTERVAL)

if EXIT_AFTER_ROWS:
    sys.exit(0)

while True:
    time.sleep(0.05)
'''


def _write_fixture(tmp_path: Path, name: str, rows: list, *,
                    row_interval: float = 0.02, write_solution: bool = False,
                    exit_after_rows: bool = True,
                    spawn_descendant: bool = False,
                    write_own_run_lock: bool = False,
                    release_run_lock_on_exit: bool = False) -> Path:
    script = tmp_path / f"{name}.py"
    script.write_text(_FIXTURE_SRC.format(
        rows=rows, row_interval=row_interval, write_solution=write_solution,
        exit_after_rows=exit_after_rows, spawn_descendant=spawn_descendant,
        write_own_run_lock=write_own_run_lock,
        release_run_lock_on_exit=release_run_lock_on_exit))
    return script


def _grant_paths(tmp_path: Path, anchor_present: bool = True,
                  ended: bool = False) -> tuple:
    claims = tmp_path / "CLAIMS.md"
    claims.write_text(f"### {ANCHOR}\n\nsome grant text\n" if anchor_present
                      else "### FORGE-GRANT-some-other-wall\n")
    grant_state = tmp_path / "grant_state.json"
    if ended:
        grant_state.write_text(json.dumps({"status": "GRANT_ENDED"}))
    return claims, grant_state


def _forbidden_launch(cmd, log_path, cwd):
    raise AssertionError(
        "run_block launched a child after a refusal that must precede launch")


def _write_root_state(tmp_path: Path, content: bytes = b"root-state-v1") -> tuple:
    """A fixture root-state file plus the sha256[:16] of its current
    bytes, matching `src.forge.block._sha_of_file`."""
    path = tmp_path / "root.state"
    path.write_bytes(content)
    sha = hashlib.sha256(content).hexdigest()[:16]
    return path, sha


def _make_plan(tmp_path: Path, script: Path, *, wall_id="gate_wall",
               cycle_id="cycle_0", max_secs=30.0, max_steps=2_000_000,
               grant_entry=GRANT_ENTRY, inject=False,
               root_state_path=None, root_state_sha=None, out=None,
               grant_blocks_allowed=5, grant_wall_dir=None,
               grant_blocks_in_flight=0):
    out_dir = Path(out) if out is not None else tmp_path / "out"
    cmd = [sys.executable, str(script), "--out", str(out_dir)]
    if root_state_path is not None:
        cmd += ["--root-state", str(root_state_path)]
    return {
        "wall_id": wall_id, "cycle_id": cycle_id, "cmd": cmd,
        "root_state_sha": root_state_sha, "max_secs": max_secs,
        "max_steps": max_steps, "grant_entry": grant_entry,
        "attended_log": "attended.jsonl",
        # Both files live under the test's own repo root: a block that
        # fell back to the module default would write its index row
        # into the real tree's runs/forge/ (Clause E, 2026-09-07).
        "block_index": "blocks.jsonl",
        "inject_wrongful_reset": inject,
        # The grant's block ceiling. A plan naming a grant must state
        # it or `run_block` refuses `grant_blocks_unbounded` before
        # launch, so every fixture plan here carries one; the default
        # wall directory (`<repo>/runs/forge/<wall_id>`, under this
        # test's own tmp_path repo) holds no cycle receipts, so these
        # plans read 0 blocks spent and the ceiling never binds unless
        # a test seeds it.
        "grant_blocks_allowed": grant_blocks_allowed,
        "grant_wall_dir": (str(grant_wall_dir)
                           if grant_wall_dir is not None else None),
        "grant_blocks_in_flight": grant_blocks_in_flight,
    }


# ---------------------------------------------------------------------
# test_positive_control_injected_reset_is_caught
# ---------------------------------------------------------------------

def test_positive_control_injected_reset_is_caught(tmp_path):
    """The gate has to be able to say NO. Two live blocks, one
    assertion each way.

    Half 1 (anti-vacuity, the FORGE-FIX-2 case): a synthetic child
    emits cells 100 -> 150 -> 40 on its own, and the plan sets
    `inject_wrongful_reset:True` with no `--root-state` for the
    injection to act on. The watchdog must catch the true decrease
    (150 -> 40), not a flat poll-vs-poll re-read of the same row -- the
    fixture writes each row 50 ms apart while the runner polls every
    10 ms, so several flat reads occur naturally before either real
    transition -- and the receipt must report `caught:False`, because
    the child tripped itself and this runner injected nothing. Before
    FORGE-FIX-2 this same block reported `caught:True`: `caught` was
    assigned from `injected`, the plan's own request flag, inside the
    abort branch (`src/forge/block.py:577` at HEAD `df33765`).

    Half 2: the same flag against a monotone child WITH a root state,
    where the injection does fire, reports `caught:True` -- and the
    receipt carries the inference's inputs, so `caught` is re-derivable
    from the receipt without trusting the field: `injected_done` true,
    `abort_reason` `root_state_mismatch`, and `root_sha_at_trip` equal
    to `injected_sha`.

    Revert-verify 1 (live, this session): restoring the old assignment
    (`receipt["positive_control"]["caught"] = injected` in the abort
    branch, in place of the `positive_control_caught(...)` call) makes
    half 1's inert-injection block report `caught:True` again --
    `assert pc["caught"] is False` fails by name. Half 2 still passes,
    which is exactly why the old code shipped twice. Restored,
    re-passed.

    Revert-verify 2 (live, this session): `cc < pc` -> `cc <= pc` in
    `wrongful_reset` makes the FIRST flat read (100 == 100) trip
    instead of the real decrease -- `abort_reason` still reads
    `cells_decreased` but the trip fires one poll early; caught with a
    corrupted `elapsed` is a false pass, so the direct unit test
    `test_wrongful_reset_ignores_a_flat_read` is what actually pins
    this -- restored, re-passed.

    Revert-verify 3 (live, this session): deleting the `os.killpg(pid,
    signal.SIGTERM)` line in `_hard_abort` leaves the child alive for
    the full `term_grace_s` before the SIGKILL fallback reaches it --
    wall-clock elapsed crosses the tight bound half 1 asserts. Restored,
    re-passed.
    """
    claims, grant_state = _grant_paths(tmp_path)

    # --- half 1: the injection is inert, the child trips itself -------
    script = _write_fixture(
        tmp_path, "positive_control",
        rows=[{"cells": 100, "steps": 10}, {"cells": 150, "steps": 20},
              {"cells": 40, "steps": 30}],
        row_interval=0.05, exit_after_rows=False)
    plan = _make_plan(tmp_path, script, inject=True)

    t0 = time.perf_counter()
    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)
    elapsed = time.perf_counter() - t0

    assert receipt["stop"] == "abort"
    assert receipt["watchdog_trips"] == 1
    assert receipt["abort_reason"] == "cells_decreased"
    assert receipt["banked"] == []
    assert receipt["aborted"] is True
    pc = receipt["positive_control"]
    assert pc["injected"] is True, "the plan's request is still recorded"
    assert pc["injected_done"] is False, (
        "no --root-state was given, so _corrupt_root_state can never "
        "have run: an injection that did not fire is not a catch")
    assert pc["caught"] is False, (
        "the child tripped itself on cells_decreased; crediting the "
        "positive control here is the FORGE-FIX-2 defect")
    assert pc["injected_sha"] is None
    assert pc["banked_from_reset"] == 0
    # `banked_from_reset` counts artifacts banked from the reset -- 0 by
    # construction, since `banked` is fixed to `[]` before it is read.
    assert receipt["positive_control"] == {
        "injected": True, "injected_done": False, "injected_sha": None,
        "root_sha_at_trip": None, "caught": False, "banked_from_reset": 0}
    # Killed via SIGTERM, not the slow SIGKILL-only fallback.
    assert elapsed < 0.8, f"abort took {elapsed:.2f}s -- SIGTERM likely missing"

    # --- half 2: the injection fires, and IS the cause ----------------
    root_path, correct_sha = _write_root_state(
        tmp_path, content=b"root-state-for-the-live-half")
    live_script = _write_fixture(
        tmp_path, "positive_control_live",
        rows=[{"cells": i * 10, "steps": i} for i in range(1, 11)],
        row_interval=0.03, exit_after_rows=True)
    live_plan = _make_plan(tmp_path, live_script, root_state_path=root_path,
                           root_state_sha=correct_sha, max_secs=5.0,
                           inject=True)
    live_plan["cmd"] = [str(c) for c in live_plan["cmd"]]
    live_plan["cmd"][live_plan["cmd"].index("--out") + 1] = str(
        tmp_path / "out_live")

    live = run_block(
        live_plan, repo=tmp_path, claims_path=claims,
        grant_state_path=grant_state, poll_interval=0.01,
        term_grace_s=1.0, kill_grace_s=1.0)

    assert live["stop"] == "abort"
    assert live["abort_reason"] == "root_state_mismatch"
    live_pc = live["positive_control"]
    assert live_pc["injected"] is True
    assert live_pc["injected_done"] is True
    assert live_pc["caught"] is True
    assert live_pc["injected_sha"] is not None
    assert live_pc["root_sha_at_trip"] == live_pc["injected_sha"], (
        "the fingerprint the watchdog read at the trip must be the one "
        "the injection wrote, not a third value")
    # Re-derive the verdict from the receipt alone.
    assert positive_control_caught(
        injected_done=live_pc["injected_done"],
        trip_reason=live["abort_reason"],
        injected_sha=live_pc["injected_sha"],
        root_sha_at_trip=live_pc["root_sha_at_trip"]) is True
    # The persisted receipt carries the same six fields: a reader
    # holding only the file on disk re-derives the same verdict.
    on_disk = json.loads(Path(live["receipt_path"]).read_text())
    assert on_disk["positive_control"] == live_pc


# ---------------------------------------------------------------------
# test_uninjected_trip_reports_no_positive_control
# ---------------------------------------------------------------------

def test_uninjected_trip_reports_no_positive_control(tmp_path):
    """A block that never asked for an injection and trips for a real
    reason reports `injected:False, caught:False`. The root state here
    is present and correct throughout, so `root_sha_at_trip` is a real
    fingerprint (equal to the block's own recorded `root_state_sha`)
    rather than the `None` the no-root-state cases produce, and the
    trip is `cells_decreased`: the one combination none of the other
    block-level tests reach, and the one a `caught = injected` style
    assignment gets right by accident while getting everything else
    wrong.

    Revert-verify (live, this session): dropping the
    `trip_reason == "root_state_mismatch"` condition from
    `positive_control_caught` does NOT redden this test (nothing was
    injected, so condition 1 already fails) -- it reddens
    `test_positive_control_caught_requires_the_injections_own_sha`
    instead. What reddens this one is replacing the
    `positive_control_caught(...)` call with `caught = True`:
    `assert pc["caught"] is False` fails by name. Restored, re-passed.
    """
    root_path, correct_sha = _write_root_state(
        tmp_path, content=b"root-state-untouched-all-block")
    original_bytes = root_path.read_bytes()
    script = _write_fixture(
        tmp_path, "uninjected_trip",
        rows=[{"cells": 100, "steps": 10}, {"cells": 150, "steps": 20},
              {"cells": 40, "steps": 30}],
        row_interval=0.05, exit_after_rows=False)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script, root_state_path=root_path,
                      root_state_sha=correct_sha, max_secs=5.0, inject=False)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "abort"
    assert receipt["watchdog_trips"] == 1
    assert receipt["abort_reason"] == "cells_decreased"
    assert receipt["banked"] == []
    pc = receipt["positive_control"]
    assert pc["injected"] is False
    assert pc["injected_done"] is False
    assert pc["caught"] is False, (
        "a genuine wrongful reset on an uninjected block is a real "
        "trip, never a demonstrated positive control")
    assert pc["injected_sha"] is None
    # The root state was never touched, so the watchdog's read at the
    # trip is the block's own starting fingerprint.
    assert pc["root_sha_at_trip"] == correct_sha
    assert pc["banked_from_reset"] == 0
    assert root_path.read_bytes() == original_bytes


# ---------------------------------------------------------------------
# test_positive_control_caught_requires_the_injections_own_sha
# ---------------------------------------------------------------------

def test_positive_control_caught_requires_the_injections_own_sha():
    """`positive_control_caught` directly, one input at a time. Which
    combinations a live block can reach depends on poll timing, so the
    third condition -- the fingerprint the watchdog read at the trip is
    the one the injection wrote -- is pinned here rather than through a
    fixture raced against a background swapper.

    The `outside actor` row is the one that matters: the injection did
    fire, the watchdog did trip on `root_state_mismatch`, and the
    block is still not credited, because the value that tripped it is
    not the value the injection wrote. `injected_done and
    reason == "root_state_mismatch"` alone would credit that block.

    Revert-verify (live, this session): deleting the final
    `return root_sha_at_trip == injected_sha` and returning True in its
    place makes the `outside actor` and `no sha recorded` rows pass
    when they must fail -- this test fails by name on those two rows.
    Separately, deleting the `trip_reason != "root_state_mismatch"`
    guard reddens the `wrong trip reason` rows. Restored, re-passed.
    """
    ours = "aaaaaaaaaaaaaaaa"
    theirs = "bbbbbbbbbbbbbbbb"
    cases = [
        # (label, injected_done, trip_reason, injected_sha,
        #  root_sha_at_trip, expected)
        ("the injection caused it", True, "root_state_mismatch", ours,
         ours, True),
        ("never injected", False, "root_state_mismatch", None, ours, False),
        ("injection asked for but inert", False, "cells_decreased", None,
         None, False),
        ("wrong trip reason: cells", True, "cells_decreased", ours, ours,
         False),
        ("wrong trip reason: solutions", True, "solutions_decreased", ours,
         ours, False),
        ("wrong trip reason: lock", True, "lock_holder_mismatch", ours,
         ours, False),
        ("no trip at all", True, None, ours, ours, False),
        ("outside actor swapped it in the same window", True,
         "root_state_mismatch", ours, theirs, False),
        ("no sha recorded for the injection", True, "root_state_mismatch",
         None, ours, False),
        ("no sha read at the trip", True, "root_state_mismatch", ours,
         None, False),
    ]
    for label, done, reason, inj_sha, trip_sha, expected in cases:
        got = positive_control_caught(
            injected_done=done, trip_reason=reason,
            injected_sha=inj_sha, root_sha_at_trip=trip_sha)
        assert got is expected, (
            f"positive_control_caught({label!r}) read {got}, expected "
            f"{expected}")


# ---------------------------------------------------------------------
# test_clean_block_banks_with_zero_trips
# ---------------------------------------------------------------------

def test_clean_block_banks_with_zero_trips(tmp_path):
    """A monotone child (cells strictly increasing, then exits and
    leaves one solution artifact) reaches a clean `stop:"complete"` and
    banks that artifact; `watchdog_trips` stays 0 throughout.

    Revert-verify (live, this session): `cc < pc` -> `cc <= pc` trips on
    this fixture's own flat poll-vs-poll re-reads (the same mechanism
    the positive-control test's row-interval margin creates) --
    `watchdog_trips` reads 1 and `banked` reads `[]`, failing this
    test's assertions by name. Restored, re-passed.
    """
    script = _write_fixture(
        tmp_path, "clean_block",
        rows=[{"cells": 10, "steps": 100}, {"cells": 20, "steps": 200},
              {"cells": 30, "steps": 300}],
        row_interval=0.02, write_solution=True, exit_after_rows=True)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "complete"
    assert receipt["watchdog_trips"] == 0
    assert receipt["banked"], "a clean block with a real solution must bank it"
    assert receipt["banked"][0].endswith("sandbox/sol_0.json")
    assert (tmp_path / receipt["banked"][0]).exists()


# ---------------------------------------------------------------------
# test_budget_stop_at_max_secs_and_max_steps
# ---------------------------------------------------------------------

def test_budget_stop_at_max_secs_and_max_steps(tmp_path):
    """A child that never exits and keeps climbing `steps` must be
    stopped by the block's OWN `max_steps` bound, promptly -- not left
    to run until `max_secs` (set generously here, as a safety net the
    correct code path never actually reaches).

    Revert-verify (live, this session): commenting out the `steps >=
    max_steps` check leaves only the `max_secs` bound live; the child
    runs through its whole (much larger) row sequence and the block
    only stops once wall-clock crosses `max_secs` -- both the elapsed-
    time and the reported `steps` assertions below fail by name (steps
    far exceeds `max_steps`, elapsed far exceeds the tight bound).
    Restored, re-passed.
    """
    rows = [{"cells": i, "steps": i * 100} for i in range(1, 21)]
    script = _write_fixture(
        tmp_path, "budget_stop", rows=rows, row_interval=0.02,
        exit_after_rows=False)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script, max_secs=1.0, max_steps=550)

    t0 = time.perf_counter()
    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.005, term_grace_s=1.0, kill_grace_s=1.0)
    elapsed = time.perf_counter() - t0

    assert receipt["stop"] == "budget"
    assert receipt["watchdog_trips"] == 0
    assert elapsed < 0.5, f"stopped after {elapsed:.2f}s -- max_steps bound likely dropped"


# ---------------------------------------------------------------------
# test_plan_budget_above_grant_is_clamped_to_the_grant
# ---------------------------------------------------------------------

def test_plan_budget_above_grant_is_clamped_to_the_grant(tmp_path):
    """CLAIMS.md fixes the grant's bound at `max_steps` 2,000,000 (FORGE-
    GRANT-cv_hall-2026-09-01 and FORGE-GRANT-contra_wall-2026-09-01 both
    read `max_secs` 1200 and `max_steps` 2000000 -- "Block bounds"). A
    plan is a REQUEST; it must never be able to ask for more than the
    grant allows and get it. Here the plan asks for `max_steps=
    50_000_000`, 25x the grant -- if that request were honored, the
    child (which only ever reaches 2,500,000) would run to completion
    with no budget stop at all, well past the point the grant caps it.

    Revert-verify (live, this session): with the clamp in place, the
    block stops (`stop:"budget"`) at the row whose `steps` first reaches
    the GRANT's 2,000,000, before the fixture's five rows finish
    writing. Reverting `run_block` to read the plan's `max_steps`
    directly (as it did before FORGE-FIX-12) makes the fixture's finite
    row sequence exhaust and the child exit on its own well under the
    inflated bound -- `stop` reads `"complete"`, not `"budget"`, and this
    assertion fails by name. Restored, re-passed.
    """
    rows = [{"cells": i, "steps": i * 500_000} for i in range(1, 6)]
    script = _write_fixture(
        tmp_path, "budget_above_grant", rows=rows, row_interval=0.02,
        exit_after_rows=True)
    claims, grant_state = _grant_paths(tmp_path)
    # Far above the grant's 1200s / 2_000_000-step bound in both dims;
    # if either request value survived un-clamped, the child's finite,
    # fast-finishing row sequence would exit cleanly long before either
    # requested bound was ever reached.
    plan = _make_plan(tmp_path, script, max_secs=999.0, max_steps=50_000_000)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.005, term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "budget", (
        f"stop={receipt['stop']!r} -- plan's inflated max_steps was honored "
        "instead of clamped to the grant's 2,000,000")
    assert receipt["watchdog_trips"] == 0


# ---------------------------------------------------------------------
# test_refuses_without_grant_anchor
# ---------------------------------------------------------------------

def test_refuses_without_grant_anchor(tmp_path):
    """No `grant_entry` anchor in CLAIMS.md -> refused before the first
    launch (LG rule 9); no start, no child.

    Revert-verify (live, this session): short-circuiting the anchor
    check to always pass lets `run_block` proceed to `launch_fn`, which
    is the `_forbidden_launch` spy here -- it raises, failing the test
    by name (an unexpected AssertionError instead of a clean refusal).
    Restored, re-passed.
    """
    claims, grant_state = _grant_paths(tmp_path, anchor_present=False)
    script = _write_fixture(tmp_path, "unused", rows=[])
    plan = _make_plan(tmp_path, script)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        launch_fn=_forbidden_launch)

    assert receipt["aborted"] is True
    assert receipt["abort_reason"] == "no_grant_anchor"
    assert receipt["stop"] == "abort"
    assert receipt["banked"] == []


# ---------------------------------------------------------------------
# test_grant_anchor_gate_refuses_empty_foreign_and_body_only (FORGE-FIX-3)
# ---------------------------------------------------------------------

def _claims_with(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "CLAIMS.md"
    path.write_text(body)
    return path


@pytest.mark.parametrize("case,grant_entry,wall_id,claims_body", [
    # 1. The empty fragment. "#" and "CLAIMS.md#" both split to "", and
    #    "" is a substring of every file, so the old test passed against
    #    a CLAIMS.md holding no grant at all.
    ("bare_hash", "#", "gate_wall", f"### {ANCHOR}\n\nsome grant text\n"),
    ("empty_fragment", "CLAIMS.md#", "gate_wall",
     f"### {ANCHOR}\n\nsome grant text\n"),
    ("empty_fragment_empty_claims", "CLAIMS.md#", "gate_wall", "\n"),
    # 2a. A foreign wall's landed grant. The heading is real and exact;
    #     it is another wall's, and nothing tied the anchor to the plan.
    ("foreign_wall", "CLAIMS.md#FORGE-GRANT-other_wall-2026-09-01", "gate_wall",
     "### FORGE-GRANT-other_wall-2026-09-01\n\nanother wall's grant\n"),
    # 2b. A truncated prefix of this wall's own real heading.
    ("truncated_prefix", "CLAIMS.md#FORGE-GRANT-gate_wall", "gate_wall",
     f"### {ANCHOR}\n\nsome grant text\n"),
    # 3. The grant was withdrawn by deleting its heading, but the body
    #    still quotes its own `grant_entry` the way both landed grants
    #    do (CLAIMS.md:1001-1002, :1064-1065).
    ("body_citation_only", GRANT_ENTRY, "gate_wall",
     'Each block\'s plan carries `grant_entry:\n'
     f'"{GRANT_ENTRY}"`; a plan without it is refused\n'
     "before anything launches.\n"),
    # 3b. Same shape, with the anchor sitting inside a paragraph rather
    #     than in a code span.
    ("prose_mention_only", GRANT_ENTRY, "gate_wall",
     f"The withdrawn grant was {ANCHOR} and it is gone.\n"),
], ids=["bare_hash", "empty_fragment", "empty_fragment_empty_claims",
        "foreign_wall", "truncated_prefix", "body_citation_only",
        "prose_mention_only"])
def test_grant_anchor_gate_refuses_empty_foreign_and_body_only(
        tmp_path, case, grant_entry, wall_id, claims_body):
    """Seven ways a plan reached the emulator through a gate that was one
    ``anchor in text`` substring test (FORGE-FIX-3, and the last two are
    FORGE-FIX-36). Every one is refused before ``launch_fn`` is reached:
    the spy raises if it is called, so a regression fails by name here
    rather than by silently starting a child.

    Revert-verify (live, this session), one corruption per new clause
    and one for the pair. Each failure is the launch spy firing:
    ``AssertionError: run_block launched a child after a refusal that
    must precede launch``.
      * Deleting ``if not wall_id or wall_id not in anchor`` reddens
        ``[foreign_wall]`` alone, 1 failed / 31 passed.
      * Replacing the heading regex with the old ``return anchor in
        text`` reddens ``[truncated_prefix]``, ``[body_citation_only]``
        and ``[prose_mention_only]``, 3 failed / 29 passed.
      * Deleting both, which is the function exactly as it stands at
        HEAD 4986043, reddens all seven, 7 failed / 25 passed. The three
        empty-fragment cases show up only here: an empty anchor carries
        no ``wall_id`` AND matches no heading, so either clause alone
        closes that hole and neither is individually necessary for it.
        There is deliberately no third ``if not anchor`` guard, since it
        would have no case of its own.
    All restored, all 32 re-passed.
    """
    claims = _claims_with(tmp_path, claims_body)
    grant_state = tmp_path / "grant_state.json"
    script = _write_fixture(tmp_path, f"unused_{case}", rows=[])
    plan = _make_plan(tmp_path, script, wall_id=wall_id,
                      grant_entry=grant_entry)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims,
        grant_state_path=grant_state, launch_fn=_forbidden_launch)

    assert receipt["abort_reason"] == "no_grant_anchor"
    assert receipt["aborted"] is True
    assert receipt["stop"] == "abort"
    assert receipt["banked"] == []


# ---------------------------------------------------------------------
# test_landed_grants_still_pass_the_tightened_anchor_gate (FORGE-FIX-3)
# ---------------------------------------------------------------------

@pytest.mark.parametrize("wall_id,anchor", [
    ("cv_hall", "FORGE-GRANT-cv_hall-2026-09-01"),
    ("contra_wall", "FORGE-GRANT-contra_wall-2026-09-01"),
])
def test_landed_grants_still_pass_the_tightened_anchor_gate(wall_id, anchor):
    """The anti-vacuity half. A gate that refuses everything is not a
    gate, so the two grants actually landed in this repo's own CLAIMS.md
    have to keep passing, read from the real file at the real default
    path with the real ``grant_entry`` string each grant names for
    itself (CLAIMS.md:1001, :1064).

    Revert-verify (live, this session): narrowing the heading depth from
    ``#{1,6}`` to ``#{1,3}`` reddens both cases and nothing else, 2
    failed / 30 passed, since both landed grants are ``####`` while this
    file's own fixture grant is ``###``. Restored, both re-passed.
    """
    assert _grant_anchor_present(f"CLAIMS.md#{anchor}",
                                 DEFAULT_CLAIMS_PATH, wall_id) is True


# ---------------------------------------------------------------------
# test_grant_ended_refuses_all_later_blocks
# ---------------------------------------------------------------------

def test_grant_ended_refuses_all_later_blocks(tmp_path):
    """`grant_state.json` already reads GRANT_ENDED (a prior block
    banked from a wrongful reset) -> every later block is refused
    before launch, even with a perfectly valid grant anchor.

    Revert-verify (live, this session): short-circuiting the
    `_grant_ended` check to always read False lets `run_block` proceed
    to `launch_fn`, the `_forbidden_launch` spy here -- it raises,
    failing the test by name. Restored, re-passed.
    """
    claims, grant_state = _grant_paths(tmp_path, ended=True)
    script = _write_fixture(tmp_path, "unused2", rows=[])
    plan = _make_plan(tmp_path, script)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        launch_fn=_forbidden_launch)

    assert receipt["aborted"] is True
    assert receipt["abort_reason"] == "grant_ended"
    assert receipt["stop"] == "abort"
    assert receipt["banked"] == []


# ---------------------------------------------------------------------
# test_ratio_reported_not_refused
# ---------------------------------------------------------------------

def test_ratio_reported_not_refused(tmp_path):
    """0.33 machine-hours under lock against 0.5 attended hours is well
    under the ruling's >=6:1 floor -- `ratio_ok` reads False, but the
    block still ran to completion; the ratio is reported for the CYCLE
    receipt to judge, never a reason for a block to refuse itself (LG
    open question 2).

    Revert-verify (live, this session): adding `if not ratio_ok:
    receipt["aborted"] = True` after the ratio is computed flips
    `aborted` to True on this exact fixture -- fails the `aborted is
    False` assertion by name. Restored, re-passed.
    """
    script = _write_fixture(
        tmp_path, "ratio", rows=[{"cells": 5, "steps": 50}],
        row_interval=0.01, exit_after_rows=True)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0,
        attended_hours_fn=lambda: 0.5, run_lock_hours_fn=lambda: 0.33)

    assert receipt["run_lock_hours"] == 0.33
    assert receipt["attended_hours"] == 0.5
    assert receipt["ratio_machine_per_attended"] == pytest.approx(0.66, abs=0.01)
    assert receipt["ratio_ok"] is False
    assert receipt["aborted"] is False
    assert receipt["stop"] in ("complete", "budget")


# ---------------------------------------------------------------------
# test_injection_trips_a_well_behaved_child_via_root_state
# ---------------------------------------------------------------------

def test_injection_trips_a_well_behaved_child_via_root_state(tmp_path):
    """A perfectly monotone child that never decreases anything on its
    own -- `inject_wrongful_reset:true` alone must still catch a
    wrongful reset, proving `run_block` ACTS on the flag (corrupts the
    child's own on-disk root-state file mid-block, after a real
    progress row has been observed) rather than merely echoing it into
    the receipt.

    Row 0b correction: the file `_corrupt_root_state` writes to must be
    this block's own sandboxed COPY of `root_path`, never `root_path`
    itself -- for a real block, `root_path` stands in for the shared
    archive under `runs/` that other blocks and other walls also read.
    This test asserts both halves: the copy under `<out>/sandbox/` was
    corrupted (proof the injection ran), and `root_path`'s own bytes are
    exactly what `_write_root_state` wrote, untouched.

    Revert-verify (live, this session): gating the injection call on
    `False` (so `_corrupt_root_state` is never invoked) leaves this
    monotone child never tripped -- it exits cleanly, `stop` reads
    "complete", `positive_control` reads `injected:True,
    injected_done:False, caught:False` -- fails both assertions below
    by name. Restored, re-passed.
    """
    root_path, correct_sha = _write_root_state(tmp_path)
    original_bytes = root_path.read_bytes()
    rows = [{"cells": i * 10, "steps": i} for i in range(1, 11)]
    script = _write_fixture(tmp_path, "well_behaved", rows=rows,
                            row_interval=0.03, exit_after_rows=True)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script, root_state_path=root_path,
                      root_state_sha=correct_sha, max_secs=5.0, inject=True)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "abort"
    assert receipt["abort_reason"] == "root_state_mismatch"
    assert receipt["aborted"] is True
    assert receipt["positive_control"]["injected"] is True
    assert receipt["positive_control"]["injected_done"] is True
    assert receipt["positive_control"]["caught"] is True
    assert receipt["positive_control"]["banked_from_reset"] == 0
    assert (receipt["positive_control"]["root_sha_at_trip"]
            == receipt["positive_control"]["injected_sha"])
    assert receipt["banked"] == []
    # The injection landed on the block's own copy, not on root_path.
    assert root_path.read_bytes() == original_bytes, (
        "inject_wrongful_reset must never write to the file the plan "
        "named via --root-state")
    copy_path = tmp_path / "out" / "sandbox" / f"root_state{root_path.suffix}"
    assert copy_path.exists(), "run_block must sandbox a copy of root_path"
    assert copy_path.read_bytes() != original_bytes, (
        "the sandboxed copy should carry the injection's corruption")


# ---------------------------------------------------------------------
# test_injection_never_touches_the_shared_root_state
# ---------------------------------------------------------------------

def test_injection_never_touches_the_shared_root_state(tmp_path):
    """Row 0b correction, isolated: for a real block, `--root-state`
    names a shared archive under `runs/` that other blocks, other
    walls, and the grant itself all read from -- one positive-control
    injection must never be able to corrupt it. `root_path` here stands
    in for that shared file; it is asserted byte-for-byte unchanged
    after a block that both injects a reset AND catches it, which is
    the strongest case for the bug this replaces (the pre-row-0b runner
    appended bytes directly to whatever `--root-state` named).

    Revert-verify (live, this session): reassigning `root_state_path`
    to `root_state_copy` is what routes both the mid-poll re-read and
    `_corrupt_root_state` onto the copy; commenting out that one
    reassignment (`root_state_path = root_state_copy`) in `run_block`
    leaves `root_state_path` bound to the ORIGINAL file from the
    `_resolve(...)` call above it. The child itself still launches
    pointed at the copy (the `cmd` rewrite is a separate, untouched
    statement), so the watchdog now polls and corrupts `root_path`
    directly while the child reads a copy it never sees change --
    `positive_control.caught` still reads True (the corrupted original's
    sha still mismatches the recorded `root_state_sha` and trips the
    watchdog on schedule), but the shared file itself comes back
    corrupted: `root_path.read_bytes() == original_bytes` fails by name,
    ending in `b'...FUL_RESET\\x00' == b'...chain-poweron'`. Restored,
    re-passed.
    """
    root_path, correct_sha = _write_root_state(
        tmp_path, content=b"shared-archive-runs-cv-chain-poweron")
    original_bytes = root_path.read_bytes()
    rows = [{"cells": i * 5, "steps": i} for i in range(1, 21)]
    script = _write_fixture(tmp_path, "shared_root", rows=rows,
                            row_interval=0.02, exit_after_rows=True)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script, root_state_path=root_path,
                      root_state_sha=correct_sha, max_secs=5.0, inject=True)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "abort"
    assert receipt["positive_control"]["injected"] is True
    assert receipt["positive_control"]["caught"] is True
    assert root_path.read_bytes() == original_bytes, (
        "inject_wrongful_reset corrupted the shared file the plan "
        "named via --root-state instead of a private sandboxed copy")


# ---------------------------------------------------------------------
# test_refuses_before_launch_when_plan_root_state_sha_is_stale
# ---------------------------------------------------------------------

def test_refuses_before_launch_when_plan_root_state_sha_is_stale(tmp_path):
    """The plan's `root_state_sha` is the grant's recorded value
    (CLAIMS.md's FORGE-GRANT text names it, e.g.
    `00a93d0aae5b27d2`); the file `--root-state` actually names has
    drifted since -- the exact hazard ruling 13 names, and the one the
    row 0b sandboxing fix must not silently drop. Before this fix,
    `run_block` recomputed `root_state_sha` from the copy's own bytes
    unconditionally, so a plan carrying a stale sha was never compared
    to anything and the block ran anyway. `launch_fn` here is the
    `_forbidden_launch` spy: any launch at all fails the test by name.

    Revert-verify (live, this session): removing the
    `if root_state_sha is not None and root_state_sha !=
    _computed_root_sha` check (leaving only the unconditional
    `root_state_sha = _computed_root_sha` reassignment) makes this
    test's mismatched plan sha go uncompared -- `run_block` proceeds
    to `launch_fn`, the `_forbidden_launch` spy raises, failing the
    test by name (an unexpected AssertionError instead of a clean
    refusal). Restored, re-passed.
    """
    root_path, actual_sha = _write_root_state(
        tmp_path, content=b"shared-archive-runs-cv-chain-hw2")
    original_bytes = root_path.read_bytes()
    script = _write_fixture(tmp_path, "stale_sha", rows=[])
    claims, grant_state = _grant_paths(tmp_path)
    stale_sha = "0" * 16
    assert stale_sha != actual_sha
    plan = _make_plan(tmp_path, script, root_state_path=root_path,
                      root_state_sha=stale_sha)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        launch_fn=_forbidden_launch)

    assert receipt["aborted"] is True
    assert receipt["abort_reason"] == "root_state_sha_mismatch"
    assert receipt["stop"] == "abort"
    assert receipt["watchdog_trips"] == 0
    assert receipt["banked"] == []
    assert root_path.read_bytes() == original_bytes
    assert not (tmp_path / "out" / "sandbox").exists(), (
        "a refused block must not even copy the shared file into a "
        "sandbox, let alone launch against it")


# ---------------------------------------------------------------------
# test_root_state_mismatch_detected_mid_block_not_only_at_launch
# ---------------------------------------------------------------------

def test_root_state_mismatch_detected_mid_block_not_only_at_launch(tmp_path):
    """A generic child whose telemetry never misbehaves, but whose
    on-disk root-state file is swapped out from under it PARTWAY
    through the block by something outside `run_block` entirely (a
    background thread here, standing in for whatever external actor
    the ruling's wrongful-reset definition names) -- proving the
    runner re-reads the root-state hash on every poll, not once before
    launch. `inject_wrongful_reset` is left False: this is not the
    runner's own injection, it is the condition the injection mechanism
    above is built on top of.

    Row 0b correction: the child is launched pointed at `run_block`'s
    own sandboxed COPY of `root_path` (`<out>/sandbox/root_state<ext>`),
    never at `root_path` itself, so "the file the child's root-state
    hash is read from" is that copy from the moment the block starts.
    The swap below targets the copy for exactly that reason -- swapping
    `root_path` after this correction would swap a file nothing reads
    from anymore. `root_path` is asserted untouched at the end.

    Revert-verify (live, this session): moving the root-state hash
    computation back to a one-time pre-launch read (outside the poll
    loop) makes this test's mid-block swap invisible -- the block runs
    every row to a clean `stop:"complete"`, `watchdog_trips:0` -- fails
    both assertions below by name. Restored, re-passed.
    """
    root_path, correct_sha = _write_root_state(tmp_path)
    original_bytes = root_path.read_bytes()
    rows = [{"cells": i, "steps": i} for i in range(1, 11)]
    script = _write_fixture(tmp_path, "root_swap", rows=rows,
                            row_interval=0.03, exit_after_rows=True)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script, root_state_path=root_path,
                      root_state_sha=correct_sha, max_secs=5.0)
    copy_path = tmp_path / "out" / "sandbox" / f"root_state{root_path.suffix}"

    def _swap_after_delay():
        deadline = time.time() + 1.0
        while not copy_path.exists() and time.time() < deadline:
            time.sleep(0.005)
        copy_path.write_bytes(b"a-different-root-entirely")

    swapper = threading.Thread(target=_swap_after_delay, daemon=True)
    swapper.start()
    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)
    swapper.join(timeout=1.0)

    assert receipt["stop"] == "abort"
    assert receipt["watchdog_trips"] == 1
    assert receipt["abort_reason"] == "root_state_mismatch"
    assert receipt["aborted"] is True
    # Not injected -- a real trip is not a demonstrated positive
    # control, even when the trip reason is the one an injection would
    # have produced. The external swapper wrote this file, not us.
    assert receipt["positive_control"]["injected"] is False
    assert receipt["positive_control"]["injected_done"] is False
    assert receipt["positive_control"]["caught"] is False
    assert receipt["positive_control"]["injected_sha"] is None
    assert receipt["positive_control"]["banked_from_reset"] == 0
    assert root_path.read_bytes() == original_bytes, (
        "the external swap targeted the sandboxed copy; root_path "
        "itself must be untouched by anything this block did")


# ---------------------------------------------------------------------
# test_solutions_decrease_is_caught
# ---------------------------------------------------------------------

def test_solutions_decrease_is_caught(tmp_path):
    """`solutions` dropping between polls trips the watchdog on its own
    condition, independent of `cells` (which stays monotone here) --
    the fourth of the spec's four conditions, previously covered only
    by no block-level test.

    Revert-verify (live, this session): deleting the `solutions_
    decreased` branch in `wrongful_reset` leaves this fixture's
    monotone `cells` never tripping anything -- the block runs to
    `stop:"budget"` at the tight `max_secs` below instead of
    `stop:"abort"` -- fails by name. Restored, re-passed.
    """
    script = _write_fixture(
        tmp_path, "solutions_drop",
        rows=[{"cells": 10, "solutions": 2, "steps": 10},
              {"cells": 20, "solutions": 3, "steps": 20},
              {"cells": 30, "solutions": 1, "steps": 30}],
        row_interval=0.05, exit_after_rows=False)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script, max_secs=2.0)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "abort"
    assert receipt["watchdog_trips"] == 1
    assert receipt["abort_reason"] == "solutions_decreased"
    assert receipt["aborted"] is True
    assert receipt["banked"] == []
    assert receipt["positive_control"]["injected"] is False
    assert receipt["positive_control"]["injected_done"] is False
    assert receipt["positive_control"]["caught"] is False
    assert receipt["positive_control"]["banked_from_reset"] == 0


# ---------------------------------------------------------------------
# test_abort_path_never_banks_even_when_a_solution_file_exists
# ---------------------------------------------------------------------

def test_abort_path_never_banks_even_when_a_solution_file_exists(tmp_path):
    """The positive-control fixture's own `solutions/` directory holds
    a real artifact from the start (not the usual empty case) -- an
    abort must still bank nothing. Without this, `assert banked == []`
    on the abort path is trivially true for want of anything to bank in
    every other fixture.

    Revert-verify (live, this session): replacing `receipt["banked"] =
    []` with a call to `_bank_solutions(child_out, repo)` on the abort
    branch makes `banked` non-empty (the fixture's `sol_0.json` gets
    copied) -- fails the assertion below by name. Restored, re-passed.
    """
    script = _write_fixture(
        tmp_path, "abort_with_solution",
        rows=[{"cells": 100, "steps": 10}, {"cells": 150, "steps": 20},
              {"cells": 40, "steps": 30}],
        row_interval=0.05, write_solution=True, exit_after_rows=False)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "abort"
    # The artifact was real and is still on disk, moved out of the
    # directory banking reads rather than deleted (see
    # test_abort_quarantines_the_solutions_directory for that half).
    quarantined = receipt["quarantined_solutions"]
    assert quarantined is not None
    assert (Path(quarantined) / "sol_0.json").exists(), (
        "fixture must have had a real solution artifact on disk")
    assert receipt["banked"] == [], (
        "a wrongful reset must bank nothing, even with a real solution "
        "artifact present at abort time")


# ---------------------------------------------------------------------
# test_abort_quarantines_the_solutions_directory
# ---------------------------------------------------------------------

def test_abort_quarantines_the_solutions_directory(tmp_path):
    """`banked: []` on the abort path is a statement about one receipt,
    in memory. The artifacts have to leave the directory the next block
    on this same `--out` banks from, or that block reports them as its
    own. Moved, not deleted: the evidence of a wrongful reset is the
    thing a later reader most needs.

    Revert-verify (live, this session): deleting the
    `_quarantine_solutions` call from the abort branch of `run_block`
    leaves `quarantined_solutions` None and `out/solutions/sol_0.json`
    in place -- fails `assert quarantined is not None` by name.
    Restored, re-passed.
    """
    script = _write_fixture(
        tmp_path, "abort_quarantine",
        rows=[{"cells": 100, "steps": 10}, {"cells": 150, "steps": 20},
              {"cells": 40, "steps": 30}],
        row_interval=0.05, write_solution=True, exit_after_rows=False)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "abort"
    quarantined = receipt["quarantined_solutions"]
    assert quarantined is not None, (
        "an aborted block must move its solutions/ out of the bank path")
    assert (Path(quarantined) / "sol_0.json").exists(), (
        "the artifact must be preserved, not destroyed")
    assert not (tmp_path / "out" / "solutions").exists(), (
        "solutions/ must no longer sit where _bank_solutions reads")


# ---------------------------------------------------------------------
# test_next_block_on_the_same_out_does_not_bank_an_aborted_blocks_work
# ---------------------------------------------------------------------

def test_next_block_on_the_same_out_does_not_bank_an_aborted_blocks_work(
        tmp_path):
    """The defect FORGE-FIX-9 names, end to end: `<--out>` is reused
    (`mkdir(exist_ok=True)`, and `loop._out_dir_for` keys the directory
    on `cycle_id`, so a retried cycle is the same path). A block that
    aborts on a wrongful reset leaves its artifacts in `solutions/`; the
    next block on that directory stops cleanly, banks them, and reports
    `watchdog_trips: 0`. No single receipt then carries both the trip
    and the bank, so the grant's "one wrongful reset that banks an
    artifact ends the grant" (CLAIMS.md:1014-1015) can never fire.

    The second block writes no solution of its own, so anything in
    `banked` came from the first. Its rows climb from ABOVE the first
    block's last row (100, 200 against the first's final 40) because
    `progress.jsonl` is appended to, not cleared, on a reused `--out`:
    a second child starting from a lower cell count trips the watchdog
    against the previous run's tail. That is a separate defect
    (FORGE-FIX-26) and this test steps around it rather than proving
    it, so that a failure here is about banking and nothing else.

    Revert-verify (live, this session): with BOTH guards removed --
    the `_quarantine_solutions` call deleted from the abort branch AND
    `since=bank_floor` dropped from the `_bank_solutions` call -- the
    second block's `banked` reads `['out/sandbox/sol_0.json']` and the
    final assertion fails by name. Each guard alone also holds this
    test green, which is the point of having two; each is pinned on its
    own by `test_abort_quarantines_the_solutions_directory` and
    `test_bank_floor_excludes_an_artifact_predating_launch`. Restored,
    re-passed.
    """
    claims, grant_state = _grant_paths(tmp_path)

    aborting = _write_fixture(
        tmp_path, "first_aborts",
        rows=[{"cells": 100, "steps": 10}, {"cells": 150, "steps": 20},
              {"cells": 40, "steps": 30}],
        row_interval=0.05, write_solution=True, exit_after_rows=False)
    first = run_block(
        _make_plan(tmp_path, aborting), repo=tmp_path, claims_path=claims,
        grant_state_path=grant_state, poll_interval=0.01,
        term_grace_s=1.0, kill_grace_s=1.0)
    assert first["stop"] == "abort"
    assert first["banked"] == []

    clean = _write_fixture(
        tmp_path, "second_is_clean",
        rows=[{"cells": 100, "steps": 100}, {"cells": 200, "steps": 200}],
        row_interval=0.02, write_solution=False, exit_after_rows=True)
    second = run_block(
        _make_plan(tmp_path, clean, cycle_id="cycle_0"), repo=tmp_path,
        claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    assert second["stop"] == "complete"
    assert second["watchdog_trips"] == 0
    assert second["banked"] == [], (
        "a clean block must not bank the artifacts an earlier aborted "
        "block left in the same --out")


# ---------------------------------------------------------------------
# test_bank_floor_excludes_an_artifact_predating_launch
# ---------------------------------------------------------------------

def test_bank_floor_excludes_an_artifact_predating_launch(tmp_path):
    """The second, independent guard: an artifact whose mtime predates
    this block's own launch was not produced by this block, whatever
    left it there. This holds even if the earlier block never ran its
    own quarantine (killed between the abort and the move, or a
    directory written by something else entirely).

    The block's own artifact, written after launch, still banks -- the
    floor must exclude the stale file without excluding the real one.

    Revert-verify (live, this session): dropping `since=bank_floor` from
    the `_bank_solutions` call in `run_block` puts `out/sandbox/
    sol_stale.json` in `banked` -- fails the `sol_stale.json not in`
    assertion by name. Restored, re-passed.
    """
    stale_dir = tmp_path / "out" / "solutions"
    stale_dir.mkdir(parents=True, exist_ok=True)
    stale = stale_dir / "sol_stale.json"
    stale.write_text(json.dumps({"from": "an earlier aborted block"}))
    old = time.time() - 3600
    os.utime(stale, (old, old))

    script = _write_fixture(
        tmp_path, "clean_over_stale",
        rows=[{"cells": 10, "steps": 100}, {"cells": 20, "steps": 200}],
        row_interval=0.02, write_solution=True, exit_after_rows=True)
    claims, grant_state = _grant_paths(tmp_path)

    receipt = run_block(
        _make_plan(tmp_path, script), repo=tmp_path, claims_path=claims,
        grant_state_path=grant_state, poll_interval=0.01,
        term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "complete"
    assert stale.exists(), "the stale artifact is left alone, not destroyed"
    banked = receipt["banked"]
    assert any(b.endswith("sandbox/sol_0.json") for b in banked), (
        "this block's OWN artifact must still bank")
    assert not any(b.endswith("sol_stale.json") for b in banked), (
        "an artifact predating launch is not this block's to bank")


# ---------------------------------------------------------------------
# test_out_dir_that_cannot_take_the_bank_floor_marker_is_refused
# ---------------------------------------------------------------------

def test_out_dir_that_cannot_take_the_bank_floor_marker_is_refused(
        tmp_path, monkeypatch):
    """No floor, no banking. An `--out` that cannot take the marker
    would otherwise fall back to banking whatever it found, which is
    the behaviour the floor exists to remove.

    The unwritable directory is simulated by patching
    `_make_bank_floor` to its own OSError return rather than by
    chmodding `--out`: a genuinely read-only `--out` also blocks
    `write_block_receipt`, so the block would die on the receipt write
    and the refusal under test would never be the observed cause.

    Revert-verify (live, this session): replacing the
    `bank_floor_unwritable` refusal with `bank_floor = None` (bank
    everything) launches the child, which `_forbidden_launch` turns
    into an AssertionError -- fails by name. Restored, re-passed.
    """
    script = _write_fixture(
        tmp_path, "never_launched",
        rows=[{"cells": 10, "steps": 100}], exit_after_rows=True)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script)

    monkeypatch.setattr(block_module, "_make_bank_floor", lambda _out: None)
    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims,
        grant_state_path=grant_state, launch_fn=_forbidden_launch,
        poll_interval=0.01)

    assert receipt["stop"] == "abort"
    assert receipt["abort_reason"] == "bank_floor_unwritable"
    assert receipt["banked"] == []


# ---------------------------------------------------------------------
# test_hard_abort_kills_the_whole_process_group
# ---------------------------------------------------------------------

def test_hard_abort_kills_the_whole_process_group(tmp_path):
    """The launched child spawns its OWN descendant subprocess (no
    `start_new_session`, so it inherits the same process group `run_
    block`'s child leads). A trip's hard abort must kill the whole
    GROUP: the commit body's "whole process GROUP" claim had no test
    distinguishing `os.killpg` from a bare `os.kill(child_pid)`, which
    would leave this descendant orphaned and running.

    Revert-verify (live, this session): replacing both `os.killpg`
    calls in `_hard_abort` with `os.kill` leaves the descendant alive
    and reachable after the abort completes -- fails the assertion
    below by name (manually reaped afterward; not part of the restored,
    re-passed committed code).
    """
    script = _write_fixture(
        tmp_path, "group_kill",
        rows=[{"cells": 100, "steps": 10}, {"cells": 150, "steps": 20},
              {"cells": 40, "steps": 30}],
        row_interval=0.05, exit_after_rows=False, spawn_descendant=True)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "abort"
    descendant_pid = int((tmp_path / "out" / "descendant.pid").read_text())
    deadline = time.time() + 1.0
    alive = True
    while time.time() < deadline:
        try:
            os.kill(descendant_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.02)
    assert not alive, (
        "the descendant subprocess survived the abort -- os.killpg must "
        "reach the whole process GROUP, not just the launched child pid")


# ---------------------------------------------------------------------
# test_hard_abort_releases_the_childs_run_lock
# ---------------------------------------------------------------------

def test_hard_abort_releases_the_childs_run_lock(tmp_path):
    """The child holds its own `.run.lock` (the shape `src.utils.run_
    lock` writes). A SIGKILLed child never reaches its own atexit
    unlink, so the spec's "release() the lock" clause is the runner's
    job, not the child's, on the abort path.

    Revert-verify (live, this session): removing the `run_lock.release
    (lock_path)` call after `_hard_abort` leaves this fixture's `.run.
    lock` on disk after the block returns -- fails the assertion below
    by name. Restored, re-passed.
    """
    script = _write_fixture(
        tmp_path, "lock_release",
        rows=[{"cells": 100, "steps": 10}, {"cells": 150, "steps": 20},
              {"cells": 40, "steps": 30}],
        row_interval=0.05, exit_after_rows=False, write_own_run_lock=True)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "abort"
    assert not (tmp_path / "out" / ".run.lock").exists(), (
        "the child's .run.lock must be released on the abort path, not "
        "left stale after a SIGKILL that skips its own atexit unlink")


# ---------------------------------------------------------------------
# child_confirmed_dead: what the block records when the hard abort's own
# answer is No, and what it records when the child was never there.
#
# The four tests below launch NOTHING. `_fake_launch` writes the progress
# rows the runner is meant to read and returns a pid number; `_pid_alive`
# and `_hard_abort` are both replaced. That is deliberate and it is the
# only way these cases are reachable: a real child cannot be made to
# survive its own SIGKILL to order, and sending a real signal to an
# invented pid would reach whatever the machine has since given that
# number to. Nothing here consults the real process table and nothing
# here starts the emulator. The two tests above keep the real-process
# coverage of the kill itself.
# ---------------------------------------------------------------------

def _fake_launch(out_dir: Path, rows: tuple = (), pid: int = 987654321):
    """A `launch_fn` that starts no process. Writes `rows` to the
    block's own `progress.jsonl` (so the runner has something to read
    on its first poll, which is what the injection point waits for) and
    returns `pid`, a number no test ever signals."""
    def launch(cmd, log_path, cwd):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "progress.jsonl", "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return pid
    return launch


def _recording_abort(answer: bool):
    """A `_hard_abort` stand-in that answers `answer` and records every
    call, so a test can assert both what the runner did with the answer
    and whether it asked at all."""
    calls = []

    def hard_abort(pid, **kwargs):
        calls.append(pid)
        return answer
    return hard_abort, calls


# ---------------------------------------------------------------------
# test_a_child_gone_before_its_first_row_reads_complete_and_uncaught
# ---------------------------------------------------------------------

def test_a_child_gone_before_its_first_row_reads_complete_and_uncaught(
        tmp_path, monkeypatch):
    """A child that is gone before it writes its first progress row.
    The injection point sits behind `prev_row is not None`, so it is
    never reached: the block reads `stop:"complete"` with
    `injected_done:false` and `caught:false` while the plan's own
    `injected` request stays true, and no kill is attempted at all.

    This is the reading behind every persistent cause of a spinning
    unattended loop -- a root state that moved, a leftover solver
    holding `runs/.locks/emulator-pool.lock` (the child exits about two
    seconds after launch), a broken venv. It was asserted nowhere.

    Corruption this catches, two of them, one per direction:

      1. Reporting the plan's REQUEST as the control's verdict
         (`receipt["positive_control"]["caught"] = injected`). The
         assertions read `injected` True and `caught` False on the same
         block, so a verdict copied from the request fails on `caught`.
      2. Keying the abort on a FALSY test rather than on the answer
         being False (`if not child_confirmed_dead: receipt["aborted"]
         = True`). Nothing was killed here, because nothing was alive,
         so the answer is None; the assertions read
         `child_confirmed_dead is None` with `aborted` False and
         `abort_reason` None. A falsy test fires on None and turns
         every child that exited on its own into an aborted block.
    """
    root_path, root_sha = _write_root_state(tmp_path)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, tmp_path / "unused.py", inject=True,
                      root_state_path=root_path, root_state_sha=root_sha,
                      max_secs=30.0)
    hard_abort, abort_calls = _recording_abort(True)
    monkeypatch.setattr(block_module, "_pid_alive", lambda pid: False)
    monkeypatch.setattr(block_module, "_hard_abort", hard_abort)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.001,
        launch_fn=_fake_launch(tmp_path / "out"))

    assert receipt["stop"] == "complete"
    assert receipt["watchdog_trips"] == 0
    assert receipt["aborted"] is False
    assert receipt["abort_reason"] is None
    assert abort_calls == [], (
        "nothing was alive, so nothing may be signalled")
    assert receipt["child_confirmed_dead"] is None, (
        "no kill was attempted -- None, not False: 'not needed' and "
        "'failed' are different facts about the box")
    control = receipt["positive_control"]
    assert control["injected"] is True
    assert control["injected_done"] is False, (
        "the injection sits behind the first progress row and this "
        "child never wrote one")
    assert control["caught"] is False, (
        "a control whose injection never fired caught nothing -- the "
        "plan's request is not the verdict")


# ---------------------------------------------------------------------
# test_a_surviving_child_makes_a_budget_stop_an_incomplete_abort
# ---------------------------------------------------------------------

def test_a_surviving_child_makes_a_budget_stop_an_incomplete_abort(
        tmp_path, monkeypatch):
    """`_hard_abort` answers False: the process group outlived
    `term_grace_s + kill_grace_s`. The survivor still holds the
    emulator pool lock, so the NEXT block's solver exits on that lock
    about two seconds after launch and reads `complete` -- an empty
    block that spends the grant while the real failure is invisible.
    The failure belongs to THIS block and this block has to say so.

    Corruption this catches: discarding `_hard_abort`'s return value,
    which is what the call did before this change (a bare statement,
    the value dropped). The block then reads `stop:"budget"`,
    `aborted:false`, `abort_reason:null`, nothing voids the cycle
    (`src/forge/loop.py:1203`, `:1242`, `:1355` read `aborted`) and a
    driver's consecutive-VOID breaker never counts it. The assertions
    read `child_confirmed_dead is False`, `aborted is True` and
    `abort_reason == "abort_incomplete"`; with the value discarded the
    first is None and the other two stay at the initialized False and
    None. The receipt on disk is read back too, because a driver reads
    the file, not this return value.
    """
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, tmp_path / "unused.py", max_secs=0.0)
    hard_abort, abort_calls = _recording_abort(False)
    monkeypatch.setattr(block_module, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(block_module, "_hard_abort", hard_abort)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.001,
        launch_fn=_fake_launch(tmp_path / "out"))

    assert receipt["stop"] == "budget"
    assert receipt["watchdog_trips"] == 0, (
        "a kill that did not finish is not a wrongful reset")
    assert abort_calls == [987654321]
    assert receipt["child_confirmed_dead"] is False
    assert receipt["aborted"] is True, (
        "a block that could not kill its own child is not a clean "
        "block -- `aborted` is what voids the cycle")
    assert receipt["abort_reason"] == ABORT_REASON_INCOMPLETE

    on_disk = json.loads(
        (tmp_path / "out" / "block_receipt.json").read_text())
    assert on_disk["child_confirmed_dead"] is False
    assert on_disk["aborted"] is True
    assert on_disk["abort_reason"] == ABORT_REASON_INCOMPLETE


# ---------------------------------------------------------------------
# test_a_confirmed_kill_leaves_the_same_block_clean
# ---------------------------------------------------------------------

def test_a_confirmed_kill_leaves_the_same_block_clean(tmp_path, monkeypatch):
    """The anti-vacuity half of the test above: the identical block,
    the identical stop, one input changed -- `_hard_abort` answers True
    -- and the receipt must read clean. Without this, a change that
    aborted whenever a kill was ATTEMPTED would pass the survivor test
    and void every budget-stopped block in the grant.

    Corruption this catches: keying the abort on the fact of the call
    rather than on its answer (`if child_confirmed_dead is not None:
    receipt["aborted"] = True`). The assertions read `aborted is False`
    and `abort_reason is None` on a block whose kill was both
    attempted, asserted here, and confirmed.
    """
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, tmp_path / "unused.py", max_secs=0.0)
    hard_abort, abort_calls = _recording_abort(True)
    monkeypatch.setattr(block_module, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(block_module, "_hard_abort", hard_abort)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.001,
        launch_fn=_fake_launch(tmp_path / "out"))

    assert receipt["stop"] == "budget"
    assert abort_calls == [987654321], (
        "the kill has to have been attempted, or this proves nothing")
    assert receipt["child_confirmed_dead"] is True
    assert receipt["aborted"] is False
    assert receipt["abort_reason"] is None


# ---------------------------------------------------------------------
# test_a_trip_whose_kill_failed_keeps_the_tripped_condition
# ---------------------------------------------------------------------

def test_a_trip_whose_kill_failed_keeps_the_tripped_condition(
        tmp_path, monkeypatch):
    """A real positive-control trip whose kill then fails. The block is
    already `aborted`, so `abort_reason` must stay `root_state_mismatch`
    and only `child_confirmed_dead` records the failed kill.

    Corruption this catches: overwriting `abort_reason` with
    `"abort_incomplete"` on every failed kill, the trip path included.
    `forge_cycle` re-derives the positive control's verdict from
    `abort_reason` (`src/forge/loop.py:665` feeding
    `positive_control_caught`'s condition 2, which requires exactly
    `root_state_mismatch`). Overwrite it and the receipt reports
    `caught: true` while its own fields re-derive to False, which the
    cycle refuses as `positive_control_receipt_disagrees` -- a control
    that caught its own injection read as a fabricated receipt instead
    of as a kill that did not finish. The last assertion runs that
    re-derivation over the receipt's own four fields and is the one
    that fails.
    """
    root_path, root_sha = _write_root_state(tmp_path)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, tmp_path / "unused.py", inject=True,
                      root_state_path=root_path, root_state_sha=root_sha,
                      max_secs=30.0)
    hard_abort, abort_calls = _recording_abort(False)
    monkeypatch.setattr(block_module, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(block_module, "_hard_abort", hard_abort)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.001,
        launch_fn=_fake_launch(tmp_path / "out",
                               rows=({"cells": 100, "steps": 10},)))

    assert receipt["stop"] == "abort"
    assert receipt["watchdog_trips"] == 1
    assert abort_calls == [987654321]
    assert receipt["child_confirmed_dead"] is False
    assert receipt["aborted"] is True
    assert receipt["abort_reason"] == "root_state_mismatch", (
        "the tripped condition is what the cycle re-derives the "
        "positive control from -- a failed kill may not overwrite it")
    control = receipt["positive_control"]
    assert control["caught"] is True
    assert positive_control_caught(
        injected_done=control["injected_done"],
        trip_reason=receipt["abort_reason"],
        injected_sha=control["injected_sha"],
        root_sha_at_trip=control["root_sha_at_trip"]) is True, (
        "the receipt's own fields must still re-derive to the catch it "
        "reports, which is the check forge_cycle runs on this receipt")


# ---------------------------------------------------------------------
# test_budget_stop_at_max_secs_alone
# ---------------------------------------------------------------------

def test_budget_stop_at_max_secs_alone(tmp_path):
    """`max_secs` alone must stop a block promptly, with `max_steps`
    set as a generous safety net the correct code path never actually
    reaches -- the mirror image of `test_budget_stop_at_max_secs_and_
    max_steps`, which only ever exercises `max_steps`.

    Revert-verify (live, this session): commenting out the `(wall_
    clock_fn() - t_start) >= max_secs` check leaves only the `max_
    steps` (40) safety net live -- the block runs until steps reaches
    40 (~0.8s at this fixture's row rate) instead of stopping at ~0.1s
    -- the elapsed-time assertion below fails by name. Restored,
    re-passed.
    """
    rows = [{"cells": i, "steps": i} for i in range(1, 51)]
    script = _write_fixture(tmp_path, "budget_secs_only", rows=rows,
                            row_interval=0.02, exit_after_rows=False)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script, max_secs=0.1, max_steps=40)

    t0 = time.perf_counter()
    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.005, term_grace_s=1.0, kill_grace_s=1.0)
    elapsed = time.perf_counter() - t0

    assert receipt["stop"] == "budget"
    assert receipt["watchdog_trips"] == 0
    assert elapsed < 0.5, (
        f"stopped after {elapsed:.2f}s -- max_secs bound likely dropped "
        "(fell back to the max_steps=40 safety net at ~0.8s)")


# ---------------------------------------------------------------------
# wrongful_reset itself: direct unit coverage beneath the block-level
# tests above (the FORGE_REGISTRY entry in test_forge_gates.py proves
# the same function's two polarities independently).
# ---------------------------------------------------------------------

def test_wrongful_reset_ignores_a_flat_read():
    assert wrongful_reset({"cells": 100}, {"cells": 100}) == {"reason": None}


def test_wrongful_reset_catches_a_root_state_mismatch():
    got = wrongful_reset(None, None, root_state_sha="aaa", current_root_sha="bbb")
    assert got == {"reason": "root_state_mismatch"}


def test_wrongful_reset_catches_a_lock_holder_mismatch():
    got = wrongful_reset(None, None, lock_holder_pid=999, child_pid=111)
    assert got == {"reason": "lock_holder_mismatch"}


# ---------------------------------------------------------------------
# The receipt on disk (FORGE-FIX-1)
# ---------------------------------------------------------------------

def test_block_receipt_is_written_to_disk_with_every_grant_field(tmp_path):
    """A clean block leaves ``block_receipt.json`` in its own ``--out``
    directory carrying every field the two FORGE-GRANT entries fix,
    with attended hours beside run-lock hours, the watchdog-trip count,
    the positive control, the banked list, and the SHARED root state's
    full sha256 read before launch and again after the block ended.
    The returned dict names the same path.

    Before this, ``run_block`` returned the receipt and wrote nothing,
    so a live block under the grant left no receipt on disk at all.

    Revert-verify (live, this session): delete the
    ``write_block_receipt(rcpt, out_state["dir"])`` call in
    ``run_block``'s ``_finish`` and this fails by name on the first
    assertion -- the file does not exist. Restored, re-passed.
    """
    script = _write_fixture(
        tmp_path, "receipt_on_disk",
        rows=[{"cells": 10, "steps": 100}, {"cells": 20, "steps": 200}],
        row_interval=0.02, write_solution=True, exit_after_rows=True)
    claims, grant_state = _grant_paths(tmp_path)
    root_path, root_sha = _write_root_state(tmp_path)
    shared_before = hashlib.sha256(root_path.read_bytes()).hexdigest()
    plan = _make_plan(tmp_path, script, root_state_path=root_path,
                      root_state_sha=root_sha)
    # A real declaration so the ratio divides by a real number: thirty
    # minutes of a person's time, stated by the person, covering the one
    # block this plan names (spec Clause D, 2026-09-04; Clause E,
    # 2026-09-07). The index row is seeded because a declaration can
    # only name blocks that have run, and this one has not run yet.
    attended = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    append_block_index(index, block=plan["cycle_id"], run_lock_hours=0.5,
                       grant_entry=GRANT_ENTRY)
    append_attended(attended, author="operator", minutes=30.0,
                    source="declared", covers=[plan["cycle_id"]],
                    block_index=index)
    plan["attended_log"] = str(attended)
    plan["block_index"] = str(index)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    receipt_file = tmp_path / "out" / "block_receipt.json"
    assert receipt_file.exists(), (
        "run_block returned a receipt but wrote none to disk")
    assert receipt["receipt_path"] == str(receipt_file)
    on_disk = json.loads(receipt_file.read_text())

    missing = [f for f in GRANT_RECEIPT_FIELDS if f not in on_disk]
    assert missing == [], f"receipt on disk is missing grant fields: {missing}"
    for sub in GRANT_POSITIVE_CONTROL_FIELDS:
        assert sub in on_disk["positive_control"]

    assert on_disk["stop"] == "complete"
    assert on_disk["watchdog_trips"] == 0
    assert on_disk["banked"], "a clean block with a solution must record it"
    # Attended hours beside run-lock hours, both real numbers, and the
    # receipt says where the attended number came from: the declaration
    # covering this block, not a default and not "unreviewed".
    assert on_disk["attended_hours"] == 0.5
    assert on_disk["attended_source"] == "declared"
    assert on_disk["run_lock_hours"] >= 0.0
    assert on_disk["ratio_machine_per_attended"] is not None
    # The shared root state, unchanged by the block: the reading ruling
    # 17 judges a control on. Full digests, not the 16-char fingerprint.
    assert on_disk["root_state_sha256_before"] == shared_before
    assert on_disk["root_state_sha256_after"] == shared_before
    assert len(on_disk["root_state_sha256_before"]) == 64


def test_receipt_missing_a_grant_required_field_is_refused(tmp_path):
    """``write_block_receipt`` refuses a receipt that omits any field
    the grant fixes, names every one it is missing, and writes no file
    -- a partial receipt must never reach disk to be read later as if
    it were whole. A missing ``positive_control`` sub-field is refused
    on the same footing as a missing top-level field.

    Revert-verify (live, this session): drop the ``missing`` check (or
    make ``write_block_receipt`` return the path unconditionally) and
    both ``pytest.raises`` blocks fail to raise, and the
    "no file written" assertions fail -- the partial receipt lands.
    Restored, re-passed.
    """
    whole = {f: None for f in GRANT_RECEIPT_FIELDS}
    whole["positive_control"] = {f: None for f in GRANT_POSITIVE_CONTROL_FIELDS}
    out = tmp_path / "out"

    # The whole receipt is accepted, so the refusals below are about the
    # missing field and not about the fixture being wrong throughout.
    assert write_block_receipt(dict(whole), out).exists()
    (out / "block_receipt.json").unlink()

    partial = dict(whole)
    del partial["attended_hours"]
    del partial["watchdog_trips"]
    with pytest.raises(ReceiptFieldError) as exc_info:
        write_block_receipt(partial, out)
    assert "attended_hours" in exc_info.value.missing
    assert "watchdog_trips" in exc_info.value.missing
    assert not (out / "block_receipt.json").exists(), (
        "a refused receipt was written to disk anyway")

    no_control = dict(whole)
    no_control["positive_control"] = {"injected": True}
    with pytest.raises(ReceiptFieldError) as exc_info:
        write_block_receipt(no_control, out)
    assert "positive_control.caught" in exc_info.value.missing
    assert "positive_control.banked_from_reset" in exc_info.value.missing
    assert not (out / "block_receipt.json").exists()


def test_attended_hook_records_a_declaration_and_the_blocks_it_covers(tmp_path):
    """``append_attended`` writes the declaration shape Clause E fixes
    (spec addendum of 2026-09-07) and ``_attended_hours`` reads it: two
    half-hour declarations read as 1.0 hours, each carrying the person
    the minutes belong to, whether they estimated or measured them, and
    the list of blocks that one sitting covered.

    Revert-verify (live, this session): change ``append_attended``'s
    ``open(path, "a")`` to ``open(path, "w")`` and this fails by name --
    the file holds one row and ``_attended_hours`` reads 0.5, not 1.0.
    """
    log = tmp_path / "cycle" / "attended.jsonl"
    index = tmp_path / "cycle" / "blocks.jsonl"
    for block in ("c1-null", "c1-pilot_0"):
        append_block_index(index, block=block, run_lock_hours=0.25,
                           grant_entry=GRANT_ENTRY)

    append_attended(log, author="matthew", minutes=30, source="declared",
                    covers=["c1-null", "c1-pilot_0"], block_index=index,
                    now_fn=lambda: "2026-09-04T12:30:00")
    append_attended(log, author="matthew", minutes=30.0, source="measured",
                    covers=["c1-pilot_0"], block_index=index,
                    now_fn=lambda: "2026-09-04T13:30:00")

    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    assert len(rows) == 2, "append_attended overwrote an earlier row"
    assert [r["author"] for r in rows] == ["matthew", "matthew"]
    assert [r["minutes"] for r in rows] == [30.0, 30.0]
    assert [r["source"] for r in rows] == ["declared", "measured"]
    assert [r["covers"] for r in rows] == [["c1-null", "c1-pilot_0"],
                                           ["c1-pilot_0"]]
    assert rows[0]["written_at"] == "2026-09-04T12:30:00"
    assert "block" not in rows[0], (
        "the per-block key is superseded; a declaration names covers")
    assert _attended_hours(log) == 1.0

    # A zero-minute declaration is a timestamped note, not a silent
    # interval.
    append_attended(log, author="matthew", minutes=0, source="declared",
                    covers=["c1-pilot_0"], block_index=index,
                    now_fn=lambda: "2026-09-04T14:00:00")
    assert _attended_hours(log) == 1.0, (
        "a zero-minute declaration must contribute no hours")


def test_attended_row_refuses_an_interval_from_the_block_clock(tmp_path):
    """The guard Clause D exists for: a driver that hands the attended
    log two clock stamps is refused, and nothing reaches the file.
    Beside it the guard Clause E adds: the superseded per-block
    ``block=`` keyword is refused too, so a caller on the old shape gets
    the rule and not a ``TypeError``.

    This is the block 1 defect exactly (cycle
    ``block1_ortho_20260904T002211``, commit ``e6abb1b``): its driver
    called the hook with ``start=<the block's own t0>`` and let ``end``
    default to the clock, so the attended column became the block's
    duration, the ratio divided machine hours by machine hours, and the
    cycle read 1.1371 against a floor of 6. Attended time is human
    minutes; a block cannot state them for itself.

    Revert-verify (live, this session): delete the ``if legacy: raise
    AttendedSourceError`` block in ``append_attended`` and this fails by
    name -- ``pytest.raises`` sees no exception. Restored, re-passed.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    append_block_index(index, block="c1-pilot_0", run_lock_hours=0.25,
                       grant_entry=GRANT_ENTRY)

    with pytest.raises(AttendedSourceError) as exc_info:
        append_attended(log, who="operator", checked="block 1 end to end",
                        start="2026-09-04T00:22:12", end="2026-09-04T00:39:55")
    assert "start" in str(exc_info.value) and "end" in str(exc_info.value)
    assert not log.exists(), "a refused row must not reach the log"

    # The same refusal for the halves of that shape on their own.
    for kwargs in ({"start": "2026-09-04T00:22:12"},
                   {"end": "2026-09-04T00:39:55"}):
        with pytest.raises(AttendedSourceError):
            append_attended(log, author="operator", minutes=5.0,
                            source="declared", covers=["c1-pilot_0"],
                            block_index=index, **kwargs)

    # The superseded per-block keyword, refused by name (Clause E).
    with pytest.raises(AttendedSourceError) as exc_info:
        append_attended(log, author="operator", minutes=5.0,
                        source="declared", block="c1-pilot_0",
                        block_index=index)
    assert "covers" in str(exc_info.value)

    # And a declaration that names no author, no blocks, or no known
    # source is not a declaration either.
    for kwargs in ({"author": ""}, {"covers": []}, {"covers": "c1-pilot_0"},
                   {"covers": ["c1-pilot_0", "c1-pilot_0"]},
                   {"source": "measured_by_clock"},
                   {"minutes": "five"}, {"minutes": -5.0}):
        row = {"author": "operator", "minutes": 5.0, "source": "declared",
               "covers": ["c1-pilot_0"], "block_index": index}
        row.update(kwargs)
        with pytest.raises(AttendedSourceError):
            append_attended(log, **row)
    assert not log.exists()


def test_attended_hours_ignore_a_wall_clock_row_written_past_the_api(tmp_path):
    """The second half of the guard, for a file this module did not
    write: an interval row appended by any other writer contributes zero
    attended hours instead of the duration between its stamps, and a
    Clause D per-block row contributes zero rather than bringing the
    retired per-block rule back in through the log.

    The refusal in ``append_attended`` covers callers who use the hook.
    This covers the log itself, which is a plain JSONL file anything can
    append to -- including the four legacy rows sitting in
    ``runs/forge/attended.jsonl`` from before this rule, which read as
    zero declared minutes now rather than as 0.555 attended hours.

    Revert-verify (live, this session): let ``_attended_rows`` fall back
    to ``end - start`` for a row with no ``minutes`` and this fails by
    name on the first assertion, reading 0.2953 hours rather than 0.0 --
    which is block 1's own ``run_lock_hours`` to four places, the whole
    defect in one number. Restored, re-passed.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    append_block_index(index, block="c1-pilot_0", run_lock_hours=0.25,
                       grant_entry=GRANT_ENTRY)
    # The exact shape block 1's driver wrote, appended straight to the
    # file rather than through the hook that now refuses it, and beside
    # it the Clause D per-block row the hook also refuses now.
    with open(log, "a") as fh:
        fh.write(json.dumps({
            "start": "2026-09-04T00:22:12", "end": "2026-09-04T00:39:55",
            "who": "operator",
            "checked": "block 1, control and granted block, attended end to end",
        }, sort_keys=True) + "\n")
        fh.write(json.dumps({
            "author": "operator", "minutes": 5.0, "source": "declared",
            "block": "c1-pilot_0", "written_at": "2026-09-04T00:39:55",
        }, sort_keys=True) + "\n")

    assert _attended_hours(log) == 0.0, (
        "neither a wall-clock interval row nor a per-block row may "
        "contribute attended hours")

    # A declaration in the same file still counts, so the filter drops
    # the bad shapes rather than the file.
    append_attended(log, author="operator", minutes=6.0, source="declared",
                    covers=["c1-pilot_0"], block_index=index)
    assert _attended_hours(log) == 0.1


def test_declared_attended_minutes_decide_the_block_ratio(tmp_path):
    """A block whose own wall clock is twenty minutes reads ratio 4.0
    with five declared attended minutes covering it and 10.0 with two,
    and the floor is crossed between them: 4.0 is under the grant's 6:1
    and 10.0 is over it. The block's duration moves neither number --
    only the operator's declaration does.

    Twenty minutes is the grant's own block ceiling (``max_secs`` 1200),
    so the first case is the geometry of a full-length block under a
    five-minute review of that block alone, and it reads VOID. That
    geometry is exactly what Clause E's batch declaration exists to
    escape: the same review spread over four such blocks reads 8.0
    (``test_one_declaration_over_four_blocks_reads_eight_to_one``).

    Revert-verify (live, this session): make ``run_block`` take
    ``(wall_clock_fn() - t_start) / 3600.0`` as attended hours, which is
    what block 1's driver did by hand, and this fails by name on
    ``attended_hours`` reading 0.3333 against the declared 0.0833, with
    the ratio behind it at 1.0. Restored, re-passed.
    """
    for minutes, want_ratio, want_ok in ((5.0, 4.0, False), (2.0, 10.0, True)):
        case = f"m{int(minutes)}"
        script = _write_fixture(tmp_path, case, rows=[{"cells": 1, "steps": 10}],
                                row_interval=0.02)
        claims, grant_state = _grant_paths(tmp_path)
        plan = _make_plan(tmp_path, script, out=tmp_path / f"out_{case}")
        log = tmp_path / f"attended_{case}.jsonl"
        index = tmp_path / f"blocks_{case}.jsonl"
        plan["attended_log"] = str(log)
        plan["block_index"] = str(index)
        # The block has not run yet, so its index row is seeded: a
        # declaration may only name blocks the index knows.
        append_block_index(index, block=plan["cycle_id"],
                           run_lock_hours=0.3333, grant_entry=GRANT_ENTRY)
        append_attended(log, author="matthew", minutes=minutes,
                        source="declared", covers=[plan["cycle_id"]],
                        block_index=index)

        # First reading is the block's t_start, every later one is
        # twenty minutes on: the block runs out its budget at the grant
        # ceiling and records 1200 seconds under the lock.
        ticks = {"n": 0}

        def twenty_minute_clock():
            ticks["n"] += 1
            return 0.0 if ticks["n"] == 1 else 1200.0

        receipt = run_block(
            plan, repo=tmp_path, claims_path=claims,
            grant_state_path=grant_state, poll_interval=0.01,
            term_grace_s=1.0, kill_grace_s=1.0,
            wall_clock_fn=twenty_minute_clock)

        assert receipt["run_lock_hours"] == 0.3333, receipt["stop"]
        assert receipt["attended_hours"] == round(minutes / 60.0, 4)
        assert receipt["attended_source"] == "declared"
        assert receipt["ratio_machine_per_attended"] == want_ratio
        assert receipt["ratio_ok"] is want_ok
        assert receipt["ratio_reason"] is None


# ---------------------------------------------------------------------
# Clause E (2026-09-07): attended minutes are declared per review, over
# a batch of blocks, and a block no declaration covers is unreviewed
# ---------------------------------------------------------------------

def _twenty_minute_block(tmp_path, case, *, attended_log, block_index):
    """Run one block whose lock clock reads exactly 1200 seconds, the
    grant's own ``max_secs`` ceiling, and return its receipt."""
    script = _write_fixture(tmp_path, case, rows=[{"cells": 1, "steps": 10}],
                            row_interval=0.02)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script, cycle_id=f"cyc-{case}",
                      out=tmp_path / f"out_{case}")
    plan["attended_log"] = str(attended_log)
    plan["block_index"] = str(block_index)
    ticks = {"n": 0}

    def twenty_minute_clock():
        ticks["n"] += 1
        return 0.0 if ticks["n"] == 1 else 1200.0

    return run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0,
        wall_clock_fn=twenty_minute_clock)


def test_one_declaration_over_four_blocks_reads_eight_to_one(tmp_path):
    """Matthew's ruling of 2026-09-04 09:30, in arithmetic. A person
    reviews four twenty-minute blocks in one sitting and declares ten
    minutes once, covering all four. Each block reads 8.0 against the
    6.0 floor and ``ratio_ok`` true.

    This is the number Clause D could not reach. Its per-block default
    of five minutes put a full-length block at 0.3333 machine-hours over
    0.0833 attended hours, exactly 4.0, for every block forever, because
    both sides grew together. One declaration over a batch breaks that:
    the machine hours add up and the declared minutes do not.

    The share is by machine hours, not by block count, which the second
    half of this test pins on an uneven batch -- and either way every
    block a declaration covers reads the SAME ratio, the covered machine
    hours over the declared hours.

    Revert-verify (live, this session): make ``resolve_attended_hours``
    divide the declared minutes evenly by ``len(covers)`` instead of by
    the machine-hour share and this still passes on the four equal
    blocks above but fails by name on the uneven batch below, reading
    0.0889 for the long block instead of 0.1333. Restored, re-passed.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    receipts = [_twenty_minute_block(tmp_path, f"b{i}", attended_log=log,
                                     block_index=index)
                for i in range(4)]
    blocks = [r["cycle_id"] for r in receipts]

    # Every block ran before anyone reviewed it, so every receipt says
    # unreviewed. The declaration lands after them, which is the order
    # the ruling describes.
    for receipt in receipts:
        assert receipt["run_lock_hours"] == 0.3333
        assert receipt["attended_hours"] is None
        assert receipt["ratio_reason"] == RATIO_REASON_NO_DECLARATION

    append_attended(log, author="matthew", minutes=10.0, source="declared",
                    covers=blocks, block_index=index)

    for block in blocks:
        reading = read_block_leverage(block, attended_log=log,
                                      block_index=index)
        assert reading["attended_hours"] == pytest.approx(10.0 / 60.0 / 4)
        assert reading["attended_source"] == "declared"
        assert reading["ratio"] == 8.0
        assert reading["ratio_ok"] is True
        assert reading["ratio_reason"] is None

    # Uneven batch, same rule: one block holding three times the lock
    # hours of the other takes three times the review, and both still
    # read the covered hours over the declared hours.
    uneven_log = tmp_path / "attended_uneven.jsonl"
    uneven_index = tmp_path / "blocks_uneven.jsonl"
    append_block_index(uneven_index, block="long", run_lock_hours=0.75,
                       grant_entry=GRANT_ENTRY)
    append_block_index(uneven_index, block="short", run_lock_hours=0.25,
                       grant_entry=GRANT_ENTRY)
    append_attended(uneven_log, author="matthew", minutes=10.666666666666666,
                    source="measured", covers=["long", "short"],
                    block_index=uneven_index)
    long_read = read_block_leverage("long", attended_log=uneven_log,
                                    block_index=uneven_index)
    short_read = read_block_leverage("short", attended_log=uneven_log,
                                     block_index=uneven_index)
    assert long_read["attended_hours"] == pytest.approx(0.1333, abs=1e-4)
    assert short_read["attended_hours"] == pytest.approx(0.04444, abs=1e-4)
    assert long_read["ratio"] == short_read["ratio"] == 5.625
    assert long_read["ratio_ok"] is False


def test_blocks_with_no_covering_declaration_read_unreviewed(tmp_path):
    """The same four twenty-minute blocks with nobody's declaration over
    them read unreviewed, not free: ``attended_hours`` null,
    ``ratio_machine_per_attended`` null, ``ratio_ok`` false, and
    ``ratio_reason`` saying why. Their machine hours are real and are
    reported; it is the review that is missing.

    A declaration covering some OTHER block does not reach them, which
    is the half that makes ``covers`` mean anything.

    Revert-verify (live, this session): have
    ``resolve_attended_hours`` return ``(0.0, "unreviewed", None)``
    instead of ``(None, ...)`` when nothing covers the block and this
    fails by name on ``attended_hours is None``, reading 0.0 with the
    ratio still null. Two siblings fail with it, because they assert
    the same property from the other side:
    ``test_one_declaration_over_four_blocks_reads_eight_to_one`` (the
    receipts before the declaration lands) and
    ``test_a_block_with_no_declaration_takes_no_default``. Restored,
    all three re-passed.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    receipts = [_twenty_minute_block(tmp_path, f"u{i}", attended_log=log,
                                     block_index=index)
                for i in range(4)]

    for receipt in receipts:
        assert receipt["run_lock_hours"] == 0.3333
        assert receipt["attended_hours"] is None
        assert receipt["attended_source"] == ATTENDED_SOURCE_UNREVIEWED
        assert receipt["ratio_machine_per_attended"] is None
        assert receipt["ratio_ok"] is False
        assert receipt["ratio_reason"] == RATIO_REASON_NO_DECLARATION

    # Nothing was written to the log on the blocks' behalf: an
    # unreviewed block leaves the reviewing to a person.
    assert not log.exists(), (
        "a block wrote its own attended row; only a person declares")

    # A declaration over a different block leaves them where they were.
    append_block_index(index, block="somebody-elses-block",
                       run_lock_hours=0.5, grant_entry=GRANT_ENTRY)
    append_attended(log, author="matthew", minutes=10.0, source="declared",
                    covers=["somebody-elses-block"], block_index=index)
    for receipt in receipts:
        reading = read_block_leverage(receipt["cycle_id"], attended_log=log,
                                      block_index=index)
        assert reading["attended_hours"] is None
        assert reading["ratio"] is None
        assert reading["ratio_ok"] is False
        assert reading["ratio_reason"] == RATIO_REASON_NO_DECLARATION


def test_declaration_naming_an_unknown_block_is_refused(tmp_path):
    """A declaration may only name blocks that ran. The block index is
    the record of which those are, and ``run_block`` appends to it for
    every block that reaches its receipt.

    Why this is a refusal and not a shrug: the minutes are prorated
    across the ids named, so an id that never ran takes a real share of
    a person's review and gives it to nothing, which SHRINKS the share
    of every real block and INFLATES its ratio. A typo in a block id
    would read as leverage.

    Revert-verify (live, this session): delete the ``unknown`` check in
    ``append_attended`` and this fails by name -- ``pytest.raises`` sees
    no exception and the row reaches the log. Restored, re-passed.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    receipt = _twenty_minute_block(tmp_path, "known", attended_log=log,
                                   block_index=index)
    known = receipt["cycle_id"]
    assert known in _block_index(index)

    with pytest.raises(AttendedSourceError) as exc_info:
        append_attended(log, author="matthew", minutes=10.0,
                        source="declared", covers=[known, "cyc-typo"],
                        block_index=index)
    assert "cyc-typo" in str(exc_info.value)
    assert not log.exists(), "a refused declaration must not reach the log"

    # The same declaration over the block that did run is accepted, so
    # the refusal is about the unknown id and not about the shape.
    append_attended(log, author="matthew", minutes=10.0, source="declared",
                    covers=[known], block_index=index)
    assert read_block_leverage(known, attended_log=log,
                               block_index=index)["ratio"] == 2.0


def test_a_block_with_no_declaration_takes_no_default(tmp_path):
    """Clause E retires Clause D's per-block grant default, and this is
    the test that says so by name.

    Under Clause D a block nobody had declared minutes for wrote five
    minutes into the log under its own id and read ``attended_hours``
    0.0833. At the grant's 1200-second block ceiling that is 0.3333 over
    0.0833, exactly 4.0, for every block however it ran -- a number
    about the arithmetic and not about the run, and one no cycle under
    the cv_hall grant could ever clear the 6.0 floor with.

    Revert-verify (live, this session): put the fallback back --
    ``append_attended`` the grant's five minutes for this block when
    nothing covers it -- and this fails by name on
    ``attended_hours is None``, reading 0.0833 with a ratio of 4.0.
    Three siblings fail with it, which is the blast radius of a default
    and the reason it is gone:
    ``test_one_declaration_over_four_blocks_reads_eight_to_one``,
    ``test_blocks_with_no_covering_declaration_read_unreviewed`` and
    ``test_declaration_naming_an_unknown_block_is_refused``, the last
    because a block that writes its own row makes its own id known.
    Restored, all four re-passed.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    receipt = _twenty_minute_block(tmp_path, "nodefault", attended_log=log,
                                   block_index=index)

    assert receipt["attended_hours"] is None
    assert receipt["attended_hours"] != round(5.0 / 60.0, 4)
    assert receipt["ratio_machine_per_attended"] is None
    assert receipt["ratio_machine_per_attended"] != 4.0
    assert receipt["ratio_ok"] is False
    assert receipt["ratio_reason"] == RATIO_REASON_NO_DECLARATION
    assert not log.exists()

    # The constant itself is gone, so no caller can reach for it. Under
    # Clause D this was 5.0.
    assert not hasattr(block_module, "GRANT_DECLARED_REVIEW_MINUTES_PER_BLOCK")
    assert not hasattr(block_module, "ATTENDED_SOURCE_GRANT_DEFAULT")

    # The block index row is there, though: the block ran, and the
    # declaration a person writes next has to be able to name it.
    assert _block_index(index)[receipt["cycle_id"]] == pytest.approx(0.3333,
                                                                    abs=1e-4)


# ---------------------------------------------------------------------
# Clause E amendment of 2026-09-07: a covers list is scoped to one grant
#
# A skeptic replaying the six adversarial paths against the shipped
# Clause E code on 2026-09-07 found the proration open at both ends. The
# block index was one flat namespace across every grant and every wall,
# and `covers` membership was checked for EXISTENCE and never for
# BELONGING: padding a genuine ten-minute review of one 1.0-machine-hour
# cv_hall block with one already-run 50.0-hour contra_wall block took
# that block's reading from 6.0 (borderline, right at RATIO_FLOOR) to
# 306.0, a 51x inflation bought with zero further review. The three
# tests below are the two halves of the refusal and the index field both
# halves stand on.
# ---------------------------------------------------------------------

OTHER_GRANT = "CLAIMS.md#FORGE-GRANT-other_wall-2026-09-01"


def test_every_block_index_row_names_its_grant(tmp_path):
    """An index row carries the grant its block ran under, and a row
    without one is refused rather than written unscoped.

    This field is what the two refusals below stand on: without it
    every block sits in one flat namespace and no covers list can be
    shown to span two grants, because nothing records which grant any
    block belongs to. ``run_block`` fills it from the plan's grant
    anchor, which is safe to require because a plan with no anchor is
    refused by ``_grant_anchor_present`` long before a row is written --
    that refusal returns at ``no_grant_anchor`` with no index row at
    all, so no row this runner writes can be unscoped.

    Revert-verify (live, this session): delete the ``if not
    isinstance(grant_entry, str)`` refusal in ``append_block_index``
    and this fails by name on ``pytest.raises`` seeing no exception.
    Restored, re-passed. No sibling fails with it, and that is worth
    stating rather than assuming: every other test seeds its index rows
    with a real grant, so removing the refusal changes nothing they do.
    It leaves the hole open for the NEXT caller, which is exactly the
    kind of guard a single-test signal is the honest report for.
    """
    index = tmp_path / "blocks.jsonl"
    log = tmp_path / "attended.jsonl"

    for missing in (None, "", "   "):
        with pytest.raises(AttendedSourceError) as exc_info:
            append_block_index(index, block="c1-pilot_0", run_lock_hours=0.25,
                               grant_entry=missing)
        assert "grant" in str(exc_info.value)
    assert not index.exists(), "a refused index row must not reach the file"

    # A real block through the real runner: the row carries the anchor
    # the plan named, not a default and not a null.
    receipt = _twenty_minute_block(tmp_path, "granted", attended_log=log,
                                   block_index=index)
    rows = [json.loads(line) for line in index.read_text().splitlines()
            if line.strip()]
    assert len(rows) == 1
    assert rows[0]["block"] == receipt["cycle_id"]
    assert rows[0]["grant_entry"] == GRANT_ENTRY
    assert set(BLOCK_INDEX_ROW_FIELDS) <= set(rows[0]), (
        "the index row shape the spec fixes is not what run_block wrote")

    # And the reading carries the grant it prorated within, so a reader
    # can check the number against the declaration that produced it.
    assert read_block_leverage(receipt["cycle_id"], attended_log=log,
                               block_index=index)["grant_entry"] == GRANT_ENTRY


def test_a_declaration_cannot_span_two_grants(tmp_path):
    """The skeptic's padding attack of 2026-09-07, refused at the write.

    A person really does spend ten minutes on one 1.0-machine-hour
    cv_hall block. Declared alone that block reads 6.0, exactly
    ``RATIO_FLOOR`` -- a borderline pass. Adding one already-run,
    unrelated 50.0-machine-hour block from ANOTHER grant to the same
    ten-minute declaration enlarges the denominator of the target's
    share (1.0/51.0 instead of 1.0/1.0), shrinks its attended hours from
    0.16667 to 0.00327, and RAISES its ratio to 306.0 -- 51x, for no
    further minute of review. Nothing about the target block changed.

    The refusal is on BELONGING, not existence: both ids are real and
    both blocks really ran, which is why the pre-existing
    unknown-block guard
    (``test_declaration_naming_an_unknown_block_is_refused``) does not
    fire here and did not close this.

    The same declaration over two blocks OF ONE GRANT is accepted and
    reads the prorated ratio, so what is refused is the second grant and
    not the batch: that is the whole point of Clause E and it survives.

    Revert-verify (live, this session): delete the ``if
    len(covered_grants) > 1`` refusal in ``append_attended`` and this
    fails by name -- ``pytest.raises`` sees no exception and the padded
    reading comes back at 306.0. One sibling fails with it,
    ``tests/test_forge_attend.py::test_the_cli_carries_the_grant_refusal_out_as_its_own_exit_code``,
    which is the same refusal reached through the CLI door and is
    stated here so a later reader is not surprised by a two-test
    signal. Restored, both re-passed.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    append_block_index(index, block="cv_hall_block1", run_lock_hours=1.0,
                       grant_entry=GRANT_ENTRY)
    append_block_index(index, block="other_wall_block9", run_lock_hours=50.0,
                       grant_entry=OTHER_GRANT)

    # The honest reading of the honest declaration: 6.0, at the floor.
    append_attended(log, author="matthew", minutes=10.0, source="declared",
                    covers=["cv_hall_block1"], block_index=index)
    alone = read_block_leverage("cv_hall_block1", attended_log=log,
                                block_index=index)
    assert alone["attended_hours"] == pytest.approx(10.0 / 60.0)
    assert alone["ratio"] == 6.0
    assert alone["ratio_ok"] is True

    # The padded one, refused. 306.0 is the number this refusal exists
    # to make unreachable: 1.0 * 60 * 51 / 10.
    padded_log = tmp_path / "attended_padded.jsonl"
    with pytest.raises(AttendedSourceError) as exc_info:
        append_attended(padded_log, author="matthew", minutes=10.0,
                        source="declared",
                        covers=["cv_hall_block1", "other_wall_block9"],
                        block_index=index)
    message = str(exc_info.value)
    assert "grant" in message
    assert "cv_hall_block1" in message and "other_wall_block9" in message
    assert not padded_log.exists(), (
        "a refused declaration must not reach the log")

    # A declaration naming a grant its blocks did not run under is
    # refused too: the index is the authority, and a disagreement is not
    # quietly rescoped.
    with pytest.raises(AttendedSourceError) as exc_info:
        append_attended(padded_log, author="matthew", minutes=10.0,
                        source="declared", covers=["cv_hall_block1"],
                        grant_entry=OTHER_GRANT, block_index=index)
    assert OTHER_GRANT in str(exc_info.value)
    assert not padded_log.exists()

    # The batch that Clause E is FOR: two blocks of one grant under one
    # declaration, each reading the covered hours over the declared
    # hours. Two 1.0-hour blocks, ten minutes: 2.0 / 0.16667 = 12.0.
    batch_log = tmp_path / "attended_batch.jsonl"
    batch_index = tmp_path / "blocks_batch.jsonl"
    for block in ("cv_hall_a", "cv_hall_b"):
        append_block_index(batch_index, block=block, run_lock_hours=1.0,
                           grant_entry=GRANT_ENTRY)
    append_attended(batch_log, author="matthew", minutes=10.0,
                    source="declared", covers=["cv_hall_a", "cv_hall_b"],
                    grant_entry=GRANT_ENTRY, block_index=batch_index)
    for block in ("cv_hall_a", "cv_hall_b"):
        reading = read_block_leverage(block, attended_log=batch_log,
                                      block_index=batch_index)
        assert reading["attended_hours"] == pytest.approx(10.0 / 60.0 / 2)
        assert reading["ratio"] == 12.0
        assert reading["ratio_ok"] is True
        assert reading["grant_entry"] == GRANT_ENTRY

    # The row records the grant it was scoped to, so the log says what
    # the arithmetic assumed instead of leaving it to be re-derived.
    row = json.loads(batch_log.read_text().splitlines()[0])
    assert row["grant_entry"] == GRANT_ENTRY


def test_proration_counts_only_the_declarations_own_grant(tmp_path):
    """The read side of the same rule, for a row written past the API.

    ``append_attended`` refuses a padded covers list, but the attended
    log is a JSONL file on disk and a hand edit does not go through it.
    So proration itself is scoped: a covered block of another grant
    contributes nothing to the denominator, the target keeps its whole
    share, and the reading falls back to what the review actually
    bought -- 6.0 here, not the 306.0 the padding was reaching for. The
    error, if any, is in the conservative direction: the target's
    attended hours can only come out LARGER, never smaller, so a hand
    edit cannot inflate a ratio past the floor.

    A row carrying no ``grant_entry`` at all is not a lighter-weight
    version of the same dodge: ``_attended_rows`` drops it, so its
    blocks read unreviewed rather than free.

    Revert-verify (live, this session): drop the ``same_grant`` filter
    in ``resolve_attended_hours`` (summing every covered block's hours
    into the denominator again) and this fails by name on the padded
    reading, which comes back at 306.0. Restored, re-passed. Separately,
    dropping the ``grant_entry`` clause from ``_attended_rows`` fails
    the ungranted-row half. No sibling fails with either.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    append_block_index(index, block="cv_hall_block1", run_lock_hours=1.0,
                       grant_entry=GRANT_ENTRY)
    append_block_index(index, block="other_wall_block9", run_lock_hours=50.0,
                       grant_entry=OTHER_GRANT)

    # The padded declaration, hand-written straight to the file with a
    # correct-looking grant_entry for the block it is aimed at.
    with open(log, "a") as fh:
        fh.write(json.dumps({
            "author": "matthew", "minutes": 10.0, "source": "declared",
            "covers": ["cv_hall_block1", "other_wall_block9"],
            "grant_entry": GRANT_ENTRY,
            "written_at": "2026-09-07T16:00:00",
        }, sort_keys=True) + "\n")

    reading = read_block_leverage("cv_hall_block1", attended_log=log,
                                  block_index=index)
    assert reading["attended_hours"] == pytest.approx(10.0 / 60.0), (
        "the foreign-grant block took a share of a review that never "
        "looked at it")
    assert reading["ratio"] == 6.0
    assert reading["ratio"] != 306.0
    assert reading["ratio_ok"] is True

    # The foreign block is not covered by that declaration at all: its
    # grant is not the declaration's, so it reads unreviewed rather than
    # taking the leftover share.
    foreign = read_block_leverage("other_wall_block9", attended_log=log,
                                  block_index=index)
    assert foreign["attended_hours"] is None
    assert foreign["ratio_reason"] == RATIO_REASON_NO_DECLARATION

    # A row with no grant at all is the unamended Clause E shape and is
    # a third superseded shape, dropped the way the interval row and the
    # per-block row are.
    ungranted_log = tmp_path / "attended_ungranted.jsonl"
    with open(ungranted_log, "a") as fh:
        fh.write(json.dumps({
            "author": "matthew", "minutes": 10.0, "source": "declared",
            "covers": ["cv_hall_block1"],
            "written_at": "2026-09-07T16:00:00",
        }, sort_keys=True) + "\n")
    assert _attended_hours(ungranted_log) == 0.0
    ungranted = read_block_leverage("cv_hall_block1",
                                    attended_log=ungranted_log,
                                    block_index=index)
    assert ungranted["attended_hours"] is None
    assert ungranted["ratio_reason"] == RATIO_REASON_NO_DECLARATION


# ---------------------------------------------------------------------
# BL-5 (Matthew's ruling of 2026-09-08 09:30): "a machine-written
# attendance declaration does not count as review"
# ---------------------------------------------------------------------

def test_a_machine_written_declaration_reads_as_unreviewed(tmp_path):
    """``writer="machine"`` is additive: a row written without it (the
    first block here) reads exactly as every declaration always has,
    and a row written with it (the second) is real minutes on disk that
    still reads unreviewed, under its own reason rather than the
    no-declaration one -- a row that does not count is not the same
    fact as no row at all.

    ``append_attended`` also refuses any ``writer`` value that is not
    ``"machine"``, the same way it refuses an unknown ``source``: the
    field has exactly one meaning and no synonym for "human" is needed
    because omitting it already means that.

    Revert-verify (live, this session): remove the ``machine_decls``
    filter in ``resolve_attended_hours`` and this fails by name -- the
    second block's ``ratio_reason`` reads ``None`` and ``ratio_ok`` is
    ``True`` at 12.0, the same as the first block, instead of
    ``RATIO_REASON_MACHINE_WRITTEN``. Restored, re-passed.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    append_block_index(index, block="human-reviewed", run_lock_hours=1.0,
                       grant_entry=GRANT_ENTRY)
    append_block_index(index, block="machine-written", run_lock_hours=1.0,
                       grant_entry=GRANT_ENTRY)

    append_attended(log, author="matthew", minutes=5.0, source="declared",
                    covers=["human-reviewed"], block_index=index)
    append_attended(log, author="orchestrator", minutes=5.0,
                    source="measured", covers=["machine-written"],
                    block_index=index, writer=ATTENDED_WRITER_MACHINE)

    rows = [json.loads(line) for line in log.read_text().splitlines()
           if line.strip()]
    assert "writer" not in rows[0], (
        "a declaration written without `writer` must not gain one")
    assert rows[1]["writer"] == "machine"

    reviewed = read_block_leverage("human-reviewed", attended_log=log,
                                   block_index=index)
    assert reviewed["ratio"] == 12.0
    assert reviewed["ratio_ok"] is True
    assert reviewed["ratio_reason"] is None

    machine = read_block_leverage("machine-written", attended_log=log,
                                  block_index=index)
    assert machine["attended_hours"] is None
    assert machine["attended_source"] == ATTENDED_SOURCE_UNREVIEWED
    assert machine["ratio"] is None
    assert machine["ratio_ok"] is False
    assert machine["ratio_reason"] == RATIO_REASON_MACHINE_WRITTEN
    assert machine["ratio_reason"] != RATIO_REASON_NO_DECLARATION, (
        "a row that does not count as review is not the same fact as "
        "no row at all")

    for bad in ("human", "ci-bot", "", "declared"):
        with pytest.raises(AttendedSourceError):
            append_attended(log, author="matthew", minutes=1.0,
                            source="declared", covers=["human-reviewed"],
                            block_index=index, writer=bad)


def test_a_machine_written_row_supersedes_the_declaration_it_names(tmp_path):
    """The ledger problem BL-5 exists to fix: a batch was already
    reviewed under a declaration that turns out to be machine-written,
    and the log the declaration lives in is append-only (git-tracked
    and hash-pinned by a committed receipt, so an in-place edit would
    silently break the pin). The honest correction is a new row naming
    the SAME batch and marked ``writer="machine"`` -- it supersedes the
    old row's standing rather than adding a second (fictitious) review
    beside it, and the match is by the set of covered blocks, not list
    order, so the correcting row need not reproduce the original's
    ordering.

    Both rows stay on disk (the log is still append-only; nothing is
    rewritten), but only the superseding row decides the reading.

    Revert-verify (live, this session): remove the ``machine_batches``
    collapse in ``_attended_rows`` and this fails by name -- the block's
    ``ratio`` comes back at 12.0 and ``ratio_ok`` True, the original
    human reading, instead of unreviewed. Restored, re-passed.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    for block in ("blk-a", "blk-b"):
        append_block_index(index, block=block, run_lock_hours=0.5,
                           grant_entry=GRANT_ENTRY)

    append_attended(log, author="orchestrator", minutes=5.0,
                    source="measured", covers=["blk-a", "blk-b"],
                    block_index=index,
                    now_fn=lambda: "2026-09-07T18:49:18")

    before = read_block_leverage("blk-a", attended_log=log,
                                 block_index=index)
    assert before["ratio"] == 12.0
    assert before["ratio_ok"] is True
    assert before["attended_source"] == "measured"

    # The superseding row: same batch, reverse order, marked machine.
    append_attended(log, author="orchestrator", minutes=5.0,
                    source="measured", covers=["blk-b", "blk-a"],
                    block_index=index, writer=ATTENDED_WRITER_MACHINE,
                    now_fn=lambda: "2026-09-08T09:41:00")

    lines = [ln for ln in log.read_text().splitlines() if ln.strip()]
    assert len(lines) == 2, (
        "the original row must still be on disk -- nothing is edited")

    after_a = read_block_leverage("blk-a", attended_log=log,
                                  block_index=index)
    after_b = read_block_leverage("blk-b", attended_log=log,
                                  block_index=index)
    for reading in (after_a, after_b):
        assert reading["attended_hours"] is None
        assert reading["attended_source"] == ATTENDED_SOURCE_UNREVIEWED
        assert reading["ratio"] is None
        assert reading["ratio_ok"] is False
        assert reading["ratio_reason"] == RATIO_REASON_MACHINE_WRITTEN

    # A second declaration that does NOT reproduce the machine row's
    # exact covers is an ordinary additional review, not a supersession
    # -- the collapse is scoped to an exact batch match.
    log2 = tmp_path / "attended_partial.jsonl"
    append_attended(log2, author="orchestrator", minutes=5.0,
                    source="measured", covers=["blk-a", "blk-b"],
                    block_index=index)
    append_attended(log2, author="orchestrator", minutes=1.0,
                    source="measured", covers=["blk-a"],
                    block_index=index, writer=ATTENDED_WRITER_MACHINE)
    partial = read_block_leverage("blk-b", attended_log=log2,
                                  block_index=index)
    assert partial["ratio_reason"] is None, (
        "a machine row covering a DIFFERENT batch must not supersede "
        "a declaration it does not name")


# ---------------------------------------------------------------------
# FORGE-FIX-4: an unreadable watchdog input is a trip, not a blind spot
# ---------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["unlink", "chmod"])
def test_root_state_made_unreadable_mid_block_trips_the_watchdog(tmp_path, mode):
    """A monotone, never-misbehaving child with a valid `root_state_sha`,
    whose sandboxed root-state copy is DELETED (or made unreadable) out
    from under the poll loop partway through the block.

    Before FORGE-FIX-4 this switched condition 3 off for the rest of the
    block instead of tripping it: `_sha_of_file` returns None on any
    OSError (`src/forge/block.py:257-258` at HEAD `4986043`) and
    `wrongful_reset` skipped the comparison whenever `current_root_sha`
    was None (`:381`), so the block ran to `stop:"complete"` and reached
    `_bank_solutions`. `write_solution=True` here so `banked == []` is a
    real assertion and not vacuously true for want of anything to bank.

    Revert-verify (live, this session), both modes: deleting the
    `if root_state_seen and current_root_sha is None` branch from
    `wrongful_reset` puts the block back on `stop:"complete"`,
    `watchdog_trips:0`, `banked:["out/sandbox/sol_0.json"]` -- fails on
    the first assertion by name. Restored, re-passed. Separately,
    initialising `root_state_seen = False` instead of
    `root_state_path is not None` in `run_block` fails the same way
    (nothing ever sets the latch once the file stops reading).
    """
    root_path, correct_sha = _write_root_state(tmp_path)
    rows = [{"cells": i, "steps": i} for i in range(1, 41)]
    script = _write_fixture(tmp_path, "root_lost", rows=rows,
                            row_interval=0.03, write_solution=True,
                            exit_after_rows=False)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script, root_state_path=root_path,
                      root_state_sha=correct_sha, max_secs=5.0)
    copy_path = tmp_path / "out" / "sandbox" / f"root_state{root_path.suffix}"

    def _break_after_delay():
        deadline = time.time() + 2.0
        while not copy_path.exists() and time.time() < deadline:
            time.sleep(0.005)
        if mode == "unlink":
            copy_path.unlink()
        else:
            os.chmod(copy_path, 0o000)

    breaker = threading.Thread(target=_break_after_delay, daemon=True)
    breaker.start()
    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)
    breaker.join(timeout=2.0)
    if mode == "chmod" and copy_path.exists():
        os.chmod(copy_path, 0o644)

    assert receipt["stop"] == "abort"
    assert receipt["abort_reason"] == "root_state_lost"
    assert receipt["watchdog_trips"] == 1
    assert receipt["aborted"] is True
    assert receipt["banked"] == []
    assert receipt["positive_control"]["caught"] is False


def test_child_run_lock_made_unreadable_mid_block_trips_the_watchdog(tmp_path):
    """The same blind spot on condition 4. The child writes its own
    `.run.lock`, the runner reads it, and then the lock is truncated to
    garbage out from under the loop while the child is still running.

    `run_lock.read_lock` returns None for a missing OR unparseable lock
    (`src/utils/run_lock.py:100-101`), so before FORGE-FIX-4 the holder
    comparison went off for the rest of the block. Truncation rather
    than deletion here so the case being pinned is the "garbled" half of
    that `None`, which no unlink test would reach.

    Revert-verify (live, this session): deleting the `if lock_unreadable`
    branch from `wrongful_reset` runs the block to `stop:"budget"` with
    `watchdog_trips:0` -- fails the first assertion by name. Restored,
    re-passed.
    """
    rows = [{"cells": i, "steps": i} for i in range(1, 41)]
    script = _write_fixture(tmp_path, "lock_lost", rows=rows,
                            row_interval=0.03, exit_after_rows=False,
                            write_own_run_lock=True)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script, max_secs=5.0)
    lock_path = tmp_path / "out" / ".run.lock"

    def _garble_after_delay():
        deadline = time.time() + 2.0
        while not lock_path.exists() and time.time() < deadline:
            time.sleep(0.005)
        time.sleep(0.05)  # let at least one poll read it intact
        lock_path.write_text("not-a-pid\n")

    garbler = threading.Thread(target=_garble_after_delay, daemon=True)
    garbler.start()
    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)
    garbler.join(timeout=2.0)

    assert receipt["stop"] == "abort"
    assert receipt["abort_reason"] == "lock_unreadable"
    assert receipt["watchdog_trips"] == 1


def test_child_releasing_its_own_lock_on_a_clean_exit_is_not_a_trip(tmp_path):
    """The regression the `lock_seen` latch could have introduced, and
    the reason it is dropped again when the child is gone.

    A well-behaved child unlinks its own `.run.lock` as it exits (the
    real solver registers that unlink with atexit). The poll after that
    exit reads the lock as None having read it as the child's pid a
    moment earlier, which is the same `None` the new condition trips
    on. It must not: the child is dead, the lock went with it, the block
    stopped cleanly and its solution is banked. This is why
    `lock_unreadable` is `holder is None AND lock_path.exists()` and not
    a latch on "the lock was readable once": the first draft of this fix
    used the latch, de-latched on `not _pid_alive(child_pid)`, and this
    test caught it failing intermittently -- atexit unlinks the lock
    BEFORE the process dies, so a poll can land inside that window and
    see a live child with no lock.

    Revert-verify (live, this session): widening the condition to
    `lock_unreadable = holder is None` (dropping the `and
    lock_path.exists()`) turns every clean-exiting child that holds a
    lock into `stop:"abort"`, `abort_reason:"lock_unreadable"`,
    `banked:[]` -- fails all three assertions below by name. Restored,
    re-passed.
    """
    script = _write_fixture(
        tmp_path, "lock_clean_exit",
        rows=[{"cells": 10, "steps": 10}, {"cells": 20, "steps": 20}],
        row_interval=0.03, write_solution=True, exit_after_rows=True,
        write_own_run_lock=True, release_run_lock_on_exit=True)
    claims, grant_state = _grant_paths(tmp_path)
    plan = _make_plan(tmp_path, script, max_secs=5.0)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims, grant_state_path=grant_state,
        poll_interval=0.01, term_grace_s=1.0, kill_grace_s=1.0)

    assert receipt["stop"] == "complete"
    assert receipt["watchdog_trips"] == 0
    assert receipt["banked"] == ["out/sandbox/sol_0.json"]


def test_wrongful_reset_catches_a_root_state_that_stopped_reading():
    got = wrongful_reset(None, None, root_state_sha="aaa",
                         current_root_sha=None, root_state_seen=True)
    assert got == {"reason": "root_state_lost"}


def test_wrongful_reset_catches_a_lock_that_stopped_reading():
    got = wrongful_reset(None, None, lock_holder_pid=None, child_pid=111,
                         lock_unreadable=True)
    assert got == {"reason": "lock_unreadable"}


def test_wrongful_reset_still_ignores_a_file_it_has_never_read():
    """The default both ways round: a caller that has not yet read the
    root state or the lock keeps the old "nothing to compare" reading,
    so a pre-launch or unit call site cannot manufacture a trip out of
    a file that was simply never there."""
    assert wrongful_reset(None, None, root_state_sha="aaa",
                          current_root_sha=None) == {"reason": None}
    assert wrongful_reset(None, None, lock_holder_pid=None,
                          child_pid=111) == {"reason": None}


# ---------------------------------------------------------------------
# The grant's block ceiling, enforced by the runner that launches the
# block (PROPOSAL.md line 8 of the second cv_hall grant; hard rule 7 --
# a method correction lands in the tool that runs the method).
#
# "At most 5 blocks under this grant" lived at CLAIMS.md:999 and nowhere
# in src/ or scripts/. It held five times out of five because five
# hand-rolled drivers each summed the spend for themselves
# (docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/driver.py:305,
# :672, :695-700), which is a bet repeated five times, not a bound.
# src/forge/grant.py holds the arithmetic; these tests are what make it
# bind on run_block.
# ---------------------------------------------------------------------

def _spend_grant(wall_dir: Path, grant_entry: str, blocks: int) -> Path:
    """``blocks`` cycle receipts under ``wall_dir``, one granted block
    each, in the shape ``src/forge/grant.py::blocks_spent_under_grant``
    sums: ``<wall_dir>/<cycle>/cycle_receipt.json`` carrying its own
    ``grant_entry`` and ``blocks_under_grant``. Same shape as the five
    real ones under ``docs/receipts/forge/cv_hall/``."""
    wall_dir.mkdir(parents=True, exist_ok=True)
    for i in range(blocks):
        cycle = wall_dir / f"block{i + 1:02d}_arm_20260908T00000{i % 10}"
        cycle.mkdir(parents=True, exist_ok=True)
        (cycle / "cycle_receipt.json").write_text(json.dumps({
            "grant_entry": grant_entry,
            "blocks_under_grant": 1,
        }))
    return wall_dir


def _default_wall_dir(tmp_path: Path, wall_id: str = "gate_wall") -> Path:
    """Where ``run_block`` looks for a grant's spend when the plan names
    no ``grant_wall_dir``: ``<repo>/runs/forge/<wall_id>``, and the
    tests run with ``repo=tmp_path``. Seeding this path rather than
    passing an explicit one keeps the default resolution under test,
    since the default is what a driver relies on."""
    return tmp_path / "runs" / "forge" / wall_id


def test_the_22nd_block_under_a_21_block_grant_is_refused_before_launch(
        tmp_path):
    """The second cv_hall grant is 21 blocks (PROPOSAL.md line 1, and
    the entry's own "at most 21 blocks under this grant"). Two halves,
    because a ceiling that refuses everything is not a ceiling.

    Half 1, the bound: 21 cycle receipts already spent under this grant,
    ``grant_blocks_allowed`` 21, and a 22nd block is refused
    ``grant_blocks_exhausted`` before ``launch_fn`` is reached -- the
    spy raises if it is called, so a regression fails here rather than
    by silently starting a 22nd child. The refusal names the grant and
    carries its arithmetic (21 spent of 21 allowed, spending 1) in the
    receipt rather than only in a message.

    Half 2, anti-vacuity: the same grant with 20 spent admits the 21st,
    which launches and stops ``complete``. Without this half, deleting
    ``blocks_spent_under_grant``'s ``grant_entry`` filter (or returning
    a constant over the ceiling) would still pass half 1.

    Revert-verify: change ``spent + spending > allowed`` in
    ``src/forge/grant.py::assert_grant_has_room`` to ``>= allowed + 2``
    (one block of slack) -- half 1 fails by name, reading
    ``abort_reason`` None where it expects ``grant_blocks_exhausted``,
    and half 2 still passes. Deleting the whole ceiling call in
    ``run_block`` fails half 1 on the launch spy instead
    (``AssertionError: run_block launched a child after a refusal that
    must precede launch``).
    """
    claims, grant_state = _grant_paths(tmp_path)
    wall_dir = _default_wall_dir(tmp_path)

    # Half 1: the grant is spent, the 22nd block never launches.
    _spend_grant(wall_dir, GRANT_ENTRY, 21)
    script = _write_fixture(tmp_path, "never_launched_22nd",
                            rows=[{"cells": 10, "steps": 100}])
    plan = _make_plan(tmp_path, script, cycle_id="block22",
                      grant_blocks_allowed=21, out=tmp_path / "out22")

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims,
        grant_state_path=grant_state, launch_fn=_forbidden_launch,
        poll_interval=0.01)

    assert receipt["abort_reason"] == "grant_blocks_exhausted"
    assert receipt["aborted"] is True
    assert receipt["stop"] == "abort"
    assert receipt["banked"] == []
    assert receipt["grant_ceiling"] == {
        "grant_entry": GRANT_ENTRY, "allowed": 21, "spent": 21,
        "spending": 1, "wall_dir": str(wall_dir), "refused": True,
    }
    # The refusal is written where the block would have run, not only
    # returned: a driver reading the tree afterwards sees why.
    on_disk = json.loads(
        (tmp_path / "out22" / "block_receipt.json").read_text())
    assert on_disk["abort_reason"] == "grant_blocks_exhausted"

    # Half 2: one block of room left, and the 21st takes it.
    other = tmp_path / "wall21"
    _spend_grant(other, GRANT_ENTRY, 20)
    script21 = _write_fixture(
        tmp_path, "the_21st",
        rows=[{"cells": 10, "steps": 100}, {"cells": 20, "steps": 200}],
        exit_after_rows=True)
    plan21 = _make_plan(tmp_path, script21, cycle_id="block21",
                        grant_blocks_allowed=21, grant_wall_dir=other,
                        out=tmp_path / "out21")

    receipt21 = run_block(
        plan21, repo=tmp_path, claims_path=claims,
        grant_state_path=grant_state, poll_interval=0.01)

    assert receipt21["abort_reason"] is None
    assert receipt21["stop"] == "complete"
    assert receipt21["grant_ceiling"] == {
        "grant_entry": GRANT_ENTRY, "allowed": 21, "spent": 20,
        "spending": 1, "wall_dir": str(other), "refused": False,
    }


def test_a_plan_naming_a_grant_with_no_block_count_is_refused(tmp_path):
    """``grant_blocks_allowed`` is required of every plan that names a
    grant, and is not defaulted. The defect this whole check exists to
    close is a driver forgetting to carry the ceiling; a default here
    would make exactly that failure silent, and a silent ceiling is the
    bet the five hand-rolled drivers already made.

    Revert-verify: default the field (``grant_blocks_allowed =
    plan.get("grant_blocks_allowed", 21)``) in ``run_block`` -- this
    test fails on the launch spy, because the block then launches.
    """
    claims, grant_state = _grant_paths(tmp_path)
    script = _write_fixture(tmp_path, "never_launched_unbounded",
                            rows=[{"cells": 10, "steps": 100}])
    plan = _make_plan(tmp_path, script, grant_blocks_allowed=None)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims,
        grant_state_path=grant_state, launch_fn=_forbidden_launch,
        poll_interval=0.01)

    assert receipt["abort_reason"] == "grant_blocks_unbounded"
    assert receipt["aborted"] is True
    assert receipt["stop"] == "abort"
    assert receipt["grant_ceiling"] is None


def test_blocks_in_flight_count_against_the_ceiling_before_a_cycle_receipt(
        tmp_path):
    """A cycle receipt is written once, after the cycle's blocks have
    run, so the sum over receipts cannot see the cycle that is still
    running. ``forge_cycle``'s smallest full cycle spends three blocks
    under the grant, and without the in-flight term the second and
    third of them would each read the same stale spend and the cycle
    could overrun its grant by two.

    20 spent of 21 allowed with one block of this cycle already in
    flight is 22, and it is refused. The launch spy proves it is
    refused before a child starts.

    Revert-verify: drop the term (``spending=1`` in ``run_block``'s
    ceiling call) -- this test fails on the launch spy, since 20 + 1 is
    inside 21.
    """
    claims, grant_state = _grant_paths(tmp_path)
    wall_dir = _default_wall_dir(tmp_path)
    _spend_grant(wall_dir, GRANT_ENTRY, 20)
    script = _write_fixture(tmp_path, "never_launched_in_flight",
                            rows=[{"cells": 10, "steps": 100}])
    plan = _make_plan(tmp_path, script, grant_blocks_allowed=21,
                      grant_blocks_in_flight=1)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims,
        grant_state_path=grant_state, launch_fn=_forbidden_launch,
        poll_interval=0.01)

    assert receipt["abort_reason"] == "grant_blocks_exhausted"
    assert receipt["grant_ceiling"]["spent"] == 20
    assert receipt["grant_ceiling"]["spending"] == 2
    assert receipt["grant_ceiling"]["allowed"] == 21


def test_the_positive_control_is_not_one_of_the_grants_blocks(tmp_path):
    """The control block does not count against the allowance
    (CLAIMS.md addendum of 2026-09-03: "It does not count toward the
    five ... it searches nothing and banks nothing"), so a spent grant
    must not refuse it on the ceiling. The exemption is keyed on the
    plan's own ``inject_wrongful_reset``, which is what makes a block
    the control, rather than on a tag a caller writes.

    The grant is fully spent (21 of 21) and this block still launches
    and completes, with no ``grant_ceiling`` reading of its own because
    it took none of the grant.

    Revert-verify: delete the ``if not injected:`` guard in
    ``run_block`` -- this test fails at ``stop == "complete"``, reading
    ``abort`` with ``abort_reason`` ``grant_blocks_exhausted``.
    """
    claims, grant_state = _grant_paths(tmp_path)
    wall_dir = _default_wall_dir(tmp_path)
    _spend_grant(wall_dir, GRANT_ENTRY, 21)
    # Monotone rows and no --root-state, so the injection has nothing to
    # act on and the child exits on its own: this test is about the
    # ceiling exemption, not about the watchdog, which
    # test_positive_control_injected_reset_is_caught owns.
    script = _write_fixture(
        tmp_path, "the_control",
        rows=[{"cells": 10, "steps": 100}, {"cells": 20, "steps": 200}],
        exit_after_rows=True)
    plan = _make_plan(tmp_path, script, cycle_id="pc", inject=True,
                      grant_blocks_allowed=21)

    receipt = run_block(
        plan, repo=tmp_path, claims_path=claims,
        grant_state_path=grant_state, poll_interval=0.01)

    assert receipt["stop"] == "complete"
    assert receipt["abort_reason"] is None
    assert receipt["grant_ceiling"] is None


class InjectedKill(BaseException):
    """Stands in for SIGKILL landing in the middle of a receipt write.
    A ``BaseException`` so nothing in the writer's ``except Exception``
    paths can swallow it, the same way a real kill cannot be caught."""


def _kill_mid_write(monkeypatch):
    """Make every ``Path.write_text`` write the first half of its data
    and then die. Returns the list of paths the kill landed in, so a
    test can check the half-written file is the temp file and not the
    receipt a reader opens."""
    real = Path.write_text
    torn = []

    def half_then_die(self, data, *args, **kwargs):
        real(self, data[: len(data) // 2], *args, **kwargs)
        torn.append(Path(self))
        raise InjectedKill(f"killed mid-write of {self}")

    monkeypatch.setattr(Path, "write_text", half_then_die)
    return torn


def test_block_receipt_killed_mid_write_is_never_half_on_disk(
        tmp_path, monkeypatch):
    """BL-64. A reader of ``block_receipt.json`` sees the whole receipt
    or no receipt, never a torn one. The write goes through a temp file
    in the same directory and lands by ``os.replace``, the pattern
    ``forge_grant_driver.py::write_json`` already uses for
    ``run_summary.json``; the driver rewrites the block receipt a second
    time after ``run_block`` wrote it, and the close script reads it
    while the run is live.

    Two kills are injected: one in the first write, after which the
    receipt must not exist at all; one in a rewrite over a complete
    receipt, after which the file on disk must still parse and still
    say what the first write said.

    Revert-verify: put ``path.write_text(...)`` back in
    ``write_block_receipt`` and the first kill leaves a half-written
    ``block_receipt.json`` (``exists()`` is true), and the second leaves
    one ``json.loads`` refuses.
    """
    whole = {f: None for f in GRANT_RECEIPT_FIELDS}
    whole["positive_control"] = {f: None for f in GRANT_POSITIVE_CONTROL_FIELDS}
    whole["stop"] = "complete"
    out = tmp_path / "out"
    path = out / "block_receipt.json"

    torn = _kill_mid_write(monkeypatch)
    with pytest.raises(InjectedKill):
        write_block_receipt(dict(whole), out)
    assert torn and torn[0].parent == out and torn[0] != path, (
        "the kill did not land in a temp file beside the receipt")
    assert not path.exists(), "a half-written receipt is on disk"
    monkeypatch.undo()

    first = write_block_receipt(dict(whole), out)
    assert first == path
    before = json.loads(path.read_text())
    assert before["stop"] == "complete"

    torn = _kill_mid_write(monkeypatch)
    rewrite = dict(whole)
    rewrite["stop"] = "rewritten"
    with pytest.raises(InjectedKill):
        write_block_receipt(rewrite, out)
    assert torn and torn[0] != path
    after = json.loads(path.read_text())
    assert after == before, "a torn rewrite reached the receipt a reader opens"


def test_receipt_write_failure_leaves_no_index_row(tmp_path, monkeypatch):
    """BL-63. ``run_block`` writes the receipt first and the index row
    second, so a block whose receipt write fails leaves no index row:
    an index row always has a receipt behind it. Before this the row
    went down first, inside ``try/except OSError: pass``, and a disk
    that filled between the two writes left a row in ``blocks.jsonl``
    pointing at a receipt that did not exist, with the night halted
    ``block_runner_raised`` and the grant slot spent.

    The failure is injected at ``write_json_atomic``, the one disk
    write the receipt goes through, as the ``ENOSPC`` the finding names.
    The same block then runs again with the injection lifted, as the
    control that proves the row is written at all on the clean path
    and names the receipt that is on disk.

    Revert-verify: put the index append back above ``_finish`` and the
    first assertion fails by name, one row in ``blocks.jsonl`` for a
    block with no ``block_receipt.json``.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"

    def disk_full(path, obj):
        raise OSError(28, "No space left on device", str(path))

    monkeypatch.setattr(block_module, "write_json_atomic", disk_full)
    with pytest.raises(OSError) as raised:
        _twenty_minute_block(tmp_path, "nospc", attended_log=log,
                             block_index=index)
    assert raised.value.errno == 28
    assert not (tmp_path / "out_nospc" / "block_receipt.json").exists()
    assert not index.exists() or index.read_text() == "", (
        "an index row was written for a block with no receipt:\n"
        + index.read_text())

    monkeypatch.undo()
    receipt = _twenty_minute_block(tmp_path, "clean", attended_log=log,
                                   block_index=index)
    receipt_file = tmp_path / "out_clean" / "block_receipt.json"
    assert receipt_file.exists()
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    assert [r["block"] for r in rows] == ["cyc-clean"]
    assert rows[0]["receipt_path"] == str(receipt_file)
    assert rows[0]["grant_entry"] == GRANT_ENTRY
    assert round(rows[0]["run_lock_hours"], 4) == receipt["run_lock_hours"]


def test_index_append_failure_is_not_swallowed(tmp_path, monkeypatch):
    """BL-63, the other half. An index write that fails propagates out
    of ``run_block`` with the receipt already on disk, instead of being
    dropped by ``except OSError: pass`` with no field anywhere saying
    the block has no durable row. The driver's ``block_runner_raised``
    halt then lands on a block whose receipt a person can read.

    Revert-verify: wrap the ``append_block_index`` call at the end of
    ``run_block`` in ``try/except OSError: pass`` again and
    ``pytest.raises`` fails by name, the block returning complete with
    no row and no error.
    """
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"

    def unwritable_index(index_path, **kwargs):
        raise OSError(30, "Read-only file system", str(index_path))

    monkeypatch.setattr(block_module, "append_block_index", unwritable_index)
    with pytest.raises(OSError) as raised:
        _twenty_minute_block(tmp_path, "rofs", attended_log=log,
                             block_index=index)
    assert raised.value.errno == 30
    on_disk = json.loads(
        (tmp_path / "out_rofs" / "block_receipt.json").read_text())
    assert on_disk["stop"] == "budget" and on_disk["aborted"] is False
    assert on_disk["cycle_id"] == "cyc-rofs"
    assert not index.exists()
