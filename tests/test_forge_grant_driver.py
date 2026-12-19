"""scripts/forge_grant_driver.py -- the unattended loop for
FORGE-GRANT-cv_hall-2026-09-08.

Every block here is a fake: a stub ``run_block`` that writes a
progress.jsonl and a receipt, and a stub ``forge_cycle`` that writes a
control-only cycle receipt. No emulator and no solver. One test
replaces the reader ``_default_process_rows`` calls, so that reader can
be exercised against a process table that could not be read; it reads no
real process table. Two tests start one ``/bin/sleep`` each, to give a
box lock a live pid to belong to, and kill it in a ``finally``. The box
lock every test here touches is a file under ``tmp_path``, never the
machine's own. What is real is everything the driver is supposed to get
right around them: which arm a block belongs to, that one frozen
proposal per arm is reused, that the spend on disk is what the ceiling
reads, that a control which does not catch stops the run rather than
spinning it, that the stop file and the quiet gate are consulted before
a launch, and that the ledger text the driver renders passes the
ledger's own vocabulary check for every arm at every block number the
grant can reach.

Each test's own docstring names the corruption it is meant to catch,
stated so it can be revert-verified one at a time when the box is free.
Nothing here has been run yet, so every one of those is a prediction
about this file, not a receipt from it.
"""
from __future__ import annotations

import ast
import dataclasses
import itertools
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.forge import block as block_mod  # noqa: E402
from src.forge import grant as grant_mod  # noqa: E402
from src.forge import loop as loop_mod  # noqa: E402
from src.forge import proposal as proposal_mod  # noqa: E402
from src.forge import registry as registry_mod  # noqa: E402
from src.forge.ledger import VocabularyViolation, check_vocabulary  # noqa: E402
from src.forge.registry import ARMS, REFERENCE_KIND  # noqa: E402
from src.utils import box_lock  # noqa: E402

import forge_grant_driver as driver_mod  # noqa: E402

DRIVER_PATH = ROOT / "scripts" / "forge_grant_driver.py"

BUNDLE = {
    "wall_id": "cv_hall",
    "mechanism_class": [{"class": "KEY_BLIND",
                         "certainty": "confirmed_by_receipt",
                         "receipt": "docs/proposals/"
                                    "gate_opener_arm_2026-08-11.md:139-215"}],
    # An empty series, so `design_proposals` falls back to the arm's own
    # registered pin default rather than a span read off a bundle this
    # file would then have to keep in step with the real one.
    "cell_rate_history": {"certainty": "confirmed_by_receipt", "data": []},
    "arms_tried": [],
    "missing": [],
}

#: The pin the five spent blocks ran, and the value the redundancy
#: waiver is written for. `design_proposals` produces it from the
#: registry default only when that default is what the arm carries, so
#: the fixture below sets ortho's registered pin to it rather than
#: leaning on a bundle span.
PIN = driver_mod.GRANT1_ORTHO_PIN_SECS

#: A three-arm pool: the registry's own entries with gate_opener's K0
#: halt lifted, which is the single edit that takes the pool from k = 2
#: to the k = 3 the grant signed, and ortho pinned at the spent blocks'
#: value.
def _k3_arms():
    arms = []
    for arm in ARMS:
        if arm.name == "gate_opener":
            arm = dataclasses.replace(arm, status="FORGE-PENDING-VALIDATION")
        if arm.name == "ortho":
            knobs = dict(arm.knobs)
            knobs["--ortho-pin-secs"] = PIN
            arm = dataclasses.replace(arm, knobs=knobs)
        arms.append(arm)
    return tuple(arms)


K3_ARMS = _k3_arms()
K2_ARMS = tuple(a for a in K3_ARMS if a.name != "gate_opener")


# ---------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------

def _progress_rows(n=17, first=60, spacing=60, base_cells=600,
                   step_cells=250, pin_after=8):
    """A block's progress grid: 17 rows at 60 second spacing, first
    elapsed_s 60 and last 998, the shape all five spent blocks carry.
    `pinned_secs` rises from the row `pin_after` onward, so the pin
    clock has one stretch to read."""
    rows = []
    pinned = 0
    for i in range(n):
        elapsed = first + i * spacing
        if i == n - 1:
            elapsed = 998
        pinned = pinned + spacing if i >= pin_after else 0
        rows.append({"elapsed_s": elapsed,
                     "cells": base_cells + i * step_cells,
                     "pinned_secs": pinned,
                     "steps": 1000 * (i + 1),
                     "solutions": 0})
    return rows


def _full_receipt(plan, *, stop="budget", aborted=False, abort_reason=None,
                  injected_done=False, caught=False, trips=0):
    return {
        "wall_id": plan["wall_id"], "cycle_id": plan["cycle_id"],
        "grant_entry": plan.get("grant_entry"),
        "started": "2026-09-08T19:00:00", "ended": "2026-09-08T19:16:40",
        "stop": stop, "attended_hours": None, "attended_source":
        block_mod.ATTENDED_SOURCE_UNREVIEWED, "run_lock_hours": 0.2779,
        "ratio_machine_per_attended": None, "ratio_ok": False,
        "ratio_reason": block_mod.RATIO_REASON_NO_DECLARATION,
        "watchdog_trips": trips,
        "positive_control": {"injected": bool(injected_done),
                             "injected_done": injected_done,
                             "injected_sha": "aa" if injected_done else None,
                             "root_sha_at_trip": ("aa" if injected_done
                                                  else None),
                             "caught": caught, "banked_from_reset": 0},
        "fabricated_clears_unretracted": 0, "banked": [],
        "aborted": aborted, "abort_reason": abort_reason,
        "quarantined_solutions": None, "grant_ceiling": None,
        "root_state_path": None, "root_state_sha256_before": None,
        "root_state_sha256_after": None, "receipt_path": None,
    }


def fake_run_block(*, rows=None, aborted=False, abort_reason=None,
                   stop="budget"):
    """A stand-in for ``block.run_block``: writes the block's progress
    grid and its receipt where the real runner does, and records the
    plan it was handed."""
    calls = []

    def run(plan):
        calls.append(plan)
        out = Path(dict(zip(plan["cmd"], plan["cmd"][1:]))["--out"])
        out.mkdir(parents=True, exist_ok=True)
        grid = _progress_rows() if rows is None else rows
        (out / "progress.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in grid))
        receipt = _full_receipt(plan, stop=stop, aborted=aborted,
                               abort_reason=abort_reason)
        block_mod.write_block_receipt(receipt, out)
        return receipt

    run.calls = calls
    return run


def fake_forge_cycle(*, stop_reason=None, caught=True, on_disk=True):
    """A stand-in for ``loop.forge_cycle`` under
    ``stop_after_positive_control``: writes a control block receipt and
    a control-only cycle receipt (``blocks_under_grant`` 0, so it never
    moves the grant's spend) and returns the shape the real one does."""
    stop_reason = stop_reason or loop_mod.STOP_CONTROL_ONLY
    calls = []

    def cycle(wall_id, bundle, arms, arm_index, **kw):
        calls.append({"arm_index": arm_index, **kw})
        cycle_dir = Path(kw["out_base"]) / wall_id / kw["cycle_id"]
        pc_dir = cycle_dir / loop_mod.POSITIVE_CONTROL_TAG
        pc_dir.mkdir(parents=True, exist_ok=True)
        receipt = _full_receipt(
            {"wall_id": wall_id,
             "cycle_id": f"{kw['cycle_id']}-{loop_mod.POSITIVE_CONTROL_TAG}",
             "grant_entry": kw.get("grant_entry")},
            stop="abort", aborted=True,
            abort_reason="root_state_mismatch" if caught else "cells_decreased",
            injected_done=True, caught=caught, trips=1)
        if on_disk:
            block_mod.write_block_receipt(receipt, pc_dir)
        (cycle_dir / loop_mod.CYCLE_RECEIPT_NAME).write_text(json.dumps(
            {"grant_entry": kw.get("grant_entry"), "blocks_under_grant": 0,
             "cycle_id": kw["cycle_id"], "stop_reason": stop_reason}) + "\n")
        return {"wall_id": wall_id, "cycle_id": kw["cycle_id"],
                "arm": arms[arm_index].name,
                "cycle_verdict": loop_mod.CYCLE_VOID,
                "stop_reason": stop_reason,
                "positive_control": dict(receipt),
                "cycle_receipt_path": str(
                    cycle_dir / loop_mod.CYCLE_RECEIPT_NAME)}

    cycle.calls = calls
    return cycle


def _a_holder(*, pid, owner, kind="registered-run",
              reason="registered run 7 cell 3"):
    """One box_lock.Holder, built by hand rather than by taking a real
    lock, so a gate test needs no lock file and no live process."""
    return box_lock.Holder(
        pid=pid, pid_start="Tue Sep  9 09:00:00 2026", owner=owner,
        kind=kind, reason=reason, since="2026-09-09T09:00:00",
        until="2026-09-09T10:25:00",
        cmd=".venv/bin/python scripts/go_explore_solve.py",
        path=Path("/nonexistent/box.lock"))


def make_driver(tmp_path, *, arms=K3_ARMS, run_block=None, cycle=None,
                loadavg=(0.5, 0.5, 0.5), ps_rows=(), max_blocks=None,
                stop_file=None, out_dir=None, box_lock_path=None,
                lock_fn=None):
    """A driver wired to fakes and to a tmp tree: no repo path, no real
    clock, no process table, no sleeping.

    The box lock is a file under tmp_path and the holder reader is a
    stub that answers None, so nothing in this file reads or writes the
    machine's real box lock, and a suite run while a registered cell
    holds the box measures the same thing as one run on a free box.

    The clock advances a minute per reading, which is what makes the
    quiet gate's own 30 minute wait terminate in a test: with a real
    clock and a stubbed sleep it would probe a busy box forever."""
    # A ledger row has to name a commit, so the tmp tree has one.
    (tmp_path / ".git").mkdir(exist_ok=True)
    (tmp_path / ".git" / "HEAD").write_text("c" * 40 + "\n")
    sleeps = []
    ticks = itertools.count(0.0, 60.0)
    return driver_mod.GrantDriver(
        out_dir=out_dir or (tmp_path / "run"),
        repo=tmp_path,
        arms=arms,
        max_blocks=max_blocks,
        stop_file=stop_file,
        run_block_fn=run_block or fake_run_block(),
        forge_cycle_fn=cycle or fake_forge_cycle(),
        bundle_fn=lambda: dict(BUNDLE),
        loadavg_fn=lambda: loadavg,
        ps_fn=lambda: list(ps_rows),
        sleep_fn=sleeps.append,
        clock_fn=lambda: next(ticks),
        box_lock_path=box_lock_path or (tmp_path / "box.lock"),
        lock_fn=lock_fn or (lambda: None),
        free_gb_fn=lambda _p: 900.0,
        out_base=tmp_path / "runs" / "forge",
        attended_log=tmp_path / "runs" / "forge" / "attended.jsonl",
        block_index=tmp_path / "runs" / "forge" / "blocks.jsonl",
        grant_state_path=tmp_path / "runs" / "forge" / "grant_state.json",
        date="2026-09-08"), sleeps


# ---------------------------------------------------------------------
# The pool and the rotation
# ---------------------------------------------------------------------

def test_the_pool_is_read_from_the_registry_and_prices_only_two_sizes():
    """`resolve_pool` reads k off `registry.grant_pool` and refuses a
    pool size the grant never priced. The registry as it stands has
    gate_opener K0-HALTED, so the live pool is k = 2 at 20 blocks;
    lifting the halt gives k = 3 at 21. Corrupt: default `allowed` to
    21 for any k (drop the GRANT_BLOCKS_BY_K lookup and return 21) --
    the k = 2 case below then reads 20 blocks as 21, giving the
    fallback pool an eleventh block on one arm that the entry never
    granted, and this test fails on the `allowed` assertion.
    """
    k3 = driver_mod.resolve_pool(arms=K3_ARMS)
    assert k3["arm_names"] == ["baseline", "ortho", "gate_opener"]
    assert (k3["k"], k3["allowed"], k3["per_arm"]) == (3, 21, 7)

    k2 = driver_mod.resolve_pool(arms=K2_ARMS)
    assert k2["arm_names"] == ["baseline", "ortho"]
    assert (k2["k"], k2["allowed"], k2["per_arm"]) == (2, 20, 10)

    # The live registry today: gate_opener is halted, so grant_pool
    # leaves it out and the fallback is what a run would take.
    assert driver_mod.resolve_pool()["k"] == 2

    one_arm = tuple(a for a in K3_ARMS if a.kind == REFERENCE_KIND)
    with pytest.raises(ValueError, match="not a size this grant priced"):
        driver_mod.resolve_pool(arms=one_arm)


#: A CLAIMS.md with the grant's own section in it, cut to the three
#: things the gate reads: the heading, the sentence that requires the
#: addendum, and the 2026-09-08 waiver addendum whose BODY mentions the
#: fallback in passing. The waiver is here so the test proves the gate
#: reads leads and not bodies: a body grep would take the waiver as the
#: record the closeout says never landed.
GRANT2_SECTION = (
    "#### FORGE-GRANT-cv_hall-2026-09-08\n"
    "\n"
    "**FORGE-GRANT, cv_hall, second grant.** If gate_opener reads inert\n"
    "the pool is k = 2, baseline against ortho, 20 blocks. That fallback\n"
    "is landed as a dated addendum to this entry before block 1.\n"
    "\n"
    "**Addendum, 2026-09-08, the redundancy refuter is waived for "
    "replicate blocks and a reboot is a stop, SIGNED by Matthew.** The "
    "k = 3 arm pool and its k = 2 fallback stand exactly as stated.\n"
    "\n")

QUARANTINE = "## Quarantine\n\nNothing under it.\n"


def _fallback_addendum(date):
    return (f"**Addendum, {date}, the gate_opener smoke block read inert "
            f"and this grant runs at its k = 2 fallback, baseline against "
            f"ortho, 20 blocks, ten per arm.** Receipt at "
            f"docs/receipts/forge/smoke/gate_opener_2026-09-08/.\n\n")


def test_the_fallback_pool_refuses_at_launch_without_its_dated_addendum(
        tmp_path):
    """The grant says the k = 2 fallback "is landed as a dated addendum
    to this entry before block 1", and grant 2 ran twenty blocks with
    that addendum written at closeout (MISTAKES.md, 2026-09-09). So a
    pool that resolves to k = 2 is refused in preflight, before the
    control block and before any launch, unless the grant's own section
    of CLAIMS.md carries an addendum whose lead names the fallback and
    is dated on or before the run's start; the addendum found is what
    the start event records. Corrupt: drop the `k == FALLBACK_K` branch
    from `resolve_pool` -- the first driver below runs its block on a
    fallback nobody recorded, exactly as 2026-09-08 did, and this test
    fails on the missing refusal.
    """
    claims = tmp_path / "CLAIMS.md"
    claims.write_text(GRANT2_SECTION + QUARANTINE)

    # No addendum: refused, nothing launched, the refusal names the
    # addendum shape, the grant heading and the file.
    run_block = fake_run_block()
    cycle = fake_forge_cycle()
    driver, _s = make_driver(tmp_path, arms=K2_ARMS, run_block=run_block,
                             cycle=cycle, max_blocks=1)
    assert driver.run() == driver_mod.EXIT_REFUSED
    assert run_block.calls == [] and cycle.calls == []
    reason = driver.record["exit_reason"]
    assert "k = 2 fallback" in reason
    assert "**Addendum, YYYY-MM-DD, ... k = 2 ... fallback ...**" in reason
    assert driver_mod.GRANT in reason and str(claims) in reason
    assert "on or before 2026-09-08" in reason
    assert list(driver.out_dir.glob("refused_*.json"))
    assert not (driver.out_dir / driver_mod.RUN_SUMMARY_NAME).exists()

    # The dry run is the same preflight, so it refuses too.
    dry, _s = make_driver(tmp_path, arms=K2_ARMS, out_dir=tmp_path / "dry")
    assert dry.dry_run() == driver_mod.EXIT_REFUSED
    assert "k = 2 fallback" in dry.record["exit_reason"]

    # An addendum dated after the run started is a closeout, not the
    # record required before block 1.
    claims.write_text(GRANT2_SECTION + _fallback_addendum("2026-09-09")
                      + QUARANTINE)
    late, _s = make_driver(tmp_path, arms=K2_ARMS, out_dir=tmp_path / "late",
                           max_blocks=1)
    assert late.run() == driver_mod.EXIT_REFUSED
    assert "k = 2 fallback" in late.record["exit_reason"]

    # An addendum dated the day of the run, inside the grant's own
    # section: the run starts, and the start event carries it.
    claims.write_text(GRANT2_SECTION + _fallback_addendum("2026-09-08")
                      + QUARANTINE)
    run_block = fake_run_block()
    cycle = fake_forge_cycle()
    ok, _s = make_driver(tmp_path, arms=K2_ARMS, run_block=run_block,
                         cycle=cycle, out_dir=tmp_path / "ok", max_blocks=1)
    assert ok.run() == driver_mod.EXIT_CLEAN
    assert len(run_block.calls) == 1
    found = ok.record["pool"]["fallback_addendum"]
    assert found["date"] == "2026-09-08"
    assert "k = 2 fallback" in found["lead"]
    start = [e for e in ok.record["events"] if e["kind"] == "start"]
    assert start[0]["pool"]["fallback_addendum"] == found

    # The same addendum under a different grant's heading is not this
    # grant's record.
    claims.write_text("#### FORGE-GRANT-cv_hall-2026-09-01\n\n"
                      + _fallback_addendum("2026-09-08")
                      + GRANT2_SECTION + QUARANTINE)
    other, _s = make_driver(tmp_path, arms=K2_ARMS,
                            out_dir=tmp_path / "other", max_blocks=1)
    assert other.run() == driver_mod.EXIT_REFUSED

    # No CLAIMS.md at all: refused, naming the file it could not read.
    claims.unlink()
    gone, _s = make_driver(tmp_path, arms=K2_ARMS, out_dir=tmp_path / "gone",
                           max_blocks=1)
    assert gone.run() == driver_mod.EXIT_REFUSED
    assert "could not be read" in gone.record["exit_reason"]
    assert str(claims) in gone.record["exit_reason"]

    # The signed k = 3 pool needs no addendum and records none.
    signed, _s = make_driver(tmp_path, out_dir=tmp_path / "signed",
                             max_blocks=1)
    assert signed.run() == driver_mod.EXIT_CLEAN
    assert signed.record["pool"]["fallback_addendum"] is None


def test_the_real_ledger_carries_no_fallback_addendum_for_grant_two():
    """What the 2026-09-09 closeout recorded, read by the gate off the
    committed CLAIMS.md: grant 2's section has no dated addendum for the
    k = 2 fallback, and its waiver addendum's body says "its k = 2
    fallback" in passing. So the gate must read leads, not bodies, or
    the waiver stands in for a record the closeout says never landed.
    Corrupt: match `k = 2` and `fallback` anywhere in the addendum's
    paragraph instead of its lead -- the waiver matches and the first
    assertion fails. If a later addendum to grant 2 is ever dated before
    block 1, the closeout's own sentence is what this test contradicts.
    """
    text = (ROOT / "CLAIMS.md").read_text()
    section = driver_mod.grant_section(text, driver_mod.GRANT)
    assert section is not None
    assert "its k = 2 fallback" in section
    leads = [m.group("lead")
             for m in driver_mod.ADDENDUM_LEAD.finditer(section)]
    assert any("redundancy refuter is waived" in lead for lead in leads)
    assert driver_mod.fallback_addendum(
        text, grant=driver_mod.GRANT, k=2, date="2026-09-09") is None
    assert driver_mod.grant_section(text, "CLAIMS.md#FORGE-GRANT-nope") is None


def test_twenty_one_blocks_rotate_the_three_arms_seven_each(tmp_path):
    """The arm for block n is `round_robin_pick(grant_pool(...), n)`,
    so a full grant is baseline, ortho, gate_opener repeated seven
    times, and the block number it rotates on is the block's number
    UNDER THE GRANT (blocks already spent plus the loop's own), never
    the loop index.

    The grant is run here in two legs, eleven blocks and then ten,
    because one uninterrupted run cannot tell those two numbers apart:
    on a fresh grant the loop's own launch counter and the grant block
    number are equal at every step, so a rotation driven by either
    reads the same. The second leg is the discriminating one. It opens
    with eleven blocks already on disk and its own counter at zero.

    Corrupt: rotate on the loop counter instead of the grant block
    number (`round_robin_pick(pool, launched)`) -- leg two opens on
    `baseline` rather than on `gate_opener`, the concatenated order
    below is no longer baseline/ortho/gate_opener seven times, and
    baseline collects an eighth sample number.
    """
    leg1, _sleeps1 = make_driver(tmp_path, max_blocks=11)
    assert leg1.run() == driver_mod.EXIT_CLEAN
    assert leg1.record["blocks_spent_at_start"] == 0
    assert leg1.record["blocks_launched"] == 11

    # The second leg: its own --out, over the eleven cycle receipts the
    # first leg left on disk. The grant block number is eleven here
    # while this run's launch counter starts at zero, which is the one
    # place the two numbers can be told apart.
    leg2, _sleeps2 = make_driver(tmp_path, out_dir=tmp_path / "run2")
    assert leg2.run() == driver_mod.EXIT_CLEAN
    assert leg2.record["blocks_spent_at_start"] == 11
    assert leg2.record["blocks_launched"] == 10
    assert leg2.record["blocks"][0]["block_number"] == 11
    assert leg2.record["blocks"][0]["arm_id"] == "gate_opener"

    blocks = leg1.record["blocks"] + leg2.record["blocks"]
    order = [b["arm_id"] for b in blocks]
    assert len(order) == 21
    assert order == ["baseline", "ortho", "gate_opener"] * 7
    assert [b["block_number"] for b in blocks] == list(range(21))
    counts = {}
    for name in order:
        counts[name] = counts.get(name, 0) + 1
    assert counts == {"baseline": 7, "ortho": 7, "gate_opener": 7}
    # Each arm's own sample number runs 1 to 7 in order, across the
    # break between the two legs.
    for name in ("baseline", "ortho", "gate_opener"):
        samples = [b["arm_block_number"] for b in blocks
                   if b["arm_id"] == name]
        assert samples == [1, 2, 3, 4, 5, 6, 7]


def test_the_rotation_resumes_from_the_blocks_already_spent(tmp_path):
    """A run that starts with blocks already on disk continues the
    rotation rather than restarting it: with k = 3 and two blocks
    spent, the next block belongs to the third arm. Corrupt: start the
    block number at 0 instead of at the spend read off the cycle
    receipts -- the run below opens on `baseline`, a fourth baseline
    block lands in a grant that granted seven, and this test fails.
    """
    wall_dir = tmp_path / "runs" / "forge" / "cv_hall"
    for n in range(2):
        d = wall_dir / f"prior_{n}"
        d.mkdir(parents=True)
        (d / loop_mod.CYCLE_RECEIPT_NAME).write_text(json.dumps(
            {"grant_entry": driver_mod.GRANT, "blocks_under_grant": 1}))
    driver, _sleeps = make_driver(tmp_path, max_blocks=2)
    assert driver.run() == driver_mod.EXIT_CLEAN
    assert driver.record["blocks_spent_at_start"] == 2
    assert [b["arm_id"] for b in driver.record["blocks"]] == [
        "gate_opener", "baseline"]
    assert [b["block_number"] for b in driver.record["blocks"]] == [2, 3]


# ---------------------------------------------------------------------
# The frozen proposal
# ---------------------------------------------------------------------

def test_one_frozen_proposal_per_arm_is_reused_for_every_block(tmp_path):
    """Seven blocks of an arm run one configuration: the same frozen
    sha256 and byte-identical knobs in all seven plans. This is what
    the grant means by seven replicates, and it is why the redundancy
    check is waived rather than answered. Corrupt: design the proposal
    inside the loop and refute it against the real `arms_tried` (move
    the `frozen_arm_proposals` call under the `while`) -- the refuter
    rejects each ortho proposal as redundant with the block before it
    and `repair_proposal` multiplies `--ortho-pin-secs` by 1.25, so the
    seven plans carry 500.0, 625.0, 781.2, ... and both assertions
    below fail.
    """
    run_block = fake_run_block()
    driver, _sleeps = make_driver(tmp_path, run_block=run_block)
    assert driver.run() == driver_mod.EXIT_CLEAN

    for name in ("baseline", "ortho", "gate_opener"):
        shas = {b["proposal_frozen_sha256"]
                for b in driver.record["blocks"] if b["arm_id"] == name}
        assert len(shas) == 1, f"{name} ran more than one proposal: {shas}"

    def knobs_of(plan):
        pairs = dict(zip(plan["cmd"], plan["cmd"][1:]))
        return {k: v for k, v in pairs.items()
                if k.startswith("--ortho") or k.startswith("--gate")}

    ortho_plans = [knobs_of(p) for p in run_block.calls
                   if "--ortho" in p["cmd"]]
    assert len(ortho_plans) == 7
    assert all(k == ortho_plans[0] for k in ortho_plans[1:])
    assert ortho_plans[0]["--ortho-pin-secs"] == str(PIN)
    assert all(b["redundancy_waiver"] == driver_mod.REDUNDANCY_WAIVER
               for b in driver.record["blocks"])


def test_the_frozen_proposals_are_refuted_with_an_empty_arms_tried():
    """Purity, vacuity and budget still bind on the frozen proposal;
    redundancy is the one check the grant waives, and the waiver is
    implemented by refuting against an empty `arms_tried` rather than
    by deleting a check. Corrupt: pass the five spent blocks as
    `arms_tried` -- ortho's proposal is rejected as redundant, repaired
    to a pin of 625.0, and the pin assertion below fails.
    """
    pool = driver_mod.resolve_pool(arms=K3_ARMS)
    budget = {"max_secs": driver_mod.BLOCK_SECS,
              "max_steps": driver_mod.BLOCK_STEPS, "seed": 0,
              "control": "same seed, flag off"}
    frozen = driver_mod.frozen_arm_proposals(
        dict(BUNDLE), arms=K3_ARMS, pool=pool["pool"], budget=budget)
    assert sorted(f["arm_id"] for f in frozen.values()) == [
        "baseline", "gate_opener", "ortho"]
    by_name = {f["arm_id"]: f for f in frozen.values()}
    assert by_name["ortho"]["pin_secs"] == PIN
    assert by_name["ortho"]["repair_rounds"] == 0
    assert by_name["ortho"]["refuter_reasons"] == []
    assert by_name["baseline"]["pin_secs"] is None
    # The reference arm's block is `reference_proposal`, not a designed
    # one: it is scored, so `is_null` is False.
    assert by_name["baseline"]["proposal"]["is_null"] is False
    assert by_name["baseline"]["proposal"]["wall_class_addressed"] == (
        "reference")
    for f in frozen.values():
        assert f["frozen_sha256"] == proposal_mod.freeze_proposal(
            f["proposal"])
        assert f["redundancy_waiver"] == driver_mod.REDUNDANCY_WAIVER


def test_a_designed_pin_that_is_not_the_spent_blocks_value_is_refused(
        tmp_path):
    """The waiver says these blocks are replicates of the five already
    spent, so a designer that produces a different pin has broken the
    premise the waiver rests on, and the run halts before block 1
    instead of running a new configuration under a waiver written for
    the old one. Corrupt: drop the pin check from
    `frozen_arm_proposals` -- the call below returns a frozen proposal
    at 120.0 and this test fails on the missing refusal.
    """
    arms = []
    for arm in K3_ARMS:
        if arm.name == "ortho":
            knobs = dict(arm.knobs)
            knobs["--ortho-pin-secs"] = 120.0
            arm = dataclasses.replace(arm, knobs=knobs)
        arms.append(arm)
    arms = tuple(arms)
    pool = driver_mod.resolve_pool(arms=arms)
    with pytest.raises(ValueError, match="is not the 500.0"):
        driver_mod.frozen_arm_proposals(
            dict(BUNDLE), arms=arms, pool=pool["pool"],
            budget={"max_secs": driver_mod.BLOCK_SECS,
                    "max_steps": driver_mod.BLOCK_STEPS})

    # And the run stops on it with a receipt rather than launching.
    run_block = fake_run_block()
    cycle = fake_forge_cycle()
    driver, _sleeps = make_driver(tmp_path, arms=arms, run_block=run_block,
                                  cycle=cycle)
    assert driver.run() == driver_mod.EXIT_HALT
    assert driver.record["exit_reason"] == "frozen_proposal_refused"
    assert run_block.calls == [] and cycle.calls == []


# ---------------------------------------------------------------------
# The gates
# ---------------------------------------------------------------------

def test_the_quiet_gate_refuses_a_busy_process_table(tmp_path):
    """A pytest, cargo, solver or trainer process in the table refuses
    the block, and the refusal names the process. The grant's statistic
    is a throughput count and other work on the box biases it, so this
    is a refusal and not a warning. Corrupt: check only the load
    average and drop the process scan -- an idle-looking box running a
    cargo build reads quiet, the block launches into it, and this test
    fails on `quiet` being True.
    """
    busy = [(101, "/usr/bin/python3 -m pytest tests/"),
            (102, "cargo build --release"),
            (103, "/bin/zsh -l")]
    gate = driver_mod.quiet_gate(
        loadavg_fn=lambda: (0.2, 0.2, 0.2), ps_fn=lambda: busy,
        sleep_fn=lambda _s: None, clock_fn=lambda: 0.0, max_wait_s=0.0)
    assert gate["quiet"] is False
    assert "pytest" in gate["reason"] and "cargo" in gate["reason"]
    assert len(gate["busy"]) == 2

    # The control for this test's own false-positive rate: the same
    # gate on the same box with those two processes gone reads quiet.
    idle = driver_mod.quiet_gate(
        loadavg_fn=lambda: (0.2, 0.2, 0.2), ps_fn=lambda: [(103, "/bin/zsh")],
        sleep_fn=lambda _s: None, clock_fn=lambda: 0.0, max_wait_s=0.0)
    assert idle["quiet"] is True and idle["busy"] == []


def test_the_quiet_gate_refuses_a_loaded_box_and_an_unreadable_table():
    """Two refusals the gate itself owns: a one-minute load over the
    floor, and a process table it was handed as None.

    This test is about what the GATE does with those two inputs. The
    reader that produces the None is a separate function and is
    exercised in
    `test_the_real_process_reader_returns_none_when_ps_cannot_be_read`
    below.

    Corrupt: drop the load term from the quiet test (`if not busy` in
    `quiet_gate`) -- the box at load 9.9 with an empty table reads
    quiet and the first half fails on `quiet is False`. Corrupt: read
    None as an empty table (`rows or []`) -- a box whose process table
    cannot be listed reads quiet and the second half fails.
    """
    loaded = driver_mod.quiet_gate(
        loadavg_fn=lambda: (9.9, 9.0, 8.0), ps_fn=lambda: [],
        lock_fn=lambda: None,
        sleep_fn=lambda _s: None, clock_fn=lambda: 0.0, max_wait_s=0.0)
    assert loaded["quiet"] is False
    assert "one-minute load 9.9" in loaded["reason"]

    # What `_default_process_rows` returns when `ps` cannot be run at
    # all. Unknown is busy and never free.
    gate = driver_mod.quiet_gate(
        loadavg_fn=lambda: (0.1, 0.1, 0.1), ps_fn=lambda: None,
        lock_fn=lambda: None,
        sleep_fn=lambda _s: None, clock_fn=lambda: 0.0, max_wait_s=0.0)
    assert gate["quiet"] is False
    assert driver_mod.PROCESS_TABLE_UNREADABLE in gate["reason"]


def test_the_real_process_reader_returns_none_when_ps_cannot_be_read(
        monkeypatch):
    """`_default_process_rows` is the reader the driver actually runs.
    It is `src/utils/proc_shape.py`'s reader, so the table parsing and
    the continuation-line rejoin are tested there, and what is tested
    here is the one thing the DRIVER owns: that a table which could not
    be read is not turned into an idle box.

    Corrupt: return `[]` instead of None when the reader cannot read
    the table -- a box whose process table cannot be listed reads
    quiet, every block launches blind into whatever else is on the
    machine, and this test fails on the None equality and again on the
    gate reading `quiet` True.

    Only the reader is replaced, and only for the length of this test
    (`monkeypatch` restores it): the real process table is never read
    and no process is started.
    """
    def gate_on_the_real_reader():
        return driver_mod.quiet_gate(
            loadavg_fn=lambda: (0.1, 0.1, 0.1),
            ps_fn=driver_mod._default_process_rows,
            lock_fn=lambda: None,
            sleep_fn=lambda _s: None, clock_fn=lambda: 0.0, max_wait_s=0.0)

    monkeypatch.setattr(driver_mod.proc_shape, "ps_rows", lambda: None)
    assert driver_mod._default_process_rows() is None
    gate = gate_on_the_real_reader()
    assert gate["quiet"] is False
    assert driver_mod.PROCESS_TABLE_UNREADABLE in gate["reason"]

    # The control for this test's own false-positive rate: the same
    # reader over a table that DID come back reads a quiet box quiet.
    # Without this the assertions above would also pass if the reader
    # returned None unconditionally.
    quiet_table = [(101, "/bin/zsh -l"), (102, "/usr/sbin/cfprefsd")]
    monkeypatch.setattr(driver_mod.proc_shape, "ps_rows",
                        lambda: list(quiet_table))
    assert driver_mod._default_process_rows() == quiet_table
    quiet = gate_on_the_real_reader()
    assert quiet["quiet"] is True and quiet["busy"] == []


def test_a_busy_box_refuses_the_block_and_never_the_grant(tmp_path):
    """A quiet-gate refusal costs a block attempt, not the run: nothing
    launches, no grant block is spent, and the run halts only after
    MAX_REFUSED_BLOCKS consecutive refusals. Corrupt: treat a refusal
    as a run-ending condition (return instead of continue) -- the run
    below ends after one refusal with `blocks_launched` 0 and an exit
    reason that is not the repeated-refusal halt, failing the halt
    assertions.
    """
    run_block = fake_run_block()
    driver, _sleeps = make_driver(
        tmp_path, run_block=run_block,
        ps_rows=[(101, "cargo build")], max_blocks=1)
    assert driver.run() == driver_mod.EXIT_HALT
    assert driver.record["exit_reason"] == "quiet_gate_refused_repeatedly"
    assert run_block.calls == []
    refusals = [e for e in driver.record["events"]
                if e["kind"] == "block_refused_not_quiet"]
    assert len(refusals) == driver_mod.MAX_REFUSED_BLOCKS
    halt = json.loads((driver.out_dir
                       / driver_mod.HALT_RECEIPT_NAME).read_text())
    assert halt["reason"] == "quiet_gate_refused_repeatedly"
    assert halt["blocks_launched"] == 0


def test_busy_rows_ignores_a_shell_quoting_a_pattern():
    """Corruption this test distinguishes: `any(p in cmd for p in
    patterns)` restored in place of the shape test.

    The 2026-09-08 record's first preflight row is a zsh whose quoted
    `eval` names go_explore_solve, and the launch script read it and its
    continuation lines as twelve live solvers on a box that was quiet.
    Under the substring test both rows below are busy; under the shape
    test only the one that is actually an interpreter running the solver
    script is, and the count and the pid both say which.
    """
    rows = [(7, "/bin/zsh -c 'ps | grep go_explore_solve'"),
            (8, ".venv/bin/python scripts/go_explore_solve.py --out x")]
    busy = driver_mod.busy_rows(rows)
    assert len(busy) == 1, busy
    assert busy[0].startswith("8 ")
    assert "go_explore_solve.py --out x" in busy[0]

    # The control for this test's own false-positive rate: the shell row
    # on its own is not busy, so the assertion above is not passing
    # because busy_rows returns nothing at all.
    assert driver_mod.busy_rows(rows[:1]) == []
    assert driver_mod.busy_rows(rows, self_pid=8) == []


def test_the_quiet_gate_refuses_a_box_held_by_another_owner_and_passes_its_own():
    """Corruption this test distinguishes: dropping the `held.pid == me`
    clause, so the driver refuses its own hold and never launches a
    block at all.

    A load average and a process table cannot see a registered cell that
    holds the box and is between two solver launches. The lock can, so
    the gate reads it; and because the driver holds the lock for its own
    run, the gate has to tell that hold from somebody else's.
    """
    foreign = _a_holder(pid=999_001, owner="R7-3")
    idle = [(103, "/bin/zsh -l")]

    refused = driver_mod.quiet_gate(
        loadavg_fn=lambda: (0.2, 0.2, 0.2), ps_fn=lambda: list(idle),
        lock_fn=lambda: foreign, sleep_fn=lambda _s: None,
        clock_fn=lambda: 0.0, max_wait_s=0.0)
    assert refused["quiet"] is False
    assert "R7-3" in refused["reason"]
    assert "R7-3" in refused["holder"]

    ours = _a_holder(pid=os.getpid(), owner="grant2_unattended_20260909")
    passed = driver_mod.quiet_gate(
        loadavg_fn=lambda: (0.2, 0.2, 0.2), ps_fn=lambda: list(idle),
        lock_fn=lambda: ours, sleep_fn=lambda _s: None,
        clock_fn=lambda: 0.0, max_wait_s=0.0)
    assert passed["quiet"] is True and passed["holder"] is None


def test_the_driver_takes_the_box_lock_at_start_and_refuses_when_held(
        tmp_path):
    """Corruption this test distinguishes: the `hold` at run start
    removed, so the held case exits 0 and runs beside the holder.

    Two runs against one lock file. The first finds it free, and the
    lock read from inside the run names the run as its owner and
    `forge-run` as its kind, so an operator or another script reading
    the lock knows what has the box and until when. The second finds a
    live child holding it and is refused before the pool is resolved.
    Nothing here launches a block: both are dry runs.
    """
    lock = tmp_path / "box.lock"
    seen = []

    def factory(**kwargs):
        driver, _sleeps = make_driver(
            tmp_path, box_lock_path=lock,
            lock_fn=lambda: box_lock.holder(lock),
            out_dir=kwargs["out_dir"], max_blocks=kwargs.get("max_blocks"))
        inner = driver.bundle_fn

        def watched_bundle():
            seen.append(box_lock.read(lock))
            return inner()

        driver.bundle_fn = watched_bundle
        return driver

    free = driver_mod.main(["--dry-run", "--out", str(tmp_path / "run")],
                           driver_factory=factory)
    assert free == driver_mod.EXIT_CLEAN
    assert len(seen) == 1 and seen[0] is not None
    assert seen[0].owner == "run" and seen[0].kind == "forge-run"
    assert seen[0].pid == os.getpid()
    # The release is in a finally, so the box is free the moment the run
    # is over and the next run is not refused by the last one's lock.
    assert box_lock.holder(lock) is None

    child = subprocess.Popen(["/bin/sleep", "30"])
    try:
        refused = box_lock.hold(owner="R7-3", kind="registered-run",
                                reason="registered run 7 cell 3",
                                minutes=75, path=lock, pid=child.pid)
        assert refused is None, box_lock.describe(refused)
        held = driver_mod.main(["--dry-run", "--out", str(tmp_path / "run2")],
                               driver_factory=factory)
    finally:
        child.kill()
        child.wait()

    assert held == driver_mod.EXIT_REFUSED
    # The pool was never resolved and the bundle was never built, which
    # is what "refused before anything" means here.
    assert len(seen) == 1
    records = sorted((tmp_path / "run2").glob("refused_*.json"))
    assert records, sorted((tmp_path / "run2").iterdir())
    record = json.loads(records[0].read_text())
    assert "R7-3" in record["exit_reason"]
    assert record["box_lock"]["held"] is False
    assert "R7-3" in record["box_lock"]["refused_by"]


def test_the_stop_file_ends_the_run_before_the_next_block(tmp_path):
    """The stop file is read before every block, so a person ends the
    run by creating one file and never by finding the pid. Corrupt:
    check it once before the loop instead of inside it -- the file
    written below after the first block is never seen, all 21 blocks
    run, and this test fails on the block count.
    """
    stop = tmp_path / "STOP"
    run_block = fake_run_block()
    driver, _sleeps = make_driver(tmp_path, run_block=run_block,
                                  stop_file=stop)

    real_granted_block = driver.granted_block

    def granted_block_then_stop(**kwargs):
        summary = real_granted_block(**kwargs)
        stop.write_text("Matthew, 2026-09-09: box needed\n")
        return summary

    driver.granted_block = granted_block_then_stop
    assert driver.run() == driver_mod.EXIT_CLEAN
    assert driver.record["blocks_launched"] == 1
    assert driver.record["exit"] == "stopped"
    assert "box needed" in driver.record["exit_reason"]
    assert len(run_block.calls) == 1


# ---------------------------------------------------------------------
# The breaker
# ---------------------------------------------------------------------

def test_three_uncaught_controls_halt_the_run_with_a_backoff(tmp_path):
    """A positive control that does not catch refuses the cycle, backs
    off, and halts the run at the third consecutive failure with a halt
    receipt naming the three stop reasons. Without this the loop writes
    one VOID cycle directory every three seconds until somebody
    notices. Corrupt: continue without counting (drop the void_streak
    append) -- the loop retries forever. The control here is
    deterministic and every gate passes, so nothing else bounds the
    run: the bounded sleep below is what turns that into a failed
    assertion of this test's own rather than a hang the pytest-timeout
    plugin has to kill.
    """
    cycle = fake_forge_cycle(stop_reason=loop_mod.STOP_CONTROL_NOT_CAUGHT,
                             caught=False)
    run_block = fake_run_block()
    driver, sleeps = make_driver(tmp_path, cycle=cycle, run_block=run_block)

    # A breaker of N backs off N - 1 times and then halts. The Nth
    # backoff is the run failing to stop, and saying so here is this
    # test's job: a test rescued by a per-test timeout proves the
    # plugin works, not the breaker.
    def bounded_sleep(secs):
        sleeps.append(secs)
        if len(sleeps) >= driver_mod.VOID_BREAKER:
            raise AssertionError(
                "the run did not halt: %d backoff(s) against a breaker "
                "of %d" % (len(sleeps), driver_mod.VOID_BREAKER))

    driver.sleep_fn = bounded_sleep
    assert driver.run() == driver_mod.EXIT_HALT
    assert driver.record["exit_reason"] == "consecutive_void_breaker"
    assert run_block.calls == [], "no granted block may launch"
    assert len(cycle.calls) == driver_mod.VOID_BREAKER
    # One backoff between attempts, none after the halting one.
    assert sleeps == [driver_mod.BREAKER_BACKOFF_S] * (
        driver_mod.VOID_BREAKER - 1)
    halt = json.loads((driver.out_dir
                       / driver_mod.HALT_RECEIPT_NAME).read_text())
    assert halt["reason"] == "consecutive_void_breaker"
    assert halt["stop_reasons"] == [loop_mod.STOP_CONTROL_NOT_CAUGHT] * 3


def test_a_control_that_reports_a_catch_its_own_fields_deny_is_refused(
        tmp_path):
    """The cycle's verdict is re-derived from the control receipt's own
    four fields through `block.positive_control_caught` and compared
    against what the receipt reports, so a runner that has stopped
    agreeing with itself refuses the cycle. Corrupt: trust the
    receipt's `caught` field instead of re-deriving it -- the receipt
    below reports a catch on a trip reason the injection cannot have
    caused, the block launches behind an unexercised watchdog, and this
    test fails.
    """
    # `caught: True` reported, but the trip reason is cells_decreased,
    # which the injection cannot produce.
    cycle = fake_forge_cycle(stop_reason=loop_mod.STOP_CONTROL_ONLY,
                             caught=False)

    def lying_cycle(wall_id, bundle, arms, arm_index, **kw):
        result = cycle(wall_id, bundle, arms, arm_index, **kw)
        receipt = result["positive_control"]
        receipt["positive_control"]["caught"] = True
        path = Path(kw["out_base"]) / wall_id / kw["cycle_id"] \
            / loop_mod.POSITIVE_CONTROL_TAG
        block_mod.write_block_receipt(receipt, path)
        return result

    lying_cycle.calls = cycle.calls
    run_block = fake_run_block()
    driver, _sleeps = make_driver(tmp_path, cycle=lying_cycle,
                                  run_block=run_block)
    assert driver.run() == driver_mod.EXIT_HALT
    assert run_block.calls == []
    void = [e for e in driver.record["events"] if e["kind"] == "control_void"]
    assert void and void[0]["derived_caught"] is False
    assert void[0]["reported_caught"] is True


def test_the_control_verdict_is_re_derived_from_the_receipt_on_disk(
        tmp_path):
    """The re-derivation reads the receipt file the cycle wrote, not
    the dict the call returned: re-deriving from the caller's own copy
    of the same object is one path, not two. Corrupt: derive from the
    returned dict only (drop the `receipt_path` read) -- the
    `receipt_source` below is the return value rather than the file,
    and this test fails.
    """
    driver, _sleeps = make_driver(tmp_path, max_blocks=1)
    assert driver.run() == driver_mod.EXIT_CLEAN
    starts = [e for e in driver.record["events"] if e["kind"] == "block_start"]
    assert len(starts) == 1
    control = driver.positive_control(
        cycle_id="probe_0", bundle=dict(BUNDLE), arm_index=0, allowed=21)
    assert control["ok"] is True
    assert control["receipt_source"].endswith(block_mod.BLOCK_RECEIPT_NAME)
    assert control["derived_caught"] is True


# ---------------------------------------------------------------------
# The ceiling
# ---------------------------------------------------------------------

def test_the_run_exits_clean_when_the_grant_is_spent(tmp_path):
    """The grant is spent when the CYCLE RECEIPTS ON DISK reach the
    ceiling, not when this run's own launch counter does. The twenty-
    second block is never attempted and the run writes
    `grant_spent.json` for the close script rather than stopping on an
    exception. The spend it exits on is summed off the receipts by
    `grant.blocks_spent_under_grant`, which is the same arithmetic
    `run_block` refuses on.

    Four blocks are seeded on disk before this run so the two numbers
    differ: the disk-derived spend ends at 21 while `blocks_launched`
    ends at 17. A fresh uninterrupted run cannot make that distinction,
    because there the two are equal at every step.

    Corrupt: count the loop's own launches instead of reading the
    receipts (replace the `_spent()` calls with `blocks_launched`) --
    the ceiling check after the loop reads 17 against 21, the run ends
    on the block-cap path instead of the spent path, `grant_spent.json`
    is never written, and the read below raises FileNotFoundError. A
    run restarted after a crash then spends past the ceiling.
    """
    wall_dir = tmp_path / "runs" / "forge" / "cv_hall"
    for n in range(4):
        d = wall_dir / f"prior_{n}"
        d.mkdir(parents=True)
        (d / loop_mod.CYCLE_RECEIPT_NAME).write_text(json.dumps(
            {"grant_entry": driver_mod.GRANT, "blocks_under_grant": 1}))
    run_block = fake_run_block()
    driver, _sleeps = make_driver(tmp_path, run_block=run_block)
    assert driver.run() == driver_mod.EXIT_CLEAN
    # 21 minus the 4 already spent, and the twenty-second is never
    # attempted.
    assert len(run_block.calls) == 17

    spent = json.loads((driver.out_dir
                        / driver_mod.GRANT_SPENT_NAME).read_text())
    assert spent["blocks_allowed"] == 21
    assert spent["blocks_spent_at_start"] == 4
    assert spent["blocks_spent_on_disk"] == 21
    assert spent["blocks_launched_this_run"] == 17
    assert (spent["blocks_spent_on_disk"]
            != spent["blocks_launched_this_run"])
    assert spent["reason"] == "ceiling reached"
    # This run's own blocks, 4 through 20, are what the record holds:
    # 5 baseline, 6 ortho, 6 gate_opener.
    assert spent["blocks_by_arm"] == {"baseline": 5, "ortho": 6,
                                      "gate_opener": 6}
    assert len(spent["S_by_block"]) == 17
    assert [row["block"] for row in spent["S_by_block"]] == list(range(4, 21))
    assert all(row["S"] is not None for row in spent["S_by_block"])
    assert driver.record["exit"] == "grant_spent"
    assert grant_mod.blocks_spent_under_grant(wall_dir,
                                              driver_mod.GRANT) == 21


def test_a_spent_grant_launches_nothing_at_all(tmp_path):
    """A grant with no room left costs no machine time: no control
    block, no granted block, one `grant_spent.json`.

    Two independent guards hold this, and it takes both corruptions to
    reach the call counts below: compute the block cap without
    subtracting the spend (`max_blocks = allowed`) AND drop the
    `block_number >= allowed` check at the top of the loop. Either one
    alone still launches nothing, because the loop opens with
    `block_number` at the spend. That redundancy is deliberate and it
    is what this test pins: a run that reaches `run_block` under a
    spent grant fails here on `run_block.calls == []`.
    """
    wall_dir = tmp_path / "runs" / "forge" / "cv_hall"
    for n in range(21):
        d = wall_dir / f"prior_{n}"
        d.mkdir(parents=True)
        (d / loop_mod.CYCLE_RECEIPT_NAME).write_text(json.dumps(
            {"grant_entry": driver_mod.GRANT, "blocks_under_grant": 1}))
    run_block = fake_run_block()
    cycle = fake_forge_cycle()
    driver, _sleeps = make_driver(tmp_path, run_block=run_block, cycle=cycle)
    assert driver.run() == driver_mod.EXIT_CLEAN
    assert run_block.calls == [] and cycle.calls == []
    spent = json.loads((driver.out_dir
                        / driver_mod.GRANT_SPENT_NAME).read_text())
    assert spent["blocks_spent_on_disk"] == 21
    assert spent["blocks_launched_this_run"] == 0


def test_a_cycle_that_reads_the_ceiling_as_spent_ends_the_run(tmp_path):
    """`forge_cycle` refuses at `grant_blocks_exhausted` before its own
    control block, and the driver reads that as the clean end rather
    than as a VOID to retry: an exhausted grant must not spend the
    backoff or the breaker. Corrupt: fold the exhausted stop reason
    into the VOID branch -- the run below backs off for ten minutes
    three times and halts instead of exiting clean, failing the exit
    code and the sleep assertions.
    """
    cycle = fake_forge_cycle(stop_reason=loop_mod.STOP_GRANT_EXHAUSTED,
                             caught=False)
    run_block = fake_run_block()
    driver, sleeps = make_driver(tmp_path, cycle=cycle, run_block=run_block)
    assert driver.run() == driver_mod.EXIT_CLEAN
    assert sleeps == []
    assert len(cycle.calls) == 1
    assert run_block.calls == []
    spent = json.loads((driver.out_dir
                        / driver_mod.GRANT_SPENT_NAME).read_text())
    assert spent["reason"] == "the cycle read the ceiling as spent"


def test_a_block_the_runner_refuses_on_the_ceiling_ends_the_run(tmp_path):
    """`run_block`'s own pre-launch ceiling refusal is the one that
    binds, and a block refused that way is not a block: it is not
    counted, not appended, and the run ends clean. Corrupt: count a
    refused block as launched (append before checking `exhausted`) --
    the grant reads one more block spent than the receipts show, and
    the count below fails.
    """
    run_block = fake_run_block(aborted=True, stop="abort",
                               abort_reason="grant_blocks_exhausted")
    driver, _sleeps = make_driver(tmp_path, run_block=run_block)
    assert driver.run() == driver_mod.EXIT_CLEAN
    assert driver.record["blocks_launched"] == 0
    assert driver.record["blocks"] == []
    assert len(run_block.calls) == 1
    spent = json.loads((driver.out_dir
                        / driver_mod.GRANT_SPENT_NAME).read_text())
    assert spent["reason"] == "the block runner read the ceiling as spent"


def test_a_block_refused_before_launch_spends_nothing(tmp_path):
    """A block `run_block` refuses before it starts a child ran
    nothing, so no cycle receipt is written for it, the block number
    does not advance, and three of them in a row halt the run. The
    shared root drifting from the grant's sha is the live case: it
    refuses every block the same way. Corrupt: write the cycle receipt
    anyway (drop the `refused` guard) -- `blocks_under_grant` reads 1
    for a block that never launched, the spend below reads 3 instead of
    0, and the grant pays for refusals.
    """
    run_block = fake_run_block(aborted=True, stop="abort",
                               abort_reason="root_state_sha_mismatch")
    driver, sleeps = make_driver(tmp_path, run_block=run_block)
    assert driver.run() == driver_mod.EXIT_HALT
    assert driver.record["exit_reason"] == "consecutive_void_breaker"
    assert driver.record["blocks_launched"] == 0
    assert len(run_block.calls) == driver_mod.VOID_BREAKER
    assert sleeps == [driver_mod.BREAKER_BACKOFF_S] * (
        driver_mod.VOID_BREAKER - 1)
    wall_dir = tmp_path / "runs" / "forge" / "cv_hall"
    assert grant_mod.blocks_spent_under_grant(wall_dir,
                                              driver_mod.GRANT) == 0
    # Every attempt stayed on block 0, so the rotation did not skip an
    # arm the grant owes seven blocks to.
    refusals = [e for e in driver.record["events"]
                if e["kind"] == "block_refused_before_launch"]
    assert [e["block_number"] for e in refusals] == [0, 0, 0]


def test_a_watchdog_trip_is_a_spent_block_and_a_void_event(tmp_path):
    """A block that launched and then tripped the watchdog IS one of
    the grant's blocks: it took machine time and its cycle receipt
    carries the spend. It is also a VOID event, so three in a row stop
    the run. Corrupt: treat an abort as a pre-launch refusal (widen
    `refused_before_launch` to any abort_reason) -- the spend below
    reads 0 after three blocks have run, and the grant overruns by
    however many blocks trip.
    """
    run_block = fake_run_block(aborted=True, stop="abort",
                               abort_reason="cells_decreased")
    driver, _sleeps = make_driver(tmp_path, run_block=run_block)
    assert driver.run() == driver_mod.EXIT_HALT
    assert driver.record["exit_reason"] == "consecutive_void_breaker"
    assert driver.record["blocks_launched"] == 3
    wall_dir = tmp_path / "runs" / "forge" / "cv_hall"
    assert grant_mod.blocks_spent_under_grant(wall_dir,
                                              driver_mod.GRANT) == 3
    assert [b["arm_id"] for b in driver.record["blocks"]] == [
        "baseline", "ortho", "gate_opener"]
    assert all(driver_mod.refused_before_launch(r) is False
               for r in ("cells_decreased", "root_state_mismatch",
                          "solutions_decreased", "lock_holder_mismatch"))
    assert driver_mod.refused_before_launch("root_state_unreadable:x") is True


def test_the_plan_carries_the_grant_ceiling_and_the_grant_anchor(tmp_path):
    """Every plan names the grant and its block count, because
    `run_block` refuses `grant_blocks_unbounded` on a plan that names a
    grant with no count and that refusal is the whole point of the
    ceiling piece. Corrupt: leave `grant_blocks_allowed` off the plan
    -- every block is refused before launch and the assertion below
    fails.
    """
    run_block = fake_run_block()
    driver, _sleeps = make_driver(tmp_path, run_block=run_block,
                                  max_blocks=1)
    assert driver.run() == driver_mod.EXIT_CLEAN
    plan = run_block.calls[0]
    assert plan["grant_entry"] == driver_mod.GRANT
    assert plan["grant_blocks_allowed"] == 21
    assert plan["max_secs"] == driver_mod.BLOCK_SECS
    assert plan["max_steps"] == driver_mod.BLOCK_STEPS
    assert plan["root_state_sha"] == driver_mod.ROOT_SHA[:16]
    assert plan["inject_wrongful_reset"] is False


# ---------------------------------------------------------------------
# The statistic and the receipt fields
# ---------------------------------------------------------------------

def test_s_is_the_mean_of_cells_over_the_block_grid():
    """S is the time-averaged `cells` over the block's own progress
    grid, and the grid is reported beside it so a block whose shape
    drifted can be excluded rather than pooled. Corrupt: read the last
    row's `cells` instead of the mean -- S below reads 4600 rather than
    2600, which is the end-of-block scalar the grant retired for
    carrying 6.492x the variance.
    """
    rows = _progress_rows()
    reading = driver_mod.assemble_s(rows)
    expected = sum(r["cells"] for r in rows) / len(rows)
    assert reading["S"] == round(expected, 4)
    assert reading["grid_ok"] is True
    assert len(reading["grid"]) == driver_mod.GRID_ROWS_EXPECTED
    assert reading["grid_first_s"] == 60 and reading["grid_last_s"] == 998
    assert rows[-1]["cells"] != reading["S"]


def test_a_grid_that_is_not_the_registered_shape_is_flagged_not_repaired():
    """A block that produced fewer rows still gets an S, and `grid_ok`
    False with the reason beside it, because an S over a different
    number of rows is a different quantity and the report has to be
    able to drop it. Corrupt: pad or interpolate the grid to seventeen
    rows -- `grid_ok` reads True on a short block and a block that ran
    for a third of its budget is pooled with the rest, failing this
    test.
    """
    short = driver_mod.assemble_s(_progress_rows(n=6))
    assert short["S"] is not None
    assert short["grid_ok"] is False
    assert "6 rows, not 17" in short["grid_reason"]

    empty = driver_mod.assemble_s([])
    assert empty["S"] is None and empty["grid_ok"] is False


def test_the_armed_clock_reads_none_for_an_arm_that_has_no_pin(tmp_path):
    """An arm with no pin knob has no armed clock, and that is reported
    as None with a reason, never as 0.0: one says the arm has no clock
    to read, the other says it read as never armed, and a report that
    cannot tell them apart will average the second into a mean.
    Corrupt: return 0.0 for a missing pin -- the baseline arm's seven
    blocks contribute seven zeroes to an armed-seconds mean, and this
    test fails.
    """
    rows = _progress_rows()
    none_pin = driver_mod.armed_secs_by_pin_clock(rows, None)
    assert none_pin["armed_secs_by_pin_clock"] is None
    assert "no pin-secs knob" in none_pin["reason"]

    no_field = driver_mod.armed_secs_by_pin_clock(
        [{"elapsed_s": 60, "cells": 10}], 500.0)
    assert no_field["armed_secs_by_pin_clock"] is None

    armed = driver_mod.armed_secs_by_pin_clock(rows, 120.0)
    assert armed["armed_secs_by_pin_clock"] is not None
    assert armed["armed_secs_by_pin_clock"] > 0
    assert armed["pin_threshold_secs"] == 120.0


def test_the_block_receipt_carries_arm_id_s_the_grid_and_armed_secs(
        tmp_path):
    """The four fields the grant's entry adds to a block receipt are
    written by this driver, because `run_block` does not write them and
    the report has nothing else to read a per-block S from. Corrupt:
    skip the receipt rewrite -- the receipt on disk is the runner's own
    and carries no `S`, so every block is unreadable by the report,
    failing this test.
    """
    run_block = fake_run_block()
    driver, _sleeps = make_driver(tmp_path, run_block=run_block,
                                  max_blocks=1)
    assert driver.run() == driver_mod.EXIT_CLEAN
    block = driver.record["blocks"][0]
    receipt = json.loads(Path(block["block_receipt_path"]).read_text())
    assert receipt["arm_id"] == "baseline"
    assert receipt["S"] == block["S"]
    assert len(receipt["S_grid"]) == driver_mod.GRID_ROWS_EXPECTED
    assert receipt["S_grid"][0]["elapsed_s"] == 60
    assert "armed_secs_by_pin_clock" in receipt
    assert receipt["block_number_under_grant"] == 0
    assert receipt["redundancy_waiver"] == driver_mod.REDUNDANCY_WAIVER
    # Every field the grant already fixed is still there: the rewrite
    # goes through write_block_receipt, which refuses a receipt missing
    # one.
    for field in block_mod.GRANT_RECEIPT_FIELDS:
        assert field in receipt


def test_the_spend_lands_in_a_cycle_receipt_the_ceiling_can_read(tmp_path):
    """The granted block runs through `run_block` directly, so the
    driver writes the cycle receipt itself; without it the block is
    invisible to `blocks_spent_under_grant` and the ceiling never
    binds. The control-only receipt the cycle wrote is kept beside it
    rather than overwritten. Corrupt: skip `write_cycle_receipt` --
    the spend below reads 0 after a block has run, and a grant of 21
    would pay for as many blocks as the window allows.
    """
    driver, _sleeps = make_driver(tmp_path, max_blocks=2)
    assert driver.run() == driver_mod.EXIT_CLEAN
    wall_dir = tmp_path / "runs" / "forge" / "cv_hall"
    assert grant_mod.blocks_spent_under_grant(wall_dir,
                                              driver_mod.GRANT) == 2
    cycle_dir = Path(driver.record["blocks"][0]["cycle_receipt_path"]).parent
    assert (cycle_dir / "cycle_receipt_after_control.json").exists()
    receipt = json.loads(
        (cycle_dir / loop_mod.CYCLE_RECEIPT_NAME).read_text())
    assert receipt["blocks_under_grant"] == 1
    assert receipt["blocks_under_grant_tags"] == ["pilot_0"]
    assert receipt["grant_entry"] == driver_mod.GRANT
    # Unreviewed while the run is unattended, which is the honest
    # reading and what Clause B reads VOID.
    assert receipt["ratio_machine_per_attended"] is None


def test_the_loadavg_timeline_is_written_beside_the_block(tmp_path):
    """One load sample per interval for the whole of a block, in the
    block's own directory, because the report has to be able to flag a
    block that measured throughput while something else was on the box.
    Corrupt: sample once at the start instead of on an interval (gut
    the `while not self._stop.wait(self.interval_s)` loop in `_run`).
    `stop()` writes its own `block_end` row unconditionally, so a row
    count alone would not notice: the ticking section below starts a
    real thread at a 0.01 second interval and asserts rows carrying
    NEITHER tag, which only the interval loop can write. Without it a
    block that went busy halfway through looks quiet.
    """
    loads = iter([(0.5, 0.5, 0.5), (9.0, 8.0, 7.0), (1.0, 1.0, 1.0)])
    timeline = driver_mod.LoadavgTimeline(
        tmp_path / "b" / driver_mod.LOADAVG_TIMELINE_NAME,
        interval_s=0.01, loadavg_fn=lambda: next(loads, (0.0, 0.0, 0.0)),
        clock_fn=lambda: 0.0)
    timeline.sample(tag="block_start")
    timeline.sample()
    rows_written = timeline.stop()
    rows = [json.loads(line) for line in
            (tmp_path / "b" / driver_mod.LOADAVG_TIMELINE_NAME)
            .read_text().splitlines()]
    assert rows_written == 3 and len(rows) == 3
    assert rows[0]["tag"] == "block_start" and rows[-1]["tag"] == "block_end"
    assert rows[1]["load1"] == 9.0
    assert all("elapsed_s" in r for r in rows)

    # The interval loop itself, through a real thread. The rows above
    # were taken by hand, so `_run` never executed for them; a sampler
    # that only fires at block start would still produce two tagged
    # rows there and here. An untagged row can only come from the
    # `while` loop, so that is what this asserts.
    ticking = driver_mod.LoadavgTimeline(
        tmp_path / "ticks" / driver_mod.LOADAVG_TIMELINE_NAME,
        interval_s=0.01, loadavg_fn=lambda: (1.0, 1.0, 1.0))
    ticking.start()
    deadline = time.time() + 10.0
    while ticking.rows < 3 and time.time() < deadline:
        time.sleep(0.01)
    ticking.stop()
    ticked = [json.loads(line) for line in
              (tmp_path / "ticks" / driver_mod.LOADAVG_TIMELINE_NAME)
              .read_text().splitlines()]
    assert ticked[0]["tag"] == "block_start"
    assert ticked[-1]["tag"] == "block_end"
    untagged = [r for r in ticked if "tag" not in r]
    assert len(untagged) >= 1, ticked

    driver, _sleeps = make_driver(tmp_path, max_blocks=1)
    assert driver.run() == driver_mod.EXIT_CLEAN
    block = driver.record["blocks"][0]
    assert block["loadavg_timeline_rows"] >= 2
    receipt = json.loads(Path(block["block_receipt_path"]).read_text())
    assert Path(receipt["loadavg_timeline"]).exists()


# ---------------------------------------------------------------------
# The ledger text
# ---------------------------------------------------------------------

def _proposal_for(arm):
    if arm.kind == REFERENCE_KIND:
        return proposal_mod.reference_proposal(
            arm, "cv_hall", {"max_secs": 1000.0, "max_steps": 2_000_000})
    return proposal_mod.design_proposals(
        dict(BUNDLE), arm, 0, "cv_hall", k=1,
        budget={"max_secs": 1000.0, "max_steps": 2_000_000})[0]


def test_the_block_entry_passes_the_vocabulary_gate_for_every_arm_and_block():
    """`ledger.render_entry` raises on its own output, so a template
    that puts a digit within four words of clear, rate, episode or
    protocol kills the driver mid-run at whatever block first trips it.
    Every registered arm at every block number the grant can reach is
    rendered here and checked. Corrupt: write the citable_as line as
    "block 7 of 21 on cv_hall; no clear may be attributed to it" -- the
    digit sits three words from `clear`, `check_vocabulary` returns one
    violation, and this test fails on the first arm.
    """
    for arm in ARMS:
        prop = _proposal_for(arm)
        for block_number in range(driver_mod.GRANT_BLOCKS_BY_K[3]):
            text = driver_mod.render_block_entry(
                arm=arm, block_number=block_number,
                arm_block_number=block_number // 3 + 1, allowed=21,
                per_arm=7, prop=prop, frozen_sha256="0" * 64,
                commit="abc1234", date="2026-09-08",
                s_reading={"S": 3122.94, "rows": 17},
                stop_reason=loop_mod.STOP_RATIO_UNMEASURED)
            assert check_vocabulary(text) == [], (arm.name, block_number)
            assert text.startswith("**FORGE-VOID for the ")
            assert "Status at forging: gate not met" in text

    # The gate is not vacuous: the retired phrasing still fails it.
    bad = ("**FORGE-VOID for the ortho (`--ortho`), commit `abc1234`, "
           "2026-09-08.** **Detection.** block 7 of 21 on cv_hall; no "
           "clear may be attributed to it.")
    assert check_vocabulary(bad) != []


def test_a_ledger_violation_stops_the_run_and_is_recorded(tmp_path,
                                                          monkeypatch):
    """A VocabularyViolation is caught into the run record and stops
    the run instead of raising out of the loop: the entry text is the
    same template for every block, so the block after it would fail
    too, and a driver that dies here leaves no record of why. Corrupt:
    let the violation propagate -- the run below ends in a traceback
    with no halt receipt, and this test fails.
    """
    driver, _sleeps = make_driver(tmp_path, max_blocks=2)

    def poisoned(**fields):
        raise VocabularyViolation(
            ["digit-bearing clear/episode/protocol phrase near 'clear'"])

    monkeypatch.setattr(driver_mod, "render_block_entry", poisoned)
    assert driver.run() == driver_mod.EXIT_HALT
    assert driver.record["exit_reason"] == "ledger_vocabulary_violation"
    assert driver.record["blocks_launched"] == 1
    halt = json.loads((driver.out_dir
                       / driver_mod.HALT_RECEIPT_NAME).read_text())
    assert "clear" in halt["violations"][0]


# ---------------------------------------------------------------------
# What the driver must not do
# ---------------------------------------------------------------------

def test_the_driver_never_shells_out_to_git(tmp_path):
    """`runs/forge/blocks.jsonl` is tracked and `run_block` appends to
    it at the end of every block, so the tree is dirty from block 1
    onward and a clean-tree assert copied from the first grant's driver
    would stop the run after one block. The commit for a ledger entry
    is read out of `.git` as a file instead. Corrupt: add
    `subprocess.check_output(["git", "status", "--porcelain"])` at
    launch the way the first grant's five drivers did -- the string
    `git` appears in a subprocess call's arguments and this test fails.
    """
    tree = ast.parse(DRIVER_PATH.read_text())
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = getattr(func, "attr", None) or getattr(func, "id", None)
        if name not in ("run", "check_output", "Popen", "call",
                        "check_call", "system", "popen"):
            continue
        literals = [n.value for n in ast.walk(node)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        calls.append((name, literals))
    assert calls, "expected at least the ps probe"
    for name, literals in calls:
        assert not any("git" == lit or lit.startswith("git ")
                       for lit in literals), (name, literals)
    driver, _sleeps = make_driver(tmp_path)
    assert driver.record["runs_git"] is False


def test_the_run_record_names_the_tracked_files_the_run_dirties(tmp_path):
    """The two ledgers a block writes are tracked, and the run says so
    rather than leaving a reader to find out on Wednesday from
    `git status`. Corrupt: drop the field -- nothing in the record
    connects the dirty tree to the run, and this test fails.
    """
    driver, _sleeps = make_driver(tmp_path, max_blocks=1)
    assert driver.run() == driver_mod.EXIT_CLEAN
    record = json.loads((driver.out_dir
                         / driver_mod.RUN_SUMMARY_NAME).read_text())
    assert record["tracked_ledgers_dirtied"] == [
        "runs/forge/blocks.jsonl", "runs/forge/attended.jsonl"]
    assert record["writes_attended_declaration"] is False
    assert record["redundancy_waiver"] == driver_mod.REDUNDANCY_WAIVER
    assert record["gates"]["quiet_load_max"] == driver_mod.QUIET_LOAD_MAX


def test_a_second_run_into_the_same_directory_is_refused(tmp_path):
    """A run record is the only account of what an unattended run did,
    so a second run into the same `--out` is refused rather than
    allowed to overwrite the first. Corrupt: drop the preflight check
    -- the second run below overwrites `run_summary.json` and the first
    run's twenty-one blocks are gone, failing this test.
    """
    driver, _sleeps = make_driver(tmp_path, max_blocks=1)
    assert driver.run() == driver_mod.EXIT_CLEAN
    first = json.loads((driver.out_dir
                        / driver_mod.RUN_SUMMARY_NAME).read_text())

    again, _sleeps2 = make_driver(tmp_path, max_blocks=1,
                                  out_dir=driver.out_dir)
    assert again.run() == driver_mod.EXIT_REFUSED
    assert "already exists" in again.record["exit_reason"]
    still = json.loads((driver.out_dir
                        / driver_mod.RUN_SUMMARY_NAME).read_text())
    assert still == first
    assert list(driver.out_dir.glob("refused_*.json"))


def test_an_ended_grant_refuses_before_anything_launches(tmp_path):
    """`grant_state.json` reading GRANT_ENDED means a wrongful reset
    banked an artifact, and every later block is refused by
    `run_block`; the driver refuses first so the refusal costs no
    control block either. Corrupt: drop the preflight check -- the run
    launches a control block per attempt and burns machine time
    discovering what the file already said.
    """
    state = tmp_path / "runs" / "forge" / "grant_state.json"
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps({"state": "GRANT_ENDED"}))
    run_block = fake_run_block()
    cycle = fake_forge_cycle()
    driver, _sleeps = make_driver(tmp_path, run_block=run_block, cycle=cycle)
    assert driver.run() == driver_mod.EXIT_REFUSED
    assert run_block.calls == [] and cycle.calls == []
    assert "grant has ended" in driver.record["exit_reason"]


def test_dry_run_launches_nothing_and_reports_the_arm_order(tmp_path):
    """`--dry-run` resolves the pool, freezes one proposal per arm and
    probes the gates without launching: it proves the run would start.
    Corrupt: let it fall through into the loop -- the fakes below
    record calls and this test fails.
    """
    run_block = fake_run_block()
    cycle = fake_forge_cycle()
    driver, _sleeps = make_driver(tmp_path, run_block=run_block, cycle=cycle)
    assert driver.dry_run() == driver_mod.EXIT_CLEAN
    assert run_block.calls == [] and cycle.calls == []
    assert not (driver.out_dir / driver_mod.RUN_SUMMARY_NAME).exists()
    record = json.loads((driver.out_dir / "dry_run_summary.json").read_text())
    assert record["dry_run"]["arm_order"] == [
        "baseline", "ortho", "gate_opener"] * 7
    assert record["dry_run"]["quiet"]["quiet"] is True
    assert sorted(record["frozen_proposals"]) == [
        "baseline", "gate_opener", "ortho"]


def test_the_cli_parses_the_five_flags_it_documents():
    """The launch script and the close script both drive this through
    argv, so the flags are part of the interface. Corrupt: rename one
    (--stop-file to --stop) -- the launch script's line silently
    becomes an unknown-argument exit and the run never starts.
    """
    args = driver_mod.build_parser().parse_args(
        ["--grant", "CLAIMS.md#X", "--stop-file", "/tmp/S", "--out",
         "/tmp/O", "--max-blocks", "3", "--dry-run"])
    assert args.grant == "CLAIMS.md#X"
    assert args.stop_file == "/tmp/S"
    assert args.out == "/tmp/O"
    assert args.max_blocks == 3
    assert args.dry_run is True

    default = driver_mod.build_parser().parse_args([])
    assert default.grant == driver_mod.GRANT
    assert default.max_blocks is None
    assert default.dry_run is False


def test_main_dispatches_dry_run_and_returns_the_exit_code(tmp_path):
    """`--dry-run` reaches `dry_run` and not `run`, and the process
    exit code is the driver's own, because the launch script reads it
    to decide whether the run started. Corrupt: always call `run()` --
    a `--dry-run` invocation launches 21 real blocks, and the `called`
    assertion below fails.
    """
    seen = {}

    class FakeDriver:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.record = {"exit": "dry_run", "exit_reason": "nothing",
                           "blocks_launched": 0}

        def dry_run(self):
            seen["called"] = "dry_run"
            return driver_mod.EXIT_CLEAN

        def run(self):
            seen["called"] = "run"
            return driver_mod.EXIT_HALT

    code = driver_mod.main(
        ["--dry-run", "--out", str(tmp_path / "o"), "--max-blocks", "2",
         "--stop-file", str(tmp_path / "S")], driver_factory=FakeDriver)
    assert code == driver_mod.EXIT_CLEAN
    assert seen["called"] == "dry_run"
    assert seen["max_blocks"] == 2
    assert str(seen["out_dir"]) == str(tmp_path / "o")
    assert seen["stop_file"] == str(tmp_path / "S")
    assert seen["grant"] == driver_mod.GRANT


# ---------------------------------------------------------------------
# Every run end reaches a screen
# ---------------------------------------------------------------------

#: The halt reasons the 2026-09-13 google-sre lens counted at eight
#: call sites. The source test below reads the real set off the driver
#: by ast, so a reason added later is paged and tested without anyone
#: editing this list; the list is here so the eight named ones are
#: proven present rather than assumed.
NAMED_HALT_REASONS = frozenset({
    "frozen_proposal_refused", "quiet_gate_refused_repeatedly",
    "disk_floor", "positive_control_raised", "grant_ceiling_unset",
    "block_runner_raised", "consecutive_void_breaker",
    "ledger_vocabulary_violation"})


def halt_reasons_in_source() -> frozenset:
    """Every string literal the driver source passes as the first
    argument of ``self._halt(...)``, read by ast rather than listed by
    hand, so the parametrised test below covers a call site nobody
    remembered to add here."""
    tree = ast.parse(Path(driver_mod.__file__).read_text())
    found = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "_halt" and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)):
            found.add(node.args[0].value)
    return frozenset(found)


def test_the_driver_source_halts_for_every_reason_the_lens_named():
    """The parametrised page test is only as wide as the set it reads
    off the source; this pins that set to the eight the lens counted,
    so a renamed reason fails here and not silently in coverage."""
    assert NAMED_HALT_REASONS <= halt_reasons_in_source()


@pytest.mark.parametrize("reason", sorted(halt_reasons_in_source()))
def test_every_halt_reason_pages_once_with_the_reason_in_the_banner(
        tmp_path, monkeypatch, reason):
    """Each halt reason produces exactly one notification whose title
    is the halt title and whose message opens with the reason, and the
    summary on disk records the page under `paged`, so the close script
    can tell a halt that reached a screen from one that did not.
    Corrupt: drop the `_page` call from `_halt` -- `calls` is empty for
    every reason and the summary's `paged` stays None.
    """
    calls = []
    monkeypatch.setattr(driver_mod, "_notify",
                        lambda t, m: calls.append((t, m)))
    driver, _sleeps = make_driver(tmp_path)
    assert driver._halt(reason,
                        detail="why it stopped") == driver_mod.EXIT_HALT
    assert calls == [(driver_mod.HALT_PAGE_TITLE,
                      f"{reason}: why it stopped")]
    summary = json.loads((driver.out_dir
                          / driver.summary_name).read_text())
    assert summary["paged"]["title"] == driver_mod.HALT_PAGE_TITLE
    assert summary["paged"]["message"].startswith(reason)
    halt = json.loads((driver.out_dir
                       / driver_mod.HALT_RECEIPT_NAME).read_text())
    assert halt["reason"] == reason


def test_a_run_halted_by_the_quiet_gate_pages_once_and_latches(
        tmp_path, monkeypatch):
    """Driven through `run()` the way the night does it: a box that
    stays busy for MAX_REFUSED_BLOCKS attempts halts on
    `quiet_gate_refused_repeatedly`, and the whole run pushes one
    banner, not one per refusal. A second end on the same driver is
    swallowed by the latch. Corrupt: page from the refusal branch
    instead of from `_halt` -- twelve calls land instead of one.
    """
    calls = []
    monkeypatch.setattr(driver_mod, "_notify",
                        lambda t, m: calls.append((t, m)))
    driver, _sleeps = make_driver(
        tmp_path, ps_rows=[(101, "cargo build")], max_blocks=1)
    assert driver.run() == driver_mod.EXIT_HALT
    assert driver.record["exit_reason"] == "quiet_gate_refused_repeatedly"
    assert len(calls) == 1
    title, message = calls[0]
    assert title == driver_mod.HALT_PAGE_TITLE
    assert message.startswith("quiet_gate_refused_repeatedly: ")
    assert driver.record["paged"]["message"] == message
    driver._halt("disk_floor", detail="a second end on the same driver")
    assert len(calls) == 1, "the latch admits one page per run"


def test_a_spent_grant_pages_under_a_title_that_shares_no_word_with_a_halt(
        tmp_path, monkeypatch):
    """The clean end pages too, so a silent night is never read as a
    finished one, and its title shares no word with the halt title
    beyond the driver's name, so the two banners cannot be mistaken for
    each other at a glance. Corrupt: reuse HALT_PAGE_TITLE in
    `_exit_spent` -- the disjoint words assertion fails.
    """
    calls = []
    monkeypatch.setattr(driver_mod, "_notify",
                        lambda t, m: calls.append((t, m)))
    driver, _sleeps = make_driver(tmp_path)
    assert driver.run() == driver_mod.EXIT_CLEAN
    assert driver.record["exit"] == "grant_spent"
    assert calls == [(driver_mod.SPENT_PAGE_TITLE, "ceiling reached")]
    name = {"forge", "grant", "driver"}
    halt_words = set(driver_mod.HALT_PAGE_TITLE.split()) - name
    spent_words = set(driver_mod.SPENT_PAGE_TITLE.split()) - name
    assert halt_words and spent_words
    assert not (halt_words & spent_words)


def test_the_page_reaches_notify_macos_and_a_broken_module_costs_nothing(
        tmp_path, monkeypatch):
    """Two halves of best-effort. First, `_notify` really reaches
    `notify_macos` with the title and message (the tests above stub
    `_notify` itself, so without this the wiring under it is unproven).
    Second, a notifications module whose `notify_macos` raises never
    reaches the halt: the receipt is still written and the exit code is
    still EXIT_HALT. Corrupt: drop the try/except in `_notify` -- the
    second driver raises RuntimeError out of `_halt`.
    """
    seen = []
    recorder = types.ModuleType("src.training.notifications")
    recorder.notify_macos = lambda t, m, **kw: seen.append((t, m))
    monkeypatch.setitem(sys.modules, "src.training.notifications",
                        recorder)
    driver, _sleeps = make_driver(tmp_path)
    assert driver._halt("grant_ceiling_unset",
                        detail="no ceiling") == driver_mod.EXIT_HALT
    assert seen == [(driver_mod.HALT_PAGE_TITLE,
                     "grant_ceiling_unset: no ceiling")]

    broken = types.ModuleType("src.training.notifications")

    def boom(*_a, **_kw):
        raise RuntimeError("osascript exploded")

    broken.notify_macos = boom
    monkeypatch.setitem(sys.modules, "src.training.notifications", broken)
    driver, _sleeps = make_driver(tmp_path, out_dir=tmp_path / "second")
    assert driver._halt("consecutive_void_breaker",
                        stop_reasons=["a", "b", "c"]) == driver_mod.EXIT_HALT
    halt = json.loads((driver.out_dir
                       / driver_mod.HALT_RECEIPT_NAME).read_text())
    assert halt["reason"] == "consecutive_void_breaker"
    assert driver.record["paged"]["message"] == (
        "consecutive_void_breaker: a; b; c")


def test_the_solver_argv_carries_strict_config_and_the_solver_accepts_it(
        tmp_path):
    """BL-52: every registered launch refuses a misspelled profile key
    at the solver's own check, so the prefix the driver hands
    `forge_cycle` carries `--strict-config`, and the flag is one the
    solver's parser defines. Corrupt: drop the flag from `_cmd_prefix`,
    or rename it in the solver, and this fails without launching
    anything.
    """
    driver, _sleeps = make_driver(tmp_path)
    prefix = driver._cmd_prefix()
    assert prefix[1].endswith("scripts/go_explore_solve.py")
    assert "--strict-config" in prefix
    assert prefix.index("--strict-config") > prefix.index("--profile")
    solver_src = (ROOT / "scripts" / "go_explore_solve.py").read_text()
    assert 'ap.add_argument("--strict-config", action="store_true"' in solver_src


# ---------------------------------------------------------------------
# The refusal vocabulary is block.py's, and the driver reads it there
# ---------------------------------------------------------------------

BLOCK_PATH = ROOT / "src" / "forge" / "block.py"

#: The nine pre-launch refusals `run_block` carried when the walk below
#: was written. The walk is only as wide as what it can read off the
#: source, so this pins its floor: a walk that finds fewer than these
#: has lost a call site, not proven the source clean.
KNOWN_REFUSALS = frozenset({
    "no_grant_anchor", "grant_ended", "cmd_missing_out_flag",
    "grant_blocks_unbounded", "grant_blocks_exhausted",
    "bank_floor_unwritable", "root_state_sha_mismatch",
    "root_state_unreadable:", "launch_failed:"})


def _leading_reason(node):
    """The reason string a `_refuse(...)` argument starts with, or None
    when the expression is a shape this walk does not read: a bare
    literal, a module constant by name, `CONST + expr`, or an f-string
    whose first piece is a literal or a module constant."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return getattr(block_mod, node.id, None)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _leading_reason(node.left)
    if isinstance(node, ast.JoinedStr) and node.values:
        first = node.values[0]
        if isinstance(first, ast.FormattedValue):
            first = first.value
        return _leading_reason(first)
    return None


def refusals_in_run_block(source: str) -> dict:
    """Every `_refuse(...)` call site in `run_block`, keyed by line, with
    the reason it starts with (None when the walk could not read it)."""
    tree = ast.parse(source)
    found = {}
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name == "run_block":
            for node in ast.walk(fn):
                if (isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Name)
                        and node.func.id == "_refuse" and node.args):
                    found[node.lineno] = _leading_reason(node.args[0])
    return found


def unclassified_refusals(source: str) -> dict:
    """The `_refuse` call sites in `source` whose reason the driver would
    NOT read as a pre-launch refusal: a reason the walk could not read,
    or one `refused_before_launch` answers False for. A bare prefix is
    its own shortest emission, so it is probed as is."""
    bad = {}
    for line, reason in refusals_in_run_block(source).items():
        if not driver_mod.refused_before_launch(reason):
            bad[line] = reason
    return bad


def test_every_refusal_in_run_block_is_one_the_driver_reads_as_unspent():
    """BL-62: `run_block`'s refusal strings are exported from block.py
    and the driver's classifier reads block.py's tuple, not a copy, so
    every `_refuse` call site in the runner is a reason the driver
    treats as a block that spent nothing. Corrupt: retype the tuple in
    the driver and add a refusal to the runner only -- the identity
    check fails; or add `_refuse("disk_full")` to `run_block` -- the
    new site shows up below as unclassified, before any block reads it
    as spent.
    """
    assert driver_mod.PRE_LAUNCH_REFUSALS is block_mod.PRE_LAUNCH_REFUSALS
    assert (driver_mod.PRE_LAUNCH_REFUSAL_PREFIXES
            is block_mod.PRE_LAUNCH_REFUSAL_PREFIXES)
    found = refusals_in_run_block(BLOCK_PATH.read_text())
    assert KNOWN_REFUSALS <= set(found.values()), found
    assert unclassified_refusals(BLOCK_PATH.read_text()) == {}


def test_a_refusal_added_to_run_block_without_a_driver_entry_fails_the_walk():
    """The gate for BL-62, demonstrated on a copy of the runner's source
    rather than the tree: a tenth refusal spliced into `run_block` as a
    bare literal, and as a named constant that was never added to
    `PRE_LAUNCH_REFUSALS`, is what the walk above reports. Corrupt: make
    `_leading_reason` return the literal for every shape -- the constant
    case below passes for the wrong reason and the walk goes blind to a
    constant left out of the tuple.
    """
    source = BLOCK_PATH.read_text()
    marker = "        return _refuse(REFUSAL_GRANT_ENDED)\n"
    assert source.count(marker) == 1
    literal = source.replace(
        marker, marker + '    if False:\n        return _refuse("disk_full")\n')
    bad = unclassified_refusals(literal)
    assert list(bad.values()) == ["disk_full"]
    assert unclassified_refusals(source) == {}

    named = source.replace(
        marker, marker + "    if False:\n        return _refuse(REFUSAL_DISK_FULL)\n")
    block_mod.REFUSAL_DISK_FULL = "disk_full"
    try:
        bad = unclassified_refusals(named)
        assert list(bad.values()) == ["disk_full"]
    finally:
        del block_mod.REFUSAL_DISK_FULL

    unreadable = source.replace(
        marker, marker + "    if False:\n        return _refuse(reason_fn())\n")
    assert list(unclassified_refusals(unreadable).values()) == [None]


# ---------------------------------------------------------------------
# A receipt the driver cannot rewrite halts the run instead of indexing
# ---------------------------------------------------------------------

def test_a_receipt_the_driver_cannot_rewrite_halts_before_any_cycle_receipt(
        tmp_path):
    """BL-59: the driver's own rewrite of the block receipt has no
    handler of its own any more. `run_block` writes the receipt through
    the same field check and the driver only adds keys, so the rewrite
    cannot fail on any receipt the runner produces today; if the runner's
    shape ever changes under the driver, the `ReceiptFieldError` reaches
    the `block_runner_raised` halt. The injected fault is a runner that
    writes its receipt and then hands back a dict missing a required
    field. Corrupt: catch the error and record it as
    `receipt_rewrite_error` (the deleted branch) -- the cycle receipt is
    then written from an in-memory receipt carrying `S` and `arm_id`
    that `block_receipt.json` on disk does not, the spend below reads 1,
    and the two receipts disagree with no field saying so.
    """
    inner = fake_run_block()

    def run(plan):
        receipt = inner(plan)
        del receipt["watchdog_trips"]
        return receipt

    driver, _sleeps = make_driver(tmp_path, run_block=run)
    assert driver.run() == driver_mod.EXIT_HALT
    assert driver.record["exit_reason"] == "block_runner_raised"
    halt = json.loads((driver.out_dir
                       / driver_mod.HALT_RECEIPT_NAME).read_text())
    assert halt["detail"].startswith("ReceiptFieldError: ")
    assert "watchdog_trips" in halt["detail"]
    assert driver.record["blocks_launched"] == 0
    assert driver.record["blocks"] == []
    wall_dir = tmp_path / "runs" / "forge" / "cv_hall"
    assert grant_mod.blocks_spent_under_grant(wall_dir,
                                              driver_mod.GRANT) == 0
    # The receipt on disk is the runner's own, untouched by the driver:
    # it carries no S and no arm_id, and no cycle receipt indexes it.
    pilot_out = Path(inner.calls[0]["cmd"][
        inner.calls[0]["cmd"].index("--out") + 1])
    on_disk = json.loads((pilot_out / block_mod.BLOCK_RECEIPT_NAME).read_text())
    assert "S" not in on_disk and "arm_id" not in on_disk
    assert on_disk["watchdog_trips"] == 0
    # The only cycle receipt in place is the control-only one the fake
    # forge_cycle wrote; the driver never reached its own, and never
    # kept the control copy it makes on the way to writing it.
    cycle_dir = pilot_out.parent
    in_place = json.loads((cycle_dir / loop_mod.CYCLE_RECEIPT_NAME).read_text())
    assert in_place["blocks_under_grant"] == 0
    assert in_place["stop_reason"] == loop_mod.STOP_CONTROL_ONLY
    assert not (cycle_dir / "cycle_receipt_after_control.json").exists()
    src = DRIVER_PATH.read_text()
    assert "receipt_rewrite_error" not in src
    assert "except block_mod.ReceiptFieldError" not in src


def test_head_commit_reads_a_linked_worktree(tmp_path):
    """In a linked worktree ``.git`` is a file and the branch ref lives in
    the main repository. Reading only ``<repo>/.git/HEAD`` finds nothing
    there, and the run then has no commit to put in its ledger row.

    Revert-verify: drop the ``is_file`` branch of ``head_commit`` and this
    returns None.
    """
    sha = "d" * 40
    main = tmp_path / "main" / ".git"
    linked = main / "worktrees" / "lane"
    linked.mkdir(parents=True)
    (main / "refs" / "heads").mkdir(parents=True)
    (main / "refs" / "heads" / "lane").write_text(sha + "\n")
    (linked / "HEAD").write_text("ref: refs/heads/lane\n")
    (linked / "commondir").write_text("../..\n")
    tree = tmp_path / "lane"
    tree.mkdir()
    (tree / ".git").write_text(f"gitdir: {linked}\n")

    assert driver_mod.head_commit(tree) == sha
