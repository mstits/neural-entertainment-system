"""Block 5 of at most 5 under FORGE-GRANT-cv_hall-2026-09-01.

The last block the grant can pay for. Byte-identical in shape to block 4's
driver, with the comparison widened from four blocks to five and the
armed-seconds self-check widened to the four published figures rather than
three. Nothing about the method changes here, which is the point: block 5
is a fourth sample of the configuration blocks 2, 3 and 4 ran, at the same
budget and the same knobs, and the only thing it can add is another draw
from the same distribution.

The armed-seconds arithmetic block 4 landed in the tool is kept.
``armed_span_s`` stays under its old name and its old arithmetic so the
five blocks stay comparable, and the pin-clock figure is computed as a
field beside it. The arm is live exactly while ``pinned_secs`` is at or
past ``--ortho-pin-secs``, and the frontier moving resets that clock. A
stretch's start is ``elapsed_s - pinned_secs``, which is constant inside a
stretch and so survives the roughly 60 s row sampling; the first row after
a reset carries, in its own start, the instant the frontier moved. Armed
seconds are then ``max(0, stretch duration - pin threshold)`` summed over
the stretches. Run over blocks 1, 2, 3 and 4 this returns 39.0, 252.0,
193.0 and 23.0, which are exactly the four figures those receipts cite,
and the driver asserts that before it applies the same arithmetic to block
5. A coarser second reading off ``ortho_selections`` is carried beside it
as an independent check that the arm fired at all.

This run declares no attended minutes. Clause E of the specification
(CLAIMS.md addendum of 2026-09-07) makes an attended row a declaration
over a batch of blocks, written once by a person after the sitting that
reviewed them. This grant's batch is declared after block 5, so block 5's
blocks carry no covering declaration while they run and the leverage
reading is UNREVIEWED rather than a number. The driver does not write one
on their behalf, and does not substitute a friendlier reading for the one
the shipped arithmetic returns.

The cycle's own positive control runs first, through
``src/forge/loop.py::forge_cycle`` with ``stop_after_positive_control=True``,
so the watchdog is shown firing under a live child at this HEAD before any
granted block starts. The granted block is then launched by
``src/forge/block.py::run_block`` from a plan
``src/forge/loop.py::_default_block_plan`` builds, because ``forge_cycle``
has no mode that runs exactly one block under a grant: its smallest full
cycle is a null block, a matched control and a pilot, which is three of the
grant's five.

Arm selection is index-only (``registry.select_arm`` returns an index into
``registry.ARMS``, never a name). The designer
(``proposal.design_proposals``) and the refuter
(``proposal.refute_proposal``) are deterministic table lookups, not model
calls. The proposal is frozen before the pilot and verified after.

argv: <cycle_id> <block_max_secs>
Run from the repo root.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path.cwd().resolve()
assert (REPO / "CLAIMS.md").exists() and (REPO / "src" / "forge" / "loop.py").exists(), \
    "run from the repo root"
sys.path.insert(0, str(REPO))

from src.forge import loop as loop_mod  # noqa: E402
from src.forge import proposal as proposal_mod  # noqa: E402
from src.forge import registry as registry_mod  # noqa: E402
from src.forge.block import (  # noqa: E402
    DEFAULT_ATTENDED_LOG,
    DEFAULT_BLOCK_INDEX,
    GRANT_MAX_SECS,
    GRANT_MAX_STEPS,
    RATIO_FLOOR,
    positive_control_caught,
    read_block_leverage,
    run_block,
)
from src.forge.bundle import build_bundle  # noqa: E402
from src.forge.ledger import check_vocabulary, render_entry  # noqa: E402
from src.forge.stall import campaign_verdict, load_wall_manifest  # noqa: E402

GRANT = "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01"
ROOT_REL = "runs/cv_chain_hw2/entrances/entrance_after_2.state"
ROOT_SHA = "00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11"
HW = "reset_alignment,mmio_read_timing,dmc_stall_timing,nmi_poll_timing"
MARKER = b"\x00FORGE_INJECTED_WRONGFUL_RESET\x00"
WALL = "cv_hall"
PRIOR_BEST = 767
TRUE_FRONTIER = 751
FRONTIER_FIELD = "max_gx_in_max_area"
DATE = "2026-09-07"
# The designed --ortho-pin-secs the same deterministic designer has
# produced for every block under this grant. Asserted against the frozen
# proposal below rather than trusted as a constant.
PIN_SECS = 500.0

# The four earlier granted blocks. Block 1 is the dispatch's named
# baseline; blocks 2, 3 and 4 ran the same budget at the same knobs on
# byte-identical code, and a fifth sample is only readable against all
# four.
BLOCK1_CYCLE = "block1_ortho_20260904T002211"
BLOCK2_CYCLE = "block2_ortho_20260907T165037"
BLOCK3_CYCLE = "block3_ortho_20260907T171948"
BLOCK4_CYCLE = "block4_ortho_20260907T175424"
RECEIPTS_DIR = REPO / "docs" / "receipts" / "forge" / "cv_hall"

cycle_id = sys.argv[1]
block_max_secs = float(sys.argv[2])

cycle_dir = REPO / "runs" / "forge" / WALL / cycle_id
attended = DEFAULT_ATTENDED_LOG
block_index = DEFAULT_BLOCK_INDEX
HEAD = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def loadavg():
    one, five, fifteen = os.getloadavg()
    return {"1m": round(one, 2), "5m": round(five, 2),
            "15m": round(fifteen, 2), "ncpu": os.cpu_count(),
            "t": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def progress_reading(path, pin_secs=PIN_SECS):
    """max over the progress rows of the three fields the wall is judged
    on, plus the last row verbatim. Read from the block's own
    progress.jsonl, never from a summary."""
    rows = []
    try:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    except OSError:
        pass

    def best(field):
        vals = [r.get(field) for r in rows
                if isinstance(r.get(field), (int, float))
                and not isinstance(r.get(field), bool)]
        return max(vals) if vals else None

    # The arm arms only after the x frontier has been pinned for
    # --ortho-pin-secs, so the seconds it actually spent armed are read
    # from the rows rather than assumed from the knob.
    armed = [r for r in rows
             if isinstance(r.get("ortho_selections"), int)
             and r["ortho_selections"] > 0]
    first_armed = armed[0] if armed else None
    last = rows[-1] if rows else {}

    # The correction block 3's receipt asks for, derived off the pin
    # clock, which is the field the arm itself arms on. The arm is live
    # exactly while pinned_secs is at or past --ortho-pin-secs; the
    # frontier moving resets that clock and disarms it. So a stretch of
    # armed seconds is max(0, stretch duration minus the pin threshold),
    # summed over the stretches. This returns 39, 252 and 193 for blocks
    # 1, 2 and 3, the figures those receipts cite, and the driver asserts
    # that below before applying it to this block.
    # A stretch's own start time is elapsed_s minus pinned_secs, and that
    # is constant across every row inside the stretch, so it survives the
    # coarse row sampling. A row whose start time has moved forward is the
    # first row after a reset, and its start time IS the instant the
    # frontier moved, which is where the previous stretch ended. Taking
    # the last sampled pinned_secs before the reset instead would truncate
    # the stretch by up to one sampling gap.
    def start_of(r):
        e, p = r.get("elapsed_s"), r.get("pinned_secs")
        if isinstance(e, (int, float)) and isinstance(p, (int, float)):
            return float(e) - float(p)
        return None

    pin_resets = []
    stretch_bounds = []
    cur_start = start_of(rows[0]) if rows else None
    for prev, cur in zip(rows, rows[1:]):
        sa, sb = start_of(prev), start_of(cur)
        pa, pb = prev.get("pinned_secs"), cur.get("pinned_secs")
        if (sa is not None and sb is not None and sb > sa
                and isinstance(pa, (int, float))
                and isinstance(pb, (int, float)) and pb < pa):
            pin_resets.append(cur.get("elapsed_s"))
            if cur_start is not None:
                stretch_bounds.append({"start_s": cur_start, "end_s": sb,
                                       "duration_s": sb - cur_start})
            cur_start = sb
    if cur_start is not None and isinstance(last.get("elapsed_s"), (int, float)):
        stretch_bounds.append({"start_s": cur_start,
                               "end_s": float(last["elapsed_s"]),
                               "duration_s": float(last["elapsed_s"]) - cur_start})
    armed_secs_pin = sum(max(0.0, s["duration_s"] - pin_secs)
                         for s in stretch_bounds)

    # An independent second reading of the same window, off a different
    # field: ortho_selections is cumulative, so the arm was live across
    # the gaps on which it rose. Row sampling is coarse (about 60 s), so
    # this one rounds each partial gap up to a whole gap and reads high;
    # it is carried as a cross-check that the arm fired at all, not as
    # the figure to cite.
    armed_secs_delta = 0.0
    armed_gaps = 0
    disarmed_secs_after_last_selection = None
    last_rise_elapsed = None
    for prev, cur in zip(rows, rows[1:]):
        a, b = prev.get("ortho_selections"), cur.get("ortho_selections")
        ea, eb = prev.get("elapsed_s"), cur.get("elapsed_s")
        if (isinstance(a, int) and isinstance(b, int) and b > a
                and isinstance(ea, (int, float))
                and isinstance(eb, (int, float))):
            armed_secs_delta += eb - ea
            armed_gaps += 1
            last_rise_elapsed = eb
    if last_rise_elapsed is not None and isinstance(last.get("elapsed_s"),
                                                    (int, float)):
        disarmed_secs_after_last_selection = last["elapsed_s"] - last_rise_elapsed

    arming = {
        "first_armed_elapsed_s": (first_armed or {}).get("elapsed_s"),
        # Kept under its old name and its old arithmetic so the four
        # blocks stay comparable. It spans past a disarm and overstates
        # the window; cite armed_secs_by_selection_delta instead.
        "armed_span_s": (
            None if first_armed is None or last.get("elapsed_s") is None
            else last["elapsed_s"] - first_armed["elapsed_s"]),
        "armed_span_s_note": (
            "first nonzero cumulative counter to last row; runs past a "
            "disarm. Cite armed_secs_by_selection_delta."),
        # The figure to cite.
        "armed_secs_by_pin_clock": round(armed_secs_pin, 2),
        "pin_threshold_secs": pin_secs,
        "pin_stretches": stretch_bounds,
        "armed_secs_by_selection_delta": (
            round(armed_secs_delta, 2) if armed_gaps else 0.0),
        "armed_secs_by_selection_delta_note": (
            "coarse cross-check; row sampling rounds each partial gap up "
            "to a whole gap, so it reads high"),
        "armed_rows_counter_rose": armed_gaps,
        "last_selection_elapsed_s": last_rise_elapsed,
        "disarmed_secs_after_last_selection":
            disarmed_secs_after_last_selection,
        "pin_clock_reset_at_elapsed_s": pin_resets,
        "ortho_selections_final": last.get("ortho_selections"),
        "ortho_cols_improved_first_row": rows[0].get("ortho_cols_improved")
            if rows else None,
        "ortho_cols_improved_at_arming": (first_armed or {}).get(
            "ortho_cols_improved"),
        "ortho_cols_improved_final": last.get("ortho_cols_improved"),
        "cols_improved_gained_while_armed": (
            None if first_armed is None
            or not isinstance(last.get("ortho_cols_improved"), int)
            or not isinstance(first_armed.get("ortho_cols_improved"), int)
            else last["ortho_cols_improved"]
            - first_armed["ortho_cols_improved"]),
        "pinned_secs_final": last.get("pinned_secs"),
    }
    return {
        "rows": len(rows),
        "best_seen": best(FRONTIER_FIELD),
        "solutions": best("solutions"),
        "cells": best("cells"),
        "steps": best("steps"),
        "arming": arming,
        "last_row": last,
    }


# ---- refusals, before anything launches ------------------------------
porcelain = subprocess.check_output(
    ["git", "status", "--porcelain"], cwd=REPO, text=True)
assert porcelain.strip() == "", f"REFUSE: writer lock, tree not clean:\n{porcelain}"
assert not (REPO / ".git" / "index.lock").exists(), "REFUSE: .git/index.lock present"
assert not (REPO / "runs" / "forge" / "grant_state.json").exists(), \
    "REFUSE: grant_state.json exists, the grant has ended"
assert not cycle_dir.exists(), f"REFUSE: {cycle_dir} already exists"
before = sha(REPO / ROOT_REL)
assert before == ROOT_SHA, f"REFUSE: shared root drifted from the grant sha: {before}"
assert block_max_secs <= GRANT_MAX_SECS, \
    f"REFUSE: {block_max_secs} over the grant ceiling {GRANT_MAX_SECS}"
# The whole run's wall bound is 1200 s. The control's own cap is
# POSITIVE_CONTROL_MAX_SECS, so the worst case the run can reach is that
# cap plus this block's budget, and that has to fit inside the bound.
RUN_WALL_BOUND = 1200.0
assert loop_mod.POSITIVE_CONTROL_MAX_SECS + block_max_secs <= RUN_WALL_BOUND, \
    (f"REFUSE: control cap {loop_mod.POSITIVE_CONTROL_MAX_SECS} plus block "
     f"{block_max_secs} exceeds the run wall bound {RUN_WALL_BOUND}")
# Block 5 is the fifth and last of five. Four blocks have run under this
# grant. The count is summed from the cycle receipts on disk rather than
# assumed.
prior_under_grant = 0
for d in sorted((REPO / "runs" / "forge" / WALL).glob("*/cycle_receipt.json")):
    try:
        prior_under_grant += int(json.loads(d.read_text()).get(
            "blocks_under_grant") or 0)
    except (OSError, ValueError):
        pass
assert prior_under_grant == 4, \
    f"REFUSE: expected 4 granted blocks already spent, found {prior_under_grant}"
assert prior_under_grant + 1 <= 5, "REFUSE: this block would exceed the grant's five"

load_before = loadavg()

# ---- (a) verdict, (b) bundle, (c) index-only selection ---------------
manifest = load_wall_manifest(WALL)
verdict = campaign_verdict(manifest)
bundle = build_bundle(WALL, verdict)
selection = registry_mod.select_arm(bundle)
arm_index = selection["index"]
assert isinstance(arm_index, int), f"REFUSE: selector returned a name: {selection}"
arm = registry_mod.ARMS[arm_index]
assert registry_mod.is_auditable(arm) == "AUDITABLE", arm

budget = {"max_secs": block_max_secs, "max_steps": 2_000_000, "seed": 0,
          "control": "same seed, flag off"}

# No attended declaration is written here. Clause E puts that in a
# person's hands after the batch, and this grant's batch is declared
# after block 5.
attended_rows_before = 0
if attended.exists():
    attended_rows_before = len(
        [ln for ln in attended.read_text().splitlines() if ln.strip()])
block_index_rows_before = 0
if block_index.exists():
    block_index_rows_before = len(
        [ln for ln in block_index.read_text().splitlines() if ln.strip()])

cmd_prefix = [
    str(REPO / ".venv" / "bin" / "python"),
    str(REPO / "scripts" / "go_explore_solve.py"),
    "--root-state", ROOT_REL,
    "--profile", "configs/castlevania.yaml",
    "--hw-flags", HW,
    "--minutes", "20",
    "--workers", "4",
    "--seed", "0",
]

t0 = time.time()

# ---- the cycle's own positive control, through forge_cycle -----------
control_result = loop_mod.forge_cycle(
    WALL, bundle, registry_mod.ARMS, arm_index,
    cycle_id=cycle_id,
    budget=budget,
    cmd_prefix=cmd_prefix,
    grant_entry=GRANT,
    root_state_sha=ROOT_SHA[:16],
    k=1,
    stop_after_positive_control=True,
    out_base=REPO / "runs" / "forge",
    attended_log=attended,
    block_index=block_index,
    commit=HEAD[:7],
    date=DATE,
)
pc_receipt_path = Path(control_result["positive_control"]["receipt_path"])
pc_receipt = json.loads(pc_receipt_path.read_text())
pc_check = loop_mod.check_positive_control(pc_receipt)
pc = pc_receipt["positive_control"]
rederived_pc = positive_control_caught(
    injected_done=pc["injected_done"],
    trip_reason=pc_receipt["abort_reason"],
    injected_sha=pc["injected_sha"],
    root_sha_at_trip=pc["root_sha_at_trip"],
)
control_ok = (
    control_result["cycle_verdict"] == loop_mod.CYCLE_VOID
    and control_result["stop_reason"] == loop_mod.STOP_CONTROL_ONLY
    and pc_check["stop_reason"] is None
    and pc_check["derived_caught"] is True
    and rederived_pc is True
    and pc["caught"] is True
    and pc["banked_from_reset"] == 0
    and pc_receipt["abort_reason"] == "root_state_mismatch"
    and pc_receipt["watchdog_trips"] == 1
    and pc_receipt["banked"] == []
)
if not control_ok:
    print("POSITIVE CONTROL FAILED, NO GRANTED BLOCK LAUNCHED")
    print(json.dumps(control_result, indent=2, sort_keys=True, default=str))
    sys.exit(2)

# The control-only cycle receipt forge_cycle just wrote is kept beside the
# final one rather than being silently overwritten by the rewrite below.
shutil.copy2(cycle_dir / loop_mod.CYCLE_RECEIPT_NAME,
             cycle_dir / "cycle_receipt_after_control.json")

# ---- (d) one designed proposal, refuted, frozen, piloted -------------
proposals = proposal_mod.design_proposals(bundle, arm, arm_index, WALL,
                                          k=1, budget=budget)
prop = proposals[0]
history_as_tried = [{"arm": arm.name, "knobs": h.get("knobs", {})}
                    for h in arm.history]
combined_tried = list(bundle.get("arms_tried") or []) + history_as_tried
refute_rounds = 0
refute = proposal_mod.refute_proposal(prop, arms_tried=combined_tried,
                                      budget=budget, arm_name=arm.name)
while refute["rejected"] and refute_rounds < 2:
    prop = proposal_mod.repair_proposal(prop, refute["reasons"])
    refute_rounds += 1
    refute = proposal_mod.refute_proposal(prop, arms_tried=combined_tried,
                                          budget=budget, arm_name=arm.name)
if refute["rejected"]:
    print("REFUTER REJECTED THE ONLY PROPOSAL, NO GRANTED BLOCK LAUNCHED")
    print(json.dumps(refute, indent=2, sort_keys=True))
    sys.exit(3)

frozen_sha256 = proposal_mod.freeze_proposal(prop)
loop_mod._write_proposal_file(cycle_dir, WALL, cycle_id, 0, prop, frozen_sha256)

# The pin threshold the armed-seconds arithmetic uses is the frozen
# proposal's own knob, not a constant this file happens to carry.
designed_pin_secs = float(prop.get("knobs", {}).get("--ortho-pin-secs"))
assert designed_pin_secs == PIN_SECS, (
    f"REFUSE: designed --ortho-pin-secs {designed_pin_secs} is not the "
    f"{PIN_SECS} the armed-seconds arithmetic was checked against")

# The armed-seconds arithmetic is checked against the four published
# figures before it is applied to this block. If it stops reproducing
# them it is wrong, and nothing downstream may cite it.
_b1 = progress_reading(RECEIPTS_DIR / BLOCK1_CYCLE / "pilot_0" / "progress.jsonl")
_b2 = progress_reading(RECEIPTS_DIR / BLOCK2_CYCLE / "pilot_0" / "progress.jsonl")
_b3 = progress_reading(RECEIPTS_DIR / BLOCK3_CYCLE / "pilot_0" / "progress.jsonl")
_b4 = progress_reading(RECEIPTS_DIR / BLOCK4_CYCLE / "pilot_0" / "progress.jsonl")
_published = [39.0, 252.0, 193.0, 23.0]
_rederived = [_b1["arming"]["armed_secs_by_pin_clock"],
              _b2["arming"]["armed_secs_by_pin_clock"],
              _b3["arming"]["armed_secs_by_pin_clock"],
              _b4["arming"]["armed_secs_by_pin_clock"]]
assert _rederived == _published, (
    f"REFUSE: armed-seconds arithmetic returns {_rederived}, not the "
    f"published {_published}")

pilot_tag = "pilot_0"
pilot_out = cycle_dir / pilot_tag
pilot_plan = loop_mod._default_block_plan(
    wall_id=WALL, cycle_id=cycle_id, tag=pilot_tag, arm=arm, prop=prop,
    budget=budget, grant_entry=GRANT, root_state_sha=ROOT_SHA[:16],
    out_dir=pilot_out, cmd_prefix=cmd_prefix, inject_wrongful_reset=False,
    attended_log=attended, block_index=block_index)
(cycle_dir / "pilot_0_plan.json").write_text(
    json.dumps(pilot_plan, indent=2, sort_keys=True) + "\n")

load_at_block = loadavg()
pilot_receipt = run_block(pilot_plan)
frozen_still = proposal_mod.verify_frozen(prop, frozen_sha256)
load_after = loadavg()

elapsed = round(time.time() - t0, 2)
after = sha(REPO / ROOT_REL)

# ---- the cycle receipt over both blocks ------------------------------
blocks = [(loop_mod.POSITIVE_CONTROL_TAG, pc_receipt), (pilot_tag, pilot_receipt)]
lev = loop_mod.leverage(blocks, attended_log=attended, block_index=block_index)
pilot_aborted = bool(pilot_receipt.get("aborted")) or \
    (pilot_receipt.get("watchdog_trips") or 0) > 0
if pilot_aborted:
    cycle_verdict, stop_reason = loop_mod.CYCLE_VOID, "proposal_0_block_aborted"
elif lev["stop_reason"] is not None:
    cycle_verdict, stop_reason = loop_mod.CYCLE_VOID, lev["stop_reason"]
else:
    cycle_verdict, stop_reason = loop_mod.CYCLE_VOID, "no_matched_control_block_ran"

reading = loop_mod._default_reading_fn(pilot_receipt, arm=arm, prop=prop,
                                       out_dir=pilot_out)
result = {
    "wall_id": WALL, "cycle_id": cycle_id, "arm": arm.name,
    "cycle_verdict": cycle_verdict, "stop_reason": stop_reason,
    "null": None, "control": None,
    "proposals": [{
        "index": 0, "frozen_sha256": frozen_sha256,
        "repair_rounds": refute_rounds, "gate": None,
        "discard_stage": None, "discard_reason": None,
        "receipt": dict(pilot_receipt),
        "receipt_path": pilot_receipt.get("receipt_path"),
    }],
    "registration": None,
}
cycle_receipt_path = loop_mod.write_cycle_receipt(
    result, blocks, cycle_dir, grant_entry=GRANT,
    root_state_sha=ROOT_SHA[:16], commit=HEAD[:7], date=DATE,
    leverage_reading=lev)
cycle_receipt = json.loads(cycle_receipt_path.read_text())

# ---- the wall reading, from the pilot's own progress rows ------------
this_block = progress_reading(pilot_out / "progress.jsonl")


def earlier_block(cycle):
    """Read an earlier granted block's progress rows. The committed
    receipt copy is preferred; the runs/ copy is the fallback, and the
    two are byte-identical where both exist."""
    r = progress_reading(RECEIPTS_DIR / cycle / "pilot_0" / "progress.jsonl")
    if r["rows"] == 0:
        r = progress_reading(
            REPO / "runs" / "forge" / WALL / cycle / "pilot_0" / "progress.jsonl")
    return r


block1 = earlier_block(BLOCK1_CYCLE)
block2 = earlier_block(BLOCK2_CYCLE)
block3 = earlier_block(BLOCK3_CYCLE)
block4 = earlier_block(BLOCK4_CYCLE)
frontier_best = this_block["best_seen"]
advanced = bool(frontier_best is not None and frontier_best > PRIOR_BEST)


def delta(a, b):
    if a is None or b is None:
        return None
    return a - b


FIELDS = ("best_seen", "solutions", "cells", "steps", "rows")
wall_move = {
    "field_frontier": FRONTIER_FIELD,
    "prior_best_manifest": PRIOR_BEST,
    "true_frontier_replay_verified": TRUE_FRONTIER,
    "block5": {k: this_block[k] for k in FIELDS},
    "block4": {k: block4[k] for k in FIELDS},
    "block3": {k: block3[k] for k in FIELDS},
    "block2": {k: block2[k] for k in FIELDS},
    "block1": {k: block1[k] for k in FIELDS},
    "delta_vs_block1": {
        f: delta(this_block[f], block1[f])
        for f in ("best_seen", "solutions", "cells", "steps")},
    "delta_vs_block2": {
        f: delta(this_block[f], block2[f])
        for f in ("best_seen", "solutions", "cells", "steps")},
    "delta_vs_block3": {
        f: delta(this_block[f], block3[f])
        for f in ("best_seen", "solutions", "cells", "steps")},
    "delta_vs_block4": {
        f: delta(this_block[f], block4[f])
        for f in ("best_seen", "solutions", "cells", "steps")},
    "advanced_past_prior_best": advanced,
    "advanced_past_true_frontier": bool(
        frontier_best is not None and frontier_best > TRUE_FRONTIER),
    "wall_moved": advanced,
    "best_seen_identical_across_five_blocks": (
        this_block["best_seen"] == block1["best_seen"]
        == block2["best_seen"] == block3["best_seen"] == block4["best_seen"]),
    "solutions_zero_across_five_blocks": all(
        b["solutions"] == 0
        for b in (this_block, block1, block2, block3, block4)),
    "cells_across_five_blocks": [
        block1["cells"], block2["cells"], block3["cells"], block4["cells"],
        this_block["cells"]],
    "steps_across_five_blocks": [
        block1["steps"], block2["steps"], block3["steps"], block4["steps"],
        this_block["steps"]],
    "arming": {
        "block5": this_block["arming"],
        "block4": block4["arming"],
        "block3": block3["arming"],
        "block2": block2["arming"],
        "block1": block1["arming"],
    },
    "armed_secs_by_pin_clock_across_five_blocks": [
        block1["arming"]["armed_secs_by_pin_clock"],
        block2["arming"]["armed_secs_by_pin_clock"],
        block3["arming"]["armed_secs_by_pin_clock"],
        block4["arming"]["armed_secs_by_pin_clock"],
        this_block["arming"]["armed_secs_by_pin_clock"]],
    "armed_secs_pin_clock_reproduces_published_1_2_3_4": [
        block1["arming"]["armed_secs_by_pin_clock"],
        block2["arming"]["armed_secs_by_pin_clock"],
        block3["arming"]["armed_secs_by_pin_clock"],
        block4["arming"]["armed_secs_by_pin_clock"]] == [39.0, 252.0, 193.0,
                                                         23.0],
    "ortho_selections_final_across_five_blocks": [
        block1["arming"]["ortho_selections_final"],
        block2["arming"]["ortho_selections_final"],
        block3["arming"]["ortho_selections_final"],
        block4["arming"]["ortho_selections_final"],
        this_block["arming"]["ortho_selections_final"]],
    "ortho_cols_improved_final_across_five_blocks": [
        block1["arming"]["ortho_cols_improved_final"],
        block2["arming"]["ortho_cols_improved_final"],
        block3["arming"]["ortho_cols_improved_final"],
        block4["arming"]["ortho_cols_improved_final"],
        this_block["arming"]["ortho_cols_improved_final"]],
    "last_selection_elapsed_s_across_five_blocks": [
        block1["arming"]["last_selection_elapsed_s"],
        block2["arming"]["last_selection_elapsed_s"],
        block3["arming"]["last_selection_elapsed_s"],
        block4["arming"]["last_selection_elapsed_s"],
        this_block["arming"]["last_selection_elapsed_s"]],
}

# ---- the FORGE ledger entry, vocabulary-checked ----------------------
entry_fields = {
    "status": "FORGE-VOID",
    "arm": arm.name, "flag": arm.flag, "commit": HEAD[:7], "date": DATE,
    "detection": (
        f"telemetry read for {WALL}; the campaign verdict is "
        f"{verdict['verdict']} and the bundle's own mechanism class is "
        f"{bundle['mechanism_class'][0]['class']}, "
        f"{bundle['mechanism_class'][0]['certainty']}. "
        f"{arm.name} was selected by registry.select_arm, which returns an "
        f"index into the arm registry and never a name."),
    "mechanism": (
        f"knobs {prop.get('knobs', {})}, designed by "
        f"proposal.design_proposals from the wall's own cell_rate_history "
        f"window span. The designer is a deterministic table lookup, not a "
        f"model call."),
    "review": (
        "refuter checks (purity, redundancy, vacuity, budget) passed before "
        "this proposal was frozen and piloted; proposal.refute_proposal is a "
        "deterministic table lookup, not a model call. The proposal's frozen "
        f"sha256 is {frozen_sha256} and it verified unchanged after the "
        f"pilot: {frozen_still}."),
    "gate": (
        f"stage1 activity counter {arm.activity_counter} read "
        f"{reading['n_obs']} on the pilot block; stage2 was not read because "
        f"no matched control block ran in this cycle, so no stage2 verdict "
        f"is credited; inertness_mirror={prop.get('inertness_mirror')}."),
    "telemetry": [WALL, arm.activity_counter or "n/a",
                  prop.get("gate", {}).get("stage2", {}).get("metric", "n/a")],
    "gate_met": False,
    "gate_measure": (
        f"the cycle leverage ratio was not measured because no declaration "
        f"covers these blocks, the cycle read VOID under {stop_reason}, and "
        f"nothing registers"),
    "citable_as": (
        f"{arm.name} was piloted once more on {WALL} under the grant; the "
        f"cycle read VOID and no mechanism is validated by it"),
    "addenda": [],
}
entry_text = render_entry(entry_fields)
entry_violations = check_vocabulary(entry_text)
(cycle_dir / "CLAIMS_ENTRY.md").write_text(entry_text)

# ---- the leverage reading, re-read from the log and the index --------
pc_block_id = pc_receipt.get("cycle_id")
pilot_block_id = pilot_receipt.get("cycle_id")
leverage_readback = {
    b: read_block_leverage(b, attended_log=attended, block_index=block_index)
    for b in (pc_block_id, pilot_block_id) if b
}
index_rows = []
if block_index.exists():
    for line in block_index.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                index_rows.append(json.loads(line))
            except ValueError:
                pass

# ---- summary, re-derived rather than reported ------------------------
summary = {
    "cycle_id": cycle_id,
    "head": HEAD,
    "entry_point_control": "src/forge/loop.py::forge_cycle",
    "entry_point_granted_block": "src/forge/block.py::run_block",
    "plan_builder": "src/forge/loop.py::_default_block_plan",
    "grant_entry": GRANT,
    "granted_blocks_spent_before_this_run": prior_under_grant,
    "grant_blocks_allowed": 5,
    "wall_verdict": verdict["verdict"],
    "wall_class": bundle["mechanism_class"][0]["class"],
    "wall_class_certainty": bundle["mechanism_class"][0]["certainty"],
    "selection": selection,
    "selection_is_index": isinstance(selection.get("index"), int),
    "arm": arm.name,
    "arm_index": arm_index,
    "arm_auditable": registry_mod.is_auditable(arm),
    "designer": "src/forge/proposal.py::design_proposals (table lookup)",
    "refuter": "src/forge/proposal.py::refute_proposal (table lookup)",
    "refuter_rejected": refute["rejected"],
    "refuter_reasons": refute["reasons"],
    "refuter_repair_rounds": refute_rounds,
    "proposal_frozen_sha256": frozen_sha256,
    "proposal_frozen_verified_after_pilot": frozen_still,
    "proposal_knobs": prop.get("knobs", {}),
    "block_max_secs_requested": block_max_secs,
    "block_max_secs_grant_ceiling": GRANT_MAX_SECS,
    "run_wall_bound_secs": RUN_WALL_BOUND,
    "positive_control_max_secs": loop_mod.POSITIVE_CONTROL_MAX_SECS,
    "block_max_steps_requested": budget["max_steps"],
    "block_max_steps_grant_ceiling": GRANT_MAX_STEPS,
    "blocks_under_grant": cycle_receipt["blocks_under_grant"],
    "blocks_under_grant_tags": cycle_receipt["blocks_under_grant_tags"],
    "granted_blocks_spent_after_this_run":
        prior_under_grant + cycle_receipt["blocks_under_grant"],
    "grant_fully_spent_after_this_run":
        prior_under_grant + cycle_receipt["blocks_under_grant"] == 5,
    "control_cycle_verdict": control_result["cycle_verdict"],
    "control_cycle_stop_reason": control_result["stop_reason"],
    "six_positive_control_fields": {k: pc[k] for k in sorted(pc)},
    "control_caught_reported": pc["caught"],
    "control_caught_rederived_by_cycle":
        control_result["positive_control"]["check"]["derived_caught"],
    "control_caught_rederived_by_driver": rederived_pc,
    "control_caught_agrees": pc["caught"] == rederived_pc ==
        control_result["positive_control"]["check"]["derived_caught"],
    "control_abort_reason": pc_receipt["abort_reason"],
    "control_watchdog_trips": pc_receipt["watchdog_trips"],
    "control_banked": pc_receipt["banked"],
    "control_run_lock_hours": pc_receipt["run_lock_hours"],
    "pilot_stop": pilot_receipt["stop"],
    "pilot_aborted": pilot_receipt["aborted"],
    "pilot_abort_reason": pilot_receipt["abort_reason"],
    "pilot_watchdog_trips": pilot_receipt["watchdog_trips"],
    "pilot_banked": pilot_receipt["banked"],
    "pilot_bank_refused": pilot_receipt.get("bank_refused"),
    "pilot_quarantined_solutions": pilot_receipt.get("quarantined_solutions"),
    "pilot_positive_control": pilot_receipt["positive_control"],
    "pilot_run_lock_hours": pilot_receipt["run_lock_hours"],
    "pilot_attended_hours": pilot_receipt["attended_hours"],
    "pilot_attended_source": pilot_receipt["attended_source"],
    "pilot_ratio_machine_per_attended": pilot_receipt["ratio_machine_per_attended"],
    "pilot_ratio_ok": pilot_receipt["ratio_ok"],
    "pilot_ratio_reason": pilot_receipt["ratio_reason"],
    "watchdog_trips_sum_under_grant": cycle_receipt["watchdog_trips_sum"],
    "positive_control_watchdog_trips": cycle_receipt["positive_control_watchdog_trips"],
    "watchdog_trips_sum_all_blocks": cycle_receipt["watchdog_trips_sum_all_blocks"],
    "banked": cycle_receipt["banked"],
    "fabricated_clears_unretracted": cycle_receipt["fabricated_clears_unretracted"],
    "registration": cycle_receipt["registration"],
    "cycle_verdict": cycle_receipt["cycle_verdict"],
    "cycle_stop_reason": cycle_receipt["stop_reason"],
    "cycle_attended_hours": cycle_receipt["attended_hours"],
    "cycle_attended_sources": cycle_receipt["attended_sources"],
    "cycle_run_lock_hours": cycle_receipt["run_lock_hours"],
    "cycle_ratio_machine_per_attended": cycle_receipt["ratio_machine_per_attended"],
    "cycle_ratio_ok": cycle_receipt["ratio_ok"],
    "cycle_ratio_reason": cycle_receipt["ratio_reason"],
    "cycle_unreviewed_blocks": cycle_receipt["unreviewed_blocks"],
    "ratio_floor": RATIO_FLOOR,
    "leverage": lev,
    "leverage_consulted_for_verdict": stop_reason == lev["stop_reason"],
    "leverage_readback_from_log_and_index": leverage_readback,
    "attended_declaration_written_by_this_run": False,
    "attended_log_rows_before": attended_rows_before,
    "attended_log_rows_after": len(
        [ln for ln in attended.read_text().splitlines() if ln.strip()])
        if attended.exists() else 0,
    "block_index_rows_before": block_index_rows_before,
    "block_index_rows_after": len(index_rows),
    "block_index_rows": index_rows,
    "root_state_path": ROOT_REL,
    "root_state_sha256_grant": ROOT_SHA,
    "shared_root_sha256_before": before,
    "shared_root_sha256_after": after,
    "shared_root_unchanged": before == after,
    "shared_root_equals_grant_sha": before == ROOT_SHA == after,
    "shared_root_carries_marker": MARKER in (REPO / ROOT_REL).read_bytes(),
    "pilot_receipt_before_matches": pilot_receipt["root_state_sha256_before"] == before,
    "pilot_receipt_after_matches": pilot_receipt["root_state_sha256_after"] == after,
    "stage1_reading": reading,
    "wall": wall_move,
    "last_progress_row": this_block["last_row"],
    "ledger_entry_status": entry_fields["status"],
    "ledger_entry_vocabulary_violations": entry_violations,
    "ledger_entry_path": str((cycle_dir / "CLAIMS_ENTRY.md").relative_to(REPO)),
    "loadavg_before": load_before,
    "loadavg_at_block_launch": load_at_block,
    "loadavg_after": load_after,
    "run_wall_seconds": elapsed,
    "run_wall_inside_bound": elapsed <= RUN_WALL_BOUND,
    "grant_state_json_exists": (REPO / "runs" / "forge" / "grant_state.json").exists(),
}
(cycle_dir / "summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n")

ok = (
    cycle_receipt["blocks_under_grant"] == 1
    and cycle_receipt["blocks_under_grant_tags"] == [pilot_tag]
    and cycle_receipt["positive_control_watchdog_trips"] == 1
    and cycle_receipt["watchdog_trips_sum"] == pilot_receipt["watchdog_trips"]
    and cycle_receipt["registration"] is None
    and before == after == ROOT_SHA
    and summary["shared_root_carries_marker"] is False
    and summary["control_caught_agrees"] is True
    and frozen_still is True
    and entry_violations == []
    and summary["attended_log_rows_after"] == attended_rows_before
    and not (REPO / "runs" / "forge" / "grant_state.json").exists()
)
print("BLOCK 5", "OK" if ok else "CHECK FAILED")
print("CYCLE_RECEIPT " + json.dumps(cycle_receipt, indent=2, sort_keys=True))
print("SUMMARY " + json.dumps(summary, indent=2, sort_keys=True, default=str))
print("CLAIMS_ENTRY\n" + entry_text)
sys.exit(0 if ok else 1)
