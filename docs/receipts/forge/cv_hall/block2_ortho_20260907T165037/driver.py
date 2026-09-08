"""Block 2 of at most 5 under FORGE-GRANT-cv_hall-2026-09-01.

Same shape as block 1's driver, with one deliberate difference: this run
declares no attended minutes. Clause E of the specification (CLAIMS.md
addendum of 2026-09-07) makes an attended row a declaration over a batch
of blocks, written once by a person after the sitting that reviewed them.
This grant's batch is declared after block 5, so block 2's blocks carry no
covering declaration while they run and the leverage reading is UNREVIEWED
rather than a number. The driver does not write one on their behalf, and
does not substitute a friendlier reading for the one the shipped
arithmetic returns.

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

# Block 1's own readings, for the comparison this run is asked to make.
BLOCK1_CYCLE = "block1_ortho_20260904T002211"
BLOCK1_RECEIPT = REPO / "docs" / "receipts" / "forge" / "cv_hall" / BLOCK1_CYCLE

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


def progress_reading(path):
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

    return {
        "rows": len(rows),
        "best_seen": best(FRONTIER_FIELD),
        "solutions": best("solutions"),
        "cells": best("cells"),
        "steps": best("steps"),
        "last_row": rows[-1] if rows else {},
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
# Block 2 is the second of five. One block has run under this grant.
prior_under_grant = 0
for d in sorted((REPO / "runs" / "forge" / WALL).glob("*/cycle_receipt.json")):
    try:
        prior_under_grant += int(json.loads(d.read_text()).get(
            "blocks_under_grant") or 0)
    except (OSError, ValueError):
        pass
assert prior_under_grant == 1, \
    f"REFUSE: expected 1 granted block already spent, found {prior_under_grant}"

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
block1 = progress_reading(
    BLOCK1_RECEIPT.parent / BLOCK1_CYCLE / "pilot_0" / "progress.jsonl")
if block1["rows"] == 0:
    block1 = progress_reading(
        REPO / "runs" / "forge" / WALL / BLOCK1_CYCLE / "pilot_0" / "progress.jsonl")
frontier_best = this_block["best_seen"]
advanced = bool(frontier_best is not None and frontier_best > PRIOR_BEST)


def delta(a, b):
    if a is None or b is None:
        return None
    return a - b


wall_move = {
    "field_frontier": FRONTIER_FIELD,
    "prior_best_manifest": PRIOR_BEST,
    "true_frontier_replay_verified": TRUE_FRONTIER,
    "block2": {k: this_block[k] for k in
               ("best_seen", "solutions", "cells", "steps", "rows")},
    "block1": {k: block1[k] for k in
               ("best_seen", "solutions", "cells", "steps", "rows")},
    "delta_vs_block1": {
        "best_seen": delta(this_block["best_seen"], block1["best_seen"]),
        "solutions": delta(this_block["solutions"], block1["solutions"]),
        "cells": delta(this_block["cells"], block1["cells"]),
        "steps": delta(this_block["steps"], block1["steps"]),
    },
    "advanced_past_prior_best": advanced,
    "advanced_past_true_frontier": bool(
        frontier_best is not None and frontier_best > TRUE_FRONTIER),
    "wall_moved": advanced,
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
print("BLOCK 2", "OK" if ok else "CHECK FAILED")
print("CYCLE_RECEIPT " + json.dumps(cycle_receipt, indent=2, sort_keys=True))
print("SUMMARY " + json.dumps(summary, indent=2, sort_keys=True, default=str))
print("CLAIMS_ENTRY\n" + entry_text)
sys.exit(0 if ok else 1)
