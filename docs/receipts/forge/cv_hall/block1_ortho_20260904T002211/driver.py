"""Block 1 of at most 5 under FORGE-GRANT-cv_hall-2026-09-01.

The cycle's own positive control runs first, through
``src/forge/loop.py::forge_cycle`` with ``stop_after_positive_control=True``,
so the watchdog is shown firing under a live child at this HEAD before any
granted block starts. The granted block is then launched by
``src/forge/block.py::run_block`` from a plan
``src/forge/loop.py::_default_block_plan`` builds, because ``forge_cycle``
has no mode that runs exactly one block under a grant: its smallest full
cycle is a null block, a matched control and a pilot, which is three of the
grant's five. Running one block is what the dispatch asked for, so the
driver spends one and says here that it did.

Arm selection is index-only (``registry.select_arm`` returns an index into
``registry.ARMS``, never a name). The designer
(``proposal.design_proposals``) and the refuter
(``proposal.refute_proposal``) are deterministic table lookups, not model
calls. The proposal is frozen before the pilot and verified after.

argv: <cycle_id> <attend_start local %Y-%m-%dT%H:%M:%S> <block_max_secs>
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
    GRANT_MAX_SECS,
    GRANT_MAX_STEPS,
    RATIO_FLOOR,
    append_attended,
    positive_control_caught,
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

cycle_id = sys.argv[1]
attend_start = sys.argv[2]
block_max_secs = float(sys.argv[3])

cycle_dir = REPO / "runs" / "forge" / WALL / cycle_id
attended = REPO / "runs" / "forge" / "attended.jsonl"
HEAD = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def loadavg():
    one, five, fifteen = os.getloadavg()
    return {"1m": round(one, 2), "5m": round(five, 2),
            "15m": round(fifteen, 2), "ncpu": os.cpu_count(),
            "t": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())}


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

# One attended row for the interval actually spent at the keyboard on this
# run before launch: the loadavg reading, the writer lock, the root sha, the
# grant anchor, the absence of grant_state.json, the wall verdict, the
# bundle, the index-only selection and the block bounds. run_block reads
# the whole log at the end of each block, so this is the interval both
# blocks' attended_hours cover; the run's own interval is appended after.
append_attended(attended, who="operator",
                checked=("block 1 setup: loadavg, writer lock, root sha, "
                         "grant anchor, grant_state absence, wall verdict, "
                         "bundle, index-only selection, block bounds"),
                start=attend_start)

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
    commit=HEAD[:7],
    date="2026-09-04",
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
    out_dir=pilot_out, cmd_prefix=cmd_prefix, inject_wrongful_reset=False)
(cycle_dir / "pilot_0_plan.json").write_text(
    json.dumps(pilot_plan, indent=2, sort_keys=True) + "\n")

load_at_block = loadavg()
pilot_receipt = run_block(pilot_plan)
frozen_still = proposal_mod.verify_frozen(prop, frozen_sha256)
load_after = loadavg()

elapsed = round(time.time() - t0, 2)
after = sha(REPO / ROOT_REL)
append_attended(attended, who="operator",
                checked="block 1, control and granted block, attended end to end",
                start=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)))

# ---- the cycle receipt over both blocks ------------------------------
blocks = [(loop_mod.POSITIVE_CONTROL_TAG, pc_receipt), (pilot_tag, pilot_receipt)]
lev = loop_mod.leverage(blocks)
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
    root_state_sha=ROOT_SHA[:16], commit=HEAD[:7], date="2026-09-04")
cycle_receipt = json.loads(cycle_receipt_path.read_text())

# ---- the frontier reading, from the pilot's own progress rows --------
progress_rows = []
try:
    for line in (pilot_out / "progress.jsonl").read_text().splitlines():
        line = line.strip()
        if line:
            try:
                progress_rows.append(json.loads(line))
            except ValueError:
                continue
except OSError:
    pass
frontier_values = [r.get(FRONTIER_FIELD) for r in progress_rows
                   if isinstance(r.get(FRONTIER_FIELD), (int, float))]
frontier_best = max(frontier_values) if frontier_values else None
advanced = bool(frontier_best is not None and frontier_best > PRIOR_BEST)
last_row = progress_rows[-1] if progress_rows else {}

# ---- the FORGE ledger entry, vocabulary-checked ----------------------
entry_fields = {
    "status": "FORGE-VOID",
    "arm": arm.name, "flag": arm.flag, "commit": HEAD[:7], "date": "2026-09-04",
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
        f"the cycle leverage ratio read under its floor and the cycle read "
        f"VOID under {stop_reason}, so nothing registers"),
    "citable_as": (
        f"{arm.name} was piloted once on {WALL} under the grant; the cycle "
        f"read VOID and no mechanism is validated by it"),
    "addenda": [],
}
entry_text = render_entry(entry_fields)
entry_violations = check_vocabulary(entry_text)
(cycle_dir / "CLAIMS_ENTRY.md").write_text(entry_text)

# ---- summary, re-derived rather than reported ------------------------
summary = {
    "cycle_id": cycle_id,
    "head": HEAD,
    "entry_point_control": "src/forge/loop.py::forge_cycle",
    "entry_point_granted_block": "src/forge/block.py::run_block",
    "plan_builder": "src/forge/loop.py::_default_block_plan",
    "grant_entry": GRANT,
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
    "block_max_steps_requested": budget["max_steps"],
    "block_max_steps_grant_ceiling": GRANT_MAX_STEPS,
    "blocks_under_grant": cycle_receipt["blocks_under_grant"],
    "blocks_under_grant_tags": cycle_receipt["blocks_under_grant_tags"],
    "grant_blocks_allowed": 5,
    "control_cycle_verdict": control_result["cycle_verdict"],
    "control_cycle_stop_reason": control_result["stop_reason"],
    "six_positive_control_fields": {k: pc[k] for k in sorted(pc)},
    "control_caught_reported": pc["caught"],
    "control_caught_rederived_by_cycle": control_result["positive_control"]["check"]["derived_caught"],
    "control_caught_rederived_by_driver": rederived_pc,
    "control_caught_agrees": pc["caught"] == rederived_pc ==
        control_result["positive_control"]["check"]["derived_caught"],
    "control_abort_reason": pc_receipt["abort_reason"],
    "control_watchdog_trips": pc_receipt["watchdog_trips"],
    "control_banked": pc_receipt["banked"],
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
    "pilot_ratio_machine_per_attended": pilot_receipt["ratio_machine_per_attended"],
    "pilot_ratio_ok": pilot_receipt["ratio_ok"],
    "watchdog_trips_sum_under_grant": cycle_receipt["watchdog_trips_sum"],
    "positive_control_watchdog_trips": cycle_receipt["positive_control_watchdog_trips"],
    "watchdog_trips_sum_all_blocks": cycle_receipt["watchdog_trips_sum_all_blocks"],
    "banked": cycle_receipt["banked"],
    "fabricated_clears_unretracted": cycle_receipt["fabricated_clears_unretracted"],
    "registration": cycle_receipt["registration"],
    "cycle_verdict": cycle_receipt["cycle_verdict"],
    "cycle_stop_reason": cycle_receipt["stop_reason"],
    "cycle_attended_hours": cycle_receipt["attended_hours"],
    "cycle_run_lock_hours": cycle_receipt["run_lock_hours"],
    "cycle_ratio_machine_per_attended": cycle_receipt["ratio_machine_per_attended"],
    "cycle_ratio_ok": cycle_receipt["ratio_ok"],
    "ratio_floor": RATIO_FLOOR,
    "leverage": lev,
    "leverage_consulted_for_verdict": stop_reason == lev["stop_reason"],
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
    "frontier_field": FRONTIER_FIELD,
    "frontier_prior_best": PRIOR_BEST,
    "frontier_true_replay_verified": TRUE_FRONTIER,
    "frontier_best_this_block": frontier_best,
    "advanced": advanced,
    "progress_rows": len(progress_rows),
    "last_progress_row": last_row,
    "ledger_entry_status": entry_fields["status"],
    "ledger_entry_vocabulary_violations": entry_violations,
    "ledger_entry_path": str((cycle_dir / "CLAIMS_ENTRY.md").relative_to(REPO)),
    "loadavg_before": load_before,
    "loadavg_at_block_launch": load_at_block,
    "loadavg_after": load_after,
    "run_wall_seconds": elapsed,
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
    and not (REPO / "runs" / "forge" / "grant_state.json").exists()
)
print("BLOCK 1", "OK" if ok else "CHECK FAILED")
print("CYCLE_RECEIPT " + json.dumps(cycle_receipt, indent=2, sort_keys=True))
print("SUMMARY " + json.dumps(summary, indent=2, sort_keys=True, default=str))
print("CLAIMS_ENTRY\n" + entry_text)
sys.exit(0 if ok else 1)
