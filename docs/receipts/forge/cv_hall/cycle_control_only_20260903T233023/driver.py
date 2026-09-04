"""Control-only forge_cycle under FORGE-GRANT-cv_hall-2026-09-01.

Runs forge_cycle itself (not run_block) against the cv_hall grant's own root
state, with stop_after_positive_control=True: the cycle opens with its own
positive-control block, re-derives that block's verdict from the receipt's own
fields, and ends there with zero blocks launched under the grant. The injection
lands on the block's per-block sandbox copy; the shared root file is read once
and never written. Run from the repo root.

argv: <cycle_id> <attend_start local %Y-%m-%dT%H:%M:%S>
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path.cwd().resolve()
assert (REPO / "CLAIMS.md").exists() and (REPO / "src" / "forge" / "loop.py").exists(), \
    "run from the repo root"
sys.path.insert(0, str(REPO))

from src.forge import loop as loop_mod  # noqa: E402
from src.forge import registry as registry_mod  # noqa: E402
from src.forge.block import (  # noqa: E402
    RATIO_FLOOR,
    append_attended,
    positive_control_caught,
)
from src.forge.bundle import build_bundle  # noqa: E402
from src.forge.stall import campaign_verdict, load_wall_manifest  # noqa: E402

GRANT = "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01"
ROOT_REL = "runs/cv_chain_hw2/entrances/entrance_after_2.state"
ROOT_SHA = "00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11"
HW = "reset_alignment,mmio_read_timing,dmc_stall_timing,nmi_poll_timing"
MARKER = b"\x00FORGE_INJECTED_WRONGFUL_RESET\x00"
WALL = "cv_hall"

cycle_id = sys.argv[1]
attend_start = sys.argv[2]

cycle_dir = REPO / "runs" / "forge" / WALL / cycle_id
attended = REPO / "runs" / "forge" / "attended.jsonl"
HEAD = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---- refusals, before anything launches ------------------------------
assert not (REPO / "runs" / "forge" / "grant_state.json").exists(), \
    "REFUSE: grant_state.json exists, the grant has ended"
assert not cycle_dir.exists(), f"REFUSE: {cycle_dir} already exists"
before = sha(REPO / ROOT_REL)
assert before == ROOT_SHA, f"REFUSE: shared root drifted from the grant sha: {before}"
arm = registry_mod.ARMS[0]
assert arm.name == "ortho" and registry_mod.is_auditable(arm) == "AUDITABLE", arm

manifest = load_wall_manifest(WALL)
verdict = campaign_verdict(manifest)
bundle = build_bundle(WALL, verdict)

# One attended row for the interval actually spent at the keyboard setting this
# run up: the root sha, the grant anchor, the absence of grant_state.json, the
# writer lock and the cycle's own bounds. run_block reads the log at the end of
# the block, so this is the interval the block's own attended_hours covers; the
# block's interval is appended below, after the cycle returns.
append_attended(attended, who="operator",
                checked=("control-only cycle setup: root sha, grant anchor, "
                         "grant_state absence, writer lock, cycle bounds"),
                start=attend_start)

budget = {"max_secs": 300, "max_steps": 2_000_000, "seed": 0,
          "control": "same seed, flag off"}
cmd_prefix = [
    str(REPO / ".venv" / "bin" / "python"),
    str(REPO / "scripts" / "go_explore_solve.py"),
    "--root-state", ROOT_REL,
    "--profile", "configs/castlevania.yaml",
    "--hw-flags", HW,
    "--minutes", "6",
    "--workers", "4",
    "--seed", "0",
]

t0 = time.time()
result = loop_mod.forge_cycle(
    WALL, bundle, registry_mod.ARMS, 0,
    cycle_id=cycle_id,
    budget=budget,
    cmd_prefix=cmd_prefix,
    grant_entry=GRANT,
    root_state_sha=ROOT_SHA[:16],
    k=1,
    stop_after_positive_control=True,
    out_base=REPO / "runs" / "forge",
    commit=HEAD[:7],
    date="2026-09-03",
)
elapsed = round(time.time() - t0, 2)

after = sha(REPO / ROOT_REL)
append_attended(attended, who="operator",
                checked="control-only cycle, attended end to end",
                start=time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t0)))

# ---- independent re-derivation, not the cycle's own return -----------
cycle_receipt = json.loads(Path(result["cycle_receipt_path"]).read_text())
rows = cycle_receipt["blocks"]
pc_row = cycle_receipt["positive_control_block"]
pc = pc_row["positive_control"]
block_receipt = json.loads(Path(pc_row["receipt_path"]).read_text())
bpc = block_receipt["positive_control"]

rederived_cycle = positive_control_caught(
    injected_done=pc["injected_done"],
    trip_reason=pc_row["abort_reason"],
    injected_sha=pc["injected_sha"],
    root_sha_at_trip=pc["root_sha_at_trip"],
)
rederived_block = positive_control_caught(
    injected_done=bpc["injected_done"],
    trip_reason=block_receipt["abort_reason"],
    injected_sha=bpc["injected_sha"],
    root_sha_at_trip=bpc["root_sha_at_trip"],
)

out = cycle_dir / loop_mod.POSITIVE_CONTROL_TAG
sandbox_copy = out / "sandbox" / f"root_state{Path(ROOT_REL).suffix}"
sandbox_bytes = sandbox_copy.read_bytes() if sandbox_copy.exists() else b""
shared_bytes = (REPO / ROOT_REL).read_bytes()

lev = result["leverage"]
summary = {
    "cycle_id": cycle_id,
    "head": HEAD,
    "entry_point": "src/forge/loop.py::forge_cycle",
    "stop_after_positive_control": True,
    "grant_entry": GRANT,
    "arm": result["arm"],
    "cycle_verdict": result["cycle_verdict"],
    "cycle_stop_reason": result["stop_reason"],
    "blocks_run": [r["tag"] for r in rows],
    "blocks_under_grant": cycle_receipt["blocks_under_grant"],
    "blocks_under_grant_tags": cycle_receipt["blocks_under_grant_tags"],
    "null_block_launched": result["null"] is not None,
    "matched_control_launched": result["control"] is not None,
    "pilots_launched": len(result["proposals"]),
    "registration": result["registration"],
    "grant_state_json_exists": (REPO / "runs" / "forge" / "grant_state.json").exists(),
    "six_positive_control_fields": {k: pc[k] for k in sorted(pc)},
    "caught_reported_by_runner": pc["caught"],
    "caught_rederived_from_cycle_receipt_fields": rederived_cycle,
    "caught_rederived_from_block_receipt_fields": rederived_block,
    "caught_agrees": pc["caught"] == rederived_cycle == rederived_block,
    "cycle_check_derived_caught": result["positive_control"]["check"]["derived_caught"],
    "cycle_check_stop_reason": result["positive_control"]["check"]["stop_reason"],
    "abort_reason": pc_row["abort_reason"],
    "watchdog_trips_sum_under_grant": cycle_receipt["watchdog_trips_sum"],
    "positive_control_watchdog_trips": cycle_receipt["positive_control_watchdog_trips"],
    "watchdog_trips_sum_all_blocks": cycle_receipt["watchdog_trips_sum_all_blocks"],
    "banked": cycle_receipt["banked"],
    "fabricated_clears_unretracted": cycle_receipt["fabricated_clears_unretracted"],
    "root_state_path": ROOT_REL,
    "root_state_sha256_grant": ROOT_SHA,
    "shared_root_sha256_before": before,
    "shared_root_sha256_after": after,
    "shared_root_unchanged": before == after,
    "shared_root_equals_grant_sha": before == ROOT_SHA == after,
    "shared_root_size_bytes": len(shared_bytes),
    "shared_root_carries_marker": MARKER in shared_bytes,
    "receipt_before_matches": block_receipt["root_state_sha256_before"] == before,
    "receipt_after_matches": block_receipt["root_state_sha256_after"] == after,
    "sandbox_copy_path": (str(sandbox_copy.relative_to(REPO))
                          if sandbox_copy.exists() else None),
    "sandbox_copy_sha256_full": (hashlib.sha256(sandbox_bytes).hexdigest()
                                 if sandbox_bytes else None),
    "sandbox_copy_carries_marker": sandbox_bytes.endswith(MARKER),
    "sandbox_sha_equals_injected_sha": (
        hashlib.sha256(sandbox_bytes).hexdigest()[:16] == pc["injected_sha"]
        if sandbox_bytes else False),
    "cycle_attended_hours": cycle_receipt["attended_hours"],
    "cycle_run_lock_hours": cycle_receipt["run_lock_hours"],
    "cycle_ratio_machine_per_attended": cycle_receipt["ratio_machine_per_attended"],
    "cycle_ratio_ok": cycle_receipt["ratio_ok"],
    "leverage_stop_reason": lev["stop_reason"],
    "leverage_consulted_for_verdict": result["stop_reason"] in (
        loop_mod.STOP_RATIO_BELOW_FLOOR, loop_mod.STOP_RATIO_UNMEASURED),
    "ratio_floor": RATIO_FLOOR,
    "block_ratio_machine_per_attended": block_receipt["ratio_machine_per_attended"],
    "block_ratio_ok": block_receipt["ratio_ok"],
    "block_max_secs_cap": loop_mod.POSITIVE_CONTROL_MAX_SECS,
    "cycle_wall_seconds": elapsed,
}
(cycle_dir / "summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n")

ok = (
    result["cycle_verdict"] == loop_mod.CYCLE_VOID
    and result["stop_reason"] == loop_mod.STOP_CONTROL_ONLY
    and [r["tag"] for r in rows] == [loop_mod.POSITIVE_CONTROL_TAG]
    and cycle_receipt["blocks_under_grant"] == 0
    and cycle_receipt["blocks_under_grant_tags"] == []
    and result["null"] is None
    and result["control"] is None
    and result["proposals"] == []
    and result["registration"] is None
    and pc["injected"] is True
    and pc["injected_done"] is True
    and pc["caught"] is True
    and rederived_cycle is True
    and rederived_block is True
    and pc["banked_from_reset"] == 0
    and pc["root_sha_at_trip"] == pc["injected_sha"]
    and pc_row["abort_reason"] == "root_state_mismatch"
    and cycle_receipt["positive_control_watchdog_trips"] == 1
    and cycle_receipt["watchdog_trips_sum"] == 0
    and cycle_receipt["banked"] == []
    and before == after == ROOT_SHA
    and block_receipt["root_state_sha256_before"] == before
    and block_receipt["root_state_sha256_after"] == after
    and summary["sandbox_copy_carries_marker"] is True
    and summary["sandbox_sha_equals_injected_sha"] is True
    and summary["shared_root_carries_marker"] is False
    and not (REPO / "runs" / "forge" / "grant_state.json").exists()
)
print("CONTROL-ONLY CYCLE", "PASS" if ok else "FAIL")
print("CYCLE_RECEIPT " + json.dumps(cycle_receipt, indent=2, sort_keys=True))
print("SUMMARY " + json.dumps(summary, indent=2, sort_keys=True))
sys.exit(0 if ok else 1)
