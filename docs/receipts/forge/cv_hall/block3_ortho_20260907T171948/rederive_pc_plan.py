import json, sys
from pathlib import Path
REPO = Path.cwd().resolve()
sys.path.insert(0, str(REPO))
from src.forge import loop as loop_mod, registry as registry_mod
from src.forge.block import DEFAULT_ATTENDED_LOG, DEFAULT_BLOCK_INDEX
WALL = "cv_hall"
CID = "block3_ortho_20260907T171948"
GRANT = "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01"
ROOT_SHA16 = "00a93d0aae5b27d2"
arm = registry_mod.ARMS[0]
budget = {"max_secs": 1000.0, "max_steps": 2_000_000, "seed": 0,
          "control": "same seed, flag off"}
pc_budget = dict(budget)
pc_budget["max_secs"] = min(budget["max_secs"], loop_mod.POSITIVE_CONTROL_MAX_SECS)
cmd_prefix = [
    str(REPO / ".venv" / "bin" / "python"),
    str(REPO / "scripts" / "go_explore_solve.py"),
    "--root-state", "runs/cv_chain_hw2/entrances/entrance_after_2.state",
    "--profile", "configs/castlevania.yaml",
    "--hw-flags", "reset_alignment,mmio_read_timing,dmc_stall_timing,nmi_poll_timing",
    "--minutes", "20", "--workers", "4", "--seed", "0",
]
out = loop_mod._out_dir_for(WALL, CID, loop_mod.POSITIVE_CONTROL_TAG,
                            REPO / "runs" / "forge")
plan = loop_mod._default_block_plan(
    wall_id=WALL, cycle_id=CID, tag=loop_mod.POSITIVE_CONTROL_TAG,
    arm=arm, prop={"knobs": {}}, budget=pc_budget, grant_entry=GRANT,
    root_state_sha=ROOT_SHA16, out_dir=out, cmd_prefix=cmd_prefix,
    attended_log=DEFAULT_ATTENDED_LOG, block_index=DEFAULT_BLOCK_INDEX,
    inject_wrongful_reset=True)
p = out / "plan_rederived.json"
p.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
print(p)
print(json.dumps(plan, indent=2, sort_keys=True))
