**FORGE-VOID for the ortho (`--ortho`), commit `629ac40`, 2026-09-07.** **Detection.** telemetry read for cv_hall; the campaign verdict is STALLED and the bundle's own mechanism class is KEY_BLIND, confirmed_by_receipt. ortho was selected by registry.select_arm, which returns an index into the arm registry and never a name.

**Mechanism.** knobs {'--ortho-pin-secs': 500.0, '--ortho-bias': 0.3, '--ortho-band': 1, '--ortho-weight': 4.0, '--ortho-macro-p': 0.0, 'mode': 'up'}, designed by proposal.design_proposals from the wall's own cell_rate_history window span. The designer is a deterministic table lookup, not a model call.

**Review.** refuter checks (purity, redundancy, vacuity, budget) passed before this proposal was frozen and piloted; proposal.refute_proposal is a deterministic table lookup, not a model call. The proposal's frozen sha256 is 4cb0c68293ee819187a78affb0cebd4b862a2a37f5ddb8fd62153eb72bcf9941 and it verified unchanged after the pilot: True.

**Gate.** stage1 activity counter ortho_selections read 504 on the pilot block; stage2 was not read because no matched control block ran in this cycle, so no stage2 verdict is credited; inertness_mirror=tests/test_go_explore_solve.py::test_the_ortho_arm_stays_inert_at_the_shipped_cli_defaults.

**Tier-3 sentence.** Designing this arm is LLM guidance of exploration in the plain sense; it is permitted under CLAIMS.md's purity boundary because the design is game-agnostic machinery, its knob settings are derived only from this run's own telemetry (cv_hall, ortho_selections, ortho_cols_improved), and it references no route, map, disassembly, or game-specific instruction: the test "could this decision have been made by a party who has never seen the game" holds.

**Status at forging.** Status at forging: gate not met, the cycle leverage ratio was not measured because no declaration covers these blocks, the cycle read VOID under leverage_ratio_unmeasured, and nothing registers.

**Citable as.** ortho was piloted once more on cv_hall under the grant; the cycle read VOID and no mechanism is validated by it

**Addenda.** None.
