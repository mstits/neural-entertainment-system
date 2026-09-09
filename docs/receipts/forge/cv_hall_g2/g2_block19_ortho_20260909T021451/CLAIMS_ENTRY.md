**FORGE-VOID for the ortho (`--ortho`), commit `94b2094`, 2026-09-08.** **Detection.** block 19 of the 20 this grant allows on cv_hall, and sample 10 of the 10 for this arm. The arm for a block is fixed by registry.round_robin_pick over registry.grant_pool, which returns an index into the arm registry and never a name.

**Mechanism.** knobs {'--ortho-pin-secs': 500.0, '--ortho-bias': 0.3, '--ortho-band': 1, '--ortho-weight': 4.0, '--ortho-macro-p': 0.0, 'mode': 'up'}, frozen once at grant start and reused for every block of this arm. replicate design, redundancy waived by FORGE-GRANT-cv_hall-2026-09-08.

**Review.** the refuter checks purity, vacuity and budget ran against this proposal before it was frozen; redundancy is waived by the grant, stated above. The frozen sha256 is 0b0ae4e265eaa872d5454ec5a7e5f314fb622e2b92e182b4a1c616f7e1959377.

**Gate.** stage two of this grant is an interval on the difference of per-arm means of S, the time-averaged cells over the block grid, and it is read once over the whole grant rather than per block. This block contributes S 3123.5882 over 17 progress rows; no verdict is credited here.

**Tier-3 sentence.** Designing this arm is LLM guidance of exploration in the plain sense; it is permitted under CLAIMS.md's purity boundary because the design is game-agnostic machinery, its knob settings are derived only from this run's own telemetry (cv_hall, ortho_selections, cells), and it references no route, map, disassembly, or game-specific instruction: the test "could this decision have been made by a party who has never seen the game" holds.

**Status at forging.** Status at forging: gate not met, the leverage ratio for this block was not measured, because no declaration covers it while the run is unattended, and the cycle reads VOID under leverage_ratio_unmeasured.

**Citable as.** ortho ran one bounded block on cv_hall under the second grant; the cycle read VOID and no mechanism is validated by it

**Addenda.** None.
