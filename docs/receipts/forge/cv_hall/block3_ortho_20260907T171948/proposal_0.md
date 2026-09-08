# Forge proposal 0 — cv_hall/block3_ortho_20260907T171948

**Kind.** `knob`, arm index `0`.

**Wall class addressed.** KEY_BLIND

**Why the tried arms don't fit.** ortho is the highest-ranked registered arm for KEY_BLIND on cv_hall's bundle; proposal 0 re-parameterizes its pin-secs knob from the wall's own cell_rate_history window span rather than re-using the registry default unmodified.

**Knobs.** `{"--ortho-band": 1, "--ortho-bias": 0.3, "--ortho-macro-p": 0.0, "--ortho-pin-secs": 500.0, "--ortho-weight": 4.0, "mode": "up"}`

**Gate.** stage1: activity_counter FIRED, n_obs>0. stage2: metric=ortho_cols_improved threshold=8.0 vs=matched_control. stage3: ['frontier>prior_best replay-verified'].

**Kill conditions.** ['throughput cost >40%', 'archive >3x cells with no frontier motion', 'counter INERT']

**Budget.** `{"control": "same seed, flag off", "max_secs": 1000.0, "max_steps": 2000000, "seed": 0}`

**Inertness mirror.** `tests/test_go_explore_solve.py::test_the_ortho_arm_stays_inert_at_the_shipped_cli_defaults`

**Frozen.** sha256 `4cb0c68293ee819187a78affb0cebd4b862a2a37f5ddb8fd62153eb72bcf9941` (recorded before the pilot; any later edit to this proposal's fields changes this hash).
