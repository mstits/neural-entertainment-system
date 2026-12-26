# Integration record

This snapshot covers the six branches audited through `faa4d47`. See
[the project overview](../README.md) for subsequent experiments. Test
counts below refer to their respective revisions.

## Six local branches

GitHub advertised only `main` during the audit. The original local refs
retain their pre-rewrite history. Each original tip has the same Git tree
as its corresponding mstits commit in the integration history. The
different commit IDs explain why Git can still list the old refs under
`git branch --no-merged`. Keep new work based on the integrated history.

| Local branch | Original tip | Equivalent tip | Merge into main |
| --- | --- | --- | --- |
| `contra-lock-b-o2` | `ec21587` | `7ba77e0` | `778424c` |
| `league-integration` | `663b636` | `7989d6a` | `eb69a15` |
| `park/archive-tier-2026-09-03` | `4eae05d` | `42876eb` | `ac14241` |
| `wip/onboarding-gate-2026-08-26` | `f8a0a0b` | `f830a98` | `1051117` |
| `ws2-t1-arming` | `f9d3b5d` | `cfc8ed3` | `eb69a15` |
| `ws3-show-stream` | `c66a352` | `c6e6cd3` | `eb69a15` |

To check a pair where both histories are available, run
`git diff --exit-code ec21587 7ba77e0` and
`git merge-base --is-ancestor 7ba77e0 main`. Both should exit zero.

## Integration status, 2026-12-23

The macOS release build passes. The six local branches are integrated.
The onboarding checks were already present on main. The league work adds
a resumable show scheduler, overlay validation, telemetry, a watchdog,
and detector corpus tools. The two-segment scheduler self-check passes.
Live deployments still need to supply their component commands.

Go-Explore now compresses older states in memory by default. Disk spill
is optional. The new `latch` objective compares persistent changes against
a no-input replay and affects both selection paths. Lock objectives stay
off by default. See [solver storage and diagnostics](solver_storage_and_diagnostics.md)
for flags, test inputs, and the scheduler self-check.

| Check | Verified result |
| --- | --- |
| Clean Python checkout at `e43f94b` | 7,284 passed, 361 skipped, zero failures |
| Rust library after the mapper fix at `ac78e81` | 756 passed, one ignored |
| Python-enabled Rust suite | 827 passed, one ignored |
| CPU validation | All 8,991 trace instructions matched |
| Emulator parity | 146 passed, three skipped, one expected failure, one deselected |
| Focused integration tests after rebuilding | 368 passed, seven skipped |
| Library boot check | 790 of 796 showed motion, including every tested mapper 7 image |

These suites overlap. The clean run excludes machine-local inputs.
With local data, five timing and replay failures passed on rerun. The
historical 1-2 checkpoint was unavailable, so the original weights remain
unverified. A local, untracked profile also triggered the reward baseline
check. That check passed with the committed profiles alone. The
[compatibility section](../README.md#compatibility) explains the separate single-frame
check that still flags dim screens. See the
[mapper 7 results](receipts/rom_census/axrom_recheck_2026-12-23.md)
for the eight restored boots.


## Documentation verification

The documentation review used code at `f359b43` and a local Apple
Silicon installation. These checks have separate scopes.

| Check | Outcome |
| --- | --- |
| Documentation and related Python checks | 191 passed and six skipped. Three skips need local Bubble Bobble chains and three exclude profiles with declared reward weights. |
| Native extension freshness | Passed |
| Rust CPU trace and cartridge RAM sizing | One trace test and five sizing tests passed |
| Show rotation self-check | Two segments completed |
| Mario tape | All recorded transitions matched through input 31,202, ending mode 2, zero state loads |
| Zelda search tape | All 639 inputs replayed. Endpoint RAM, nametables and RGB matched. |
| Zelda live receipts | 528 standard and 528 disturbed episodes plus 72 of each in the inferred-color follow-up. All replayed successfully. |
| Training provenance | Failed on missing files and FORGE evidence checks |

The [provenance checker](../scripts/provenance_check.py) reported 114
missing allowlisted demonstrations, five missing quarantine artifacts
and 15 issues in ten existing FORGE entries. The latter include absent
test references, verdicts and unresolved default-off checks. The entries
themselves match the earlier revision. These findings leave the training
provenance gate open. They do not prevent replay of the bundled controller
inputs with matching local game data. See [the runbook](README.md#validation)
for commands and scope.
