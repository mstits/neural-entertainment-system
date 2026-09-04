# Control-only forge_cycle, cv_hall grant, 2026-09-03

`src/forge/loop.py::forge_cycle` ran the cv_hall grant's positive control as its
own block and stopped there, with zero blocks launched under the grant. The
watchdog caught the runner's own injection, the shared root state was read once
and never written, and nothing registered, banked or queued. Entry point was
`forge_cycle`, not `run_block`.

Cycle `cycle_control_only_20260903T233023`, wall `cv_hall`, arm `ortho`, at HEAD
`b399f7044429f52d12b64d70c7f7f249b58b9ceb`. Started 2026-09-04T06:30:39Z, ended
06:31:43Z; the cycle's own wall clock was 63.2 s. Grant anchor
`CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01`.

## What ran, and what did not

| field | value | where |
|---|---|---|
| `blocks` | `["positive_control"]` | `cycle_receipt.json` |
| `blocks_under_grant` | 0 | `cycle_receipt.json` |
| `blocks_under_grant_tags` | `[]` | `cycle_receipt.json` |
| `cycle_verdict` | `VOID` | `cycle_receipt.json` |
| `stop_reason` | `stopped_after_positive_control` | `cycle_receipt.json` |
| null block launched | no | `summary.json` `null_block_launched` |
| matched control launched | no | `summary.json` `matched_control_launched` |
| pilots launched | 0 | `summary.json` `pilots_launched` |
| `registration` | `null` | `cycle_receipt.json` |
| `banked` | `[]` | `cycle_receipt.json` |
| `watchdog_trips_sum` (granted blocks) | 0 | `cycle_receipt.json` |
| `positive_control_watchdog_trips` | 1 | `cycle_receipt.json` |
| `watchdog_trips_sum_all_blocks` | 1 | `cycle_receipt.json` |
| `runs/forge/grant_state.json` | still does not exist | `summary.json` `grant_state_json_exists` |

The control block is the tagged control, so it is not one of the grant's five.
`blocks_under_grant` reads 0 after it, which is the number the grant's "at most
5 blocks" is checked against. The grant's block allowance is untouched by this
run.

The child was the real solver, not a fixture:
`scripts/go_explore_solve.py` on `configs/castlevania.yaml` with the four
hardware flags the root's own sidecar names, 4 workers, seed 0. It wrote two
real progress rows before the injection (`elapsed_s` 60, `cells` 595, `steps`
42060; then `elapsed_s` 61, `cells` 602, `steps` 42604), so the trip followed
genuine progress rather than an instant pre-launch abort. Block bounds were
`max_secs` 180 (the control's own cap, taken as the smaller of the cycle
budget's 300 and `POSITIVE_CONTROL_MAX_SECS`) against the grant's 1200, and
`max_steps` 2000000.

## The six positive-control fields

Read from `positive_control/block_receipt.json`, and carried unchanged into
`cycle_receipt.json` at `positive_control_block.positive_control`:

```
injected            true
injected_done       true
injected_sha        3b180d92a7800a27
root_sha_at_trip    3b180d92a7800a27
caught              true
banked_from_reset   0
```

`caught` is re-derived from the receipt alone, three separate times and never
read as a self-report: once by the cycle itself
(`loop.py::check_positive_control`, `derived_caught: true`, `stop_reason:
null`), and twice by the driver after the cycle returned, from the cycle
receipt's own row and from the block receipt's own fields
(`summary.json`: `caught_rederived_from_cycle_receipt_fields`,
`caught_rederived_from_block_receipt_fields`, `caught_agrees`, all true). The
inputs are `injected_done`, `abort_reason`, `injected_sha` and
`root_sha_at_trip`; `caught` itself is not one of them.

`abort_reason` is `root_state_mismatch`, `watchdog_trips` is 1, `banked` is
empty, and the block's `solutions/` was quarantined to
`positive_control/quarantine/solutions-2026-09-04T063039` (empty: this block
found none).

## The shared root state, before and after

```
$ shasum -a 256 runs/cv_chain_hw2/entrances/entrance_after_2.state   (before, 23:30:23 PDT)
00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11
$ shasum -a 256 runs/cv_chain_hw2/entrances/entrance_after_2.state   (after, 23:35:31 PDT)
00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11
```

Equal before and after, equal to the sha `CLAIMS.md:980` names for this grant,
21165 bytes either side. The block receipt's own `root_state_sha256_before` and
`root_state_sha256_after` are the same value (`summary.json`
`receipt_before_matches` / `receipt_after_matches`, both true).

The injection landed on this block's own sandbox copy, never the shared file:
`positive_control/sandbox/root_state.state`, 21196 bytes, sha256
`3b180d92a7800a27ba63055730384efb12aa5a0df5315233a3490e087e4eba92`. Checked by
hand after the run: the copy is the shared root's 21165 bytes with the runner's
31-byte marker appended and nothing else changed, the marker appears nowhere in
the shared root, and the copy's first 16 sha characters equal the receipt's
`injected_sha`. That full sha is byte-identical to the one the 2026-09-03
`run_block` control produced, which is what a deterministic injection on the
same root should give.

## The leverage ratio, and what the control does to it

Cycle-level reading, from `cycle_receipt.json`:

```
attended_hours                 0.0044   (15.84 s, the one attended row logged before launch)
run_lock_hours                 0.0176   (63.36 s, this cycle's only block)
ratio_machine_per_attended     4.0
ratio_ok                       false    (RATIO_FLOOR is 6.0)
```

**The control block is not excluded from the ratio.** The addendum of
2026-09-03 under `FORGE-GRANT-cv_hall-2026-09-01` excludes the control from two
counts and names both: `blocks_under_grant`, so the control does not spend one
of the grant's five, and `watchdog_trips_sum`, so a control that trips by
construction does not read as a wrongful reset under the grant (its own trip
goes to `positive_control_watchdog_trips`, and the unsplit total stays in
`watchdog_trips_sum_all_blocks`). The leverage ratio is not one of those two.
`src/forge/loop.py::leverage` states the decision in its own docstring: the
control block's minutes count as machine time under the lock like any other,
and hiding them would overstate the leverage. `write_cycle_receipt` computes
the receipt's `ratio_machine_per_attended` the same way, over every block row.

**Why a 63-second control block cannot by itself make `ratio_ok` false.** The
control only ever adds to the numerator. `run_lock_hours` is the sum over
blocks, so this block contributes its 0.0176 h to it; `attended_hours` is the
maximum over blocks of a value every block reads from the same shared
`runs/forge/attended.jsonl`, so a control block contributes nothing to the
denominator. Take this block out of the arithmetic and a control-only cycle has
`run_lock_hours` 0 against the same attended hours, and the ratio falls from 4.0
to 0.0. It does not rise. What makes `ratio_ok` false here is the denominator:
15.84 attended seconds against a floor that wants six machine hours per attended
hour. To clear 6:1 on 63.36 s of lock time this cycle would have had to log
under 10.56 s of attendance, so the same 63-second block against a shorter
attended interval would have read `ratio_ok` true.

**And `ratio_ok` false did not void this cycle.** Clause B (spec addendum,
2026-09-03) consults the ratio at exactly two points, immediately before a
`MECHANISM_VALIDATED` proposal would register and at the end of the proposal
loop, and a control-only cycle returns before both. The returned
`result["leverage"]["stop_reason"]` reads `leverage_ratio_below_floor` as a
reported field and nothing acted on it (`summary.json`
`leverage_consulted_for_verdict: false`); the cycle's `stop_reason` is
`stopped_after_positive_control`. Had this been an ordinary cycle that reached
either settle point at this leverage, Clause B would have read VOID under
`leverage_ratio_below_floor` and registered nothing, which is the same verdict
this cycle reached by a different route. Block level is unchanged: `run_block`
reports `ratio_ok` and never refuses on it, and this block's own
`ratio_machine_per_attended` 4.0 / `ratio_ok` false say so.

## The flag this run needed, and the test that pins it

`forge_cycle` had no mode that runs the control and stops. It was added as one
keyword argument, `stop_after_positive_control` (default False), read after
`check_positive_control` and never before it: it can end a cycle early, it can
never carry one past a control that did not catch. Spec addendum of 2026-09-03,
Clause C, in `docs/proposals/FORGE_SPEC_2026-09-01.md`.

Two tests, both revert-verified live before this run:

- `tests/test_forge_loop.py::test_cycle_can_stop_after_the_positive_control_with_no_block_under_grant`
  fails at `len(runner.calls) == 1`, reading 4, when the branch is deleted.
- `tests/test_forge_loop.py::test_stopping_after_the_control_cannot_carry_a_control_that_failed`
  fails at the stop-reason assertion, reading `stopped_after_positive_control`
  for a control that never caught, when the branch is moved above
  `check_positive_control`'s refusal.

Gate: the nine forge test files read 131 passed at HEAD `b399f70` before the
change and 133 passed after, which is the baseline plus the two tests above.

## Files here, and two things this receipt does not have

`SHA256SUMS` has 18 lines and covers both copies of every receipt file (this
directory and `runs/forge/cv_hall/cycle_control_only_20260903T233023/`), the
shared root state, and the block's sandbox copy. `shasum -c SHA256SUMS` from
the repo root reads 18 of 18 OK on the machine that produced it; the two twin
copies of each file carry identical digests.

Sixteen of those 18 paths are tracked in the commit that lands this directory,
plus `SHA256SUMS` itself, asserted one path at a time with `git ls-files
--error-unmatch` before the commit. Two are deliberately not tracked, and both
are named here rather than left to be discovered from a failing check:

- `runs/forge/.../positive_control/sandbox/root_state.state`, the corrupted
  copy. It is the grant root with the runner's 31-byte marker appended, its sha
  is recorded above, and a repo that carried it would be carrying a state file
  the runner is meant to have poisoned.
- `runs/cv_chain_hw2/entrances/entrance_after_2.state`, the grant's own root.
  No `.state` file anywhere under `runs/` is tracked in this repository
  (`git ls-files 'runs/**/*.state'` returns 0 lines), and the grant pins this
  file by sha rather than by tracking it. The line is in `SHA256SUMS` because
  the sha is the thing being asserted.

Everything else under `runs/` here needed `git add -f`: `.gitignore:93` ignores
`runs/` outright and `.gitignore:7` ignores `*.jsonl` globally, which is what
silently dropped two files from the first staging of the 2026-09-03 receipt
set.

`attended.jsonl` here is a copy of `runs/forge/attended.jsonl`, which is a
repo-level log and not cycle-scoped: `_default_block_plan` hardcodes that path,
so every cycle's blocks read the same file. Both rows in it at the time of this
copy belong to this run.

`positive_control/plan_rederived.json` is re-derived, not a file the cycle
wrote. `forge_cycle` builds its block plans in memory and persists none of them,
which is a gap worth naming: the 2026-09-03 `run_block` control had a
`plan.json` only because its driver wrote one. The re-derivation calls
`loop.py::_default_block_plan` with the arguments the driver passed, and it is
checkable against `block_receipt.json` (cycle id, grant anchor, root sha) and
`block.log` (the hardware-flags line and the `[seed]` line naming the sandbox
copy under this plan's `--out`).

`block.log` carries one em dash, in the `[stasis] armed` line. That is verbatim
solver stdout from `scripts/go_explore_solve.py:6134`, not authored prose, and
it is the same condition the grant-discharge skeptic recorded against the
2026-09-03 receipt.

`driver.py` is the script that ran this cycle, and `driver.log` is its full
stdout, including the cycle receipt and the summary as printed.

## What this run does not settle

It does not lift the live protocol. No granted block has run under this grant,
`runs/forge/grant_state.json` still does not exist, and the entry carries no
result. This run answers one question: whether the watchdog fires under a real
child inside `forge_cycle`, on this grant's own root state, and whether the
cycle's own accounting then reads the way the grant's addenda say it should.
