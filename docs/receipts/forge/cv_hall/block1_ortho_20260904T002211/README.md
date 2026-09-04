# Block 1 of at most 5, cv_hall grant, 2026-09-04

The first block to run under `FORGE-GRANT-cv_hall-2026-09-01` and count
against its five. The cycle's own positive control ran first, through
`src/forge/loop.py::forge_cycle`, and caught the runner's injection; the
granted block then ran the real solver for its full budget against the
grant's own root state, banked nothing, tripped no watchdog, and left the
shared root byte-identical. The cycle read VOID on the leverage ratio.

Cycle `block1_ortho_20260904T002211`, wall `cv_hall`, arm `ortho` at
registry index 0, at HEAD `396e35caba75d6e50bfe9e88ac51cfd8cf83d296`.
Started 2026-09-04T07:22:11Z, ended 07:39:55Z; the run's own wall clock was
1063.32 s, inside the 1200 s bound. Grant anchor
`CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01`.

## Load average, recorded before anything launched

```
$ uptime                                   (2026-09-04T00:22:02 PDT)
 0:22  up 17 days,  6:47, 2 users, load averages: 5.49 4.75 4.25
```

`os.getloadavg()` read from the driver itself, on 16 CPUs
(`summary.json`): 5.19 / 4.71 / 4.24 at 00:22:11 before the control, 7.15 /
5.32 / 4.50 at 00:23:15 as the granted block launched, 7.06 / 7.41 / 6.60 at
00:39:55 as it ended.

## What ran, and in what order

| field | value | where |
|---|---|---|
| `blocks` | `["positive_control", "pilot_0"]` | `cycle_receipt.json` |
| `blocks_under_grant` | 1 | `cycle_receipt.json` |
| `blocks_under_grant_tags` | `["pilot_0"]` | `cycle_receipt.json` |
| `cycle_verdict` | `VOID` | `cycle_receipt.json` |
| `stop_reason` | `leverage_ratio_below_floor` | `cycle_receipt.json` |
| `registration` | `null` | `cycle_receipt.json` |
| `banked` | `[]` | `cycle_receipt.json` |
| `watchdog_trips_sum` (granted blocks) | 0 | `cycle_receipt.json` |
| `positive_control_watchdog_trips` | 1 | `cycle_receipt.json` |
| `watchdog_trips_sum_all_blocks` | 1 | `cycle_receipt.json` |
| `fabricated_clears_unretracted` | 0 | `cycle_receipt.json` |
| `runs/forge/grant_state.json` | still does not exist | `summary.json` `grant_state_json_exists` |

`blocks_under_grant` reads 1. That is the number the grant's "at most 5
blocks" is checked against, and this run spends the first of them. Four
remain.

## The entry points, and why there are two

The control block was launched by `src/forge/loop.py::forge_cycle` with
`stop_after_positive_control=True`. The granted block was launched by
`src/forge/block.py::run_block` from a plan
`src/forge/loop.py::_default_block_plan` built, saved verbatim as
`pilot_0_plan.json`.

`forge_cycle` has no mode that runs exactly one block under a grant. Its
smallest full cycle is a null block, a matched control and one pilot, which
is three of the grant's five. This run was asked for one block, so the
driver spends one and takes the consequence named below: with no matched
control block, stage 2 of the gate has nothing to compare against and no
stage-2 verdict is credited.

The cycle receipt was written by `src/forge/loop.py::write_cycle_receipt`
over both block rows, the same writer `forge_cycle` uses, so
`blocks_under_grant`, the watchdog split and the leverage arithmetic are
computed by the shipped code rather than by the driver. Its `null_gate` and
`control_stop` read null because no null block and no matched control ran.
`cycle_receipt_after_control.json` is the receipt `forge_cycle` itself wrote
when it stopped after the control, kept beside the final one rather than
overwritten.

## The positive control

Block `positive_control`, 07:22:12Z to 07:23:15Z, 63 s of wall clock,
`max_secs` 180 (the control's own cap, the smaller of the cycle budget's
1000 and `POSITIVE_CONTROL_MAX_SECS`). Two real progress rows before the
injection (`elapsed_s` 60, `cells` 591, `steps` 41592; then `elapsed_s` 61,
`cells` 594, `steps` 41968), so the trip followed genuine progress.

The six fields, from `positive_control/block_receipt.json`:

```
injected            true
injected_done       true
injected_sha        3b180d92a7800a27
root_sha_at_trip    3b180d92a7800a27
caught              true
banked_from_reset   0
```

`caught` is re-derived from the receipt's own `injected_done`,
`abort_reason`, `injected_sha` and `root_sha_at_trip`, never read as a
self-report: once inside the cycle by `loop.py::check_positive_control`, and
once after it returned by the driver calling
`block.py::positive_control_caught` on the block receipt's own fields.
`summary.json` `control_caught_agrees` is true over all three readings.
`abort_reason` is `root_state_mismatch`, `watchdog_trips` 1, `banked` empty,
and the block's `solutions/` was quarantined to
`positive_control/quarantine/solutions-2026-09-04T072212` (empty: this block
found none).

The injected sha is byte-identical to the one the 2026-09-03 `run_block`
control and the 2026-09-03 `forge_cycle` control both produced, which is
what a deterministic injection on the same root should give.

## The granted block

Block `pilot_0`, 07:23:15Z to 07:39:55Z, `run_lock_hours` 0.2778 (1000.1 s),
`stop` `budget`, `aborted` false, `abort_reason` null, `watchdog_trips` 0,
`banked` `[]`, no bank refusal, nothing quarantined.

Bounds: `max_secs` 1000 against the grant's ceiling of 1200, `max_steps`
2000000 which is the grant's own figure. 1000 s rather than 1200 s because
this run's whole wall budget was 1200 s and the control takes 63 s of it;
1000 s satisfies both the grant's per-block ceiling and the run's own wall
bound. The block ended on the clock, not the step cap: 698,068 steps against
2,000,000.

Child: `scripts/go_explore_solve.py` on `configs/castlevania.yaml` with the
four hardware flags the root's own sidecar names
(`reset_alignment,mmio_read_timing,dmc_stall_timing,nmi_poll_timing`), 4
workers, seed 0, `--minutes 20` so the runner's own budget is what binds.
The arm's flag and knobs were appended by `_default_block_plan` from the
frozen proposal: `--ortho up --ortho-pin-secs 500.0 --ortho-bias 0.3
--ortho-band 1 --ortho-weight 4.0 --ortho-macro-p 0.0`.

### The shared root state, before and after

```
$ shasum -a 256 runs/cv_chain_hw2/entrances/entrance_after_2.state
00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11   (before, 00:22:11 PDT)
00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11   (after,  00:39:55 PDT)
```

Equal before and after, equal to the sha `CLAIMS.md:980` names for this
grant, 21165 bytes either side. Both block receipts carry the same value in
`root_state_sha256_before` and `root_state_sha256_after` (`summary.json`
`pilot_receipt_before_matches` / `pilot_receipt_after_matches`, both true),
and the injected marker appears nowhere in the shared file
(`shared_root_carries_marker` false).

The granted block read its own sandbox copy, not the shared file:
`pilot_0/sandbox/root_state.state`, sha256
`00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11`, equal to
the shared root because this block carried no injection.

## Index-only selection, and two lookup tables

`registry.select_arm(bundle)` returned `{"index": 0, ...}` and the driver
asserts the returned value is an integer index before it goes anywhere
(`summary.json` `selection_is_index` true). It never returns a name.
`ARMS[0]` is `ortho`, `registry.is_auditable` reads `AUDITABLE`, and the
selector's own reason codes are recorded in `summary.json` under
`selection`: `class_match:KEY_BLIND:confirmed_by_receipt`,
`excluded:gate_opener:status=K0-HALTED`,
`picked:ortho:status=FORGE-PENDING-VALIDATION`,
`knob_from_bundle:--ortho-pin-secs=3541`, `redundant_with:ortho`.

The designer is `src/forge/proposal.py::design_proposals`, a deterministic
table lookup on the bundle's own `cell_rate_history` window span, not a
model call. The refuter is `src/forge/proposal.py::refute_proposal`, four
fixed checks (purity, redundancy, vacuity, budget), also a table lookup and
not a model call. It rejected nothing and no repair round ran
(`summary.json` `refuter_rejected` false, `refuter_repair_rounds` 0).

The proposal was frozen before the pilot and verified after it: frozen
sha256
`4cb0c68293ee819187a78affb0cebd4b862a2a37f5ddb8fd62153eb72bcf9941`,
`proposal_frozen_verified_after_pilot` true. The frozen text is
`proposal_0.md`.

## What the block measured

Seventeen progress rows, `pilot_0/progress.jsonl`. The two readings that
matter:

| elapsed_s | steps | cells | max_gx_in_max_area | pinned_secs | ortho_selections |
|---|---|---|---|---|---|
| 60 | 42084 | 595 | 751 | 43 | 0 |
| 420 | 293924 | 2774 | 751 | 403 | 0 |
| 480 | 335772 | 3015 | 767 | 21 | 0 |
| 900 | 629152 | 4450 | 767 | 441 | 0 |
| 960 | 671460 | 4613 | 767 | 501 | 1 |
| 998 | 698068 | 4742 | 767 | 539 | 76 |

**The wall did not advance.** `max_gx_in_max_area` sat at 751, the
replay-verified true frontier the manifest names, for 420 s, moved to 767 at
480 s and stayed there. 767 is exactly the `prior_best` in
`runs/forge/walls/cv_hall.json`, which that manifest's own `missing` field
calls the phantom pin. Reaching it is not passing it, so `advanced` reads
false in `summary.json` and the campaign verdict for this wall is unchanged
at STALLED (`stall.py::campaign_verdict` read STALLED on the manifest before
the run, recorded in `summary.json` `wall_verdict`).

**The arm armed, and almost did not.** `ortho_selections` is the
pre-registered stage-1 activity counter. It read 0 through 900 s and 76 at
998 s. The mechanism is visible in the same table: the arm arms only after
the x frontier has been pinned for `--ortho-pin-secs`, here 500 s, and the
frontier's own move at 480 s reset `pinned_secs` from 403 to 21. The pin
clock crossed 500 at 960 s elapsed, so the arm was armed for the last 38
seconds of a 1000 second block. Stage 1 reads ARMED on the counter
(`n_obs` 76, `summary.json` `stage1_reading`), on 38 seconds of arming.

**Stage 2 has no verdict.** `forge_gate`'s stage 2 compares the pilot's
metric against a matched control block run at the same seed and budget with
the arm off. No matched control block ran in this cycle, so the driver does
not call `forge_gate` at all and no stage-2 verdict is credited. The
metric's own reading is recorded for the record and nothing else:
`ortho_cols_improved` 53 against the arm's registered gate of 8, from a
block whose arm was armed for 38 of 1000 seconds.

## The leverage ratio, and the VOID reading

Cycle-level, from `cycle_receipt.json`:

```
attended_hours                 0.2597   (935 s, the first three rows of runs/forge/attended.jsonl)
run_lock_hours                 0.2953   (1063.1 s, the control's 63.0 s plus the block's 1000.1 s)
ratio_machine_per_attended     1.1371
ratio_ok                       false    (RATIO_FLOOR is 6.0)
```

Clause B of the 2026-09-03 spec addendum decides this, and the driver
applies it the same way `forge_cycle` does: `loop.py::leverage` over the
block rows returns `stop_reason` `leverage_ratio_below_floor`, and that is
the cycle's `stop_reason`. `summary.json` `leverage_consulted_for_verdict`
is true. Nothing registered, nothing queued, nothing banked. The cycle
verdict is VOID.

The denominator is what decided it, and it was decided before the block
started. `attended_hours` is the sum over every row in
`runs/forge/attended.jsonl`, which is a repo-level log, not cycle-scoped:
`_default_block_plan` hardcodes that path, so every block of every cycle
reads the same file. It held 80 s from the 2026-09-03 control-only cycle
before this run and gained 855 s from this run's own setup row, an interval
that started when the dispatch was opened and ended as the control launched.
To clear 6:1 against 935 attended seconds a cycle needs 5610 s of machine
time under the lock, and this run's whole wall bound was 1200 s. The ratio
could not have read true, whatever the block found. That is a property of a
20 minute run attended end to end, not of this block's search.

Block level is unchanged and reported, never a refusal:
`pilot_0/block_receipt.json` carries `ratio_machine_per_attended` 1.0697 and
`ratio_ok` false, and `run_block` did not act on either.

## The FORGE ledger entry

`CLAIMS_ENTRY.md`, rendered by `src/forge/ledger.py::render_entry` with
status `FORGE-VOID`. `render_entry` runs `check_vocabulary` over its own
output and refuses text that fails it; the driver ran the check again on the
returned text and recorded the result:

```
summary.json  "ledger_entry_vocabulary_violations": []
```

Zero banned-verb hits, zero digit-bearing rate or episode or protocol
phrases, zero interpretive metadiscourse, zero whole-line bold, zero
caps-label lines, zero aphorism kickers. The entry states that the gate was
not met and why, and it registers nothing. It is not landed into CLAIMS.md's
FORGE entries section: spec Section 2e keeps landing a rendered entry as a
separate commit under the owner's name, and a VOID cycle has nothing to
land. What this commit does add to CLAIMS.md is a dated addendum under the
grant entry, recording that block 1 has run, in the shape the two 2026-09-03
addenda use.

## Files here, and what is not tracked

`SHA256SUMS` has 33 lines and covers both copies of every receipt file (this
directory and `runs/forge/cv_hall/block1_ortho_20260904T002211/`), the
shared root state and the control's own sandbox copy. `shasum -c
SHA256SUMS` from the repo root reads 33 of 33 OK on the machine that
produced it, and the 14 twin pairs carry identical digests.

Everything under `runs/` needed `git add -f`: `.gitignore:93` ignores
`runs/` outright and `.gitignore:7` ignores `*.jsonl` globally, which is
what silently dropped two files from the first staging of the 2026-09-03
receipt set.

Thirteen files under `runs/forge/cv_hall/block1_ortho_20260904T002211/` are
tracked, plus `runs/forge/attended.jsonl`: the fourteen twin pairs
`SHA256SUMS` names. What the two blocks also wrote and this commit does not
carry is named here rather than left to be discovered:

- The two search archives, `pilot_0/archive.pkl` (100,735,011 bytes) and
  `positive_control/archive.pkl` (12,616,958 bytes), and the two
  `traces.pkl` beside them (3,545,804 and 296,318 bytes). Working state of a
  block that banked nothing, too large to carry and reproducible only by
  re-running the block.
- `pilot_0/{roots.json,stasis.json,archive.stats.json,.block_start}` and the
  same four under `positive_control/`, runner and solver bookkeeping whose
  content the block receipt and `block.log` already state.
- `positive_control/sandbox/root_state.state`, the corrupted copy: the grant
  root with the runner's 31-byte marker appended, 21196 bytes. Its sha is in
  `SHA256SUMS`, and a repo that carried the file would be carrying a state
  file the runner is meant to have poisoned.
- `pilot_0/sandbox/root_state.state`, the granted block's own uncorrupted
  copy, byte-identical to the shared root at 21165 bytes.
- `runs/cv_chain_hw2/entrances/entrance_after_2.state`, the grant's own
  root. No `.state` file anywhere under `runs/` is tracked in this
  repository (`git ls-files 'runs/**/*.state'` returns 0 lines); the grant
  pins this file by sha rather than by tracking it, and the sha is the thing
  `SHA256SUMS` asserts.
- `pilot_0/solutions/` and
  `positive_control/quarantine/solutions-2026-09-04T072212/`, both empty
  directories, which git does not track at all.

`positive_control/plan_rederived.json` is re-derived, not a file the cycle
wrote: `forge_cycle` builds its block plans in memory and persists none of
them. The re-derivation calls `loop.py::_default_block_plan` with the
arguments the driver passed, and it is checkable against
`positive_control/block_receipt.json` and `positive_control/block.log`. The
granted block's plan needed no re-derivation; `pilot_0_plan.json` is the
dict `run_block` was handed.

Three files carry one em dash each, and all three are program output rather
than authored prose. `positive_control/block.log` and `pilot_0/block.log`
carry it in the `[stasis] armed` line, verbatim solver stdout from
`scripts/go_explore_solve.py`. `proposal_0.md` carries it in its own title
line, written by `src/forge/proposal.py::render_proposal_markdown`. This is
the same condition the grant-discharge skeptic recorded against the
2026-09-03 receipt.

`driver.py` is the script that ran this cycle and `driver.log` is its full
stdout, including the cycle receipt, the summary and the rendered ledger
entry as printed. `attended.jsonl` is a copy of `runs/forge/attended.jsonl`
taken after the run. It carries four rows, and the blocks read three of
them: 16 s and 64 s from the 2026-09-03 control-only cycle, then this run's
855 s setup row. The fourth, 1063 s for the run attended end to end, was
appended after both blocks had already read the log, so it is in the copied
file and not in the 0.2597 h the receipts report. `run_block` reads the
whole log at the end of each block, which is why the setup row has to be
written before launch to count at all.

## What this run does not settle

It does not validate a mechanism. Stage 2 was never read, because a single
granted block leaves no matched control to read it against, and the cycle
read VOID on the leverage ratio before any registration could have happened.

It does not move the wall. `max_gx_in_max_area` reached the manifest's
phantom pin of 767 from the replay-verified 751 and stopped there, in a
block that ran 1000 s against members that ran 3601 s and 5401 s for the
same zero advances.

It does not test the ortho arm at its designed setting for a useful length
of time. `--ortho-pin-secs 500.0`, which the designer derived from the
wall's own `cell_rate_history` span clamped to half the block budget, left
the arm armed for 38 of 1000 seconds once the frontier's own move reset the
pin clock. A block long enough to hold the arm armed, or a shorter pin
against the same block, is what a second block under this grant would be
for.
