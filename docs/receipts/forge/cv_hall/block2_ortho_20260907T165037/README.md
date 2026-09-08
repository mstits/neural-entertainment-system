# Block 2 of at most 5, cv_hall grant, 2026-09-07

The second block to run under `FORGE-GRANT-cv_hall-2026-09-01` and count
against its five. The cycle's own positive control ran first, through
`src/forge/loop.py::forge_cycle`, and caught the runner's injection; the
granted block then ran the real solver for its full budget against the
grant's own root state, banked nothing, tripped no watchdog, and left the
shared root byte-identical. The cycle read VOID, and the reason changed
kind since block 1: the leverage ratio was not measured at all, because no
review declaration covers either block.

Cycle `block2_ortho_20260907T165037`, wall `cv_hall`, arm `ortho` at
registry index 0, at HEAD
`629ac40d79cb50140a2b870489f6e19508847823`. Started
2026-09-07T23:50:37Z, ended 2026-09-08T00:08:22Z; the run's own wall clock
was 1063.78 s, inside the 1200 s bound. Grant anchor
`CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01`.

## Load average, before, at launch, and after

```
$ uptime                                   (2026-09-07T16:50:37 PDT, before the driver started)
16:50  up 20 days, 23:16, 2 users, load averages: 3.50 3.58 3.91
$ uptime                                   (2026-09-07T17:08:22 PDT, after the run returned)
17:08  up 20 days, 23:33, 2 users, load averages: 6.56 6.75 5.92
```

`os.getloadavg()` read from the driver itself, on 16 CPUs
(`summary.json`): 3.50 / 3.58 / 3.91 at 16:50:37 before the control,
8.57 / 5.08 / 4.45 at 16:51:41 as the granted block launched, 6.56 / 6.75
/ 5.92 at 17:08:22 as it ended.

A separate `pgrep -f go_explore_solve` before anything started returned
exit 1 and no rows, so no earlier solver was holding the box.

## What ran, and in what order

| field | value | where |
|---|---|---|
| `blocks` | `["positive_control", "pilot_0"]` | `cycle_receipt.json` |
| `blocks_under_grant` | 1 | `cycle_receipt.json` |
| `blocks_under_grant_tags` | `["pilot_0"]` | `cycle_receipt.json` |
| `cycle_verdict` | `VOID` | `cycle_receipt.json` |
| `stop_reason` | `leverage_ratio_unmeasured` | `cycle_receipt.json` |
| `ratio_reason` | `no covering declaration` | `cycle_receipt.json` |
| `unreviewed_blocks` | `["positive_control", "pilot_0"]` | `cycle_receipt.json` |
| `registration` | `null` | `cycle_receipt.json` |
| `banked` | `[]` | `cycle_receipt.json` |
| `watchdog_trips_sum` (granted blocks) | 0 | `cycle_receipt.json` |
| `positive_control_watchdog_trips` | 1 | `cycle_receipt.json` |
| `watchdog_trips_sum_all_blocks` | 1 | `cycle_receipt.json` |
| `fabricated_clears_unretracted` | 0 | `cycle_receipt.json` |
| `runs/forge/grant_state.json` | still does not exist | `summary.json` `grant_state_json_exists` |

`blocks_under_grant` reads 1. Block 1 spent one, this run spends the
second, and three remain. The driver checked that count before launching
rather than assuming it: it summed `blocks_under_grant` over every
`cycle_receipt.json` already under `runs/forge/cv_hall/` and refused
unless the total read exactly 1.

## The entry points, and why there are two

Unchanged from block 1, and stated again because it is the reason this
cycle cannot read a stage-2 verdict. The control block was launched by
`src/forge/loop.py::forge_cycle` with
`stop_after_positive_control=True`. The granted block was launched by
`src/forge/block.py::run_block` from a plan
`src/forge/loop.py::_default_block_plan` built, saved verbatim as
`pilot_0_plan.json`.

`forge_cycle` has no mode that runs exactly one block under a grant. Its
smallest full cycle is a null block, a matched control and one pilot,
which is three of the grant's five. This run was asked for one block, so
the driver spends one and takes the consequence: with no matched control
block, stage 2 of the gate has nothing to compare against and no stage-2
verdict is credited.

The cycle receipt was written by `src/forge/loop.py::write_cycle_receipt`
over both block rows, the same writer `forge_cycle` uses, and the
leverage reading was passed into it rather than recomputed there, so the
ratio printed beside the verdict is the one Clause B read to settle it.
`cycle_receipt_after_control.json` is the receipt `forge_cycle` itself
wrote when it stopped after the control, kept beside the final one rather
than overwritten.

## Bounds, and why the block is 1000 s and not 1200 s

`max_secs` 1000 against the grant's ceiling of 1200, `max_steps` 2000000
which is the grant's own figure. The dispatch's wall bound is 1200 s for
the whole run and the control has its own cap,
`loop.py::POSITIVE_CONTROL_MAX_SECS` 180.0, so the worst case the run can
reach is 180 + `max_secs`. The driver asserts that sum against 1200
before anything launches, which 1000 satisfies and 1100 would not. 1000
is also block 1's figure, which keeps the two blocks comparable: the same
budget produces the same designed `--ortho-pin-secs` of 500.0, so the
difference between the two blocks is the search and not the setting.

The block ended on the clock, not the step cap: 701,056 steps against
2,000,000, `stop` `budget`.

## The positive control

Block `positive_control`, 23:50:38Z to 23:51:41Z, 63 s of wall clock,
`max_secs` 180. Two real progress rows before the injection (`elapsed_s`
60, `cells` 593, `steps` 41,796; then `elapsed_s` 61, `cells` 599,
`steps` 42,340), so the trip followed genuine progress.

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
self-report: once inside the cycle by `loop.py::check_positive_control`,
and once after it returned by the driver calling
`block.py::positive_control_caught` on the block receipt's own fields.
`summary.json` `control_caught_agrees` is true over all three readings.
`abort_reason` is `root_state_mismatch`, `watchdog_trips` 1, `banked`
empty, and the block's `solutions/` was quarantined to
`positive_control/quarantine/solutions-2026-09-07T235038` (empty: this
block found none).

The injected sha `3b180d92a7800a27ba63055730384efb12aa5a0df5315233a3490e087e4eba92`
is byte-identical to the one the 2026-09-03 `run_block` control, the
2026-09-03 `forge_cycle` control and the 2026-09-04 block 1 control all
produced, which is what a deterministic injection on the same root should
give.

## The granted block

Block `pilot_0`, 23:51:41Z to 00:08:22Z, `run_lock_hours` 0.2779
(1000.5 s), `stop` `budget`, `aborted` false, `abort_reason` null,
`watchdog_trips` 0, `banked` `[]`, no bank refusal, nothing quarantined,
`fabricated_clears_unretracted` 0.

Child: `scripts/go_explore_solve.py` on `configs/castlevania.yaml` with
the four hardware flags the root's own sidecar names
(`reset_alignment,mmio_read_timing,dmc_stall_timing,nmi_poll_timing`), 4
workers, seed 0, `--minutes 20` so the runner's own budget is what binds.
The arm's flag and knobs were appended by `_default_block_plan` from the
frozen proposal: `--ortho up --ortho-pin-secs 500.0 --ortho-bias 0.3
--ortho-band 1 --ortho-weight 4.0 --ortho-macro-p 0.0`, the same
invocation block 1 ran.

### The shared root state, before and after

```
$ shasum -a 256 runs/cv_chain_hw2/entrances/entrance_after_2.state
00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11   (before, 16:50:37 PDT)
00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11   (after,  17:08:22 PDT)
```

Equal before and after, equal to the sha `CLAIMS.md` names for this grant,
21165 bytes either side. Both block receipts carry the same value in
`root_state_sha256_before` and `root_state_sha256_after` (`summary.json`
`pilot_receipt_before_matches` / `pilot_receipt_after_matches`, both
true), and the injected marker appears nowhere in the shared file
(`shared_root_carries_marker` false).

The granted block read its own sandbox copy, not the shared file:
`pilot_0/sandbox/root_state.state`, 21165 bytes, sha256
`00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11`, equal
to the shared root because this block carried no injection. The control's
own copy is 21196 bytes and carries the marker, which is the point of it.

## Index-only selection

`registry.select_arm(bundle)` returned `{"index": 0, ...}` and the driver
asserts the returned value is an integer index before it goes anywhere
(`summary.json` `selection_is_index` true). It never returns a name.
`ARMS[0]` is `ortho`, `registry.is_auditable` reads `AUDITABLE`, and the
selector's own reason codes are recorded in `summary.json` under
`selection`: `class_match:KEY_BLIND:confirmed_by_receipt`,
`excluded:gate_opener:status=K0-HALTED`,
`picked:ortho:status=FORGE-PENDING-VALIDATION`,
`knob_from_bundle:--ortho-pin-secs=3541`, `redundant_with:ortho`. Every
one of those is byte-identical to block 1's, which is what a
deterministic selector reading an unchanged registry and an unchanged
wall manifest should give: block 1 registered nothing, so nothing the
selector reads moved.

The designer is `src/forge/proposal.py::design_proposals`, a
deterministic table lookup on the bundle's own `cell_rate_history` window
span, not a model call. The refuter is
`src/forge/proposal.py::refute_proposal`, four fixed checks (purity,
redundancy, vacuity, budget), also a table lookup and not a model call.
It rejected nothing and no repair round ran (`summary.json`
`refuter_rejected` false, `refuter_repair_rounds` 0).

The proposal was frozen before the pilot and verified after it: frozen
sha256
`4cb0c68293ee819187a78affb0cebd4b862a2a37f5ddb8fd62153eb72bcf9941`,
`proposal_frozen_verified_after_pilot` true. That digest is the same one
block 1 froze, from the same designer on the same inputs. The frozen text
is `proposal_0.md`.

## The wall did not move

Seventeen progress rows, `pilot_0/progress.jsonl`, against block 1's
seventeen. The three fields the dispatch asks about, taken as the maximum
over each block's own rows:

| field | block 1 | block 2 | delta |
|---|---|---|---|
| `max_gx_in_max_area` (best seen) | 767 | 767 | 0 |
| `solutions` | 0 | 0 | 0 |
| `cells` | 4742 | 5480 | +738 |
| `steps` | 698068 | 701056 | +2988 |

`max_gx_in_max_area` reached 767 and stopped there, exactly as block 1
did. 767 is the `prior_best` in `runs/forge/walls/cv_hall.json`, which
that manifest's own `missing` field calls the phantom pin; 751 is the
replay-verified true frontier. Reaching the pin is not passing it, so
`advanced` reads false in `summary.json`, the campaign verdict for this
wall is unchanged at STALLED, and the wall did not move. No solution was
found in either block, so the solutions column is a pair of zeroes rather
than a comparison.

The cells column is the only one that moved, and it moved by search
volume rather than by reach: 738 more cells for 2988 more steps, at the
same frontier. A wider skirt behind the same pin.

## The arm armed for 218 seconds instead of 38, and the metric barely moved

This is the one thing block 2 settles that block 1 could not, and it
points the wrong way for the arm.

| elapsed_s | block 1 pinned / selections / cols | block 2 pinned / selections / cols |
|---|---|---|
| 60 | 43 / 0 / 48 | 43 / 0 / 48 |
| 240 | 223 / 0 / 49 | 223 / 0 / 49 |
| 300 | 283 / 0 / 49 | 54 / 0 / 49 |
| 480 | 21 / 0 / 49 | 234 / 0 / 50 |
| 720 | 261 / 0 / 51 | 474 / 0 / 52 |
| 780 | 321 / 0 / 51 | 534 / 58 / 52 |
| 900 | 441 / 0 / 53 | 654 / 296 / 54 |
| 960 | 501 / 1 / 53 | 714 / 415 / 54 |
| 998 | 539 / 76 / 53 | 752 / 504 / 54 |

The arm arms only after the x frontier has been pinned for
`--ortho-pin-secs`, here 500.0. The two blocks differ in when the
frontier's own move to 767 reset that clock: block 1 moved at 480 s and
armed at 960 s, block 2 moved at 300 s and armed at 780 s. Block 1 held
the arm armed for the last 38 s of a 1000 s block and logged 76
selections; block 2 held it armed for the last 218 s and logged 504.

Stage 1 reads ARMED on the counter either way (`n_obs` 504,
`summary.json` `stage1_reading`). What is new is the pre-registered
stage-2 metric under 5.7 times the arming: `ortho_cols_improved` read 53
at the end of block 1 and 54 at the end of block 2. It read 48 at 60 s in
both blocks, before a single ortho selection, so almost the whole value
of that metric is accumulated by the ordinary search and not by the arm.
Across the 218 s block 2 held the arm armed, the metric moved from 52 to
54.

That is a reading and not a verdict. Stage 2 compares the pilot's metric
against a matched control block run at the same seed and budget with the
arm off, no matched control block ran in this cycle, and the driver does
not call `forge_gate` at all, so no stage-2 verdict is credited. The
arm's registered stage-2 gate is 8 against a matched control. What these
two blocks show is that the counter's activity and the metric's movement
are close to unrelated over the range the grant has sampled so far, which
is what a matched control would have to be run to settle.

## The leverage reading is UNREVIEWED, and the cycle is VOID

Cycle-level, from `cycle_receipt.json`:

```
attended_hours                 null
attended_sources               positive_control: unreviewed, pilot_0: unreviewed
run_lock_hours                 0.2955   (the control's 0.0176 plus the block's 0.2779)
ratio_machine_per_attended     null
ratio_ok                       false
ratio_reason                   no covering declaration
unreviewed_blocks              ["positive_control", "pilot_0"]
```

This run wrote no attended declaration, on purpose. Clause E (CLAIMS.md
addendum of 2026-09-07) makes an attended row a person's claim over a
batch of blocks, declared once after the sitting that reviewed them, and
this grant's batch is declared after block 5. `summary.json`
`attended_declaration_written_by_this_run` is false and
`attended_log_rows_before` and `attended_log_rows_after` both read 4, the
four superseded rows already in `runs/forge/attended.jsonl`, which
`_attended_rows` reads as zero declared minutes. Nothing was written on a
person's behalf.

So the honest state of the denominator is unknown, not zero, and that is
what the receipt says: `attended_hours` null, `attended_source`
`unreviewed`, `ratio_reason` `no covering declaration`. The two readings
are separable and both are recorded. The block's machine time is measured
and reported: 0.2955 hours under the lock. Its review cost is not yet
declared.

The cycle verdict is still VOID, and this receipt does not soften it.
`loop.py::leverage` returns `stop_reason` `leverage_ratio_unmeasured` for
an unreviewed block, Clause B reads that as VOID, and the driver applies
the shipped reading rather than substituting a friendlier one:
`summary.json` `leverage_consulted_for_verdict` is true. The change from
block 1 is in kind, not in size. Block 1 read VOID under
`leverage_ratio_below_floor` on a ratio of 1.1371 that divided machine
hours by machine hours; block 2 reads VOID under
`leverage_ratio_unmeasured` because nobody has yet said what the review
cost. A declaration covering this cycle's two block ids turns the second
into a number. Nothing else in this cycle changes when it does: no
registration was pending on it, and stage 2 has no verdict either way.

## A declaration cannot cover block 1, and it is not a matter of writing one

Worth stating here because the plan is to declare the batch after block
5, and one quarter of that batch is out of reach.

`append_attended` refuses a `covers` list naming any block id that
`runs/forge/blocks.jsonl` has never held. That index is written by
`run_block`, and it did not exist when block 1 ran: block 2's control was
the first block ever to write a row into it. The file now holds exactly
two rows, both of this cycle.

```
$ python -   (probe script against the real index, writing to a temp log)
block index holds: ['block2_ortho_20260907T165037-pilot_0',
                    'block2_ortho_20260907T165037-positive_control']
block1 ids:        REFUSED AttendedSourceError: attended declaration names
                   block id(s) the block index has never heard of:
                   'block1_ortho_20260904T002211-positive_control',
                   'block1_ortho_20260904T002211-pilot_0'.
block1+block2 ids: REFUSED AttendedSourceError: ...same two ids...
block2 ids:        ACCEPTED
```

The probe wrote to a temporary attended log and read the repository's real
block index; `runs/forge/attended.jsonl` is unchanged at its four rows.

The consequence is that the sentence in the CLAIMS.md addendum of
2026-09-07, "Block 1 becomes a number again only when a person declares
the minutes of a review covering those two block ids", cannot be acted on
as written. The declaration path refuses those ids, and it refuses them
for a reason that is right in general: prorating a person's minutes
across a block the index never saw would hand a share of the review to
nothing. Block 1's machine hours are real and recorded in its own
receipt, but they are not in the index the proration reads, so a
declaration cannot reach them.

Blocks 2 through 5 are reachable, because each writes its own index row
as it finishes. The batch declaration after block 5 can cover four blocks
of granted work plus their four controls, and it cannot cover block 1.
This receipt records that; it does not change any code to fix it.

## The FORGE ledger entry

`CLAIMS_ENTRY.md`, rendered by `src/forge/ledger.py::render_entry` with
status `FORGE-VOID`. `render_entry` runs `check_vocabulary` over its own
output and refuses text that fails it; the driver ran the check again on
the returned text and recorded the result:

```
summary.json  "ledger_entry_vocabulary_violations": []
```

Zero banned-verb hits, zero digit-bearing rate or episode or protocol
phrases, zero interpretive metadiscourse, zero whole-line bold, zero
caps-label lines, zero aphorism kickers. The entry states that the gate
was not met and why, and it registers nothing. It is not landed into
CLAIMS.md's FORGE entries section: spec Section 2e keeps landing a
rendered entry as a separate commit under the owner's name, and a VOID
cycle has nothing to land. What this commit adds to CLAIMS.md is a dated
addendum under the grant entry, recording that block 2 has run, in the
shape the earlier addenda use.

## Files here, and what is not tracked

`SHA256SUMS` covers both copies of every receipt file (this directory and
`runs/forge/cv_hall/block2_ortho_20260907T165037/`), the shared root
state and the control's own sandbox copy. `shasum -c SHA256SUMS` from the
repo root reads all lines OK on the machine that produced it, and the
twin pairs carry identical digests.

Everything under `runs/` needed `git add -f`: `.gitignore:93` ignores
`runs/` outright and `.gitignore:7` ignores `*.jsonl` globally.

Two files in `SHA256SUMS` are deliberately NOT tracked, and both are
`.state` files. Every other path in the file was asserted present in the
index with `git ls-files --error-unmatch` before the commit, and these
two were asserted ABSENT from it by the same command, so no path in the
file went unasserted:

- `runs/cv_chain_hw2/entrances/entrance_after_2.state`, the grant's own
  root. No `.state` file anywhere under `runs/` is tracked in this
  repository; the grant pins this file by sha rather than by tracking it,
  and the sha is the thing `SHA256SUMS` asserts.
- `runs/forge/cv_hall/block2_ortho_20260907T165037/positive_control/sandbox/root_state.state`,
  the corrupted copy: the grant root with the runner's 31-byte marker
  appended, 21196 bytes. A repository that carried the file would be
  carrying a state file the runner is meant to have poisoned.

What the two blocks also wrote and this commit does not carry:

- The two search archives, `pilot_0/archive.pkl` (116,411,725 bytes) and
  `positive_control/archive.pkl` (12,723,172 bytes), and the two
  `traces.pkl` beside them (4,334,330 and 299,432 bytes). Working state
  of a block that banked nothing, too large to carry and reproducible
  only by re-running the block.
- `pilot_0/{roots.json,stasis.json,archive.stats.json,.block_start}` and
  the same four under `positive_control/`, runner and solver bookkeeping
  whose content the block receipt and `block.log` already state.
- `pilot_0/sandbox/root_state.state`, the granted block's own
  uncorrupted copy, byte-identical to the shared root at 21165 bytes.
- `pilot_0/solutions/` and
  `positive_control/quarantine/solutions-2026-09-07T235038/`, both empty
  directories, which git does not track at all.

`positive_control/plan_rederived.json` is re-derived, not a file the cycle
wrote: `forge_cycle` builds its block plans in memory and persists none of
them. `rederive_pc_plan.py` is the script that re-derived it, calling
`loop.py::_default_block_plan` with the arguments `forge_cycle` passes its
own control block, and the result is checkable against
`positive_control/block_receipt.json` and `positive_control/block.log`.
The granted block's plan needed no re-derivation; `pilot_0_plan.json` is
the dict `run_block` was handed.

Three files carry one em dash each, and all three are program output
rather than authored prose. `positive_control/block.log` and
`pilot_0/block.log` carry it in the `[stasis] armed` line, verbatim
solver stdout from `scripts/go_explore_solve.py`. `proposal_0.md` carries
it in its own title line, written by
`src/forge/proposal.py::render_proposal_markdown`. This is the same
condition the grant-discharge skeptic recorded against the 2026-09-03 and
2026-09-04 receipts.

`driver.py` is the script that ran this cycle and `driver.log` is its
full stdout, including the cycle receipt, the summary and the rendered
ledger entry as printed. `attended.jsonl` and `blocks.jsonl` are copies
of `runs/forge/attended.jsonl` and `runs/forge/blocks.jsonl` taken after
the run: four superseded rows in the first, unchanged by this run, and
the two rows this run's own blocks wrote in the second.

## What this run does not settle

It does not validate a mechanism. Stage 2 was never read, because a
single granted block leaves no matched control to read it against, and
the cycle read VOID on an unmeasured leverage ratio before any
registration could have happened.

It does not move the wall. `max_gx_in_max_area` reached the manifest's
phantom pin of 767 from the replay-verified 751 and stopped there, the
same reading block 1 produced, in a block that ran the same 1000 s.

It does not measure the arm against a control. What it adds to block 1 is
one comparison the grant did not have: the arm armed for 218 s rather
than 38, and the pre-registered metric moved by 1 over the whole block
and by 2 over the armed span. A matched control block at the same seed
and budget with the arm off is what would turn that into a stage-2
verdict, and it costs a second granted block to run.

It does not declare a review. The batch is declared after block 5, and
this receipt states plainly that block 1 is out of that batch's reach.
