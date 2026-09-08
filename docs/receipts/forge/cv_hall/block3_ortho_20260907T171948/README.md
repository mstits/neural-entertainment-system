# Block 3 of at most 5, cv_hall grant, 2026-09-07

The third block to run under `FORGE-GRANT-cv_hall-2026-09-01` and count
against its five. The cycle's own positive control ran first, through
`src/forge/loop.py::forge_cycle`, and caught the runner's injection; the
granted block then ran the real solver for its full budget against the
grant's own root state, banked nothing, tripped no watchdog, and left the
shared root byte-identical. The cycle read VOID under
`leverage_ratio_unmeasured`, the same reason and the same kind as block 2:
no review declaration covers either block, so the leverage ratio was not
measured at all.

Cycle `block3_ortho_20260907T171948`, wall `cv_hall`, arm `ortho` at
registry index 0, at HEAD
`fd24b4170a27c06e8af4964d9a4025eb3f961763`. Started 2026-09-08T00:19:48Z,
ended 2026-09-08T00:37:32Z; the run's own wall clock was 1063.35 s, inside
the 1200 s bound. Grant anchor
`CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01`.

The code this block ran is byte-identical to the code block 2 ran:
`git diff --stat 629ac40 fd24b41 -- src/ scripts/ configs/` prints
nothing, and `fd24b41` is block 2's own receipt commit. Block 3 is
therefore a third sample of one configuration and not a new one, which is
what makes the comparison below readable.

## Load average, before, at launch, and after

```
$ uptime                                   (2026-09-07T17:19:42 PDT, before the driver started)
17:19  up 20 days, 23:45, 2 users, load averages: 2.64 3.16 4.19
$ uptime                                   (2026-09-07T17:39:12 PDT, after the run returned)
17:39  up 21 days, 4 mins, 2 users, load averages: 3.17 5.40 5.51
```

`os.getloadavg()` read from the driver itself, on 16 CPUs
(`summary.json`): 2.59 / 3.14 / 4.18 at 17:19:48 before the control,
5.14 / 3.81 / 4.35 at 17:20:52 as the granted block launched, 6.88 / 6.53
/ 5.88 at 17:37:32 as it ended.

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

`blocks_under_grant` reads 1. Blocks 1 and 2 spent two, this run spends
the third, and two remain. The driver checked that count before launching
rather than assuming it: it summed `blocks_under_grant` over every
`cycle_receipt.json` already under `runs/forge/cv_hall/` and refused
unless the total read exactly 2, then asserted that spending one more
stays inside the five.

## The entry points, and why there are two

Unchanged from blocks 1 and 2, and stated again because it is the reason
this cycle cannot read a stage-2 verdict. The control block was launched
by `src/forge/loop.py::forge_cycle` with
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

## Bounds

`max_secs` 1000 against the grant's ceiling of 1200, `max_steps` 2000000
which is the grant's own figure. The dispatch's wall bound is 1200 s for
the whole run and the control has its own cap,
`loop.py::POSITIVE_CONTROL_MAX_SECS` 180.0, so the worst case the run can
reach is 180 plus `max_secs`. The driver asserts that sum against 1200
before anything launches, which 1000 satisfies and 1100 would not. 1000
is also blocks 1 and 2's figure, which keeps the three blocks comparable:
the same budget produces the same designed `--ortho-pin-secs` of 500.0.

The block ended on the clock, not the step cap: 718,032 steps against
2,000,000, `stop` `budget`.

## The positive control

Block `positive_control`, 00:19:48Z to 00:20:52Z, 63 s of wall clock,
`max_secs` 180. Two real progress rows before the injection (`elapsed_s`
60, `cells` 593, `steps` 41,844; then `elapsed_s` 61, `cells` 599,
`steps` 42,372), so the trip followed genuine progress.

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
`positive_control/quarantine/solutions-2026-09-08T001948` (empty: this
block found none).

The injected sha
`3b180d92a7800a27ba63055730384efb12aa5a0df5315233a3490e087e4eba92` is
byte-identical to the one every earlier control on this root produced
(2026-09-03 twice, block 1, block 2), which is what a deterministic
injection on the same root should give.

## The granted block

Block `pilot_0`, 00:20:52Z to 00:37:32Z, `run_lock_hours` 0.2778
(1000.2 s), `stop` `budget`, `aborted` false, `abort_reason` null,
`watchdog_trips` 0, `banked` `[]`, no bank refusal, nothing quarantined,
`fabricated_clears_unretracted` 0.

Child: `scripts/go_explore_solve.py` on `configs/castlevania.yaml` with
the four hardware flags the root's own sidecar names
(`reset_alignment,mmio_read_timing,dmc_stall_timing,nmi_poll_timing`), 4
workers, seed 0, `--minutes 20` so the runner's own budget is what binds.
The arm's flag and knobs were appended by `_default_block_plan` from the
frozen proposal: `--ortho up --ortho-pin-secs 500.0 --ortho-bias 0.3
--ortho-band 1 --ortho-weight 4.0 --ortho-macro-p 0.0`, the same
invocation blocks 1 and 2 ran.

### The shared root state, before and after

```
$ shasum -a 256 runs/cv_chain_hw2/entrances/entrance_after_2.state
00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11   (before, 17:19:48 PDT)
00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11   (after,  17:37:32 PDT)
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
one of those is byte-identical to blocks 1 and 2's, which is what a
deterministic selector reading an unchanged registry and an unchanged
wall manifest should give: neither earlier block registered anything, so
nothing the selector reads moved.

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
blocks 1 and 2 froze, from the same designer on the same inputs. The
frozen text is `proposal_0.md`.

## The wall did not move

Seventeen progress rows, `pilot_0/progress.jsonl`, matching each earlier
block's seventeen. The three fields the dispatch asks about, taken as the
maximum over each block's own rows:

| field | block 1 | block 2 | block 3 | delta vs block 1 |
|---|---|---|---|---|
| `max_gx_in_max_area` (best seen) | 767 | 767 | 767 | 0 |
| `solutions` | 0 | 0 | 0 | 0 |
| `cells` | 4742 | 5480 | 4640 | -102 |
| `steps` | 698068 | 701056 | 718032 | +19964 |

`max_gx_in_max_area` reached 767 and stopped there, exactly as both
earlier blocks did, and `best_seen_identical_across_three_blocks` in
`summary.json` is true. 767 is the `prior_best` in
`runs/forge/walls/cv_hall.json`, which that manifest's own `missing`
field calls the phantom pin; 751 is the replay-verified true frontier.
Reaching the pin is not passing it, so `advanced` reads false in
`summary.json`, the campaign verdict for this wall is unchanged at
STALLED, and the wall did not move. No solution was found in any of the
three blocks, so the solutions column is three zeroes rather than a
comparison.

### The cells column was noise, and this block says so

Block 2's receipt reads: "The cells column is the only one that moved,
and it moved by search volume rather than by reach: 738 more cells for
2988 more steps." That reading does not survive a third sample. Block 3
took the most steps of the three (718,032) and finished with the fewest
cells (4,640), 840 below block 2 and 102 below block 1. Cells at a fixed
budget and fixed knobs spans 4,640 to 5,480 across three blocks, a range
of 840 or about 17 percent of the middle value, with no monotone relation
to steps.

Block 2's receipt is not edited; it is immutable and this paragraph is
the correction. What block 2 recorded was true of its own two-sample
comparison. Read against three samples, the cells delta between any two
blocks of this grant is within run-to-run spread and carries no signal
about the arm.

## The arm was armed longest here, and the metric ended where block 1 left it

This is what block 3 adds, and it points the same way block 2 pointed,
harder.

The arm arms only after the x frontier has been pinned for
`--ortho-pin-secs`, here 500.0, and it disarms when the frontier moves and
resets that clock. `pinned_secs` and `ortho_selections` are both in every
progress row, so the armed window is read from the rows rather than
assumed.

| elapsed_s | block 1 pin/sel/cols/gx | block 2 pin/sel/cols/gx | block 3 pin/sel/cols/gx |
|---|---|---|---|
| 60 | 43 / 0 / 48 / 751 | 43 / 0 / 48 / 751 | 44 / 0 / 48 / 751 |
| 240 | 223 / 0 / 49 / 751 | 223 / 0 / 49 / 751 | 224 / 0 / 50 / 751 |
| 300 | 283 / 0 / 49 / 751 | 54 / 0 / 49 / 767 | 284 / 0 / 51 / 751 |
| 480 | 21 / 0 / 49 / 767 | 234 / 0 / 50 / 767 | 464 / 0 / 51 / 751 |
| 540 | 81 / 0 / 50 / 767 | 294 / 0 / 50 / 767 | 524 / 42 / 51 / 751 |
| 660 | 201 / 0 / 50 / 767 | 414 / 0 / 52 / 767 | 644 / 260 / 51 / 751 |
| 720 | 261 / 0 / 51 / 767 | 474 / 0 / 52 / 767 | 11 / 363 / 52 / 767 |
| 840 | 381 / 0 / 53 / 767 | 594 / 179 / 54 / 767 | 131 / 363 / 52 / 767 |
| 960 | 501 / 1 / 53 / 767 | 714 / 415 / 54 / 767 | 251 / 363 / 53 / 767 |
| 998 | 539 / 76 / 53 / 767 | 752 / 504 / 54 / 767 | 288 / 363 / 53 / 767 |

Reading the armed window off `pinned_secs` crossing 500 and off the
frontier's own move:

| | block 1 | block 2 | block 3 |
|---|---|---|---|
| frontier reached 767 at | ~459 s | ~246 s | ~709 s |
| arm armed at | ~959 s | ~746 s | ~516 s |
| arm disarmed at | end of block | end of block | ~709 s |
| armed window | ~39 s | ~252 s | ~193 s |
| `ortho_selections` at end | 76 | 504 | 363 |
| `ortho_cols_improved` at end | 53 | 54 | 53 |

Block 3 is the only block of the three in which the arm armed, ran, and
then disarmed inside the block: the frontier's move to 767 at about 709 s
reset the pin clock, `pinned_secs` restarted at 11, and
`ortho_selections` froze at 363 for the final 288 seconds.

Three readings follow, and none of them favors the arm.

The metric ends where block 1 ended. `ortho_cols_improved` reads 53 at
the end of block 3 and 53 at the end of block 1, and block 1 logged 76
selections over 39 armed seconds against block 3's 363 over 193. Nearly
five times the selections and five times the armed time produced the same
final number.

The metric moves with the arm off. In block 3 it read 52 at 720 s, just
after the arm disarmed, and 53 at 998 s, so it gained a column over the
final 288 seconds while `ortho_selections` sat frozen at 363. It also
reads 48 at 60 s in all three blocks and 49 to 51 by 300 s, before a
single selection fires in any of them. Most of what this metric
accumulates is accumulated by the ordinary search.

The frontier's move is not the arm's. Block 3's move to 767 happened
while the arm was armed, which is the first time that has coincided, and
it is not evidence: blocks 1 and 2 both reached the same 767 with
`ortho_selections` sitting at exactly 0, block 1 at about 459 s and block
2 at about 246 s. The search reaches the phantom pin with or without the
arm, and block 3 reached it last of the three.

One caveat on a field in `summary.json`, stated here rather than left to
be found. `wall.arming.block3.armed_span_s` reads 458. That field is
computed as the span from the first row with a nonzero cumulative
`ortho_selections` to the last row, and `ortho_selections` is cumulative
and never decreases, so for block 3 it spans past the disarm at about 709
s and overstates the armed window. The armed window read off `pinned_secs`
is about 193 s, and that is the figure the table above uses and the one
to cite. The same field reads correctly for blocks 1 and 2, whose arms
stayed armed to the end of the block (their `pinned_secs_final` are 539
and 752, both above the 500 threshold; block 3's is 288, below it). The
driver that ran is committed unedited, so the field stays as it was
computed and this paragraph is its correction.

All of this is a reading and not a verdict. Stage 2 compares the pilot's
metric against a matched control block run at the same seed and budget
with the arm off, no matched control block ran in this cycle, and the
driver does not call `forge_gate` at all, so no stage-2 verdict is
credited. The arm's registered stage-2 gate is 8 against a matched
control. Across three granted blocks the arm has logged 943 selections
and the pre-registered metric has ended at 53, 54 and 53.

## The leverage reading is UNREVIEWED, and the cycle is VOID

Cycle-level, from `cycle_receipt.json`:

```
attended_hours                 null
attended_sources               positive_control: unreviewed, pilot_0: unreviewed
run_lock_hours                 0.2953   (the control's 0.0175 plus the block's 0.2778)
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
what the receipt says. The block's machine time is measured and reported:
0.2953 hours under the lock. Its review cost is not yet declared.

`loop.py::leverage` returns `stop_reason` `leverage_ratio_unmeasured` for
an unreviewed block, Clause B reads that as VOID, and the driver applies
the shipped reading rather than substituting a friendlier one:
`summary.json` `leverage_consulted_for_verdict` is true.

`runs/forge/blocks.jsonl` grew from 2 rows to 4, this cycle's two ids
added to block 2's two, each carrying `grant_entry`
`CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01`. The batch declared after
block 5 can reach all of them. It still cannot reach block 1's two ids,
for the reason block 2's receipt records: `append_attended` refuses a
`covers` list naming a block id the index has never held, and the index
did not exist when block 1 ran. That is unchanged by this cycle and no
probe was re-run for it.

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
addendum under the grant entry, recording that block 3 has run, in the
shape the earlier addenda use.

## Files here, and what is not tracked

`SHA256SUMS` covers both copies of every receipt file (this directory and
`runs/forge/cv_hall/block3_ortho_20260907T171948/`), the shared root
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
- `runs/forge/cv_hall/block3_ortho_20260907T171948/positive_control/sandbox/root_state.state`,
  the corrupted copy: the grant root with the runner's 31-byte marker
  appended, 21196 bytes. A repository that carried the file would be
  carrying a state file the runner is meant to have poisoned.

What the two blocks also wrote and this commit does not carry:

- The two search archives, `pilot_0/archive.pkl` and
  `positive_control/archive.pkl`, and the two `traces.pkl` beside them.
  Working state of a block that banked nothing, too large to carry and
  reproducible only by re-running the block.
- `pilot_0/{roots.json,stasis.json,archive.stats.json,.block_start}` and
  the same under `positive_control/`, runner and solver bookkeeping whose
  content the block receipt and `block.log` already state.
- `pilot_0/sandbox/root_state.state`, the granted block's own
  uncorrupted copy, byte-identical to the shared root at 21165 bytes.
- `pilot_0/solutions/` and
  `positive_control/quarantine/solutions-2026-09-08T001948`, both empty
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
condition the grant-discharge skeptic recorded against the 2026-09-03,
2026-09-04 and 2026-09-07 receipts.

`driver.py` is the script that ran this cycle and `driver.log` is its
full stdout, including the cycle receipt, the summary and the rendered
ledger entry as printed; its first line reads `BLOCK 3 OK`, the driver's
own final assertion over twelve conditions. `attended.jsonl` and
`blocks.jsonl` are copies of `runs/forge/attended.jsonl` and
`runs/forge/blocks.jsonl` taken after the run: four superseded rows in
the first, unchanged by this run, and four rows in the second, block 2's
two and this run's two.

`driver.py` differs from block 2's in four places and nowhere else: the
docstring, the granted-block count it refuses on (2 rather than 1, plus
an assertion that spending one more stays inside the five), the wall
comparison which now reads block 1 and block 2 both, and the per-block
arming extraction that produced the tables above.

## What this run does not settle

It does not validate a mechanism. Stage 2 was never read, because a
single granted block leaves no matched control to read it against, and
the cycle read VOID on an unmeasured leverage ratio before any
registration could have happened.

It does not move the wall. `max_gx_in_max_area` reached the manifest's
phantom pin of 767 from the replay-verified 751 and stopped there, the
same reading blocks 1 and 2 produced, in a block that ran the same 1000 s.

It does not measure the arm against a control. It adds a third point to
the arm-time-against-metric reading and that point argues against the
arm, but a matched control block at the same seed and budget with the arm
off is still the only thing that would turn any of it into a stage-2
verdict, and it costs a granted block to run. Two of the five remain.

It does not declare a review. The batch is declared after block 5. Block
1 stays out of that batch's reach and blocks 2 and 3 are now both in it.
