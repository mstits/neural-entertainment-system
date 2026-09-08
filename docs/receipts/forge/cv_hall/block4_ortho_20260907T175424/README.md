# Block 4 of at most 5, cv_hall grant, 2026-09-07

The fourth block to run under `FORGE-GRANT-cv_hall-2026-09-01` and count
against its five. The cycle's own positive control ran first, through
`src/forge/loop.py::forge_cycle`, and caught the runner's injection; the
granted block then ran the real solver for its full budget against the
grant's own root state, banked nothing, tripped no watchdog, and left the
shared root byte-identical. The cycle read VOID under
`leverage_ratio_unmeasured`, the same reason and the same kind as blocks 2 and 3:
no review declaration covers these blocks, so the leverage ratio was not
measured at all. That is the honest reading of an undeclared batch, not a
defect in the run.

Cycle `block4_ortho_20260907T175424`, wall `cv_hall`, arm `ortho` at registry index
0, at HEAD `abcd9dba438de76d3df6b8a56be5ca7d50859687`. The run's own wall clock was
1063.59 s, inside the 1200 s bound.
Grant anchor `CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01`.

## What this block adds, in one paragraph

The wall did not move, for the fourth time. `max_gx_in_max_area` reached
767 and stopped, as in blocks 1, 2 and 3; `solutions` is
0 in all four blocks. Two things are new.
First, the armed-seconds figure that blocks 2 and 3 quoted only as prose is
now a receipt field, computed off the pin clock, and the arithmetic is
checked against those blocks' own published numbers before it is applied
here. Second, this receipt states plainly what the earlier three did not:
block 1 ran different solver code, so the four blocks are not four samples
of one configuration. Blocks 2, 3 and 4 are.

## Load average, before, at launch, and after

`os.getloadavg()` read from the driver itself, on 16
CPUs (`summary.json`):

| when | 1m / 5m / 15m | local | UTC |
|---|---|---|---|
| before the control | 3.38 / 3.13 / 3.81 | 2026-09-07T17:54:24 | 2026-09-08T00:54:24Z |
| as the granted block launched | 4.84 / 3.61 / 3.95 | 2026-09-07T17:55:28 | 2026-09-08T00:55:28Z |
| as it ended | 5.52 / 4.96 / 4.6 | 2026-09-07T18:12:08 | 2026-09-08T01:12:08Z |

A separate `pgrep -f go_explore_solve` before anything started returned exit
1 and no rows, so no earlier solver was holding the box. `uptime` read
`load averages: 3.48 3.13 3.83` at 17:54:13 PDT before the driver started
and `4.81 4.17 4.11` at 17:58 with the granted block running.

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
| `registration` | `None` | `cycle_receipt.json` |
| `banked` | `[]` | `cycle_receipt.json` |
| `watchdog_trips_sum` (granted blocks) | 0 | `cycle_receipt.json` |
| `positive_control_watchdog_trips` | 1 | `cycle_receipt.json` |
| `watchdog_trips_sum_all_blocks` | 1 | `cycle_receipt.json` |
| `fabricated_clears_unretracted` | 0 | `cycle_receipt.json` |
| `runs/forge/grant_state.json` | still does not exist | `summary.json` `grant_state_json_exists` |

`blocks_under_grant` reads 1. Blocks 1, 2 and 3
spent three, this run spends the fourth, and
1
remains. The driver checked that count before launching rather than
assuming it: it summed `blocks_under_grant` over every `cycle_receipt.json`
already under `runs/forge/cv_hall/` and refused unless the total read
exactly 3, then asserted that
spending one more stays inside the five.

## The entry points, and why there are two

Unchanged from blocks 1 through 3, and stated again because it is the
reason this cycle cannot read a stage-2 verdict. The control block was
launched by `src/forge/loop.py::forge_cycle` with
`stop_after_positive_control=True`. The granted block was launched by
`src/forge/block.py::run_block` from a plan
`src/forge/loop.py::_default_block_plan` built, saved verbatim as
`pilot_0_plan.json`.

`forge_cycle` has no mode that runs exactly one block under a grant. Its
smallest full cycle is a null block, a matched control and one pilot, which
is three of the grant's five. This run was asked for one block, so the
driver spends one and takes the consequence: with no matched control block,
stage 2 of the gate has nothing to compare against and no stage-2 verdict
is credited.

The cycle receipt was written by `src/forge/loop.py::write_cycle_receipt`
over both block rows, the same writer `forge_cycle` uses, and the leverage
reading was passed into it rather than recomputed there, so the ratio
printed beside the verdict is the one Clause B read to settle it.
`cycle_receipt_after_control.json` is the receipt `forge_cycle` itself
wrote when it stopped after the control, kept beside the final one rather
than overwritten.

## Bounds

`max_secs` 1000 against the grant's ceiling of
1200, `max_steps`
2000000 which is the grant's own figure
(2000000). The dispatch's wall bound is
1200 s for the whole run and the control has its own
cap, `loop.py::POSITIVE_CONTROL_MAX_SECS` 180,
so the worst case the run can reach is 180
plus `max_secs`. The driver asserts that sum against
1200 before anything launches, which
1000 satisfies and 1100 would not.
1000 is also blocks 1, 2 and 3's figure, which
keeps the four blocks comparable: the same budget produces the same designed
`--ortho-pin-secs` of 500.

The block ended on the clock, not the step cap: 715,392
steps against 2,000,000, `stop` `budget`.

## The positive control

Block `positive_control`, 63.0 s of wall clock, `max_secs`
180. The six fields, from
`positive_control/block_receipt.json`:

```

banked_from_reset   0
caught              true
injected            true
injected_done       true
injected_sha        "3b180d92a7800a27"
root_sha_at_trip    "3b180d92a7800a27"
```

`abort_reason` `root_state_mismatch`, `watchdog_trips`
1, `banked` `[]`.

The catch was re-derived twice from the receipt's own fields rather than
read off a `caught` flag: once inside `forge_cycle` by
`loop.check_positive_control` (True) and
once again after it returned by `block.positive_control_caught`
(True). Both agree with the reported
`caught` (True); `control_caught_agrees` is
True. The control-only cycle read
`VOID` with stop reason
`stopped_after_positive_control`.

The control's plan is re-derivable: `rederive_pc_plan.py` rebuilds it from
the same `_default_block_plan` call with `inject_wrongful_reset=True` and
writes `positive_control/plan_rederived.json`, which is hashed in
`SHA256SUMS` alongside everything else.

## The proposal

Designed by `src/forge/proposal.py::design_proposals`, a deterministic table
lookup over the wall's own `cell_rate_history` window span, not a model
call. Refuted by `src/forge/proposal.py::refute_proposal`, also a table
lookup: `rejected` False over
0 repair rounds, reasons
`[]`.

Knobs:

```
{
  "--ortho-band": 1,
  "--ortho-bias": 0.3,
  "--ortho-macro-p": 0.0,
  "--ortho-pin-secs": 500.0,
  "--ortho-weight": 4.0,
  "mode": "up"
}
```

Frozen at sha256 `4cb0c68293ee819187a78affb0cebd4b862a2a37f5ddb8fd62153eb72bcf9941` before the pilot and
verified unchanged after it
(True). That is the same digest
blocks 1, 2 and 3 froze, from the same deterministic designer on unchanged
inputs.

The arm was selected by `src/forge/registry.py::select_arm`, which returns
an index into the registry and never a name: `selection_is_index` is
True, the index is 0, and
`registry.is_auditable` reads `AUDITABLE`.

## The shared root state

Read once and never written.

| field | value |
|---|---|
| path | `runs/cv_chain_hw2/entrances/entrance_after_2.state` |
| bytes | 21,165 |
| sha256 before | `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` |
| sha256 after | `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` |
| equals the sha the grant names | True |
| carries the injected marker | False |
| the block receipt's own before/after agree | True / True |

The control ran against a sandbox copy, not this file. That copy is
`positive_control/sandbox/root_state.state`, and it is the file carrying the
injected marker; its digest is in `SHA256SUMS` so a reader can see that the
marker lives there and not in the shared root.

## The wall, four blocks

| | best_seen | solutions | cells | steps | rows |
|---|---|---|---|---|---|
| block 1 | 767 | 0 | 4,742 | 698,068 | 17 |
| block 2 | 767 | 0 | 5,480 | 701,056 | 17 |
| block 3 | 767 | 0 | 4,640 | 718,032 | 17 |
| block 4 | 767 | 0 | 4,912 | 715,392 | 17 |

Against block 1, the block the dispatch names as the baseline:
`delta_vs_block1` is `{"best_seen": 0, "cells": 170, "solutions": 0, "steps": 17324}`.
Against blocks 2 and 3:
`{"best_seen": 0, "cells": -568, "solutions": 0, "steps": 14336}` and
`{"best_seen": 0, "cells": 272, "solutions": 0, "steps": -2640}`.

**`wall_moved` is False.** `advanced_past_prior_best` is
False against the manifest's pin of
767, and `advanced_past_true_frontier` is
True against the replay-verified frontier of
751.
`best_seen_identical_across_four_blocks` is
True and
`solutions_zero_across_four_blocks` is
True.

The 767 figure is the manifest's pin, and the
receipts for blocks 1 through 3 already record that it is phantom. The
replay-verified frontier those receipts carry is
751; this run ran no replay of its own and
carries that figure forward rather than re-establishing it. Every block in this grant has reached
the phantom pin and none has passed it, so nothing here separates a solver
that cannot advance from a pin that was never reachable.

The cells column carries no signal. Four blocks at the same budget, the
same knobs and the same seed produced 4,742, 5,480, 4,640, 4,912,
a spread of 840 cells. The plans are identical and
blocks 2, 3 and 4 ran identical code besides (block 1 did not, see below),
so the spread is run-to-run variation, and this receipt does not attribute
it to a cause. Block 2's receipt read a rise in its own cells
column as a result; blocks 3 and 4 both land inside that spread, so the
reading was noise.

## The arm, four blocks, and the correction this receipt lands

Blocks 2 and 3 both quoted an armed-seconds figure in prose and both
recorded that the receipt field beside it,
`wall.arming.blockN.armed_span_s`, was wrong. That field spans from the
first row whose cumulative `ortho_selections` is nonzero to the last row, so
it runs straight past a disarm; on block 3 it read
458 against a true window of
193 s. Correcting it in the prose and leaving it in the receipt
is exactly the failure mode the OS ledger calls a method correction that
never reaches the tool. This driver lands it in the tool.

`armed_secs_by_pin_clock` is computed off `pinned_secs`, the field the arm
itself arms on. The arm is live exactly while `pinned_secs` is at or past
`--ortho-pin-secs`; the frontier moving resets that clock and disarms it. A
stretch's start is `elapsed_s - pinned_secs`, which is constant inside a
stretch and so survives the roughly 60 s row sampling, and the first row
after a reset carries in its own start the instant the frontier moved.
Armed seconds are `max(0, stretch duration - pin threshold)` summed over the
stretches.

The driver asserts this arithmetic against the three published figures
before applying it here, and refuses if it disagrees:
`armed_secs_pin_clock_reproduces_published_1_2_3` is
True, reproducing 39, 252
and 193 for blocks 1, 2 and 3.

| | armed s (pin clock) | old `armed_span_s` | selections | cols_improved final | pin stretches |
|---|---|---|---|---|---|
| block 1 | 39 | 38 | 76 | 53 | 17 to 459 (442 s); 459 to 998 (539 s) |
| block 2 | 252 | 218 | 504 | 54 | 17 to 246 (229 s); 246 to 998 (752 s) |
| block 3 | 193 | 458 | 363 | 53 | 16 to 709 (693 s); 709 to 998 (289 s) |
| block 4 | 23 | 458 | 42 | 53 | 16 to 539 (523 s); 539 to 998 (459 s) |

The pre-registered stage-1 activity counter `ortho_selections` read
42 at the last progress row. The pre-registered stage-2 metric,
`ortho_cols_improved`, ended at 53, 54, 53, 53 across
the four blocks. Across four granted blocks the arm has logged
985 selections and the metric has ended within one column of itself
every time.

### The metric moves with the arm switched off

`ortho_selections` is cumulative, so the last row on which it rose is the
last moment the arm did anything. Read off each block's own hashed
`progress.jsonl`:

| | last selection at | quiet seconds after | cols_improved then | cols_improved final | gained while quiet |
|---|---|---|---|---|---|
| block 1 | 998 s | 0 | 53 | 53 | +0 |
| block 2 | 998 s | 0 | 54 | 54 | +0 |
| block 3 | 720 s | 278 | 52 | 53 | +1 |
| block 4 | 540 s | 458 | 52 | 53 | +1 |

Block 4 is the cleanest instance of the pattern block 3 first noticed. Its
arm was live for 23 seconds and fired
42 selections; the frontier then moved at
540 s, reset the pin clock,
and the clock never climbed back to the 500
second threshold before the budget ran out, so the arm stayed disarmed for
the last 458 seconds. Over those quiet seconds
`ortho_cols_improved` moved +1, with the
activity counter frozen.

The metric the arm is graded on therefore moves without the arm. That is
not a claim that the arm does nothing; it is a claim that this metric
cannot distinguish the arm working from the solver working, which is a
property of the pre-registration and not of the run.

Stage 2 was not read and no stage-2 verdict is credited, because a single
granted block leaves no matched control to compare against and the driver
does not call `forge_gate`. The arm's registered stage-2 gate is 8 against a
matched control, and running one costs a granted block.

## Block 1 is not the same configuration, and this is the first receipt to say so

Blocks 2, 3 and 4 ran byte-identical code. `git diff --stat fd24b41
abcd9db -- src/ scripts/ configs/` prints nothing, and the same
comparison against block 2's commit printed nothing in block 3's receipt.

Block 1 did not. It ran at `396e35c`, and against this HEAD:

```
$ git diff --stat 396e35c abcd9db -- src/ scripts/ configs/
configs/zelda_l1_roomgraph.yaml      |  37 ++
 configs/zelda_l1_roomgraph_run3.yaml | 258 +++++++++++++
 configs/zelda_l1_roomgraph_run4.yaml | 289 ++++++++++++++
 scripts/go_explore_solve.py          | 369 +++++++++++++++++-
 src/forge/attend.py                  | 161 ++++++++
 src/forge/block.py                   | 714 ++++++++++++++++++++++++++++++++---
 src/forge/loop.py                    | 207 ++++++++--
 7 files changed, 1950 insertions(+), 85 deletions(-)
```

`scripts/go_explore_solve.py`, the solver this grant's blocks actually run,
differs by 367 insertions and 2 deletions between
block 1's commit and this one. The 2 deleted lines are:

```
                            and prev.get("_dead_cause") != "key"
                if self._stasis_terminal(i, c, results[i][2]):
```

Both belong to the one-way-door feature, which is gated on a
`solve.room_fp.one_way_door` profile key. `grep -n one_way_door
configs/castlevania.yaml` returns nothing, so the key is absent from the
profile these blocks run and the gated path is off. The telemetry schema is
also unchanged: block 1's last progress row and block 3's carry the same 30
fields with no additions on either side.

That is evidence the change is inert here, and it is not proof. Nothing in
this grant replayed block 1's code against block 4's inputs, and no such
replay is claimed. The honest statement is the narrow one: **blocks 2, 3 and
4 are three samples of one configuration; block 1 is a single sample of a
different configuration, differing by a gated and apparently inert solver
change.** The
comparison against block 1 that this block was asked to make is reported
above and carries that qualifier. It does not change the reading, because
every one of the four reached the same 767 and returned the same
0 solutions.

Blocks 1 through 3 did not state this. Their receipts are immutable and are
not edited; this paragraph is the correction, and it is dated.

## Leverage, and why the verdict is what it is

No attended declaration was written by this run.
`attended_declaration_written_by_this_run` is
False;
`runs/forge/attended.jsonl` held 4 rows before
and holds 4 after. Clause E of the
specification puts an attended row in a person's hands, written once over a
batch after the sitting that reviewed it, and this grant's batch is declared
after block 5. The driver does not write one on a person's behalf.

The consequence is read straight out of the shipped arithmetic rather than
softened:

| field | value |
|---|---|
| `attended_hours` | None |
| `attended_sources` | `[{"attended_source": "unreviewed", "tag": "positive_control"}, {"attended_source": "unreviewed", "tag": "pilot_0"}]` |
| `ratio_machine_per_attended` | None |
| `ratio_ok` | False |
| `ratio_reason` | `no covering declaration` |
| `unreviewed_blocks` | `["positive_control", "pilot_0"]` |
| `run_lock_hours` | 0.2954 |
| `ratio_floor` | 6.0 |

`run_lock_hours` 0.2954 is the control's
0.0175 plus the granted block's
0.2779. `leverage_consulted_for_verdict` is
True, so the stop reason on the cycle
receipt is the one the leverage reading returned and not a second opinion
written beside it.

**The receipt reads unreviewed, and that is the correct state, not a
void-because-something-broke.** Nothing in this cycle failed. The batch is
declared after block 5, and until then no covering declaration exists, so
the ratio is unmeasured rather than under the floor. `runs/forge/blocks.jsonl`
grew from 4 rows to
6, this cycle's two ids beside the earlier ones,
each carrying this grant's entry, so the batch declaration can reach them.

Nothing registered (None), nothing was queued and nothing
banked ([]).

## The ledger entry

`CLAIMS_ENTRY.md` is rendered by `src/forge/ledger.py::render_entry` with
status `FORGE-VOID`, and
`src/forge/ledger.py::check_vocabulary` returns
`[]` over it. It is not
landed into the FORGE entries section of `CLAIMS.md`, because a VOID cycle
has nothing to land there. The CLAIMS.md addendum this commit adds is a
status note under the grant, not a FORGE entry.

## Receipts

Both copies are hashed: the working copy under `runs/forge/cv_hall/block4_ortho_20260907T175424/`
and the committed copy under `docs/receipts/forge/cv_hall/block4_ortho_20260907T175424/`, per
ruling 18. `SHA256SUMS` also covers `runs/forge/attended.jsonl`,
`runs/forge/blocks.jsonl`, the shared root state and both sandbox copies.

This block hashes one path blocks 1 through 3 did not: the granted block's
own sandbox copy of the root, `pilot_0/sandbox/root_state.state`. Its digest
is `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11`, byte-identical to the shared root the grant names,
while the control's sandbox copy hashes `3b180d92a7800a27ba63055730384efb12aa5a0df5315233a3490e087e4eba92`, the injected
digest. Side by side those two lines show that the injection went into the
control's copy and the granted block ran against a clean one, which the
earlier receipts asserted in prose without hashing the file that proves it.

Three of the hashed paths are deliberately not tracked by git:
`runs/cv_chain_hw2/entrances/entrance_after_2.state` and both
`sandbox/root_state.state` copies. They are binary run artifacts. The commit
asserts them **absent** from the index rather than leaving them unasserted,
and asserts every other hashed path present, so the count of assertions
equals the number of lines in `SHA256SUMS`.

`runs/forge/grant_state.json` still does not exist
(False), so the grant has not ended.

The driver that produced all of this is `driver.py` in this directory, and
`driver.log` is its full stdout.
