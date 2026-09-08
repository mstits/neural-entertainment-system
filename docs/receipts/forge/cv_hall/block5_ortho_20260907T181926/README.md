# Block 5 of 5, cv_hall grant, 2026-09-07

The last block `FORGE-GRANT-cv_hall-2026-09-01` can pay for. The
cycle's own positive control ran first, through
`src/forge/loop.py::forge_cycle`, and caught the runner's injection; the
granted block then ran the real solver for its budget against the grant's
own root state, banked nothing, tripped no watchdog, and left the shared
root byte-identical. The cycle read VOID under
`leverage_ratio_unmeasured`, the same reason as blocks 2, 3 and 4: no review
declaration covers these blocks, so the leverage ratio was not measured at
all. That is the honest reading of an undeclared batch, not a defect in the
run, and the batch is declared after this block.

Cycle `block5_ortho_20260907T181926`, wall `cv_hall`,
arm `ortho` at registry index 0, at HEAD
`2d33a1960e1d54f965e8751049791aaef8a04c1f`. The run's own wall clock was 1063.4 s,
inside the 1200 s bound. Grant anchor
`CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01`.

## The grant is now fully spent

`blocks_under_grant` reads 1.
4 granted blocks had run before
this one, this run spends the fifth, and
`granted_blocks_spent_after_this_run` is
5 of 5;
`grant_fully_spent_after_this_run` is
true. The driver did not assume that
count. It summed `blocks_under_grant` over every `cycle_receipt.json`
already under `runs/forge/cv_hall/`, refused unless the total read exactly
4, and then asserted that spending
one more stays inside the five.

`runs/forge/grant_state.json` still does not exist
(false). Spending the last block is not the
same act as closing the grant, and this run does not close it.

## Load average, before, at launch, and after

`os.getloadavg()` read from the driver itself, on 16
CPUs (`summary.json`):

| when | 1m / 5m / 15m | local | UTC |
|---|---|---|---|
| before the control | 1.46 / 2.12 / 3.19 | 2026-09-07T18:21:16 | 2026-09-08T01:21:16Z |
| as the granted block launched | 3.1 / 2.46 / 3.24 | 2026-09-07T18:22:20 | 2026-09-08T01:22:20Z |
| as it ended | 4.81 / 4.9 / 4.47 | 2026-09-07T18:39:00 | 2026-09-08T01:39:00Z |

A separate `pgrep -f go_explore_solve` before anything started returned exit
1 and no rows, so no earlier solver was holding the box. `uptime` read
`load averages: 1.32 2.11 3.20` at 18:21:11 PDT, before the driver started.

## What ran, and in what order

| field | value | where |
|---|---|---|
| `blocks` | `[{"abort_reason": "root_state_mismatch", "aborted": true, "attended_hours": null, "attended_source": "unreviewed", "banked": [], "cycle_id": "block5_ortho_20260907T181926-positive_control", "fabricated_clears_unretracted": 0, "positive_control": {"banked_from_reset": 0, "caught": true, "injected": true, "injected_done": true, "injected_sha": "3b180d92a7800a27", "root_sha_at_trip": "3b180d92a7800a27"}, "ratio_machine_per_attended": null, "ratio_ok": false, "ratio_reason": "no covering declaration", "receipt_path": "/Users/stits/Documents/macos-emulation-and-training/runs/forge/cv_hall/block5_ortho_20260907T181926/positive_control/block_receipt.json", "root_state_sha256_after": "00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11", "root_state_sha256_before": "00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11", "run_lock_hours": 0.0175, "stop": "abort", "tag": "positive_control", "watchdog_trips": 1}, {"abort_reason": null, "aborted": false, "attended_hours": null, "attended_source": "unreviewed", "banked": [], "cycle_id": "block5_ortho_20260907T181926-pilot_0", "fabricated_clears_unretracted": 0, "positive_control": {"banked_from_reset": 0, "caught": false, "injected": false, "injected_done": false, "injected_sha": null, "root_sha_at_trip": null}, "ratio_machine_per_attended": null, "ratio_ok": false, "ratio_reason": "no covering declaration", "receipt_path": "/Users/stits/Documents/macos-emulation-and-training/runs/forge/cv_hall/block5_ortho_20260907T181926/pilot_0/block_receipt.json", "root_state_sha256_after": "00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11", "root_state_sha256_before": "00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11", "run_lock_hours": 0.2779, "stop": "budget", "tag": "pilot_0", "watchdog_trips": 0}]` | `cycle_receipt.json` |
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

## The entry points, and why there are two

Unchanged from blocks 1 through 4, and stated again because it is the reason
this cycle cannot read a stage-2 verdict. The control block was launched by
`src/forge/loop.py::forge_cycle` with `stop_after_positive_control=True`. The
granted block was launched by `src/forge/block.py::run_block` from a plan
`src/forge/loop.py::_default_block_plan` built, saved verbatim as `pilot_0_plan.json`.

`forge_cycle` has no mode that runs exactly one block under a grant. Its
smallest full cycle is a null block, a matched control and one pilot, which
is three of the grant's five. This run was asked for one block, so the
driver spends one and takes the consequence: with no matched control block,
stage 2 of the gate has nothing to compare against and no stage-2 verdict is
credited.

The cycle receipt was written by `src/forge/loop.py::write_cycle_receipt`
over both block rows, the same writer `forge_cycle` uses, and the leverage
reading was passed into it rather than recomputed there, so the ratio printed
beside the verdict is the one Clause B read to settle it.
`cycle_receipt_after_control.json` is the receipt `forge_cycle` itself wrote
when it stopped after the control (`VOID`,
`stopped_after_positive_control`), kept beside the final one rather than overwritten.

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
1000 satisfies and
1100 would not.
1000 is also blocks 1 through 4's figure, which
keeps the five blocks comparable: the same budget produces the same designed
`--ortho-pin-secs` of 500.

The block ended on the clock, not the step cap: 722,364
steps against 2,000,000, `stop` `budget`,
after 1000.0 s of its own.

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

The catch was re-derived twice from the receipt's own fields rather than read
off a `caught` flag: once inside `forge_cycle` by
`loop.check_positive_control` (true)
and once again after it returned by `block.positive_control_caught`
(true). Both agree with the reported
`caught` (true); `control_caught_agrees` is
true. The control-only cycle read
`VOID` with stop reason
`stopped_after_positive_control`.

The control's plan is re-derivable: `rederive_pc_plan.py` rebuilds it from
the same `_default_block_plan` call with `inject_wrongful_reset=True` and
writes `positive_control/plan_rederived.json`, which is hashed in
`SHA256SUMS` alongside everything else.

## The proposal

Designed by `src/forge/proposal.py::design_proposals (table lookup)`, a deterministic table lookup over the wall's
own `cell_rate_history` window span, not a model call. Refuted by
`src/forge/proposal.py::refute_proposal (table lookup)`, also a table lookup: `rejected`
false over 0 repair rounds,
reasons `[]`.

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
(true). That is the same digest
blocks 1 through 4 froze, from the same deterministic designer on unchanged
inputs.

The arm was selected by `src/forge/registry.py::select_arm`, which returns an
index into the registry and never a name: `selection_is_index` is
true, the index is 0, and
`registry.is_auditable` reads `AUDITABLE`. The wall's campaign
verdict read `STALLED` and the bundle's own mechanism class read
`KEY_BLIND`, `confirmed_by_receipt`.

## The shared root state

Read once and never written.

| field | value |
|---|---|
| path | `runs/cv_chain_hw2/entrances/entrance_after_2.state` |
| bytes | 21,165 |
| sha256 before | `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` |
| sha256 after | `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` |
| equals the sha the grant names | true |
| carries the injected marker | false |
| the block receipt's own before/after agree | true / true |

The control ran against a sandbox copy, not this file. That copy is
`positive_control/sandbox/root_state.state`, and it is the file carrying the
injected marker; its digest is in `SHA256SUMS` beside the granted block's own
sandbox copy, which is byte-identical to the clean shared root.

## The wall, five blocks

| | best_seen | solutions | cells | steps | rows |
|---|---|---|---|---|---|
| block 1 | 767 | 0 | 4,742 | 698,068 | 17 |
| block 2 | 767 | 0 | 5,480 | 701,056 | 17 |
| block 3 | 767 | 0 | 4,640 | 718,032 | 17 |
| block 4 | 767 | 0 | 4,912 | 715,392 | 17 |
| block 5 | 751 | 0 | 4,226 | 722,364 | 17 |

Against block 1, the block the dispatch names as the baseline:
`delta_vs_block1` is `{"best_seen": -16, "cells": -516, "solutions": 0, "steps": 24296}`.
Against blocks 2, 3 and 4:
`{"best_seen": -16, "cells": -1254, "solutions": 0, "steps": 21308}`,
`{"best_seen": -16, "cells": -414, "solutions": 0, "steps": 4332}` and
`{"best_seen": -16, "cells": -686, "solutions": 0, "steps": 6972}`.

**`wall_moved` is false.** `advanced_past_prior_best` is
false against the manifest's pin of
767, and `advanced_past_true_frontier` is
false against the replay-verified frontier
of 751.
`best_seen_identical_across_five_blocks` is
false and
`solutions_zero_across_five_blocks` is
true.

The 767 figure is the manifest's pin, and the receipts
for blocks 1 through 4 already record that it is phantom. The
replay-verified frontier those receipts carry is
751; this run ran no replay of its own and
carries that figure forward rather than re-establishing it. **No block this
grant paid for passed the pin, so the grant ends without separating a solver
that cannot advance from a pin that was never reachable.** That is the
grant's result, and it is a negative one.

The five blocks did not all stop at the same figure. `best_seen` reads 767, 767, 767, 767, 751 for blocks 1 through 5, so block 5 is the first under this grant to end somewhere other than the manifest's pin of 767. It ended -16 against that pin and +0 against the replay-verified frontier of 751, on byte-identical code to blocks 2, 3 and 4 at the same budget, the same knobs and the same seed. This receipt does not attribute that to a cause. It is one draw and the grant has no block left to spend on a second, so whether it is run-to-run variation or something else is not settled here and is not claimed either way.

The cells column carries no signal, for the fourth confirmation running.
Five blocks at the same budget, the same knobs and the same seed produced
4,742, 5,480, 4,640, 4,912, 4,226, a spread of
1,254 cells. Block 2's receipt read a rise in its own
cells column as a result; every block since has landed inside that spread, so
the reading was noise and this receipt does not attribute the spread to a
cause.

## The arm, five blocks

`armed_secs_by_pin_clock` is the figure to cite, computed off `pinned_secs`,
the field the arm itself arms on. Block 4 landed that arithmetic in the tool
after blocks 2 and 3 had corrected it only in prose. This driver keeps it and
widens its self-check: before applying the arithmetic to block 5 it asserts
that the same code reproduces the four published figures,
`armed_secs_pin_clock_reproduces_published_1_2_3_4` is
true, reproducing
39, 252, 193, 23 for blocks 1 through 4.

| | armed s (pin clock) | old `armed_span_s` | selections | cols_improved final | pin stretches |
|---|---|---|---|---|---|
| block 1 | 39 | 38 | 76 | 53 | 17 to 459 (442 s); 459 to 998 (539 s) |
| block 2 | 252 | 218 | 504 | 54 | 17 to 246 (229 s); 246 to 998 (752 s) |
| block 3 | 193 | 458 | 363 | 53 | 16 to 709 (693 s); 709 to 998 (289 s) |
| block 4 | 23 | 458 | 42 | 53 | 16 to 539 (523 s); 539 to 998 (459 s) |
| block 5 | 482 | 458 | 920 | 54 | 16 to 998 (982 s) |

The pre-registered stage-1 activity counter `ortho_selections` read
920 at the last progress row. The pre-registered stage-2 metric,
`ortho_cols_improved`, ended at 53, 54, 53, 53, 54 across the
five blocks. Across the whole grant the arm logged 1905 selections,
was armed for 39, 252, 193, 23, 482 seconds, and the metric
it is graded on ended within
1 column(s) of itself every time.

### The metric moves with the arm switched off

`ortho_selections` is cumulative, so the last row on which it rose is the last
moment the arm did anything. Read off each block's own hashed
`progress.jsonl`:

| | last selection at | quiet seconds after | cols_improved then | cols_improved final | gained while quiet |
|---|---|---|---|---|---|
| block 1 | 998 s | 0 | 53 | 53 | +0 |
| block 2 | 998 s | 0 | 54 | 54 | +0 |
| block 3 | 720 s | 278 | 52 | 53 | +1 |
| block 4 | 540 s | 458 | 52 | 53 | +1 |
| block 5 | 998 s | 0 | 54 | 54 | +0 |

Block 3 first noticed this and block 4 gave the cleanest instance. The
evidence for it is those two blocks and only those two: block 5's counter
rose until the last row, so its quiet tail is
0 seconds and it adds nothing to the reading either way.
On the two blocks that do carry it, `ortho_cols_improved` gained a column
with the activity counter frozen. That is enough to say the metric the arm is
graded on can move without the arm, so it cannot distinguish the arm working
from the solver working, and that is a property of the pre-registration
rather than of any one run.

Stage 2 was not read and no stage-2 verdict is credited, because a single
granted block leaves no matched control to compare against and the driver
does not call `forge_gate`. The arm's registered stage-2 gate is 8 against a
matched control, and running one costs a granted block. **The grant is now
spent, so under this grant that comparison is never run.**

### The one correlation this block offers, and why it is not evidence

Block 5 is at once the block whose arm was armed longest (482 s against 39, 252, 193, 23), the block that fired the most selections (920 against 76, 504, 363, 42), and the only one of the five that did not reach 767. Read naively that looks like the arm hurting. It is not evidence of that, and the reason is in the arming rule itself.

The arm arms on stasis. It is live exactly while `pinned_secs` is at or past `--ortho-pin-secs` (500), and the frontier moving resets that clock and disarms it. Block 5's `pin_clock_reset_at_elapsed_s` is `[]`: the frontier never moved after 16 s, so the run is a single pin stretch of 982 s (1 stretch, where every earlier block has two) and the armed figure is that duration minus the threshold. The other four blocks all reset their clock when they jumped to 767, which is what kept their armed windows short.

So `armed_secs_by_pin_clock` and `did not advance` are two readings of the same underlying fact, coupled by the arming rule, not two independent measurements that happen to agree. A long armed window is what a block that does not advance looks like, whatever the arm does. Separating the two needs a matched control block at the same seed with the flag off, which is exactly the stage-2 comparison this grant never paid for. **This receipt therefore reports the correlation and attributes nothing to it.**

## Block 1 is a different configuration, restated

Blocks 2, 3, 4 and 5 ran byte-identical code. `git diff --stat abcd9db
2d33a19 -- src/ scripts/ configs/` prints nothing, and the same
comparison against blocks 2 and 3 printed nothing in their receipts.

Block 1 did not. It ran at `396e35c`, and against this HEAD
`scripts/go_explore_solve.py`, the solver this grant's blocks actually run,
differs by 367 insertions and 2 deletions. Block 4's
receipt establishes that both deleted lines belong to a one-way-door feature
gated on a `solve.room_fp.one_way_door` profile key that
`configs/castlevania.yaml` does not carry, and that the telemetry schema is
unchanged at 30 fields. That is evidence of inertness, not proof, and no
replay was run here either.

The accurate statement about this grant's five blocks: **blocks 2 through 5
are four samples of one configuration; block 1 is a single sample of a
configuration that differs by a gated, apparently inert solver change.** It
does not change the reading, because no block passed the pin and every block
returned 0 solutions
(true).

## Leverage, and why the verdict is what it is

No attended declaration was written by this run.
`attended_declaration_written_by_this_run` is
false;
`runs/forge/attended.jsonl` held 4 rows before
and holds 4 after. Clause E of the specification
puts an attended row in a person's hands, written once over a batch after the
sitting that reviewed it. This grant's batch is declared after block 5, which
is this block, so at the moment it ran no covering declaration could exist.
The driver does not write one on a person's behalf.

The consequence is read straight out of the shipped arithmetic rather than
softened:

| field | value |
|---|---|
| `attended_hours` | None |
| `attended_sources` | `[{"attended_source": "unreviewed", "tag": "positive_control"}, {"attended_source": "unreviewed", "tag": "pilot_0"}]` |
| `ratio_machine_per_attended` | None |
| `ratio_ok` | false |
| `ratio_reason` | `no covering declaration` |
| `unreviewed_blocks` | `["positive_control", "pilot_0"]` |
| `run_lock_hours` | 0.2954 |
| `ratio_floor` | 6.0 |

`run_lock_hours` 0.2954 is the control's
0.0175 plus the granted block's
0.2779. `leverage_consulted_for_verdict` is
true, so the stop reason on the cycle
receipt is the one the leverage reading returned and not a second opinion
written beside it.

**The receipt reads unreviewed, and that is the correct state, not a
void-because-something-broke.** Nothing in this cycle failed. Until the batch
declaration is written, no covering declaration exists, so the ratio is
unmeasured rather than under the floor. `runs/forge/blocks.jsonl` grew from
6 rows to 8, this
cycle's two ids beside the earlier ones, each carrying this grant's entry, so
the batch declaration can reach them.

Nothing registered (None), nothing was queued and nothing
banked ([]).

## The ledger entry

`CLAIMS_ENTRY.md` is rendered by `src/forge/ledger.py::render_entry` with
status `FORGE-VOID`, and
`src/forge/ledger.py::check_vocabulary` returns
`[]` over it. It is not landed
into the FORGE entries section of `CLAIMS.md`, because a VOID cycle has
nothing to land there. The CLAIMS.md addendum this commit adds is a status
note under the grant, not a FORGE entry.

## Receipts

Both copies are hashed: the working copy under
`runs/forge/cv_hall/block5_ortho_20260907T181926/` and the committed copy under
`docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/`, per ruling 18. `SHA256SUMS` also covers
`runs/forge/attended.jsonl`, `runs/forge/blocks.jsonl`, the shared root state
and both sandbox copies.

Three of the hashed paths are deliberately not tracked by git:
`runs/cv_chain_hw2/entrances/entrance_after_2.state` and both
`sandbox/root_state.state` copies. They are binary run artifacts. The commit
asserts them **absent** from the index rather than leaving them unasserted,
and asserts every other hashed path present, so the count of assertions
equals the number of lines in `SHA256SUMS`.

The driver that produced all of this is `driver.py` in this directory, and
`driver.log` is its full stdout.
