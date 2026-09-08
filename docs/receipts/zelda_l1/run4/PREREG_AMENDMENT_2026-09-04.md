### 11. Amendment, 2026-09-04: run 4, a death ends the lineage

**Written 2026-09-04, before any run 4 compute.** Section 11 of
`reports/macos-emulation-and-training/2026-09-03-resolve/ZELDA_L1_PREREG_2026-09-03.md`,
which is the registration; this file is the copy that travels with the
receipts. It changes **exactly one registered thing**, stated below as a
change, and adds one telemetry field. Sections 0 to 5, 7, 8 and 9 stand
exactly as registered on 2026-09-03, and every row of section 10 that is
not the predicate stands as registered there: 120 minutes, 8 workers,
seed 1234, step ceiling 12,000,000, no archive resume, no hardware
flags, one run, and the launcher's own `seed.txt` beside the receipts.

Ledger line: **EXHIBITION**, as for runs 1, 2 and 3. Nothing here trains
or evaluates a policy, no FORGE verb is used, and no claim moves. The
route to the door is still declared knowledge (section 9), so the root
buys a root and never a claim.

Run 4 is **unstarted**. Every number about run 4 in this document is a
threshold, not a measurement.

---

#### What run 3 measured, and why the predicate moves

Run 3 is receipted at `docs/receipts/zelda_l1/run3/`, repo commit
`72843da50882f82ce6b9e328803684161d57cb64`, `progress.jsonl` sha256
`c10e4a207a2669b9bc0978fa339c38077cd9b64d457dd2bd6138e222bc26c6f7`,
`room_index.json` sha256
`faf84310ca579d53a9989a7bb15f87249cfd2617834d98f55cb8e03bf741cee4`. The
read-only diagnosis of it is
`reports/macos-emulation-and-training/2026-09-03-resolve/zelda-run/PLATEAU_DIAGNOSIS_2026-09-04.md`
in the personal_os repo. Every number in this section comes out of run
3's own committed receipts.

| | run 3 (120 min, registered, door armed) |
|---|---|
| room ordinals interned | 19 |
| distinct at-rest screens among the frame-confirmed lit `LEVEL-1` ordinals | **3** |
| last minute a lineage stood somewhere new | **52** of 120 |
| steps after minute 52 | 6,347,120, 57.4% of the run |
| ordinals added after minute 52 | 8, none of them a screen the run had not already stood in |
| `one_way_door_kills` | 30, all on ordinal 8, the overworld screen the entrance's south door leads to |
| room visits on the two GAME OVER ordinals (6, 13) and the out-degree-0 screen after them (7) | **34,840** of 147,457, **23.63%** |
| room visits on the whole death chain, adding the two dying frames (5, 12) | **55,440**, **37.60%** |
| room visits on the frontier room at coordinate reading `(0,-905)` | **375**, **0.25%** |

The first arm worked and it fired on the screen it was written for. The
larger sink was left open. Nearly a quarter of the run's room visits sat
on GAME OVER and on the screen after it, which has zero outgoing edges,
and the room the run stopped at got a quarter of one percent.

The first arm cannot reach that sink, and it is right not to. It reads
the status band and fires on "this lineage has left the target area". A
death does not leave it: run 3's ordinals 6 and 13 print the room's own
`LEVEL-1` label with the dungeon map panel `5152`, so the status band
reads them as inside the target area, which they are. What is legible on
a death is the play area.

---

#### The change: the one-way door predicate gains a second terminal arm

**Registered row, changed.** Section 10's Change 1 of 2 registered one
terminal arm on that predicate. It now has **two**, and the second is
new here.

> A settle whose play area prints `GAME OVER` **ends the lineage at that
> settle**, and the state it settled on is **not archived as a cell**.
> The play area is nametable rows 8 to 29 of both nametables, decoded
> with the committed tile table, which is the reading
> `rooms_frame_test.py.txt` already performs as its `game_over` field.
> As with the overworld arm, the ordinal is still adopted and the edge
> still commits, so the room graph keeps recording that the death is
> there. What ends is the lineage, not the measurement.

Nothing else about the predicate moves. The first arm keeps its two
conditions and its wording, and it keeps priority: a GAME OVER printed
on a screen that is also outside the target area is a door kill, not a
death kill, so the two arms cannot count the same lineage twice
(`tests/test_zelda_l1_roomgraph.py::test_an_overworld_game_over_is_one_kill_and_it_is_the_door`).

**What it forecloses, stated plainly and before the run.** It forecloses
any route through Level 1 that requires a death. If the level can only
be finished by dying somewhere, run 4 cannot finish it. Nothing in run
3's receipts suggests such a route exists, and that is an absence of
evidence rather than evidence of absence, which is why it is registered
here rather than explained afterwards, and why F7 below is how the arm
gets refuted.

**Purity: STRICT, and unchanged.** The arm decodes tiles from the 2 KB
physical nametable VRAM, the same hardware surface room identity is
already hashed from and the same surface the first arm reads. No RAM
address participates, so the quarantine ruling in section 0 is
untouched. Measured before and after the implementing commit, on a clean
tree:

```
$ .venv/bin/python tests/purity_engine_scan.py | tail -1
99 site(s): 24 ENFORCED, 75 reported-only.      # before
99 site(s): 24 ENFORCED, 75 reported-only.      # after
```

**Not an identity knob.** The arm is search policy, so the pinned
room-identity `config_sha` does not move and run 4 ordinals stay
comparable with runs 1 to 3:

```
$ .venv/bin/python -c "import sys, yaml; sys.path.insert(0, '.'); \
  from scripts.go_explore_solve import GenericGame; \
  print(GenericGame(yaml.safe_load(open('configs/zelda_l1_roomgraph_run4.yaml'))).room_fp_sha)"
f2783324
```

That is the value section 1 pins, and the value runs 2 and 3 ran under.

**Where it lives, and how run 4 turns it on.** The arm is a sub-block of
the same profile option family, `solve.room_fp.one_way_door.game_over`,
and it is **off by default by absence**: neither
`configs/zelda_l1_roomgraph.yaml` nor `configs/zelda_l1_roomgraph_run3.yaml`
declares the block, absence means off, and **run 3's committed profile
is not edited by this commit**, so its registered sha256
`abe94813efac98dc24940e864f36cc4f43e6a4f204cb5422c91de6aeb57828e8`
still describes run 3 exactly
(`test_run_3s_committed_profile_is_untouched_by_this_commit`).

Run 4 runs on **`configs/zelda_l1_roomgraph_run4.yaml`** (sha256
`55bc17a0186959c163a99304d7e848910654f6c233af104d16c35e39c3aae771`),
which is `configs/zelda_l1_roomgraph.yaml` with the run 3 switch flipped
and that one block added, enabled. The file, not a flag, is the record
of what ran, and the two profiles cannot drift:
`test_the_run4_profile_differs_only_in_the_door_switch_and_the_arm`
parses both and asserts exactly those two differences. The solver prints
the armed arm at launch, naming the rows it reads and the text it looks
for.

**Telemetry, and it is the second thing this amendment adds.** A
`death_kills` integer rides **every** `progress.jsonl` row while the arm
is armed, **written at 0 as well**, exactly as `one_way_door_kills` is,
so "armed and never fired" and "never armed" cannot look the same. It is
a separate counter from `one_way_door_kills` on purpose: one counter
that moved and one that did not is a reading, a single merged counter is
not.

**Tests that hold the arm to its statement**, both revert-verified. The
frames are captured hardware surfaces, not descriptions of one:

* `test_a_lineage_that_settles_on_game_over_is_dropped`. The destination
  is a GAME OVER screen inside Level 1, built from two captured
  surfaces and nothing typed in: the status band is the captured Level 1
  entrance state's own bytes and the play area is a captured GAME OVER
  frame's own bytes, which is what run 3's ordinals 6 and 13 are. The
  test re-derives all four readings on that frame (`LEVEL.1`, panel
  `5152`, `GAME OVER` present, first arm reads it as inside), then
  asserts the lineage is ended, the kill is counted once, the ordinal is
  still adopted and the edge is still staged.
* `test_a_lineage_on_a_lit_level_1_room_with_one_heart_is_kept`. The
  same lineage transitioning to a lit `LEVEL-1` room whose `hearts_row`
  is `f2666624242424242424`, run 3's frontier reading of one full heart
  and two empty, ends nothing. One heart is not a death, and the arm
  must not learn to think it is.

Revert-verified means each fails when the arm is broken and passes when
it is restored, and the two are verified against opposite breakages
because they pin opposite sides of the predicate:

```
## restored (the arm as shipped)
2 passed

## revert A: the arm absent, settled_on_game_over() returns False always
FAILED test_a_lineage_that_settles_on_game_over_is_dropped
1 failed, 1 passed

## revert B: the arm with no needle, fires on every settle while armed
FAILED test_a_lineage_on_a_lit_level_1_room_with_one_heart_is_kept
1 failed, 1 passed

## restored again
2 passed
```

Supporting: `test_the_arm_reads_a_real_captured_game_over_screen` (the
predicate on hardware-captured bytes alone, before any constructed frame
is trusted), `test_the_arm_is_resolved_before_a_cell_can_be_banked` (the
arm's branch sits ahead of the `observe()` call that banks, which is what
makes "not archived" true rather than "archived and then abandoned"),
`test_the_arm_is_off_on_run_3s_profile_and_on_the_base_profile`,
`test_the_arm_is_not_an_identity_knob`,
`test_death_kills_is_written_on_every_progress_row_including_zero`, and
four construction-time validation cases, including the one that refuses
an arm enabled on a disarmed door.

**One branch this amendment deliberately does not touch.** `explore()`
retires a frontier cell whose burst died within 5 burst steps when
`--frontier-throttle` is on, and it excludes door kills from that. A
death kill is not excluded. The registered command passes no
`--frontier-throttle` and its default is 0, so that branch is
unreachable in run 4; changing it would be a second registered change
for no measurable difference, and this amendment changes one thing.

---

#### Every other row, unchanged from section 10

| | |
|---|---|
| clock | **120 minutes**, `--minutes 120` |
| workers | **8** |
| seed | **1234** |
| step ceiling | **12,000,000**, `--max-steps 12000000`, the number section 10 derived from the clock |
| archive resume | **none**. `--resume-archive` stays forbidden for this target. |
| hardware flags | **none** (the profile pins none, so the pool is stock) |
| repeats | **one**. A second run is a second registration. |
| root | section 9's minted entrance, sha256 `528dfbfdbd355980c1f7a2b2466b199cba41ba7539208ff29ee621ad83bc24f0`, verified before launch and the launcher aborts on a mismatch |
| ROM | `roms/Legend of Zelda, The (USA) (Rev A).nes`, sha256 `89232edf4f9b52e3cb872094bc78973de080befca2ddea893b6e936066514d4e` |
| metric | section 2, unchanged, re-derived at adjudication from the run's own files |
| clear | section 3, unchanged: the T1 frame witness only. `solutions` stays a compile-time 0. |
| seed record | the launcher writes its own `seed.txt` beside the receipts, as run 3's did: seed, profile path and sha256, root sha256, ROM sha256, full argv. The solver-side fix (write the seed into `roots.json`) stays unfixed and stays named. |

No flag outside this table and section 8's required paths is passed.
`--item-sig-report` is **not** passed. `caffeinate -is` wraps the process
to stop idle sleep, is not a solver flag, and is named here rather than
left silent.

The registered command:

```
caffeinate -is .venv/bin/python scripts/go_explore_solve.py \
  --out <scratch>/run4 \
  --root-state docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin \
  --profile configs/zelda_l1_roomgraph_run4.yaml \
  --workers 8 --minutes 120 --seed 1234 --max-steps 12000000
```

---

#### The falsifiers

F1 to F6 are as registered in section 5 and section 10, thresholds
unchanged, plus three new ones. F7 falsifies the arm for buying nothing,
F6b falsifies it for costing something, and F1b fixes a metric that did
not measure what it was read as measuring.

* **F1, the room graph stops growing.** `rooms` unchanged for **15
  consecutive 60 s samples** while `steps` rises. Reported as "the
  room-graph frontier stalled at R rooms / depth D after T minutes",
  never as a statement about Level 1. (Run 3 measured a longest flat run
  of **38**, and fired it.)
* **F2, identity fragments.** `rooms` past **200**, or
  `room_cap_hits > 0`. Void as a room-graph measurement.
* **F3, identity collapses.** `rooms <= 3` with `edges_pan + edges_fade`
  at 0 after 10 minutes. Also void, opposite direction.
* **F4, the graph is a line.** No ordinal with out-degree >= 2 after 30
  minutes.
* **F5, a candidate fails its checklist.** Any `solutions > 0` whose
  frame witness does not pass section 3 is VOID-unwitnessed, reported
  with the three PNG sha256s.
* **F6, the door rule costs dungeon rooms.** Fewer distinct lit
  `LEVEL-1` room ordinals at the 60-minute mark than run 2's **8**
  refutes the one-way door rule for this target.
* **F7, new, and it falsifies the death arm for buying nothing.**
  One-sided, read from run 4's own `room_index.json` by the committed
  scripts:

  > If run 4's summed `meta.visits` over the ordinals whose `meta.bbox`
  > equals `[0,-905,0,-905]` does not reach at least **1,875**, five
  > times run 3's **375**, the death arm bought no measurable
  > redirection toward the frontier. It is reported as **refuted for
  > this target** and **turned back off** rather than kept for a later
  > run.

> **FORWARD CORRECTION, 2026-09-08.** F7 above is left as written, and
> its threshold was scaled off a contaminated base. Run 3's 375
> decomposes as ordinal 10 (183 visits, lit `LEVEL-1`) plus ordinal 12
> (130 visits, lit `LEVEL-1`) plus ordinal 13 (62 visits, one of run 3's
> `game_over_ordinals` `[6, 13]`, per `run3/rooms_frame_test.json`). 62
> of 375, **16.5 percent** of the registered base, is exactly the
> screen class the death arm exists to delete, so the 5x threshold it
> set was inflated by the arm's own target.
>
> Class-matched, restricted to run 3's `dungeon_ordinals` (which
> excludes ordinal 13), the base is **313** (ordinal 10 plus ordinal
> 12), not 375, and five times that base is **1,565**, not 1,875. Run
> 4's frontier ordinals, class-matched the same way against run 4's own
> `dungeon_ordinals`, are ordinal 11 (507), ordinal 25 (23) and ordinal
> 27 (22): **552**, not 740. Ordinal 12 (181 visits) and ordinal 32 (7
> visits) fall outside run 4's `dungeon_ordinals` and are dropped from
> the matched read for the same reason ordinal 13 is dropped from run
> 3's.
>
> **The verdict does not flip.** 552 is still short of 1,565, so F7
> still fires: `run4_report.json` reports 740 unmatched visits against
> the registered 1,875 threshold and `"fired": true`. What changes is
> only that the record now says nobody checked whether the base was
> class-matched, not that the answer changed once someone did.
>
> **What this banner does to this file's own hash.** This file before
> the banner is sha256
> `b5f694825cae37ad83760e6698f98c726b55a32f35b9131ccd7894825f11173e`,
> the value `SHA256SUMS` in this directory carried before this
> correction. `SHA256SUMS` is updated in the same commit to the
> post-banner digest; the pre-banner digest is stated here so the two
> versions of this file stay tellable apart from the receipts alone. No
> other line of this file, and no other file in this directory, is
> touched.

* **F6b, new, and it falsifies the death arm for costing something.**
  The same shape F6 has, method-matched the same way:

  > If run 4 reaches **fewer than run 3's 8** distinct lit `LEVEL-1`
  > room ordinals at the 60-minute mark, the death arm is refuted on the
  > same ground the door rule would have been.

  The count is method-matched or it is not a comparison. Room ordinals
  are discovery-order ids that never renumber, so the reading is: the
  ordinals minted by the run's 60-minute sample which the end-of-run
  frame test (`rooms_frame_test.py`, unchanged) classifies as a lit
  `LEVEL-1` room. Run 3's value under that method is **8**.

* **F1b, new, and it is a metric correction rather than a threshold.**

  > Report, beside `rooms`, the count of **distinct at-rest screens
  > among the frame-confirmed lit `LEVEL-1` ordinals, grouped by
  > `meta.bbox`**. Run 3's value is **3** at minute 52 and **3** at
  > minute 120, while `rooms` moved from 11 to 19 across that span.

  From now on **that number, not the ordinal count, is what the Level 1
  claim cites.** `rooms` is part exploration and part HUD churn: run 3's
  ordinals 10 and 12 are the same screen at different health, 14 and 17
  the same screen either side of a rupee, and 0, 4, 9, 11 and 16 render
  one pixel-identical entrance room. F1 keeps reading `rooms`, because
  it is a stall detector and stall is what it detects. The claim reads
  F1b.

---

#### Artifacts run 4 must produce

Section 8's four, unchanged and required: `<out>/progress.jsonl`,
`<out>/room_index.json`, `<out>/archive.stats.json`, `<out>/roots.json`.
Plus, for this run: `seed.txt`, the launch script verbatim, the
pre-launch root hash check, and the analysis scripts as run. The
adjudication re-derives every number in section 2 and every falsifier
reading above from those files. Nothing is quoted from this document.

---

#### What is unchanged

No compute has been spent on run 4. `rooms`, room-graph depth,
`edges_pan`, `edges_fade`, `warps_vetoed`, `one_way_door_kills`,
`death_kills` and every other number are unmeasured, and `solutions`
remains the compile-time `0` the profile's `no_clear_predicate` string
describes. Sections 0 to 5, 7, 8 and 9 stand as registered, and section
10 stands except for the one predicate row this amendment changes.
