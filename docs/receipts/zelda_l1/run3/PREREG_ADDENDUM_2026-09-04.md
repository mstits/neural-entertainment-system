### 10. Addendum, 2026-09-04: run 3, the one-way door

**Written 2026-09-04, before any run 3 compute.** Section 10 of
`reports/macos-emulation-and-training/2026-09-03-resolve/ZELDA_L1_PREREG_2026-09-03.md`,
which is the registration; this file is the copy that travels with the
receipts. It amends **two rows of section 6 and nothing else**. Sections
0 to 5, 7 and 8 stand exactly as registered on 2026-09-03: the cell-key
ruling, the metric, the clear witness, the named limitations and the
artifact list are untouched. Section 9's minted root is run 3's root
(`docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin`, sha256
`528dfbfdbd355980c1f7a2b2466b199cba41ba7539208ff29ee621ad83bc24f0`).

Ledger line: **EXHIBITION**, as for runs 1 and 2. Nothing here trains or
evaluates a policy, no FORGE verb is used, and no claim moves. The route
to the door is still declared knowledge (section 9), so the root buys a
root and never a claim.

Run 3 is **unstarted**. Every number about run 3 in this document is a
threshold, not a measurement.

---

#### What the first two runs measured, and why a row moves

Both runs are receipted and both say the same thing.

| | run 1 (40 min) | run 2 (60 min, registered) |
|---|---|---|
| receipt | `docs/receipts/zelda_l1/run1/README.md` | `docs/receipts/zelda_l1/run2_registered/README.md` |
| `progress.jsonl` sha256 | `9edc5382f2f3aa491cd1defd3f376204194a199a67f763086ebf560dfdbb8467` | `4de2b61b5ea6d1c30298501197dd928876fe2c8a0ed4ab12060e7393711df538` |
| room ordinals interned | 17 | 30 |
| ordinals reading as a lit `LEVEL-1` room on the frame | 6 | **8** |
| ordinals reading as an overworld screen | 5 | **13** |
| the search left the dungeon | yes, first minute | yes, between minute 2 and minute 3 |
| distinct exit edges / lineages out | not measured | **3 / 12** |
| distinct re-entry edges / lineages back in | not measured | **1 / 16** |

Run 2 measured the exits directly (`exit_report.py.txt`,
`exit_report.json`): three exit edges, all `fade`, all into ordinal 8,
which its own frame test reads as the overworld screen the Level 1 door
sits on (`frames/room_08_064635c869a60391.png`, grey overworld minimap,
map-panel signature `e7f5`). Thirteen of its thirty ordinals are
overworld screens, and its deepest node by the section 2 metric (ordinal
13, directed distance 6) is outside the dungeon.

The entrance room's own door leads back out, the search takes it, and
part of the budget is then spent on screens that are not the target.
That is the defect the two changes below address. It is a fact about
where the search spends time, not a claim about Level 1.

---

#### Change 1 of 2: the one-way door

**Registered row, new.** It did not exist in the 2026-09-03 table and it
is stated here as a change to that table.

> A lineage whose room transition lands on a screen outside Level 1 is
> **ended at that transition**, and the state it landed on is **not
> archived as a cell**.

**The frame test is the one the receipts already use**, and it is the
whole of the rule:

* the status-bar label row (tile row 2 of the nametable) does **not**
  start with `LEVEL`, and
* the HUD map panel (tile rows 2 to 6, columns 2 to 11) hashes to
  **`e7f5`**, the grey overworld minimap.

Both conditions must hold. Neither half is sufficient, and the death
screens are the reason: a death inside Level 1 keeps the room's own
`LEVEL-1` label while the play area goes black (run 1 ordinal 6,
`frames/room_06_f0aa41eda0251f7e.png`), and the death menu carries its
own panel signature `5007` (the 2026-09-03 false positive,
`docs/receipts/zelda_l1/mint_pass4_sweep_death_excluded.json`). A panel
test alone would end lineages for dying inside the target area. A label
test alone would end them for standing in a cave, which also reads
`e7f5`. The conjunction fires on "outside the area" and on nothing else.

**Purity: STRICT, and unchanged.** The test reads two tile regions of
the 2 KB physical nametable VRAM, the same hardware surface room
identity is already hashed from, decoded with the tile table
`docs/receipts/zelda_l1/run2_registered/rooms_frame_test.py.txt` uses.
No RAM address participates. None of the ten quarantined `configs/zelda.yaml`
addresses appears in the adapter or in either profile
(`tests/test_zelda_l1_roomgraph.py::test_no_quarantined_address_survives_in_the_profile_or_the_adapter`),
and the purity engine scan is unmoved by this commit:

```
$ .venv/bin/python tests/purity_engine_scan.py | tail -1
99 site(s): 24 ENFORCED, 75 reported-only.
```

**What the rule does not touch.** Room identity adopts the destination
ordinal and the exit edge still commits, exactly as before. The room
graph therefore keeps recording that the door is there, and run 2's exit
telemetry stays measurable on run 3 for comparison. What ends is the
lineage, not the measurement. The rule is search policy, not a cell-key
or identity knob, so the registered room-identity `config_sha` does not
move:

```
$ .venv/bin/python -c "import sys, yaml; sys.path.insert(0, '.'); \
  from scripts.go_explore_solve import GenericGame; \
  print(GenericGame(yaml.safe_load(open('configs/zelda_l1_roomgraph_run3.yaml'))).room_fp_sha)"
f2783324
```

That is the value section 1 pins, so a run 3 ordinal means what a run 2
ordinal meant and the two runs can be compared at all.

**Where it lives, and how run 3 turns it on.** The rule is a profile
option, `solve.room_fp.one_way_door`, and it **defaults to off**:
`configs/zelda_l1_roomgraph.yaml` now declares the parameters with
`enabled: false`, which is inert everywhere downstream, so runs 1 and 2
are untouched by this commit
(`tests/test_zelda_l1_roomgraph.py::test_the_same_transition_ends_nothing_while_the_rule_is_off`).

Run 3 runs on **`configs/zelda_l1_roomgraph_run3.yaml`** (sha256
`abe94813efac98dc24940e864f36cc4f43e6a4f204cb5422c91de6aeb57828e8`),
which is that file with exactly one key flipped,
`solve.room_fp.one_way_door.enabled: true`. The file, not a flag, is the
record of what ran, and the two profiles cannot drift:
`test_the_run3_profile_differs_only_in_the_one_way_door_switch` parses
both and asserts the single difference. The solver prints the armed rule
at launch and writes `one_way_door_kills` into every `progress.jsonl`
row while it is armed, at zero as well, so "armed and never fired" and
"never armed" do not look the same in the telemetry.

**The two frame conditions, re-derived from the committed root rather
than quoted.** `tests/fixtures/roomgraph/zelda_l1_entrance_nt_fs4.npz`
(sha256 `1add939aa69cee22709756a74b66df9b53a9d6e8e34ecf0dbaf3aaed9c342b7e`)
is the nametable of the minted entrance state, captured by
`scripts/room_fp_calibrate.py capture` from
`docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin` at frame_skip
4; `zelda_l1_parent_east_fs4.npz` is the overworld screen the door sits
on:

```
$ .venv/bin/python -c "...nt_tile_row_text(nt, 2), nt_panel_signature(nt, (2,7), (2,12)), outside_target_area(nt, d)"
zelda_l1_entrance_nt_fs4   'LEVEL.1'  5152  False
zelda_l1_parent_east_fs4   ''         e7f5  True
```

(`.` is the tile table's character for a tile it does not name, here the
hyphen of `LEVEL-1`.) Those four values are the door receipt's own
committed numbers, re-derived by a different reader.

**Tests that hold the rule to its statement**, both revert-verified
(each fails when the rule is reverted, and passes when it is restored):

* `test_a_lineage_that_settles_on_an_overworld_frame_is_dropped`: a
  lineage settles in the captured entrance room, transitions to the
  captured overworld screen, and is ended there; the ordinal is still
  adopted and the exit edge is still staged.
* `test_a_lineage_that_settles_on_a_lit_level_1_room_is_kept`: the same
  lineage transitioning to a lit `LEVEL-1` room ends nothing.

Supporting: `test_the_rule_is_resolved_before_a_cell_can_be_banked` (the
door branch sits ahead of the `observe()` call that banks, which is what
makes "not archived" true rather than "archived and then abandoned"),
`test_a_death_inside_level_1_is_not_an_exit`,
`test_the_door_rule_is_not_an_identity_knob`, and six construction-time
validation cases.

**What the rule can cost, stated before the run.** If the dungeon's
deeper rooms are only reachable by leaving and re-entering the overworld
(run 2 recorded 16 lineages coming back in through one re-entry edge),
the rule removes that path and run 3 reaches fewer dungeon rooms than
run 2 did. That is a real possibility, it is the reason F6 below exists,
and it is registered now rather than explained afterwards.

---

#### Change 2 of 2: the clock is 120 minutes

**Registered row, was "60 minutes, one run, `--minutes 60`".** It is now
**120 minutes, one run, `--minutes 120`**.

The evidence for the change is run 2's own second half. Its last third
produced 13 of its 30 ordinals and both of its deepest frame-confirmed
dungeon rooms (ordinals 23 and 25), and its deepest ordinal, 13, landed
in the final minute. The room graph was still growing when the clock
ran out. Run 1's README predicted exactly this about run 2 ("the
40-minute run would have reported the room graph as finished; it was
not"), and the same sentence now applies to run 2.

Doubling rather than some other number: the cross-run elapsed floor is
`MIN_MEMBER_ELAPSED_S = 3600` (commit `f3c4d56`), and 120 minutes is the
smallest clock that clears it twice over, so a run 3 half-run reading is
still an admissible member.

---

#### The step ceiling, raised, and why that is not a third change

**The registration ties steps to minutes**, in the row itself. Section 6
justifies `--max-steps 6000000` as "the smoke measured ~827 steps/s at 4
workers, so 8 workers for 60 min lands well inside it and the ceiling
only bounds a runaway". The number is derived from the clock and its
stated job is to bound a runaway, not to bound this run.

So the ceiling is **raised proportionally, to 12,000,000**, and that is
arithmetic on a registered row rather than a new decision. At run 2's
measured rate:

```
5,341,104 steps / 3,601 s = 1,483 steps/s      (docs/receipts/zelda_l1/run2_registered/README.md)
1,483 steps/s x 7,200 s   = 10,679,242 steps   inside 12,000,000
6,000,000 steps           = 4,045 s            = 67.4 minutes
```

Leaving the ceiling at 6,000,000 would have stopped run 3 at about 67
minutes, which is a clock change wearing a step ceiling's clothes. The
raised ceiling keeps the row doing the job section 6 gave it.

---

#### Every other row of section 6, unchanged

| | |
|---|---|
| workers | **8** |
| seed | **1234** |
| archive resume | **none**. `--resume-archive` stays forbidden for this target. |
| hardware flags | **none** (the profile pins none, so the pool is stock; `hw_flags: []` in `roots.json` and `archive.stats.json` is the receipt run 2 produced) |
| repeats | **one**. A second run is a second registration. |
| root | section 9's minted entrance, sha256 `528dfbfd...`, verified before launch and the launcher aborts on a mismatch |
| ROM | `roms/Legend of Zelda, The (USA) (Rev A).nes`, sha256 `89232edf4f9b52e3cb872094bc78973de080befca2ddea893b6e936066514d4e` |
| metric | section 2, unchanged: distinct rooms and directed room-graph depth, both re-derived at adjudication from the run's own files |
| clear | section 3, unchanged: the T1 frame witness only. `solutions` stays a compile-time 0. |

No flag outside this table and section 8's required paths is passed, the
rule of run 2. `--item-sig-report` is **not** passed. `caffeinate -is`
wraps the process to stop idle sleep, is not a solver flag, and is named
here rather than left silent, as run 2 named it.

The registered command:

```
caffeinate -is .venv/bin/python scripts/go_explore_solve.py \
  --out <scratch>/run3 \
  --root-state docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin \
  --profile configs/zelda_l1_roomgraph_run3.yaml \
  --workers 8 --minutes 120 --seed 1234 --max-steps 12000000
```

---

#### The falsifiers, same thresholds, plus one

F1 to F5 are section 5 verbatim, thresholds unchanged. On a 120-minute
clock F1 has 120 samples to fire in rather than 60, and F4 is still read
at the end of the run on the end-of-run graph, which is the method runs
1 and 2 used.

* **F1, the room graph stops growing.** `rooms` unchanged for **15
  consecutive 60 s samples** while `steps` rises. Reported as "the
  room-graph frontier stalled at R rooms / depth D after T minutes",
  never as a statement about Level 1. (Both prior runs measured a
  longest flat run of **11**, four short of the threshold.)
* **F2, identity fragments.** `rooms` past **200**, or
  `room_cap_hits > 0`. Void as a room-graph measurement; the band is
  re-derived before any re-run.
* **F3, identity collapses.** `rooms <= 3` with `edges_pan + edges_fade`
  at 0 after 10 minutes. Also void, opposite direction.
* **F4, the graph is a line.** No ordinal with out-degree >= 2 after 30
  minutes.
* **F5, a candidate fails its checklist.** Any `solutions > 0` whose
  frame witness does not pass section 3 is VOID-unwitnessed, reported
  with the three PNG sha256s.
* **F6, new, and it falsifies the door rule rather than the run.** If
  run 3 reaches **fewer distinct lit `LEVEL-1` rooms at the 60-minute
  mark than run 2's 8**, the one-way door rule is **refuted for this
  target**: ending lineages at the door cost more dungeon rooms than
  staying inside bought, and the rule is reported as refuted and turned
  back off rather than kept for a later run.

  The count is method-matched to run 2 or it is not a comparison. Room
  ordinals are discovery-order ids that never renumber, so the reading
  is: the ordinals minted by the run's 60-minute sample which the
  end-of-run frame test (`rooms_frame_test.py`, unchanged) classifies as
  a lit `LEVEL-1` room. Run 2's value under that method is **8**, from
  both its minute-60 sample row and its end-of-run frame test.

  F6 is one-sided on purpose. More dungeon rooms than 8 does not confirm
  the rule, because a 120-minute run has twice the budget; only the
  60-minute mark is comparable at all, and even there the comparison is
  one measurement against one measurement.

---

#### A known gap in the solver, recorded before the run

Run 2 found it and its README states it: section 6 says the seed is
"**1234**, recorded in `roots.json`", and `roots.json` does not carry a
seed. Run 1's and run 2's `roots.json` are byte-identical, sha256
`efbb9943eeaed6a13905e3bf18c60a94287124882d035b58cea79d58cb656eaa` in
both, and two runs that differ in wall clock and flags cannot both be
described by one file that claims to record their parameters. Nothing in
`progress.jsonl`, `archive.stats.json` or the stdout log prints the seed
either.

This addendum does not fix the solver. Changing what the solver writes
into its own artifacts on the way into a registered run would change the
artifacts the adjudication reads, so the fix waits.

What run 3 does instead: **its launcher writes its own `seed.txt`**
beside the receipts, recording the seed it passed, the profile path and
sha256, the root sha256, the ROM sha256 and the full argv, and that file
is committed with the run. It is still the launcher's word rather than
the solver's, which is exactly the weakness named here, but it is a
written record made at launch instead of a sentence written afterwards.
The solver-side fix (write the seed into `roots.json`) stays where run 2
put it: in the solver, not in a report.

---

#### Artifacts run 3 must produce

Section 8's four, unchanged and required: `<out>/progress.jsonl`,
`<out>/room_index.json`, `<out>/archive.stats.json`, `<out>/roots.json`.
Plus, for this run: `seed.txt` (above), the launch script verbatim, the
pre-launch root hash check, and the analysis scripts as run. The
adjudication re-derives every number in section 2 from those files.
Nothing is quoted from this document.

---

#### What is unchanged

No compute has been spent on run 3. `rooms`, room-graph depth,
`edges_pan`, `edges_fade`, `warps_vetoed`, `one_way_door_kills` and
every other number are unmeasured, and `solutions` remains the
compile-time `0` the profile's `no_clear_predicate` string describes.
Sections 0 to 5, 7, 8 and 9 stand as registered. The only rows this
addendum moves are the two named at the top, and the step ceiling that
section 6 derives from one of them.
