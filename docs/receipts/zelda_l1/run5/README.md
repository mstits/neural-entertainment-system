# Zelda Level 1, registered run 5: the death arm on a seed it was not tuned on

**F8 fired. The death arm's effect did not replicate, and it is not carried
into any later run.** Run 5 reached **4** distinct at-rest screens among the
frame-confirmed lit `LEVEL-1` ordinals at 120 minutes, against a registered
threshold of **fewer than 5**. The margin is one screen. Run 4, with the arm,
on the seed the arm was diagnosed from, read 6. Run 3, without the arm, read
3. Run 5's 4 sits below the threshold and inside the gap.

**F9 did not fire, and it did not come close to helping either.** Run 5's
deepest frame-confirmed lit `LEVEL-1` room sits at directed distance **7**,
ordinal 16. The threshold was *below* 7, so F9 is not refuted by exactly zero.
Seven is run 3's value, measured without the arm at all. Run 4's was 9. F9 is
one-sided by registration, so not firing confirms nothing, and a margin of
zero against the no-arm baseline is not evidence that the arm bought depth.

Section 12 registered the consequence before the numbers existed: if F8 or F9
fires, the arm is refuted a second time, on the numbers the claim cites, and
it is done. F8 fired. **The death arm is refuted for this target on run 5's
own reading, and no later run enables it.**

Run 4's F7 verdict is untouched by this. It stood on its own reading, this
registration retired F7 rather than re-reading it, and nothing here restores,
softens or revisits it.

**F1 fired, hard.** The room graph sat flat at 8 rooms for **45 consecutive
60 s samples**, minute 1 to minute 46, against a threshold of 15, and flat
again at 16 rooms for 37 samples from minute 77 to 114. This is a statement
about where this search spent its budget. It is not a statement about Level 1.

Section 12 held exactly otherwise: 120 minutes, 8 workers, **seed 5678**, a
12,000,000 step ceiling, no archive resume, no hardware flags, one run, the
byte-identical run 4 profile, and no flag outside the registered table. Root
and profile both hash verified before launch. The registration copy that
travels with these receipts is `PREREG_2026-09-07.md` in this directory,
written before any run 5 compute.

34,431 cells, 19 room ordinals, depth 8 directed and 6 undirected, 3 pan and
22 fade edges, 10,395,160 steps at 1,444 steps/s. The run ended on its clock
at `elapsed_s` 7201, not on the step ceiling, with 1,604,840 steps of headroom.

**A load excursion cost this run roughly 5.8% of its steps, and it is stated
here rather than left in the timeline for someone to find.** See "The load
excursion" below.

No Triforce witness. `solutions` is the compile-time 0 this profile's
`no_clear_predicate` string describes, the `solutions/` directory is empty, so
no candidate existed, no frame witness could be produced, and nothing was
banked. The Mesen gate was never reached, let alone tested.

**EXHIBITION.** No claim moves. `README.md` and `CLAIMS.md` are untouched.

---

## What was run

```
caffeinate -is .venv/bin/python scripts/go_explore_solve.py \
  --out <scratch>/zelda-run5/out \
  --root-state docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin \
  --profile configs/zelda_l1_roomgraph_run4.yaml \
  --workers 8 --minutes 120 --seed 5678 --max-steps 12000000
```

`launch.sh.txt` is that launcher verbatim. `seed.txt` is the record it wrote
at launch, carrying the seed, the profile path and hash, the root hash, the
ROM hash, the solver hash, the repo commit and the full argv. `root_verify.txt`
is the pre-launch hash check, which the launcher aborts on.

| | |
|---|---|
| repo commit at launch | `c806792c8e323bcca75613601d79ca78cf799240` |
| root | `docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin`, sha256 `528dfbfdbd355980c1f7a2b2466b199cba41ba7539208ff29ee621ad83bc24f0` |
| profile | `configs/zelda_l1_roomgraph_run4.yaml`, sha256 `55bc17a0186959c163a99304d7e848910654f6c233af104d16c35e39c3aae771` |
| ROM | `roms/Legend of Zelda, The (USA) (Rev A).nes`, sha256 `89232edf4f9b52e3cb872094bc78973de080befca2ddea893b6e936066514d4e` |
| solver | `scripts/go_explore_solve.py`, sha256 `d3d4aaba8b97d95a978f8970a4885e0576434e611d7beac17ad534ca9fb699f6` |
| room identity `config_sha` | `f2783324`, the value section 1 pins, unmoved |
| wall clock | 2026-09-08T02:03:47Z to 2026-09-08T04:03:50Z, process exit 04:04:27Z |

The profile and the solver are the same bytes run 4 launched. The seed is the
only registered row that moved, and because the seed is a command-line
argument rather than a profile key, that claim is checkable by two hashes
rather than by a diff: the profile digest above is the value section 11
registered and section 12 re-measured, and the solver digest is the one run
4's `seed.txt` recorded.

The solver printed both armed arms at launch, which is what makes "armed" a
receipt rather than an assertion (`run5.stdout.log`):

```
[go_explore_solve] one-way door ARMED: a settle whose frame prints no 'LEVEL'
label on tile row 2 and whose map panel hashes to one of ['e7f5'] ends that
lineage and banks no cell. Room identity, the mask and the settle are
untouched (room_fp config_sha unchanged).
[go_explore_solve] one-way door SECOND ARM ARMED: a settle whose play area
(nametable rows 8 to 29 of both nametables) prints 'GAME OVER' ends that
lineage and banks no cell. The ordinal is still adopted and the edge still
commits.
```

`one_way_door_kills` and `death_kills` both appear on all 120 progress rows.
They are two counters and not one merged counter: the door ended **56**
lineages and the death arm ended **18,814**. Neither counter printed a zero on
this run. The first row, at `elapsed_s` 60, already reads 2 and 48.

## Section 2, re-derived

Every number below comes out of `adjudication.json`, which `adjudicate.py.txt`
produced from the run's own files. That script is byte-identical to run 1's
committed copy, sha256
`ef23fbfbb77781fc2367f97038b8d8779cb8fc7521221bffce5e1a96861d6e11`, so the
five runs are read by one method.

| | value |
|---|---|
| cells | 34,431 |
| rooms reported in `progress.jsonl` | 19 |
| rooms re-derived from `room_index.json` | 19 |
| depth, directed from root | 8 |
| depth, undirected from root | 6 |
| deepest ordinal, directed | 17, hash `eb103ae1d7992601` |
| ordinals reached from root, directed | 14 of 19 |
| unreachable from root, directed | 3, 5, 11, 12, 18 |
| edges | 3 pan, 22 fade, both matching the reported counts |
| warps vetoed | 22,076, matching the re-derived count |
| room edges committed / dropped | 48,518 / 0 |
| room cap hits | 0 |
| settle rejects | 836 |

Artifact hashes:

| file | sha256 |
|---|---|
| `progress.jsonl` | `2c79827d6059f799f346c606e5c6e0ce17f6d9b974c3a41aa166e5a2e0a39030` |
| `room_index.json` | `68a5ac5b941a657ec9145d0bef92c85e05794d59bc88520941338857bf716257` |
| `roots.json` | `efbb9943eeaed6a13905e3bf18c60a94287124882d035b58cea79d58cb656eaa` |
| `archive.pkl` (not committed, 733 MB) | `ae8c042836ed58009f54304f1ab01b534600e01b8b6bd16b65db1eabb8317774` |

## The 60-minute and 120-minute readings

The 60-minute ordinal set is frozen as a file, `room_index_min60.json`, taken
by `snap60.py.txt` ten seconds after the mark. `progress_min60.jsonl` is the
matching 60 rows. Both paths agree that 10 ordinals had been minted by minute
60.

| | at 60 min | at 120 min |
|---|---|---|
| cells | 22,782 | 34,431 |
| room ordinals | 10 (snapshot and progress row agree) | 19 |
| depth, directed | 5 | 8 |
| distinct lit `LEVEL-1` room ordinals, by the end-of-run frame test | **8** | **13** |
| **distinct at-rest screens (F1b, what the claim cites)** | **3** | **4** |
| deepest frame-confirmed lit `LEVEL-1` room | ordinal 9, distance 5 | ordinal 16, distance **7** |
| overworld ordinals | 0 | 0 |
| GAME OVER ordinals | 0 | 0 |
| lineages ended by the door | 17 | 56 |
| lineages ended by the death arm | 10,327 | 18,814 |

## F8, the falsifier that fired

> If run 5 reaches **fewer than 5** distinct at-rest screens among the
> frame-confirmed lit `LEVEL-1` ordinals at 120 minutes, the death arm's
> effect did not replicate on a seed it was not tuned on. It is reported as
> **refuted for this target** and is not carried into any later run.

`run5_report.py.txt` re-derives both anchors of that band from their own
committed receipts and **asserts each before it reports any run 5 number**:
run 3's 3 and run 4's 6 at the 120-minute mark, under the same
`rooms_frame_test.py` classification and the same both-corners-equal `bbox`
filter. A method that cannot reproduce the numbers the threshold was placed
between fails the script rather than producing an incomparable reading. Both
assertions passed. Both were also re-derived here by a second, independent
path, described under "Verification" below.

| | run 3, no arm | run 4, arm, tuned seed | run 5, arm, fresh seed |
|---|---|---|---|
| at-rest screens at 120 min | 3 | 6 | **4** |
| threshold | | | fewer than 5 |
| margin | | | **1 short. FIRED** |

Run 5's four screens, with the ordinals that render each:

| at-rest point | ordinals |
|---|---|
| `(0, -724)` | 0, 6, 8, 10, 15 |
| `(102, -724)` | 16 |
| `(256, -724)` | 2, 3 |
| `(0, -905)` | 9, 11 |

Three of those four points are ones run 3 also stood in at rest without the
arm. The fourth, `(102, -724)`, is a point neither run 3 nor run 4 ever stood
in, and it is stated here rather than dropped because it is the one thing run
5 found that the earlier runs did not.

> **FORWARD CORRECTION, 2026-09-08.** The paragraph above is left as
> written, and its central claim is wrong. `(102, -724)` is identity
> hash `383ddf95a5d7581b`. Run 3 already reached this node, at ordinal
> 17, bbox `[98, -724, 100, -724]`, 3 visits, and correctly excluded it
> from the F1b at-rest screen count as a moving bbox: `run5_report.json`'s
> own F1b block lists ordinal 17 in run 3's
> `ordinals_with_a_moving_bbox_excluded`. Run 5 admitted the same node,
> at ordinal 16, only because a single visit left its bbox degenerate,
> `[102, -724, 102, -724]`, 1 visit, which the unpatched filter reads as
> at-rest. It is not a new screen. It is the same node run 3 already
> threw out, screened in this time by a filter that cannot tell a real
> stop from a one-frame pass.
>
> Two consequences follow, both readable in the same committed
> `run5_report.json`. F8's at-rest count reads 3, not 4, once this
> point is dropped: still under the threshold of 5, so F8 still fired
> and the verdict does not move, but the margin is 2 short of the
> threshold, not 1 short. And F9's "margin 0, did not fire" is not two
> rooms landing on the same depth. It is one node, hash
> `383ddf95a5d7581b`, compared against itself: run 3's own deepest
> confirmed room, ordinal 17, distance 7, is this same node, and run 5
> reaches it again at ordinal 16. The F9 table above is correct on its
> numbers and wrong about what those numbers mean.

What run 5 did **not** reach is the row that carried run 4's advantage. Two of
run 4's six screens, `(0, -1086)` and `(256, -1086)`, sit on a coordinate row
beyond the frontier run 3 stalled at, and run 5 never stood at rest anywhere
on it. That is the effect failing to replicate, stated as coordinates rather
than as a score.

## F9, which did not fire, and what that is worth

> If run 5's deepest frame-confirmed lit `LEVEL-1` room sits at a directed
> distance from the root **below 7**, run 3's value without the arm, the death
> arm's effect on depth did not replicate.

| | run 3, no arm | run 4, arm, tuned seed | run 5, arm, fresh seed |
|---|---|---|---|
| deepest frame-confirmed lit `LEVEL-1` room | ordinal 17, distance **7** | ordinal 23, distance **9** | ordinal 16, distance **7** |
| margin to the threshold | | | **0. did not fire** |

F9 is one-sided by registration. Landing exactly on the threshold means the
run was not refuted on this reading, and it means nothing more than that. The
value it landed on is the value the run **without** the arm produced. Nothing
in these receipts should be read as F9 supporting the arm.

The deepest node in run 5's graph overall is ordinal 17, at distance 8, and it
carries no frame read. The deepest node that a frame test confirms as a lit
`LEVEL-1` room is ordinal 16 at distance 7. Those are two different numbers
and both are stated.

## The frame test

`rooms_frame_test.py.txt`, unchanged from run 1's committed copy, applied to
the frozen `exemplar_state` blobs the run recorded. Nametable VRAM and the RGB
frame only. No RAM address participates.

| | |
|---|---|
| ordinals in the index | 19 |
| exemplar blobs decoded | 25, with 1 unattributed |
| ordinals with a frame read | 13 |
| reading as a lit `LEVEL-1` room | **13** |
| reading as an overworld screen | **0** |
| reading as a GAME OVER screen | **0** |
| no frame read | 6 (ordinals 5, 7, 12, 14, 17, 18) |
| status label histogram | `LEVEL.1` on all 13 |
| map panel signature histogram | `5152` on all 13 |

Every ordinal this run read on the frame is a lit Level 1 room. The overworld
signature `e7f5` and the GAME OVER text appear nowhere in run 5's index, which
is the two arms doing their job stated as a measurement rather than as an
intention. That much did replicate on the fresh seed. It is not what F8 and F9
measure, and it does not change their verdicts.

Six ordinals carry no frame read. They count toward the 19 and toward the
depth of 8, and they do not count toward the 13. Nothing here claims they are
dungeon rooms. As in run 3 and unlike run 4, the deepest node in the graph is
one of them.

`exit_report.json`: 0 exit edges, 0 exit lineages, 0 re-entry edges, no edge
into an overworld ordinal, and no overworld ordinal exists to be first. The
search never left Level 1.

## Frame collisions

`frame_collisions.json`: 13 ordinals carry a frame and they render 11 distinct
frames. Two groups collide.

| group | ordinals | bytes differing / inside the identity mask |
|---|---|---|
| 1 | 0, 6 | 0-6: 746 / 746 |
| 2 | 8, 10 | 8-10: 610 / 356 |

Every differing byte falls in nametable 1, and in each pair at least some fall
inside the bytes the identity mask keeps. The ordinals are therefore distinct
by the registered identity and identical to the eye. This is a known property
of this identity and not a defect found here. It is also why F1b exists:
`rooms` counts 19 and the eye counts 4 at-rest screens.

## HUD inventory, read from nametable tiles

`hud_final.json` and the `inventory_events` block of `rooms_frame_test.json`,
both frame-derived and RAM-free. Two distinct inventory readings across the
run:

| reading | rupees | keys | bombs | B slot | A slot | ordinals |
|---|---|---|---|---|---|---|
| root | 0 | 0 | 0 | empty | empty | 13 |
| key pickup | 0 | **1** | 0 | empty | empty | 1 |

One inventory class differs from the root by `hud_inventory.py.txt`'s count,
and 1 per-ordinal reading differs from the root by the frame test's count. The
two scripts count different things and both numbers are stated rather than one
being picked. Run 4's figures under the same two scripts were 2 and 4, and run
3's were 2 and 6. Run 5 picked up a key and never a rupee.

Neither weapon slot ever filled on the nametable probe. That probe reads two
nametable tiles and cannot see sprites, and run 3's receipts carry a dated
forward-correction banner establishing that Link carries a sword drawn on the
sprite layer from the root state onward. The same limitation applies here and
the same correction stands: an empty A slot on this probe is not an unarmed
search.

## The falsifiers, with margins

| | threshold | measured | margin | fired |
|---|---|---|---|---|
| **F1, room graph stops growing** | 15 consecutive flat 60 s samples while steps rise | **45**, ending at `elapsed_s` 2760 | 30 past the threshold | **YES** |
| F2, identity fragments | rooms > 200, or any room cap hit | 19 rooms, 0 cap hits | 181 rooms of headroom | no |
| F3, identity collapses | rooms <= 3 and 0 edges after 10 min | 8 rooms, 9 edges | clear on both halves | no |
| F4, the graph is a line | no ordinal with out-degree >= 2 after 30 min | max out-degree 3, on 9 ordinals | clear | no |
| F5, unwitnessed clear | any `solutions` > 0 failing section 3 | `solutions` 0, a compile-time constant | no candidate existed | no |
| F6, the door rule costs dungeon rooms | fewer than run 2's 8 lit `LEVEL-1` rooms at 60 min | **8** | **0** | no |
| F6b, the death arm costs dungeon rooms | fewer than run 3's 8 lit `LEVEL-1` rooms at 60 min | **8** | **0** | no |
| **F8, the arm's screen count does not replicate** | fewer than **5** at-rest screens at 120 min | **4** | **1 short** | **YES** |
| F9, the arm's depth does not replicate | deepest frame-confirmed room below **7** | **7** | **0** | no |
| F7 | retired by section 12, not read on this run | | | n/a |

F6 and F6b both land on exactly 8 against exactly 8, as run 3 did against run
2. Both are one-sided, so a margin of zero refutes nothing and confirms
nothing.

### F1, and the shape of it

Run 5 is the second run in the series to fire F1, and it fired it harder than
run 3 did. The five longest flat runs:

| plateau | rooms | samples flat | window |
|---|---|---|---|
| longest | 8 | **45** | minute 1 to 46 |
| second | 16 | **37** | minute 77 to 114 |
| third | 9 | 12 | minute 47 to 59 |
| fourth | 15 | 6 | minute 70 to 76 |
| fifth | 18 | 4 | minute 115 to 119 |

Run 3 measured 38 and fired. Run 4 measured 13 and did not. Run 5's 45 is the
longest plateau in the series. The graph did nearly all its growing in a
twenty-minute burst between minute 60 and minute 80, going from 10 ordinals to
16, and added its last room at `elapsed_s` 7201, the final sample.

### F7 is retired, and was not read

Section 12 retired F7 rather than replacing it with a friendlier number on the
same reading, and registered no successor threshold on visits to a fixed
bounding box. `run5_report.py.txt` therefore does not compute a frontier-visit
count at all: the retirement is enforced in the script rather than promised in
prose. `falsifier_margins.F7_retired.read_on_run5` is `false` in
`run5_report.json`, and the entry states why.

Run 4's F7 verdict stands untouched. This run neither restores it nor softens
it.

## STALLED, both ways, at every five-minute sample

`samples.jsonl` carries 24 samples. The archive verdict is **ADVANCING** at
all 24, with `flat_windows` 0 against a `FROZEN_WINDOWS_MAX` of 12 and 10.40 M
steps against an `EFFORT_MIN_STEPS` of 250,000. The campaign-member reading is
below the `MIN_MEMBER_ELAPSED_S` floor of 3600 s for samples 1 through 12 and
above it from sample 13 (minute 65) on, so a run 5 half-run reading would have
been inadmissible and the full run is admissible.

The two readings disagree about nothing here, and they are recorded separately
because they measure different things: the archive verdict asks whether this
search is still finding cells, and the campaign reading asks whether the run
is long enough to count as a member at all.

Worth naming: the archive verdict reads ADVANCING at every sample while F1
fired on a 45-sample room plateau. Those do not contradict each other. The
archive kept banking cells throughout; what stopped growing was the room
graph. Two different things are being measured, and this run is the clearest
case in the series of one advancing while the other sits still.

The per-sample table is in `run5_report.json` under
`stalled_both_ways_per_5_minutes`, carrying cells, rooms, depth, both kill
counters and loadavg at each mark.

## Load, and the excursion

`loadavg_timeline.txt` records the 1, 5 and 15 minute averages before launch,
at launch, every 5 minutes for the whole run, and after. Sixteen logical
cores. 1.29 before, a working band of roughly 7.0 to 11.2 for most of the run,
2.93 after.

**One excursion, and it cost the run measurable work.** At 03:43:48Z, minute
100, the one-minute average read **39.80** against a working band under 11.2,
decaying back through 18.45 and 8.94 over the following ten minutes. The
solver's own telemetry shows the cost directly, in per-minute step deltas
against a median of 92,024:

| minute | steps in that minute |
|---|---|
| 95 | 86,336 |
| 96 | 62,960 |
| 97 | 27,208 |
| **98** | **5,440** |
| 99 | 19,056 |
| 100 | 12,232 |
| 101 | 33,216 |
| 105 | 59,944 |
| 109 | 92,848, recovered |

Summed against the median across minutes 96 to 108, the run lost **604,008
steps, 5.81% of its 10,395,160**. The cause was not identified and is not
guessed at here; nothing in the solver's own logs marks it, and it was not the
five-minute sampler, whose earlier ticks cost nothing like this.

**What it changes and what it does not.** The run still ended on its clock at
`elapsed_s` 7201 with 1,604,840 steps of ceiling headroom, so the registered
stopping condition is the one that fired and the ceiling never bound. The room
count sat at 16 for the whole window, inside the 37-sample plateau that was
already running from minute 77 to 114, so no room was minted or missed inside
it that the plateau does not already account for. F8 and F9 are read at the
120-minute mark from the end-of-run index, and 5.81% fewer steps is a real
reduction in the search effort behind those readings. This is stated as a
limitation of run 5, not as a reason to discount F8: the arm is being asked to
replicate, and a run that fell 5.81% short of its own step budget still
produced 13 lit rooms against run 3's 13 and reached the same depth run 3
reached.

## Verification

Every number here comes from run 5's own committed files, re-derived by the
committed scripts. Nothing is quoted from a report.

The two baselines F8 and F9 are placed between were each verified twice, by
two different methods:

1. `run5_report.py.txt` re-derives them with the same BFS and the same
   at-rest grouping it applies to run 5, and asserts each against the value
   section 12 registers before reporting anything. All six assertions passed
   at adjudication time.
2. Independently, before the run finished, the same four numbers were
   re-derived by a different algorithm entirely: Bellman-Ford style repeated
   edge relaxation over an edge list rather than a BFS from the root, and a
   `Counter` over stringified bbox corners rather than a dict-of-tuples
   grouping. Both paths agree:

```
run3: at-rest screens=3 (want 3), deepest lit ordinal=17 at distance=7 (want 7), MATCH=True
run4: at-rest screens=6 (want 6), deepest lit ordinal=23 at distance=9 (want 9), MATCH=True
```

The adjudication chain itself was also proved end to end at minute 6 of the
run, against a snapshot of the live index, so a broken decoder would have
surfaced then rather than at minute 120. Those pre-flight outputs are a
pipeline test and not a measurement; they were never staged, and every run 5
number in this directory comes from `analyze.sh.txt` run after the solver
exited on its own clock.

## The known gap, still open, and sharper than ever

Section 6 says the seed is "1234, recorded in `roots.json`". It is not. Run
5's `roots.json` is sha256
`efbb9943eeaed6a13905e3bf18c60a94287124882d035b58cea79d58cb656eaa`, which is
**byte-identical to run 1's, run 2's, run 3's and run 4's**. Five runs that
differ in wall clock, step ceiling, search policy and now seed all write one
identical file that claims to record their parameters.

Run 5's one registered change is exactly the parameter the solver does not
write down. `seed.txt` is the launcher's word, written at launch, and it is
the only in-artifact record this run has of the thing it was testing. That is
the weakness being named, not a defence against it. The solver-side fix,
writing the seed into `roots.json`, stays where run 2 put it, in the solver
and not in a report, and it is now five runs old.

## Limitations, stated rather than implied

1. `solutions` is a compile-time 0 under this profile. It must never be cited
   as "searched and found none". No clear predicate is wired for this target.
2. Six ordinals carry no frame read. They count toward the 19 and toward the
   depth of 8, and toward neither F8 nor F9.
3. F6, F6b, F8 and F9 are one-sided by registration. F9, F6 and F6b not firing
   confirms nothing about either rule, and F9 landed on the value the run
   without the arm produced.
4. Depth is directed distance in the room graph from the root ordinal. It is
   not a claim about the dungeon's floor plan, and 7 is not "7 rooms deep into
   Level 1".
5. The at-rest screen count is what the Level 1 claim cites, per section 11.
   Four screens is four screens, not four rooms of a floor plan.
6. Run 5 is one run on one new seed. Two seeds is not a distribution. This
   receipt says the arm's effect did not replicate on the one fresh seed it
   was tried on, which is what F8 was registered to be able to say, and it
   does not say the arm could never help on any seed.
7. The load excursion cost 5.81% of the run's steps. See that section.
8. The route to the door is declared knowledge, per section 9. The root buys a
   root, never a claim.
9. Section 7's four named limitations stand, and the A-slot probe cannot see
   sprites. See the HUD section and run 3's forward-correction banner.

## Gates

`gate_receipts_baseline.txt` is the pre-commit reading, taken on a clean tree
after the run finished and before anything was staged.
`gate_receipts_delta.txt` is the same gates re-read with these receipts
staged.

| gate | baseline | delta |
|---|---|---|
| zelda subset | 86 passed, 3 skipped | 86 passed, 3 skipped |
| claims subset | 14 passed | 14 passed |
| purity engine scan | 99 sites, 24 ENFORCED, 75 reported-only | 99 sites, 24 ENFORCED, 75 reported-only |
| `room_fp config_sha`, all three profiles | `f2783324` | `f2783324` |
| runs 1 to 4 receipts verify their own `SHA256SUMS` | 0 non-OK lines each | 0 non-OK lines each |

The delta is zero on all of them, which is the expected result: this commit
adds receipts and no code, so no test is added and no purity site moves. The
subsets are stated as baseline plus delta rather than as a bare number. The
`.py` and `.sh` files here are committed as `.txt` for exactly that reason,
following commit `5f209f4`.

`SHA256SUMS` covers every file in this directory and verifies clean with
`shasum -a 256 -c SHA256SUMS`.

## Purity

STRICT, and unmoved. Room identity is the masked hash of the 2 KB physical
nametable VRAM plus the two receipted coordinate bytes. Both arms decode tiles
from that same nametable surface. No RAM address participates in either arm,
no code moved for this run, and the purity engine scan reads 99 sites with 24
ENFORCED before and after.

## Files

The run's own four required artifacts: `progress.jsonl`, `room_index.json`,
`archive.stats.json`, `roots.json`. Plus `stasis.json`, the 60-minute
snapshots, `seed.txt`, `root_verify.txt`, `loadavg_timeline.txt`,
`samples.jsonl`, the 24 HUD samples, `run5.stdout.log`, the PNGs under
`frames/`, the analysis outputs, and every script as run, kept as `.txt` so
the purity scan reads receipts as receipts and not as running code.

`PREREG_2026-09-07.md` is section 12 of
`reports/macos-emulation-and-training/2026-09-03-resolve/ZELDA_L1_PREREG_2026-09-03.md`
in the personal_os repo, committed here before the run. The two differ in
exactly one paragraph, the cross-reference naming which copy is which; every
other line is byte-identical.

`archive.pkl` (733 MB) and `traces.pkl` (26 MB) are not committed. The
`archive.pkl` hash is recorded above and in `adjudication.json`.
