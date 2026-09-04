# Zelda Level 1, registered run 4: 120 minutes with both terminal arms armed

**F7 fired. The death arm is refuted for this target and is turned back off**,
exactly as section 11 registered it would be if the arm bought no measurable
redirection toward the frontier. Run 4's summed `meta.visits` over the
ordinals whose `meta.bbox` is `[0,-905,0,-905]` is **740**, against a
registered threshold of **1,875**. The margin is 1,135 visits short.

Every other registered reading moved the other way, and both facts are stated
here because the registration is one-sided and the verdict is the
registration's, not the run's. Run 4 reached **25** distinct lit `LEVEL-1`
room ordinals against run 3's 13, **6** distinct at-rest screens against run
3's 3, and a deepest frame-confirmed lit `LEVEL-1` room at directed distance
**9** against run 3's 7. All 25 ordinals that carry a frame read as a lit
`LEVEL-1` room: **zero overworld screens and zero GAME OVER screens**, against
run 3's 0 and 2. F1 did not fire for the first time in the series.

None of that changes the verdict. F7 was registered before the run with a
threshold and a direction, it read the number it said it would read, and the
number came in under. The arm is not carried forward.

Section 11 of the pre-registration held otherwise exactly: 120 minutes, 8
workers, seed 1234, a 12,000,000 step ceiling, no archive resume, no hardware
flags, one run, and no flag outside that table. Rooted at the minted door
state, root and profile both hash verified before launch. The registration
copy that travels with these receipts is `PREREG_AMENDMENT_2026-09-04.md` in
this directory, written before any run 4 compute.

36,567 cells, 36 room ordinals, depth 9 directed and 6 undirected, 5 pan and
38 fade edges, 10,981,824 steps at 1,525 steps/s. The run ended on its clock
at `elapsed_s` 7201, not on the step ceiling, with 1,018,176 steps of headroom.

No Triforce witness. `solutions` is the compile-time 0 this profile's
`no_clear_predicate` string describes, the `solutions/` directory is empty, so
no candidate existed, no frame witness could be produced, and nothing was
banked.

**EXHIBITION.** No claim moves. `README.md` and `CLAIMS.md` are untouched.

---

## What was run

```
caffeinate -is .venv/bin/python scripts/go_explore_solve.py \
  --out <scratch>/run4/out \
  --root-state docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin \
  --profile configs/zelda_l1_roomgraph_run4.yaml \
  --workers 8 --minutes 120 --seed 1234 --max-steps 12000000
```

`launch.sh.txt` is that launcher verbatim. `seed.txt` is the record it wrote
at launch, carrying the seed, the profile path and hash, the root hash, the
ROM hash, the solver hash, the repo commit and the full argv. `root_verify.txt`
is the pre-launch hash check, which the launcher aborts on.

| | |
|---|---|
| repo commit at launch | `60e4a13cef6b775e64ab7f97f2308decfcdaaefe` |
| root | `docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin`, sha256 `528dfbfdbd355980c1f7a2b2466b199cba41ba7539208ff29ee621ad83bc24f0` |
| profile | `configs/zelda_l1_roomgraph_run4.yaml`, sha256 `55bc17a0186959c163a99304d7e848910654f6c233af104d16c35e39c3aae771` |
| ROM | `roms/Legend of Zelda, The (USA) (Rev A).nes`, sha256 `89232edf4f9b52e3cb872094bc78973de080befca2ddea893b6e936066514d4e` |
| solver | `scripts/go_explore_solve.py`, sha256 `d3d4aaba8b97d95a978f8970a4885e0576434e611d7beac17ad534ca9fb699f6` |
| room identity `config_sha` | `f2783324`, the value section 1 pins, unmoved |
| wall clock | 2026-09-04T14:56:40Z to 2026-09-04T16:56:44Z |

**A commit landed on `main` while run 4 was running, and it is named here
rather than left silent.** `d57ab6f` ("attended time is human minutes, never
the block's own clock") was committed at roughly minute 60 of the run. It
touches `CLAIMS.md`, `docs/proposals/FORGE_SPEC_2026-09-01.md`,
`src/forge/block.py`, `src/forge/loop.py` and `tests/test_forge_block.py`, and
nothing on run 4's path:

```
$ git diff --name-only 60e4a13..d57ab6f -- scripts/go_explore_solve.py \
    configs/zelda_l1_roomgraph_run4.yaml configs/zelda_l1_roomgraph.yaml \
    "roms/Legend of Zelda, The (USA) (Rev A).nes" \
    docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin \
    src/forge/stall.py nes_core/
                                     # empty: none of them changed
```

Re-hashed after the run, the solver, the profile, the root and the ROM are
byte-identical to the four digests `seed.txt` recorded at launch. Run 4 ran at
`60e4a13`; this receipts commit sits on top of `d57ab6f`.

The solver printed both armed arms at launch, which is what makes "armed" a
receipt rather than an assertion (`run4.stdout.log`, lines 4 and 5):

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

`one_way_door_kills` and `death_kills` both appear on every one of the 120
progress rows. They are two counters and not one merged counter, which is what
lets the two arms be read apart: the door ended **54** lineages and the death
arm ended **19,392**.

The "written at zero as well" property is visible in this run for the door
counter and not for the death counter. `one_way_door_kills` reads 0 on the
first three rows and first moves at `elapsed_s` 240; `death_kills` already
reads 40 on the first row, at `elapsed_s` 60, so this run never printed a zero
for it. That the field would be written at zero is held by
`test_death_kills_is_written_on_every_progress_row_including_zero`, not by
these receipts, and the distinction is stated rather than blurred.

## Section 2, re-derived

Every number below comes out of `adjudication.json`, which
`adjudicate.py.txt` produced from the run's own files. That script is
byte-identical to run 1's committed copy, sha256
`ef23fbfbb77781fc2367f97038b8d8779cb8fc7521221bffce5e1a96861d6e11`, so the
four runs are read by one method.

| | value |
|---|---|
| cells | 36,567 |
| rooms reported in `progress.jsonl` | 36 |
| rooms re-derived from `room_index.json` | 36 |
| depth, directed from root | 9 |
| depth, undirected from root | 6 |
| deepest ordinal, directed | 23, hash `b1bbf3264d8def8e` |
| ordinals reached from root, directed | 23 of 36 |
| unreachable from root, directed | 5, 6, 11, 12, 16, 18, 21, 24, 27, 32, 33, 34, 35 |
| edges | 5 pan, 38 fade, both matching the reported counts |
| warps vetoed | 24,880, matching the re-derived count |
| room edges committed / dropped | 50,125 / 0 |
| room cap hits | 0 |
| settle rejects | 661 |

Artifact hashes:

| file | sha256 |
|---|---|
| `progress.jsonl` | `dd5ad31a50aaa6103cc368b4b2f455183769a162607d72dc13c211ad087c3010` |
| `room_index.json` | `b8b283b7e50a937a2160ce1785608ed3a1c6ece21ec2f4cb317b2df8f0e0173d` |
| `roots.json` | `efbb9943eeaed6a13905e3bf18c60a94287124882d035b58cea79d58cb656eaa` |
| `archive.pkl` (not committed, 743 MB) | `1ad5cc11454ae215c344f9680c0ce6d8ae349cf0bee1de73ab19f4c70bb7537b` |

## The 60-minute and 120-minute readings

The 60-minute ordinal set is frozen as a file, `room_index_min60.json`, taken
by `snap60.py.txt` ten seconds after the mark, so F6 and F6b read a real file
rather than a remembered number. `progress_min60.jsonl` is the matching 60
rows. Both paths agree that 13 ordinals had been minted by minute 60.

| | at 60 min | at 120 min |
|---|---|---|
| cells | 23,358 | 36,567 |
| room ordinals | 13 (snapshot and progress row agree) | 36 |
| depth, directed | 6 | 9 |
| distinct lit `LEVEL-1` room ordinals, by the end-of-run frame test | **9** | **25** |
| **distinct at-rest screens (F1b, what the claim cites)** | **3** | **6** |
| deepest frame-confirmed lit `LEVEL-1` room | ordinal 10, distance 6 | ordinal 23, distance **9** |
| overworld ordinals | 0 | 0 |
| GAME OVER ordinals | 0 | 0 |
| lineages ended by the door | 20 | 54 |
| lineages ended by the death arm | 9,865 | 19,392 |

## F1b, the metric the claim now cites

Section 11 moved the Level 1 claim off the ordinal count and onto the count of
distinct at-rest screens among the frame-confirmed lit `LEVEL-1` ordinals. An
ordinal's `meta.bbox` is the coordinate box the run stood in while that
ordinal was the settled room; a box whose two corners are equal is an at-rest
reading. F1b counts the distinct such points.

`run4_report.py.txt` re-derives run 3's value under exactly this method from
run 3's own committed receipts and **asserts it equals the 3 section 11
registers**, at both marks, before it reports any run 4 number. A method that
does not reproduce the baseline fails the script rather than producing an
incomparable number.

| | run 3 | run 4 |
|---|---|---|
| at-rest screens at 60 min | 3 | **3** |
| at-rest screens at 120 min | 3 | **6** |
| room ordinals at 120 min | 19 | 36 |
| ordinals excluded as mid-motion | 4 | 8 |
| distinct `bbox` unfiltered, for audit | 7 | 14 |

Run 4's six screens, with the ordinals that render each:

| at-rest point | ordinals |
|---|---|
| `(0, -724)` | 0, 4, 8, 10, 22, 23 |
| `(256, -724)` | 2, 5, 14, 16 |
| `(-256, -724)` | 30 |
| `(0, -905)` | 11, 25, 27 |
| `(0, -1086)` | 17, 18 |
| `(256, -1086)` | 33 |

Three of the six are rows run 3 never stood in at rest: `(-256, -724)`,
`(0, -1086)` and `(256, -1086)`. The last two are a coordinate row beyond the
frontier that run 3 stalled at.

## Run 4 against run 3, same method both sides

Run 3's numbers here are re-derived from run 3's own committed receipts by the
same scripts, not quoted from its README.

| | run 3 (door only) | run 4 (door + death arm) |
|---|---|---|
| room ordinals interned | 19 | 36 |
| ordinals with a frame read | 15 | 25 |
| ordinals reading as a lit `LEVEL-1` room | 13 | **25** |
| ordinals reading as an overworld screen | 0 | **0** |
| ordinals reading as a GAME OVER screen | 2 | **0** |
| **distinct at-rest screens (F1b)** | 3 | **6** |
| depth, directed | 8 | 9 |
| deepest ordinal overall | 18, no frame read | 23, **a lit `LEVEL-1` room** |
| **deepest frame-confirmed lit `LEVEL-1` room** | ordinal 17, distance **7** | ordinal 23, distance **9** |
| frontier visits at `(0,-905)` | 375 | 740 |
| cells | 40,471 | 36,567 |
| steps | 11,059,680 at 1,536/s | 10,981,824 at 1,525/s |
| lineages ended, door / death | 30 / n/a | 54 / 19,392 |
| longest flat run of 60 s samples (F1) | 38, fired | 13, did not fire |

Both runs had the same clock, the same seed, the same workers, the same
ceiling and the same root. Run 4 changed exactly one registered thing against
run 3, which is what makes this table a comparison rather than a story.

Run 4 banked **fewer** cells than run 3 while reaching almost twice the
frame-confirmed rooms. That is the arm doing what it was written to do: the
23.63% of run 3's room visits that sat on the two GAME OVER ordinals and the
out-degree-0 screen after them are not in run 4's archive at all, because
those lineages ended before `observe()` could bank them.

## The frame test

`rooms_frame_test.py.txt`, unchanged from run 1's committed copy, applied to
the frozen `exemplar_state` blobs the run recorded. Nametable VRAM and the RGB
frame only. No RAM address participates.

| | |
|---|---|
| ordinals in the index | 36 |
| exemplar blobs decoded | 43, with 2 unattributed |
| ordinals with a frame read | 25 |
| reading as a lit `LEVEL-1` room | **25** |
| reading as an overworld screen | **0** |
| reading as a GAME OVER screen | **0** |
| no frame read | 11 (ordinals 3, 6, 7, 12, 20, 21, 24, 29, 32, 34, 35) |
| status label histogram | `LEVEL.1` on all 25 |
| map panel signature histogram | `5152` on all 25 |

Every ordinal this run read on the frame is a lit Level 1 room. The overworld
signature `e7f5` and the GAME OVER text appear nowhere in run 4's index, which
is the two arms' effect stated as a measurement rather than as an intention.

Eleven ordinals carry no frame read. They count toward the 36 and toward the
depth of 9, and they do not count toward the 25. Nothing here claims they are
dungeon rooms. Unlike run 3, the deepest node in the graph is **not** one of
them: ordinal 23 carries a frame and reads as a lit `LEVEL-1` room, so run 4's
graph depth and its deepest confirmed room are the same node.

`exit_report.json`: 0 exit edges, 0 exit lineages, 0 re-entry edges, no edge
into an overworld ordinal, and no overworld ordinal exists to be first. The
search never left Level 1.

## Frame collisions

`frame_collisions.json`: 25 ordinals carry a frame and they render 21 distinct
frames. Two groups collide.

| group | ordinals | adjacent pairs, bytes differing / inside the identity mask |
|---|---|---|
| 1 | 0, 4 | 0-4: 746 / 746 |
| 2 | 8, 10, 22, 23 | 8-10: 610 / 356; 10-22: 608 / 354; 22-23: 270 / 16 |

Every differing byte falls in nametable 1, and in each pair at least some of
them fall inside the bytes the identity mask keeps. The ordinals are therefore
distinct by the registered identity and identical to the eye, which is a known
property of this identity and not a defect found here. It is also why F1b
exists: `rooms` counts 36 and the eye counts 6 at-rest screens.

## HUD inventory, read from nametable tiles

`hud_final.json` and the `inventory_events` block of `rooms_frame_test.json`,
both frame-derived and RAM-free. Three distinct inventory readings across the
run:

| reading | rupees | keys | bombs | B slot | A slot | ordinals |
|---|---|---|---|---|---|---|
| root | 0 | 0 | 0 | empty | empty | 23 |
| key pickup | 0 | **1** | 0 | empty | empty | 1 |
| rupee pickup | **2** | 0 | 0 | empty | empty | 3 |

Two inventory classes differ from the root by `hud_inventory.py.txt`'s count,
and 4 per-ordinal readings differ from the root by the frame test's count. The
two scripts count different things and both numbers are stated rather than one
being picked. Run 3's figures under the same two scripts were 2 and 6, and its
rupee reading was 1 where run 4's is 2.

Neither weapon slot ever filled on the nametable probe. That probe reads two
nametable tiles and cannot see sprites, and run 3's receipts carry a dated
forward-correction banner establishing that Link carries a sword drawn on the
sprite layer from the root state onward. The same limitation applies here and
the same correction stands: an empty A slot on this probe is not an unarmed
search.

## The falsifiers, with margins

| | threshold | measured | margin | fired |
|---|---|---|---|---|
| F1, room graph stops growing | 15 consecutive flat 60 s samples while steps rise | **13**, ending at `elapsed_s` 1020 | 2 short | no |
| F2, identity fragments | rooms > 200, or any room cap hit | 36 rooms, 0 cap hits | 164 rooms of headroom | no |
| F3, identity collapses | rooms <= 3 and 0 edges after 10 min | 8 rooms, 9 edges | clear on both halves | no |
| F4, the graph is a line | no ordinal with out-degree >= 2 after 30 min | max out-degree 4, on 13 ordinals | clear | no |
| F5, unwitnessed clear | any `solutions` > 0 failing section 3 | `solutions` 0, a compile-time constant | no candidate existed | no |
| F6, the door rule costs dungeon rooms | fewer than run 2's 8 lit `LEVEL-1` rooms at 60 min | **9** | +1 | no |
| F6b, the death arm costs dungeon rooms | fewer than run 3's 8 lit `LEVEL-1` rooms at 60 min | **9** | +1 | no |
| **F7, the death arm buys no redirection** | frontier visits at `(0,-905)` below **1,875** | **740** | **1,135 short** | **YES** |

### F7, stated as registered

> If run 4's summed `meta.visits` over the ordinals whose `meta.bbox` equals
> `[0,-905,0,-905]` does not reach at least 1,875, five times run 3's 375, the
> death arm bought no measurable redirection toward the frontier. It is
> reported as **refuted for this target** and **turned back off** rather than
> kept for a later run.

Run 3: ordinals 10, 12 and 13, 375 visits. Run 4: ordinals 11, 12, 25, 27 and
32, **740 visits**. That is 1.97x, against a registered 5x. **F7 fires. The
death arm is refuted for this target and turned back off.**

Turned back off is already the state of every profile but one. Neither
`configs/zelda_l1_roomgraph.yaml` nor `configs/zelda_l1_roomgraph_run3.yaml`
declares the `game_over` block and absence means off;
`configs/zelda_l1_roomgraph_run4.yaml` is the immutable record of what run 4
ran and is not edited. No later run enables the arm.

### What F7 measured, and what it did not

This is an observation, not an appeal. The verdict above stands.

F7 counts visits **to** one coordinate point, the room run 3 stopped at. Run 4
did not pile up visits there; it went past it. Three of run 4's six at-rest
screens are points run 3 never stood in, two of them on a coordinate row
beyond `(0,-905)`, and the deepest frame-confirmed room moved from distance 7
to distance 9. A one-sided threshold on visits to a specific room cannot
distinguish "the search still cannot get there" from "the search got there and
kept going", and run 4's other registered readings say it is the second.

That distinction was available to be registered and was not. Writing F7 as
visits to a fixed bbox was the choice made before the run, with the numbers
unknown, which is the whole point of registering it; changing the reading now
that the numbers are known would make it worthless. Any successor rule is a
new registration with its own threshold, on its own run.

### F1, which did not fire

Run 4 is the first in the series where the room graph never plateaued past the
threshold. The four longest flat runs:

| plateau | rooms | samples flat | window |
|---|---|---|---|
| longest | 11 | **13** | minute 31 to 44 |
| joint longest | 8 | **13** | minute 4 to 17 |
| third | 26 | 11 | minute 83 to 94 |
| fourth | 13 | 10 | minute 51 to 61 |

Run 3 measured 38 here and fired. Runs 1 and 2 measured 11. Run 4's 13 is two
samples short of the threshold, and the run added its final room at minute 118.

## STALLED, both ways, at every five-minute sample

`samples.jsonl` carries 24 samples. The archive verdict is **ADVANCING** at
all 24, with `flat_windows` 0 against a `FROZEN_WINDOWS_MAX` of 12 and 10.98 M
steps against an `EFFORT_MIN_STEPS` of 250,000. The campaign-member reading is
below the `MIN_MEMBER_ELAPSED_S` floor of 3600 s for samples 1 through 12 and
above it from sample 13 (minute 65) on, so a run 4 half-run reading would have
been inadmissible and the full run is admissible twice over.

The two readings disagree about nothing here, and they are recorded separately
because they measure different things: the archive verdict asks whether this
search is still finding cells, and the campaign reading asks whether the run
is long enough to count as a member at all.

The per-sample table is in `run4_report.json` under
`stalled_both_ways_per_5_minutes`, carrying cells, rooms, depth, both kill
counters and loadavg at each mark.

## Load

`loadavg_timeline.txt` records the 1, 5 and 15 minute averages before launch,
at launch, every 5 minutes for the whole run, and after. Sixteen logical
cores. 2.23 before, rising to a working band of roughly 7.6 to 11 for the
duration, 6.46 after. Two excursions, 12.24 at minute 30 and 14.06 at minute
75, which is the five-minute sampler and the HUD sampler landing on the same
tick as the solver's own flush, the same shape run 3's timeline shows at
minute 25.

## The known gap, still open

Section 6 says the seed is "1234, recorded in `roots.json`". It is not.
Run 4's `roots.json` is sha256
`efbb9943eeaed6a13905e3bf18c60a94287124882d035b58cea79d58cb656eaa`, which is
byte-identical to run 1's, run 2's and run 3's. Four runs that differ in wall
clock, step ceiling and search policy cannot all be described by one file that
claims to record their parameters.

Run 4 did what the amendment registered it would do and no more: its launcher
wrote `seed.txt` at launch. That is still the launcher's word rather than the
solver's, which is exactly the weakness being named. The solver-side fix,
writing the seed into `roots.json`, stays where run 2 put it, in the solver
and not in a report, and is now four runs old.

## Limitations, stated rather than implied

1. `solutions` is a compile-time 0 under this profile. It must never be cited
   as "searched and found none". No clear predicate is wired for this target.
2. Eleven ordinals carry no frame read. They count toward 36 and toward the
   depth of 9, and they do not count toward the 25.
3. F6, F6b and F7 are one-sided by registration. F6 and F6b not firing is not
   confirmation of either rule, and F7 firing is a refutation of the death arm
   on the reading F7 defines, not a measurement that the arm cost anything.
4. Depth is directed distance in the room graph from the root ordinal. It is
   not a claim about the dungeon's floor plan, and 9 is not "9 rooms deep into
   Level 1".
5. The at-rest screen count is what the Level 1 claim cites, per section 11.
   Six screens is six screens, not six rooms of a floor plan.
6. Run 4 is one run. Against run 3 it is a single-variable comparison on an
   identical clock, seed, worker count, ceiling and root, and it is still one
   run against one run.
7. The route to the door is declared knowledge, per section 9. The root buys a
   root, never a claim.
8. The A-slot probe cannot see sprites. See the HUD section and run 3's
   forward-correction banner.

## Gates

`gate_receipts_baseline.txt` is the pre-commit reading, taken on a clean tree
after the run finished and before anything was staged.
`gate_receipts_delta.txt` is the same gates re-read with these receipts
staged. The two files the implementation commit left in this directory,
`gate_baseline.txt` and `gate_delta.txt`, are that commit's gates and are not
touched.

| gate | baseline | delta |
|---|---|---|
| zelda subset | 86 passed, 3 skipped | 86 passed, 3 skipped |
| claims subset | 14 passed | 14 passed |
| purity engine scan | 99 sites, 24 ENFORCED, 75 reported-only | 99 sites, 24 ENFORCED, 75 reported-only |
| `room_fp config_sha`, all three profiles | `f2783324` | `f2783324` |
| runs 1, 2, 3 receipts verify their own `SHA256SUMS` | 0 non-OK lines each | 0 non-OK lines each |

The delta is zero on all of them, which is the expected result: this commit
adds receipts and no code, so no test is added and no purity site moves. The
`.py` and `.sh` files here are committed as `.txt` for exactly that reason,
following commit `5f209f4`.

`SHA256SUMS` covers every file in this directory and verifies clean with
`shasum -a 256 -c SHA256SUMS`.

## Purity

STRICT, and unmoved. Room identity is the masked hash of the 2 KB physical
nametable VRAM plus the two receipted coordinate bytes. The death arm decodes
tiles from that same nametable surface, as the door arm does. No RAM address
participates in either arm, and the purity engine scan reads 99 sites with 24
ENFORCED before and after, as it did across the implementing commit.

## Files

The run's own four required artifacts: `progress.jsonl`, `room_index.json`,
`archive.stats.json`, `roots.json`. Plus `stasis.json`, the 60-minute
snapshots, `seed.txt`, `root_verify.txt`, `loadavg_timeline.txt`,
`samples.jsonl`, the 24 HUD samples, `run4.stdout.log`, the PNGs under
`frames/`, the analysis outputs, and every script as run, kept as `.txt` so
the purity scan reads receipts as receipts and not as running code.

`archive.pkl` (743 MB) and `traces.pkl` (28 MB) are not committed. The
`archive.pkl` hash is recorded above and in `adjudication.json`.
