# Zelda Level 1, registered run 3: 120 minutes with the one-way door armed

Section 10 of the pre-registration held exactly. 120 minutes, 8 workers, seed
1234, a 12,000,000 step ceiling, no archive resume, no hardware flags, one
run, and no flag outside that table. Rooted at the minted door state, root and
profile both hash verified before launch. The registration copy that travels
with these receipts is `PREREG_ADDENDUM_2026-09-04.md` in this directory,
written before any run 3 compute.

40,471 cells, 19 room ordinals, depth 8 directed and 6 undirected, 3 pan and
24 fade edges, 11,059,680 steps at 1,536 steps/s. The run ended on its clock
at `elapsed_s` 7201, not on the step ceiling, with 940,320 steps of headroom.

**The door rule did the job it was registered to do.** Zero of run 3's 19
ordinals read as an overworld screen on the frame, against 13 of run 2's 30.
The search never left Level 1: `exit_report.json` records 0 exit edges and 0
exit lineages, where run 2 recorded 3 edges carrying 12 lineages out and 1
edge carrying 16 back in. The rule ended **30 lineages**, the first at
`elapsed_s` 180 and 9 of them by the 60-minute mark.

**F1 fired, on two separate plateaus.** The longest was 38 consecutive 60 s
samples flat at 17 rooms, from minute 76 to minute 114, against a registered
threshold of 15. An earlier plateau of 37 samples sat flat at 9 rooms from
minute 3 to minute 40. This is a statement about where this search spent its
budget and nothing else. It is not a statement about Level 1.

**F6 did not fire, by a margin of exactly zero.** Run 3 reached 8 distinct lit
`LEVEL-1` rooms at the 60-minute mark. Run 2 reached 8. The registered test is
*fewer than* 8, so the door rule is not refuted for this target. F6 is
one-sided by registration, so 8 against 8 does not confirm it either. What
the rule bought is visible only after the hour that F6 can read.

No Triforce witness. `solutions` is the compile-time 0 this profile's
`no_clear_predicate` string describes, the `solutions/` directory is empty, so
no candidate existed, no frame witness could be produced, and nothing was
banked.

**EXHIBITION.** No claim moves. `README.md` and `CLAIMS.md` are untouched.

---

## What was run

```
caffeinate -is .venv/bin/python scripts/go_explore_solve.py \
  --out <scratch>/run3/out \
  --root-state docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin \
  --profile configs/zelda_l1_roomgraph_run3.yaml \
  --workers 8 --minutes 120 --seed 1234 --max-steps 12000000
```

`launch.sh.txt` is that launcher verbatim. `seed.txt` is the record it wrote
at launch, carrying the seed, the profile path and hash, the root hash, the
ROM hash, the solver hash, the repo commit and the full argv. `root_verify.txt`
is the pre-launch hash check, which the launcher aborts on.

| | |
|---|---|
| repo commit | `72843da50882f82ce6b9e328803684161d57cb64` |
| root | `docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin`, sha256 `528dfbfdbd355980c1f7a2b2466b199cba41ba7539208ff29ee621ad83bc24f0` |
| profile | `configs/zelda_l1_roomgraph_run3.yaml`, sha256 `abe94813efac98dc24940e864f36cc4f43e6a4f204cb5422c91de6aeb57828e8` |
| ROM | `roms/Legend of Zelda, The (USA) (Rev A).nes`, sha256 `89232edf4f9b52e3cb872094bc78973de080befca2ddea893b6e936066514d4e` |
| solver | `scripts/go_explore_solve.py`, sha256 `5c52e0f303634168d1b56758b181170f6ca044aa21a4bbc31251006e0aad82b2` |
| room identity `config_sha` | `f2783324`, the value section 1 pins, unmoved |
| wall clock | 2026-09-04T11:40:59Z to 2026-09-04T13:41:10Z |

The solver printed the armed rule at launch, which is what makes "armed" a
receipt rather than an assertion (`run3.stdout.log`, line 4):

```
[go_explore_solve] one-way door ARMED: a settle whose frame prints no 'LEVEL'
label on tile row 2 and whose map panel hashes to one of ['e7f5'] ends that
lineage and banks no cell. Room identity, the mask and the settle are
untouched (room_fp config_sha unchanged).
```

`one_way_door_kills` appears on every one of the 120 progress rows, including
at 0 for the first two minutes, so "armed and never fired" and "never armed"
do not look the same in this telemetry.

## Section 2, re-derived

Every number below comes out of `adjudication.json`, which
`adjudicate.py.txt` produced from the run's own files. That script is
byte-identical to run 1's committed copy, sha256
`ef23fbfbb77781fc2367f97038b8d8779cb8fc7521221bffce5e1a96861d6e11`, so the
three runs are read by one method.

| | value |
|---|---|
| cells | 40,471 |
| rooms reported in `progress.jsonl` | 19 |
| rooms re-derived from `room_index.json` | 19 |
| depth, directed from root | 8 |
| depth, undirected from root | 6 |
| deepest ordinal, directed | 18, hash `eb103ae1d7992601` |
| ordinals reached from root, directed | 14 of 19 |
| unreachable from root, directed | 5, 6, 7, 12, 13 |
| edges | 3 pan, 24 fade, both matching the reported counts |
| warps vetoed | 17,435, matching the re-derived count |
| room edges committed / dropped | 53,441 / 0 |
| room cap hits | 0 |
| settle rejects | 22,238 |

Artifact hashes:

| file | sha256 |
|---|---|
| `progress.jsonl` | `c10e4a207a2669b9bc0978fa339c38077cd9b64d457dd2bd6138e222bc26c6f7` |
| `room_index.json` | `faf84310ca579d53a9989a7bb15f87249cfd2617834d98f55cb8e03bf741cee4` |
| `roots.json` | `efbb9943eeaed6a13905e3bf18c60a94287124882d035b58cea79d58cb656eaa` |
| `archive.pkl` (not committed, 862 MB) | `78d0f97cbadec026b5a93f6736c50d33e88bc0d06fdb5f344517cb7714b65fcf` |

## The 60-minute and 120-minute readings

The 60-minute ordinal set is frozen as a file, `room_index_min60.json`, taken
by `snap60.py.txt` ten seconds after the mark, so F6 reads a real file rather
than a remembered number. `progress_min60.jsonl` is the matching 60 rows. Both
paths agree that 12 ordinals had been minted by minute 60.

| | at 60 min | at 120 min |
|---|---|---|
| cells | 28,737 | 40,471 |
| room ordinals | 12 (snapshot and progress row agree) | 19 |
| depth, directed | 5 | 8 |
| distinct lit `LEVEL-1` rooms, by the end-of-run frame test | **8** | **13** |
| those ordinals | 0, 1, 2, 4, 5, 9, 10, 11 | 0, 1, 2, 4, 5, 9, 10, 11, 12, 14, 15, 16, 17 |
| overworld ordinals | 0 | 0 |
| lineages ended by the door | 9 | 30 |

## Run 3 against run 2, same method both sides

Run 2's numbers here are re-derived from run 2's own committed receipts by the
same scripts, not quoted from its README.

| | run 2 (60 min, no door) | run 3 (120 min, door armed) |
|---|---|---|
| room ordinals interned | 30 | 19 |
| ordinals reading as a lit `LEVEL-1` room | 8 | **13** |
| ordinals reading as an overworld screen | 13 | **0** |
| ordinals reading as a death screen | 4 | 2 |
| the search left the dungeon | yes, inside 3 minutes | **no** |
| distinct exit edges / lineages out | 3 / 12 | **0 / 0** |
| distinct re-entry edges / lineages in | 1 / 16 | 0 / 0 |
| depth, directed | 6 | 8 |
| deepest ordinal overall | 13, an overworld screen | 18, no frame read |
| **deepest frame-confirmed lit `LEVEL-1` room** | ordinal 25, distance **4** | ordinal 17, distance **7** |
| cells | 31,501 | 40,471 |
| steps | 5,341,104 at 1,483/s | 11,059,680 at 1,536/s |

The last row is the comparison that survives the caveats on either side. Run
2's deepest node was outside the dungeon; run 3's deepest node carries no
frame at all. The deepest node that a frame test confirms as a lit `LEVEL-1`
room sits at directed distance 4 in run 2 and 7 in run 3.

That is one measurement against one measurement, on different clocks. Run 3
had twice the budget, so it is not a controlled comparison and is not offered
as one.

## The frame test

`rooms_frame_test.py.txt`, unchanged from run 1's committed copy, applied to
the frozen `exemplar_state` blobs the run recorded. Nametable VRAM and the RGB
frame only. No RAM address participates.

| | |
|---|---|
| ordinals in the index | 19 |
| exemplar blobs decoded | 27, with 1 unattributed |
| ordinals with a frame read | 15 |
| reading as a lit `LEVEL-1` room | 13 |
| reading as an overworld screen | **0** |
| reading as a death screen | 2 (ordinals 6 and 13) |
| no frame read | 4 (ordinals 3, 7, 8, 18) |
| status label histogram | `LEVEL.1` on all 15 |
| map panel signature histogram | `5152` on all 15 |

Every ordinal this run read on the frame carries the Level 1 label and the
Level 1 map panel signature. The overworld signature `e7f5` appears nowhere in
run 3's index, which is the door rule's effect stated as a measurement.

Three of the four ordinals with no frame read (3, 8, 18) are reachable from
the root, and one of them is the deepest node in the graph. They are counted
in the 19 and in the depth of 8, and they are not counted in the 13. Nothing
here claims they are dungeon rooms.

## Frame collisions

`frame_collisions.json`: 15 ordinals carry a frame and they render 14 distinct
frames. One group collides, ordinals 0 and 4, differing in 746 nametable bytes
that all fall inside the bytes the room identity mask keeps. The two ordinals
are therefore distinct by the registered identity and identical to the eye,
which is a known property of this identity and not a defect found here.

## HUD inventory, read from nametable tiles

`hud_final.json` and the `inventory_events` block of `rooms_frame_test.json`,
both frame-derived and RAM-free. Three distinct inventory readings across the
run:

| reading | rupees | keys | bombs | B slot | A slot | edges |
|---|---|---|---|---|---|---|
| root | 0 | 0 | 0 | empty | empty | 17 |
| rupee pickup | **1** | 0 | 0 | empty | empty | 7 |
| key pickup | 0 | **1** | 0 | empty | empty | 3 |

Two inventory classes differ from the root by `hud_inventory.py.txt`'s count,
and 6 per-ordinal readings differ from the root by the frame test's count. The
two scripts count different things and both numbers are stated rather than one
being picked. Run 2's figures under the same two scripts were 2 and 3.

Neither weapon slot ever filled. No inventory reading in this run shows an
item in the B or A slot.

> **FORWARD CORRECTION, 2026-09-04.** The sentence above is left as
> written, and it is wrong about the A slot. The probe is right and the
> conclusion drawn from it is not: **Link carries a sword from the root
> state onward**, drawn on the SPRITE layer, and the nametable A-slot
> probe cannot see sprites.
>
> The probe reads two nametable tiles, row 4 column 19 and row 5 column
> 19 (`hud_inventory.py.txt`), and gets `0x24 0x24`, the blank tile, on
> every ordinal in this run (`rooms_frame_test.json`: the distinct
> `(a_slot, b_slot)` pair across all 15 read ordinals is `('2424',
> '2424')`). Those tiles genuinely are blank, so nothing about the
> nametable reading is in error.
>
> The committed frames of this run show the icon anyway. In the A box,
> nametable tile columns 18 to 20, tile rows 3 to 6 (frame x 144..167,
> y 24..55), **82 pixels are neither the black background nor the A
> box's own blue border**: 31 orange `(228,92,16)`, 30 white, 15 green
> `(184,248,24)` and 6 light orange `(252,160,68)`. The same 82-pixel
> shape appears in the GAME OVER palette on ordinal 6, as 31 grey
> `(124,124,124)`, 36 white and 15 light grey `(188,188,188)`.
> Identical in all four of:
>
> * `frames/root_entrance.png`, sha256 `61eaf0d996ad2d64272173e6c2f7f42559a52628517a26e16635a1ea03715e83`
> * `frames/room_00_2a04842fe82f81b7.png`, sha256 `718f68ec880749f68b659339a3da6a12c47ae91f21bcf3f4458cb718aefe0c5d`
> * `frames/room_12_a2e05e5e4597c922.png`, sha256 `79a1f42957bd7c7dd22ee119d8e7b62f7c87c9ae9fe232d3784f03b7ae5c1d98`
> * `frames/room_06_f0aa41eda0251f7e.png`, sha256 `3a2587414006568718b6807f4a2dcdc46ac2aefc68b5d2d14a4b9a2239770fb2`
>
> all four matching this directory's `SHA256SUMS`.
>
> Source of the finding: finding 4 (section 3.4) of the read-only
> diagnosis of this run,
> `reports/macos-emulation-and-training/2026-09-03-resolve/zelda-run/PLATEAU_DIAGNOSIS_2026-09-04.md`
> in the personal_os repo, which reports 192 non-background pixels over
> the pixel box x 147..164, y 27..52. The 82 above is the same icon
> re-counted over the whole tile box with the A box's blue border
> excluded; the boxes and the background definition differ, the icon
> does not.
>
> **What this changes:** any future reading of "the search is unarmed"
> is wrong. It does not move a number in this run: `a_slot` is not in
> the cell key, not in room identity and not in any falsifier, and the
> B slot really is empty on both readings.
>
> **What this banner does to this file's own hash.** This README before
> the banner is sha256
> `c499b5d00e10562ab174931d73efce6051e91a23ebe68bb51915470c54cfd6bf`,
> the value `SHA256SUMS` in this directory carried when run 3 was
> committed. `SHA256SUMS` is updated in the same commit as this banner
> to the post-banner digest; the pre-banner digest is stated here so the
> two versions of the file remain tellable apart from the receipts
> alone. No other line of this README, and no other file in this
> directory, is touched.

## The falsifiers, with margins

| | threshold | measured | margin | fired |
|---|---|---|---|---|
| F1, room graph stops growing | 15 consecutive flat 60 s samples while steps rise | **38**, ending at `elapsed_s` 6840; a second plateau of 37 ended at 2400 | 23 past the threshold | **YES** |
| F2, identity fragments | rooms > 200, or any room cap hit | 19 rooms, 0 cap hits | 181 rooms of headroom | no |
| F3, identity collapses | rooms <= 3 and 0 edges after 10 min | 9 rooms, 10 edges | clear on both halves | no |
| F4, the graph is a line | no ordinal with out-degree >= 2 after 30 min | max out-degree 3, on 9 ordinals | clear | no |
| F5, unwitnessed clear | any `solutions` > 0 failing section 3 | `solutions` 0, a compile-time constant | no candidate existed | no |
| F6, the door rule costs dungeon rooms | fewer than run 2's 8 lit `LEVEL-1` rooms at 60 min | **8** | **0** | no |

F1 is reported as registered, and the shape of it matters. Two plateaus break
the threshold, and the longest is the later one:

| plateau | rooms | samples flat | window |
|---|---|---|---|
| second, and the one F1 records | 17 | **38** | minute 76 to 114 |
| first | 9 | 37 | minute 3 to 40 |
| third | 10 | 10 | minute 41 to 51 |
| fourth | 11 | 6 | minute 52 to 58 |

Both prior runs measured a longest flat run of 11 against this threshold, so
run 3 is the first in the series where F1 fires. The plainest reading is that
ending lineages at the door left the search with fewer places to go, and the
first plateau at 9 rooms across 37 minutes is consistent with that. The second
plateau is not: it sits at the end of a run that then added two more rooms in
its final five minutes, at minute 115 and minute 117, which is the room graph
still growing when the clock ran out, the same thing run 2's receipts said
about run 2.

Neither reading is tested here. Run 3 changed three registered things at once
against run 2, the door rule, the clock and the step ceiling the clock
derives, and one run cannot separate them.

F6's margin of exactly 0 deserves stating twice. 8 against 8 is not "fewer
than 8", so the registered test does not fire and the rule is not refuted. It
is also not a comfortable pass, and the registration's own one-sidedness means
run 3 cannot be read as confirming the rule.

## STALLED, both ways, at every five-minute sample

`samples.jsonl` carries 24 samples. The archive verdict is **ADVANCING** at
all 24, with `flat_windows` 0 against a `FROZEN_WINDOWS_MAX` of 12 and 11.06 M
steps against an `EFFORT_MIN_STEPS` of 250,000. The campaign-member reading is
below the `MIN_MEMBER_ELAPSED_S` floor of 3600 s for samples 1 through 12 and
above it from sample 13 (minute 65) on, so a run 3 half-run reading would have
been inadmissible and the full run is admissible twice over.

The two readings disagree about nothing here, and they are recorded separately
because they measure different things: the archive verdict asks whether this
search is still finding cells, and the campaign reading asks whether the run
is long enough to count as a member at all.

The per-sample table is in `run3_report.json` under
`stalled_both_ways_per_5_minutes`, carrying cells, rooms, depth, door kills
and loadavg at each mark.

## Load

`loadavg_timeline.txt` records the 1, 5 and 15 minute averages before launch,
at launch, every 5 minutes for the whole run, and after. Sixteen logical
cores. 3.24 before, rising to a working band of roughly 9 to 10.6 for the
duration, 7.25 after. One excursion to 13.40 at minute 25, which is the
five-minute sampler and the HUD sampler landing on the same tick as the
solver's own flush.

## The known gap, still open

Section 6 says the seed is "1234, recorded in `roots.json`". It is not.
Run 3's `roots.json` is sha256
`efbb9943eeaed6a13905e3bf18c60a94287124882d035b58cea79d58cb656eaa`, which is
byte-identical to run 1's and run 2's. Three runs that differ in wall clock,
step ceiling and search policy cannot all be described by one file that claims
to record their parameters.

Run 3 did what the addendum registered it would do and no more: its launcher
wrote `seed.txt` at launch. That is still the launcher's word rather than the
solver's, which is exactly the weakness being named. The solver-side fix,
writing the seed into `roots.json`, stays where run 2 put it, in the solver
and not in a report.

## Limitations, stated rather than implied

1. `solutions` is a compile-time 0 under this profile. It must never be cited
   as "searched and found none". No clear predicate is wired for this target.
2. Four ordinals carry no frame read. They count toward 19 and toward the
   depth of 8, and they do not count toward the 13.
3. The deepest node in the graph, ordinal 18 at distance 8, is one of those
   four. The deepest node confirmed on the frame as a lit `LEVEL-1` room is
   ordinal 17 at distance 7.
4. Run 3 changed three registered things against run 2 at once: the door rule,
   the clock, and the step ceiling that the clock derives. No single-variable
   attribution is available from one run, and none is offered.
5. F6 is one-sided by registration. Not firing is not confirmation.
6. Depth is directed distance in the room graph from the root ordinal. It is
   not a claim about the dungeon's floor plan.
7. The route to the door is declared knowledge, per section 9. The root buys a
   root, never a claim.

## Gates

`gate_baseline.txt` is the pre-run reading, taken on a clean tree at commit
`72843da` before run 3 launched. `gate_delta.txt` is the same three gates
re-read with these receipts staged.

| gate | baseline | delta |
|---|---|---|
| zelda subset | 69 passed, 3 skipped | 69 passed, 3 skipped |
| claims subset | 14 passed | 14 passed |
| purity engine scan | 99 sites, 24 ENFORCED, 75 reported-only | 99 sites, 24 ENFORCED, 75 reported-only |

The delta is zero on all three, which is the expected result: this commit adds
receipts and no code, so no test is added and no purity site moves. The
`.py` files here are committed as `.txt` for exactly that reason, following
commit `5f209f4`.

`SHA256SUMS` covers every file in this directory and verifies clean with
`shasum -a 256 -c SHA256SUMS`.

## Files

The run's own four required artifacts: `progress.jsonl`, `room_index.json`,
`archive.stats.json`, `roots.json`. Plus `stasis.json`, the 60-minute
snapshots, `seed.txt`, `root_verify.txt`, `loadavg_timeline.txt`,
`samples.jsonl`, the 24 HUD samples, `run3.stdout.log`, 16 PNGs under
`frames/`, the analysis outputs, and every script as run, kept as `.txt` so
the purity scan reads receipts as receipts and not as running code.

`archive.pkl` (862 MB) and `traces.pkl` (32 MB) are not committed. The
`archive.pkl` hash is recorded above and in `adjudication.json`.
