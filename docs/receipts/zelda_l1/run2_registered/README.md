# Zelda Level 1: the registered 60-minute run, 2026-09-04

**This is the run section 6 of `ZELDA_L1_PREREG_2026-09-03.md` registers.**
Every row of that table was held: 60 minutes wall clock, 8 workers, seed
1234, `--max-steps 6000000`, no `--resume-archive`, no hardware flags, one
run. No flag outside that table was passed. The 40-minute run at `89f822b`
(`../run1/`) added `--item-sig-report` and said in its own README that it was
not this run; it still is not, and it is used here only as a comparison.

Ledger line: **EXHIBITION**. No claim moves. `README.md` and `CLAIMS.md` are
untouched by this commit. The route to the door this run is rooted at came
from outside the measurement and is declared knowledge
(`../door/PREREG_ADDENDUM_2026-09-04.md`), so it buys a root and never a
claim.

## The headline, in the run's own numbers

| | |
|---|---|
| root | `../door/zelda_l1_entrance.state.bin`, sha256 `528dfbfdbd355980c1f7a2b2466b199cba41ba7539208ff29ee621ad83bc24f0`, verified before launch (`root_verify.txt`) |
| ROM | `roms/Legend of Zelda, The (USA) (Rev A).nes`, sha256 `89232edf4f9b52e3cb872094bc78973de080befca2ddea893b6e936066514d4e` |
| profile | `configs/zelda_l1_roomgraph.yaml`, `room_fp` config_sha `f2783324`, re-derived by the run and printed at launch (`run2.stdout.log` line 3) |
| wall clock | 3,601 s of a 3,600 s budget, 60 rows at the 60 s cadence |
| cells | **31,501** |
| room ordinals interned | **30** |
| room-graph depth from the entrance | **6** directed, **7** undirected |
| edges | 10 pan, 26 fade, 10,409 warp settles vetoed |
| steps | 5,341,104 at 1,483 steps/s, inside the 6,000,000 ceiling |
| solutions | **0**, and that 0 is a compile-time constant, not a search result |
| Triforce | **not witnessed**, see "The Triforce was not witnessed" below |

`rooms` reported in `progress.jsonl` (30) equals `rooms` re-derived by
counting `hashes` in `room_index.json` (30). `edges_pan` and `edges_fade`
reported (10, 26) equal the same two counts re-derived by walking `adj`
(10, 26). `warps_vetoed` (10,409) equals `room_index.json`'s own
`warp_count`. Nothing above is quoted from the pre-registration.

Machine: 16 logical cores. Loadavg `2.77 3.37 5.56` before and at launch,
`18.13 10.12 7.90` at the first five-minute mark, then between 9.57 and 11.81
for the rest of the hour, and `4.01 7.82 9.38` about two minutes after the
solver exited. Full timeline at 5-minute cadence in `loadavg_timeline.txt`.
The solver held 668% CPU (8 workers on 16 cores); the rest of the load was
OS background work (`spotlightknowledged`, `socketfilterfw`), not this run.

## The exact command

```
caffeinate -is .venv/bin/python scripts/go_explore_solve.py \
  --out <scratch>/run2 \
  --root-state docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin \
  --profile configs/zelda_l1_roomgraph.yaml \
  --workers 8 --minutes 60 --seed 1234 --max-steps 6000000
```

Committed verbatim as `launch.sh.txt`, which is the script that ran.

Three notes on the flags, because "no flag not listed in section 6" is the
constraint this run is judged against:

1. `--out`, `--root-state` and `--profile` are required by the parser and by
   sections 4 and 8; they are not tuning.
2. Run 1's `--flush-secs 120` is **not** passed here. It was a no-op there:
   `--flush-secs` defaults to 120 (`scripts/go_explore_solve.py:8930`), so
   dropping it changes nothing and removes a flag section 6 does not name.
3. `--item-sig-report` is **not** passed here, and its absence is visible in
   the artifacts: every room edge's `cap_hist` collapses to the single
   bucket `{"0": 23398}` at the last sample, against fourteen populated
   overlay classes in run 1. That telemetry column is gone from this run by
   construction. Per section 7's fourth limitation it was never inventory
   evidence anyway.

`caffeinate -is` wraps the process to stop idle sleep during the hour. It is
not a solver flag and cannot reach the search; it is named here rather than
left silent.

## What the frame says the 30 ordinals are

`rooms` is a count of settled nametable fingerprints. It is not a count of
dungeon rooms. `rooms_frame_test.py` loads one frozen `exemplar_state` per
ordinal, re-derives that state's room identity with the profile's own mask,
attributes it to the ordinal whose committed hash it equals, and then reads
the frame:

| | ordinals |
|---|---|
| a lit `LEVEL-1` room | **8** (0, 1, 2, 4, 5, 12, 23, 25) |
| an overworld screen | **13** (8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21) |
| a `GAME OVER` screen | 4 (6, 11, 19, 21; 11, 19 and 21 are overworld death screens, 6 is the `LEVEL-1` one) |
| no frozen state to read | 8 (3, 7, 22, 24, 26, 27, 28, 29) |

So **the answer to "distinct dungeon rooms reached" is 8 ordinals**, and at
most 7 distinct dungeon screens: ordinals 0 and 4 render a byte-identical
256x240 RGB frame (`15d75f97c4a4947279ff8ea222277fa420305d918df194d6087d9a537f1d9353`),
and their 2 KB nametable images differ in **746 bytes, every one of them in
the second physical nametable and every one inside the region the identity
mask keeps** (`frame_collisions.json`). That is the same pair, the same frame
hash and the same 746 bytes run 1 measured, re-derived here on a separate
run: stale off-screen residue from a previous room forks one screen into two
ordinals. Ordinals 11, 19 and 21 collide the same way on the overworld death
screen, in a group of three.

22 ordinals of 30 have a frame; 19 distinct frames come back from them. F2's
numeric trigger (`rooms > 200` or `room_cap_hits > 0`) does not catch either
group, because this is fragmentation at two groups, not at scale.

**Two exemplar blobs matched no interned hash** and are reported as
unattributed rather than assigned (`rooms_frame_test.json`,
`n_unattributed_blobs`). The same self-verifying attribution run 1 used is
used here; no src/dst convention is trusted.

## The deepest room, three readings

| reading | ordinal | distance | what the frame says |
|---|---|---|---|
| deepest by directed BFS from the entrance | 13 | **6** | an **overworld** screen (`frames/room_13_f2558fa1fa5acbd4.png`) |
| deepest by undirected BFS | 17, 18, 5 | **7** | 17 and 18 overworld; 5 is a lit `LEVEL-1` room (`frames/room_05_2c29908f15b718b8.png`) |
| deepest frame-confirmed **dungeon** room, directed | 25 | **4** | a lit `LEVEL-1` room (`frames/room_25_71f83ca29c112436.png`) |

Directed distance is the pre-registration's section 2 metric and it is the
one to quote: **depth 6, at ordinal 13**. The row below it is why the metric
must be quoted with its caveat: the deepest node in the room graph is a
screen **outside** the dungeon. Depth 6 is a fact about the graph the search
built, not about how far into Level 1 anything got.

Twenty of 30 ordinals are reachable from the entrance in the directed graph;
ten are not (5, 6, 17, 18, 19, 20, 21, 22, 26, 28), which means the run
recorded edges into them from ordinals it could not itself reach from the
root by recorded adjacency.

Distance histogram, directed: 1 ordinal at 0, 2 at 1, 4 at 2, 6 at 3, 4 at 4,
2 at 5, 1 at 6.

## The search left the dungeon, and came back

Run 1 found the search leaving Level 1 in its first minutes, so this run
measures it directly (`exit_report.py`, `exit_report.json`). An exit is a
recorded room edge whose source ordinal reads as a lit `LEVEL-1` room on the
frame and whose destination reads as an overworld screen.

| | |
|---|---|
| the search left the dungeon | **yes** |
| distinct exit edges | **3**, all into ordinal 8 |
| lineages that left, weighted by edge traversal count | **12** |
| distinct re-entry edges (overworld to dungeon) | **1**, ordinal 8 to ordinal 12 |
| lineages that came back in | **16** |
| first exit, bounded by the 60 s telemetry | between **minute 2 and minute 3** |

The three exit edges are `0 -> 8` (count 4), `4 -> 8` (count 3) and
`12 -> 8` (count 5), all `fade`. Ordinal 8 is the overworld screen outside
the Level 1 door (`frames/room_08_064635c869a60391.png`: grey overworld
minimap back in the map panel, signature `e7f5`).

The timing is a **bound, not a timestamp**. Room ordinals are minted in
discovery order and `progress.jsonl` records `rooms` once a minute, so the
lowest overworld ordinal (8) was minted between the last row with
`rooms <= 8` (`elapsed_s` 120) and the first row with `rooms > 8`
(`elapsed_s` 180). The search was outside Level 1 inside its first three
minutes.

Counting every edge whose destination is an overworld ordinal, including
overworld-to-overworld moves, gives 15 distinct edges and 355 lineages. Only
the 3 edges and 12 lineages above cross the dungeon boundary; the other 12
edges are movement between overworld screens, which is the search spending
budget outside the target.

## Inventory on the HUD: one event, a key

`hud_inventory.py` reads the status bar as tiles, from the nametable, with no
RAM byte anywhere.

**One inventory event, on two edges: keys 0 -> 1.** Rupees stayed `0` and
bombs stayed `0` for the whole hour. It is the same event run 1 saw.

* `frames/room_05_2c29908f15b718b8.png` -- a lit `LEVEL-1` room, key counter
  reading `X1`, raw RGB frame sha256 prefix `7c0d492810c10c57`
* `frames/room_06_f0aa41eda0251f7e.png` -- the `LEVEL-1` death screen, which
  keeps the `X1`, prefix `27230043fa510f7e`

A third reading has all three counters blank (`room_identity`
`3033ad6384659357`, matching no interned ordinal). It is a mid-transition
state where the status bar is not drawn, not an inventory event, and it is
not counted as one. It is the same identity string run 1 saw, so the two runs
hit the same unpainted-HUD state.

`rooms_frame_test.json` reports `inventory_events_vs_root` as 3 and
`hud_final.json` reports 2, because the first counts each frozen state that
differs from the root and the second counts distinct readings. Both include
the blank-HUD state. The inventory answer is **one event**.

**What this reader cannot see:** the A and B item slots. The tiles under both
boxes read `0x24` (blank) on every state including the root, while the root's
own frame plainly shows an item in the A box. Those icons are sprites, not
background tiles, so a nametable reader is blind to them.

## Every five minutes, as recorded

`sample.py` wrote a row at each mark from the run's own files while it ran;
`hud_sampler.py` ran the HUD reader against a snapshot of the live
`room_index.json` at each mark. `cells`, `depth`, `deepest` and `reached` are
re-derived at each mark by BFS over `room_index.json`, never read from a
reported field.

| min | cells | ordinals | dungeon* | overworld* | depth | deepest ord | reached | inv rows** | STALLED rule | flat windows | steps | loadavg 1m |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 5 | 5,773 | 9 | 5 | 1 | 3 | 4 | 6 | 1 | ADVANCING | 0 | 356,080 | 18.13 |
| 10 | 9,649 | 10 | 5 | 2 | 3 | 4 | 7 | 1 | ADVANCING | 0 | 744,280 | 9.57 |
| 15 | 12,882 | 12 | 5 | 4 | 3 | 4 | 7 | 1 | ADVANCING | 0 | 1,190,512 | 10.21 |
| 20 | 15,499 | 12 | 5 | 4 | 5 | 7 | 10 | 2 | ADVANCING | 0 | 1,640,976 | 10.47 |
| 25 | 17,822 | 13 | 6 | 4 | 5 | 7 | 11 | 2 | ADVANCING | 0 | 2,092,304 | 10.34 |
| 30 | 19,871 | 13 | 6 | 4 | 5 | 7 | 11 | 2 | ADVANCING | 0 | 2,544,568 | 10.50 |
| 35 | 21,930 | 15 | 6 | 6 | 5 | 7 | 11 | 2 | ADVANCING | 0 | 2,984,832 | 11.81 |
| 40 | 23,700 | 17 | 6 | 8 | 5 | 7 | 11 | 2 | ADVANCING | 0 | 3,429,736 | 9.58 |
| 45 | 25,455 | 20 | 6 | 11 | 5 | 7 | 12 | 2 | ADVANCING | 0 | 3,884,424 | 10.94 |
| 50 | 27,285 | 23 | 6 | 13 | 5 | 7 | 13 | 2 | ADVANCING | 0 | 4,339,224 | 10.00 |
| 55 | 29,097 | 28 | 8 | 13 | 5 | 7 | 17 | 2 | ADVANCING | 0 | 4,795,456 | 10.84 |
| 60 | 31,038 | 29 | 8 | 13 | 5 | 7 | 17 | 2 | ADVANCING | 0 | 5,250,856 | 11.01 |

The final progress row, written after the last sample, reads cells 31,501,
rooms 30, steps 5,341,104, `elapsed_s` 3,601. The minute-60 sample caught the
row at `elapsed_s` 3,541, which is why its depth reads 5 at ordinal 7 while
the end-of-run adjudication reads **6 at ordinal 13**: ordinal 13 and the
edge that reaches it landed in the run's last minute.

\* the dungeon and overworld columns are **reconstructed**, not measured at
that minute. Room ordinals are discovery-order ids that never renumber, so
each is the count of ordinals below that sample's own ordinal count which the
end-of-run frame test classifies that way. Nothing loaded a frame at minute 5.

\*\* the inventory column is the raw `inventory_events_vs_root` field of that
minute's `hud_sample_<n>.json`, which counts the blank-HUD transition state
as well; it lifts from 1 to 2 at minute 20 for that reason. The inventory
answer is one event, as above.

The last five-minute sample reports `stall_campaign_below_floor: true`,
because it read the row at `elapsed_s` 3,541. The end-of-run reading is the
one that counts and it is `false`; see below.

## The STALLED rule, read both ways

Neither reading is STALLED, and unlike run 1 the second one is now a real
reading rather than a refusal.

**In-run, `archive_verdict`** (`src/forge/stall.py`): **ADVANCING** at every
one of the twelve marks and at the end. The sampler replays the real
`update_stall()` over the progress rows from a fresh watchdog rather than
reading the stored `stall_flat_windows` column, and the replay agrees with
the column at 0 flat windows throughout. STALLED needs `flat_windows >= 12`
**and** `steps >= 250,000`; the effort half cleared before the first mark and
the window half never left 0. The archive never went a minute without a new
cell.

**Cross-run, the elapsed floor from `f3c4d56`**: `MIN_MEMBER_ELAPSED_S =
3600`. This run's last row reads `elapsed_s 3601`, so it **clears** the floor:
`below_elapsed_floor: false`, `unmeasured: false`, `terminal_no_advance:
false`, `advance: true`. Run 1 at 2,401 s could not contribute a no-advance
reading to a wall; this one can. That is the whole practical difference the
registered 60 minutes buys over the 40-minute run, and it was invisible until
the clock was actually held.

## The five registered falsifiers

Re-derived from the run's own files by `adjudicate.py`. **None fired.**

| | test | measured | fired |
|---|---|---|---|
| F1 | `rooms` flat for 15 consecutive 60 s samples while `steps` rises | longest flat run **11** samples, ending at `elapsed_s` 1,801 | no |
| F2 | `rooms > 200` or `room_cap_hits > 0` | 30 and 0 | no |
| F3 | `rooms <= 3` with zero edges at 10 minutes | 11 rooms, 11 edges | no |
| F4 | no ordinal with out-degree >= 2 after 30 minutes | max out-degree 3, at ordinals 0, 1, 3, 4, 8, 9, 10, 12, 15, 23 | no |
| F5 | any `solutions > 0` failing the section 3 checklist | `solutions` 0 | no |

**F1 is the interesting margin.** The threshold is 15 consecutive flat
samples and the longest flat run was 11, ending at minute 30. Run 1 also
measured 11 and its README said "on a 60-minute run that same stretch would
have had 20 more samples to either fire it or not". It did not fire: the flat
run broke at minute 30 and `rooms` climbed from 13 to 30 over the second half
of the hour. The margin is **4 samples**, the same margin run 1 had, and the
open question run 1 left is now answered in the negative.

F4 is computed on the end-of-run graph, which is the method run 1 used; the
registration says "after 30 minutes" and the run went 60, so the reading is
taken at the end. Max out-degree 3 (run 1: 2).

## The Triforce was not witnessed

Stated as a construction fact first, then as a frame reading:

* `solve.level_key` is empty and no `clear:` block is declared, so
  `GenericGame.is_clear` is False for every RAM state
  (`tests/test_zelda_l1_roomgraph.py::test_is_clear_is_false_for_every_ram_state`).
  `solutions` is a compile-time 0. The solver prints this at launch and the
  line is in `run2.stdout.log`.
* The only admissible clear is the section 3 frame witness: three PNGs at 60
  actions before the candidate, at it, and 45 after, read as a checklist by
  two readers. This run captures no candidate frames, because there are no
  candidates to capture frames at.
* Positively, on the frames that exist: none of the 22 per-ordinal readings
  or the 2 unattributed blobs prints anything in the play area but map tiles,
  the four death screens' `GAME OVER`, and the HUD; the key counter is the
  only inventory change all hour.

That last bullet is weaker evidence than it looks and is not offered as a
Triforce detector. The fragment held above Link's head is a **sprite**, and
this reader is blind to sprites for exactly the reason the A and B item slots
read blank. The load-bearing statement is the first bullet: no candidate
existed, so no witness could be produced.

Nothing was banked, and nothing would have been. The Mesen gate at `4d35fed`
governs banking and full-length parity does not hold on the flagship tape, so
a witness here would have been reported and left unbanked.

## One registration expectation the artifacts do not meet

Section 6 says the seed is "**1234**, recorded in `roots.json`". It is not.
`roots.json` carries the root path, `start_wd`, `lives` and `hw_provenance`
and no seed at all: this run's `roots.json` is **byte-identical** to run 1's,
sha256 `efbb9943eeaed6a13905e3bf18c60a94287124882d035b58cea79d58cb656eaa` in
both, and two runs that differ in wall clock and flags cannot both be
described by one file that claims to record their parameters. Nothing in
`progress.jsonl`, `archive.stats.json` or `run2.stdout.log` prints the seed
either.

The evidence that `--seed 1234` was passed is therefore the committed
launcher `launch.sh.txt`, which is the script that ran, and nothing the run
itself wrote. That is weaker than a receipt and it is named here rather than
papered over. The fix belongs in the solver (write the seed into
`roots.json`), not in this report.

`hw_flags` **is** recorded and is `[]` in both `roots.json` and
`archive.stats.json`, so section 6's "no hardware flags" row is receipted.

## How this run compares to the 40-minute run

Same root, same profile, same seed, same worker count; the differences are
the clock and `--item-sig-report`. The two agree closely wherever they
overlap, which is the reproducibility reading and not a claim about Level 1.

| at minute | run 1 cells | run 2 cells | run 1 ordinals | run 2 ordinals |
|---:|---:|---:|---:|---:|
| 5 | 5,737 | 5,773 | 9 | 9 |
| 15 | 13,154 | 12,882 | 12 | 12 |
| 25 | 17,957 | 17,822 | 13 | 13 |
| 35 | 22,101 | 21,930 | 15 | 15 |
| 40 | 23,915 (final) | 23,700 | 17 | 17 |

Then run 2 keeps going: 20 ordinals at 45, 23 at 50, 28 at 55, 30 at the end.
The last third of the hour produced 13 of the 30 ordinals and both of the
deepest dungeon rooms (23 and 25). The 40-minute run would have reported the
room graph as finished; it was not.

Cross-run identities that came back the same, each an independent
re-derivation rather than a copy: the root's room identity
`2a04842fe82f81b7`; the 0/4 identical-frame pair with frame sha
`15d75f97c4a4947279ff8ea222277fa420305d918df194d6087d9a537f1d9353` and 746
differing nametable bytes; the unpainted-HUD state `3033ad6384659357`; the
`roots.json` sha above.

## How to re-derive every number above

```
adjudicate.py.txt        section 2, the falsifiers, both STALLED readings
rooms_frame_test.py.txt  what each ordinal is, on the frame
exit_report.py.txt       the dungeon exits, the re-entry, the first-exit bound
frame_collisions.py.txt  ordinals that render one frame, and the bytes that fork them
hud_inventory.py.txt     the HUD counters
dump_frames.py.txt       the PNGs and their hashes
sample.py.txt            the five-minute sampler, as run
hud_sampler.py.txt       the five-minute HUD sampler, as run
launch.sh.txt            the launch, verbatim, including the root hash check
loadavg_logger.sh.txt    the 5-minute loadavg logger
```

Root verification ran **before** launch and the launcher aborts on a
mismatch; `root_verify.txt` holds the expected and measured hashes.

The `get_frame()`-after-`load_state()` correction and the
`exemplar_state` attribution correction that run 1 landed are carried in
these script copies unchanged; the root reads back the door receipt's four
committed numbers here too (`LEVEL-1`, map panel `5152`, 10 non-blank panel
tiles, 0 near-black play blocks) in `rooms_frame_test.json: root_reading`.

## Files

| file | what |
|---|---|
| `progress.jsonl` | the run's own 60 s telemetry, 60 rows, sha256 `4de2b61b5ea6d1c30298501197dd928876fe2c8a0ed4ab12060e7393711df538` |
| `room_index.json` | the room graph, sha256 `687d3effad181e513f3cb360d34a4d7bf5c639a7bd8587f84420363a049e2133` |
| `roots.json` | the root the run used, sha256 `efbb9943eeaed6a13905e3bf18c60a94287124882d035b58cea79d58cb656eaa` |
| `archive.stats.json` | final archive stats, key config and `hw_flags: []` |
| `stasis.json` | stasis disarmed at calibration, as it was in run 1 |
| `run2.stdout.log` | the solver's own stdout, including the no-clear-predicate banner |
| `samples.jsonl` | the twelve five-minute samples |
| `hud_sample_1..12.json` | the HUD read taken live at each mark |
| `adjudication.json` | every number in section 2, the falsifiers, both STALLED readings |
| `rooms_frame_test.json` | per-ordinal frame reading |
| `exit_report.json` | dungeon exits, re-entries, first-exit bound |
| `frame_collisions.json` | ordinal groups rendering one frame, and their nametable diffs |
| `hud_final.json` | end-of-run HUD read over every frozen state |
| `frames_manifest.json` | per-PNG frame and file hashes |
| `frames/` | 23 PNGs: the root plus one per ordinal with a frozen state |
| `loadavg_timeline.txt` | loadavg before, at launch, every 5 minutes, and after |
| `root_verify.txt` | the pre-launch root hash check |
| `*.py.txt`, `*.sh.txt` | the analysis and launch scripts, verbatim, as run |
| `SHA256SUMS` | every file above |

`archive.pkl` (671 MB, sha256
`2c7c2f940e8f819339b0e7d4ffef0cd29d215afcc32a7477cc949505367883ed`) and
`traces.pkl` (23 MB) stay in scratch at
`/Volumes/backup 2026/agent-scratch/zelda-run-2026-09-04/run2/`. Section 8
requires `progress.jsonl`, `room_index.json`, `archive.stats.json` and
`roots.json`; all four are here.

### Why the scripts carry a `.txt` extension

Same reason as `../run1/` and `../door/`: `tests/purity_engine_scan.py`
counts every `*.py` in the tree as an enforced site against
`max_enforced_sites`, and a receipt copy of a script is a record, not
executing code. `sample.py`, `adjudicate.py`, `exit_report.py` and
`hud_sampler.py` read no RAM at all. `hud_inventory.py`,
`rooms_frame_test.py`, `dump_frames.py` and `frame_collisions.py` read
nametable VRAM and the RGB frame, which are the hardware surfaces room
identity is already hashed from, and no RAM byte. The twelve quarantined
`ZeldaReward` addresses and `$0606` appear nowhere in this directory.

Checked, not asserted: `.venv/bin/python tests/purity_engine_scan.py` with
this directory present and with it moved out of the tree produces
byte-identical output, `99 site(s): 24 ENFORCED, 75 reported-only`, exit 0
both ways. This commit adds **zero** enforced sites.

## Reproducing

```
shasum -a 256 -c docs/receipts/zelda_l1/run2_registered/SHA256SUMS
```
