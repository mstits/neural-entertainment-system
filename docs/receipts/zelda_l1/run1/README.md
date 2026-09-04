# Zelda Level 1: a 40-minute search from the minted door, 2026-09-04

**This is not the registered 60-minute run.** Section 6 of
`ZELDA_L1_PREREG_2026-09-03.md` fixes the wall clock at 60 minutes and says
"a run that exceeds any of these is a different run". This one ran **40
minutes**. Everything else in section 6 was held: 8 workers, seed 1234,
`--max-steps 6000000`, no `--resume-archive`, no hardware flags, one run.
The registered run is still unstarted, and nothing here may be reported as
it.

Ledger line: **EXHIBITION**. No claim moves. `README.md` and `CLAIMS.md` are
untouched by this commit. The route to the door this run is rooted at came
from outside the measurement and is declared knowledge
(`../door/PREREG_ADDENDUM_2026-09-04.md`), so it buys a root and never a
claim.

## The headline, in the run's own numbers

| | |
|---|---|
| root | `../door/zelda_l1_entrance.state.bin`, sha256 `528dfbfdbd355980c1f7a2b2466b199cba41ba7539208ff29ee621ad83bc24f0` |
| ROM | `roms/Legend of Zelda, The (USA) (Rev A).nes`, sha256 `89232edf4f9b52e3cb872094bc78973de080befca2ddea893b6e936066514d4e` |
| profile | `configs/zelda_l1_roomgraph.yaml`, `room_fp` config_sha `f2783324`, re-derived by the run and printed at launch |
| wall clock | 2,401 s of a 2,400 s budget, 40 samples at the 60 s cadence |
| cells | **24,256** |
| room ordinals interned | **17** |
| room-graph depth from the entrance | **5** (directed), **7** (undirected) |
| edges | 4 pan, 14 fade, 7,651 warp settles vetoed |
| steps | 3,568,752 at 1,487 steps/s, inside the 6,000,000 ceiling |
| solutions | **0**, and that 0 is a compile-time constant, not a search result |

Machine at launch: loadavg `7.52 6.29 5.92` on 16 logical cores
(`loadavg_at_start.txt` records `8.43 6.42 5.96` a few seconds earlier, right
after the 72-second smoke; the reading before any work that night was
`4.14 4.57 5.51`). Loadavg stayed between 9.4 and 11.2 for the whole run and
read `3.61 5.72 7.90` six minutes after it ended. 8 workers, not 16: the
registered worker count is 8, and the only section 6 row this run breaks is
the clock.

## What the frame says the 17 ordinals are

`rooms` is a count of settled nametable fingerprints. It is not a count of
dungeon rooms, and on this run it is not close to one. `rooms_frame_test.py`
loads one frozen `exemplar_state` per ordinal, re-derives that state's room
identity with the profile's own mask, attributes it to the ordinal whose
committed hash it equals, and then reads the frame:

| | ordinals |
|---|---|
| a lit `LEVEL-1` room | **6** (0, 1, 2, 4, 5, 12) |
| an overworld screen | **5** (8, 9, 10, 11, 14) |
| a `GAME OVER` screen | **2** (6, 11; 11 is both) |
| no frozen state to read | 5 (3, 7, 13, 15, 16) |

So **the answer to "distinct dungeon rooms reached" is 6 ordinals, and at
most 5 distinct screens** -- ordinals 0 and 4 render a byte-identical 256x240
RGB frame (`15d75f97c4a49472`), and their 2 KB nametable images differ in 746
bytes, every one of them in the second physical nametable, none in the status
band. The fingerprint hashes both nametables, so stale off-screen residue
from a previous room forks one screen into two ordinals. `rooms` is an upper
bound on screens, and this run measured the gap at one pair. F2's numeric
trigger (`rooms > 200` or `room_cap_hits > 0`) does not catch this, because
it is not fragmentation at scale, it is fragmentation at one.

**The search left the dungeon in the first minute.** Ordinal 8 sits at
directed distance 1 from the entrance and is the overworld screen outside the
Level 1 door (`frames/room_08_064635c869a60391.png`: the tree-stump screen,
grey overworld minimap back in the map panel, signature `e7f5`). The entrance
room's south door leads out, the search took it, and four more overworld
ordinals follow it.

**Two ordinals are death screens.** `frames/room_06_f0aa41eda0251f7e.png` and
`frames/room_11_a6d1adc76269a6b1.png` print `GAME OVER` over a black play
area while the status bar keeps its `LEVEL-1` label and the dungeon map panel
`5152`. The first pass of the frame test counted ordinal 6 as a dungeon room
on the label and the panel alone; the death-screen check in `is_dungeon` was
added because of it, and the comment in the committed script says so. This is
the second death screen, not the 2026-09-03 death **menu**: that one was
caught on its `5007` map-panel signature, and a signature does not catch this
one. Section 7's first named limitation predicted the cost ("expect a
fraction of the 60 minutes to be spent on game-over screens"); this is that
fraction, visible.

## The deepest room, three readings

| reading | ordinal | distance | what the frame says |
|---|---|---|---|
| deepest by directed BFS from the entrance | 7 | **5** | no frozen state exists for it, so nothing is claimed about what it is |
| deepest by undirected BFS | 5 | **7** | a lit `LEVEL-1` room, `frames/room_05_2c29908f15b718b8.png` |
| deepest **frame-confirmed dungeon** room, directed | 4 | **3** | a lit `LEVEL-1` room, and the same rendered frame as ordinal 0 |

Directed distance is the pre-registration's section 2 metric and it is the
one to quote: **depth 5, at ordinal 7**. The other two rows are here because
the deepest ordinal is one of the five with no state to read, so "deepest
room" and "deepest room anyone has seen a picture of" are different numbers
on this run. Eleven of 17 ordinals are reachable from the entrance in the
directed graph; six are not (5, 6, 13, 14, 15, 16), which means the run
recorded edges into them from ordinals it could not itself reach from the
root by recorded adjacency.

Distance histogram, directed: 1 ordinal at 0, 2 at 1, 4 at 2, 2 at 3, 1 at 4,
1 at 5.

## Inventory on the HUD: one event, a key

`hud_inventory.py` reads the status bar as tiles, from the nametable, with no
RAM byte anywhere. The field positions were read off the minted entrance
frame rather than assumed: the rupee, key and bomb counters are the digit
tiles after the `X` at column 12 of rows 3, 5 and 6.

**One inventory event, witnessed on two frames: keys 0 -> 1.** It was already
present at the 5-minute sample and never changed after. Rupees stayed `0` and
bombs stayed `0` for the whole 40 minutes.

* `frames/room_05_2c29908f15b718b8.png` -- a red `LEVEL-1` room, the key
  counter reading `X1`
* `frames/room_06_f0aa41eda0251f7e.png` -- the death screen, which keeps the
  `X1`

A third reading has all three counters blank. It is a mid-transition state
where the status bar is not drawn (`room_identity 3033ad6384659357`, which
matches no interned ordinal). It is a HUD that has not been painted, not an
inventory event, and it is not counted as one.

**What this reader cannot see:** the A and B item slots. The tiles under both
boxes read `0x24` (blank) on every state including the root, while the root's
own frame plainly shows an item in the A box. Those icons are sprites, not
background tiles, so a nametable reader is blind to them. The witness above
covers the three counters and nothing else.

The `--item-sig-report` flag was on, which tags each room edge's `cap_hist`
with the profile's four `state_sig` bits at the moment the edge staged. It is
report-only by its own help text ("no effect on selection, scoring, or cell
keys") and it is the one flag here that section 6 does not fix. Fourteen of
the sixteen overlay classes appear across the run's edges (all but 8 and 14),
against twelve at the 15-minute mark. Per section 7's fourth
limitation those are 16 overlay classes and not 16 inventories, so they are
telemetry in `samples.jsonl`, not the inventory answer above.

## Every five minutes, as recorded

`sample.py` wrote a row at each mark from the run's own files while it ran.
`cells`, `depth`, `deepest` and `reached` are re-derived at each mark by BFS
over `room_index.json`, never read from a reported field.

| min | cells | ordinals | dungeon* | depth | deepest ord | reached | inventory events | STALLED rule | flat windows | steps |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 5 | 5,737 | 9 | 5 | 3 | 4 | 6 | 1 (keys 0->1) | ADVANCING | 0 | 352,328 |
| 10 | 10,014 | 10 | 5 | 3 | 4 | 7 | 1 | ADVANCING | 0 | 785,968 |
| 15 | 13,154 | 12 | 5 | 5 | 7 | 10 | 1 | ADVANCING | 0 | 1,228,616 |
| 20 | 15,616 | 12 | 5 | 5 | 7 | 10 | 1 | ADVANCING | 0 | 1,659,360 |
| 25 | 17,957 | 13 | 6 | 5 | 7 | 11 | 1 | ADVANCING | 0 | 2,114,536 |
| 30 | 20,030 | 13 | 6 | 5 | 7 | 11 | 1 | ADVANCING | 0 | 2,570,288 |
| 35 | 22,101 | 15 | 6 | 5 | 7 | 11 | 1 | ADVANCING | 0 | 3,025,032 |
| 40 | 23,915 | 17 | 6 | 5 | 7 | 11 | 1 | ADVANCING | 0 | 3,478,224 |

The final progress row, written 61 s after the last sample, reads cells
24,256 and steps 3,568,752.

\* the dungeon column is **reconstructed**, not measured at that minute. Room
ordinals are discovery-order ids that never renumber, so it is the count of
ordinals below that sample's own ordinal count which the end-of-run frame
test classifies as a lit `LEVEL-1` room. Nothing loaded a frame at minute 5.
The inventory column is measured live: `hud_sample_<n>.json` is the HUD read
taken at that mark, and it is the blank-counter transition state that lifts
its raw `inventory_events_vs_root` field from 1 to 2 at minute 20, which is
why that field and this column disagree.

## The STALLED rule, read both ways

Neither reading is STALLED, and the two say different things.

**In-run, `archive_verdict`** (`src/forge/stall.py`): **ADVANCING** at every
one of the eight marks and at the end. The sampler replays the real
`update_stall()` over the progress rows from a fresh watchdog rather than
reading the stored `stall_flat_windows` column, and the replay agrees with
the column at 0 flat windows throughout. STALLED needs `flat_windows >= 12`
**and** `steps >= 250,000`; the effort half cleared at minute 5 and the
window half never left 0. The archive never went a minute without a new cell.

**Cross-run, the elapsed floor from `f3c4d56`**: `MIN_MEMBER_ELAPSED_S =
3600`. This run's last row reads `elapsed_s 2401`, under the floor, so as a
campaign member it reads **UNMEASURED, not terminal**, lands in
`members_below_elapsed_floor`, and makes any verdict it participates in
degraded. `_member_progress` run over this out-dir returns it in words:

> `run1: elapsed_s 2401 under the 3600s floor, so its no-advance reading
> cannot separate a wall from an exhausted clock (FORGE_SPEC addendum
> 2026-09-03, Clause A)`

That is the floor doing exactly the job it was added for. A 40-minute run
cannot contribute a no-advance reading to a wall. Its `advance` field is
`True` and is **not** gated by the floor, which is also as specified: a short
run that beats `prior_best` still disproves a wall.

## The five registered falsifiers

Re-derived from the run's own files by `adjudicate.py`. **None fired.**

| | test | measured | fired |
|---|---|---|---|
| F1 | `rooms` flat for 15 consecutive 60 s samples while `steps` rises | longest flat run **11** samples, ending at `elapsed_s` 1800 | no |
| F2 | `rooms > 200` or `room_cap_hits > 0` | 17 and 0 | no |
| F3 | `rooms <= 3` with zero edges at 10 minutes | 11 rooms, 11 edges | no |
| F4 | no ordinal with out-degree >= 2 at 30 minutes | max out-degree 2, at ordinals 0, 1, 3, 8, 10 | no |
| F5 | any `solutions > 0` failing the section 3 checklist | `solutions` 0 | no |

F1 came closest and did not reach its threshold: eleven flat samples, then
`rooms` moved again at minute 35 and 40 (13 -> 15 -> 17). On a 60-minute run
that same stretch would have had 20 more samples to either fire it or not.

## The Triforce was not witnessed, and could not have been

Stated as a construction fact, not as a search result:

* `solve.level_key` is empty and no `clear:` block is declared, so
  `GenericGame.is_clear` compares `() > ()` and is False for every RAM state
  (`tests/test_zelda_l1_roomgraph.py::test_is_clear_is_false_for_every_ram_state`).
  `solutions` is a compile-time 0. The solver prints this at launch and the
  line is in `run1.stdout.log`.
* The only admissible clear is the section 3 frame witness: three PNGs at 60
  actions before the candidate, at it, and 45 after, read as a checklist by
  two readers. This run captures no candidate frames, because there are no
  candidates to capture frames at.
* Nothing in the 13 frames dumped here shows a Triforce fragment, and the HUD
  never showed anything but the key.

So no tape was saved, no entrance chain was minted, and nothing was banked.
That is the correct outcome regardless: the Mesen gate at `4d35fed` governs
banking and a full-length parity receipt does not exist yet, so a witness
here would have been reported and left unbanked.

## How to re-derive every number above

```
docs/receipts/zelda_l1/run1/adjudicate.py.txt        section 2, the falsifiers, both STALLED readings
docs/receipts/zelda_l1/run1/rooms_frame_test.py.txt  what each ordinal is, on the frame
docs/receipts/zelda_l1/run1/hud_inventory.py.txt     the HUD counters
docs/receipts/zelda_l1/run1/dump_frames.py.txt       the PNGs and their hashes
docs/receipts/zelda_l1/run1/sample.py.txt            the five-minute sampler, as run
```

The command that produced the run:

```
.venv/bin/python scripts/go_explore_solve.py \
  --out <scratch>/run1 \
  --root-state docs/receipts/zelda_l1/door/zelda_l1_entrance.state.bin \
  --profile configs/zelda_l1_roomgraph.yaml \
  --workers 8 --minutes 40 --seed 1234 --max-steps 6000000 \
  --item-sig-report --flush-secs 120
```

Two scripts here were fixed mid-analysis and the committed copies carry the
fix and the reason:

1. `get_frame()` straight after `load_state()` returns a frame the PPU has
   not drawn. Every ordinal, the root included, read 176 of 176 near-black
   blocks and one identical frame sha, against the door receipt's committed
   **0** for that same root state. One no-op step before the read fixes it,
   and the root then reads 0 near-black blocks, `LEVEL-1`, map panel `5152`,
   10 non-blank panel tiles: the door receipt's four committed numbers,
   re-derived here by a different script.
2. `exemplar_state` is not the destination-side state. Measured on the smoke
   run: it matched the edge's **source** hash in 7 of 9 cases and the
   destination in 1. So no src/dst convention is trusted anywhere here. Each
   blob's identity is re-derived and attributed to whichever ordinal's
   committed hash it equals, and the 2 blobs that match none are reported as
   unattributed rather than assigned.

## Files

| file | what |
|---|---|
| `progress.jsonl` | the run's own 60 s telemetry, 40 rows, sha256 `9edc5382f2f3aa491cd1defd3f376204194a199a67f763086ebf560dfdbb8467` |
| `room_index.json` | the room graph, sha256 `86f240867ebeaf852e9226e3bc80705b6c6daad7f2cad64092709880f637900a` |
| `roots.json` | the root the run used, sha256 `efbb9943eeaed6a13905e3bf18c60a94287124882d035b58cea79d58cb656eaa` |
| `archive.stats.json` | final archive stats and the key config |
| `run1.stdout.log` | the solver's own stdout, including the no-clear-predicate banner |
| `samples.jsonl` | the eight five-minute samples |
| `hud_sample_1..8.json` | the HUD read taken live at each mark |
| `adjudication.json` | every number in section 2, the falsifiers, both STALLED readings |
| `rooms_frame_test.json` | per-ordinal frame reading |
| `frames_manifest.json` | per-PNG frame and file hashes |
| `frames/` | 13 PNGs: the root plus one per ordinal with a frozen state |
| `loadavg_at_start.txt` | the machine at launch |
| `*.py.txt` | the five analysis scripts, verbatim, as run |
| `SHA256SUMS` | every file above |

`archive.pkl` (516 MB, sha256
`8423a36995fbc147492aeadd126b8abaf625a37992a9133ac6b27e572ffa58f8`) and
`traces.pkl` (17 MB) stay in scratch at
`/Volumes/backup 2026/agent-scratch/zelda-run-2026-09-03/run1/`. Section 8
requires `progress.jsonl`, `room_index.json`, `archive.stats.json` and
`roots.json`; all four are here.

### Why the scripts carry a `.txt` extension

Same reason as `../door/`: `tests/purity_engine_scan.py` counts every `*.py`
in the tree as an enforced site against `max_enforced_sites`, and a receipt
copy of a script is a record, not executing code. `sample.py` and
`adjudicate.py` read no RAM at all. `hud_inventory.py`, `rooms_frame_test.py`
and `dump_frames.py` read nametable VRAM and the RGB frame, which are the
hardware surfaces room identity is already hashed from, and no RAM byte. The
twelve quarantined `ZeldaReward` addresses and `$0606` appear nowhere in this
directory.

Checked, not asserted: `python tests/purity_engine_scan.py` with this
directory present and with it moved out of the tree produces byte-identical
output, `99 site(s): 24 ENFORCED, 75 reported-only`, exit 0 both ways. This
commit adds **zero** enforced sites. (The door receipt's note that the scan
was failing at HEAD with 39 enforced is stale: commit `5f209f4` renamed the
`21cf47a` walker and sweep scripts to `.txt` and the scan has passed since.)

## Reproducing

```
shasum -a 256 -c docs/receipts/zelda_l1/run1/SHA256SUMS
```
