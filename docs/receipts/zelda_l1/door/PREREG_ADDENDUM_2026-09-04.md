# Addendum to ZELDA_L1_PREREG_2026-09-03: the route to the door

**Written 2026-09-04.** Appended to
`reports/macos-emulation-and-training/2026-09-03-resolve/ZELDA_L1_PREREG_2026-09-03.md`;
this is the copy that travels with the receipts. It amends section 4 only.
Sections 0 to 3 and 5 to 8 are untouched: the cell-key ruling, the metric,
the clear witness, the falsifiers and the compute bound all stand exactly as
registered on 2026-09-03.

## Status change

Section 4 read **"BLOCKED ON §4 ... the Level 1 entrance root state is not
minted"**. It is minted. The blocker section 4 named is cleared; the
60-minute run is now unblocked on the root and still unstarted.

## The route is declared knowledge

**Declared knowledge, confirmed by Matthew 2026-09-03 23:40.** The route to
the Level 1 door -- that the dungeon lies north of the start screen -- was
supplied, not discovered. It enters the search in exactly one place, as a
priority function: a node whose screen-row nibble is smaller is expanded
first (`walk.py`, `prio()`). It decides nothing else. In particular it does
not decide what a dungeon is, which is read off the frame, and it does not
hardcode a map: no screen index, no door coordinate and no adjacency is
written into the walker.

Registering it here rather than leaving it implicit is the point. A route
that came from outside the measurement is a fact about the operator, not
about the game, and every report of this target carries it.

## How the walk was obtained

Empirically, by the landed adapter's own room-transition detector. The
walker (`docs/receipts/zelda_l1/door/walk.py`) imports
`room_identity_mask`, `nt_fingerprint`, `fp_settle` and
`classify_transition` from `scripts/go_explore_solve.py` and configures them
from `configs/zelda_l1_roomgraph.yaml`'s own `solve.room_fp` block, asserting
`room_fp_config_sha == f2783324` at startup rather than quoting it. It
explores screen by screen from the committed root, sweeping each screen's
frame-derived door candidates (16x16 play-area blocks more than 85% pure
black, a pattern obtained from the sword-cave mouth on the start screen) and
stopping the first time a settled transition lands on a HUD map panel that
is neither the overworld's `e7f5` nor the death menu's `5007`.

Machine cost: **59.8 s** on 12 workers, 44 interned rooms over 22 distinct
`$00EB` screens, 13 nodes expanded.

## The tape, and what section 4 required of it

Section 4 fixed six things in advance. All six:

| section 4 requirement | value |
|---|---|
| input tape kept, from a named committed root | `docs/receipts/zelda_l1/door/zelda_l1_entrance.tape.bin`, 509 steps at frame_skip 4 (2,036 emulator frames), from `roms/zelda_start.state.bin` |
| tape sha256 | `5aa0b6ac0b23e401bf9d16930b23d12e3bb925482fdfc17effe56f23641c43bb` |
| source root state sha256 | `dc862c5ab8497234d2d423fc59340bbbb1bfc880c76756e9b020d08e49eee0b2` |
| `rom_sha256` | `89232edf4f9b52e3cb872094bc78973de080befca2ddea893b6e936066514d4e` |
| frame_skip | 4 |
| minted blob sha256 | `528dfbfdbd355980c1f7a2b2466b199cba41ba7539208ff29ee621ad83bc24f0` (`zelda_l1_entrance.state.bin`, 21,217 bytes) |

Section 4 also required the state be re-derivable from the tape and the ROM
alone. It is, and the mint asserts it rather than claiming it: loading the
committed root into a fresh environment and stepping the 509 tape bytes
reproduces the blob byte for byte
(`mint_receipt.json: root_state.equals_replay_of_tape = true`).

## The frame witness section 4 fixed

Section 4: "a PNG of the entrance frame whose HUD map panel shows the
dungeon label (`LEVEL-1`), plus the panel's grey overworld minimap being
absent".

`zelda_l1_entrance_frame.png`, raw RGB sha256
`dcf58e1bf5fd88e6c4f45623f1b8f83e78e6a86dffaeda898bbdcfb4dab95486`.

* status-bar tile row 2 decodes to **`LEVEL-1`**; blank on the overworld
  screen and blank in the sword cave
* map panel (rows 2..6, columns 2..11): signature `5152` and 10 non-blank
  tiles, against `e7f5` and 35 tiles for both the overworld screen and the
  cave. The grey overworld minimap is absent.
* play area: **0** near-black 16x16 blocks, a lit walled room with door gaps
  on all four walls, against **82** for the cave, which is one dark screen
  with a figure

The checklist is read by two readers per section 4. One reading is recorded
in `docs/receipts/zelda_l1/door/README.md`; the second is Matthew's and is
not yet recorded.

## Method label, carried forward

The mint is **hand-driven** in the sense section 4 admits, because the route
came from outside the measurement. Section 4's sentence stands verbatim:
"it buys a root, it never buys a claim." Every report of this target states
that the route was declared.

## What is unchanged

No compute has been spent on the registered run. `rooms`, room-graph depth,
`edges_pan`, `edges_fade`, `warps_vetoed` and every other number in section 2
remain unmeasured, and `solutions` remains the compile-time `0` the profile's
`no_clear_predicate` string describes. Section 6's bound (60 minutes, 8
workers, 6,000,000 steps, seed 1234, no archive resume, one run) is
unamended.
