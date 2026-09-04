# Receipt manifest: the Super Mario Bros FULL run against Mesen 2, 2026-09-03

The first replay of the whole power-on-to-princess tape on a reference
emulator. Every earlier Mesen cross-check of this game covered 12,000
frames, 9.6% of the tape (`../smb_mesen_2026-09-01/MANIFEST.md`).

**Verdict: NOT HELD at full length, HELD through world 4-3.** nes_core
and Mesen 2 agree on world, level, operating mode and lives at 15 of the
32 level boundaries, which is every boundary from 1-1 to 4-3, 54,536 of
124,808 frames. Mario then loses a life on Mesen at frame 58,166 that he
does not lose on nes_core, and the two runs never rejoin: by frame
59,302 Mesen is in game-over mode and by 59,673 it is back at the title
screen, while nes_core plays on to the ending (`opermode` 2 at the last
boundary). The remaining 17 boundaries disagree.

`parity_receipt.json` is the machine-readable form and is what
`src/utils/parity_gate.py` reads. Its `parity_held` is **false**, so
this receipt does NOT let the full-run tape be banked; it is the
evidence for why not.

## Reproducing it: one command

    python scripts/mesen_parity.py \
        --tape docs/receipts/full_run/full_tape.npy \
        --rom "roms/Super Mario Bros. (World).nes" \
        --frame-skip 4 --one-byte-per-action \
        --boundaries docs/receipts/full_run/receipts.json \
        --out docs/receipts/parity/smb_full_2026-09-03

The 2026-09-01 recipe was two commands plus a hand-built reference tape
plus a hand-written comparison, and each of those was a place to guess a
convention. `scripts/mesen_parity.py` runs both sides, sweeps the input
phase, proves the tape reproduces its own lineage first, and writes the
receipt.

Wall time on an M-series Mac, load average 12 to 18 with other work on
the machine: nes_core side 134.6 s, phase sweep 4 x ~12 s, Mesen full
run 327.7 s, 12 minutes end to end.

## Why this is a fork and not a harness artifact

The 2026-09-01 Bubble Bobble NOT HELD verdict was withdrawn because the
tape had been fed at the wrong input phase and without the materialize
block (`../bubble_bobble_mesen_2026-09-01/RULING.md`). Four independent
things rule that class out here.

1. **The phase was swept, not assumed.** Four Mesen runs at phases 0, 1,
   2 and 3 over a 4,000-frame prefix, each scored at five row offsets;
   the full table is `phase_sweep` in the receipt. Phase 1 at offset 0
   wins on median differing bytes per frame by nearly 3x (36 against 99,
   106 and 120 for the other phases' best offsets). A wrong phase is
   what the sweep exists to catch.
2. **A wrong phase breaks at frame 1, not frame 58,166.** The withdrawn
   Bubble Bobble run's Mesen side was 16 frames late at the very first
   title-screen transition. Here the two sides agree on every one of
   world, level, opermode and lives at 15 consecutive level boundaries,
   with 8 to 10 differing RAM bytes at those rows.
3. **No other row offset rescues it.** `full_length_offset_scan` in the
   receipt re-scores offsets -2 through +2 over all 124,809 rows: median
   465 to 476 differing bytes, no offset better than the fork. If the
   fork were an alignment error some offset would win.
4. **The tape reproduces its own lineage first.** `lineage_check` in the
   receipt: the frame-domain expansion of the tape, replayed at
   `frame_skip=1`, is byte-exact against the native `frame_skip=4`
   replay at all 32 boundaries. That is the ten-second check whose
   absence produced the withdrawn verdict, and it now runs before any
   Mesen time is spent.

## What was measured

| Quantity | Value |
|---|---|
| Frames compared | 124,808 (the whole tape) |
| Level boundaries agreeing on world, level, opermode, lives | 15 of 32 (1-1 through 4-3) |
| First sustained lives disagreement | frame 58,166 (nes_core 2, Mesen 1) |
| First sustained world/level disagreement | frame 59,673 (nes_core 3-x, Mesen 0-0) |
| First sustained opermode disagreement | frame 59,302 (nes_core 1, Mesen 3) |
| RAM bytes differing per frame, frames 0 to 58,165 | median 85, p90 152, max 818 (one-frame tolerance: 80 / 142 / 278) |
| RAM bytes differing per frame, frames 58,166 to end | median 591, p90 713, max 1037 |
| RAM diff at the 15 agreeing boundary rows | 8 to 10 bytes |
| Input phase | 1, swept; row offset 0 |
| Scope | CPU RAM $0000-$07FF only, no framebuffer comparison |

The pre-fork median of 85 is not comparable with the 17 the 2026-09-01
manifest reports: that run measured a different 12,000-frame banked
segment under a different alignment convention, and its own
exact-mapping median was 62.

## Reading the fork

The tape is open-loop: 31,202 button masks found by search against
nes_core's own enemy positions and timing, with nothing anchoring them
to the game's state as they replay. The repo already names this
brittleness for Castlevania
(`scripts/tracing/nes_core_cv_ram_dump.py`, "the expected open-loop
brittleness of unanchored frame slicing"). What this run adds is where
it bites for Super Mario Bros: not in the first minutes, and not at a
level transition, but 16 minutes in, inside 4-4, on a death that a few
frames of accumulated drift is enough to cause.

This receipt does not decide whether the cause is an nes_core fidelity
gap or drift with no single culprit. It fixes the frame, and it says
plainly that the ending is reached on nes_core and not on Mesen 2.

## Hash-pinned files

Committed here:

    parity_receipt.json      the receipt the bank gate reads
    mesen_tape_dump.lua      the Lua that drove Mesen, paths substituted
    mesen_run_final.log      the full run's command line and exit
    mesen_parity_run.log     the whole run, sweep table included
    SHA256SUMS               sha256 of the four files above

Not committed, 255 MB each, pinned by hash in `parity_receipt.json`:
`nes_core_ram.bin` (`nes_core.sha256`) and Mesen's `mesen_ram_final.bin`
(`mesen_ram_dump_sha256`), 124,809 and 124,810 rows of 2,048 bytes. The
Mesen input tape (`mesen_tape_sha256`, 124,810 bytes) is one leading
no-op frame followed by each of the 31,202 action bytes repeated four
times; rebuild it from `full_tape.npy` rather than storing it.

Paths inside these files carry two substitutions, recorded in the
receipt's own `path_substitutions`: `<repo>` for the repository root and
`<out>` for the run's output directory.
