# Receipt: King Neptune's Adventure boot fix (known-board header fixup)

2026-12-28. Single-ROM delta receipt in the form of
`mapper105_boot_fix_2026-09-02.md`. This receipt does **not** move the
library count: 790/796 stays until a full-library re-scan says otherwise.

## The bug

`King Neptune's Adventure (USA) (Unl).nes` is one of the five static ROMs
in `full_census_2026-09-08.md`. Its iNES header declares mapper 1 (MMC1)
with 32 KB PRG + 32 KB CHR (65,536 accounted bytes), but the file carries
98,304 payload bytes and the cartridge is a Color Dreams board
(COLORDREAMS-74*377; NesCartDB profile: mapper 11, 64 KB PRG + 32 KB CHR,
vertical mirroring). Loaded as headed, the last 32 KB of the payload —
the real CHR — is never read, and the second 32 KB "CHR" is really PRG
bank 1. Read as MMC1, the game's single-write bankswitch helper never
completes the serial protocol; the title never enables rendering.

## The fix

`cartridge.rs`: an MD5-keyed known-board fixup table (key domain = the
header-accounted PRG+CHR MD5 the loader already computes). On a hit with
larger corrected sizes, the remaining stream bytes are read and the
PRG/CHR split is redone over the full payload. King Neptune entry:
mapper 11, 64 KB PRG, 32 KB CHR, vertical mirroring.

## Measurement

Probe: a headless integration test driving the core `Nes` directly
(no Python env) under the census scanner's schedule — Start 8f/120,
A-burst at f%120==60..63, random bytes from frame 1500 at p=0.5
(xorshift64 seeded 314159265 in place of the census's Python
`random.Random(314159265)`; the pre-1500 phase is byte-identical).
3,000 frames, FNV-1a over each XRGB8888 framebuffer.

Dump identity (same file as the census library):

- size 98,320 bytes; header mapper 1, PRG 2x16K, CHR 4x8K
- md5(payload[:65536]) = `c3c63dac0ba8466f421b1d1ad540edeb` (census MD5)
- sha256 = `b7a856d52a79f6af49c508b3ae289f3b54bab5bb4b49e73d2fc2a210d9b1eb5f`
  (census receipt sha256)

| run | loaded as | distinct hashes / 3000f | first change |
|---|---|---:|---:|
| baseline (HEAD) | mapper 1, Horizontal, PRG 32768, CHR 32768 | 1 (static) | — |
| fixed | mapper 11, Vertical, PRG 65536, CHR 32768 | 401 (live) | frame 8 |

Fixed-run md5 over corrected slices: `c0dfe24dedeb3c704a51d3688a2e161d`
(full-payload MD5). Screenshots at frames 300/1500 show the game's help
text ("BUBBLE BOMB— … LIGHT SHOT— …") and Treasures screen rendering
correctly; baseline frames are one uniform gray frame throughout.

## Gates

- New unit tests: fixup table contents, trailing-payload-backwards-
  compatibility, mapper-144 bus-conflict mechanism (see PR body).
- `cargo test --lib`: 761 passed, 0 failed, 1 ignored (Linux sandbox;
  `make parity` not run — rerun on the macOS/Apple-Silicon target
  before merge per CONTRIBUTING).

## Scope

King Neptune only in this receipt. The same PR also adds the Death Race
mapper-144 decode (NESdev iNES mapper 144: AGCI 50282 board, ROM bit 0
always wins bus conflicts) with unit tests only; no Death Race dump was
available for a boot receipt, so that half is labelled unverified there.
Mach Rider, Mario Bros. and Pugsley's Scavenger Hunt are untouched.
