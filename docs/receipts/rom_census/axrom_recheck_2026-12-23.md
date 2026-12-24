# Mapper 7 boot check, 2026-12-23

**790 of 796** unique images showed framebuffer motion. Five remained
static and one had a truncated header. All 32 mapper 7 images showed
motion after the fix. The [before and after results](axrom_recheck_2026-12-23.csv)
identify each mapper 7 image by its existing census digest. The other
764 entries retained their [September classifications](full_census_2026-09-08.csv).

## What changed

At `e43f94b`, every mapper 7 bank write was ANDed with a ROM byte.
Eight previously live images stayed static. All 32 mapper 7 headers
in this library leave the board variant unspecified. At `ac78e81`,
the emulator applies AND conflicts to submapper 2 and uses direct writes
for submapper 1. It also uses direct writes as a compatibility default
for unspecified images. The [NESdev submapper reference](https://www.nesdev.org/wiki/Submapper)
describes the board variants. Unit tests cover bank selection and
nametable mirroring for both write paths.

## Method

1. Build with `make build`. Match the library against the September census by
   path, file size, and recorded digest. All 796 entries matched.
2. Use `scripts/rom_library_scan.py` to check 300 neutral frames and then
   check for a changed framebuffer in a fresh environment with the default
   scripted inputs. Use 300 frames for the initial motion check. Repeat the
   15 unresolved entries with the full 3,000-frame window.
3. Rebuild after changing mapper 7. Repeat all 32 affected images using
   300 neutral frames and the full 3,000-frame motion check. Combine these
   results with the unaffected entries from step 2.

For a fresh run with the full motion window on every image, use
`.venv/bin/python scripts/rom_library_scan.py --roms-dir roms --out /tmp/nes-census`.
The scanner detects a changed framebuffer. It cannot establish that input
works throughout a game or that a level can be completed.
