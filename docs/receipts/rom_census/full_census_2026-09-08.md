# BL-26 receipt: full-library ROM census re-derivation

2026-09-08. The README's `793 of 796` was never a re-run of the full 796-ROM
library at the scanner's own static-check depth. It was one full scan (date
unrecorded in any surviving receipt) carried forward by three single-ROM
deltas (`mapper228_boot_fix_2026-09-02.md`, `mapper105_boot_fix_2026-09-02.md`,
`mapper37_boot_fix_2026-09-02.md`), each of which re-checked only the ROM it
moved plus a handful of neighbours, at `--static-frames 300`, not the
scanner's default 3000. This receipt is the first full re-scan since those
three fixes landed, at the scanner's own defaults.

## Build

The scanner imports the `nes_core` Python extension, and the `.venv`
extension predates all three fix commits (`shasum -a 256` of
`.venv/lib/python3.11/site-packages/nes_core/nes_core.abi3.so` matched
`0860113700e3a8f4ba0117d4acc07264ce93dfa9a11696894bf66b4f5a07973f`, the exact
hash recorded in `mapper105_boot_fix_2026-09-02.md`, which predates
`eba438b` (mapper37 fix, 2026-09-03 01:19:42), `c614b83` (Jackal fix,
2026-09-03 11:07:44) and `970e61d` (pool open-bus fix, 2026-09-03 11:50:20)).

To run the census against the current tree without writing to the repo or
its `.venv`, `nes_core/` was `rsync`'d to scratch and built there with
`maturin build --release`, following the method `mapper37_boot_fix_2026-09-02.md`
established. The wheel was unpacked and its directory put on `PYTHONPATH`
ahead of `.venv`'s site-packages; the repo's own `.venv/bin/python` ran the
scan.

```
git -C /Users/stits/Documents/macos-emulation-and-training rev-parse HEAD
3a2d6864af43f9a369b4c304a7964993c067ccd3

shasum -a 256 <scratch>/build/wheel_unpacked/nes_core/nes_core.abi3.so
bc6787f28f9c15c9c8d9b1c130f5cc0a2f093e0934d71e6e40d47d3689b4d879
```

The built `.so` hash differs from the stale `.venv` hash above, confirming
the scan ran against a fresh build at HEAD 3a2d6864, not the stale extension.
Nothing in the repo or its `.venv` was modified; the wheel and its unpacked
copy live only under scratch.

## Method

`scripts/rom_library_scan.py`, unmodified, run once (this is a full-library
scan, not a per-ROM delta; the queue row's instruction was one run):

```
PYTHONPATH=<scratch>/build/wheel_unpacked .venv/bin/python scripts/rom_library_scan.py \
  --roms-dir roms --workers 8 --frames 300 --timeout 15 \
  --out <scratch>/BL-26/full_census_2026-09-08
```

`--static-frames` was left at the scanner's own default (3000), not the 300
used by the three delta receipts this supersedes, 300 frames misreads slow
boots (the 2026-09-01 hang re-probe found one ROM whose first framebuffer
change was at frame 783, past a 300-frame window). The static-check schedule
is periodic Start/A bursts followed by random input from frame 1500, hashing
the rendered framebuffer every frame; a ROM is `static` only if the hash
never changes across all 3000 frames.

Detached with `nohup`, log at `<scratch>/BL-26/census/scan.log`.

## Result

```
found 796 unique .nes files; workers=8 frames=300 timeout=15.0s static-check=3000f
...
done in 597.8s, 795/796 ok (99.9%)
  static-check: 790 live, 5 static
```

**790 of 796** library ROMs boot into a live screen (at least one
framebuffer change in 3000 frames under the scripted Start/A-burst-plus-
late-random-input schedule, this measures "not frozen at boot," not
playability). One load failure, five static screens.

This is **not** the number the queue row expected. The row's working
hypothesis was that landing the mapper 2 and mapper 37 boot fixes would move
the count from 793 toward 795 (two known statics resolved, none newly
found). That is half right: both previously-known static ROMs are now
confirmed live , 

```
Jackal (USA).nes                                          | status ok | motion live | hashes 1495
Super Mario Bros. + Tetris + Nintendo World Cup (...).nes  | status ok | motion live | hashes 837
```

,  but a full re-scan at the scanner's own 3000-frame depth surfaces five
different ROMs as static that no prior receipt ever named, because no prior
receipt ever re-checked the full library at this depth. Net effect: **N
moves from 793 to 790**, not up.

### The five static ROMs

| ROM | mapper | distinct hashes (3000 frames) | status |
|---|---:|---:|---|
| Addams Family, The - Pugsley's Scavenger Hunt (USA).nes | 1 | 1 | ok, static |
| Death Race (USA) (Unl).nes | 11 | 1 | ok, static |
| King Neptune's Adventure (USA) (Unl).nes | 1 | 1 | ok, static |
| Mach Rider (Japan, USA) (Rev A).nes | 0 | 1 | ok, static |
| Mario Bros.nes | 0 | 1 | ok, static |

All five load cleanly, run the full 300-frame base pass and the full
3000-frame static-check pass with no error, no timeout, and no crash
(`frames_run` 300, `status` `ok` in every row of the CSV), the framebuffer
simply never produces a second distinct hash. Mappers 0 and 1 are the two
best-covered mappers in the library (59 and 227 ROMs respectively, both at
100% load-ok), so this is very unlikely to be a mapper defect; the more
likely explanation is that these five titles need an input this scanner's
schedule does not send (a different button, a longer wait, two controllers)
to leave their title screen. This receipt does not diagnose that; it reports
what the scanner measures.

### The one load failure

| ROM | status | error |
|---|---|---|
| Yoshi (USA).nes | header_parse_err | failed to parse iNES header for Yoshi (USA).nes: failed to fill whole buffer |

Same failure as every prior receipt: a truncated dump, not an emulator bug.

## Mapper coverage

Every mapper with at least one ROM in the library loads 100% of its carts
(`ok` status; see the scanner's own `full_census_2026-09-08.md` summary,
banked alongside this receipt). This receipt does not evaluate the separate
claim "every supported mapper passes at 100% on its carts" against the
`motion` field, that claim and its README site are BL-15's, not this row's.

## Artifact and repo hashes

```
git -C /Users/stits/Documents/macos-emulation-and-training rev-parse HEAD
3a2d6864af43f9a369b4c304a7964993c067ccd3

shasum -a 256 <scratch>/build/wheel_unpacked/nes_core/nes_core.abi3.so
bc6787f28f9c15c9c8d9b1c130f5cc0a2f093e0934d71e6e40d47d3689b4d879
```

ROM sha256 (`shasum -a 256`, header included):

```
6038f5d85b862d5c8a896da8d73f94fa6d6446698a20cd76a83b12a757adc20c  roms/Addams Family, The - Pugsley's Scavenger Hunt (USA).nes
75c7942080ab33d0c6a6d77ed17d0a36e4c2ecaee6031e99f5fdb9c90a624853  roms/Death Race (USA) (Unl).nes
b7a856d52a79f6af49c508b3ae289f3b54bab5bb4b49e73d2fc2a210d9b1eb5f  roms/King Neptune's Adventure (USA) (Unl).nes
a5de7fe7587dd67170d8a5a3631a64dc831caabeca1783a5758bc8aa8adad568  roms/Mach Rider (Japan, USA) (Rev A).nes
da61b929f35909df71f67e0c119fb5d861b1342d8e54de1e7152a23e0affed18  roms/Mario Bros.nes
a0bbda8c22f5cf60e9378da06df9ed1127430afd83d6a135c4d0691b36c7bfee  roms/Yoshi (USA).nes
```

Full per-ROM CSV: `full_census_2026-09-08.csv` (this directory), 796 rows.
Full per-ROM JSON and the scanner's own auto-summary were produced alongside
it in scratch and are not banked in the repo (`full_census_2026-09-08.csv` is
the receipt of record; the JSON is a superset of the same rows with no
additional per-ROM field the README cites).

## What this receipt does not cover

This is one run, not a cross-checked pair. The three prior delta receipts
each ran twice (or compared base vs. fix) because they were re-deriving a
single contested ROM; this receipt is a full 796-ROM baseline sweep, and the
queue row's own instruction was to run it once. A future fix round that
moves one of the five newly-found static ROMs should follow the delta
receipts' two-run form, the same way `mapper37_boot_fix_2026-09-02.md` and
`mapper105_boot_fix_2026-09-02.md` did.

This receipt does not diagnose why the five ROMs read static, and does not
claim they are emulator bugs as opposed to an input-schedule gap in the
scanner. It also does not touch `README.md:1119-1121` ("Every supported
mapper passes at 100% on its carts"), which is BL-15's sentence and out of
this row's scope.

## README sites updated

`README.md:5` (headline count, `793 of 796` becomes `790 of 796`); `:182-184`
(Mesen-fidelity paragraph, `793 of 796` becomes `790 of 796`, "two static
screens" becomes "five static screens", receipt citation moves to this
file); `:562-566` (Broad-compatibility bullet, `793 of 796 (99.6%)` becomes
`790 of 796 (99.2%)`, the named static-ROM list becomes the five above,
receipt citation moves to this file); `:873-874` (`793 of 796 (99.6%)`
becomes `790 of 796 (99.2%)`); `:1116-1119` (mapper-summary bullet, `793 of
796 = 99.623%` becomes `790 of 796 = 99.246%`, receipt citation moves to
this file; the following sentence, "Every supported mapper passes at 100% on
its carts," is left untouched per BL-15's scope); `:1237` (Limitations
header count, `793/796` becomes `790/796`); `:1267-1269` ("All 796 library
ROMs booting" bullet, "two ROMs (mappers 2, 37)" becomes the five newly-found
ROMs by name, mappers 0, 1 and 11).
