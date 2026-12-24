# Zelda continuous adventure pilot

This is a Go-Explore search experiment. The solver can restore states while
searching. The selected route plays forward from one overworld save with
the sword already equipped. The local ROM and save are required and are
excluded from this receipt.

## Replay the selected route

Run from the repository root with the built Python environment.

```sh
.venv/bin/python scripts/verify_adventure.py
```

[route.json](route.json) contains input masks and SHA-256 digests. From the
exit run, the selected archive cell maximized the pair (transition count,
trace length). Its trace has 638 action indices. The tape includes the initial
neutral solver step, then each action converted to a controller mask.
Each mask lasts four frames, giving 2,556 frames in total. Replay matched
the archived cell's 2 KiB RAM and nametables. A neutral step after the
endpoint also matched the restored cell's next RGB frame. The receipt hashes
the continuous replay's RGB at the endpoint itself because a restored state
does not immediately redraw the frame.

## Repeat the search

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/go_explore_solve.py \
  --profile configs/zelda_adventure.yaml --root-state roms/zelda_start.state.bin \
  --workers 4 --minutes 1 --seed 1234 --max-steps 60000 \
  --room-bias 0.25 --room-exits --out runs/zelda_adventure_trial
```

For a control, omit `--room-exits` and use a fresh output directory.
Both runs ended on the time budget. Parallel scheduling can change results.

| Final sample | Search steps | Screen fingerprints | Pan edges | Fade edges | Archive cells |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Control](control.json) | 47,784 | 23 | 24 | 3 | 1,770 |
| [Room exits](exits.json) | 48,000 | 27 | 22 | 8 | 1,447 |

The new selector spent 287 selections on 95 room and direction pairs.
It uses the usual deep selection probability (0.4) to try the least
attempted sides with no known outgoing direction. Counts restart with
each process. Fades can lack a direction. A side may be a wall.
The existing room router and ordinary selection remain available.
The control predates the fix to the linear candidate counter, so its
`sel_deep` field is unreliable.

These counts span all branches. Screen fingerprints can split or merge
locations. One paired run gives no reliable estimate of improvement.
The profile allows revisits and includes four HUD signature bits in the
archive. It has no validated inventory model, menu strategy or ending
detector. The solutions counter is disabled. The next milestone is to
verify a pickup and its persistence after a return trip on one replay,
then test across seeds and build a cold-start route.

The room transition gate reuses the [settled nametable fingerprint](../room_fp/zelda_l1_2026-09-03.md)
and its two ordinal bytes at 0x804 and 0x805. The solver supplies these
values internally. The gate uses the low byte. The profile keeps the
existing four directional holds and removes the one-way dungeon restriction.
