# Solver storage and diagnostics

Run these commands from the repository root after `make build`.

## Archive storage

The solver keeps recently written states as raw bytes. When the hot tier
fills, it compresses older states in memory. Reading a compressed state
leaves it in its current tier. Existing archives load in their original
format. A resumed state enters the new storage policy on its next update.

| Solver option | Default | Effect |
| --- | --- | --- |
| `--archive-tier` | `on` | Use `off` to keep every state uncompressed. |
| `--archive-tier-hot` | `4096` | Number of raw states to retain. Zero compresses on every store. |
| `--archive-tier-warm` | `0` | Maximum compressed states in memory when a spill directory is set. Zero keeps them all in memory. |
| `--archive-tier-dir` | `GX_ARCHIVE_TIER_DIR` if set | Directory for the spill file. Without a directory, compressed states stay in memory. |

To limit the compressed tier, add both a positive warm limit and a
directory to your usual solver command. For example, with a drive mounted
at `/Volumes/Training`, use `--archive-tier-warm 50000 --archive-tier-dir "/Volumes/Training/solver-cache"`.
The parent must exist. The store checks the mount point for paths under
`/Volumes`. Use a separate directory for each concurrent run. Spill files
grow by appending data. Keep the normal archive for resume.

## Lock objectives

The default `--lock-objective off` keeps ordinary selection. The available
objectives are `yield`, `survival`, `novelty`, and `latch`. With `latch`,
the solver compares changes in RAM against a no-input replay starting
from the first cell the trajectory entered inside the lock. It caches
one control per entry key. A failed probe gives no credit.

The default pin time is 300 seconds. The default control runs for 128
steps and a change must persist for eight observations. Check
`lock_armed_secs`, `lock_cells`, and `lock_probe_cache` in progress records
to see when the objective starts probing. Run
`.venv/bin/python scripts/go_explore_solve.py --help` for the complete options.

## Show rotation

Run a two-segment scheduler check without a ROM, live feed, or encoder.

```sh
.venv/bin/python scripts/show_rotation.py --selfcheck
```

A successful run prints `selfcheck: OK` and the output directory. The
scheduler journals segment progress for resume. Live integrations supply
a `components_fn` to `ShowRotation` in Python. The standalone CLI has no
production component commands configured. The watchdog defaults to
monitoring with no recovery arms or destructive actions enabled.

## Local test data

The synthetic backward-curriculum and odometer tests use the recorded
entrance if present. With the local ROM and no entrance file, they replay
the live show's boot inputs into a temporary directory. This only supplies
test data. It does not reconstruct historical training runs.

Reference verification needs the original evaluation receipts and model
weights. Use `.venv/bin/python -m pytest tests/test_interference_falsifier.py -rs`
to list unavailable inputs. When the checkpoint directory is present, a
missing file or mismatched checksum fails verification.
