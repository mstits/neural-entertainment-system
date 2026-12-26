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

## Room exploration

The [continuous Zelda example](receipts/zelda_adventure/README.md#repeat-the-search)
starts from an equipped overworld save. The solver may restore archive
cells during search. It does not load the live navigation CNN.

```mermaid
flowchart TD
    Draw["Selection draw"] --> Deep{"Deep draw?"}
    Deep -->|yes| Mode{"Room exits enabled?"}
    Mode -->|yes| Exit["Least-tried unconfirmed side"]
    Mode -->|no| Band["Linear frontier band"]
    Deep -->|no| Other["Other enabled selectors"]
    Exit -->|no eligible cell| Other
    Band -->|no eligible cell| Other
    Exit -->|selected| Burst["Restore and explore"]
    Band -->|selected| Burst
    Other --> Burst
```

The opt-in flag `--room-exits` requires a room fingerprint profile,
ordinal bytes in `room_sig` and positive `--room-bias` and `--deep-bias`.
A room side is eligible when the cached boundary has cells but no
confirmed outgoing edge in that direction. The selector chooses among
least-tried sides, breaks ties randomly, and prefers a less frequently
selected cell among three samples. Barren-cell filtering still applies.
The macro scheduler may then hold a direction near that side.

| Progress field | Interpretation |
| --- | --- |
| `sel_deep` | Size of the linear candidate set at the last cache refresh. Older builds could report a spurious zero. |
| `exit_picks` | Selections by the new arm in this process. |
| `sides_tried` | Distinct room and direction pairs selected by that arm. |
| `router_picks` | Selections by the existing room router. |
| `route_macros_injected` | Directional macros actually injected on routed bursts. |
| `rooms` | Interned fingerprints across search branches. Multiple fingerprints may represent one location. |

The adventure profile has `level_key: []` and `no_clear_predicate`.
Its zero solutions field carries no evidence about the ending. To check
a selected route, replay its actual button masks, including the initial
neutral step, from the declared save.

## When progress stalls

Inspect the run's `progress.jsonl` alongside its active flags. Use
`make diagnose RUN=runs/your_run` or `make diagnose BUNDLE=path/to/bundle`
to prepare a diagnostic brief. A brief needs interpretation. Compare
changes under equal budgets and report coverage separately from clears.
The [FORGE specification](proposals/FORGE_SPEC_2026-09-01.md) and
[claims policy](../CLAIMS.md) describe how proposed mechanisms are evaluated.
