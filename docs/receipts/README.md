# Evidence index

Use [the runbook](../README.md) for commands and [the claims policy](../../CLAIMS.md)
for what these measurements support. This index points to the relevant
experiments without changing the original records.

## What can I verify?

| Record | Included | Local dependency | Verification target |
| --- | --- | --- | --- |
| [Mario full run](full_run/VERIFY.md) | Input tape, hashes, level records | Matching game for live replay | Sequence of 32 levels and final operating mode |
| [Zelda continuous adventure](zelda_adventure/README.md) | Search summaries and one input trajectory | Matching game and equipped save | Endpoint RAM, nametables and RGB |
| [Zelda pixel pilot](zelda_pixel_pilot/README.md) | Training and control inputs, six measurements | Game, equipped save and MPS for fitting | Offline action prediction |
| [Zelda live navigation](zelda_live/README.md) | Starts, decisions and ordered milestones | Game and equipped save for replay, MPS for retraining | Finish and disturbance recovery rates |
| [Bubble Bobble](bubble_bobble_chain_census_2026-09-02.md) | Census of chained progress | Local chain files to recompute | Contiguous progress and split round |
| [Mapper 7](rom_census/axrom_recheck_2026-12-23.md) | Before and after measurements | Matching local library to rescan | Affected mapper images and combined motion total |
| [Save and restore](readme_uncited_2026-09-09/bench_save_restore_2026-09-09.json) | Timing samples | Comparable build and hardware to repeat | Operation latency for that workload |

The [Mesen timing analysis](mesen/fork_54536_2026-09-08.md) explains
why completion of the fixed-cycle Mario tape on the local core and
divergence on the independent emulator can both be true.

### Reading Zelda results in order

1. The [initial dungeon attempt](zelda_l1/README.md) records why a
   specific entrance check failed. The [later entrance record](zelda_l1/door/README.md)
   provides the successful 509-step walk. These are historical snapshots.
2. [Dungeon search](zelda_l1/run7/README.md) asked which observations
   affected the archive. Later [continuous search](zelda_adventure/README.md)
   permitted trips back outside. Search can restore states.
3. [Imitation from two tapes](zelda_pixel_pilot/README.md) exposed
   the limits of matching individual controller decisions. The
   [live experiment](zelda_live/README.md) measures the consequences of
   a network's own decisions. Its training data came from a scripted
   teacher, independently of those search archives.

### How to preserve a new experiment

Keep the start definition, hashes, frame mode and input cadence with
the run. Identify the code revision, seed, evaluation budget, controls
and failure cases. Distinguish the data bundled here from machine-local
artifacts. Put a new measurement in a new file and link to its predecessor.
Keep the original measurements intact, including negative results.
