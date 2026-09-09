# gate_opener smoke block, castlevania, 2026-09-08

**The gate did not arm. `gate_armed_secs` read 0 and `gate_admitted` read
0 in all 17 progress rows, so the KEY_BLIND arm pool is k = 2,
`baseline` against `ortho`, by the grant's own fallback rule.**

The K0 halt on `gate_opener` was lifted for exactly this one block and
for nothing else. `src/forge/registry.py:305` still reads
`status="K0-HALTED"` and this receipt does not move it.

## This is not a granted block

It ran outside every FORGE grant. It writes no FORGE ledger entry, it
spends no grant's block ceiling, and it counts against nothing. Three
facts rather than an assurance:

* The plan carries `"grant_entry": null`
  (`plan.json`). `src/forge/block.py::run_block` therefore could not have
  run it at all: `_grant_anchor_present(None, ...)` returns False at
  `block.py:956` and `run_block` refuses `no_grant_anchor` at
  `block.py:1596-1597` before anything launches. The block was launched
  directly for that reason, and the plan says so in its `grant_note`.
* Nothing under `runs/forge/` was written.
  `find runs/forge -newermt "2026-09-08 19:18"` returned no rows, against
  a launch at 19:19 local. `runs/forge/attended.jsonl` still carries its
  16:46 mtime and `runs/forge/blocks.jsonl` its 2026-09-07 one.
* No claim moved. `CLAIMS.md`, `README.md` and `src/forge/registry.py`
  are untouched by this commit, which adds only the files under this
  directory.

## What ran

| field | value |
|---|---|
| wall | `cv_hall` (castlevania block 3 hall) |
| arm | `gate_opener`, `--gate-opener enumerate` |
| repo HEAD | `987a725003420daf9d93d13bcc9fe93509191633` |
| solver commit in the run header | `987a72500342` (`run/gate_header.json`) |
| launched | 2026-09-09T02:19:06Z |
| ended | 2026-09-09T02:35:49Z |
| wall clock | 1003 s, against a 1000 s deadline |
| exit code | 0, `stop` = budget (`[go_explore_solve] done:` at the tail of `run/block.log`) |
| loadavg at launch | 2.86 / 3.42 / 3.40 |
| root state | `runs/cv_chain_hw2/entrances/entrance_after_2.state` |
| root sha256 before and after | `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11`, byte identical on both readings |
| nes_core | `nes_core.abi3.so`, sha256_16 `83eae02ca5152764` (`run/archive.stats.json`) |
| solutions banked | 0 (`run/archive.stats.json`) |

The command, verbatim, from `plan.json`:

```
.venv/bin/python scripts/go_explore_solve.py \
  --root-state runs/cv_chain_hw2/entrances/entrance_after_2.state \
  --profile configs/castlevania.yaml \
  --hw-flags reset_alignment,mmio_read_timing,dmc_stall_timing,nmi_poll_timing \
  --minutes 16.6667 --workers 4 --seed 0 \
  --out <scratch>/out \
  --gate-opener enumerate --gate-pin-secs 600 --gate-target-typed
```

Nothing wrapped the emulator. No `nice`, no `env`, no `time`, no
`xargs`; the only decoration is a stdout redirect into
`run/block.log`. A `pgrep` check taken once before launch, from a
command line that did not itself contain the pattern, returned one row,
and that row was this session's own monitor shell (a `/bin/zsh -c` whose
argv contains the literal `pgrep -fl go_explore_solve`). After excluding
shell-snapshot shells the check was empty, and `pgrep -fl
'pytest|cargo|nes_core|make '` was empty too. No second solver, no
pytest, no cargo, no make ran on this box while the block held it.

### Where the bounds came from

* **1000 s.** The proposal's block length,
  `2026-09-08-forge-grant-2/PROPOSAL.md:16` ("1000 seconds a block").
  `--minutes 16.6667` is 1000.0 s, enforced by the deadline at
  `scripts/go_explore_solve.py:8593` and `:8937`.
* **`--gate-pin-secs 600`.** The mined CV-hall default, stated in the
  flag's own help at `scripts/go_explore_solve.py:9727-9736` and in
  `docs/proposals/GATE_OPENER_CAMPAIGN_2026-08-11.md:26`. The flag is
  required whenever the arm is on and the solver derives nothing
  (`resolve_gate_pin_secs`, `:3605-3615`).
* **`--gate-target-typed`.** An instrument attestation only, in the
  sense `docs/proposals/GATE_OPENER_CAMPAIGN_2026-08-11.md:227-229`
  fixes: no typed-corpus row is asserted and no class standing is
  claimed. Castlevania reads `UNRESOLVED-CONCENTRATED`, not TYPED
  (`docs/receipts/dispatch/k_falsifier_2026-08-10.md:483-485`), and
  there is no GATED class left to claim. The flag is passed because
  `gate_armed` is False forever without it
  (`scripts/go_explore_solve.py:3618-3633`), so a smoke block that
  omitted it would measure the flag rather than the wall.
* **Everything else at argparse defaults**: `--gate-sweep-frac 0.10`,
  `--gate-sweep-roots 16`, `--gate-sweep-repeats 2`,
  `--gate-arm-cadence-secs 60.0`, `--gate-band 24`,
  `--gate-sham-roots 4`, and no `--gate-axes` sidecar, because none
  exists for castlevania under `docs/receipts/probes/`.
* **Root state, profile, hw-flags, workers, seed** are identical to the
  last granted block,
  `docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/pilot_0_plan.json`.

## The readings

Re-derive the whole table from the committed rows and nothing else:

```
cd docs/receipts/forge/smoke/gate_opener_2026-09-08
python3 derive_series.py run/progress.jsonl
```

Its output is committed verbatim as `series.txt`.

```
row elapsed_s max_gx  cells   band   gain  5%peak stall?  armed armed_s sweeps  cand admitted
  1        60    751    590    419           21.0  False  False       0      0     0        0
  2       120    751   1151    978    559    48.9  False  False       0      0     0        0
  3       180    751   1671   1489    511    74.5  False  False       0      0     0        0
  4       240    751   2113   1930    441    96.5  False  False       0      0     0        0
  5       300    751   2387   2198    268   109.9  False  False       0      0     0        0
  6       360    751   2632   2426    228   121.3  False  False       0      0     0        0
  7       420    751   2835   2609    183   130.5  False  False       0      0     0        0
  8       480    767   3188   2897    288   144.8  False  False       0      0     0        0
  9       540    767   3490   3151    254   157.6  False  False       0      0     0        0
 10       600    767   3760   3392    241   169.6  False  False       0      0     0        0
 11       660    767   3922   3537    145   176.9  False  False       0      0     0        0
 12       720    767   4048   3640    103   182.0  False  False       0      0     0        0
 13       780    767   4243   3809    169   190.5   True  False       0      0     0        0
 14       840    767   4411   3940    131   197.0   True  False       0      0     0        0
 15       900    767   4601   4069    129   203.5   True  False       0      0     0        0
 16       960    767   4781   4215    146   210.8   True  False       0      0     0        0
 17      1000    767   4884   4287     72   214.4   True  False       0      0     0        0
```

**`gate_armed_secs` = 0 and `gate_admitted` = 0.** Also 0 across all 17
rows: `gate_sweeps`, `gate_programs`, `gate_candidates`, `gate_cross`,
`gate_injections`, `gate_sweep_steps`, `gate_wall_hits`. `gate_sham_yield`
is `null`, which is the never-measured reading and not a clean null
(the `gate_counters()` factory at `scripts/go_explore_solve.py:3682`,
`"sham_yield": None` at `:3700`).

The `admitted` reading is not independent evidence. `admitted`
increments only inside `_gate_sweep`
(`scripts/go_explore_solve.py:8446`), which is reachable only through
`_gate_maybe_sweep`, and that returns early at `:7981-7982` when
`_gate_armed(now)` is False. An arm that never armed could not have
admitted anything. The reading that carries the information is
`gate_armed_secs`.

## Why it read zero

`gate_armed` is a conjunction of four clauses
(`scripts/go_explore_solve.py:3618-3633`). Two of them held throughout:
the mode was `enumerate`, and `--gate-target-typed` was passed. The
other two were never true at the same moment inside the bound.

**The band-growth clause became true at 780 s, not before.**
`band_growth_stalled` needs the last three of four checkpoints each to
grow by less than 5 percent of the series peak
(`scripts/go_explore_solve.py:3663-3679`). The `stall?` column above is
that predicate recomputed by `derive_series.py` over the committed
`band_cells` series, because the solver publishes the conjunction and
never the conjuncts. It first reads True at row 13, `elapsed_s` 780. The
band was still gaining 183 to 559 cells a minute through row 7.

**The pin clock was reset at roughly 480 s and could not reach 600 s
again inside the bound.** `max_gx_in_max_area` reads 751 through row 7
(420 s) and 767 from row 8 (480 s) on, so the frontier advanced once, in
the interval (420, 480]. A frontier advance overwrites `_pin_time`
(`scripts/go_explore_solve.py:5513`, `:5570`), and `_gate_armed` reads
that same clock. At `--gate-pin-secs 600` the earliest the clause could
be true again is between 420 + 600 = 1020 s and 480 + 600 = 1080 s.
Both are past the block's 1000 s deadline.

So the two clauses never overlapped: the band conjunct opened at 780 s,
and the pin conjunct closed at about 480 s and did not reopen before the
run ended. That is arithmetic over the committed rows, stated as
arithmetic. It is not a prediction that a longer or differently pinned
block would arm, and this receipt makes no such claim.

## The verdict, and what it does and does not license

The rule was fixed in advance and is applied as written. From the signed
proposal, `PROPOSAL.md:175-179`, and from `design.md:169-177`: if
`gate_armed_secs` or `gate_admitted` reads zero, the arm is inert on this
wall, it belongs out of the pool, and the KEY_BLIND pool is k = 2,
`baseline` against `ortho`.

**k = 2.**

At k = 2 and 20 blocks, 10 per arm, 18 degrees of freedom, the interval
rule validates at 80 percent power above 13.07 percent and fails below
-1.78 percent, a null arm reads FAIL 55.4 percent of the time, and the
argmax recommendation resolves 6.18 percent at `delta = 0.05`. The
13.07 percent is `design-r2.md:231-233`; the other three are
`implement/claims-entry.md:128` and `:369-373`, both under the grant 2
report directory. The 8.74 percent that the proposal's line 5 quotes for
k = 2 is the ten-block column, m = 5, and is not this fallback's figure
(`implement/claims-entry.md:373-375`).

What this receipt supports: `gate_opener` did not arm on castlevania in
one 1000 s block at the proposal's stated bounds, on this commit, at this
root state.

What it does not support: any statement that the mechanism is unsound,
that it cannot arm at other bounds, or that it would arm if given more
time. One block is one block. The K0 verdict it was halted under is
unchanged by this run.

## What was not changed

* `src/forge/registry.py` still reads `status="K0-HALTED"` at `:305`.
  `grant_pool` (`registry.py:625`) therefore still leaves `gate_opener`
  out of the KEY_BLIND pool, which is the standing state this reading
  confirms rather than the state it changes.
* No FORGE ledger entry was written, in `CLAIMS.md` or anywhere else.
* Nothing was pushed.
* The shared root state is byte identical before and after.

## Files

| file | what |
|---|---|
| `plan.json` | the exact command, the bounds, and their provenance |
| `run/progress.jsonl` | all 17 progress rows, the primary evidence |
| `run/block.log` | full stdout, including the `[gate] header` line and the run's own `done:` summary |
| `run/gate_header.json` | argv, commit, seed, workers, root sha, gate knobs, `gate_arm_floor_secs`, loadavg, basis |
| `run/archive.stats.json` | terminal archive counts and hw provenance |
| `run/roots.json`, `run/stasis.json` | the run's other sidecars |
| `derive_series.py` | re-derives the table from `run/progress.jsonl` alone |
| `series.txt` | that script's committed output |
| `SHA256SUMS` | sha256 of every file above, paths repo relative |

`archive.pkl` (104 MB) and `traces.pkl` (3.7 MB) are not committed. They
carry no gate telemetry: every gate counter this receipt turns on lives
in `run/progress.jsonl`.
