# README UNCITED gap: what one command settled, 2026-09-09

Repo HEAD when these ran: `6cfbac4123aaf495788343347d02cd04c81f5f34`. Box was
free (no `go_explore_solve`, no pytest, cargo or forge driver) at 12:32 PDT and
stayed that way through the last command. Every command below was run once, from
the repo root unless the block says otherwise, with nothing else running.

Source of the gap list: the 2026-09-08 release audit's *What the audit could not
check, queued for the gap*. Five items are closed here. The non-aarch64 build
(#35) is not attempted: it needs a target this box does not build for.

Each item states the command, the file that holds its full output, and what the
output does and does not settle.

---

## 1. Parity gate size: the README said 148, the gate collects 149

```
$ .venv/bin/python -m pytest tests/parity/ -q -m parity --collect-only
149/150 tests collected (1 deselected) in 0.16s
exit=0
```

Full output: `parity_collect.raw.txt`.

That command line is `make parity` minus the run (`Makefile:225`:
`pytest tests/parity/ -q -m parity --timeout=60`), so 149 is the gate's own size.

The audit predicted 148 on a clone and 149 only with a local one-row
`parity_sweep.json`. That mechanism does not hold. `parity_sweep.json` is absent
from this tree (`ls: parity_sweep.json: No such file or directory`) and is
gitignored (`git check-ignore -v` returns `.gitignore:82`), yet the count is
still 149: with the sweep file missing, the parametrized case in
`tests/parity/test_library_buckets.py` collects as a single placeholder id,

```
$ .venv/bin/python -m pytest tests/parity/test_library_buckets.py -q -m parity --collect-only
tests/parity/test_library_buckets.py::test_parity_sweep_baseline_present
tests/parity/test_library_buckets.py::test_rom_stays_within_bucket_ceiling[NOTSET]
2 tests collected in 0.07s
```

so the file's presence changes which ids appear, not how many the gate reports
as a floor. 149 is what a checkout of this commit collects.

Per-file breakdown of the 149, derived from the transcript
(`grep '::' parity_collect.raw.txt | sed 's/::.*//' | sort | uniq -c`):

| File | Collected |
|---|---|
| `test_tapes.py` | 34 |
| `test_mesen_lockstep.py` | 33 |
| `test_byte_exact_fleet.py` | 18 |
| `test_tape.py` | 12 |
| `test_long_soak_byte_exact.py` | 9 |
| `test_diff.py` | 8 |
| `test_skip_render_correctness.py` | 7 |
| `test_author.py` | 6 |
| `test_lockstep_baseline.py` | 5 |
| `test_run.py` | 4 |
| `test_drivers.py` | 3 |
| `test_library_buckets.py` | 2 |
| eight files with one each | 8 |
| **total** | **149** |

Settles: the count. Does not settle: how many ids appear when a populated
`parity_sweep.json` is present, which is a maintainer-local condition.

## 2. Full-suite and fast-lane collect counts, refreshed

```
$ .venv/bin/python -m pytest tests/ -q --collect-only
6785 tests collected in 4.12s
exit=0

$ .venv/bin/python -m pytest tests/ -q -m "not slow" --collect-only
6742/6785 tests collected (43 deselected) in 4.16s
exit=0
```

Full output: `full_collect.raw.txt`, `fast_collect.raw.txt`.

The README's testing table carried 6,412 total and 6,369 fast-lane, dated
2026-09-03. Both are now stale by the test files added since. The "43
slow-marked" figure in the `make test-fast` comment is exact: 6785 - 6742 = 43.

Settles: the two counts and the slow-marked delta at this commit. Does not
settle: how many of the 6,785 pass; these are collection counts, not a run.

## 3. `cargo test --all-features`: the dyld abort reproduces verbatim

```
$ cd nes_core && cargo test --all-features
    Finished `test` profile [unoptimized + debuginfo] target(s) in 10.19s
     Running unittests src/lib.rs (target/debug/deps/nes_core-42bc540bce1c139d)
dyld[37250]: symbol not found in flat namespace '_PyExc_BaseException'
error: test failed, to rerun pass `--lib`

Caused by:
  process didn't exit successfully: `.../deps/nes_core-42bc540bce1c139d` (signal: 6, SIGABRT: process abort signal)
exit=101
```

Full output: `cargo_all_features.raw.txt`.

The audit could resolve this passage to one commit whose message verified three
other changes and not this one. It is now a measurement: the symbol name, the
SIGABRT, and rc=101 are all as the README and `CONTRIBUTING.md:42-44` state.

Settles: the whole claim, including the exit code and the symbol string. Does not
settle: nothing outstanding on this item.

## 4. ASM hit rate: the README's own re-derive command measures a different ROM

```
$ cd nes_core && cargo run --release --features asm_cpu,asm_hit_counter --example asm_cpu_demo
ROM:    synthetic 32 KB NROM arith-loop
Nes::step calls:     1000000
ASM fast-path hits:  1000000  (100.00%)
Rust fallback hits:  0  (0.00%)
exit=0
```

Full output: `asm_hit_rate.raw.txt`.

This is the command the README names for re-deriving the 99.97% figure. It runs a
synthetic arith-loop ROM built in `examples/asm_cpu_demo.rs`, whose whole program
is ported opcodes, so 100.00% is the only answer it can give. It cannot reproduce
or refute a real-ROM rate.

The one example that does take a real ROM defaults to the same ROM the 99.97%
came from, and prints hits without a denominator:

```
$ cd nes_core && cargo run --release --features asm_cpu,asm_hit_counter --example asm_vs_rust_bench
ROM:                  ../roms/Mario Bros.nes (mapper 0)
Frames rendered:      600
CPU cycles:           17868423
ASM instructions executed: 270527
exit=0
```

Full output: `asm_real_rom.raw.txt`.

Settles: that the ASM dispatch path is engaged on the current build, on both a
synthetic ROM and on Mario Bros. Does not settle: the 99.97% rate. No committed
command prints a fallback count or a total-instruction denominator for a real
ROM, so the rate is not derivable from any one command here. Closing it needs a
counter that reports both halves on a real ROM, which is a code change, not a
run.

## 5. Save/restore latency: the medians reproduce, the p99s do not

```
$ .venv/bin/python scripts/bench_save_restore.py --out docs/receipts/readme_uncited_2026-09-09/bench_save_restore_2026-09-09.json

  correctness gate: passed=True (round-trips=True, diverged-before-restore=True, blob=21164 bytes)

  [single-worker pool]
    blob:    21164 bytes
    save:    mean    2.064 us   p50    1.791 us   p99    4.166 us   (min 1.541 / max 210.708 us, n=20000)
    restore: mean    1.398 us   p50    1.125 us   p99    3.000 us   (min 0.791 / max 56.625 us, n=20000)
exit=0
```

The 16-worker phase of the same run reports save mean 1.502 / p50 1.500 / p99
1.667 us and restore mean 1.172 / p50 1.208 / p99 1.333 us, both over n=20000.
Its two banner lines are quoted in the raw capture rather than here, for the
reason under *A note on the raw captures* below.

Full output: `bench_save_restore.out.txt`. Machine-readable:
`bench_save_restore_2026-09-09.json`. Load average at start was 1.3, against the
~11-core training load the 2026-07-20 run carried.

Against the six README figures sourced to the uncommitted
`runs/emulator_bench_2026-07-20.json`:

| README figure | This run | Verdict |
|---|---|---|
| median save ~1.8 µs | 1.791 µs | reproduces |
| median restore ~1.0 µs | 1.125 µs | reproduces to the stated precision |
| p99 save ~4.7 µs (1 worker) | 4.166 µs | lower, same order |
| p99 restore ~1.3 µs (1 worker) | 3.000 µs | higher, same order |
| p99 save ~4.7 µs (16 workers) | 1.667 µs | much lower |
| p99 restore ~2.1 µs (16 workers) | 1.333 µs | lower |

The blob is 21,164 bytes, matching the tracked
`docs/proposals/archive_engine_v2_2026-08-01.md`. The correctness gate passed, so
these time real work.

Settles: "microsecond save-states" and "microsecond save/restore at scale", now
on a committed receipt taken at a commit in `main`'s ancestry. Does not settle:
the six decimals of the 2026-07-20 run. The p99s move with machine load exactly
as the README's own caveat says, and the 16-worker p99s here are a third of what
that run reported. The README now cites this file for the range and stops quoting
the old p99s as if a clone could check them.

---

## What was not attempted, and why

- **Non-aarch64 build (#35).** Needs `cargo build --target x86_64-apple-darwin`
  or a Linux target; out of scope for this pass by instruction.
- **Timing claims** (`make parity` under 2 min, `make build-pgo` ~3 min,
  `build-pgo-apply` ~15 s, `selftest-learning` ~25 s, ANE ~8x at batch 1,
  DreamerV3 end-to-end): each is a separate run, several over ten minutes.
- **The 0.65 eval rows (#23)**, the **B4 iter-80 checkpoint (#28)** and
  **`runs/ge_chain_final_b` (#7)**: these live on gitignored or external storage
  and no command on this box regenerates them.
- **The single-env nes-py figures (#25)**: the single-env path of
  `bench_vs_nes_py.py` writes no JSON, so one run banks nothing.

## UNCITED sentences left exactly as the audit left them

Fifteen of the audit's UNCITED findings are untouched by this pass. No README
sentence for any of them was edited. Numbering is the audit's finding table.

| # | README line | Claim | Why it stays |
|---|---|---|---|
| 23 | 12 | "the trainer's honest number on World 1-1 is 0.65" | Source `eval.jsonl` is gitignored and unpublished |
| 24 | 5, 962, 1140 | the six save/restore decimals of the 2026-07-20 run | The range is now receipted; those decimals are not reproducible |
| 25 | 1116-1118 | `fs=1` 0.72-0.75x, `fs=4` 1.23-1.25x single-env | The single-env path writes no JSON |
| 26 | 1132 | superseded figures cited to `docs/session_recap_2026-04-21.md` | File gitignored, never committed |
| 27 | 483 | "(0.56 / 0.74 per seed, 50 episodes each)" | Same gitignored `eval.jsonl` as #23 |
| 28 | 97 | B4 v1/v2 "0.02 greedy" rows | Checkpoint directory overwritten 2026-08-14 |
| 29 | 434 | 8-4 macro "(2% of steps ...)" | No source states the real macro's rate |
| 30 | 437 | "from its three-day pin to the ending in 45 minutes" | "three-day" appears nowhere in history |
| 31 | 438 | winning run "sat in the archive for 90 minutes classified as a stall" | No SMB match in history |
| 32 | 869, 1314 | Castlevania "blocks 0-2 of ~18" | "~18" is assertion in three places, no config |
| 33 | 1296 | Contra "value-loss tuning is the open lever" | Predates every Contra diagnostic |
| 35 | 626 | "Portable fallbacks compile but are not the primary target" | Needs a non-aarch64 build |
| 38 | 74 | "Castlevania is at blocks 0-2 of ~18" | Same as #32 |
| 39 | 244 | "The completed SMB run is here." | Cosmetic: no link on that line |

Three items on the audit's list moved and are no longer UNCITED: #36 (the dyld
abort, section 3 above), #37 (the parity count, section 1, corrected to 149),
and the range half of #24 (section 5). #34 (the ASM hit rate) is now cited to a
receipt that shows the README's own re-derive command cannot produce it; the
99.97% figure itself stays labelled historical, as the audit left it.

## Verifying these receipts

```
$ cd docs/receipts/readme_uncited_2026-09-09 && shasum -a 256 -c SHA256SUMS
```

## A note on the raw captures

The `.raw.txt` and `.out.txt` files are byte-exact stdout and stderr. Three of
their banner lines carry U+2014, emitted by `bench_save_restore.py`,
`asm_cpu_demo` and `asm_vs_rust_bench` themselves. `scripts/prose_scan.py`
reports those three lines. They are program output, not prose written here, and
a receipt that has been edited to satisfy a style scan is no longer a receipt,
so they stand as captured. The prose in this file is clean:

```
$ /usr/bin/python3 scripts/prose_scan.py --paths docs/receipts/readme_uncited_2026-09-09
```

reports findings only at those three program-emitted lines.
