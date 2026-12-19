# PR: Audit-wave corrections — emulator fidelity, solver integrity, evidence machinery

**Status of this PR: statically verified, never executed.** Every change was authored under a
no-compile constraint (static analysis, hand-tracing, hand-computed test arithmetic). All Python
passes `ast.parse`; all Rust passes brace/paren balance against HEAD plus a one-file `clang -c`
syntax check for the assembly. The compile-and-test gate for this PR is executed downstream, not
here. Section 3 lists the tests that MUST run first — several were authored against bugs found by
hand-trace and have never executed anywhere.

---

## 1. What this is

**The receiving machine's runbook is `HANDOFF_2026-12-18.md`** — branch/commit/push
sequence, gate order, how to interpret failures, and the merge rule. Read it first.

Eight audit/fix waves over the working tree (2026-12-15 → 2026-12-18): each wave ran parallel
auditors with grounding rules (every finding cites code read that session at verified file:line;
unverifiable claims must say UNVERIFIED), findings were adversarially adjudicated in the main
thread, confirmed defects were batched to file-disjoint fixers, and each wave closed with a
whole-tree QA sweep. Net: 183 files changed, +16,220/−1,805, plus 20 new files (tests, provenance
module, design docs).

## 2. Defect classes fixed (grouped by class, not by file)

### 2a. Emulator fidelity — CPU fast path
- **ASM bail double-rewind (critical, latent):** a mid-instruction bail from the ARM64 fast path
  rewound PC one byte too far (the dispatch-fallback path's extra −1 leaked into the bail path);
  the byte *before* the instruction would execute as an opcode. Fixed with a self-contained bail
  exit; `Lbrk_bail`'s over-rewind (net −3 vs intended −2) also corrected. Test:
  `nes_core/tests/asm_bail_rewind_mmio.rs` (MUST RUN — authored statically).
- **NOP abs,X "dedicated pass":** was flat-4 with zero bus reads vs scalar 4/5 with real reads —
  a 3-PPU-dot drift per crossing NOP, observable in `$2002`-polling loops. Now full
  speculative/final read pattern, cycle-verified by an adversarial re-trace.
- **Indexed reads sampled the bus 12 dots early on no-cross** — the line encoding the correct
  intent (`add w2, w7, #4`) had been dead code since the 2026-04-26 cumulative-tick change; the
  pre-charge fix both adds the cross speculative reads (all 25 indexed read handlers) and removes
  the latent early-read. Verified dot-exact vs scalar by independent hand-trace in one cycle unit.
- **Indexed stores lacked scalar's dummy read** (tick 4, real bus read, side-effecting at MMIO).
  Added to all three indexed store handlers; write commit positions unchanged. Assembles clean
  (`clang -c`).
- Documented, not blind-fixed (Mesen-gated): BRK NMI-hijack window unreachable in ASM; code
  execution from `$2000-$7FFF` on corrupt PC.

### 2b. Emulator fidelity — PPU
- Batched-kernel scanline-0 sprite suppression (mirrors the scalar bail; pixel-only, bench path).
- Stale `bg_tile_buffer[0..2]` after a dots-257-340 render re-enable — invalidation extended,
  guarded to fire only on the disabled→enabled transition.
- Documented as OPEN ITEMS (oracle-gated): sprite-overflow `m`-quirk, OAMADDR decay, x=0 column
  divergence, `bg_tile_buffer` non-restoration.

### 2c. Emulator fidelity — mappers
- **VRC family IRQ direction inversion fixed** (vrc24.rs, vrc6.rs, mapper85.rs): up-counter →
  8-bit down-counter, period = latch+1, ÷3 prescaler in cycle mode, reload-on-enable; tests
  rewritten with hand-computed tick arithmetic (MUST RUN — never executed). Registered in the
  CLAIMS.md addendum as oracle-validated-pending (no VRC parity tape exists).
- mapper34 (BNROM) + CNROM bus conflicts; mapper105 RMW filter + reset mirroring sync; mapper19
  15-bit IRQ wrap; MMC1 CHR-ROM write gate + reset mirroring sync (residual CHR-RAM
  disambiguation hole CLOSED 2026-12-18 via the `chr_is_ram` bit on Cartridge — see open-item
  #12).

### 2d. Solver / trainer integrity
- **Contra reward shapes de-farmed:** forward reward high-water gated (`max_pos`), weapon-upgrade
  rate-gated (30-step interval, `u32::MAX` arming), verified against the inline tests with
  arithmetic preserved.
- **Contra kill credit made monotone:** Go-Explore `score_bonus` damage accumulator now
  per-worker, re-arms on HP rise, lifecycle-reset at both `load_worker_state` branches.
- **Contra configs crash fixed:** `enemy_kill` was declared in all three configs but absent from
  the fail-closed reward vocabulary → guaranteed ValueError at every Contra profile load. Deleted
  with dated comments.
- **Zelda reward de-farmed:** ammo mask excludes arrows/restates, heart-recovery + rupee rate
  gates, Ganon milestone exact-song equality, boot-frame back-catalog suppression.
- **Determinism on resume:** solver H2 RNG state (`rng_state`/`gate_rng_state`/`gate_swept`)
  banked and restored with loud warnings; resumed runs are continuations, not nearby reruns.
- **Checkpoint poison guards:** optimizer + RND state recursively finite-checked before any
  write; GA resume refuses cursor-ahead-of-checkpoint; curriculum carries `ga_generation`;
  `format_version: 1` stamp + refusal.
- **Dreamer:** `RSSM.observe` t==0 now consumes the executed action (`first_prev_action`);
  terminal action no longer leaks into the next episode's first latent; fake placeholder metric
  rows dropped.
- **Curricula:** `advance_ready` rolls the last window; backward threshold validated
  (0 < t <= 1); `score: auto` dispatches on `reward_id` with a loud fallback warning.

### 2e. Savestate / envelope
- **v6 envelope component: APU filter state** (`apu::FilterState`, five f32 accumulators).
  Serialized via a dedicated envelope component (the repo's own oam_dma/odometer precedent) —
  NOT by appending to `Apu::State`, which would positionally corrupt every legacy blob (bincode
  `#[serde(default)]` is inert). Legacy blobs decode byte-identically; legacy restores decline
  the zeroed filter snapshot so the destination's charge survives. Envelope now v6; reader
  accepts 1–6 + legacy.
- **Banked-mapper roundtrip test** (`nes_core/tests/mmc3_savestate_trajectory.rs`, MUST RUN):
  MMC3 save→load→continue at three save points, asserting full RAM + $4015 + IRQ line + whole-
  state digest + filter accumulators equality; closes the hole where only NROM had trajectory
  coverage.

### 2f. Evidence / honesty machinery
- Purity ratchet: 7 new LIVE_UNRETRACTED Zelda disclosure rows landed; cap 24→31
  with dated rationale (enforcement-surface growth). Schema verified against both enforcement
  tests. Zero slack by design — any new enforced site fails until the cap is deliberately raised.
- CLAIMS.md addendum filed (2026-12-18): purity counts corrected (27→34 constants, 24→31 sites,
  distinct-address basis), VRC IRQ + APU sweep-mute registered as fidelity changes
  (oracle-validated-pending), the unrecorded Zelda-weights operator decision surfaced into the
  ledger.
- Gitignore receipt-tree negation fixed (was silently swallowing every `.jsonl` receipt —
  verified with `git check-ignore`); bench.py now stamps git ancestry into every result.
- Docs de-drifted: ARCHITECTURE.md savestate description, serialize comments, mesen_parity
  receipt-era note, stale YAML header sentence.
- GUI honesty chain: stop-reason no longer poisoned by benign override-load failures; silent
  timer-drain swallows now log with consecutive-failure escalation; reward-ack mirror updates
  only on real delivery; audio mode-switch failures logged instead of vanishing; highlight
  ingest decoupled from grid visibility (no more pre-close frames flushed as "the moment" MP4s);
  pixel-perfect mode no longer clips below 1x.

### 2g. Tooling
- **Replay sweep provenance made real:** tape-side core hashes are now compared (`core_match` populated and reported); a null replaying-core hash is loud, never silent (the banked 310-tape report shipped with `replaying_core_sha16: null`); UNSCORABLE can no longer pass a gate on zero verified tapes; scope exclusions emit a summary line.
- **Live show honesty:** a dead producer thread now freezes the phase clock and surfaces the error instead of rendering a frozen frame with an ever-advancing clock; SMB 8-4 completion is declared only after the replayed lap verifies against the clear/finale predicate; clear_log persists; spectator thread death is visible; encode failures print.
- **Adjudication gates tightened:** probe-purity can now fail (exit nonzero on violation per its documented criteria); run-locks release via ownership-checked `release()`; engine_driver records campaign exit codes (aborted ≠ finished); phase-override invariants enforced.
- **Benchmarks honest:** wall-clock sps; real ANE verification or honest label; nes-py timer no longer includes 12 process spawns; measured step counts; opcode-coverage anchored paths + nonzero exit on zero ROMs.
- **Config gate made passable:** all 418 auto stubs + 2 SMB configs repaired against the fail-closed reward vocabulary (mechanically verified 418/418 clean); generator fixed at the source.
- **Live-view/replay family hardened:** dead producer thread freezes the phase clock and surfaces the error; SMB 8-4 completion declared only after the lap verifies against the solver's own clear/finale predicate (an unverified clear never advances the entrance); replay sweep's core-hash provenance actually compared (the banked 310-tape report shipped with a null hash — root cause was a hardcoded `.venv` path); UNSCORABLE can no longer pass a gate on zero verified tapes; spectator thread death visible; stale snapshot slots dimmed; clear_log persists.
- **Campaign runners wired:** run_consol2 gains disk-floor + run-lock (the family missed it); night2 checks the floor periodically, not once; phase-override invariants enforced (`name`/`rollout_steps`/`num_envs` refuse); engine_driver captures campaign exit codes via a launch-shim rc receipt (aborted ≠ finished, feeding the circuit breaker); checkpoint/YAML loaders fail or log instead of silently continuing; run_ablations checks the floor before five back-to-back full runs.
- **Discovery instruments can fail:** `make probe-purity` now exits nonzero when a banked-stable byte moves under the same driver+seed, or when the probe silently measures nothing; TOCTOU fixed (hash the exact bytes loaded); foreign hardcoded repo paths removed; the attribution script's conclusion reflects its actual computed flags; the unsatisfiable reversibility clause of the quarantine exit rule documented as an open item.
- **Multi-level tooling:** robustify_level's triple-vacuous acceptance gate closed (sticky default 0.25 = the value every runbook uses; supermajority acceptance; rungs past success-gx abort); substrate provenance carries data hashes + warm-start paths; val-split leakage documented as an open item needing traj ids.
- mesen_parity boundary-row formula under `--materialize`, zero-row sweep winner exclusion.
- eval_game exit codes (1 on non-ok); scoreboard stale-eval marker; capture provenance sidecars;
  parity resume hash checks; assemble_full_run assertions → explicit raises.
- GUI watchdog, replay-window neutralize-before-return, CoreML export threading
  (encoder/use_layernorm detected from state dicts — IMPALA state dicts previously crashed the
  default-arch worker silently).

## 3. MUST-RUN-BEFORE-MERGE tests (authored statically, never executed)

```bash
cd nes_core && cargo test --test asm_bail_rewind_mmio
cd nes_core && cargo test --test mmc3_savestate_trajectory
cd nes_core && cargo test          # full lib suite — esp. rewritten VRC IRQ tests (vrc24/vrc6/mapper85
                                   # inline), mapper34 bus-conflict fixtures, mapper1 CHR-ROM gate,
                                   # apu filter_state_tests + A10 DMC-silence tests, serialize v6 tests
cd <repo> && pytest tests/         # root suite — incl. NEW statically-authored coverage:
                                   # test_ga_checkpoint_poison_extended.py (GA trainer_state NaN refusal
                                   # + ga_generation stamp), test_checkpoint_manager_gates.py
                                   # (format_version/stem-skip/rng-warning trio),
                                   # test_eval_game_exit_codes.py, test_solver_score_bonus_monotone.py
                                   # (Contra damage accumulator), test_hazard_mask_telemetry.py,
                                   # test_ga_path_defects_2026_12_17.py
```

Known fixture repair folded in: `tests/test_room_router.py`'s `_assign_fixture` now carries
`_stasis_rejects={}` — `Solver._assign` reads it unguarded since the 2026-12-17 E1 fix, so those
router tests would otherwise AttributeError.

Known footgun: use the Makefile's pytest target (tests/ explicitly); a bare `pytest` at root
also collects stray `scripts/test_*.py` files.

Then re-run the 34-tape Mesen parity fleet. Expected: the ASM timing fixes move tapes *closer*
to the oracle; any tape that moves flags the exact ROM to inspect.

**Wave-10 additions to the must-run list** (same AUTHORED STATICALLY caveat):

- `nes_core/tests/asm_bail_rewind_mmio.rs` — partial-commit PC after an MMIO bail (wave-8 critical fix)
- `nes_core/tests/mmc3_savestate_trajectory.rs` — v6 envelope round-trip incl. filter charge + MMC3 IRQ
- `cargo test` mapper19/69/85 — the three audio chips' register/savestate tests, incl. the
  full-envelope bincode round-trips and the VRC7 `$9010`/`$9030` distinct-arms test
- `pytest tests/test_mesen_parity_boundary_rows.py tests/test_composite_policy_pad_arm.py
  tests/test_rssm_first_prev_action.py tests/test_metrics_sink_episode.py
  tests/test_run_manifest_tmp.py`

## 4. Explicitly NOT done (oracle-gated, do not "fix" blind)

| # | Item | Settled by |
|---|---|---|
| 1 | MMC5 `on_rendered_scanline` PPU-side emit unwired (forwarder remains, no double-count) | Code change + mapper-5 Mesen lockstep |
| 2 | `bg_tile_buffer` not restored (pixel-only; tapes deterministic) | Pixel oracle |
| 3 | OAMADDR decay during rendering absent | Mesen-gated |
| 4 | Sprite-overflow `m`-quirk absent (clean-scan approximation) | Mesen-gated |
| 5 | x=0 bg column divergence (scalar one dot late; kernel plausibly correct) | Verify-mode run, left-8 unmasked |
| 6 | x=0 sprite-0 hit consults stale previous-scanline flag | Same measurement as #5 |
| 7 | Frame-counter divider flat 3728 (IRQ ~5 cycles early) — one-way door for replay ecosystem | Mesen frame-IRQ oracle + tape migration |
| 8 | DMC stall residual 1–4-cycle variance | Mesen-gated |
| 9 | MMC3 A12-arbitration constant 240 unmeasured | Mesen sweep 114..=480 |
| 10 | Mapper-68 mirroring polarity UNVERIFIED | Mesen/Nestopia cross-check |
| 11 | clear_detect single-frame LOCUS endpoint | Coord calibration run + re-measured margin together |
| 12 | ~~MMC1 CHR-RAM hole (exactly-8KB CHR-ROM indistinguishable)~~ CLOSED 2026-12-18: `chr_is_ram` added to Cartridge, set at load by the iNES zero-CHR-size convention; NOT serialized (cartridge::State sits mid-stream in the envelope — bincode positional hazard), re-derived as load-time provenance instead. Mapper1 gate is now `chr_is_ram AND 8KB/1-bank shape`. Loader + mapper1 + savestate round-trip tests pin it. | done |
| 13 | `ppu_neon` batched kernel not wired into live PPU | Decision + wiring |
| 14 | APU `$4017` write-timing glitch unmodeled (~3-4-cycle delay; boundary writes suppress/double a quarter's clock) | Mesen-gated |
| 15 | APU 5-step immediate clock includes envelope+linear — nesdev documents length+sweep only (UNVERIFIED divergence) | Mesen frame-IRQ oracle; existing test can't settle it |
| 16 | No absolute frame-counter timing test and no real-ROM `channel_activity` trace — clear-detect's audio modality calibration absorbs APU timing drift silently | Real-ROM trace test + oracle |
| 17 | `replay_check.py` — the Contra lock2 oracle cited 4× in CLAIMS.md (3424 + research notes) — is absent from repo AND git history | Recover the file or re-derive the 12-tape receipt; the exhibit is currently unauditable |
| 18 | Quarantine exit rule's reversibility clause unsatisfiable — no shipped instrument does reverse-drive + re-derivation (`find_wrap_pair` is monotone-forward only) | Build a reversibility instrument (design noted in discover_observables comments) |
| 19 | `train_shared_substrate` val split leaks via trajectory autocorrelation (no traj id in data convention) | Add traj ids to the data format, then trajectory-level splits |
| 20 | 6 zelda override files carry zelda-row keys valid only post-merge (no local reward_id) | Decide: stamp reward_id into overrides or verify the merge path always carries it |

## 5. Environmental blockers (not code)

- Contra ledger claim remains WITHDRAWN: no sha-pinned ROM (26541a55…) or start state
  (b99f9be8…) in the tree; the FORGE-GRANT machinery is verified intact and dormant.
- Zelda: reward live-but-untrusted (quarantined constants); no completion oracle exists —
  build path documented (re-derive win-chain bytes via the repo's differential instruments,
  wire `solve.clear` + WIN_WITNESS_LEDGER, run RG-1 as registered).
- Expansion audio (N163/FME-7/VRC7): design doc at `docs/design/expansion_audio_2026-12-18.md`;
  all three confirmed output-only (no audio→CPU coupling) so implementation is non-parity-
  affecting once the live verification pass runs.

---

## 6. Wave 10 additions (adjudicated 2026-12-18 — confirm before merge)

> **Adjudicated.** Every row below was implemented by a dedicated agent and then
> independently re-traced by the adjudicator against the actual diffs. Two defects were
> caught and fixed during adjudication (see the correction notes per row). Nothing here has
> been executed (same no-compile constraint as the waves above). The §4 item column maps
> each row to the open item it takes up.

| Wave-10 work | Where it lands | Status | §4 item |
|---|---|---|---|
| Namco 163 expansion audio (mapper 19) | `nes_core/src/mapper/n163_audio.rs` + `mapper19.rs` wiring | **adjudicated**; correction: the first "legacy blob decodes" test used serde_json (self-describing), which proved nothing about the positional bincode hazard — replaced with a full-envelope `encode_state_with`/`decode_state` round-trip test; compat comments corrected with a sweep showing no banked mapper-19 savestates exist | — |
| Sunsoft-5B expansion audio (FME-7, mapper 69) | `sunsoft5b.rs` + `mapper69.rs` wiring | **adjudicated**; corrections: mixer gate replaced with the datasheet AND rule (disabled generator tied high — the original equality form inverts enabled sources and wrongly passes when both generators are low), discriminating test added; same serde_json→bincode savestate-test fix as N163 | — |
| VRC7 (OPLL) expansion audio (mapper 85) | `vrc7_audio.rs` + `mapper85.rs` wiring | **adjudicated**; the `$9010`/`$9030` FM ports now decode on A4·A3 via a `& 0xF030` pre-check before the banking match — banking arms byte-identical, `$9020-$902F` residual unchanged; bit-packing resolved to the YM2413 standard (key-on `$20-$25` bit 4) with the design doc's garbled paraphrase documented; patch ROM is structural placeholder pending the published-table live lift | — |
| PPU OAMADDR decay during rendering | `ppu.rs` | **adjudicated**; mirrored in the per-dot body, the refined skip-render fast path, AND the closed-form batched path (the parity harness serializes `oam_addr` — divergence otherwise); eval-from-OAMADDR stays a documented open item | #3 |
| PPU sprite-overflow `m`-quirk | `ppu.rs` | **adjudicated**; minimal faithful model (m freezes after the 9th in-range sprite, 63→0 wrap); deeper byte-phase misalignment documented as unmodeled, Mesen-gated | #4 |
| MMC5 `on_rendered_scanline` PPU-side emit wired | `ppu.rs` + `mapper5.rs` | **adjudicated**; single emit site at fixed dot 320, PPUCTRL-heuristic forwarder deleted, anti-double-count regression test added, batched-render future-proofing condition documented | #1 |
| `chr_is_ram` bit on `Cartridge` (MMC1 CHR-RAM disambiguation) | `cartridge.rs` / `mapper1.rs` | **adjudicated**; #12 CLOSED — not serialized (re-derived as load-time provenance, bincode hazard cited); gate is `chr_is_ram AND 8KB shape`. Bonus fix: `chr_is_writable` had been placed in a trait impl as a non-trait method (E0407) — the tree did not compile before this was moved into the inherent impl | #12 |
| `replay_check.py` reconstructed, with a provenance banner stating it is a reconstruction, not the recovered original (the Contra lock2 oracle was absent from repo AND git history) | `scripts/replay_check.py` | **adjudicated** (parses clean; unexercised — the tape artifacts are gitignored and absent locally); the original 12/12 receipt remains unverified until re-run, per the CLAIMS.md addendum | #17 |
| Zelda override files stamped with `reward_id: zelda` (5 files; the "6" listing was a duplicate) | `configs/overrides/` | **adjudicated**; top-level placement verified inert post-merge (both merge sites merge only section dicts) and load-bearing standalone | #20 |
| New test batch for the above (authored statically, never executed) | `tests/`, `nes_core/tests/` | **adjudicated**; all parse, assertion targets verified against real symbols (`_step_deter`, `first_prev_action`, `_prev_actions`, adapter lifecycle) | — |

Design source for the audio trio: `docs/design/expansion_audio_2026-12-18.md`. That doc's
tags (**VERIFY** = confirm against Mesen/nesdev during the live pass; **CALIBRATE** =
constant tuned by measurement) carry over to the implementations: until the live
verification pass runs, these are statically-verified output-only paths, not
parity-checked ones. Review-methodology runbook for the waves:
`docs/REVIEW_PROCESS_2026-12-18.md`.
