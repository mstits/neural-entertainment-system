# Expansion Audio Implementation Design — N163 (19), FME-7 5B (69), VRC7 (85)

Repo: `/Users/stits/Desktop/neural-entertainment-system` · Static-analysis pass, 2026-12-18 · No code was changed by this design pass.
Audience: a future session executing this against a live emulator. Tags: **VERIFY** = confirm against Mesen/nesdev during the live pass; **CALIBRATE** = constant tuned by measurement, structure is fixed.

## 0. Existing integration surface (read this first)

The plumbing this design builds on already exists and is exercised by two mappers:

| Anchor | What it is |
|---|---|
| `nes_core/src/apu.rs:9-10` | `CPU_CYCLES_PER_SAMPLE = 41`, `SAMPLE_RATE = CPU_FREQUENCY/41` ≈ 43,653 Hz (`CPU_FREQUENCY = 1_789_773` at `cpu.rs:121`) |
| `apu.rs:39-55` | `PULSE_TABLE[31]`, `TND_TABLE[203]` — the 2A03's two **non-linear shared-DAC** lookup tables |
| `apu.rs:227-229` | `mapper.tick_audio()` — one call per CPU cycle inside `Apu::tick`, gated on `sample_output_enabled` |
| `apu.rs:252-269` | 41-cycle decimation loop; **`:261` = `sample += mapper.audio_mix()`**; clip at `:262-264`; low-pass/high-pass filter chain `:265-267` |
| `mapper.rs:229` / `mapper.rs:235` | Trait defaults: `tick_audio()` no-op, `audio_mix() -> f32` returns `0.0`; both `#[inline(always)]` so non-audio variants fold away |
| `mapper.rs:240-277` | `MapperEnum` — variants for 19, 24/26, 69, 85 already exist; no enum changes needed |
| `mapper5.rs:568-574`, `vrc6.rs:371-377` | The two working producers (MMC5, VRC6), each backed by a self-contained chip module (`mmc5_audio.rs`, `vrc6_audio.rs`) |
| `mapper85.rs:59-60` | The in-repo precedent for **savestate field addition**: `#[serde(default)] pub cycle_phase: u8` appended at the struct tail |
| `serialize/mod.rs` | Versioned savestate envelope (v1–v5); bincode payloads are field-order-positional → new fields must be **appended last** |
| `audio.rs:373` | `push_audio_channels_i16(&self, id, &[&[i16]; 5], rate)` — panned per-APU-channel path; **no producer calls it** today; `channel_carries = [None; 5]` at `audio.rs:318` |
| `tests/apu_muted_skip_parity.rs` | CPU-parity harness; its ROMs (UxROM/MMC3/MMC1) were chosen *because* `tick_audio` is a no-op there — unaffected by this work |

Key architectural fact: the 2A03 tables model non-linear mixing **inside** one DAC pair. Expansion chips have their own DACs, summed linearly into the cartridge audio-in pin. Therefore expansion mixing is a **linear post-gain**, not a table extension (see §3).

## 1. Inventory — what emits mapper audio today

Grep across all mappers for `tick_audio` / `audio_mix`: only `mapper5.rs` and `vrc6.rs` implement them. Everything else falls to the trait defaults.

| Mapper | Chip | File | Status | Notes |
|---|---|---|---|---|
| 0,1,2,3,4,7,9,10,11,13,34,37,40,41,47,64,66,71,79,105,113,228,232,234 | none (hardware-true) | — | n/a | MMC2 (10) has no audio — confirmed. `mapper40`'s "square wave" comments are IRQ-counter prose, not a channel |
| 21,22,23,25 | none (VRC2/4 has no expansion audio) | `vrc24.rs` | n/a | Correct as-is |
| 5 | MMC5: 2 pulses + PCM DAC | `mapper5.rs` + `mmc5_audio.rs` | **FULL** | Self-contained chip struct, per-CPU-cycle tick, own frame counter, `mix()` normalized [0,1] with `0.25` weights |
| 24, 26 | VRC6: 2 pulses + saw | `vrc6.rs` + `vrc6_audio.rs` | **FULL** (one caveat) | `tick_cpu_cycle` is called **per CPU cycle** (`vrc6.rs:371-373`); consistent with nesdev `f = CPU/(16(t+1))` for a 16-step duty. Saw accumulator adds on steps 2,4,6,8,10,12 (6 adds/cycle) — nesdev describes 7 adds per 14 ticks; off-by-one worth a cross-check, **out of scope** for this pass |
| **19** | Namco 163 | `mapper19.rs` | **SILENT** | Data port stubbed: read `:112` returns 0, write `:135` no-op; `$F800` tracks `sound_reg_addr` (`:178-180`) but nothing else. Header comment `:3-4` says "audio left as follow-up" |
| **69** | Sunsoft 5B (FME-7) | `mapper69.rs` | **SILENT** | `$C000`/`$E000` writes dropped (`:184-189`, "muted for now"); no read arm for them at all (falls to `_ => 0`) |
| **85** | VRC7 (YM2413-class OPLL) | `mapper85.rs` | **SILENT** | `0x9010 | 0x9030` arm is a no-op (`:179-181`). **Blocking decode question**: the code matches `address & 0xF010` (`:166`) while the header claims `0xF038` — audited M12 (`:156-166`). Under `0xF010`, `0x9030 & 0xF010 == 0x9010`, so the FM **select and data ports alias onto one arm**. Wiring audio forces this to be settled (§2.3) |

No other stubbed-but-present audio hardware exists in the tree. The three priorities go SILENT → FULL; MMC5/VRC6 provide the pattern to copy.

## 2. Synthesis spec per chip

### 2.1 Namco 163 — `mapper19.rs` → new `n163_audio.rs`

**Ports** (all inside the existing `$4800-$4FFF` + `$F800` arms):
- `$F800` write: address latch. Bit 7 = auto-increment flag; bits 0-6 = 7-bit address into internal RAM. Already half-implemented (`:178-180` stores `value & 0x7F` — **must also keep bit 7** as the auto-increment flag).
- `$4800` write: data write → `ram[addr]`; if auto-increment, `addr = (addr + 1) & 0x7F`.
- `$4800` read: data read → `ram[addr]`. **CPU-observable change** — see risk §6.

**Internal state**: 128-byte RAM. Layout:
- `0x00-0x3F`: channel registers, 8 bytes per channel, channel `i` at `8*i`:
  - r0..r2: 18-bit frequency (`r2` bits 0-1 = high bits)
  - r2 bits 6-7: waveform length select → wave length = `256 >> L` **nibbles** (L=0 → 256 … L=3 → 32) — **VERIFY** against Mesen's `Namco163Audio`
  - r3: wave table address (byte offset into RAM; wave data is fetched as nibbles, low nibble first — **VERIFY** nibble order)
  - r4: volume, 4 bits
  - r5..r7: 18-bit phase accumulator (readable via the data port)
- `0x40-0x7F`: wavetable memory (nibble-packed).
- Byte `0x7F` bits 6-4: active channel count, 0 → treat as 1 (**VERIFY** exact field; Mesen: `(ram[0x7F] >> 4) & 7`).

**Synthesis model** (this reproduces the documented pitch-vs-channel-count quirk):
```
per CPU cycle (inside tick_audio):
    serviced = current round-robin channel among the active C channels
    serviced.phase = (serviced.phase + freq * K) & 0x3FFFF   // 18-bit
    advance round-robin pointer
sample position = top bits of phase, scaled to the wave length
out_ch = wave_nibble(position) * volume          // 4-bit × 4-bit
audio_mix() = sum(out_ch for active channels) / (15*15) * N163_GAIN
```
- `K` = per-visit phase increment multiplier. Start at `K = 4`; **CALIBRATE** by matching a sustained title-theme note against Mesen (±20 cents). The round-robin cadence (a channel serviced every C CPU cycles, C = active count) is the part that must not be approximated away — it is the documented "pitch changes when channel count changes" behavior.
- **Alternating-channel-update quirk**: the round-robin above *is* that quirk; do not "optimize" into a per-frame uniform update or every multi-channel title detunes.
- Wave RAM nibble writes from the data port must also update any channel's registers they overlap (registers live inside the same RAM) — implement as plain RAM indexing, no separate register file.

**Mixing weight**: N163 is documented as quieter than stock. Per-channel full-scale (vol 15, wave 15) should land ≈ **0.5×** of a solo 2A03 pulse at vol 15 (`PULSE_TABLE[15]` ≈ 0.149 → per-channel max ≈ 0.075). `N163_GAIN` ≈ 0.075 pre-normalized, **CALIBRATE** to ±3 dB vs a Mesen dump.

### 2.2 Sunsoft 5B / FME-7 — `mapper69.rs` → new `sunsoft5b.rs`

Chip is a YM2149F-class AY-3-8910 (no I/O ports usable). Register file of 16, selected by index:

| Reg | Function |
|---|---|
| 0/1 | Ch A tone period, fine/coarse (12-bit) |
| 2/3 | Ch B tone period |
| 4/5 | Ch C tone period |
| 6 | Noise period, 5 bits |
| 7 | Enable: bits 0-2 tone off (A,B,C, active-low), bits 3-5 noise off |
| 8/9/10 | Ch A/B/C amplitude: bits 0-3 fixed level, bit 4 = envelope mode |
| 11/12 | Envelope period, 16-bit fine/coarse |
| 13 | Envelope shape: bits 0-3 = continue/attack/alternate/hold; **any write resets the envelope counter** |
| 14/15 | I/O — treat as unconnected storage |

**Ports** (fill the currently-dead arms at `mapper69.rs:184-189`):
- `$C000` write: register index latch (0-15). `$E000` write: data write to selected register.
- `$E000` read: returns selected register value (**VERIFY**; hardware YM2149 readback has quirks — if unsure, ship write-only first and add readback only if a catalog ROM needs it).

**Synthesis** (classic AY model, per CPU cycle in `tick_audio`):
- Tone: 12-bit down-counter per channel, prescaler divides the master clock by 8 (master = CPU rate → counter ticks every 8 CPU cycles, square polarity toggles on underflow) → `f = CPU / (16 * (T+1))`. **VERIFY** the prescale factor against Gimmick!'s pitch; structure fixed, constant calibratable.
- Noise: 17-bit LFSR (AY polynomial), shifted at the same prescale with 5-bit period; XOR output with the tone gate per channel.
- Envelope: 16-bit period counter, 32-step shape cycle (16 up / 16 down, with continue/alternate/hold semantics per AY datasheet). Channel output = envelope value when reg 8-10 bit 4 set, else fixed 4-bit level.
- DAC: AY output is logarithmic. First pass: linear (`level/15`); if Gimmick bass sounds thin vs Mesen, swap in the standard 4-bit AY log table. **CALIBRATE**.

**Mixing weight**: 5B channels are prominent (Gimmick's bass is a single 5B envelope channel). Per-channel full-scale ≈ **1.0–1.3×** a solo 2A03 pulse (≈ 0.15–0.19). **CALIBRATE** ±3 dB vs Mesen.

### 2.3 VRC7 — `mapper85.rs` → new `vrc7_audio.rs`

YM2413 (OPLL) core, **6 channels**, 2-operator FM each, rhythm mode absent. This is the heaviest of the three; structure:

- **Ports**: `$9010` = register index latch; `$9030` = data write; no readback. **Must first settle the M12 decode question** (`mapper85.rs:156-166`): the FM ports only work if bit 3 participates in the decode. Recommended: change the match to test `(address & 0xF030)` explicitly for the audio arm (`0x9010` select, `0x9030` data) while leaving the banking arms untouched, and add a test proving `$9010` and `$9030` are distinct. Do **not** silently change the whole-file mask to `0xF038` — that alters banking decode semantics audited elsewhere; scope the change to the audio arm and document it.
- **Register map** (VERIFY exact bit packing against Mesen's OPLL / nesdev VRC7 page — the structure below is settled, the bit field boundaries are the one thing to lift verbatim):
  - `$00-$07`: user-instrument parameters, modulator/carrier pairs: AM/VIB/EG/KSR/MULT ×2, KL/TL, KL/DC/DM/FB, AR/DR ×2, SL/RR ×2
  - `$08`: rhythm control — unconnected on VRC7, store and ignore
  - `$10-$15`: F-number LSB per channel
  - `$20-$25`: per channel — sustain, block, F-number MSB
  - `$30-$35`: per channel — **bit 4 = key on/off**, bits 0-3 = volume, and instrument select (0 = user bank `$00-$07`, 1-15 = ROM patch)
- **Patch ROM**: the OPLL "ROM" is 15 × 8 parameter bytes, **not** waveforms. The VRC7's set differs from the YM2413's and was recovered from die shots — it is published (nesdev VRC7 audio page / Mesen source). Use the published VRC7 table verbatim. What is *not* exactly reproducible is the EG micro-timing and DAC nonlinearity; an acceptable approximation is a standard OPLL envelope generator (key-scale rate/level, AR/DR/SL/RR phases, sustain flag switching DR→SL) at per-CPU-cycle EG ticks, standard 256-entry log-sine + exp tables. State this in the module header so a future reader doesn't chase bit-exactness.
- **Phase/frequency**: each operator is a phase accumulator stepping through the sine table at `rate = fnum * 2^block * CLK / 2^N` (OPLL-standard form); VRC7's chip clock is ≈ CPU/2 — **VERIFY** the constant by pitch-matching Lagrange Point. Precompute each channel's increment on register write; the per-cycle hot path is then 12 adds (6 ch × 2 ops) plus EG work for keyed channels.
- **Mixing weight**: VRC7 is documented as **loud** relative to the 2A03. Per-channel full-scale ≈ **1.5-2×** a solo 2A03 pulse (≈ 0.22-0.30). **CALIBRATE** ±3 dB vs Mesen; err loud-first, titles duck their music driver accordingly.

## 3. Integration into `apu.rs`

1. **Per-cycle tick**: no new plumbing. Each chip implements `tick_cpu_cycle()` (pattern: `mmc5_audio.rs:230`, `vrc6_audio.rs:248`) and the mapper forwards it from `tick_audio` (pattern: `vrc6.rs:473-475`). It fires at `apu.rs:227-229`, already gated on `sample_output_enabled` — new chips inherit the muted-worker economics for free, with the same documented stale-state caveat as MMC5 (`apu.rs:219-226`).
2. **Sample sum**: keep the single hook at `apu.rs:261`. Each chip's `mix()` returns its internally-summed, gain-applied value in [-X, 1.0]-ish; the existing clip at `:262-264` and filter chain at `:265-267` apply unchanged. `audio_mix()`'s neutral default (`mapper.rs:235`) keeps non-audio mappers at 0.0 so the filter baseline never shifts.
3. **Do not extend `TND_TABLE`** (max 203 at `apu.rs:48-55`). Rationale: that table models the 2A03's shared non-linear DAC; expansion chips have independent DACs summed linearly on the cartridge. A post-gain linear add is the physically correct model *and* the cheapest. If a chip's sum can exceed 1.0 (VRC7 with all channels keyed), let the existing clip handle it — matching how Mesen clamps.
4. **Sample-rate equivalence**: chips update at CPU rate inside `tick_audio`; the 41-cycle decimation samples their current output (zero-order hold). This is exactly the shipped MMC5/VRC6 model — no resampler changes. N163/VRC7 highs may alias slightly at 43.65 kHz; acceptable and consistent with the existing pipeline.
5. **Performance**: `tick_audio` cost matters (`apu.rs:219-226` records ~10% scaling for a per-cycle virtual call). Keep the per-cycle bodies branch-light: N163 = one channel service + pointer bump; 5B = prescaler decrements; VRC7 = precomputed increments. Do not allocate in `tick_audio`/`audio_mix`.

## 4. Savestate

Pattern (proven in-repo): self-contained chip struct, `#[derive(Clone, Serialize, Deserialize)]`, embedded as **the last field** of the mapper's existing `State` struct with `#[serde(default)]`:

- `mapper19::State` (`mapper19.rs:51-61`): append `#[serde(default)] pub audio: N163Audio` after `sound_reg_addr`.
- `mapper69::State` (`mapper69.rs:33-44`): append after `irq_pending`.
- `mapper85::State` (`mapper85.rs:45-61`): append after `cycle_phase` (which is itself the precedent).

Why this is safe: bincode/serde struct payloads are field-order-positional, so appending (never inserting) keeps old blobs decodable; `#[serde(default)]` supplies the chip for blobs written before this change (the `mapper85.rs:56-60` comment documents exactly this mechanism). `Default` for each chip = powered-off/silent (all channels disabled, RAM zeroed), which reproduces pre-implementation behavior exactly — an old savestate restores to the old (silent) sound until the game re-programs the chip, identical to how `cycle_phase: 0` costs ≤2 cycles of IRQ timing. For `Vec`/array members, implement `Default` explicitly (128-byte N163 RAM must be allocated — check `apply_state` re-allocates if serde default gives an empty vec, the way `rebuild_asm_window()` is re-run at `mapper19.rs:277`).

New state each chip contributes:
- **N163**: 128-byte RAM, address latch + auto-increment flag, round-robin pointer, and (implicitly) all phase/freq/volume state living in RAM. No derived state needed beyond the pointer.
- **5B**: 16 register bytes; per channel: 12-bit counter, square polarity bit; noise: 17-bit LFSR + 5-bit counter; envelope: 16-bit counter, 32-step position, shape latched, per-channel envelope-mode bit.
- **VRC7**: register index latch; register file; per channel: two phase accumulators (u32), EG stage + EG counter, key-on, sustain, volume, instrument index; LFO (vibrato/tremolo) counters.

No new `mapper::State` enum variants; no envelope-version bump in `serialize/mod.rs` (the nested `#[serde(default)]` path suffices — same tier as `cycle_phase`, below the version-bump threshold that OdoState needed).

## 5. Verification plan (for the live session)

**Harness**: a small headless example/test binary (pattern: `examples/boot_zelda.rs` prints `audio_samples`): boot ROM, run N seconds with a fixed input script, collect `SAMPLE_RATE` samples through the sink, write WAV. Compare against a Mesen recording of the same ROM+segment.

**Per-chip test material**:
| Chip | ROMs | What to listen for |
|---|---|---|
| N163 | Rolling Thunder, Mappy-Land, Digital Devil Story: Megami Tensei, Dragon Buster II (the catalog in `mapper19.rs:5-6`) | Sustained title notes → pitch match ±20 cents (calibrates `K`); mix level vs Mesen ±3 dB (calibrates `N163_GAIN`); change channel count in-game (pause menus reprogram `$F800`) → no pitch jump |
| 5B | Gimmick! (the definitive 5B showcase — envelope bass), Ufouria: The Saga, Hebereke | Gimmick intro bassline has the envelope sweep; Ufouria noise percussion present; pitch + level as above |
| VRC7 | Lagrange Point, Family Computer Biorythm (the only two commercial VRC7 titles) | Title theme instrument timbres roughly match Mesen (bass/brass patches identifiable); pitch ±0.5%; level loud relative to 2A03 |

**Solo taps** (design the missing producers): add a debug-only trait method `fn audio_channels(&self) -> Option<Vec<f32>>` (default `None`) on `Mapper`, returning instantaneous per-channel levels; the mapper forwards from its chip (`pattern: vrc6.rs:473-477`). The verification harness samples it at the same 41-cycle cadence and writes one CSV/WAV per channel. Do **not** retrofit `push_audio_channels_i16` (`audio.rs:373`) — it is typed `[&[i16]; 5]` for the five APU channels with per-channel carries at `audio.rs:318`; expansion taps are a separate debug sink, and a GUI-facing extension is a later, separate change. APU-side channel splitting already exists for reference at `apu.rs:335-381` (`generate_sample_channels`).

**Acceptance criteria per chip**:
1. Sustained-note pitch within tolerance (table above) vs Mesen.
2. Mix level within ±3 dB vs Mesen over a 30 s title-theme window.
3. Savestate round-trip mid-song: state_round_trip tests extended in each mapper file (pattern: `mapper19.rs:436-454`) covering the new audio field; live check — save/restore during Lagrange Point music resumes without a click or phase jump beyond one note.
4. CPU/PPU parity unchanged: the existing suite (including `apu_muted_skip_parity.rs`, whose chosen mappers are untouched) passes before/after; mapper-IRQ behavior untouched.
5. **CPU-observable readback gates** (the one place audio work can touch parity): before enabling `$4800` readback on N163, trace the ROM set for reads of `$4800-$4FFF` (add a temporary assert/counter); likewise `$E000` reads on mapper 69. If any catalog ROM reads, verify the new readback doesn't change its behavior vs the old `0`-return (old behavior was wrong-but-shipping; the migration note goes in the mapper file header per repo convention).

## 6. Risk register

| # | Risk | Blast radius | Mitigation |
|---|---|---|---|
| 1 | Wrong synthesis constants (pitch/gain) | Audio-only | All three chips have **no audio→CPU coupling** — confirmed per mapper below. Strictly non-parity-affecting; tune by ear + Mesen |
| 2 | N163 `$4800` readback changes CPU behavior | CPU-observable | Implement readback (hardware-true) but gate with the trace check in §5.5; document in mapper header |
| 3 | 5B `$E000` readback | CPU-observable | Ship write-only first; add readback only on demonstrated need |
| 4 | mapper85 decode ambiguity (M12, `mapper85.rs:156-166`) | Banking + audio | Scope the audio arm to `(address & 0xF030)`; add the `$9010`/`$9030` distinctness test; do not touch other arms |
| 5 | Savestate breakage | Replays | Append-last + `#[serde(default)]`, mirroring `mapper85.rs:59-60`; explicit `Default` allocating chip RAM; round-trip tests per mapper |
| 6 | Perf regression on hot path | All emulation | Per-cycle bodies allocation-free and branch-light; `sample_output_enabled` gate already skips it for the 15 training workers (`apu.rs:227-229`) |
| 7 | N163 aliasing at high frequencies | Audio quality | Accepted ZOH limitation, matches existing pipeline; note in module header |
| 8 | VRC7 approximation drift | Audio fidelity | Published patch table + standard OPLL EG documented as the accepted approximation level |

**IRQ coupling verification** — all three confirmed audio-irrelevant, so expansion audio is strictly output-only:
- **mapper19**: IRQ comes solely from the 15-bit scanline-approximated counter (`mapper19.rs:217-237`). The `$E000` "sound halt" bit 6 (`:165-168`, masked out of the bank index) only freezes the sound engine — it never touches the IRQ line.
- **mapper69**: IRQ is the 16-bit down-counter gated by command 13 (`mapper69.rs:227-236`, `:171-181`). The 5B registers (commands at `$C000`/`$E000`) are entirely separate; the AY has no interrupt output.
- **mapper85**: IRQ is the VRC4-style latch/prescaler counter (`mapper85.rs:277-306`). The YM2413 has no IRQ output; nothing in the FM register path touches `irq_*`.

Therefore a mis-synthesized waveform cannot perturb CPU timing, $4015, or any tape/replay — the only CPU-observable surfaces are the two readback gates (risks 2-3), which is why they carry explicit checks while everything else is freely calibratable.
