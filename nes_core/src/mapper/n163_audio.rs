// Namco 163 wavetable expansion audio (mapper 19).
//
// Per docs/design/expansion_audio_2026-12-18.md §2.1 (2026-12-18).
// The 163 is an 8-channel wavetable synth whose entire register file
// lives INSIDE a 128-byte internal RAM: 8 bytes per channel at
// 8*channel (freq / wave-table address / volume / phase), and the
// channel-count field at byte 0x7F bits 6-4. Waveform data is
// nibble-packed in the same RAM. Because registers are plain RAM,
// a wave-table write through the data port transparently reprograms
// overlapping channel registers -- modeled here by indexing the one
// `ram` array everywhere (no shadow register file).
//
// Synthesis model (the documented pitch-vs-channel-count quirk):
// exactly ONE channel is serviced per CPU cycle, round-robin among
// the active count C -- a given channel advances once every C CPU
// cycles, so its pitch depends on C. Do NOT "optimize" this into a
// per-frame uniform update; every multi-channel N163 title detunes.
//
// Known accepted limitations:
//   * Zero-order-hold sampling at the 41-cycle decimation rate may
//     alias N163 highs -- same as the shipped MMC5/VRC6 path (§3.4).
//   * N163 output is unsigned (DC offset). Per the design's mix
//     formula we emit the positive-only value; the APU-side clip and
//     filter chain apply unchanged (§3.2).
//
// CALIBRATE (§2.1): `N163_GAIN` and `PHASE_STEP_K` are starting
// points, to be tuned against a Mesen recording in the live session
// (pitch ±20 cents sets K, mix level ±3 dB sets N163_GAIN). The
// structure -- per-visit increment, round-robin cadence, 18-bit phase
// wrap, nibble fetch -- is fixed.

use serde_derive::{Deserialize, Serialize};

/// Per-channel full-scale gain pre-normalization (§2.1): one channel
/// at volume 15 playing wave nibble 15 lands at this level, ≈0.5× a
/// solo 2A03 pulse at vol 15 (PULSE_TABLE[15] ≈ 0.149). CALIBRATE to
/// ±3 dB vs a Mesen dump -- do not retune structure for level.
const N163_GAIN: f32 = 0.075;

/// Per-visit phase increment multiplier K (§2.1): each time a channel
/// is serviced (once every C CPU cycles) its phase advances by
/// `freq * K`. Start at 4. CALIBRATE by matching a sustained
/// title-theme note against Mesen (±20 cents).
const PHASE_STEP_K: u32 = 4;

/// 18-bit phase accumulator / frequency wrap.
const PHASE_MASK: u32 = 0x3_FFFF;

// Wave length select lives in r2 bits 6-7: wave length = 256 >> L
// nibbles (L=0 → 256 … L=3 → 32). VERIFY against Mesen's
// Namco163Audio during the live pass (§2.1). Consumed in mix() as a
// phase shift of 10 + L (top bits of the 18-bit phase, scaled to the
// wave length) -- see there.

#[derive(Clone, Serialize, Deserialize)]
pub struct N163Audio {
    /// 128-byte internal RAM. 0x00-0x3F channel registers (8 bytes
    /// each), 0x40-0x7F typically wave tables (nibble-packed); byte
    /// 0x7F bits 6-4 carry the active channel count. Registers and
    /// wave data share this array -- plain indexing, no shadow file.
    #[serde(with = "serde_bytes")]
    ram: [u8; 128],
    /// $F800 bits 0-6: 7-bit address into `ram` for the data port.
    addr_latch: u8,
    /// $F800 bit 7: auto-increment the address after each data WRITE.
    auto_increment: bool,
    /// Round-robin pointer: the channel index to service next. Kept
    /// < active count at service time so a mid-song count change
    /// cannot strait-jacket the rotation.
    service_pointer: u8,
}

// Explicit Default rather than derive: the 128-byte RAM must be
// concretely allocated, and a derived Default would not document the
// powered-off semantics. All-zero RAM = every wave nibble 0 and every
// volume 0 → `mix()` returns 0.0. This default serves fresh
// construction and self-describing-codec paths; it does NOT make
// legacy untagged-bincode mapper-19 blobs decode cleanly -- the
// savestate payload is field-order-positional, so an appended field
// shifts a legacy blob's decode rather than triggering `default`
// (adjudicated semantics documented at mapper19.rs `State::audio`, §4).
impl Default for N163Audio {
    fn default() -> Self {
        N163Audio {
            ram: [0u8; 128],
            addr_latch: 0,
            auto_increment: false,
            service_pointer: 0,
        }
    }
}

impl N163Audio {
    pub fn new() -> Self {
        Self::default()
    }

    /// $F800 write: address latch. Bit 7 = auto-increment flag,
    /// bits 0-6 = 7-bit RAM address (§2.1 Ports).
    pub fn write_address_latch(&mut self, value: u8) {
        self.addr_latch = value & 0x7F;
        self.auto_increment = value & 0x80 != 0;
    }

    /// $4800 write: data into `ram[addr]`; with auto-increment the
    /// address wraps 0x7F → 0x00 (§2.1 Ports). Wave-table writes that
    /// overlap channel registers take effect immediately because
    /// registers ARE this RAM.
    pub fn write_data(&mut self, value: u8) {
        let addr = self.addr_latch as usize & 0x7F;
        self.ram[addr] = value;
        if self.auto_increment {
            self.addr_latch = (self.addr_latch + 1) & 0x7F;
        }
    }

    /// $4800 read: data from `ram[addr]`. CPU-observable change vs the
    /// old constant-0 stub -- gated on the live-session trace check
    /// (§5.5 / risk #2), see mapper19.rs header note.
    pub fn read_data(&self) -> u8 {
        self.ram[self.addr_latch as usize & 0x7F]
    }

    /// Active channel count from RAM byte 0x7F bits 6-4; a field of 0
    /// is treated as 1 (§2.1 -- hardware never truly services zero
    /// channels). VERIFY the exact field against Mesen
    /// (`(ram[0x7F] >> 4) & 7`).
    pub fn active_channel_count(&self) -> usize {
        let field = ((self.ram[0x7F] >> 4) & 0x07) as usize;
        if field == 0 {
            1
        } else {
            field
        }
    }

    /// Advance one CPU cycle: service exactly ONE channel (round-robin
    /// among the active count) -- phase += freq * K, wrapped to 18
    /// bits, written back into the channel's r5-r7 RAM bytes. This
    /// per-visit cadence IS the alternating-channel-update quirk
    /// behind "pitch changes when channel count changes" (§2.1).
    pub fn tick_cpu_cycle(&mut self) {
        let count = self.active_channel_count();
        // Clamp first so a mid-song channel-count shrink cannot leave
        // the pointer pointing past the active set.
        let ch = if self.service_pointer >= count as u8 {
            0
        } else {
            self.service_pointer
        };
        let base = ch as usize * 8;
        // r0-r2: 18-bit frequency (r2 bits 0-1 are the high bits; r2
        // bits 6-7 are the wave length select, consumed at mix time).
        let freq = (self.ram[base] as u32)
            | ((self.ram[base + 1] as u32) << 8)
            | (((self.ram[base + 2] & 0x03) as u32) << 16);
        let phase = read_phase(&self.ram, base);
        let advanced = (phase + freq * PHASE_STEP_K) & PHASE_MASK;
        write_phase(&mut self.ram, base, advanced);
        self.service_pointer = if ch + 1 >= count as u8 {
            0
        } else {
            ch + 1
        };
    }

    /// Current summed output, gain-applied, normalized by the 15×15
    /// per-channel full scale (§2.1):
    /// `sum(wave_nibble * volume) / 225 * N163_GAIN`. Non-negative,
    /// per-channel max = N163_GAIN; the APU-side clip handles any
    /// combined overflow with the 2A03 output (§3.3).
    pub fn mix(&self) -> f32 {
        let count = self.active_channel_count();
        let mut sum: u32 = 0;
        for ch in 0..count {
            let base = ch * 8;
            let length_code = (self.ram[base + 2] >> 6) & 0x03;
            // r3: wave table byte address in RAM; samples are fetched
            // as nibbles, LOW nibble first (VERIFY nibble order §2.1).
            let wave_addr = self.ram[base + 3] as usize;
            // r4: 4-bit volume.
            let volume = (self.ram[base + 4] & 0x0F) as u32;
            let phase = read_phase(&self.ram, base);
            // Sample position: top bits of the 18-bit phase scaled to
            // the wave length in nibbles (256 >> L ⇒ shift 10 + L).
            let pos = (phase >> (10 + length_code)) as usize;
            let byte = self.ram[(wave_addr + (pos >> 1)) & 0x7F];
            let nibble = if pos & 1 == 0 {
                (byte & 0x0F) as u32
            } else {
                (byte >> 4) as u32
            };
            sum += nibble * volume;
        }
        (sum as f32 / 225.0) * N163_GAIN
    }
}

/// Read an 18-bit phase accumulator from a channel's r5-r7 bytes
/// (r7 bits 0-1 are the high bits). Phases live in RAM, readable via
/// the data port like every other register (§2.1).
fn read_phase(ram: &[u8; 128], base: usize) -> u32 {
    (ram[base + 5] as u32)
        | ((ram[base + 6] as u32) << 8)
        | (((ram[base + 7] & 0x03) as u32) << 16)
}

fn write_phase(ram: &mut [u8; 128], base: usize, phase: u32) {
    ram[base + 5] = (phase & 0xFF) as u8;
    ram[base + 6] = ((phase >> 8) & 0xFF) as u8;
    // Preserve r7 bits 2-7 (unused today) while storing the 2 high
    // phase bits -- plain-RAM model means neighbors share these bytes.
    ram[base + 7] = (ram[base + 7] & !0x03) | ((phase >> 16) as u8 & 0x03);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-6
    }

    /// Program a channel through the public port path: latch `$F800`
    /// (with optional auto-increment), then stream data bytes
    /// starting at `start_addr` (channel i register base = 8*i).
    fn program(chip: &mut N163Audio, start_addr: u8, auto_increment: bool, vals: &[u8]) {
        chip.write_address_latch(start_addr | if auto_increment { 0x80 } else { 0 });
        for &v in vals {
            chip.write_data(v);
        }
    }

    // (a) Register writes land in the documented RAM layout and read
    // back through the data port; auto-increment advances the latch
    // per write and wraps 0x7F → 0x00. (§2.1 Ports + RAM layout.)
    #[test]
    fn register_write_ram_layout_roundtrip_with_autoincrement() {
        let mut chip = N163Audio::new();

        // No auto-increment: every write hits the same address.
        program(&mut chip, 0x00, false, &[0x11]);
        assert_eq!(chip.ram[0x00], 0x11);
        program(&mut chip, 0x00, false, &[0x22]);
        assert_eq!(chip.ram[0x00], 0x22);
        assert_eq!(chip.ram[0x01], 0x00);

        // Auto-increment: consecutive writes walk the channel's regs.
        // Channel 0: freq lo/mid/hi(len select), wave addr, volume.
        program(&mut chip, 0x00, true, &[0x34, 0x12, 0xC0, 0x40, 0x0F]);
        assert_eq!(chip.ram[0x00], 0x34); // r0 freq low
        assert_eq!(chip.ram[0x01], 0x12); // r1 freq mid
        assert_eq!(chip.ram[0x02], 0xC0); // r2: len select L=3, hi freq 0
        assert_eq!(chip.ram[0x03], 0x40); // r3 wave table address
        assert_eq!(chip.ram[0x04], 0x0F); // r4 volume 15
        // Reads come back through the data port (risk #2 readback).
        chip.write_address_latch(0x03);
        assert_eq!(chip.read_data(), 0x40);
        chip.write_address_latch(0x04);
        assert_eq!(chip.read_data(), 0x0F);

        // Wrap: writing at 0x7F with increment rolls to 0x00.
        program(&mut chip, 0x7F, true, &[0xAA, 0xBB]);
        assert_eq!(chip.ram[0x7F], 0xAA);
        assert_eq!(chip.ram[0x00], 0xBB);
    }

    // (a2) Wave-table writes through the data port double as register
    // writes when they overlap a channel's bytes -- plain RAM indexing.
    #[test]
    fn wave_write_overlapping_registers_takes_effect() {
        let mut chip = N163Audio::new();
        // Write byte 0x04 (channel 0 volume) "as wave data".
        program(&mut chip, 0x04, false, &[0x08]);
        assert_eq!(chip.ram[0x04], 0x08);
        // And byte 0x7F carries the channel-count field bits 6-4.
        chip.write_address_latch(0x7F);
        chip.write_data(0x30); // bits 6-4 = 0b011 → 3 channels
        assert_eq!(chip.active_channel_count(), 3);
    }

    // (b) Channel count comes from RAM byte 0x7F bits 6-4; a field of
    // 0 is treated as 1, never as silence (§2.1).
    #[test]
    fn channel_count_from_7f_zero_maps_to_one() {
        let mut chip = N163Audio::new();
        for (byte, expected) in [
            (0x00u8, 1usize), // field 0 → 1
            (0x10, 1),        // field 1
            (0x30, 3),        // field 3
            (0x70, 7),        // field 7 (max)
            (0x80, 1),        // field bits only 6-4 → 0 → 1
            (0x8F, 1),        // low bits ignored
        ] {
            chip.ram[0x7F] = byte;
            assert_eq!(chip.active_channel_count(), expected, "byte {:#04x}", byte);
        }
    }

    // (c) One channel at a known frequency produces a non-silent,
    // periodic mix. Structure-only assertion: exact pitch and level
    // are CALIBRATE tasks (§2.1) -- the period here follows from the
    // model (freq 0x4000 × K=4 → phase wrap every 4 service visits),
    // not from measured hardware pitch.
    #[test]
    fn single_channel_known_freq_periodic_nonsilent_mix() {
        let mut chip = N163Audio::new();
        // Wave data: 32 nibbles at 0x40 (L=3 → 32-nibble wave), byte
        // j holds nibble value j in both halves.
        for j in 0..16u8 {
            program(&mut chip, 0x40 + j, false, &[j]);
        }
        // Ch 0: freq 0x4000, L=3 (r2 0xC0), wave addr 0x40, vol 15.
        program(&mut chip, 0x00, true, &[0x00, 0x40, 0xC0, 0x40, 0x0F]);
        chip.ram[0x7F] = 0x10; // 1 active channel

        let mut samples = [0f32; 8];
        for s in samples.iter_mut() {
            chip.tick_cpu_cycle();
            *s = chip.mix();
        }
        // Non-silent somewhere in the cycle.
        assert!(samples.iter().any(|&s| s > 0.0));
        // Phase wraps every 4 visits (4 × freq×K = 4 × 0x10000 ≡ 0
        // mod 2^18), so the 8-sample trace is two identical periods.
        for t in 0..4 {
            assert!(
                approx(samples[t], samples[t + 4]),
                "samples[{}] {} != samples[{}] {}",
                t,
                samples[t],
                t + 4,
                samples[t + 4]
            );
        }
    }

    // (c2) Nibble fetch order and position scaling, pinned directly:
    // with L=3 the position is phase >> 13; position 0 reads the LOW
    // nibble of the wave byte, position 1 the high nibble. (VERIFY
    // tag in §2.1 -- this test pins what we ship, not hardware.)
    #[test]
    fn wave_fetch_low_nibble_first_position_from_phase_top_bits() {
        let mut chip = N163Audio::new();
        program(&mut chip, 0x40, false, &[0xAB]); // wave byte: low=0xB, high=0xA
        // freq 0 (phase frozen), L=3, wave addr 0x40, vol 15.
        program(&mut chip, 0x00, true, &[0x00, 0x00, 0xC0, 0x40, 0x0F]);
        chip.ram[0x7F] = 0x10;

        let expected = |nibble: u32| nibble as f32 * 15.0 / 225.0 * N163_GAIN;

        // phase 0 → pos 0 → low nibble 0xB.
        write_phase(&mut chip.ram, 0, 0);
        assert!(approx(chip.mix(), expected(0x0B)));
        // phase 8192 = 1 << 13 → pos 1 → high nibble 0xA.
        write_phase(&mut chip.ram, 0, 8192);
        assert!(approx(chip.mix(), expected(0x0A)));
    }

    // (d) A channel-count byte field of 0 is NOT silence: the 0→1 rule
    // keeps channel 0 audible (§2.1). Contrast: volume 0 IS silence.
    #[test]
    fn count_field_zero_still_services_channel_one() {
        let mut chip = N163Audio::new();
        for j in 0..16u8 {
            program(&mut chip, 0x40 + j, false, &[j]);
        }
        program(&mut chip, 0x00, true, &[0x00, 0x40, 0xC0, 0x40, 0x0F]);
        chip.ram[0x7F] = 0x00; // count field 0 → treated as 1
        chip.tick_cpu_cycle();
        assert!(chip.mix() > 0.0);

        // Powered-off / zeroed chip stays silent even with the 0→1 rule.
        let mut off = N163Audio::new();
        for _ in 0..100 {
            off.tick_cpu_cycle();
        }
        assert_eq!(off.mix(), 0.0);
    }

    // (e) Savestate round trip: RAM, latch (incl. auto-increment flag)
    // and round-robin pointer all survive a bincode cycle (§4).
    #[test]
    fn savestate_bincode_roundtrip() {
        let mut chip = N163Audio::new();
        program(&mut chip, 0x00, true, &[0x34, 0x12, 0xC0, 0x40, 0x0F]);
        for j in 0..16u8 {
            program(&mut chip, 0x40 + j, false, &[j]);
        }
        chip.ram[0x7F] = 0x20; // 2 active channels
        chip.write_address_latch(0x23 | 0x80);
        for _ in 0..7 {
            chip.tick_cpu_cycle(); // advances phase + round-robin pointer
        }
        chip.write_data(0x5A); // mid-sequence latch + auto-increment state

        let bytes = bincode::serialize(&chip).expect("serialize");
        let mut restored: N163Audio = bincode::deserialize(&bytes).expect("deserialize");

        assert_eq!(restored.ram, chip.ram);
        assert_eq!(restored.addr_latch, chip.addr_latch);
        assert_eq!(restored.auto_increment, chip.auto_increment);
        assert_eq!(restored.service_pointer, chip.service_pointer);
        assert!(approx(restored.mix(), chip.mix()));

        // And a live write after restore continues the walk (latch kept):
        // it lands at the restored latch address and auto-increments on.
        let walk_addr = restored.addr_latch as usize;
        restored.write_data(0x77);
        assert_eq!(restored.ram[walk_addr], 0x77);
        assert_eq!(restored.addr_latch as usize, (walk_addr + 1) & 0x7F);
    }
}
