// Sunsoft 5B (FME-7) expansion audio: YM2149F-class AY-3-8910 core.
//
// Per docs/design/expansion_audio_2026-12-18.md §2.2 (2026-12-18).
// The chip is an AY-3-8910 / YM2149F with its I/O ports unconnected:
// a 16-byte register file selected through an index latch, three
// square tone channels, one 17-bit LFSR noise source, and one
// envelope generator shared by all channels.
//
// Synthesis model, per https://www.nesdev.org/wiki/Sunsoft_5B_audio
// (one prescaled tick every 16 CPU cycles; period 0 acts as period 1):
//   * Tone: the square toggles every T prescaled ticks, so
//     f = CPU / (32 * T).
//   * Noise: 17-bit LFSR (feedback from bits 0 and 3 of the shift-right
//     register), one new bit every 32 * P CPU cycles.
//   * Envelope: 32-step ramp, one step every E prescaled ticks; the
//     shape's continue/attack/alternate/hold bits pick the pattern.
//   * Mixer (datasheet rule): a channel emits its amplitude while
//     BOTH of its generator gates are high, where a DISABLED
//     generator is tied high and passes unconditionally:
//     `(!tone_en || tone_pol) && (!noise_en || noise_bit)`. With BOTH
//     tone and noise disabled the gates are always high and the
//     channel outputs a constant level -- the documented AY
//     DC-output mode. With both ENABLED the channel is silent whenever
//     EITHER generator is low -- the two generators never "cancel"
//     into a pass.
//
// Known accepted limitations / open items:
//   * CHANNEL_GAIN is a level choice, not a measured one. CALIBRATE.
//   * No $E000 readback: shipped write-only first per design risk #3
//     (§6) -- the mapper's $E000 read arm is intentionally absent.

use serde_derive::{Deserialize, Serialize};

/// CPU cycles per prescaled tick.
const PRESCALE_DIVIDER: u32 = 16;

/// Output amplitude for the 5-bit DAC level: 1.5 dB per step below full
/// scale, with levels 0 and 1 both silent.
const DAC: [f32; 32] = {
    let mut table = [0.0f32; 32];
    let mut level = 31;
    let mut amp = 1.0f32;
    while level > 1 {
        table[level] = amp;
        amp *= 0.841_395_14; // 10^(-1.5 / 20)
        level -= 1;
    }
    table
};

/// Per-channel full-scale mix weight (§2.2): one channel at level 15
/// lands at this gain, ≈ 1.0-1.3× a solo 2A03 pulse at vol 15
/// (PULSE_TABLE[15] ≈ 0.149 → target ≈ 0.15-0.19). CALIBRATE to
/// ±3 dB vs a Mesen recording -- do not retune structure for level.
const CHANNEL_GAIN: f32 = 0.17;

/// Power-on LFSR seed. Any nonzero value works; zero is the absorbing
/// state of the XOR feedback and would pin the noise output.
const NOISE_LFSR_SEED: u32 = 0x1_FFFF;

/// 17-bit LFSR width mask.
const NOISE_LFSR_MASK: u32 = 0x1_FFFF;

/// Length of the AY noise LFSR sequence (x^17 + x^14 is primitive,
/// so every nonzero state has period 2^17 - 1).
pub const NOISE_LFSR_PERIOD: u32 = (1 << 17) - 1;

#[derive(Clone, PartialEq, Deserialize, Serialize)]
pub struct Sunsoft5bAudio {
    /// Register file (index 0-15) as addressed through the $C000
    /// latch. Regs 14/15 are I/O -- stored, unconnected (§2.2).
    ///
    /// Serializing the whole array covers the design's state list:
    /// tone periods (0-5), noise period (6), mixer enables (7),
    /// channel amplitudes + envelope-mode bits (8-10), envelope
    /// period (11-12), and the envelope shape latch (13).
    regs: [u8; 16],

    /// $C000 index latch, 4 bits. Not in the design §4 minimum list
    /// (write-only hardware state), but carried across savestates so a
    /// save taken between an index write and its data write still
    /// lands the data in the right register.
    index: u8,

    /// CPU-cycle prescaler phase (0..=15). Serialized so a savestate
    /// restores mid-prescale timing exactly.
    prescale_phase: u8,

    /// Per-channel tone down-counters (12-bit reload) and square
    /// polarity bits.
    tone_counter: [u16; 3],
    tone_polarity: [bool; 3],

    /// 17-bit noise LFSR (bits 0-3 feed the XOR feedback) and its
    /// 5-bit period down-counter.
    noise_lfsr: u32,
    noise_counter: u8,

    /// Envelope 16-bit period down-counter, position inside the
    /// current 32-step ramp, ramp direction, hold flag, and the
    /// current 5-bit envelope level.
    env_counter: u16,
    env_pos: u8,
    env_up: bool,
    env_holding: bool,
    env_value: u8,
}

impl Sunsoft5bAudio {
    pub fn new() -> Self {
        Sunsoft5bAudio {
            regs: [0; 16],
            index: 0,
            prescale_phase: 0,
            tone_counter: [0; 3],
            tone_polarity: [false; 3],
            noise_lfsr: NOISE_LFSR_SEED,
            noise_counter: 0,
            env_counter: 0,
            env_pos: 0,
            env_up: false,
            env_holding: false,
            env_value: 0,
        }
    }

    /// Power-on state is silent (§4): register 8-10 amplitude nibbles
    /// are 0 and the envelope-mode bits are clear, so every channel
    /// outputs level 0 regardless of mixer state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// $C000 write: register index latch (4 bits, 0-15).
    pub fn write_index(&mut self, value: u8) {
        self.index = value & 0x0F;
    }

    /// $E000 write: data write to the selected register. A write to
    /// register 13 (any value, even the same shape) additionally
    /// resets the envelope counter -- the documented AY quirk §2.2
    /// pins; games rely on it to retrigger envelope sweeps.
    pub fn write_data(&mut self, value: u8) {
        let idx = (self.index & 0x0F) as usize;
        self.regs[idx] = value;
        if idx == 13 {
            self.reset_envelope();
        }
    }

    fn reset_envelope(&mut self) {
        let shape = self.regs[13];
        self.env_up = shape & 0x04 != 0; // attack bit: ramp starts low
        self.env_pos = 0;
        self.env_holding = false;
        self.env_value = if self.env_up { 0 } else { 31 };
        // Reset the divider too, reloaded to the full period so the
        // first ramp step lands E prescaled ticks after the write, same cadence as steady state. VERIFY whether the
        // real chip instead clears the divider (first step one
        // prescaled tick after the write) -- observable only as the
        // phase of the first step after a retrigger.
        self.env_counter = self.env_period() - 1;
    }

    /// One CPU cycle. Increments the shared prescaler; every 16th CPU
    /// cycle issues one prescaled tick to the tone counters, the
    /// noise counter, and the envelope counter (§3.5: allocation-free
    /// and branch-light hot path).
    pub fn tick_cpu_cycle(&mut self) {
        self.prescale_phase += 1;
        if self.prescale_phase as u32 >= PRESCALE_DIVIDER {
            self.prescale_phase = 0;
            self.tick_prescaled();
        }
    }

    fn tick_prescaled(&mut self) {
        // Tone channels: down-counter, polarity toggle on underflow.
        for ch in 0..3 {
            let period = self.tone_period(ch);
            if self.tone_counter[ch] == 0 {
                self.tone_counter[ch] = period - 1;
                self.tone_polarity[ch] = !self.tone_polarity[ch];
            } else {
                self.tone_counter[ch] -= 1;
            }
        }

        // Noise runs at half the tone rate: one shift per 2 * P ticks.
        let noise_period = (self.regs[6] & 0x1F).max(1) * 2;
        if self.noise_counter == 0 {
            self.noise_counter = noise_period - 1;
            self.shift_noise_lfsr();
        } else {
            self.noise_counter -= 1;
        }

        // Envelope: 16-bit period, ramp step on underflow.
        let env_period = self.env_period();
        if self.env_counter == 0 {
            self.env_counter = env_period - 1;
            self.step_envelope();
        } else {
            self.env_counter -= 1;
        }
    }

    fn shift_noise_lfsr(&mut self) {
        // x^17 + x^14 in shift-right indexing: feedback = bit0 ^ bit3,
        // shifted in at bit 16. Output is bit 0; inverting it would
        // only flip the noise phase, never its character.
        let bit0 = self.noise_lfsr & 1;
        let bit3 = (self.noise_lfsr >> 3) & 1;
        self.noise_lfsr = ((self.noise_lfsr >> 1) | ((bit0 ^ bit3) << 16)) & NOISE_LFSR_MASK;
    }

    fn noise_output(&self) -> bool {
        self.noise_lfsr & 1 != 0
    }

    /// Tone period T for channel 0-2: fine byte + low nibble of the
    /// coarse byte (12 bits). Period 0 acts as period 1.
    fn tone_period(&self, ch: usize) -> u16 {
        ((self.regs[ch * 2] as u16) | (((self.regs[ch * 2 + 1] as u16) & 0x0F) << 8)).max(1)
    }

    /// Envelope period E: 16-bit fine (reg 11) / coarse (reg 12).
    fn env_period(&self) -> u16 {
        ((self.regs[11] as u16) | ((self.regs[12] as u16) << 8)).max(1)
    }

    /// Advance the envelope one step. At the end of a 32-step ramp:
    ///   0-7       hold 0 (continue clear)
    ///   8, 12     sawtooth, restart the same ramp
    ///   10, 14    triangle, reverse direction
    ///   9, 13     hold the level the ramp reached
    ///   11, 15    flip to the opposite level and hold it
    fn step_envelope(&mut self) {
        if self.env_holding {
            return;
        }
        let shape = self.regs[13];
        let (cont, alternate, hold) =
            (shape & 0x08 != 0, shape & 0x02 != 0, shape & 0x01 != 0);
        self.env_pos += 1;
        if self.env_pos == 32 {
            self.env_pos = 0;
            if !cont {
                self.env_holding = true;
                self.env_value = 0;
                return;
            }
            if hold {
                self.env_holding = true;
                self.env_value = if self.env_up != alternate { 31 } else { 0 };
                return;
            }
            if alternate {
                self.env_up = !self.env_up;
            }
        }
        self.env_value = if self.env_up { self.env_pos } else { 31 - self.env_pos };
    }

    /// 5-bit DAC level driving a channel: the envelope when the
    /// amplitude register's envelope-mode bit is set, else the fixed
    /// 4-bit volume, which spans every other envelope level.
    fn channel_amplitude(&self, ch: usize) -> u8 {
        let amp_reg = self.regs[8 + ch];
        if amp_reg & 0x10 != 0 {
            self.env_value
        } else {
            (amp_reg & 0x0F) * 2 + 1
        }
    }

    /// Datasheet mixer rule (2026-12-18 adjudication): a channel emits
    /// its amplitude while BOTH generator gates are high, with a
    /// DISABLED generator tied high (passing unconditionally):
    /// `(!tone_en || tone_pol) && (!noise_en || noise_bit)`. With both
    /// generators disabled the gates are constant-high -- the AY
    /// DC-output mode; with both enabled, the channel is silent
    /// whenever either generator is low (tone and noise never cancel
    /// into a pass).
    fn channel_output(&self, ch: usize) -> u8 {
        let amp = self.channel_amplitude(ch);
        let tone_gate = self.regs[7] & (1 << ch) != 0 || self.tone_polarity[ch];
        let noise_gate = self.regs[7] & (1 << (3 + ch)) != 0 || self.noise_output();
        if tone_gate && noise_gate {
            amp
        } else {
            0
        }
    }

    /// Linear sum of the three channels through the logarithmic DAC.
    pub fn mix(&self) -> f32 {
        let mut sum = 0.0f32;
        for ch in 0..3 {
            sum += DAC[self.channel_output(ch) as usize];
        }
        (sum * CHANNEL_GAIN).min(1.0)
    }
}

impl Default for Sunsoft5bAudio {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GAIN: f32 = CHANNEL_GAIN;

    fn chip_with(mut setup: impl FnMut(&mut Sunsoft5bAudio)) -> Sunsoft5bAudio {
        let mut chip = Sunsoft5bAudio::new();
        setup(&mut chip);
        chip
    }

    /// Run `cycles` CPU cycles.
    fn run(chip: &mut Sunsoft5bAudio, cycles: usize) {
        for _ in 0..cycles {
            chip.tick_cpu_cycle();
        }
    }

    // (a) The index latch routes a data write to the right register,
    // and the latch masks to 4 bits like the hardware index register.
    #[test]
    fn index_then_data_write_lands_in_selected_register() {
        let mut chip = Sunsoft5bAudio::new();
        chip.write_index(6);
        chip.write_data(0x1F);
        assert_eq!(chip.regs[6], 0x1F);
        assert_eq!(chip.regs[0], 0); // untouched by the reg-6 write

        // 12-bit tone period assembled from fine + coarse registers.
        chip.write_index(0);
        chip.write_data(0xCD);
        chip.write_index(1);
        chip.write_data(0x42);
        assert_eq!(chip.tone_period(0), 0x2CD); // coarse & 0x0F = 2

        // Index latch keeps only the low 4 bits: 0x1F selects reg 15.
        chip.write_index(0x1F);
        chip.write_data(0xA5);
        assert_eq!(chip.regs[15], 0xA5);
        assert_eq!(chip.regs[14], 0); // neighbor untouched
    }

    // (b) ANY write to register 13 -- even the same shape byte --
    // resets the envelope counter (documented quirk, design §2.2).
    #[test]
    fn reg13_write_resets_envelope_counter() {
        // Envelope period 5: one ramp step every 5 * 16 = 80 CPU cycles.
        let mut chip = chip_with(|c| {
            c.write_index(11);
            c.write_data(5);
            c.write_index(12);
            c.write_data(0);
            c.write_index(13);
            c.write_data(0x0F); // attack, hold 15
        });
        run(&mut chip, 3 * 80); // three envelope steps
        assert_eq!(chip.env_pos, 3);
        assert_eq!(chip.env_value, 3);

        // Same shape again: the counter must still reset, back to the
        // start of the shape with a full period before the next step.
        chip.write_index(13);
        chip.write_data(0x0F);
        assert_eq!(chip.env_pos, 0);
        assert_eq!(chip.env_value, 0); // attack shape starts at 0
        assert!(!chip.env_holding);
        run(&mut chip, 79);
        assert_eq!(chip.env_pos, 0); // still waiting out the period
        run(&mut chip, 1);
        assert_eq!(chip.env_pos, 1); // first step of the fresh ramp

        // ... and a different shape value resets it too.
        chip.write_index(13);
        chip.write_data(0x09); // decay, hold 0
        assert_eq!(chip.env_pos, 0);
        assert_eq!(chip.env_value, 31); // decay shape starts at the top
        assert!(!chip.env_holding);
    }

    // (c) An envelope-mode channel steps down 1.5 dB per 16 CPU cycles at
    // period 1, and period 0 runs at the same rate.
    #[test]
    fn envelope_mode_channel_follows_shape_cycle() {
        for period in [0, 1] {
            let mut chip = chip_with(|c| {
                for (reg, value) in [(7, 0x3F), (8, 0x10), (11, period), (13, 0x09)] {
                    c.write_index(reg);
                    c.write_data(value);
                }
            });
            assert!((chip.mix() - GAIN).abs() < 1e-6);
            for step in 1..=29i32 {
                run(&mut chip, 16);
                let expected = GAIN * 10f32.powf(-1.5 * step as f32 / 20.0);
                assert!((chip.mix() - expected).abs() < 1e-5, "step {step}");
            }
            run(&mut chip, 16); // level 1 is already silent
            assert_eq!(chip.mix(), 0.0);
        }
    }

    // First ramp, then the level one step and one full ramp later, for all
    // 16 shapes. Expected values are the glyph table on the NESdev page.
    #[test]
    fn envelope_shapes_match_the_documented_table() {
        for shape in 0..16u8 {
            let mut chip = chip_with(|c| {
                c.write_index(13);
                c.write_data(shape);
            });
            let attack = shape & 0x04 != 0;
            let (start, end) = if attack { (0, 31) } else { (31, 0) };
            assert_eq!(chip.env_value, start, "shape {shape} start");
            run(&mut chip, 31 * 16);
            assert_eq!(chip.env_value, end, "shape {shape} ramp end");
            run(&mut chip, 16);
            let (next, later) = match shape {
                0..=7 | 9 | 15 => (0, 0),
                11 | 13 => (31, 31),
                8 => (31, 0),
                12 => (0, 31),
                10 => (0, 31),
                _ => (31, 0), // 14
            };
            assert_eq!(chip.env_value, next, "shape {shape} after the ramp");
            run(&mut chip, 31 * 16);
            assert_eq!(chip.env_value, later, "shape {shape} one ramp later");
        }
    }

    // 4-bit volume steps are 3 dB apart and volume 0 is silent.
    #[test]
    fn fixed_volume_is_logarithmic() {
        let level = |v: u8| {
            chip_with(|c| {
                c.write_index(7);
                c.write_data(0x3F);
                c.write_index(8);
                c.write_data(v);
            })
            .mix()
        };
        assert_eq!(level(0), 0.0);
        for v in 2..=15 {
            let ratio = level(v) / level(v - 1);
            assert!((ratio - 10f32.powf(3.0 / 20.0)).abs() < 1e-3, "volume {v}");
        }
    }

    // (d) T = 9 toggles every 9 * 16 = 144 CPU cycles: f = CPU / (32 * T).
    #[test]
    fn tone_square_toggles_at_documented_frequency() {
        let mut chip = chip_with(|c| {
            c.write_index(0);
            c.write_data(9); // tone A period fine = 9, coarse = 0
            c.write_index(1);
            c.write_data(0);
            c.write_index(7);
            c.write_data(0x38); // tone A enabled (bit0=0), noise off
            c.write_index(8);
            c.write_data(0x0F); // fixed level 15
        });

        // Datasheet mixer rule: with tone enabled and noise disabled
        // (tied high), channel A is audible while its polarity bit is
        // HIGH and silent while LOW.
        assert!(!chip.tone_polarity[0]);
        assert_eq!(chip.mix(), 0.0);

        // The counter starts empty, so the first tick (cycle 16) toggles.
        run(&mut chip, 15);
        assert!(!chip.tone_polarity[0]);
        run(&mut chip, 1);
        assert!(chip.tone_polarity[0]);
        assert!((chip.mix() - GAIN).abs() < 1e-6);

        run(&mut chip, 143);
        assert!(chip.tone_polarity[0]);
        run(&mut chip, 1);
        assert!(!chip.tone_polarity[0]);
        assert_eq!(chip.mix(), 0.0);
    }

    // Discriminating mixer case (2026-12-18 adjudication): tone
    // ENABLED with noise disabled must gate the amplitude with the
    // tone polarity itself -- audible on the HIGH half, silent on the
    // LOW half, NOT the inverse. Period 1 toggles every 16 CPU cycles.
    #[test]
    fn mixer_tone_only_channel_follows_polarity_not_its_inverse() {
        let mut chip = chip_with(|c| {
            c.write_index(0);
            c.write_data(1); // tone A period 1
            c.write_index(1);
            c.write_data(0);
            c.write_index(7);
            c.write_data(0x38); // tone A enabled, noise disabled
            c.write_index(8);
            c.write_data(0x0F); // fixed level 15
        });

        assert!(!chip.tone_polarity[0]);
        assert_eq!(chip.mix(), 0.0);
        run(&mut chip, 16);
        assert!(chip.tone_polarity[0]);
        assert!((chip.mix() - GAIN).abs() < 1e-6);
        run(&mut chip, 15);
        assert!((chip.mix() - GAIN).abs() < 1e-6);
        run(&mut chip, 1);
        assert!(!chip.tone_polarity[0]);
        assert_eq!(chip.mix(), 0.0);
    }

    // (e) Noise LFSR sanity: the x^17 + x^14 shift-right register has
    // the full 2^17 - 1 sequence from any nonzero seed and never
    // reaches the absorbing zero state.
    #[test]
    fn noise_lfsr_has_full_period() {
        let mut chip = Sunsoft5bAudio::new();
        let seed = chip.noise_lfsr;
        let mut zero_seen = false;
        for _ in 0..NOISE_LFSR_PERIOD {
            chip.shift_noise_lfsr();
            zero_seen |= chip.noise_lfsr == 0;
        }
        assert!(!zero_seen);
        assert_eq!(chip.noise_lfsr, seed);
        chip.shift_noise_lfsr();
        assert_ne!(chip.noise_lfsr, seed); // not a shorter cycle

        // Period 3 shifts every 3 * 32 = 96 CPU cycles after the first
        // prescaled tick.
        let mut chip = chip_with(|c| {
            c.write_index(6);
            c.write_data(3);
        });
        let before = chip.noise_lfsr;
        run(&mut chip, 15);
        assert_eq!(chip.noise_lfsr, before);
        run(&mut chip, 1);
        assert_ne!(chip.noise_lfsr, before);
        let after_first = chip.noise_lfsr;
        run(&mut chip, 95);
        assert_eq!(chip.noise_lfsr, after_first);
        run(&mut chip, 1);
        assert_ne!(chip.noise_lfsr, after_first);
    }

    // (f) Full-envelope bincode roundtrip through the real savestate
    // machinery (2026-12-18, design §4). Deliberately NOT a serde_json
    // test: the savestate payload is untagged bincode
    // (serialize/mod.rs) and `nes::State` is field-order-positional,
    // so a self-describing codec would silently paper over the exact
    // positional hazard the appended audio field carries (see
    // `mapper69::State`'s `audio` doc comment). A full `Nes` IS
    // constructible from a unit test (`Nes::new` takes the raw
    // Cartridge and `system_bus().write_byte` reaches the mapper
    // ports), so this drives the chip through the CPU bus, encodes the
    // v6 envelope, and decodes it back.
    #[test]
    fn audio_field_survives_full_envelope_bincode_roundtrip() {
        use crate::cartridge::{Cartridge, Mirroring};
        use crate::mapper;
        use crate::nes::Nes;
        use crate::serialize::{decode_state, encode_state_with};

        let cart = Cartridge {
            mapper: 69,
            sub_mapper: 0,
            mirroring: Mirroring::Horizontal,
            default_mirroring: Mirroring::Horizontal,
            prg_rom_num_banks: 4,
            prg_rom: vec![0u8; 4 * 16 * 1024],
            chr_num_banks: 2,
            chr: vec![0u8; 2 * 8 * 1024],
            chr_is_ram: false,
            prg_ram: vec![0u8; 8 * 1024],
            is_battery_backed: false,
            is_nes20: false,
            md5: String::new(),
        };
        let mut nes = Nes::new(cart);
        {
            let mut bus = nes.system_bus();
            // Program the chip through the real CPU bus: tone AND noise
            // disabled for channel A (both gates tied high → DC
            // pass-through) at fixed level 15 -- non-silent and
            // deterministic.
            bus.write_byte(0xC000, 7);
            bus.write_byte(0xE000, 0x3F);
            bus.write_byte(0xC000, 8);
            bus.write_byte(0xE000, 0x0F);
        }

        let before = nes.get_state();
        let blob = encode_state_with(&nes, true).expect("v6 envelope encode");
        let (after, _oam, _odo, _filter) = decode_state(&blob).expect("v6 envelope decode");

        let (src_audio, dst_audio) = match (&before.mapper, &after.mapper) {
            (mapper::State::State69(a), mapper::State::State69(b)) => (&a.audio, &b.audio),
            _ => panic!("fixture must carry mapper-69 state"),
        };
        // Chip content survived the positional payload: full-level DC
        // channel pre-encode, identical mix post-decode.
        assert!((src_audio.mix() - GAIN).abs() < 1e-6);
        assert_eq!(src_audio.mix(), dst_audio.mix());
    }

    // Default is the powered-off chip (§4): silent mix, matching the
    // pre-implementation behavior a restore lands on whenever the chip
    // is default-constructed (in-memory path / self-describing codecs;
    // for the positional-bincode caveat see `mapper69::State`'s
    // `audio` doc comment).
    #[test]
    fn default_is_silent() {
        let mut chip = Sunsoft5bAudio::default();
        assert_eq!(chip.mix(), 0.0);
        run(&mut chip, 1000);
        assert_eq!(chip.mix(), 0.0);
    }
}
