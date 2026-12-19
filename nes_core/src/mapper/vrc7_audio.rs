// Konami VRC7 (mapper 85) expansion audio: a YM2413-class OPLL with 6
// channels of 2-operator FM. Rhythm mode is absent from the VRC7.
//
// Implemented per `docs/design/expansion_audio_2026-12-18.md` §2.3
// (2026-12-18), following the `vrc6_audio.rs` producer pattern: a
// self-contained chip struct with `tick_cpu_cycle()` (one call per CPU
// cycle from `Apu::tick`) and `mix()` (summed at the 41-cycle
// decimation point).
//
// ACCEPTED APPROXIMATION LEVEL (so a future reader doesn't chase
// bit-exactness -- design doc §2.3 / risk #8):
//   * The 15-patch ROM below carries placeholder values; the
//     VRC7-specific table must be lifted verbatim from the published
//     source (nesdev VRC7 audio page / Mesen) during the live pass.
//   * The envelope generator is a standard OPLL EG (key-scale rate and
//     level, AR/DR/SL/RR phases, sustain flag holding at SL) driven by
//     an approximated rate table at a fixed EG-tick cadence. EG
//     micro-timing is NOT cycle-accurate.
//   * The DAC nonlinearity is not modeled: each channel produces a
//     linear signed value and the six channels are summed linearly
//     into the cartridge audio-in pin (design doc §3 -- expansion
//     chips have independent DACs, so this is a linear post-gain, not
//     a `TND_TABLE` extension).
//   * The bit-exact log-sine/exp DAC path is approximated with a
//     log-sine magnitude table + exp table in log2 units (256 entries
//     each, 8 fractional bits) -- the standard two-table FM shape, but
//     with unit scaling chosen here rather than lifted from a
//     reference core.
//
// REGISTER MAP (fields decoded in `write_data`/`apply_register`;
// packing notes carry VERIFY tags where the design doc defers to the
// live pass):
//   $00-$07  user instrument params, mod/car pairs:
//            $00/$01 AM/VIB/EG/KSR/MULT (mod, car)
//            $02      mod KL(6-4) / TL(3-0)
//            $03      car KL(6-4) / DC(3) / DM(2) / FB(1-0)
//            $04/$05  AR/DR (mod, car)   $06/$07  SL/RR (mod, car)
//   $08      rhythm control -- unconnected on the VRC7, stored+ignored
//   $10-$15  F-number LSB per channel
//   $20-$25  per channel: sustain(7), KEY ON(4), block(3-1), fnum MSB(0)
//   $30-$35  per channel: volume attenuation(7-4), instrument(3-0)
//
// VERIFY (bit packing): the design doc's §2.3 summary places key-on at
// bit 4 of $30-$35 together with a 4-bit volume AND the instrument
// select, which cannot all fit in 8 bits alongside a 16-entry patch
// list (4+4+1 > 8). This implementation follows the YM2413-standard
// packing instead (key-on at $20-$25 bit 4, matching the YM2413 die
// the VRC7 is built from); it is the one thing to lift verbatim from
// the nesdev VRC7 page / Mesen during the live pass, and every field
// decode is isolated in `apply_register` so the flip is a few lines.

use crate::cpu::CPU_FREQUENCY;

use serde_derive::{Deserialize, Serialize};

pub const NUM_CHANNELS: usize = 6;

// 2026-12-18 (design doc §2.3): "VRC7's chip clock is ≈ CPU/2 -- VERIFY
// the constant by pitch-matching Lagrange Point." Implementation
// reading: the YM2413-class die is fed the NTSC colorburst
// (2 × CPU_FREQUENCY ≈ 3.579546 MHz, the same clock family a discrete
// YM2413 runs on), and the /4 internal operator cadence that follows
// is CPU/2 -- the doc's figure. With this constant the OPLL-standard
// rate form below puts fnum 290 / block 4 at 440 Hz, matching the
// familiar OPL/OPLL F-number tables. If the live pitch-match
// disagrees, this single constant is the knob.
const CHIP_CLOCK: u64 = 2 * CPU_FREQUENCY; // ≈ colorburst -- VERIFY by pitch match

// Phase accumulators are 24-bit fixed point; the top 8 bits index the
// 256-entry log-sine table.
const PHASE_BITS: u32 = 24;

// EG attenuation unit = 0.1875 dB (the OPLL EG step). Silence when the
// log-domain total reaches 2^-16 of full scale (EG_OFF units × 8 into
// the log2 domain = 4096).
const EG_OFF: u16 = 512;

// EG ticks every 4 CPU cycles; channel outputs are recomputed every 36
// CPU cycles (≈ 49.7 kHz -- the YM2413's MCLK/72 sample cadence), so
// the per-CPU-cycle hot path is the 12 phase adds plus the EG/LFO
// divider, per the design doc's performance note.
const EG_DIVIDER: u8 = 4;
const SAMPLE_INTERVAL: u8 = 36;

// Per-channel full-scale weight. Design doc §2.3: VRC7 is documented
// as loud vs the 2A03 (a solo pulse at full volume ≈ 0.149); the
// 0.22-0.30 band lands per-channel full-scale ≈ 1.5-2× a pulse, and
// the doc says err loud-first. Sum of six keyed channels overflows 1.0
// on purpose -- `Apu::tick` clips after the sum, matching Mesen.
const CHANNEL_GAIN: f32 = 0.26; // CALIBRATE ±3 dB vs a Mesen dump

// Log-sine magnitudes: LOG_SIN[i] = -log2(|sin(2πi/256)|) × 256,
// capped at 4096 (≥ 16 octaves of attenuation = silence). Index bit 7
// carries the sine's sign (the table stores magnitudes only).
const LOG_SIN: [u16; 256] = [
    4096, 1369, 1113, 964, 858, 776, 709, 652,
    604, 561, 523, 488, 457, 428, 402, 377,
    355, 334, 314, 295, 278, 261, 246, 231,
    217, 204, 191, 179, 168, 157, 147, 137,
    128, 119, 111, 103, 95, 88, 81, 74,
    68, 62, 57, 51, 46, 42, 37, 33,
    29, 26, 22, 19, 16, 14, 11, 9,
    7, 5, 4, 3, 2, 1, 0, 0,
    0, 0, 0, 1, 2, 3, 4, 5,
    7, 9, 11, 14, 16, 19, 22, 26,
    29, 33, 37, 42, 46, 51, 57, 62,
    68, 74, 81, 88, 95, 103, 111, 119,
    128, 137, 147, 157, 168, 179, 191, 204,
    217, 231, 246, 261, 278, 295, 314, 334,
    355, 377, 402, 428, 457, 488, 523, 561,
    604, 652, 709, 776, 858, 964, 1113, 1369,
    4096, 1369, 1113, 964, 858, 776, 709, 652,
    604, 561, 523, 488, 457, 428, 402, 377,
    355, 334, 314, 295, 278, 261, 246, 231,
    217, 204, 191, 179, 168, 157, 147, 137,
    128, 119, 111, 103, 95, 88, 81, 74,
    68, 62, 57, 51, 46, 42, 37, 33,
    29, 26, 22, 19, 16, 14, 11, 9,
    7, 5, 4, 3, 2, 1, 0, 0,
    0, 0, 0, 1, 2, 3, 4, 5,
    7, 9, 11, 14, 16, 19, 22, 26,
    29, 33, 37, 42, 46, 51, 57, 62,
    68, 74, 81, 88, 95, 103, 111, 119,
    128, 137, 147, 157, 168, 179, 191, 204,
    217, 231, 246, 261, 278, 295, 314, 334,
    355, 377, 402, 428, 457, 488, 523, 561,
    604, 652, 709, 776, 858, 964, 1113, 1369,
];

// Exp table closing the log domain: for a total log2 attenuation x
// (8 fractional bits), linear amplitude = EXP[x & 0xFF] >> (x >> 8),
// with EXP[i] = round(2048 · 2^(-i/256)). Full scale = 2048.
const EXP: [u16; 256] = [
    2048, 2042, 2037, 2031, 2026, 2020, 2015, 2010,
    2004, 1999, 1993, 1988, 1983, 1977, 1972, 1966,
    1961, 1956, 1951, 1945, 1940, 1935, 1930, 1924,
    1919, 1914, 1909, 1904, 1898, 1893, 1888, 1883,
    1878, 1873, 1868, 1863, 1858, 1853, 1848, 1843,
    1838, 1833, 1828, 1823, 1818, 1813, 1808, 1803,
    1798, 1794, 1789, 1784, 1779, 1774, 1769, 1765,
    1760, 1755, 1750, 1746, 1741, 1736, 1732, 1727,
    1722, 1717, 1713, 1708, 1704, 1699, 1694, 1690,
    1685, 1681, 1676, 1672, 1667, 1663, 1658, 1654,
    1649, 1645, 1640, 1636, 1631, 1627, 1623, 1618,
    1614, 1609, 1605, 1601, 1596, 1592, 1588, 1584,
    1579, 1575, 1571, 1566, 1562, 1558, 1554, 1550,
    1545, 1541, 1537, 1533, 1529, 1525, 1520, 1516,
    1512, 1508, 1504, 1500, 1496, 1492, 1488, 1484,
    1480, 1476, 1472, 1468, 1464, 1460, 1456, 1452,
    1448, 1444, 1440, 1436, 1433, 1429, 1425, 1421,
    1417, 1413, 1409, 1406, 1402, 1398, 1394, 1391,
    1387, 1383, 1379, 1376, 1372, 1368, 1364, 1361,
    1357, 1353, 1350, 1346, 1342, 1339, 1335, 1332,
    1328, 1324, 1321, 1317, 1314, 1310, 1307, 1303,
    1300, 1296, 1292, 1289, 1286, 1282, 1279, 1275,
    1272, 1268, 1265, 1261, 1258, 1255, 1251, 1248,
    1244, 1241, 1238, 1234, 1231, 1228, 1224, 1221,
    1218, 1214, 1211, 1208, 1205, 1201, 1198, 1195,
    1192, 1188, 1185, 1182, 1179, 1176, 1172, 1169,
    1166, 1163, 1160, 1157, 1154, 1150, 1147, 1144,
    1141, 1138, 1135, 1132, 1129, 1126, 1123, 1120,
    1117, 1114, 1111, 1108, 1105, 1102, 1099, 1096,
    1093, 1090, 1087, 1084, 1081, 1078, 1075, 1072,
    1069, 1066, 1064, 1061, 1058, 1055, 1052, 1049,
    1046, 1044, 1041, 1038, 1035, 1032, 1030, 1027,
];

// Key-scale level per KL code, indexed by the key-scale address
// ksl = min(15, 2·block + fnum MSB). Values in EG units (0.1875 dB);
// slopes follow the textbook dB/octave ladder (0 / 1.5 / 3 / 6 dB per
// octave -- VERIFY the code→slope assignment and the mid-range offset
// shape against Mesen; real OPL tables hold 0 dB at low ksl
// addresses, this linear form does not).
const KL_TABLE: [[u8; 16]; 4] = [
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60],
    [0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120],
    [0, 16, 32, 48, 64, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240],
];

// EG advance per EG tick (EG units of 0.1875 dB) by 4-bit rate code.
// Rate 0 = frozen, rate 15 = effectively instant. Exponential-ish
// spread anchored at the two ends; the middle rates are an
// approximation of the OPLL EG rate schedule. CALIBRATE against a
// Mesen note-envelope capture during the live pass.
const RATE_STEP: [u16; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256];

// PATCH ROM: VERIFY against the published VRC7 table (live session).
// The VRC7's instrument ROM is 15 patches × 8 parameter bytes (the
// same layout as a YM2413 user instrument), recovered from die shots
// and published on the nesdev VRC7 audio page / in Mesen's source.
// The rows below are structural placeholders -- plausible FM presets
// in the standard layout, NOT the published values -- so the patch
// plumbing is testable while the timbre stays honestly flagged. Lift
// the published table verbatim during the live pass; do not assert
// timbre-dependent behavior until then.
const PATCH_ROM: [[u8; 8]; 15] = [
    [0x21, 0x21, 0x06, 0x00, 0xA6, 0xA6, 0x88, 0x88], // 01 violin-ish
    [0x21, 0x21, 0x08, 0x00, 0x94, 0x94, 0x66, 0x66], // 02 guitar-ish
    [0x21, 0x21, 0x04, 0x00, 0xF2, 0xF2, 0xC9, 0xC9], // 03 piano-ish
    [0x21, 0x21, 0x02, 0x00, 0x85, 0x85, 0x5A, 0x5A], // 04 flute-ish
    [0x22, 0x21, 0x03, 0x01, 0x63, 0x83, 0x51, 0x51], // 05 clarinet-ish
    [0x21, 0x21, 0x01, 0x02, 0x97, 0x97, 0x51, 0x51], // 06 brass-ish
    [0x21, 0x22, 0x00, 0x00, 0x6F, 0x6F, 0x40, 0x40], // 07 organ-ish
    [0x21, 0x21, 0x02, 0x01, 0x83, 0x83, 0x71, 0x71], // 08 horn-ish
    [0x21, 0x21, 0x05, 0x00, 0x74, 0x94, 0x81, 0x81], // 09 reed-ish
    [0x21, 0x21, 0x07, 0x02, 0xA5, 0xA5, 0x69, 0x69], // 10 synth-ish
    [0x24, 0x21, 0x03, 0x00, 0x92, 0x92, 0x71, 0x71], // 11 bell-ish
    [0x21, 0x21, 0x09, 0x04, 0x51, 0x71, 0x42, 0x42], // 12 vibraphone-ish
    [0x21, 0x21, 0x00, 0x03, 0xE1, 0xE1, 0xD8, 0xD8], // 13 bass-ish
    [0x21, 0x21, 0x0A, 0x00, 0x67, 0x67, 0x30, 0x30], // 14 xylophone-ish
    [0x21, 0x21, 0x0C, 0x05, 0xB3, 0xB3, 0x75, 0x75], // 15 split-ish
];

#[derive(Clone, Copy, PartialEq, Eq, Debug, Deserialize, Serialize)]
enum EgStage {
    // Silent (envelope parked at EG_OFF, e.g. before the first key-on
    // or after a release finished).
    Off,
    Attack,
    Decay,
    // Key held, sustain active: parked at the sustain level.
    Hold,
    // Key off (or sustain flag clear post-decay): releasing at RR.
    Release,
}

// One FM operator: modulator or carrier of one channel. Patch
// parameters mirror the $00-$07 fields; runtime state is the phase
// accumulator, the EG attenuation, and the EG stage.
#[derive(Clone, Copy, Deserialize, Serialize)]
pub struct Operator {
    pub am: bool,
    pub vib: bool,
    pub eg_type: bool,
    pub ksr: bool,
    pub mult: u8,
    pub kl: u8,
    pub tl: u8,
    pub dc: bool, // stored only -- no waveform select in a sine-only model
    pub dm: bool, // stored only -- see above
    pub fb: u8,
    pub ar: u8,
    pub dr: u8,
    pub sl: u8,
    pub rr: u8,
    pub phase: u32,
    // Precomputed per-operator phase increment (base channel rate
    // scaled by MULT). Register writes refresh this so the per-cycle
    // hot path below stays adds-only.
    pub increment: u32,
    // EG state. `atten` is in EG units (0.1875 dB), 0 = full volume.
    pub atten: u16,
    pub stage: EgStage,
    // Per-EG-tick vibrato offset for the phase add (recomputed by the
    // LFO tick; zero when vibrato is off).
    pub vib_delta: i32,
}

impl Operator {
    fn new() -> Self {
        Self {
            am: false,
            vib: false,
            eg_type: false,
            ksr: false,
            mult: 0,
            kl: 0,
            tl: 0,
            dc: false,
            dm: false,
            fb: 0,
            ar: 0,
            dr: 0,
            sl: 0,
            rr: 0,
            phase: 0,
            increment: 0,
            atten: EG_OFF,
            stage: EgStage::Off,
            vib_delta: 0,
        }
    }
}

#[derive(Clone, Copy, Deserialize, Serialize)]
pub struct Channel {
    pub mod_op: Operator,
    pub car_op: Operator,
    // 9-bit F-number + 3-bit block ($10-$15 / $20-$25).
    pub fnum: u16,
    pub block: u8,
    // $20-$25 bit 7.
    pub sustain: bool,
    // $20-$25 bit 4 (VERIFY -- see the module-header note on packing).
    pub key_on: bool,
    // $30-$35 bits 7-4, attenuation-style (0 = loudest -- YM2413 TL
    // convention. VERIFY the polarity against the nesdev VRC7 page).
    pub volume: u8,
    // $30-$35 bits 3-0: 0 = user bank $00-$07, 1-15 = ROM patch.
    pub instrument: u8,
    // Base (MULT=1) phase increment, precomputed on register write.
    pub increment: u32,
    // Last modulator output -- the modulator's self-feedback source.
    pub prev_mod: i16,
    // Last synthesized carrier output (±2048 scale), refreshed at the
    // chip's sample cadence; `mix()` just sums these.
    pub out: i16,
}

impl Channel {
    fn new() -> Self {
        Self {
            mod_op: Operator::new(),
            car_op: Operator::new(),
            fnum: 0,
            block: 0,
            sustain: false,
            key_on: false,
            volume: 0,
            instrument: 0,
            increment: 0,
            prev_mod: 0,
            out: 0,
        }
    }

    // Load the 8-byte patch row into the operator pair (0 = user bank
    // reads `regs[0..8]`, 1-15 read the ROM) and refresh the
    // precomputed phase increments, since MULT may have changed.
    fn set_patch(&mut self, row: &[u8; 8]) {
        let (m, c) = (&mut self.mod_op, &mut self.car_op);
        m.am = row[0] & 0x80 != 0;
        m.vib = row[0] & 0x40 != 0;
        m.eg_type = row[0] & 0x20 != 0;
        m.ksr = row[0] & 0x10 != 0;
        m.mult = row[0] & 0x0F;
        c.am = row[1] & 0x80 != 0;
        c.vib = row[1] & 0x40 != 0;
        c.eg_type = row[1] & 0x20 != 0;
        c.ksr = row[1] & 0x10 != 0;
        c.mult = row[1] & 0x0F;
        m.kl = (row[2] >> 4) & 0x07;
        m.tl = row[2] & 0x0F;
        c.kl = (row[3] >> 4) & 0x07;
        c.dc = row[3] & 0x08 != 0;
        c.dm = row[3] & 0x04 != 0;
        m.fb = row[3] & 0x03;
        m.ar = row[4] >> 4;
        m.dr = row[4] & 0x0F;
        c.ar = row[5] >> 4;
        c.dr = row[5] & 0x0F;
        m.sl = row[6] >> 4;
        m.rr = row[6] & 0x0F;
        c.sl = row[7] >> 4;
        c.rr = row[7] & 0x0F;
        self.refresh_increments();
    }

    // Recompute the base increment and both operator increments from
    // fnum/block/MULT. Called on every register write that can affect
    // them; never from the per-cycle hot path.
    fn refresh_increments(&mut self) {
        self.increment = phase_increment(self.fnum, self.block);
        let base = self.increment;
        for op in [&mut self.mod_op, &mut self.car_op] {
            // MULT 0 halves the rate (the YM2413 convention).
            op.increment = if op.mult == 0 {
                base / 2
            } else {
                base * op.mult as u32
            };
        }
    }
}

#[derive(Clone, Deserialize, Serialize)]
pub struct Vrc7Audio {
    // $9010 register index latch ($9030 writes land here).
    pub latch: u8,
    // Full register file, $00-$3F.
    #[serde(with = "serde_bytes")]
    pub regs: [u8; 64],
    pub channels: [Channel; NUM_CHANNELS],
    // LFO counters, advanced once per EG tick.
    // Vibrato: u16 square at 2^-16 of the EG rate (≈ 6.8 Hz --
    // CALIBRATE toward the YM2413's 6.06 Hz).
    pub lfo_vib: u16,
    // Tremolo: triangle over 2^17 EG ticks (≈ 3.4 Hz), depth up to
    // 24 EG units (≈ 4.5 dB -- VERIFY the OPLL AM depth).
    pub lfo_am: u32,
    // Derived LFO outputs applied by the hot path / output refresh.
    pub vib_sign: i32,
    pub am_depth: u16,
    // Sub-counters for the EG and sample cadences.
    pub eg_div: u8,
    pub sample_div: u8,
}

impl Vrc7Audio {
    // Power-on state: every channel key-off with the envelope parked
    // at EG_OFF -- fully silent, which reproduces pre-implementation
    // behavior exactly when an old savestate restores this via
    // `#[serde(default)]` (design doc §4).
    pub fn new() -> Self {
        Self {
            latch: 0,
            regs: [0; 64],
            channels: std::array::from_fn(|_| Channel::new()),
            lfo_vib: 0,
            lfo_am: 0,
            vib_sign: 1,
            am_depth: 0,
            eg_div: 0,
            sample_div: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    // $9010: register index latch.
    pub fn write_select(&mut self, value: u8) {
        // Upper address bits don't select anything on the VRC7's
        // 6-bit register space (VERIFY the mask against Mesen).
        self.latch = value & 0x3F;
    }

    // $9030: data write into the latched register.
    pub fn write_data(&mut self, value: u8) {
        let idx = self.latch as usize;
        if idx >= self.regs.len() {
            return;
        }
        self.regs[idx] = value;
        self.apply_register(idx as u8, value);
    }

    // Convenience path (tests / direct programming): select + data in
    // one call. The mapper goes through `write_select`/`write_data`.
    pub fn write_register(&mut self, index: u8, value: u8) {
        self.write_select(index);
        self.write_data(value);
    }

    fn apply_register(&mut self, index: u8, value: u8) {
        match index {
            // User instrument params: live for every channel still on
            // the user bank (instrument 0).
            0x00..=0x07 => {
                let row: [u8; 8] = self.regs[0..8].try_into().unwrap();
                for ch in &mut self.channels {
                    if ch.instrument == 0 {
                        ch.set_patch(&row);
                    }
                }
            }
            // $08 rhythm control -- unconnected on the VRC7 (no rhythm
            // mode). Stored so a readback-style probe sees the write,
            // otherwise ignored.
            0x08 => {}
            // F-number LSB.
            0x10..=0x15 => {
                let ch = (index - 0x10) as usize;
                let f = &mut self.channels[ch];
                f.fnum = (f.fnum & 0x100) | value as u16;
                f.refresh_increments();
            }
            // Sustain / KEY ON / block / F-number MSB.
            0x20..=0x25 => {
                let ch = (index - 0x20) as usize;
                self.write_channel_config(ch, value);
            }
            // Volume attenuation + instrument select.
            0x30..=0x35 => {
                let ch = (index - 0x30) as usize;
                let c = &mut self.channels[ch];
                c.volume = (value >> 4) & 0x0F;
                let instrument = value & 0x0F;
                if instrument != c.instrument {
                    c.instrument = instrument;
                    if instrument == 0 {
                        let row: [u8; 8] = self.regs[0..8].try_into().unwrap();
                        c.set_patch(&row);
                    } else {
                        c.set_patch(&PATCH_ROM[(instrument - 1) as usize]);
                    }
                }
            }
            _ => {}
        }
    }

    fn write_channel_config(&mut self, ch: usize, value: u8) {
        let c = &mut self.channels[ch];
        c.sustain = value & 0x80 != 0;
        let key = value & 0x10 != 0;
        c.block = ((value >> 1) & 0x07) as u8;
        c.fnum = (c.fnum & 0xFF) | (((value as u16) & 0x01) << 8);
        c.refresh_increments();
        // Key-on starts the EG attack from silence; key-off drops any
        // live envelope into release. Phase accumulators are NOT
        // reset (the OPLL keeps its phase generators free-running).
        if key && !c.key_on {
            c.key_on = true;
            for op in [&mut c.mod_op, &mut c.car_op] {
                op.stage = EgStage::Attack;
                op.atten = EG_OFF;
            }
        } else if !key && c.key_on {
            c.key_on = false;
            for op in [&mut c.mod_op, &mut c.car_op] {
                if op.stage != EgStage::Off {
                    op.stage = EgStage::Release;
                }
            }
        }
    }

    // Per-CPU-cycle hot path: 12 phase adds (6 channels × 2 ops,
    // precomputed increments) plus the EG/LFO divider and the sample
    // cadence counter. No allocation, no table lookups.
    pub fn tick_cpu_cycle(&mut self) {
        for ch in &mut self.channels {
            let m = &mut ch.mod_op;
            m.phase = m
                .phase
                .wrapping_add(m.increment.wrapping_add(m.vib_delta as u32));
            let c = &mut ch.car_op;
            c.phase = c
                .phase
                .wrapping_add(c.increment.wrapping_add(c.vib_delta as u32));
        }
        self.eg_div += 1;
        if self.eg_div >= EG_DIVIDER {
            self.eg_div = 0;
            self.tick_eg();
        }
        self.sample_div += 1;
        if self.sample_div >= SAMPLE_INTERVAL {
            self.sample_div = 0;
            self.update_outputs();
        }
    }

    // One EG tick: LFO counters, vibrato deltas, then one envelope
    // step per operator on a keyed channel.
    fn tick_eg(&mut self) {
        self.lfo_vib = self.lfo_vib.wrapping_add(1);
        self.lfo_am = (self.lfo_am + 1) & 0x1_FFFF;
        // Vibrato: square ±inc/64 at the LFO rate. Approximation --
        // the YM's vibrato is a stepped triangle (CALIBRATE).
        self.vib_sign = if self.lfo_vib & 0x8000 != 0 { 1 } else { -1 };
        // Tremolo: triangle depth, computed once per EG tick.
        let tri = if self.lfo_am & 0x1_0000 != 0 {
            (0x1_FFFF - self.lfo_am) >> 11
        } else {
            self.lfo_am >> 11
        };
        self.am_depth = ((tri * 24) >> 6) as u16;

        for ch in &mut self.channels {
            let rks = (ch.block << 1) + ((ch.fnum >> 8) as u8 & 1);
            let sustain = ch.sustain;
            let sign = self.vib_sign;
            let ops = [&mut ch.mod_op, &mut ch.car_op];
            for op in ops {
                op.vib_delta = if op.vib {
                    ((op.increment >> 6) as i32) * sign
                } else {
                    0
                };
                step_envelope(rks, sustain, op);
            }
        }
    }

    // Recompute both operators' outputs for every channel -- the
    // modulator (with self-feedback) phase-modulates the carrier.
    fn update_outputs(&mut self) {
        let am_depth = self.am_depth;
        for ch in &mut self.channels {
            let (mod_out, car_out) = synth_channel(ch, am_depth);
            ch.prev_mod = mod_out;
            ch.out = car_out;
        }
    }

    // Sum of the per-channel outputs, gain-applied. Signed FM output
    // in roughly ±(6 × CHANNEL_GAIN); the >1.0 side is clipped by
    // `Apu::tick` after the linear post-gain sum (design doc §3) and
    // the sinks clamp to [-1, 1] on the way to i16.
    pub fn mix(&self) -> f32 {
        let mut sum = 0.0f32;
        for ch in &self.channels {
            sum += ch.out as f32;
        }
        (sum / 2048.0 * CHANNEL_GAIN).clamp(-1.0, 1.0)
    }
}

impl Default for Vrc7Audio {
    fn default() -> Self {
        Self::new()
    }
}

// OPLL-standard rate form: f = fnum · 2^block · CLK / (2^19 · 72).
// Hand check: fnum = 290, block = 4 at the colorburst clock → 440 Hz,
// matching the familiar OPL/OPLL F-number tables. Precomputed into a
// 24-bit per-CPU-cycle phase increment on register write.
fn phase_increment(fnum: u16, block: u8) -> u32 {
    let f = (fnum as u64) << block;
    let num = f * CHIP_CLOCK * (1u64 << PHASE_BITS);
    let den = (72u64 << 19) * CPU_FREQUENCY;
    ((num + den / 2) / den) as u32
}

// Key-scale rate offset: Rks = 2·block + fnum MSB, capped into the
// 4-bit rate. Applied only when the operator's KSR bit is set.
// VERIFY the exact Rks formula against Mesen's OPLL.
fn effective_rate(rate: u8, ksr: bool, rks: u8) -> u8 {
    if rate == 0 || !ksr {
        return rate;
    }
    rate.saturating_add(rks).min(15)
}

// One EG step for one operator. Stages: attack (AR down from EG_OFF
// to 0), decay (DR up to the sustain level), hold (sustain flag or
// EG-type bit set -- parked at SL while the key is down), release (RR
// up to EG_OFF). With the sustain path clear, the decay rolls into a
// release at RR -- the documented YM2413 behavior where notes decay
// away while held. VERIFY the hold-at-SL interaction between the
// channel sustain bit ($20 b7) and the patch EG bit ($00/$01 b5).
fn step_envelope(rks: u8, sustain: bool, op: &mut Operator) {
    match op.stage {
        EgStage::Off | EgStage::Hold => {}
        EgStage::Attack => {
            let rate = effective_rate(op.ar, op.ksr, rks);
            op.atten = op.atten.saturating_sub(RATE_STEP[rate as usize]);
            if op.atten == 0 {
                op.stage = EgStage::Decay;
            }
        }
        EgStage::Decay => {
            let rate = effective_rate(op.dr, op.ksr, rks);
            op.atten = (op.atten + RATE_STEP[rate as usize]).min(EG_OFF);
            let sl = (op.sl as u16) * 16; // SL: 3 dB per code
            if op.atten >= sl {
                op.atten = sl;
                op.stage = if sustain || op.eg_type {
                    EgStage::Hold
                } else {
                    EgStage::Release
                };
            }
        }
        EgStage::Release => {
            let rate = effective_rate(op.rr, op.ksr, rks);
            op.atten = (op.atten + RATE_STEP[rate as usize]).min(EG_OFF);
            if op.atten >= EG_OFF {
                op.stage = EgStage::Off;
            }
        }
    }
}

// Total log-domain attenuation for one operator, in EG units. TL is a
// modulator-only field (0 on carriers -- $03 carries no TL); the
// channel volume rides the carrier only.
fn op_atten(ch: &Channel, op: &Operator, ksl: usize, am_depth: u16, extra: u16) -> u16 {
    let kl = KL_TABLE[(op.kl & 0x03) as usize][ksl] as u16;
    let tl = (op.tl as u16) * 4; // TL: 0.75 dB per step -- VERIFY
    let am = if op.am { am_depth } else { 0 };
    op.atten + kl + tl + am + extra
}

// Linear output for one operator at an already-computed table index
// (so the modulator's phase-modulation offset can be folded in).
// Returns ±EXP scale (±2048) or 0 when the total attenuation reaches
// 2^-16 of full scale.
fn output_at_index(idx: usize, atten: u16) -> i32 {
    let x = LOG_SIN[idx] as u32 + ((atten as u32) << 3); // EG unit → log2 unit
    if x >= 4096 {
        return 0;
    }
    let lin = (EXP[(x & 0xFF) as usize] as u32) >> (x >> 8); // shift ≤ 15 here
    if idx & 0x80 == 0 {
        lin as i32
    } else {
        -(lin as i32)
    }
}

// Pure per-channel synth (no chip state mutated): modulator output --
// self-feedback folded into its phase index -- becomes the carrier's
// phase-modulation offset (full-scale mod ≈ π of phase -- VERIFY the
// OPLL modulation index).
fn synth_channel(ch: &Channel, am_depth: u16) -> (i16, i16) {
    let ksl = (((ch.block << 1) + ((ch.fnum >> 8) as u8 & 1)) as usize).min(15);
    let m = &ch.mod_op;
    let fb = if m.fb == 0 {
        0i32
    } else {
        ((ch.prev_mod as i32) >> 4) << (m.fb - 1)
    };
    let m_idx = (((m.phase >> 16) as i32) + fb) & 0xFF;
    let mod_out = output_at_index(m_idx as usize, op_atten(ch, m, ksl, am_depth, 0));
    let c = &ch.car_op;
    let c_idx = (((c.phase >> 16) as i32) + (mod_out >> 4)) & 0xFF;
    let vol = (ch.volume as u16) * 16; // 3 dB per volume step -- VERIFY
    let car_out = output_at_index(c_idx as usize, op_atten(ch, c, ksl, am_depth, vol));
    (mod_out as i16, car_out as i16)
}


#[cfg(test)]
mod tests {
    use super::*;

    // Program channel 0 for a fast-attack, held note on the user bank
    // (patch 0 -- structural only, no ROM timbre involved): MULT 1 on
    // both operators, no TL/KL/FB, AR/DR 15, SL 2 / RR 15, fnum
    // 0x122 block 4, key per `key_on`.
    fn program_note(a: &mut Vrc7Audio, key_on: bool) {
        a.write_register(0x00, 0x01); // mod: MULT 1
        a.write_register(0x01, 0x01); // car: MULT 1
        a.write_register(0x02, 0x00); // mod: KL 0, TL 0
        a.write_register(0x03, 0x00); // car: KL 0, FB 0
        a.write_register(0x04, 0xFF); // mod: AR 15 / DR 15
        a.write_register(0x05, 0xFF); // car: AR 15 / DR 15
        a.write_register(0x06, 0x2F); // mod: SL 2 / RR 15
        a.write_register(0x07, 0x2F); // car: SL 2 / RR 15
        a.write_register(0x10, 0x22); // ch0 F-num LSB 0x22
        // ch0: sustain on, block 4, fnum MSB 1 (0x122), key per arg.
        let cfg = if key_on {
            0x80 | 0x10 | 0x08 | 0x01
        } else {
            0x80 | 0x08 | 0x01
        };
        a.write_register(0x20, cfg);
    }

    // Select/data routing: $9010 latches, $9030 writes the latched
    // register -- and $08 (rhythm) is stored but ignored.
    #[test]
    fn select_and_data_route_to_the_latched_register() {
        let mut a = Vrc7Audio::new();
        a.write_select(0x10);
        a.write_data(0x77);
        assert_eq!(a.latch, 0x10);
        assert_eq!(a.regs[0x10], 0x77);
        a.write_register(0x08, 0x5A); // rhythm: stored, ignored
        assert_eq!(a.regs[0x08], 0x5A);
    }

    // Power-on is fully silent: the envelope is parked at EG_OFF with
    // stage Off, so mix() stays exactly 0 no matter how long phases
    // run.
    #[test]
    fn default_is_silent() {
        let mut a = Vrc7Audio::new();
        program_note(&mut a, false); // params only, key off
        for _ in 0..5000 {
            a.tick_cpu_cycle();
        }
        assert_eq!(a.mix(), 0.0);
        assert_eq!(a.channels[0].mod_op.stage, EgStage::Off);
    }

    // Key-on starts the EG attack (stage + level move immediately) and
    // the channel output leaves zero; key-off drops the live envelope
    // into release, which decays back to full silence.
    #[test]
    fn key_on_attacks_and_key_off_releases() {
        let mut a = Vrc7Audio::new();
        program_note(&mut a, false);
        for _ in 0..100 {
            a.tick_cpu_cycle();
        }
        assert_eq!(a.mix(), 0.0, "pre-key-on channel must stay silent");

        a.write_register(0x20, 0x99); // key on (sustain on, block 4, MSB 1)
        assert!(a.channels[0].key_on);
        assert_eq!(a.channels[0].car_op.stage, EgStage::Attack);
        assert_eq!(a.channels[0].car_op.atten, EG_OFF);

        // Attack at rate 15 is ~instant (2 EG ticks); the note then
        // holds at SL (sustain bit set). Output must leave zero.
        let mut loud = 0.0f32;
        for _ in 0..4096 {
            a.tick_cpu_cycle();
            loud = loud.max(a.mix().abs());
        }
        assert!(loud > 0.05, "keyed channel must be audible, peak {loud}");
        assert_eq!(a.channels[0].car_op.stage, EgStage::Hold);
        assert!(a.channels[0].car_op.atten <= 16 * 2); // parked at SL 2

        a.write_register(0x20, 0x89); // key off (bit 4 clear)
        assert!(!a.channels[0].key_on);
        assert_eq!(a.channels[0].car_op.stage, EgStage::Release);
        for _ in 0..4096 {
            a.tick_cpu_cycle();
        }
        assert_eq!(a.channels[0].car_op.stage, EgStage::Off);
        assert_eq!(a.mix(), 0.0, "release must decay back to silence");
    }

    // F-num/block writes refresh the precomputed phase increment.
    // Hand-computed from the OPLL rate form f = fnum·2^block·CLK/(72·2^19)
    // with CLK = 2·CPU: inc = fnum·2^block·8/9 (24-bit per-CPU-cycle
    // fixed point). fnum 0x122 = 290, block 4 → 290·16·8/9 = 4124.4 →
    // 4124 (≈ 440 Hz at CPU/2^24·4124 = 439.9 Hz); block 5 doubles it.
    #[test]
    fn fnum_block_write_updates_precomputed_increment() {
        assert_eq!(phase_increment(290, 4), 4124);
        assert_eq!(phase_increment(290, 5), 8249);
        // 1.789773 MHz / 2^24 · 4124 ≈ 440 Hz -- the hand check.
        let hz = 4124f64 * CPU_FREQUENCY as f64 / (1u64 << PHASE_BITS) as f64;
        assert!((hz - 440.0).abs() < 1.0, "A4 check, got {hz}");

        let mut a = Vrc7Audio::new();
        a.write_register(0x00, 0x01); // MULT 1 both ops
        a.write_register(0x01, 0x01);
        a.write_register(0x10, 0x22); // fnum LSB
        a.write_register(0x20, 0x09); // block 4, fnum MSB 1, key off
        assert_eq!(a.channels[0].fnum, 0x122);
        assert_eq!(a.channels[0].increment, 4124);
        assert_eq!(a.channels[0].car_op.increment, 4124);
        // Block 5 doubles the rate: 290·32·8/9 = 8248.9 → 8249.
        a.write_register(0x20, 0x0B); // block 5, MSB 1, key still off
        assert_eq!(a.channels[0].block, 5);
        assert_eq!(a.channels[0].increment, 8249);
        assert_eq!(a.channels[0].fnum, 0x122, "LSB survives the MSB write");
    }

    // Volume is attenuation-style: a higher written nibble means
    // quieter. Two chips programmed identically except the volume
    // register must produce strictly different magnitudes.
    #[test]
    fn volume_attenuation_scales_output() {
        let mut loud = Vrc7Audio::new();
        let mut quiet = Vrc7Audio::new();
        program_note(&mut loud, true);
        program_note(&mut quiet, true);
        loud.write_register(0x30, 0x00); // attenuation 0 = loudest
        quiet.write_register(0x30, 0x80); // attenuation 8 = 24 dB down

        let mut peak_loud = 0.0f32;
        let mut peak_quiet = 0.0f32;
        for _ in 0..4096 {
            loud.tick_cpu_cycle();
            quiet.tick_cpu_cycle();
            peak_loud = peak_loud.max(loud.mix().abs());
            peak_quiet = peak_quiet.max(quiet.mix().abs());
        }
        assert!(peak_loud > peak_quiet, "{peak_loud} vs {peak_quiet}");
        assert!(peak_quiet > 0.0, "attenuation 8 must still pass signal");
        assert_eq!(loud.channels[0].car_op.stage, EgStage::Hold);
    }

    // Instrument select loads the ROM patch structurally: the patch
    // row's fields land in the operator pair (no timbre asserted --
    // the ROM values are placeholders pending the live pass).
    #[test]
    fn instrument_select_loads_rom_patch_into_operators() {
        let mut a = Vrc7Audio::new();
        a.write_register(0x30, 0x03); // ch0 = ROM patch 3
        assert_eq!(a.channels[0].instrument, 3);
        let row = PATCH_ROM[2];
        assert_eq!(a.channels[0].mod_op.mult, row[0] & 0x0F);
        assert_eq!(a.channels[0].car_op.mult, row[1] & 0x0F);
        assert_eq!(a.channels[0].mod_op.tl, row[2] & 0x0F);
        assert_eq!(a.channels[0].mod_op.fb, row[3] & 0x03);
        assert_eq!(a.channels[0].mod_op.ar, row[4] >> 4);
        assert_eq!(a.channels[0].car_op.rr, row[7] & 0x0F);
        // Back to the user bank: params mirror regs[0..8] (all zero).
        a.write_register(0x30, 0x00);
        assert_eq!(a.channels[0].instrument, 0);
        assert_eq!(a.channels[0].mod_op.ar, 0);
        // Volume nibble decodes from bits 7-4.
        a.write_register(0x30, 0x50);
        assert_eq!(a.channels[0].volume, 5);
    }

    // A savestate round-trip mid-note must preserve every serialized
    // piece (latch, register file, phase accumulators, EG state, LFO
    // counters) so the synth resumes identically -- verified first by
    // structural equality against pre-divergence captures, then by
    // lock-stepping the restored chip against an untouched twin.
    #[test]
    fn serde_round_trip_mid_note() {
        let mut a = Vrc7Audio::new();
        let mut twin = Vrc7Audio::new();
        program_note(&mut a, true);
        program_note(&mut twin, true);
        for _ in 0..2000 {
            a.tick_cpu_cycle();
            twin.tick_cpu_cycle();
        }

        let bytes = bincode::serialize(&a).expect("serialize Vrc7Audio");
        // Capture the live values the snapshot must reproduce.
        let exp_latch = a.latch;
        let exp_regs = a.regs;
        let exp_increment = a.channels[0].increment;
        let exp_atten = a.channels[0].car_op.atten;
        let exp_stage = a.channels[0].car_op.stage;
        let exp_lfo = (a.lfo_vib, a.lfo_am);

        // Diverge the original, then restore from the snapshot.
        for _ in 0..5000 {
            a.tick_cpu_cycle();
        }
        let mut restored: Vrc7Audio =
            bincode::deserialize(&bytes).expect("deserialize Vrc7Audio");

        assert_eq!(restored.latch, exp_latch);
        assert_eq!(restored.regs, exp_regs);
        assert!(restored.channels[0].key_on);
        assert_eq!(restored.channels[0].fnum, 0x122);
        assert_eq!(restored.channels[0].increment, exp_increment);
        assert_eq!(restored.channels[0].car_op.atten, exp_atten);
        assert_eq!(restored.channels[0].car_op.stage, exp_stage);
        assert_eq!((restored.lfo_vib, restored.lfo_am), exp_lfo);

        // Behavioral check: the restored chip and the untouched twin
        // must stay in exact lock-step from here on.
        for _ in 0..3000 {
            restored.tick_cpu_cycle();
            twin.tick_cpu_cycle();
            assert!((restored.mix() - twin.mix()).abs() < 1e-6);
        }
    }
}
