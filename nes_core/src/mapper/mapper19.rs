// Namco 163 (mapper 19). Wide feature set — 8 KB × 4 PRG banks,
// 1 KB × 12 CHR slots (8 pattern + 4 nametable), battery RAM,
// scanline IRQ, and an 8-channel wavetable synth. The synth is
// implemented in n163_audio.rs per docs/design/
// expansion_audio_2026-12-18.md §2.1 (2026-12-18); banking + IRQ were
// already sufficient to boot the N163 catalog: Rolling Thunder,
// Mappy Land, Family Tennis, Warrior's Legend, Famista '89,
// Dragon Buster II, etc.
//
// 2026-12-18 audio migration note (design §5.5 / risk #2): $4800-$4FFF
// previously read as a constant 0 (audio deferred); it now returns the
// N163 RAM byte at the $F800-latched address — hardware-true readback.
// That is a CPU-observable change. Before shipping beyond this tree,
// trace the catalog ROM set for reads of $4800-$4FFF and confirm no
// title depends on the old wrong-but-shipping 0-return (deferred to the
// live session). Savestate caveat, corrected during adjudication: the
// envelope payload is untagged bincode and mapper19::State is
// field-order-positional mid-stream in nes::State, so a pre-2026-12-18
// mapper-19 blob would NOT default the chip — the appended `audio`
// field shifts its decode (see the `State::audio` doc comment; the
// 2026-12-18 sweep found no banked mapper-19 savestates in the tree).
//
// Register layout is address-sparse but falls into four groups:
//   $4800-$4FFF: sound register data port (N163 RAM read/write)
//   $5000-$57FF: IRQ counter low 8 bits
//   $5800-$5FFF: IRQ counter high 7 bits + enable
//   $6000-$7FFF: optional PRG RAM (write protect via $F800)
//   $8000-$BFFF: 8× 1 KB CHR bank registers, decoded in uniform 2 KiB
//                steps — slot n at $8000 + n*$0800, so reg 7 is $B800-$BFFF
//                (bank value 0x00-0xDF = CHR ROM, 0xE0-0xFF = nametable RAM
//                when enabled)
//   $C000-$C7FF: nametable 0 bank
//   $C800-$CFFF: nametable 1 bank
//   $D000-$D7FF: nametable 2 bank
//   $D800-$DFFF: nametable 3 bank
//   $E000-$E7FF: PRG bank for $8000 — bits 0-5 select the page, bit 6 halts
//                the sound engine (not part of the page index)
//   $E800-$EFFF: PRG bank for $A000 — bits 0-5 select the page, bits 6-7 gate
//                CHR-RAM (not part of the page index)
//   $F000-$F7FF: PRG bank for $C000 — bits 0-5 select the page, bits 6-7 are
//                pin logic (not part of the page index)
//   $F800-$FFFF: sound register select + PRG RAM protection

use crate::cartridge::{self, Cartridge, Mirroring};
use crate::mapper::{self, n163_audio::N163Audio, Mapper};

use serde_derive::{Deserialize, Serialize};

const PRG_BANK: usize = 0x2000; // 8 KB
const CHR_BANK: usize = 0x0400; // 1 KB

pub struct Mapper19 {
    cartridge: Cartridge,
    prg_banks: [u8; 3], // $8000, $A000, $C000; $E000 fixed last
    chr_banks: [u8; 8],
    nt_banks: [u8; 4],
    irq_counter: u16,
    irq_enabled: bool,
    irq_pending: bool,
    prg_ram_protect: u8,
    sound_reg_addr: u8,
    // 2026-12-18 (design §2.1): Namco 163 wavetable synth. The chip
    // owns the $F800 address latch (incl. the bit-7 auto-increment
    // flag); `sound_reg_addr` above predates it and keeps mirroring
    // value & 0x7F for its original state-blob shape.
    audio: N163Audio,
    prg_asm_window: Vec<u8>,
}

#[derive(Deserialize, Serialize)]
pub struct State {
    pub cartridge: cartridge::State,
    pub prg_banks: [u8; 3],
    pub chr_banks: [u8; 8],
    pub nt_banks: [u8; 4],
    pub irq_counter: u16,
    pub irq_enabled: bool,
    pub irq_pending: bool,
    pub prg_ram_protect: u8,
    pub sound_reg_addr: u8,
    /// 2026-12-18 (design §4): appended LAST. TRUE semantics, corrected
    /// during adjudication: the savestate payload is untagged bincode
    /// (serialize/mod.rs — "bincode is positional") and
    /// `mapper19::State` sits MID-STREAM in `nes::State` (ram, mapper,
    /// cpu, ppu, apu, input, cycles), so a pre-2026-12-18 mapper-19 blob
    /// would NOT hit this `default` — bincode never signals a missing
    /// field; the append shifts every later field of that blob's decode
    /// (likely a loud decode error at the following field). `default`
    /// serves only the in-memory/default-construction path and
    /// self-describing codecs. The incompatibility is accepted and
    /// documented because a repo sweep (2026-12-18) found NO banked
    /// mapper-19 savestates: configs/ declares the N163-named ROMs
    /// (Mappy-Land, Pac-Man) as sweep auto-stubs with mapper 0/4 and no
    /// start_state_path, docs/receipts/swarm/rom_compat_audit.json
    /// records Rolling Thunder as mapper 64, and no *.state.bin blobs
    /// exist in the tree. Same correction applied to the mapper85
    /// `cycle_phase` precedent comment.
    #[serde(default)]
    pub audio: N163Audio,
}

impl Mapper19 {
    pub fn new(cartridge: Cartridge) -> Self {
        let mut m = Mapper19 {
            cartridge,
            prg_banks: [0; 3],
            chr_banks: [0; 8],
            nt_banks: [0; 4],
            irq_counter: 0,
            irq_enabled: false,
            irq_pending: false,
            prg_ram_protect: 0,
            sound_reg_addr: 0,
            audio: N163Audio::new(),
            prg_asm_window: vec![0u8; 32 * 1024],
        };
        m.rebuild_asm_window();
        m
    }

    fn prg_count(&self) -> usize {
        (self.cartridge.prg_rom.len() / PRG_BANK).max(1)
    }

    fn chr_count(&self) -> usize {
        (self.cartridge.chr.len() / CHR_BANK).max(1)
    }

    fn rebuild_asm_window(&mut self) {
        let last = self.prg_count() - 1;
        let slots = [
            (self.prg_banks[0] & 0x3F) as usize % self.prg_count(),
            (self.prg_banks[1] & 0x3F) as usize % self.prg_count(),
            (self.prg_banks[2] & 0x3F) as usize % self.prg_count(),
            last,
        ];
        let prg = &self.cartridge.prg_rom;
        for (i, &bank) in slots.iter().enumerate() {
            let src = bank * PRG_BANK;
            let dst = i * PRG_BANK;
            if src + PRG_BANK <= prg.len() {
                self.prg_asm_window[dst..dst + PRG_BANK]
                    .copy_from_slice(&prg[src..src + PRG_BANK]);
            }
        }
    }
}

impl Mapper for Mapper19 {
    fn prg_peek_byte(&self, address: u16) -> u8 {
        match address {
            // 2026-12-18 (design §2.1): data-port readback. CPU-
            // observable change vs the old constant-0 stub — gated on
            // the live-session trace check (§5.5 / risk #2), see the
            // header migration note.
            0x4800..=0x4FFF => self.audio.read_data(),
            0x5000..=0x57FF => (self.irq_counter & 0xFF) as u8,
            0x5800..=0x5FFF => (((self.irq_counter >> 8) & 0x7F) as u8)
                | if self.irq_enabled { 0x80 } else { 0 },
            0x6000..=0x7FFF => {
                let i = (address - 0x6000) as usize;
                self.cartridge.prg_ram.get(i).copied().unwrap_or(0)
            }
            0x8000..=0xFFFF => {
                let slot = ((address - 0x8000) / 0x2000) as usize;
                let bank = if slot == 3 {
                    self.prg_count() - 1
                } else {
                    (self.prg_banks[slot] & 0x3F) as usize % self.prg_count()
                };
                self.cartridge.prg_rom[bank * PRG_BANK | (address as usize & 0x1FFF)]
            }
            _ => 0,
        }
    }

    fn prg_write_byte(&mut self, address: u16, value: u8) {
        match address {
            // 2026-12-18 (design §2.1): data-port write into the N163
            // RAM at the $F800-latched address; auto-increments when
            // the latch's bit 7 flag is set.
            0x4800..=0x4FFF => self.audio.write_data(value),
            0x5000..=0x57FF => {
                self.irq_counter = (self.irq_counter & 0xFF00) | value as u16;
                self.irq_pending = false;
            }
            0x5800..=0x5FFF => {
                self.irq_counter = (self.irq_counter & 0x00FF) | (((value as u16) & 0x7F) << 8);
                self.irq_enabled = value & 0x80 != 0;
                self.irq_pending = false;
            }
            0x6000..=0x7FFF => {
                if self.prg_ram_protect & 0x01 == 0 {
                    let i = (address - 0x6000) as usize;
                    if i < self.cartridge.prg_ram.len() {
                        self.cartridge.prg_ram[i] = value;
                    }
                }
            }
            0x8000..=0xBFFF => {
                // Eight CHR bank registers, one per 2 KiB CPU window; reg 7
                // lives at $B800-$BFFF and drives PPU pattern slot 7.
                let slot = ((address - 0x8000) / 0x0800) as usize;
                if slot < 8 {
                    self.chr_banks[slot] = value;
                }
            }
            0xC000..=0xC7FF => self.nt_banks[0] = value,
            0xC800..=0xCFFF => self.nt_banks[1] = value,
            0xD000..=0xD7FF => self.nt_banks[2] = value,
            0xD800..=0xDFFF => self.nt_banks[3] = value,
            0xE000..=0xE7FF => {
                self.prg_banks[0] = value & 0x3F;
                self.rebuild_asm_window();
            }
            0xE800..=0xEFFF => {
                self.prg_banks[1] = value & 0x3F;
                self.rebuild_asm_window();
            }
            0xF000..=0xF7FF => {
                self.prg_banks[2] = value & 0x3F;
                self.rebuild_asm_window();
            }
            0xF800..=0xFFFF => {
                self.sound_reg_addr = value & 0x7F;
                self.prg_ram_protect = value >> 6;
                // 2026-12-18 (design §2.1): the full byte also latches
                // into the chip — bit 7 is the data-port auto-increment
                // flag, bits 0-6 the RAM address. The chip's latch is
                // what $4800 reads/writes go through.
                self.audio.write_address_latch(value);
            }
            _ => {}
        }
    }

    fn chr_read_byte(&mut self, address: u16) -> u8 {
        let slot = ((address >> 10) & 0x07) as usize;
        let bank = self.chr_banks[slot] as usize % self.chr_count();
        self.cartridge.chr[bank * CHR_BANK | (address as usize & 0x3FF)]
    }

    fn chr_write_byte(&mut self, address: u16, value: u8) {
        let slot = ((address >> 10) & 0x07) as usize;
        let bank = self.chr_banks[slot] as usize % self.chr_count();
        let off = bank * CHR_BANK | (address as usize & 0x3FF);
        if off < self.cartridge.chr.len() {
            self.cartridge.chr[off] = value;
        }
    }

    fn mirroring(&self) -> Mirroring {
        self.cartridge.mirroring
    }

    fn reset(&mut self) {
        self.prg_banks = [0; 3];
        self.chr_banks = [0; 8];
        self.nt_banks = [0; 4];
        self.irq_counter = 0;
        self.irq_enabled = false;
        self.irq_pending = false;
        self.prg_ram_protect = 0;
        self.sound_reg_addr = 0;
        // 2026-12-18 (design §2.1): the chip's RAM/latch are left as-is
        // — a console reset does not clear cartridge RAM, and the next
        // $F800 write re-syncs both latches. Zeroed-RAM power-on
        // silence is covered by N163Audio::default for fresh
        // construction and legacy savestate restore.
        self.cartridge.mirroring = self.cartridge.default_mirroring;
        self.rebuild_asm_window();
    }

    fn on_scanline_tick(&mut self) {
        if !self.irq_enabled {
            return;
        }
        // N163 IRQ counter increments every CPU cycle; the IRQ asserts
        // when the 15-bit counter wraps past 0x7FFF. Scanline
        // approximation: +113 per scanline.
        //
        // 2026-12-17 audit (M6): the previous code clamped the counter
        // at 0x7FFF when it fired. Hardware WRAPS the 15-bit counter and
        // keeps counting — acking via a low-byte write ($5000-$57FF)
        // leaves the high byte intact, so under hardware the IRQ
        // re-fires a full counter period later, while the clamp parked
        // the counter at 0x7FFF and changed that follow-up behavior.
        // Wrap and continue (new & 0x7FFF).
        let new = self.irq_counter.wrapping_add(113);
        if new > 0x7FFF {
            self.irq_pending = true;
        }
        self.irq_counter = new & 0x7FFF;
    }

    fn irq_pending(&self) -> bool {
        self.irq_pending
    }

    // 2026-12-18 (design §3): one N163 channel serviced per CPU cycle
    // (round-robin); fires from Apu::tick, already gated on
    // `sample_output_enabled` so muted workers skip it. Same documented
    // stale-state caveat as MMC5: while muted the chip's phases freeze,
    // so $4800 readback of r5-r7 lags — training workloads don't poll.
    fn tick_audio(&mut self) {
        self.audio.tick_cpu_cycle();
    }

    fn audio_mix(&self) -> f32 {
        self.audio.mix()
    }

    fn prg_asm_ptr(&self) -> Option<*const u8> {
        Some(self.prg_asm_window.as_ptr())
    }

    fn asm_bulk_cycles(&self) -> i64 {
        2
    }

    fn get_state(&self) -> mapper::State {
        mapper::State::State19(State {
            cartridge: self.cartridge.get_state(),
            prg_banks: self.prg_banks,
            chr_banks: self.chr_banks,
            nt_banks: self.nt_banks,
            irq_counter: self.irq_counter,
            irq_enabled: self.irq_enabled,
            irq_pending: self.irq_pending,
            prg_ram_protect: self.prg_ram_protect,
            sound_reg_addr: self.sound_reg_addr,
            audio: self.audio.clone(),
        })
    }

    fn apply_state(&mut self, state: &mapper::State) {
        match state {
            mapper::State::State19(s) => {
                self.cartridge.apply_state(&s.cartridge);
                self.prg_banks = s.prg_banks;
                self.chr_banks = s.chr_banks;
                self.nt_banks = s.nt_banks;
                self.irq_counter = s.irq_counter;
                self.irq_enabled = s.irq_enabled;
                self.irq_pending = s.irq_pending;
                self.prg_ram_protect = s.prg_ram_protect;
                self.sound_reg_addr = s.sound_reg_addr;
                // 2026-12-18 (design §4): the audio field carries its
                // own 128-byte RAM inside the state, so the restore is a
                // straight assignment. `rebuild_asm_window()` below is
                // unrelated to the audio field: the ASM window is derived
                // state (not in `State` at all) and is re-derived from
                // the restored bank registers.
                self.audio = s.audio.clone();
                self.rebuild_asm_window();
            }
            _ => panic!("Invalid mapper state variant for N163"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cart(prg_16k_banks: u8, chr_8k_banks: u8) -> Cartridge {
        Cartridge {
            mapper: 19,
            sub_mapper: 0,
            mirroring: Mirroring::Horizontal,
            default_mirroring: Mirroring::Horizontal,
            prg_rom_num_banks: prg_16k_banks,
            prg_rom: vec![0u8; prg_16k_banks as usize * 16 * 1024],
            chr_num_banks: chr_8k_banks,
            chr: vec![0u8; chr_8k_banks as usize * 8 * 1024],
            chr_is_ram: chr_8k_banks == 0,
            prg_ram: vec![0u8; 8 * 1024],
            is_battery_backed: false,
            is_nes20: false,
            md5: String::new(),
        }
    }

    // Stamp the first byte of every 8 KB PRG bank with its index so a read
    // through a mapped window reveals which bank is currently selected.
    fn stamp_prg(cart: &mut Cartridge) {
        let banks = cart.prg_rom.len() / PRG_BANK;
        for i in 0..banks {
            cart.prg_rom[i * PRG_BANK] = i as u8;
        }
    }

    // Stamp the first byte of every 1 KB CHR bank with its index.
    fn stamp_chr(cart: &mut Cartridge) {
        let banks = cart.chr.len() / CHR_BANK;
        for i in 0..banks {
            cart.chr[i * CHR_BANK] = i as u8;
        }
    }

    fn build() -> Mapper19 {
        let mut cart = test_cart(4, 2); // 8 PRG 8K-banks, 16 CHR 1K-banks
        stamp_prg(&mut cart);
        stamp_chr(&mut cart);
        Mapper19::new(cart)
    }

    // The $8000 window follows the register at $E000-$E7FF.
    #[test]
    fn prg_bank0_switches_at_8000() {
        let mut m = build();
        m.prg_write_byte(0xE000, 3);
        assert_eq!(m.prg_read_byte(0x8000), 3);
    }

    // The $A000 window follows the register at $E800-$EFFF.
    #[test]
    fn prg_bank1_switches_at_a000() {
        let mut m = build();
        m.prg_write_byte(0xE800, 5);
        assert_eq!(m.prg_read_byte(0xA000), 5);
    }

    // The $C000 window follows the register at $F000-$F7FF.
    #[test]
    fn prg_bank2_switches_at_c000() {
        let mut m = build();
        m.prg_write_byte(0xF000, 6);
        assert_eq!(m.prg_read_byte(0xC000), 6);
    }

    // The $E000 window is hard-wired to the last PRG bank.
    #[test]
    fn prg_last_bank_fixed_at_e000() {
        let mut m = build();
        assert_eq!(m.prg_read_byte(0xE000), 7); // last of 8 banks
        m.prg_write_byte(0xF000, 1); // touching another window must not move it
        assert_eq!(m.prg_read_byte(0xE000), 7);
    }

    // A bank index beyond the ROM wraps (mod bank count) instead of OOB.
    #[test]
    fn prg_bank_index_wraps() {
        let mut m = build();
        m.prg_write_byte(0xE000, 10); // 10 & 0x3F = 10, 10 % 8 == 2
        assert_eq!(m.prg_read_byte(0x8000), 2);
    }

    // Each 1 KB CHR window follows its per-slot register at $8000 + slot*0x800.
    #[test]
    fn chr_bank_switches_per_slot() {
        let mut m = build();
        m.prg_write_byte(0x8000, 5); // slot 0 -> bank 5
        assert_eq!(m.chr_read_byte(0x0000), 5);
        m.prg_write_byte(0x8800, 9); // slot 1 -> bank 9
        assert_eq!(m.chr_read_byte(0x0400), 9);
        m.prg_write_byte(0xB000, 2); // slot 6 -> bank 2
        assert_eq!(m.chr_read_byte(0x1800), 2);
    }

    // A CHR bank index beyond the ROM wraps (mod bank count).
    #[test]
    fn chr_bank_index_wraps() {
        let mut m = build();
        m.prg_write_byte(0x8000, 20); // 20 % 16 == 4
        assert_eq!(m.chr_read_byte(0x0000), 4);
    }

    // The IRQ line stays low while the enable bit is clear.
    #[test]
    fn irq_disabled_never_fires() {
        let mut m = build();
        for _ in 0..1000 {
            m.on_scanline_tick();
        }
        assert!(!m.irq_pending());
    }

    // The counter climbs to 0x7FFF, asserts the IRQ, and a port write acks it.
    #[test]
    fn irq_fires_then_acks() {
        let mut m = build();
        m.prg_write_byte(0x5000, 0xCD); // counter low
        m.prg_write_byte(0x5800, 0xFF); // counter high 0x7F + enable
        assert!(!m.irq_pending());
        m.on_scanline_tick(); // 0x7FCD + 113 crosses 0x7FFF
        assert!(m.irq_pending());
        m.prg_write_byte(0x5000, 0x00); // ack via a counter write
        assert!(!m.irq_pending());
    }

    // The IRQ counter/enable ports read back what was written.
    #[test]
    fn irq_ports_read_back() {
        let mut m = build();
        m.prg_write_byte(0x5000, 0xCD);
        m.prg_write_byte(0x5800, 0xFF);
        assert_eq!(m.prg_read_byte(0x5000), 0xCD);
        assert_eq!(m.prg_read_byte(0x5800), 0xFF); // 0x7F | enable(0x80)
    }

    // PRG RAM at $6000 is writable until $F800 sets the protect bit.
    #[test]
    fn prg_ram_write_protect() {
        let mut m = build();
        m.prg_write_byte(0x6000, 0x42);
        assert_eq!(m.prg_read_byte(0x6000), 0x42);
        m.prg_write_byte(0xF800, 0x40); // prg_ram_protect = 0x40 >> 6 == 1
        m.prg_write_byte(0x6000, 0x99); // blocked
        assert_eq!(m.prg_read_byte(0x6000), 0x42);
    }

    // Snapshot/restore returns bank and IRQ state to the captured values.
    // 2026-12-18 (design §4/§5.3): extended to cover the appended N163
    // audio field — RAM contents, phase and round-robin pointer all
    // survive the round trip.
    #[test]
    fn state_round_trip() {
        let mut m = build();
        m.prg_write_byte(0xE000, 3); // prg slot 0 -> bank 3
        m.prg_write_byte(0x8000, 7); // chr slot 0 -> bank 7
        m.prg_write_byte(0x5000, 0x11);
        m.prg_write_byte(0x5800, 0x82); // enable + high bits
        // Program the N163 through the real port path: latch $F800 with
        // auto-increment, stream channel 0's registers, one 1-channel
        // count byte, then let the phase advance over some CPU cycles.
        m.prg_write_byte(0xF800, 0x80); // latch 0x00 + auto-increment
        for v in [0x00u8, 0x40, 0xC0, 0x40, 0x0F] {
            m.prg_write_byte(0x4800, v);
        }
        m.prg_write_byte(0xF800, 0x7F); // latch 0x7F, no increment
        m.prg_write_byte(0x4800, 0x10); // count field 1 at byte 0x7F
        for _ in 0..11 {
            m.tick_audio(); // advances phase + service pointer
        }
        let snap = m.get_state();
        let mix_at_snap = m.audio_mix();

        m.prg_write_byte(0xE000, 1);
        m.prg_write_byte(0x8000, 0);
        m.prg_write_byte(0x5000, 0x00);
        m.prg_write_byte(0x5800, 0x00);
        // Mutate the chip after the snapshot: reprogram registers and
        // advance the phase/pointer further.
        m.prg_write_byte(0xF800, 0x80);
        for v in [0xFFu8, 0xFF, 0xFF, 0x7F, 0x00] {
            m.prg_write_byte(0x4800, v);
        }
        for _ in 0..9 {
            m.tick_audio();
        }

        m.apply_state(&snap);
        assert_eq!(m.prg_read_byte(0x8000), 3);
        assert_eq!(m.chr_read_byte(0x0000), 7);
        assert_eq!(m.prg_read_byte(0x5000), 0x11);
        assert_eq!(m.prg_read_byte(0x5800), 0x82);
        // Audio state restored: identical mix from identical chip RAM,
        // and the data port reads back the snapshotted latch contents.
        assert_eq!(m.audio_mix(), mix_at_snap);
        m.prg_write_byte(0xF800, 0x00); // latch 0x00 (freq lo byte)
        assert_eq!(m.prg_read_byte(0x4800), 0x00);
        m.prg_write_byte(0xF800, 0x04); // latch 0x04 (volume byte)
        assert_eq!(m.prg_read_byte(0x4800), 0x0F);
    }

    // Full-envelope bincode roundtrip through the real savestate
    // machinery (2026-12-18, design §4). Deliberately NOT a serde_json
    // test: the savestate payload is untagged bincode (serialize/mod.rs)
    // and `nes::State` is field-order-positional, so a self-describing
    // codec would silently paper over the exact hazard this field
    // carries (see the `State::audio` doc comment for legacy-blob
    // semantics). A full `Nes` IS constructible from a unit test
    // (`Nes::new` takes the raw Cartridge and `system_bus().write_byte`
    // reaches the mapper registers), so this drives the chip through
    // the CPU bus, encodes the v6 envelope, and decodes it back via
    // `serialize::decode_state`.
    #[test]
    fn audio_field_survives_full_envelope_bincode_roundtrip() {
        use crate::nes::Nes;
        use crate::serialize::{decode_state, encode_state_with};

        let mut nes = Nes::new(test_cart(4, 2));
        {
            let mut bus = nes.system_bus();
            // Program the chip through the real CPU bus: latch $F800
            // with auto-increment, stream channel-0 registers, one wave
            // byte, then the 1-channel count byte at 0x7F.
            bus.write_byte(0xF800, 0x80); // latch 0x00 + auto-increment
            for v in [0x00u8, 0x00, 0xC0, 0x40, 0x0F] {
                bus.write_byte(0x4800, v); // freq 0, L=3, wave 0x40, vol 15
            }
            bus.write_byte(0xF800, 0x40); // latch 0x40, no increment
            bus.write_byte(0x4800, 0xAB); // wave byte (low nibble 0x0B)
            bus.write_byte(0xF800, 0x7F); // latch 0x7F
            bus.write_byte(0x4800, 0x10); // count field 1 at byte 0x7F
        }

        let before = nes.get_state();
        let blob = encode_state_with(&nes, true).expect("v6 envelope encode");
        let (after, _oam, _odo, _filter) =
            decode_state(&blob).expect("v6 envelope decode");

        let (src_audio, dst_audio) = match (&before.mapper, &after.mapper) {
            (mapper::State::State19(a), mapper::State::State19(b)) => (&a.audio, &b.audio),
            _ => panic!("fixture must carry mapper-19 state"),
        };
        assert_eq!(src_audio.active_channel_count(), 1);
        // Chip content survived the positional payload: phase 0 with
        // L=3 → pos 0 → low nibble of wave byte 0xAB (0x0B) times
        // volume 15 is non-silent, and the decoded mix is identical.
        assert!(src_audio.mix() > 0.0);
        assert_eq!(src_audio.mix(), dst_audio.mix());
    }

    // reset returns to power-on banking (bank 0 at $8000) with IRQ disabled.
    #[test]
    fn reset_clears_banks_and_irq() {
        let mut m = build();
        m.prg_write_byte(0xE000, 4);
        m.prg_write_byte(0x5800, 0x82);
        m.reset();
        assert_eq!(m.prg_read_byte(0x8000), 0);
        assert!(!m.irq_pending());
        assert_eq!(m.prg_read_byte(0x5800) & 0x80, 0); // enable bit cleared
    }

    // $B800-$BFFF is CHR bank register 7 (PPU pattern slot 7 at $1C00-$1FFF),
    // not a nametable register; slot 7 must be re-bankable and nametable 0 must
    // stay untouched. (Old shifted decode routed $B800 to nt_banks[0].)
    #[test]
    fn b800_writes_chr_reg7_not_nametable() {
        let mut m = build();
        m.prg_write_byte(0xB800, 0x0A);
        assert_eq!(m.chr_banks[7], 0x0A); // CHR bank register 7
        assert_eq!(m.chr_read_byte(0x1C00), 0x0A); // visible at PPU $1C00
        assert_eq!(m.nt_banks[0], 0); // nametable 0 left alone
    }

    // Nametable registers 0-3 are addressed at $C000/$C800/$D000/$D800.
    // (Old decode shifted these one slot low, so every reg landed wrong.)
    #[test]
    fn nametable_regs_map_c000_through_d800() {
        let mut m = build();
        m.prg_write_byte(0xC000, 0x10);
        m.prg_write_byte(0xC800, 0x11);
        m.prg_write_byte(0xD000, 0x12);
        m.prg_write_byte(0xD800, 0x13);
        assert_eq!(m.nt_banks, [0x10, 0x11, 0x12, 0x13]);
    }

    // $D800-$DFFF drives nametable register 3; the old decode left this range
    // unmatched, so the write was silently dropped.
    #[test]
    fn d800_sets_nametable_reg3_not_noop() {
        let mut m = build();
        m.prg_write_byte(0xD800, 0x2A);
        assert_eq!(m.nt_banks[3], 0x2A);
    }

    // PRG bank registers keep only bits 0-5; the sound-halt / CHR-RAM / pin
    // bits (6-7) must not leak into the selected 8 KB page.
    #[test]
    fn prg_reg_masks_to_six_bits() {
        let mut m = build();
        m.prg_write_byte(0xE000, 0xC7); // bits 6,7 set on top of page 7
        assert_eq!(m.prg_banks[0], 0x07); // high bits stripped at the register
        // ...and it selects the same page as writing bits 0-5 alone.
        assert_eq!(m.prg_read_byte(0x8000), 7);
    }
}
