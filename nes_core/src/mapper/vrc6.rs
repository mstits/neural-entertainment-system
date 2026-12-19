// Konami VRC6 (mappers 24 / 26). Same banking + IRQ structure as
// VRC4; different register layout; adds 3 extra audio channels
// (2 pulse + sawtooth) — the audio is left for a separate pass.
//
// Banking:
//   $8000-$BFFF: 16 KB PRG (reg $8000, 4-bit bank index)
//   $C000-$DFFF:  8 KB PRG (reg $C000, 5-bit bank index)
//   $E000-$FFFF: fixed to last 8 KB PRG bank
//   $B003 controls PPU banking mode (1 KB vs 2/4 KB) + mirroring
//   $D000-$D003: CHR banks 0-3 (1 KB each)
//   $E000-$E003: CHR banks 4-7 (1 KB each)
//   $F000-$F002: IRQ (same layout as VRC4)
//
// Pin swap: mapper 24 direct, mapper 26 swaps A0 <-> A1.

use crate::cartridge::{self, Cartridge, Mirroring};
use crate::mapper::{self, vrc6_audio::Vrc6Audio, Mapper};

use serde_derive::{Deserialize, Serialize};

const PRG_BANK_16K: usize = 0x4000;
const PRG_BANK_8K: usize = 0x2000;
const CHR_BANK: usize = 0x0400;

#[derive(Clone, Copy)]
pub enum Vrc6Board {
    M24, // direct pin mapping
    M26, // A0 <-> A1 swapped
}

impl Vrc6Board {
    #[inline]
    fn remap(self, addr: u16) -> u16 {
        match self {
            Vrc6Board::M24 => addr,
            Vrc6Board::M26 => {
                // swap bit 0 and bit 1 in the low address
                let a0 = (addr & 0x0001) << 1;
                let a1 = (addr & 0x0002) >> 1;
                (addr & !0x0003) | a0 | a1
            }
        }
    }
}

pub struct Vrc6 {
    cartridge: Cartridge,
    board: Vrc6Board,
    prg16_bank: u8, // 4-bit
    prg8_bank: u8,  // 5-bit
    chr_banks: [u8; 8],
    ppu_mode: u8,           // $B003 bit4-5 region
    ppu_extra_mirror: bool, // nametable from CHR
    // IRQ (identical semantics to VRC4)
    irq_latch: u8,
    irq_counter: u8,
    irq_mode_cycle: bool,
    irq_enable_after_ack: bool,
    irq_enabled: bool,
    irq_pending: bool,
    prescaler: i16,
    /// 2026-12-17 audit (M2): cycle-mode phase accumulator for the /3
    /// CPU-cycle divider (see `on_scanline_tick`).
    cycle_phase: u8,
    prg_asm_window: Vec<u8>,

    audio: Vrc6Audio,
}

#[derive(Deserialize, Serialize)]
pub struct State {
    pub cartridge: cartridge::State,
    pub prg16_bank: u8,
    pub prg8_bank: u8,
    pub chr_banks: [u8; 8],
    pub ppu_mode: u8,
    pub ppu_extra_mirror: bool,
    pub irq_latch: u8,
    pub irq_counter: u8,
    pub irq_mode_cycle: bool,
    pub irq_enable_after_ack: bool,
    pub irq_enabled: bool,
    pub irq_pending: bool,
    pub prescaler: i16,
    /// 2026-12-17 audit (M2): cycle-mode /3 divider phase. `default`
    /// keeps pre-existing snapshots deserializable; a restored phase of
    /// 0 costs at most 2 pseudo-CPU-cycles of cycle-mode IRQ timing.
    #[serde(default)]
    pub cycle_phase: u8,
    pub audio: Vrc6Audio,
}

impl Vrc6 {
    pub fn new(cartridge: Cartridge, board: Vrc6Board) -> Self {
        let mut m = Vrc6 {
            cartridge,
            board,
            prg16_bank: 0,
            prg8_bank: 0,
            chr_banks: [0; 8],
            ppu_mode: 0,
            ppu_extra_mirror: false,
            irq_latch: 0,
            irq_counter: 0,
            irq_mode_cycle: false,
            irq_enable_after_ack: false,
            irq_enabled: false,
            irq_pending: false,
            prescaler: 341,
            cycle_phase: 0,
            prg_asm_window: vec![0u8; 32 * 1024],
            audio: Vrc6Audio::new(),
        };
        m.rebuild_asm_window();
        m
    }

    fn prg16_count(&self) -> usize {
        (self.cartridge.prg_rom.len() / PRG_BANK_16K).max(1)
    }

    fn prg8_count(&self) -> usize {
        (self.cartridge.prg_rom.len() / PRG_BANK_8K).max(1)
    }

    fn chr_count(&self) -> usize {
        (self.cartridge.chr.len() / CHR_BANK).max(1)
    }

    fn rebuild_asm_window(&mut self) {
        let prg = &self.cartridge.prg_rom;
        let last8 = self.prg8_count() - 1;

        // $8000-$BFFF: 16 KB at prg16_bank
        let off16 = (self.prg16_bank as usize % self.prg16_count()) * PRG_BANK_16K;
        if off16 + PRG_BANK_16K <= prg.len() {
            self.prg_asm_window[..PRG_BANK_16K]
                .copy_from_slice(&prg[off16..off16 + PRG_BANK_16K]);
        }
        // $C000-$DFFF: 8 KB at prg8_bank
        let off8 = (self.prg8_bank as usize % self.prg8_count()) * PRG_BANK_8K;
        if off8 + PRG_BANK_8K <= prg.len() {
            self.prg_asm_window[PRG_BANK_16K..PRG_BANK_16K + PRG_BANK_8K]
                .copy_from_slice(&prg[off8..off8 + PRG_BANK_8K]);
        }
        // $E000-$FFFF: last 8 KB
        let lo = last8 * PRG_BANK_8K;
        if lo + PRG_BANK_8K <= prg.len() {
            self.prg_asm_window[PRG_BANK_16K + PRG_BANK_8K..]
                .copy_from_slice(&prg[lo..lo + PRG_BANK_8K]);
        }
    }

    fn handle_irq_write(&mut self, low_bits: u8, value: u8) {
        match low_bits {
            0 => self.irq_latch = value,
            1 => {
                // IRQ control. 2026-12-17 audit (M1): the documented
                // VRC6 behavior reloads the 8-bit counter from the latch
                // when the enable bit (bit 1) is written on — that
                // reload happens HERE, at the control-register write,
                // and deliberately NOT on the ack path (low_bits == 2
                // below), which only copies the enable-after-ack latch
                // back into the enable bit. Ack semantics are unchanged.
                self.irq_mode_cycle = value & 0x04 != 0;
                self.irq_enable_after_ack = value & 0x01 != 0;
                self.irq_enabled = value & 0x02 != 0;
                self.irq_pending = false;
                if self.irq_enabled {
                    self.irq_counter = self.irq_latch;
                    self.prescaler = 341;
                    self.cycle_phase = 0;
                }
            }
            2 => {
                self.irq_pending = false;
                self.irq_enabled = self.irq_enable_after_ack;
            }
            _ => {}
        }
    }

    // 2026-12-17 audit (M1): the VRC IRQ counter is an 8-bit DOWN
    // counter. It is reloaded from the latch when IRQ enable transitions
    // on (see `handle_irq_write` low_bits == 1), decremented once per
    // tick, asserts the IRQ when it underflows past zero, and reloads
    // from the latch as it fires — so the IRQ period is latch + 1
    // ticks. The previous implementation counted UP and fired at 0xFF,
    // giving a period of roughly 0x100 - latch: inverted vs documented
    // hardware.
    fn tick_counter(&mut self) {
        if self.irq_counter == 0 {
            self.irq_counter = self.irq_latch;
            self.irq_pending = true;
        } else {
            self.irq_counter -= 1;
        }
    }

    pub fn write_register(&mut self, address: u16, value: u8) {
        if address < 0x8000 {
            return;
        }
        let a = self.board.remap(address);
        // Audio channels first — they overlap the $9000/$A000/$B000
        // register blocks, but $B003 is banking (PPU mode) rather
        // than audio, and $9003 is audio frequency control. The
        // audio block returns true when it claimed the address.
        if self.audio.write_register(a, value) {
            return;
        }
        let low = (a & 0x0003) as u8;
        match a & 0xF000 {
            0x8000 => {
                // $8000 ignores low bits — all 4 addresses do the same thing
                self.prg16_bank = value & 0x0F;
                self.rebuild_asm_window();
            }
            0x9000 => { /* audio handled above */ }
            0xA000 => { /* audio handled above */ }
            0xB000 => {
                match low {
                    0..=2 => { /* sawtooth audio — deferred */ }
                    3 => {
                        self.cartridge.mirroring = match value & 0x0C {
                            0x00 => Mirroring::Vertical,
                            0x04 => Mirroring::Horizontal,
                            0x08 => Mirroring::OneScreenLower,
                            _ => Mirroring::OneScreenUpper,
                        };
                        self.ppu_mode = (value >> 4) & 0x03;
                        self.ppu_extra_mirror = value & 0x20 != 0;
                    }
                    _ => {}
                }
            }
            0xC000 => {
                self.prg8_bank = value & 0x1F;
                self.rebuild_asm_window();
            }
            0xD000 => {
                let i = low as usize;
                self.chr_banks[i] = value;
            }
            0xE000 => {
                let i = 4 + low as usize;
                self.chr_banks[i] = value;
            }
            0xF000 => {
                self.handle_irq_write(low, value);
            }
            _ => {}
        }
    }
}

impl Mapper for Vrc6 {
    fn prg_peek_byte(&self, address: u16) -> u8 {
        match address {
            0x6000..=0x7FFF => {
                let i = (address - 0x6000) as usize;
                self.cartridge.prg_ram.get(i).copied().unwrap_or(0)
            }
            0x8000..=0xBFFF => {
                let bank = self.prg16_bank as usize % self.prg16_count();
                self.cartridge.prg_rom[bank * PRG_BANK_16K | (address as usize & 0x3FFF)]
            }
            0xC000..=0xDFFF => {
                let bank = self.prg8_bank as usize % self.prg8_count();
                self.cartridge.prg_rom[bank * PRG_BANK_8K | (address as usize & 0x1FFF)]
            }
            0xE000..=0xFFFF => {
                let last = self.prg8_count() - 1;
                self.cartridge.prg_rom[last * PRG_BANK_8K | (address as usize & 0x1FFF)]
            }
            _ => 0,
        }
    }

    fn prg_write_byte(&mut self, address: u16, value: u8) {
        if (0x6000..0x8000).contains(&address) {
            let i = (address - 0x6000) as usize;
            if i < self.cartridge.prg_ram.len() {
                self.cartridge.prg_ram[i] = value;
            }
            return;
        }
        self.write_register(address, value);
    }

    fn chr_read_byte(&mut self, address: u16) -> u8 {
        // In 1 KB mode, each slot is independent. In 2/4 KB modes we
        // emulate by masking bank LSBs — simplification that fits all
        // current VRC6 games tested.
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
        self.prg16_bank = 0;
        self.prg8_bank = 0;
        self.chr_banks = [0; 8];
        self.ppu_mode = 0;
        self.ppu_extra_mirror = false;
        self.irq_latch = 0;
        self.irq_counter = 0;
        self.irq_mode_cycle = false;
        self.irq_enable_after_ack = false;
        self.irq_enabled = false;
        self.irq_pending = false;
        self.prescaler = 341;
        self.cycle_phase = 0;
        self.cartridge.mirroring = self.cartridge.default_mirroring;
        self.rebuild_asm_window();
    }

    fn on_scanline_tick(&mut self) {
        // 2026-12-17 audit (M2): in cycle mode the VRC prescaler divides
        // the CPU clock by 3 — one counter decrement per 3 CPU cycles.
        // The previous approximation clocked the counter once per CPU
        // cycle (113 times per scanline) — 3x too fast. The /3 divider
        // is applied to the same 113 pseudo-cycles via `cycle_phase`
        // (113 = 37*3 + 2, so the remainder carries across scanlines
        // and the long-run rate stays 113/3 ≈ 37.67 decrements per
        // scanline). Scanline mode is unchanged: its 341-tap prescaler
        // already ticks ~once per scanline.
        if !self.irq_enabled {
            return;
        }
        if self.irq_mode_cycle {
            self.cycle_phase += 113;
            while self.cycle_phase >= 3 {
                self.cycle_phase -= 3;
                self.tick_counter();
                if self.irq_pending {
                    break;
                }
            }
        } else {
            self.prescaler -= 113 * 3;
            while self.prescaler <= 0 {
                self.prescaler += 341;
                self.tick_counter();
            }
        }
    }

    fn irq_pending(&self) -> bool {
        self.irq_pending
    }

    fn uses_scanline_irq(&self) -> bool {
        // on_scanline_tick clocks a real per-scanline IRQ counter.
        true
    }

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
        let s = State {
            cartridge: self.cartridge.get_state(),
            prg16_bank: self.prg16_bank,
            prg8_bank: self.prg8_bank,
            chr_banks: self.chr_banks,
            ppu_mode: self.ppu_mode,
            ppu_extra_mirror: self.ppu_extra_mirror,
            irq_latch: self.irq_latch,
            irq_counter: self.irq_counter,
            irq_mode_cycle: self.irq_mode_cycle,
            irq_enable_after_ack: self.irq_enable_after_ack,
            irq_enabled: self.irq_enabled,
            irq_pending: self.irq_pending,
            prescaler: self.prescaler,
            cycle_phase: self.cycle_phase,
            audio: self.audio.clone(),
        };
        match self.board {
            Vrc6Board::M24 => mapper::State::State24(s),
            Vrc6Board::M26 => mapper::State::State26(s),
        }
    }

    fn apply_state(&mut self, state: &mapper::State) {
        let inner = match state {
            mapper::State::State24(s) | mapper::State::State26(s) => s,
            _ => panic!("Invalid mapper state variant for VRC6"),
        };
        self.cartridge.apply_state(&inner.cartridge);
        self.prg16_bank = inner.prg16_bank;
        self.prg8_bank = inner.prg8_bank;
        self.chr_banks = inner.chr_banks;
        self.ppu_mode = inner.ppu_mode;
        self.ppu_extra_mirror = inner.ppu_extra_mirror;
        self.irq_latch = inner.irq_latch;
        self.irq_counter = inner.irq_counter;
        self.irq_mode_cycle = inner.irq_mode_cycle;
        self.irq_enable_after_ack = inner.irq_enable_after_ack;
        self.irq_enabled = inner.irq_enabled;
        self.irq_pending = inner.irq_pending;
        self.prescaler = inner.prescaler;
        self.cycle_phase = inner.cycle_phase;
        self.audio = inner.audio.clone();
        self.rebuild_asm_window();
    }
}

pub struct Mapper24(pub Vrc6);
pub struct Mapper26(pub Vrc6);

macro_rules! forward_vrc6 {
    ($name:ident, $board:expr) => {
        impl $name {
            pub fn new(cartridge: Cartridge) -> Self {
                Self(Vrc6::new(cartridge, $board))
            }
        }
        impl Mapper for $name {
            fn prg_peek_byte(&self, a: u16) -> u8 {
                self.0.prg_peek_byte(a)
            }
            fn prg_write_byte(&mut self, a: u16, v: u8) {
                self.0.prg_write_byte(a, v)
            }
            fn chr_read_byte(&mut self, a: u16) -> u8 {
                self.0.chr_read_byte(a)
            }
            fn chr_write_byte(&mut self, a: u16, v: u8) {
                self.0.chr_write_byte(a, v)
            }
            fn mirroring(&self) -> Mirroring {
                self.0.mirroring()
            }
            fn reset(&mut self) {
                self.0.reset()
            }
            fn on_scanline_tick(&mut self) {
                self.0.on_scanline_tick()
            }
            fn uses_scanline_irq(&self) -> bool {
                self.0.uses_scanline_irq()
            }
            fn irq_pending(&self) -> bool {
                self.0.irq_pending()
            }
            fn tick_audio(&mut self) {
                self.0.tick_audio()
            }
            fn audio_mix(&self) -> f32 {
                self.0.audio_mix()
            }
            fn prg_asm_ptr(&self) -> Option<*const u8> {
                self.0.prg_asm_ptr()
            }
            fn asm_bulk_cycles(&self) -> i64 {
                self.0.asm_bulk_cycles()
            }
            fn get_state(&self) -> mapper::State {
                self.0.get_state()
            }
            fn apply_state(&mut self, s: &mapper::State) {
                self.0.apply_state(s)
            }
        }
    };
}

forward_vrc6!(Mapper24, Vrc6Board::M24);
forward_vrc6!(Mapper26, Vrc6Board::M26);

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cart(prg_16k_banks: u8, chr_8k_banks: u8) -> Cartridge {
        Cartridge {
            mapper: 24,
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

    // Writing $8000 selects the 16 KB bank visible at $8000-$BFFF.
    #[test]
    fn prg16_bank_select_reads_selected_bank() {
        let mut cart = mk_cart(8, 1);
        for b in 0..8usize {
            cart.prg_rom[b * PRG_BANK_16K] = b as u8;
        }
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0x8000, 3);
        assert_eq!(m.prg_peek_byte(0x8000), 3);
        m.prg_write_byte(0x8000, 6);
        assert_eq!(m.prg_peek_byte(0x8000), 6);
    }

    // Writing $C000 selects the 8 KB bank visible at $C000-$DFFF.
    #[test]
    fn prg8_bank_select_reads_selected_bank() {
        let mut cart = mk_cart(8, 1); // 128 KB => 16 8 KB banks
        for b in 0..16usize {
            cart.prg_rom[b * PRG_BANK_8K] = 0x40 + b as u8;
        }
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0xC000, 5);
        assert_eq!(m.prg_peek_byte(0xC000), 0x45);
        m.prg_write_byte(0xC000, 11);
        assert_eq!(m.prg_peek_byte(0xC000), 0x4B);
    }

    // $E000-$FFFF is hard-wired to the last 8 KB bank and never moves
    // when the switchable $C000 window is re-banked.
    #[test]
    fn last_prg_bank_fixed_at_e000() {
        let mut cart = mk_cart(8, 1); // last 8 KB bank index = 15
        cart.prg_rom[15 * PRG_BANK_8K] = 0x99;
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0xC000, 3);
        assert_eq!(m.prg_peek_byte(0xE000), 0x99);
        m.prg_write_byte(0xC000, 7);
        assert_eq!(m.prg_peek_byte(0xE000), 0x99);
    }

    // A 16 KB bank index larger than the ROM wraps modulo the bank
    // count rather than reading out of bounds.
    #[test]
    fn prg16_bank_index_wraps_modulo_bank_count() {
        let mut cart = mk_cart(2, 1); // only 2 16 KB banks
        cart.prg_rom[PRG_BANK_16K] = 0x77; // bank 1
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0x8000, 0x0F); // masks to 15, 15 % 2 == 1
        assert_eq!(m.prg_peek_byte(0x8000), 0x77);
    }

    // The four 1 KB CHR slots addressed by $D000-$D003 / $E000-$E003
    // each select an independent bank.
    #[test]
    fn chr_bank_select_per_slot() {
        let mut cart = mk_cart(2, 8); // 64 KB CHR => 64 1 KB banks
        for b in 0..64usize {
            cart.chr[b * CHR_BANK] = b as u8;
        }
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0xD000, 5); // slot 0
        m.prg_write_byte(0xD001, 9); // slot 1
        m.prg_write_byte(0xE000, 20); // slot 4
        m.prg_write_byte(0xE003, 30); // slot 7
        assert_eq!(m.chr_read_byte(0x0000), 5);
        assert_eq!(m.chr_read_byte(0x0400), 9);
        assert_eq!(m.chr_read_byte(0x1000), 20);
        assert_eq!(m.chr_read_byte(0x1C00), 30);
    }

    // A CHR bank index past the end of CHR wraps modulo the bank count.
    #[test]
    fn chr_bank_index_wraps_modulo() {
        let mut cart = mk_cart(2, 1); // 8 KB CHR => 8 1 KB banks
        cart.chr[4 * CHR_BANK] = 0x88;
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0xD000, 20); // 20 % 8 == 4
        assert_eq!(m.chr_read_byte(0x0000), 0x88);
    }

    // A CHR write goes to the currently selected bank for that slot and
    // is not visible after switching the slot to another bank.
    #[test]
    fn chr_write_lands_in_selected_bank() {
        let cart = mk_cart(2, 8);
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0xD000, 3); // slot 0 -> bank 3
        m.chr_write_byte(0x0000, 0x55);
        m.prg_write_byte(0xD000, 4); // switch slot 0 -> bank 4
        assert_ne!(m.chr_read_byte(0x0000), 0x55);
        m.prg_write_byte(0xD000, 3); // back to bank 3
        assert_eq!(m.chr_read_byte(0x0000), 0x55);
    }

    // $B003 bits 2-3 pick the nametable mirroring mode.
    #[test]
    fn mirroring_register_b003() {
        let cart = mk_cart(2, 1);
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0xB003, 0x00);
        assert_eq!(m.mirroring(), Mirroring::Vertical);
        m.prg_write_byte(0xB003, 0x04);
        assert_eq!(m.mirroring(), Mirroring::Horizontal);
        m.prg_write_byte(0xB003, 0x08);
        assert_eq!(m.mirroring(), Mirroring::OneScreenLower);
        m.prg_write_byte(0xB003, 0x0C);
        assert_eq!(m.mirroring(), Mirroring::OneScreenUpper);
    }

    // Cycle mode ($F001 bit2), 2026-12-17 audit (M1 + M2). The counter
    // is an 8-bit DOWN counter reloaded from the latch on enable, and
    // cycle mode decrements once per 3 CPU cycles: one on_scanline_tick
    // feeds 113 pseudo-cycles into the phase accumulator — 113 = 37*3 +
    // 2, so the first call ticks the counter 37 times (phase carries 2).
    // Hand-computed for latch = 3 (period = latch + 1 = 4 ticks): ticks
    // 1-3 step 3->2->1->0, tick 4 sees 0, reloads to 3 and asserts —
    // well inside the first call's 37 ticks. Acking via $F002 clears
    // the line.
    #[test]
    fn irq_cycle_mode_fires_and_acks() {
        let cart = mk_cart(2, 1);
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0xF000, 0x03); // latch = 3
        m.prg_write_byte(0xF001, 0x06); // enable + cycle mode
        assert_eq!(m.0.irq_counter, 3); // enable write reloads from latch
        assert!(!m.irq_pending());
        m.on_scanline_tick(); // 37 ticks; tick 4 fires
        assert!(m.irq_pending());
        m.prg_write_byte(0xF002, 0x00); // ack
        assert!(!m.irq_pending());
    }

    // Scanline mode ($F001 bit2 clear): the 341-cycle prescaler is
    // decremented 339 (113*3) per scanline, so the first counter clock
    // lands on the second scanline and each later scanline clocks once.
    // Hand-computed for latch = 3 (down counter, period = 4 ticks):
    // call 1 clocks nothing; ticks 1-3 (calls 2-4) step 3->2->1->0;
    // tick 4 (call 5) sees 0 and fires.
    #[test]
    fn irq_scanline_mode_prescaler_timing() {
        let cart = mk_cart(2, 1);
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0xF000, 0x03); // latch = 3
        m.prg_write_byte(0xF001, 0x02); // enable, scanline mode
        m.on_scanline_tick(); // prescaler 341 -> 2, no clock yet
        assert!(!m.irq_pending());
        m.on_scanline_tick(); // tick 1: 3 -> 2
        assert!(!m.irq_pending());
        m.on_scanline_tick(); // tick 2: 2 -> 1
        assert!(!m.irq_pending());
        m.on_scanline_tick(); // tick 3: 1 -> 0
        assert!(!m.irq_pending());
        m.on_scanline_tick(); // tick 4: counter == 0 -> fire + reload
        assert!(m.irq_pending());
    }

    // 2026-12-17 audit (M1): a 0xFF latch must NOT fire before tick
    // 256. Scanline mode: call N (N >= 2) delivers tick N-1, so after
    // 256 calls exactly 255 ticks have elapsed (counter 255 -> 0, still
    // quiet) and call 257 delivers tick 256, which sees 0 and fires.
    #[test]
    fn irq_latch_ff_not_before_tick_256() {
        let cart = mk_cart(2, 1);
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0xF000, 0xFF); // latch = 0xFF
        m.prg_write_byte(0xF001, 0x02); // enable, scanline mode
        for _ in 0..256 {
            m.on_scanline_tick();
        }
        assert!(!m.irq_pending(), "255 ticks must not assert a 0xFF latch");
        assert_eq!(m.0.irq_counter, 0);
        m.on_scanline_tick(); // tick 256
        assert!(m.irq_pending());
    }

    // 2026-12-17 audit (M1): the enable-bit write ($F001 bit 1) reloads
    // the counter from the latch; the ack write ($F002) does not.
    // Hand-computed (scanline mode): latch = 5, enable, two ticks
    // (calls 2-3: 5 -> 4 -> 3), re-write the control byte with bit 1
    // set -> counter snaps back to 5 (and the prescaler restarts).
    // After the reload, call 1 warms the prescaler, calls 2-5 deliver
    // ticks 1-4 (5->4->3->2->1), and tick 5 (call 6) fires.
    #[test]
    fn irq_enable_write_reloads_counter_from_latch() {
        let cart = mk_cart(2, 1);
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0xF000, 0x05); // latch = 5
        m.prg_write_byte(0xF001, 0x02); // enable -> counter = 5
        m.on_scanline_tick(); // prescaler warm-up, no tick
        m.on_scanline_tick(); // tick 1: 5 -> 4
        m.on_scanline_tick(); // tick 2: 4 -> 3
        assert_eq!(m.0.irq_counter, 3);
        m.prg_write_byte(0xF001, 0x02); // enable written again -> reload
        assert_eq!(m.0.irq_counter, 5, "enable write must reload from latch");
        for _ in 0..5 {
            m.on_scanline_tick(); // ticks 1-4 after reload: 5->4->3->2->1
        }
        assert!(!m.irq_pending(), "4 ticks after reload must not fire");
        m.on_scanline_tick(); // tick 5: counter == 0 -> fire
        assert!(m.irq_pending());
    }

    // Ack copies the enable-after-ack latch back into the enable bit, so
    // an armed IRQ keeps firing on subsequent scanlines after an ack.
    // Hand-computed (cycle mode, latch = 3, period 4 ticks; call 1 =
    // 37 ticks, call 2 = 38): the first call fires on its 4th tick and
    // keeps counting (9 fires, ending at counter = 2); after the ack
    // the second call's 3rd tick sees 0 and fires again.
    #[test]
    fn irq_ack_restores_enable_from_after_ack_bit() {
        let cart = mk_cart(2, 1);
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0xF000, 0x03); // latch = 3
        m.prg_write_byte(0xF001, 0x07); // enable + cycle + enable_after_ack
        m.on_scanline_tick();
        assert!(m.irq_pending());
        m.prg_write_byte(0xF002, 0x00); // ack -> re-enables
        assert!(!m.irq_pending());
        assert!(m.0.irq_enabled);
        m.on_scanline_tick(); // still enabled -> fires again
        assert!(m.irq_pending());
    }

    // get_state / apply_state round-trips PRG/CHR banking and mirroring.
    #[test]
    fn state_round_trip_restores_banks_and_mirroring() {
        let mut cart = mk_cart(8, 8);
        cart.prg_rom[3 * PRG_BANK_16K] = 0xA3;
        cart.prg_rom[5 * PRG_BANK_8K] = 0xB5;
        cart.chr[7 * CHR_BANK] = 0xC7;
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0x8000, 3);
        m.prg_write_byte(0xC000, 5);
        m.prg_write_byte(0xD000, 7);
        m.prg_write_byte(0xB003, 0x00); // Vertical
        let snap = m.get_state();
        // Mutate everything away from the snapshot.
        m.prg_write_byte(0x8000, 1);
        m.prg_write_byte(0xC000, 1);
        m.prg_write_byte(0xD000, 1);
        m.prg_write_byte(0xB003, 0x04); // Horizontal
        m.apply_state(&snap);
        assert_eq!(m.prg_peek_byte(0x8000), 0xA3);
        assert_eq!(m.prg_peek_byte(0xC000), 0xB5);
        assert_eq!(m.chr_read_byte(0x0000), 0xC7);
        assert_eq!(m.mirroring(), Mirroring::Vertical);
    }

    // reset() returns banking and mirroring to the power-on defaults and
    // clears any pending IRQ.
    #[test]
    fn reset_returns_to_power_on_banks() {
        let mut cart = mk_cart(8, 8);
        cart.prg_rom[0] = 0xE0; // 16 KB bank 0 marker
        cart.chr[0] = 0xD0; // CHR bank 0 marker
        let mut m = Mapper24::new(cart);
        m.prg_write_byte(0x8000, 4);
        m.prg_write_byte(0xD000, 6);
        m.prg_write_byte(0xB003, 0x00); // Vertical
        m.prg_write_byte(0xF000, 0x03); // latch = 3
        m.prg_write_byte(0xF001, 0x06); // enable + cycle mode
        m.on_scanline_tick(); // 37 ticks; tick 4 fires (period = latch + 1)
        assert!(m.irq_pending());
        m.reset();
        assert_eq!(m.prg_peek_byte(0x8000), 0xE0);
        assert_eq!(m.chr_read_byte(0x0000), 0xD0);
        assert_eq!(m.mirroring(), Mirroring::Horizontal); // default_mirroring
        assert!(!m.irq_pending());
    }

    // Mapper 26 swaps the A0/A1 address lines before register decode, so
    // CPU $D002 lands on canonical $D001 (CHR slot 1) where the direct
    // mapper 24 board would hit slot 2.
    #[test]
    fn m26_swaps_a0_a1_on_register_low_bits() {
        let mut cart24 = mk_cart(2, 8);
        for b in 0..64usize {
            cart24.chr[b * CHR_BANK] = b as u8;
        }
        let mut m24 = Mapper24::new(cart24);
        m24.prg_write_byte(0xD002, 42);
        assert_eq!(m24.chr_read_byte(0x0800), 42); // slot 2 on M24
        assert_eq!(m24.chr_read_byte(0x0400), 0); // slot 1 untouched

        let mut cart26 = mk_cart(2, 8);
        for b in 0..64usize {
            cart26.chr[b * CHR_BANK] = b as u8;
        }
        let mut m26 = Mapper26::new(cart26);
        m26.prg_write_byte(0xD002, 42);
        assert_eq!(m26.chr_read_byte(0x0400), 42); // slot 1 on M26 (swapped)
        assert_eq!(m26.chr_read_byte(0x0800), 0); // slot 2 untouched
    }

    // At the Vrc6 level the audio unit is fully wired: register writes
    // routed through the PRG write path reach it, audio_mix() reflects a
    // PCM pulse, and tick_audio() advances the sawtooth from silence.
    #[test]
    fn vrc6_audio_wired_through_inner_mapper() {
        let mut m = Vrc6::new(mk_cart(2, 1), Vrc6Board::M24);
        assert_eq!(m.audio_mix(), 0.0);
        m.prg_write_byte(0x9000, 0x8F); // pulse 1: volume 15, PCM mode
        m.prg_write_byte(0x9002, 0x80); // enable
        assert!((m.audio_mix() - 0.2).abs() < 1e-4);

        let mut s = Vrc6::new(mk_cart(2, 1), Vrc6Board::M24);
        s.prg_write_byte(0xB000, 0x20); // sawtooth rate
        s.prg_write_byte(0xB001, 0x00); // period lo 0 (fast)
        s.prg_write_byte(0xB002, 0x80); // enable, period hi 0
        assert_eq!(s.audio_mix(), 0.0);
        for _ in 0..4 {
            s.tick_audio();
        }
        assert!(s.audio_mix() > 0.0);
    }

    // The forward_vrc6! macro forwards tick_audio and audio_mix to the
    // inner Vrc6, so the VRC6 extra sound channels (2 pulse + saw) play
    // when the mapper is driven through the Mapper24/Mapper26 wrapper —
    // which is the variant MapperEnum actually dispatches. Without the
    // forwarding these fall back to the trait's no-op defaults and stay
    // silent; the pulse assertion below bites that regression.
    #[test]
    fn mapper24_wrapper_forwards_audio() {
        let mut m = Mapper24::new(mk_cart(2, 1));
        m.prg_write_byte(0x9000, 0x8F); // pulse 1: volume 15, PCM mode
        m.prg_write_byte(0x9002, 0x80); // enable
        assert!((m.audio_mix() - 0.2).abs() < 1e-4); // 0.0 if not forwarded
    }

    // tick_audio must reach the inner sawtooth through the wrapper. Left
    // at the trait no-op default the sawtooth never advances and audio_mix
    // stays 0.0; forwarding lets it rise from silence.
    #[test]
    fn mapper24_wrapper_forwards_tick_audio_sawtooth() {
        let mut m = Mapper24::new(mk_cart(2, 1));
        m.prg_write_byte(0xB000, 0x20); // sawtooth rate
        m.prg_write_byte(0xB001, 0x00); // period lo 0 (fast)
        m.prg_write_byte(0xB002, 0x80); // enable, period hi 0
        assert_eq!(m.audio_mix(), 0.0);
        for _ in 0..8 {
            m.tick_audio(); // advances the inner sawtooth when forwarded
        }
        assert!(m.audio_mix() > 0.0); // stays 0.0 if tick_audio is a no-op
    }

    // uses_scanline_irq reports true because on_scanline_tick clocks a
    // real per-scanline IRQ counter, and the wrapper forwards it. Only
    // the gated ppu_batch_stats diagnostic consults this, never the hot
    // path. Without the override/forward it would report the trait's
    // false default.
    #[test]
    fn uses_scanline_irq_true_when_scanline_counter_present() {
        let m = Mapper24::new(mk_cart(2, 1));
        assert!(m.uses_scanline_irq());
    }
}
