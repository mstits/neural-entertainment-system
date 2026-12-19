//! Mapper 105: Nintendo World Championships 1990.
//!
//! MMC1-compatible core + competition-timer / DIP-switch extensions.
//! The cart carries 256 KB of PRG ROM split into two 128 KB outer
//! "super-banks"; inner bank math is identical to MMC1. The chr0
//! register's bit 0 selects the outer bank, bit 3 toggles an M2-clocked
//! IRQ counter, and chr1's low nibble sets the counter's initial
//! divider. DIP switches (4 bits) are set at manufacture and are
//! hard-coded here to 0x00 (shortest competition time) per convention.
//!
//! This is a standalone implementation that mirrors the MMC1 state
//! machine (see `mapper1.rs`) with the extended register bits wired
//! in. The competition IRQ is NOT emulated — the menu boots and the
//! timer behaves as if it never fires, which is sufficient for the
//! library's boot-plus-frames correctness bar.
use crate::cartridge::{self, Cartridge, Mirroring, PRG_ROM_BANK_SIZE};
use crate::mapper::{self, Mapper};

use serde_derive::{Deserialize, Serialize};

/// Size of one outer PRG "super-bank": 128 KB.
const OUTER_BANK_SIZE: usize = 128 * 1024;

pub struct Mapper105 {
    cartridge: Cartridge,
    shift: u8,
    regs: Regs,
    /// Selects which 128 KB outer PRG half is visible through the MMC1
    /// windows. Mirrors bit 0 of chr_bank_0 at the moment it was
    /// written. Applied as `outer_bank * 128 KB` atop the inner offset.
    outer_bank: u8,
    /// 2026-12-17 audit (M18): RMW back-to-back-write guard, ported from
    /// mapper1 (see mapper1.rs `last_register_write_cycle` and the
    /// `Mapper::set_cpu_cycle` trait contract in mapper.rs). Without it,
    /// an `INC $E000`-style read-modify-write issues a dummy write plus
    /// the real write on consecutive CPU cycles and double-clocks the
    /// MMC1 shift register, corrupting the 5-bit protocol. Not console
    /// state -- excluded from get_state/apply_state, which park the
    /// last-write cycle at the u64::MAX sentinel instead (same as
    /// mapper1).
    last_register_write_cycle: u64,
    /// Most recent CPU cycle pushed via `set_cpu_cycle`.
    cur_cpu_cycle: u64,
}

#[derive(Copy, Clone, Deserialize, Serialize)]
pub struct Regs {
    control: u8,
    prg_bank: u8,
    chr_bank_0: u8,
    chr_bank_1: u8,
}

impl Regs {
    fn new() -> Regs {
        Regs {
            control: 0x0C,
            prg_bank: 0,
            chr_bank_0: 0,
            chr_bank_1: 0,
        }
    }
}

#[derive(Debug, Copy, Clone, Deserialize, Serialize)]
enum PrgRomMode {
    Switch32Kb,
    FixFirstBank,
    FixLastBank,
}

#[derive(Debug, Copy, Clone, Deserialize, Serialize)]
enum ChrRomMode {
    Switch8Kb,
    Switch4Kb,
}

#[derive(Deserialize, Serialize)]
pub struct State {
    pub cartridge: cartridge::State,
    pub shift: u8,
    pub regs: Regs,
    pub outer_bank: u8,
}

const SHIFT_REGISTER_DEFAULT: u8 = 0x10;

impl Mapper105 {
    pub fn new(cartridge: Cartridge) -> Self {
        Mapper105 {
            cartridge,
            shift: SHIFT_REGISTER_DEFAULT,
            regs: Regs::new(),
            outer_bank: 1,
            last_register_write_cycle: u64::MAX,
            cur_cpu_cycle: 0,
        }
    }

    fn prg_rom_mode(&self) -> PrgRomMode {
        let control = (self.regs.control & 0x0F) >> 2;
        match control {
            0 | 1 => PrgRomMode::Switch32Kb,
            2 => PrgRomMode::FixFirstBank,
            _ => PrgRomMode::FixLastBank,
        }
    }

    fn chr_rom_mode(&self) -> ChrRomMode {
        if self.regs.control & 0x10 == 0 {
            ChrRomMode::Switch8Kb
        } else {
            ChrRomMode::Switch4Kb
        }
    }

    fn write_register(&mut self, address: u16, shift: u8) {
        if address < 0xA000 {
            self.regs.control = shift & 0x1F;
            self.cartridge.mirroring = match self.regs.control & 0x03 {
                0 => Mirroring::OneScreenLower,
                1 => Mirroring::OneScreenUpper,
                2 => Mirroring::Vertical,
                _ => Mirroring::Horizontal,
            };
        } else if address < 0xC000 {
            // chr0: bit 0 selects the outer 128 KB PRG bank; bit 3
            // gates the competition IRQ counter (not emulated). The
            // other bits follow standard MMC1 chr_bank_0 semantics,
            // but on a 8 KB CHR-RAM NWC cart none of the CHR bits
            // actually matter for pattern-table routing (wrapped by
            // chr_address's len-mask).
            self.regs.chr_bank_0 = shift & 0x1F;
            self.outer_bank = shift & 0x01;
            // bit 3 (IRQ enable) intentionally ignored.
        } else if address < 0xE000 {
            // chr1: low nibble is the IRQ divider on NWC; we don't
            // emulate the timer, so just record the bits.
            self.regs.chr_bank_1 = shift & 0x1F;
        } else {
            self.regs.prg_bank = shift & 0x0F;
        }
    }

    fn prg_rom_bank_first(&self) -> u8 {
        match self.prg_rom_mode() {
            PrgRomMode::Switch32Kb => self.regs.prg_bank & 0xFE,
            PrgRomMode::FixFirstBank => 0,
            PrgRomMode::FixLastBank => self.regs.prg_bank,
        }
    }

    fn prg_rom_bank_last(&self) -> u8 {
        match self.prg_rom_mode() {
            PrgRomMode::Switch32Kb => (self.regs.prg_bank & 0xFE) | 0x01,
            PrgRomMode::FixFirstBank => self.regs.prg_bank,
            // For the "fix last" mode, pin to the last bank within the
            // currently-selected outer 128 KB half (not the end of the
            // full 256 KB PRG). NWC's reset vector lives at the end of
            // each outer half.
            PrgRomMode::FixLastBank => {
                let banks_per_outer =
                    (OUTER_BANK_SIZE / PRG_ROM_BANK_SIZE as usize) as u8;
                banks_per_outer.saturating_sub(1)
            }
        }
    }

    fn prg_rom_address(&self, bank: u8, address: u16) -> usize {
        // Inner offset within the selected 128 KB outer half.
        let inner = (bank as usize * PRG_ROM_BANK_SIZE as usize)
            | (address as usize & (PRG_ROM_BANK_SIZE as usize - 1));
        // Clip inner to the outer-bank window so a rogue bank index
        // can't escape into the other half.
        let inner = inner & (OUTER_BANK_SIZE - 1);
        let outer_off = (self.outer_bank as usize & 0x01) * OUTER_BANK_SIZE;
        let raw = outer_off + inner;
        // Final safety mask against physical ROM size. PRG is a power
        // of two on NWC (256 KB), so `len - 1` is a valid mask.
        raw & (self.cartridge.prg_rom.len().max(1) - 1)
    }

    fn chr_address(&self, address: u16) -> usize {
        let raw = match self.chr_rom_mode() {
            ChrRomMode::Switch4Kb => {
                let bank = if address < 0x1000 {
                    self.regs.chr_bank_0
                } else {
                    self.regs.chr_bank_1
                };
                (bank as usize * 0x1000) | (address as usize & 0x0FFF)
            }
            ChrRomMode::Switch8Kb => {
                let bank = self.regs.chr_bank_0 & !1;
                (bank as usize * 0x1000) | (address as usize & 0x1FFF)
            }
        };
        raw & (self.cartridge.chr.len().max(1) - 1)
    }
}

impl Mapper for Mapper105 {
    fn prg_peek_byte(&self, address: u16) -> u8 {
        if address < 0x6000 {
            0
        } else if address < 0x8000 {
            if self.cartridge.prg_ram.is_empty() {
                0
            } else {
                let idx = (address - 0x6000) as usize % self.cartridge.prg_ram.len();
                self.cartridge.prg_ram[idx]
            }
        } else if address < 0xC000 {
            let rom_addr = self.prg_rom_address(self.prg_rom_bank_first(), address);
            self.cartridge.prg_rom[rom_addr]
        } else {
            let rom_addr = self.prg_rom_address(self.prg_rom_bank_last(), address);
            self.cartridge.prg_rom[rom_addr]
        }
    }

    fn prg_write_byte(&mut self, address: u16, value: u8) {
        if address < 0x6000 {
            // Do nothing
        } else if address < 0x8000 {
            if !self.cartridge.prg_ram.is_empty() {
                let idx = (address - 0x6000) as usize % self.cartridge.prg_ram.len();
                self.cartridge.prg_ram[idx] = value
            }
            // PRG-RAM writes don't go through the shift register, so
            // they don't arm the consecutive-write filter either
            // (mapper1 convention).
        } else {
            // 2026-12-17 audit (M18): MMC1-style RMW back-to-back-write
            // guard, ported from mapper1. If the previous bus operation
            // was ALSO a register write on the immediately preceding
            // CPU cycle (RMW dummy + real write back-to-back, e.g.
            // `INC $E000`), this second one is ignored -- MMC1-class
            // hardware ignores it, so an RMW must clock the shift
            // register once, not twice. The u64::MAX sentinel means
            // "no previous write yet"; without that guard,
            // u64::MAX.wrapping_add(1) == 0 would collide with a
            // freshly-restored, never-ticked machine's cur_cpu_cycle
            // of 0 and drop its first write (same trap mapper1 hit --
            // see its restore_consecutive_write_tests).
            if self.last_register_write_cycle != u64::MAX
                && self.cur_cpu_cycle == self.last_register_write_cycle.wrapping_add(1)
            {
                // RMW dummy + real write back-to-back: ignore the
                // second. Update last_register_write_cycle so a 3rd
                // consecutive write would also be filtered correctly.
                self.last_register_write_cycle = self.cur_cpu_cycle;
                return;
            }
            self.last_register_write_cycle = self.cur_cpu_cycle;
            if (value & 0x80) == 0 {
                let is_last_shift = (self.shift & 0x01) != 0;
                self.shift = (self.shift >> 1) | ((value & 0x01) << 4);
                if is_last_shift {
                    let shift = self.shift;
                    self.write_register(address, shift);
                    self.shift = SHIFT_REGISTER_DEFAULT;
                }
            } else {
                self.shift = SHIFT_REGISTER_DEFAULT;
                self.regs.control |= 0x0C;
            }
        }
    }

    fn chr_read_byte(&mut self, address: u16) -> u8 {
        let chr_addr = self.chr_address(address);
        self.cartridge.chr[chr_addr]
    }

    fn chr_write_byte(&mut self, address: u16, value: u8) {
        let chr_addr = self.chr_address(address);
        self.cartridge.chr[chr_addr] = value
    }

    fn mirroring(&self) -> Mirroring {
        self.cartridge.mirroring
    }

    fn sram(&mut self) -> *mut u8 {
        self.cartridge.prg_ram.as_mut_ptr() as *mut _
    }

    fn sram_size(&self) -> usize {
        self.cartridge.prg_ram.len()
    }

    fn reset(&mut self) {
        self.shift = SHIFT_REGISTER_DEFAULT;
        self.regs = Regs::new();
        self.outer_bank = 1;
        // 2026-12-17 audit (M20): reset must restore the header-declared
        // mirroring. write_register($8000-$9FFF) rewrites
        // cartridge.mirroring at runtime; without this sync, a reset
        // left the last game-selected mirroring latched instead of the
        // cartridge default. (Same sync the mapper1 reset carries.)
        self.cartridge.mirroring = self.cartridge.default_mirroring;
    }

    fn get_state(&self) -> mapper::State {
        mapper::State::State105(State {
            cartridge: self.cartridge.get_state(),
            shift: self.shift,
            regs: self.regs,
            outer_bank: self.outer_bank,
        })
    }

    fn apply_state(&mut self, state: &mapper::State) {
        match state {
            mapper::State::State105(state) => {
                self.cartridge.apply_state(&state.cartridge);
                self.shift = state.shift;
                self.regs = state.regs;
                self.outer_bank = state.outer_bank;
                // The RMW back-to-back-write guard isn't persisted
                // (mapper1 convention): park the last-write cycle at the
                // sentinel so the next write after a state load is
                // unconditionally honored.
                self.last_register_write_cycle = u64::MAX;
            }
            _ => panic!("Invalid mapper state enum variant in apply_state"),
        }
    }

    // 2026-12-17 audit (M18): mapper1-convention per-CPU-cycle hook
    // (see the `Mapper::set_cpu_cycle` trait contract in mapper.rs).
    // Feeds the RMW back-to-back-write detector in `prg_write_byte` so
    // an `INC $E000`-style read-modify-write double-clock is filtered.
    fn set_cpu_cycle(&mut self, cpu_cycle: u64) {
        self.cur_cpu_cycle = cpu_cycle;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cart(prg_16k_banks: u8, chr_8k_banks: u8) -> Cartridge {
        Cartridge {
            mapper: 105,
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

    // Stamp every 16 KB PRG bank's first byte with its physical bank index.
    fn stamp_prg(cart: &mut Cartridge) {
        let banks = cart.prg_rom.len() / PRG_ROM_BANK_SIZE as usize;
        for i in 0..banks {
            cart.prg_rom[i * PRG_ROM_BANK_SIZE as usize] = i as u8;
        }
    }

    // Stamp every 4 KB CHR block's first byte with its block index.
    fn stamp_chr(cart: &mut Cartridge) {
        let blocks = cart.chr.len() / 0x1000;
        for i in 0..blocks {
            cart.chr[i * 0x1000] = i as u8;
        }
    }

    // Clock one 5-bit value through the MMC1 serial shift register (LSB first).
    fn ser(m: &mut Mapper105, addr: u16, value: u8) {
        for i in 0..5 {
            m.prg_write_byte(addr, (value >> i) & 0x01);
        }
    }

    fn build() -> Mapper105 {
        let mut cart = test_cart(16, 4); // 256 KB PRG (16 banks), 32 KB CHR (8 4K blocks)
        stamp_prg(&mut cart);
        stamp_chr(&mut cart);
        Mapper105::new(cart)
    }

    // Power-on control (0x0C) fixes $C000 to the last 16 KB bank of the
    // active 128 KB outer half; outer 0 -> physical bank 7.
    #[test]
    fn default_fixes_last_bank_of_outer_half() {
        let mut m = build();
        assert_eq!(m.prg_read_byte(0xC000), 15);
    }

    // In fix-last mode the $8000 window follows prg_bank; the last window
    // stays pinned.
    #[test]
    fn fixlast_switches_8000_window() {
        let mut m = build();
        ser(&mut m, 0xE000, 3); // prg_bank = 3
        assert_eq!(m.prg_read_byte(0x8000), 11);
        assert_eq!(m.prg_read_byte(0xC000), 15);
    }

    // chr_bank_0 bit 0 selects the 128 KB outer PRG half; setting it moves
    // every PRG window into physical banks 8-15.
    #[test]
    fn outer_bank_selects_upper_half() {
        let mut m = build();
        ser(&mut m, 0xE000, 3); // prg_bank = 3
        ser(&mut m, 0xA000, 0x01); // chr0 bit0 -> outer_bank = 1
        assert_eq!(m.prg_read_byte(0x8000), 11); // outer1 bank3 -> physical 11
        assert_eq!(m.prg_read_byte(0xC000), 15); // outer1 last -> physical 15
    }

    // Fix-first mode pins $8000 to bank 0 and switches $C000 via prg_bank.
    #[test]
    fn fixfirst_mode() {
        let mut m = build();
        ser(&mut m, 0x8000, 0x08); // control bits 3..2 = 10 -> fix first
        ser(&mut m, 0xE000, 5); // prg_bank = 5
        assert_eq!(m.prg_read_byte(0x8000), 8);
        assert_eq!(m.prg_read_byte(0xC000), 13);
    }

    // 32 KB switch mode maps an aligned pair: prg_bank is forced even for the
    // low window and odd for the high window.
    #[test]
    fn switch32k_mode() {
        let mut m = build();
        ser(&mut m, 0x8000, 0x00); // control bits 3..2 = 00 -> switch 32K
        ser(&mut m, 0xE000, 6); // pair (6, 7)
        assert_eq!(m.prg_read_byte(0x8000), 14);
        assert_eq!(m.prg_read_byte(0xC000), 15);
        ser(&mut m, 0xE000, 5); // odd rounds down to pair (4, 5)
        assert_eq!(m.prg_read_byte(0x8000), 12);
        assert_eq!(m.prg_read_byte(0xC000), 13);
    }

    // Control low two bits drive mirroring.
    #[test]
    fn mirroring_control() {
        let mut m = build();
        ser(&mut m, 0x8000, 0x00);
        assert_eq!(m.mirroring(), Mirroring::OneScreenLower);
        ser(&mut m, 0x8000, 0x01);
        assert_eq!(m.mirroring(), Mirroring::OneScreenUpper);
        ser(&mut m, 0x8000, 0x02);
        assert_eq!(m.mirroring(), Mirroring::Vertical);
        ser(&mut m, 0x8000, 0x03);
        assert_eq!(m.mirroring(), Mirroring::Horizontal);
    }

    // A write with bit 7 set resets the shift register and forces the PRG
    // mode bits (control |= 0x0C), i.e. back to fix-last.
    #[test]
    fn reset_write_forces_fixlast() {
        let mut m = build();
        ser(&mut m, 0x8000, 0x00); // switch 32K
        ser(&mut m, 0xE000, 2); // pair (2, 3)
        assert_eq!(m.prg_read_byte(0xC000), 11);
        m.prg_write_byte(0x8000, 0x80); // reset bit
        assert_eq!(m.prg_read_byte(0xC000), 15); // fix-last of outer half
    }

    // A mid-sequence reset write discards partially shifted bits so the next
    // full 5-write sequence commits the intended value.
    #[test]
    fn reset_clears_partial_shift() {
        let mut m = build();
        m.prg_write_byte(0xE000, 0x01); // bogus partial bits
        m.prg_write_byte(0xE000, 0x01);
        m.prg_write_byte(0x8000, 0x80); // reset discards them
        ser(&mut m, 0xE000, 4); // clean program of prg_bank = 4
        assert_eq!(m.prg_read_byte(0x8000), 12);
    }

    // 4 KB CHR mode routes $0000 via chr_bank_0 and $1000 via chr_bank_1.
    #[test]
    fn chr_switch_4k_mode() {
        let mut m = build();
        ser(&mut m, 0x8000, 0x10); // control bit4 set -> 4K CHR
        ser(&mut m, 0xA000, 3); // chr_bank_0 = 3
        ser(&mut m, 0xC000, 5); // chr_bank_1 = 5
        assert_eq!(m.chr_read_byte(0x0000), 3);
        assert_eq!(m.chr_read_byte(0x1000), 5);
    }

    // 8 KB CHR mode ignores bit 0 of chr_bank_0 and maps a contiguous 8 KB
    // window (two consecutive 4 KB blocks).
    #[test]
    fn chr_switch_8k_mode() {
        let mut m = build();
        ser(&mut m, 0x8000, 0x00); // control bit4 clear -> 8K CHR
        ser(&mut m, 0xA000, 5); // chr_bank_0 = 5 -> & !1 = 4
        assert_eq!(m.chr_read_byte(0x0000), 4);
        assert_eq!(m.chr_read_byte(0x1000), 5);
    }

    // CHR RAM writes land and read back at the mapped address.
    #[test]
    fn chr_write_read_round_trip() {
        let mut m = build();
        m.chr_write_byte(0x0040, 0xBE);
        assert_eq!(m.chr_read_byte(0x0040), 0xBE);
    }

    // PRG RAM at $6000-$7FFF round-trips through the 8 KB work-RAM window.
    #[test]
    fn prg_ram_round_trip() {
        let mut m = build();
        m.prg_write_byte(0x6000, 0x42);
        m.prg_write_byte(0x7FFF, 0x99);
        assert_eq!(m.prg_read_byte(0x6000), 0x42);
        assert_eq!(m.prg_read_byte(0x7FFF), 0x99);
    }

    // Snapshot/restore returns control mode, prg_bank, and outer bank.
    #[test]
    fn state_round_trip() {
        let mut m = build();
        ser(&mut m, 0x8000, 0x02); // switch32 PRG, vertical mirror
        ser(&mut m, 0xE000, 4); // prg_bank = 4 -> pair (4, 5)
        ser(&mut m, 0xA000, 0x01); // outer_bank = 1
        let snap = m.get_state();

        ser(&mut m, 0x8000, 0x03);
        ser(&mut m, 0xE000, 0);
        ser(&mut m, 0xA000, 0x00);

        m.apply_state(&snap);
        assert_eq!(m.mirroring(), Mirroring::Vertical);
        assert_eq!(m.prg_read_byte(0x8000), 12); // outer1 bank4 -> physical 12
        assert_eq!(m.prg_read_byte(0xC000), 13); // outer1 bank5 -> physical 13
    }

    // reset returns to power-on config: fix-last, outer 0, prg_bank 0.
    #[test]
    fn reset_restores_power_on() {
        let mut m = build();
        ser(&mut m, 0xE000, 5);
        ser(&mut m, 0xA000, 0x01); // outer 1
        m.reset();
        assert_eq!(m.prg_read_byte(0xC000), 15); // fix-last, outer 1
        assert_eq!(m.prg_read_byte(0x8000), 8); // prg_bank 0, outer 1
    }

    // 2026-12-17 audit (M18): an RMW-style back-to-back register write
    // (two prg_write_byte calls on consecutive CPU cycles, as an
    // `INC $E000` produces) must commit only the first: the second is
    // the RMW's real write landing one cycle after the dummy, and
    // MMC1-class hardware ignores it. Hand-traced: shift starts 0x10;
    // the cycle-100 write of 0x01 shifts to 0x18; the cycle-101 write
    // is dropped (shift stays 0x18); a write at cycle 103 (a gap, not
    // back-to-back) is honored again and shifts to 0x0C.
    #[test]
    fn rmw_back_to_back_register_write_is_ignored() {
        let mut m = build();
        m.set_cpu_cycle(100);
        m.prg_write_byte(0xE000, 0x01); // shift 0x10 -> 0x18
        assert_eq!(m.shift, 0x18);
        m.set_cpu_cycle(101);
        m.prg_write_byte(0xE000, 0x00); // back-to-back: ignored
        assert_eq!(m.shift, 0x18, "second of a back-to-back pair must be dropped");
        m.set_cpu_cycle(103);
        m.prg_write_byte(0xE000, 0x00); // not consecutive: honored
        assert_eq!(m.shift, 0x0C);
    }

    // 2026-12-17 audit (M18): the first register write after a state
    // load must be honored unconditionally -- apply_state parks the
    // last-write cycle at the u64::MAX sentinel so it cannot collide
    // with a restored-but-never-ticked machine's cur_cpu_cycle of 0
    // (the same trap mapper1 documented in its
    // restore_consecutive_write_tests).
    #[test]
    fn first_write_after_state_load_is_honored() {
        let mut m = build();
        m.apply_state(&m.get_state()); // parks last_register_write_cycle
        m.set_cpu_cycle(0);
        m.prg_write_byte(0xE000, 0x01); // must NOT be dropped
        assert_eq!(m.shift, 0x18);
    }

    // 2026-12-17 audit (M20): reset() must restore the header-declared
    // mirroring, discarding any mirroring the game programmed through
    // the control register.
    #[test]
    fn reset_restores_header_mirroring() {
        let mut cart = test_cart(16, 4);
        cart.default_mirroring = Mirroring::Vertical;
        let mut m = Mapper105::new(cart);
        ser(&mut m, 0x8000, 0x03); // control low bits -> horizontal
        assert_eq!(m.mirroring(), Mirroring::Horizontal);
        m.reset();
        assert_eq!(m.mirroring(), Mirroring::Vertical);
    }

    // The real cart's outer half 0 is dead padding at the FixLastBank
    // window (all-zero NMI/RESET/IRQ vectors); only outer half 1 boots.
    // Regression guard for the outer_bank power-on default.
    #[test]
    fn boots_into_outer_half_with_valid_vectors() {
        let mut cart = test_cart(16, 4); // 256 KB PRG, matches real NWC1990
        // outer half 0's last bank (physical bank 7) = padding, vector = 0
        // outer half 1's last bank (physical bank 15) = real code
        let half0_last = 7 * PRG_ROM_BANK_SIZE as usize;
        let half1_last = 15 * PRG_ROM_BANK_SIZE as usize;
        cart.prg_rom[half0_last + 0x3FFC] = 0x00;
        cart.prg_rom[half0_last + 0x3FFD] = 0x00;
        cart.prg_rom[half1_last + 0x3FFC] = 0x89;
        cart.prg_rom[half1_last + 0x3FFD] = 0xFE;
        let m = Mapper105::new(cart);
        assert_eq!(m.prg_peek_byte(0xFFFC), 0x89);
        assert_eq!(m.prg_peek_byte(0xFFFD), 0xFE);
    }
}
