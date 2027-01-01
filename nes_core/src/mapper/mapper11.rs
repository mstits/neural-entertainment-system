use crate::cartridge::{self, Cartridge, Mirroring};
use crate::mapper::{self, Mapper};

use serde_derive::{Deserialize, Serialize};

// Color Dreams: single 8-bit register latched on any write to $8000-$FFFF.
// Low nibble = 32 KB PRG bank, high nibble = 8 KB CHR bank.
pub struct Mapper11 {
    cartridge: Cartridge,
    prg_bank: u8,
    chr_bank: u8,
    prg_asm_window: Vec<u8>,
    /// Mapper 144 (Death Race board): a resistor on CPU D0 makes the
    /// ROM byte's bit 0 always win the bus conflict, so the latch sees
    /// `rom_byte & (written | 1)`. Standard mapper 11 keeps this false
    /// and takes writes directly.
    bit0_rom_wins: bool,
}

#[derive(Deserialize, Serialize)]
pub struct State {
    pub cartridge: cartridge::State,
    pub prg_bank: u8,
    pub chr_bank: u8,
}

impl Mapper11 {
    pub fn new(cartridge: Cartridge) -> Self {
        let mut m = Mapper11 {
            cartridge,
            prg_bank: 0,
            chr_bank: 0,
            prg_asm_window: vec![0u8; 32 * 1024],
            bit0_rom_wins: false,
        };
        m.rebuild_asm_window();
        m
    }

    /// Mapper 144 variant: same Color Dreams latch, with the
    /// bit-0-always-wins bus conflict of the Death Race board.
    pub fn with_bit0_rom_wins(cartridge: Cartridge) -> Self {
        let mut m = Self::new(cartridge);
        m.bit0_rom_wins = true;
        m
    }

    fn prg_banks_count(&self) -> usize {
        (self.cartridge.prg_rom.len() / 0x8000).max(1)
    }

    fn chr_banks_count(&self) -> usize {
        (self.cartridge.chr.len() / 0x2000).max(1)
    }

    fn rebuild_asm_window(&mut self) {
        let bank = (self.prg_bank as usize) % self.prg_banks_count();
        let off = bank * 0x8000;
        let prg = &self.cartridge.prg_rom;
        if off + 0x8000 <= prg.len() {
            self.prg_asm_window.copy_from_slice(&prg[off..off + 0x8000]);
        }
    }
}

impl Mapper for Mapper11 {
    fn prg_peek_byte(&self, address: u16) -> u8 {
        if address < 0x8000 {
            return 0;
        }
        let bank = (self.prg_bank as usize) % self.prg_banks_count();
        let off = bank * 0x8000 | (address as usize & 0x7FFF);
        self.cartridge.prg_rom[off]
    }

    fn prg_write_byte(&mut self, address: u16, value: u8) {
        if address >= 0x8000 {
            // Mapper 144: the resistor forces the latch's bit 0 to the
            // ROM byte's bit 0; the remaining bits AND as usual.
            let value = if self.bit0_rom_wins {
                self.prg_peek_byte(address) & (value | 1)
            } else {
                value
            };
            self.prg_bank = value & 0x0F;
            self.chr_bank = (value >> 4) & 0x0F;
            self.rebuild_asm_window();
        }
    }

    fn chr_read_byte(&mut self, address: u16) -> u8 {
        let bank = (self.chr_bank as usize) % self.chr_banks_count();
        let off = bank * 0x2000 | (address as usize & 0x1FFF);
        self.cartridge.chr[off]
    }

    fn chr_write_byte(&mut self, address: u16, value: u8) {
        let bank = (self.chr_bank as usize) % self.chr_banks_count();
        let off = bank * 0x2000 | (address as usize & 0x1FFF);
        if off < self.cartridge.chr.len() {
            self.cartridge.chr[off] = value;
        }
    }

    fn mirroring(&self) -> Mirroring {
        self.cartridge.mirroring
    }

    fn reset(&mut self) {
        self.prg_bank = 0;
        self.chr_bank = 0;
        self.rebuild_asm_window();
    }

    fn prg_asm_ptr(&self) -> Option<*const u8> {
        Some(self.prg_asm_window.as_ptr())
    }

    fn asm_bulk_cycles(&self) -> i64 {
        4
    }

    fn get_state(&self) -> mapper::State {
        mapper::State::State11(State {
            cartridge: self.cartridge.get_state(),
            prg_bank: self.prg_bank,
            chr_bank: self.chr_bank,
        })
    }

    fn apply_state(&mut self, state: &mapper::State) {
        match state {
            mapper::State::State11(state) => {
                self.cartridge.apply_state(&state.cartridge);
                self.prg_bank = state.prg_bank;
                self.chr_bank = state.chr_bank;
                // Wiring belongs to the loaded board. Keep the original binary state layout.
                self.rebuild_asm_window();
            }
            _ => panic!("Invalid mapper state enum variant in apply_state"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge::{Cartridge, Mirroring};
    use crate::mapper::Mapper;

    fn test_cart(prg_16k_banks: u8, chr_8k_banks: u8) -> Cartridge {
        Cartridge {
            mapper: 11,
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

    // Stamp byte 0 of every 32 KB PRG bank with a bank-identifying marker,
    // and byte 0 of every 8 KB CHR bank likewise, then build the mapper.
    // `prg_32k` is the count of 32 KB PRG banks; `chr_8k` the count of
    // 8 KB CHR banks.
    fn stamped_mapper(prg_32k: u8, chr_8k: u8) -> Mapper11 {
        let mut cart = test_cart(prg_32k * 2, chr_8k);
        for b in 0..prg_32k as usize {
            cart.prg_rom[b * 0x8000] = 0xA0 + b as u8;
        }
        for b in 0..chr_8k as usize {
            cart.chr[b * 0x2000] = 0xC0 + b as u8;
        }
        Mapper11::new(cart)
    }

    // Low nibble of the latch selects the 32 KB PRG bank at $8000.
    #[test]
    fn prg_low_nibble_selects_32k_bank() {
        let mut m = stamped_mapper(4, 1);
        for bank in 0..4u8 {
            m.prg_write_byte(0x8000, bank);
            assert_eq!(m.prg_read_byte(0x8000), 0xA0 + bank);
        }
    }

    // High nibble of the latch selects the 8 KB CHR bank at $0000.
    #[test]
    fn chr_high_nibble_selects_8k_bank() {
        let mut m = stamped_mapper(1, 4);
        for bank in 0..4u8 {
            m.prg_write_byte(0x8000, bank << 4);
            assert_eq!(m.chr_read_byte(0x0000), 0xC0 + bank);
        }
    }

    // A single write sets PRG (low nibble) and CHR (high nibble) at once.
    #[test]
    fn single_write_sets_both_banks() {
        let mut m = stamped_mapper(4, 4);
        m.prg_write_byte(0x8000, 0x23); // PRG bank 3, CHR bank 2
        assert_eq!(m.prg_read_byte(0x8000), 0xA0 + 3);
        assert_eq!(m.chr_read_byte(0x0000), 0xC0 + 2);
    }

    // PRG bank index is taken modulo the bank count, so an over-range
    // selection wraps instead of reading past the ROM.
    #[test]
    fn prg_bank_wraps_modulo_count() {
        let mut m = stamped_mapper(4, 1);
        m.prg_write_byte(0x8000, 0x05); // bank 5 % 4 == 1
        assert_eq!(m.prg_read_byte(0x8000), 0xA0 + 1);
    }

    // CHR bank index wraps modulo the CHR bank count as well.
    #[test]
    fn chr_bank_wraps_modulo_count() {
        let mut m = stamped_mapper(1, 4);
        m.prg_write_byte(0x8000, 0x50); // CHR bank 5 % 4 == 1
        assert_eq!(m.chr_read_byte(0x0000), 0xC0 + 1);
    }

    // Reads below $8000 are not decoded by this mapper.
    #[test]
    fn reads_below_8000_return_zero() {
        let mut m = stamped_mapper(4, 1);
        m.prg_write_byte(0x8000, 3);
        assert_eq!(m.prg_read_byte(0x4020), 0);
        assert_eq!(m.prg_read_byte(0x7FFF), 0);
    }

    // The upper $8000 window mirrors the same 32 KB bank across its whole
    // span (offset within the bank tracks the address low 15 bits).
    #[test]
    fn prg_window_offset_tracks_address() {
        let mut cart = test_cart(2, 1); // one 32 KB bank
        cart.prg_rom[0x1234] = 0x5A;
        cart.prg_rom[0x7ABC] = 0x6B;
        let mut m = Mapper11::new(cart);
        assert_eq!(m.prg_read_byte(0x9234), 0x5A);
        assert_eq!(m.prg_read_byte(0xFABC), 0x6B);
    }

    // CHR is writable here (CHR-RAM carts exist for Color Dreams); a write
    // then read at the same selected bank round-trips.
    #[test]
    fn chr_write_read_roundtrip() {
        let mut m = stamped_mapper(1, 2);
        m.prg_write_byte(0x8000, 0x10); // CHR bank 1
        m.chr_write_byte(0x0500, 0x77);
        assert_eq!(m.chr_read_byte(0x0500), 0x77);
        // Bank 0 must not see bank 1's write.
        m.prg_write_byte(0x8000, 0x00);
        assert_ne!(m.chr_read_byte(0x0500), 0x77);
    }

    // get_state/apply_state restores the exact bank latch.
    #[test]
    fn state_roundtrip_restores_banks() {
        let mut m = stamped_mapper(4, 4);
        m.prg_write_byte(0x8000, 0x23); // PRG 3, CHR 2
        let snap = m.get_state();
        m.prg_write_byte(0x8000, 0x00); // clobber
        assert_eq!(m.prg_read_byte(0x8000), 0xA0);
        m.apply_state(&snap);
        assert_eq!(m.prg_read_byte(0x8000), 0xA0 + 3);
        assert_eq!(m.chr_read_byte(0x0000), 0xC0 + 2);
    }

    // reset returns both bank latches to power-on bank 0.
    #[test]
    fn reset_returns_to_bank_zero() {
        let mut m = stamped_mapper(4, 4);
        m.prg_write_byte(0x8000, 0x23);
        m.reset();
        assert_eq!(m.prg_read_byte(0x8000), 0xA0);
        assert_eq!(m.chr_read_byte(0x0000), 0xC0);
    }

    // Two 32 KB PRG banks; bank markers at $8000, except bank 0's byte
    // there is 0x21 (bit0=1, bit1=0) so a write to $8000 in bank 0 sees
    // a ROM byte that disagrees with the written value on bit 0.
    fn bit0_probe_mapper(bit0_wins: bool) -> Mapper11 {
        let mut cart = test_cart(4, 1);
        cart.prg_rom[0x0000] = 0x21;
        cart.prg_rom[0x8000] = 0xA1;
        if bit0_wins {
            Mapper11::with_bit0_rom_wins(cart)
        } else {
            Mapper11::new(cart)
        }
    }

    // Mapper 144 (Death Race board): the latch sees
    // rom_byte & (written | 1). Writing 0x02 over a ROM byte of 0x21
    // must yield 0x01 — bit 0 forced by the ROM, bit 1 cleared by it —
    // selecting PRG bank 1, not bank 0 (direct) or bank 2 (written).
    #[test]
    fn mapper144_write_forces_bit0_from_rom_byte() {
        let mut m = bit0_probe_mapper(true);
        m.prg_write_byte(0x8000, 0x02);
        assert_eq!(m.prg_read_byte(0x8000), 0xA1);
    }

    // The same write on plain mapper 11 takes the value directly.
    #[test]
    fn mapper11_write_takes_written_value_directly() {
        let mut m = bit0_probe_mapper(false);
        m.prg_write_byte(0x8000, 0x00);
        assert_eq!(m.prg_read_byte(0x8000), 0x21);
    }

    #[test]
    fn legacy_state_preserves_layout_and_loaded_board_wiring() {
        let mut src = bit0_probe_mapper(false);
        src.prg_write_byte(0x8000, 0x01);
        // The next byte stands in for the CPU state following the mapper.
        let legacy = bincode::serialize(&(src.cartridge.get_state(), 1u8, 0u8, 0xAAu8)).unwrap();
        let (state, marker): (State, u8) = bincode::deserialize(&legacy).unwrap();
        assert_eq!(marker, 0xAA);
        let snap = mapper::State::State11(state);
        for variant in [false, true] {
            let mut dst = bit0_probe_mapper(variant);
            dst.apply_state(&snap);
            assert_eq!(dst.prg_read_byte(0x8000), 0xA1);
            let mapper::State::State11(saved) = dst.get_state() else {
                panic!("expected State11");
            };
            assert_eq!(bincode::serialize(&(saved, marker)).unwrap(), legacy);
            dst.prg_write_byte(0x8000, 0);
            assert_eq!(dst.prg_read_byte(0x8000), if variant { 0xA1 } else { 0x21 });
        }
    }
}
