//! Regression test: ASM mid-instruction bail must not over-rewind PC
//! (2026-12-18 audit finding A-1), and the PC it commits must be
//! scalar-resumable.
//!
//! ⚠ AUTHORED STATICALLY (2026-12-18, static-analysis session — no
//! compile/run in that session): this file was written without being
//! built or executed. It MUST be run on an aarch64 host before merging:
//!
//!   cargo test -p nes_core --features asm_cpu --test asm_bail_rewind_mmio
//!
//! Scenario: an ASM batch commits prior instructions, then hits an
//! absolute RMW whose handler bails mid-instruction because its target
//! is ≥ $2000 (`INC $2002`, `SLO $2002`). `Lasm_bail_rewind` rewinds PC
//! by the fetched byte count (opcode + 2 operands = 3). Before the
//! 2026-12-18 fix it also fell through to `Lexit_unimpl_opcode`, which
//! subtracted ONE more byte — correct only for the dispatch-table
//! fallback path where NEXT had already advanced PC past the opcode.
//! On the bail path the net rewind was one byte too far, PC landed at
//! opcode-1, `try_step_asm`'s partial-commit path
//! (`exit == Unimpl && cycles_consumed > 0`) wrote that into the live
//! `Cpu`, and the scalar fallback executed the byte BEFORE the RMW as
//! an opcode (here: the `#$05` operand of the preceding LDA immediate,
//! which decodes as ORA zp — a 2-byte desync).

#![cfg(all(target_arch = "aarch64", feature = "asm_cpu"))]

use nes_core::cartridge::Cartridge;
use nes_core::cpu::Cpu;
use nes_core::cpu_asm::try_step_asm;
use nes_core::nes::Nes;
use nes_core::sink::{AudioSink, VideoSink};

struct DiscardSinks;
impl VideoSink for DiscardSinks {
    fn write_frame(&mut self, _: &[u8]) {}
    fn frame_written(&self) -> bool { false }
    fn pixel_size(&self) -> usize { 4 }
}
impl AudioSink for DiscardSinks {
    fn write_sample(&mut self, _: f32) {}
    fn samples_written(&self) -> usize { 0 }
}

/// 32 KB NROM PRG with `code` mapped at $C000 (prg[0x4000..]) and the
/// reset vector pointing at $C000.
fn build_prg(code: &[u8]) -> Vec<u8> {
    let mut prg = vec![0u8; 32 * 1024];
    prg[0x4000..0x4000 + code.len()].copy_from_slice(code);
    let last = prg.len();
    prg[last - 4] = 0x00; // reset vector low  → $C000
    prg[last - 3] = 0xC0; // reset vector high
    prg
}

fn build_rom(code: &[u8]) -> Vec<u8> {
    let mut rom = Vec::with_capacity(16 + 32 * 1024);
    rom.extend_from_slice(b"NES\x1a");
    rom.push(2); // 32 KB PRG
    rom.push(0); // no CHR
    rom.push(0);
    rom.push(0);
    rom.extend_from_slice(&[0u8; 8]);
    rom.extend(build_prg(code));
    rom
}

/// A `LDA #$05` immediately before the RMW: with the bug, the committed
/// PC lands on the `#$05` operand byte, which the scalar decodes as
/// ORA zp (2 bytes) — a PC/ desync the assertions below catch.
const LEDA_THEN: [u8; 2] = [0xA9, 0x05];

/// Run the batch `LDA #$05 ; <rmw>` through `try_step_asm` with no bus
/// (neither prior instruction nor the bail path touches MMIO — the RMW
/// handlers bail on the address classification before any callback).
/// Asserts the partial-commit lands PC on the RMW opcode, NOT one byte
/// before it.
fn assert_partial_commit_pc(rmw: &[u8; 3], label: &str) {
    let mut code = LEDA_THEN.to_vec();
    code.extend_from_slice(rmw);
    // Marker after the RMW so a correct scalar resume has somewhere
    // deterministic to land.
    code.push(0xEA); // NOP
    let prg = build_prg(&code);
    let mut ram = vec![0u8; 2048];

    let mut cpu = Cpu::new();
    let mut st = cpu.get_state();
    st.regs.pc = 0xC000;
    st.regs.sp = 0xFD;
    st.flags = 0x24.into();
    cpu.apply_state(&st);

    let rmw_addr: u16 = 0xC002;
    // bus = None: the batch's only instructions are a RAM/imm load and
    // a classification bail — no MMIO callback fires. try_step_asm is a
    // safe wrapper around the unsafe `nes_cpu_run_block`.
    let result = try_step_asm(
        &mut cpu,
        ram.as_mut_ptr(),
        Some(prg.as_ptr()),
        None,
        100,
    );

    let r = result.expect(
        "batch should exit via the partial-commit path (Unimpl with \
         cycles_consumed > 0), not None",
    );
    assert!(
        r.cycles_consumed > 0,
        "{label}: partial commit requires cycles_consumed > 0, got {}",
        r.cycles_consumed
    );
    assert_eq!(
        r.cycles_consumed, 2,
        "{label}: only the LDA #imm (2 cycles) should be committed"
    );
    // The load-bearing assertion (A-1): PC must be the RMW opcode's own
    // address so the scalar fallback re-executes the full instruction.
    assert_eq!(
        cpu.regs().pc, rmw_addr,
        "{label}: PC must be rewound to the RMW opcode, not opcode-1 \
         (the A-1 double-rewind would land at {:#06X})",
        rmw_addr - 1
    );
    // The committed instruction's register effect is visible.
    assert_eq!(cpu.regs().a, 0x05, "{label}: LDA #$05 must be committed");
}

#[test]
fn bail_rewind_inc_abs_2002_commits_opcode_pc() {
    // EE 02 20 = INC $2002 — ASM `_op_inc_abs` bails on addr ≥ $2000.
    assert_partial_commit_pc(&[0xEE, 0x02, 0x20], "INC $2002");
}

#[test]
fn bail_rewind_slo_abs_2002_commits_opcode_pc() {
    // 0F 02 20 = SLO $2002 (unofficial RMW) — `_op_slo_abs` bails the
    // same way.
    assert_partial_commit_pc(&[0x0F, 0x02, 0x20], "SLO $2002");
}

/// The address `try_step_asm` must commit (the RMW opcode's own) is
/// scalar-resumable: tick the reference core from there and the RMW
/// executes exactly once — PC advances by its 3-byte length and the
/// instruction books its full 6 cycles.
#[test]
fn scalar_resumes_from_committed_pc_and_executes_rmw() {
    let code = [LEDA_THEN.as_slice(), &[0xEE, 0x02, 0x20][..]].concat();
    let rom = build_rom(&code);
    let cart = Cartridge::load(&mut std::io::Cursor::new(rom)).unwrap();
    let mut nes = Nes::new(cart);
    nes.reset();

    // Start the scalar exactly where the fixed ASM bail commits: PC at
    // the INC opcode (0xC002), A = 0x05 from the committed LDA.
    let mut st = nes.cpu_state_for_diff_test();
    st.regs.pc = 0xC002;
    st.regs.a = 0x05;
    st.regs.sp = 0xFD;
    st.flags = 0x24.into();
    st.cycle = 0;
    st.opcode = 0;
    st.stall_cycles = 0;
    st.nmi_pended = false;
    st.nmi_line_low = false;
    st.irq_line_low = false;
    st.active_interrupt = None;
    nes.cpu_apply_state_for_diff_test(&st);

    let mut vs = DiscardSinks;
    let mut aus = DiscardSinks;

    // Tick one full instruction (INC $2002 — 6 cycles) and stop at the
    // next instruction boundary.
    let mut cyc = 0u64;
    loop {
        let completed = nes.tick(&mut vs, &mut aus);
        cyc += 1;
        if completed {
            break;
        }
    }

    assert_eq!(cyc, 6, "INC abs must charge exactly 6 cycles in the scalar");
    assert_eq!(
        nes.cpu_state_for_diff_test().regs.pc, 0xC005,
        "scalar resume from the committed PC must execute the full 3-byte \
         RMW and land on the next opcode"
    );
    // The bug's signature would be a resume from 0xC001 (the #$05
    // operand byte = ORA zp): that path lands at 0xC003 after a 3-cycle
    // ORA — both assertions above fail on it.
}
