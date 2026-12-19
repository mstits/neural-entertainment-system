//! AUTHORED STATICALLY 2026-12-18 — must be compiled and run before
//! merging (`cargo test --test mmc3_savestate_trajectory`). Every claim
//! below about the fixture ROM and the MMC3 IRQ behavior was derived
//! from static reading of `mapper4.rs` / `ppu.rs` / `nes.rs`, not from an
//! executed run.
//!
//! Coverage hole this closes: every full-machine save → load → continue
//! trajectory test ran on synthetic NROM (`pool.rs`
//! `savestate_envelope_tests`, `serialize/mod.rs` fixtures). No test
//! drove a banked mapper through the envelope, so a wrong-but-plausible
//! serialized mapper register — e.g. a dropped MMC3 `irq_reload_flag`,
//! or a stale `irq_counter` — could pass the whole suite while forking
//! every real banked-game restore. This file runs an MMC3 (mapper 4)
//! machine through the same envelope round trip with the scanline-IRQ
//! counter live and mid-countdown at the save points, and requires the
//! restored machine to track the unbroken run byte-for-byte.
//!
//! Fixture conventions follow `tests/asm_fuzz_indexed.rs` (synthetic PRG
//! image, `Cartridge::load` + `Nes::new`, no reset call) and pool.rs's
//! envelope tests (`encode_state`/`decode_state`/`apply_decoded`,
//! cycle-locked frame advance at 29781 CPU cycles, per-frame state +
//! framebuffer comparison — here: full RAM bytes, the $4015 status byte,
//! the CPU IRQ line, the whole `nes::State` bincode digest, the OAM-DMA
//! snapshot and the ST1 filter component).
//!
//! How the scanline counter is kept live: the fixture ROM arms the MMC3
//! IRQ (latch 100 via $C000/$C001/$E001), enables rendering with BG
//! pattern table $0000 and sprite table $1000 ($2000 = 8, $2001 = $1E)
//! — the exact `(0x0000, 0x1000)` configuration `ppu.rs`'s scanline
//! heuristic clocks — and its IRQ handler acknowledges ($E000) and
//! re-arms ($E001) on every fire, so the counter is continuously live
//! and, with ~241 clocks/frame against a latch of 100, statistically
//! certain to be mid-countdown at any frame boundary. RAM $11 counts
//! handler invocations, which pins IRQ liveness as a test precondition.

use nes_core::apu::FilterState;
use nes_core::cartridge::Cartridge;
use nes_core::mapper;
use nes_core::nes::Nes;
use nes_core::serialize::{apply_decoded, decode_state, encode_state_with};
use nes_core::sink::{AudioSink, VideoSink};

const CPU_CYCLES_PER_FRAME: usize = 29781;

/// MMC3 scanline-IRQ latch ($C000 write). 100 scanlines ≈ 2.4 IRQs per
/// frame — the handler re-arms, so the counter spends almost all of its
/// time mid-countdown between 1 and 100.
const IRQ_LATCH: u8 = 100;

/// Warm up this many frames (IRQ armed, filters charged, handler live),
/// snapshotting at 10/20/30; each save point then continues 20 frames.
const WARMUP_FRAMES: usize = 30;
const SAVE_POINTS: [usize; 3] = [10, 20, 30];
const CONTINUATION_FRAMES: usize = 20;

/// Fixed input script cycled per frame; the fixture loop latches the
/// controller port into RAM $13 every iteration, so the script has an
/// observable effect on RAM and both machines in a comparison receive
/// identical inputs.
const INPUT_SCRIPT: [u8; 8] = [0x01, 0x00, 0x02, 0x00, 0x04, 0x00, 0x08, 0x80];

struct DiscardSinks;
impl VideoSink for DiscardSinks {
    fn write_frame(&mut self, _: &[u8]) {}
    fn frame_written(&self) -> bool {
        false
    }
    fn pixel_size(&self) -> usize {
        4
    }
}
impl AudioSink for DiscardSinks {
    fn write_sample(&mut self, _: f32) {}
    fn samples_written(&self) -> usize {
        0
    }
}

/// Synthetic 32 KB PRG / mapper-4 (MMC3) iNES image, CHR = 0 → the
/// loader's zeroed 8 KB CHR buffer. All code lives in the fixed last
/// 8 KB bank at $E000 so no bank-switch writes are needed for execution;
/// the bank registers stay at their defaults and the test's coverage
/// target is the IRQ register block, which the program arms explicitly.
///
/// Program (PRG offset 0x6000 == $E000):
///   SEI; pulse 1 on ($4015 = 1) and audible ($4000 = $BF: 75% duty,
///   halt, constant volume 15; period 0 via $4002/$4003) so the mixer
///   filter chain charges through real playback — the ST1 filter
///   component must then travel non-default through the envelope;
///   MMC3 IRQ latch 100 ($C000), reload ($C001), enable ($E001);
///   rendering on ($2000 = 8: BG $0000 / sprites $1000 / NMI off;
///   $2001 = $1E: show BG + sprites); CLI;
///   main loop: INC $10 (free-running counter), LDA $4016 → STA $13
///   (input script → RAM), JMP loop;
///   IRQ handler: INC $11, STA $E000 (acknowledge), STA $E001 (re-arm),
///   RTI; plus an RTI trap for NMI (NMI is off).
fn mmc3_rom() -> Vec<u8> {
    let mut rom = Vec::with_capacity(16 + 32 * 1024);
    rom.extend_from_slice(b"NES\x1a");
    rom.push(2); // PRG = 2 × 16 KB = 32 KB
    rom.push(0); // CHR = 0 → loader pads an 8 KB zeroed CHR buffer
    rom.push(0x40); // flags6: mapper low nibble = 4 (MMC3)
    rom.push(0); // flags7: mapper high nibble = 0
    rom.extend_from_slice(&[0u8; 8]); // header padding 8..=15

    const BASE: usize = 0x6000; // $E000 in the last 8 KB bank
    const LOOP_OFF: usize = 51; // INC $10 (main loop head)
    const IRQ_OFF: usize = 61; // INC $11 (IRQ handler head)
    const NMI_TRAP_OFF: usize = 70; // RTI (NMI trap)

    let code: &[u8] = &[
        0x78, // SEI
        0xA9, 0x01, // LDA #$01
        0x8D, 0x15, 0x40, // STA $4015  — enable pulse 1
        0xA9, 0xBF, // LDA #$BF
        0x8D, 0x00, 0x40, // STA $4000  — duty 75%, halt, volume 15
        0xA9, 0x00, // LDA #$00
        0x8D, 0x02, 0x40, // STA $4002  — pulse timer low
        0x8D, 0x03, 0x40, // STA $4003  — timer high + length load
        0xA9, IRQ_LATCH, // LDA #100
        0x8D, 0x00, 0xC0, // STA $C000  — scanline IRQ latch
        0x8D, 0x01, 0xC0, // STA $C001  — reload the counter now
        0x8D, 0x01, 0xE0, // STA $E001  — enable scanline IRQs
        // $2000/$2001 writes are ignored during PPU warm-up, so wait two
        // vblanks before touching them.
        0x2C, 0x02, 0x20, 0x10, 0xFB, // BIT $2002 ; BPL -5
        0x2C, 0x02, 0x20, 0x10, 0xFB, // BIT $2002 ; BPL -5
        0xA9, 0x08, // LDA #$08
        0x8D, 0x00, 0x20, // STA $2000  — BG $0000 / sprites $1000 / NMI off
        0xA9, 0x1E, // LDA #$1E
        0x8D, 0x01, 0x20, // STA $2001  — rendering on
        0x58, // CLI
        // main loop ($E000 + LOOP_OFF):
        0xE6, 0x10, // INC $10     — free-running CPU counter
        0xAD, 0x16, 0x40, // LDA $4016 — controller port 1
        0x85, 0x13, // STA $13     — input script → RAM
        0x4C, 0x00, 0x00, // JMP loop (operand patched below)
        // IRQ handler ($E000 + IRQ_OFF):
        0xE6, 0x11, // INC $11     — scanline-IRQ tick counter
        0x8D, 0x00, 0xE0, // STA $E000 — acknowledge
        0x8D, 0x01, 0xE0, // STA $E001 — re-arm
        0x40, // RTI
        // NMI trap ($E000 + NMI_TRAP_OFF):
        0x40, // RTI
    ];
    // Self-check the hand-computed offsets before patching vectors:
    // main loop = INC $10 (2) + LDA $4016 (3) + STA $13 (2) + JMP (3).
    assert_eq!(code[LOOP_OFF], 0xE6, "LOOP_OFF must point at INC $10");
    assert_eq!(code[LOOP_OFF + 7], 0x4C, "JMP must sit at LOOP_OFF + 7");
    assert_eq!(code[IRQ_OFF], 0xE6, "IRQ_OFF must point at INC $11");
    assert_eq!(code[NMI_TRAP_OFF], 0x40, "NMI_TRAP_OFF must point at RTI");
    let jmp_loop = 0xE000u16 + LOOP_OFF as u16;
    let mut patched = code.to_vec();
    patched[LOOP_OFF + 8] = (jmp_loop & 0xFF) as u8; // JMP operand low
    patched[LOOP_OFF + 9] = (jmp_loop >> 8) as u8; // JMP operand high

    let mut prg = vec![0u8; 32 * 1024];
    prg[BASE..BASE + patched.len()].copy_from_slice(&patched);

    let n = prg.len();
    let nmi_vec = 0xE000u16 + NMI_TRAP_OFF as u16;
    let irq_vec = 0xE000u16 + IRQ_OFF as u16;
    prg[n - 6] = (nmi_vec & 0xFF) as u8; // NMI low
    prg[n - 5] = (nmi_vec >> 8) as u8; // NMI high
    prg[n - 4] = 0x00; // reset vector low → $E000
    prg[n - 3] = 0xE0; // reset vector high
    prg[n - 2] = (irq_vec & 0xFF) as u8; // IRQ low
    prg[n - 1] = (irq_vec >> 8) as u8; // IRQ high
    rom.extend(prg);
    rom
}

fn mmc3_nes(rom: &[u8]) -> Nes {
    let cart = Cartridge::load(&mut std::io::Cursor::new(rom.to_vec()))
        .expect("synthetic MMC3 ROM should parse");
    assert_eq!(cart.mapper, 4, "fixture must build a mapper-4 cartridge");
    Nes::new(cart)
}

fn input_for(frame: usize) -> u8 {
    INPUT_SCRIPT[frame % INPUT_SCRIPT.len()]
}

/// Cycle-locked frame advance with the frame's input applied first —
/// the same 29781-CPU-cycle lock the pool envelope tests use.
fn advance_one_frame(nes: &mut Nes, input: u8) {
    nes.game_pad_1().set_mask(input);
    let target = nes.cycles + CPU_CYCLES_PER_FRAME;
    let mut video = DiscardSinks;
    let mut audio = DiscardSinks;
    while nes.cycles < target {
        nes.tick(&mut video, &mut audio);
    }
}

/// Per-frame observable state: full RAM bytes, the $4015 status byte
/// (side-effect-free `peek_byte`, so sampling never perturbs the frame
/// IRQ flag) and the CPU IRQ line. Byte-identical across the unbroken
/// run and every restore is the trajectory-equality requirement.
fn frame_signature(nes: &Nes) -> (Vec<u8>, u8, bool) {
    (
        nes.get_state().ram.to_vec(),
        nes.apu.peek_byte(0x4015),
        nes.get_state().cpu.irq_line_low,
    )
}

/// MMC3 IRQ register snapshot out of a decoded blob.
fn mmc3_irq_state(nes_state: &nes_core::nes::State) -> (bool, u8, u8, bool) {
    match &nes_state.mapper {
        mapper::State::State4(s) => {
            (s.irq_enabled, s.irq_counter, s.irq_latch, s.irq_reload_flag)
        }
        _ => panic!("fixture must carry mapper-4 state"),
    }
}

#[test]
fn mmc3_savestate_trajectories_resume_byte_identically() {
    let rom = mmc3_rom();

    // One unbroken source run; snapshots captured at frames 10/20/30 —
    // with a latch of 100 and ~2.4 IRQs/frame, at least one save point
    // lands with the scanline counter mid-countdown (asserted below).
    let mut src = mmc3_nes(&rom);
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut saved_filters: Vec<FilterState> = Vec::new();
    for frame in 0..WARMUP_FRAMES {
        advance_one_frame(&mut src, input_for(frame));
        let after = frame + 1;
        if SAVE_POINTS.contains(&after) {
            // Explicit envelope choice (not `encode_state`) so the test
            // is deterministic regardless of the NES_STATE_V2 knob.
            blobs.push(encode_state_with(&src, true).expect("v6 encode"));
            saved_filters.push(src.apu.get_filter_state());
        }
    }
    assert_eq!(blobs.len(), SAVE_POINTS.len(), "every save point captured");

    // Preconditions, from the decoded blobs themselves: the scanline IRQ
    // is armed with the configured latch, and at least one save point
    // caught the counter mid-countdown. RAM $11 counts handler
    // invocations — it must be well past zero after 30 frames.
    let decoded: Vec<_> = blobs
        .iter()
        .map(|b| decode_state(b).expect("v6 decode"))
        .collect();
    let mut counters = Vec::new();
    for (state, _, _, _) in &decoded {
        let (enabled, counter, latch, _reload) = mmc3_irq_state(state);
        assert!(enabled, "fixture must arm the MMC3 scanline IRQ");
        assert_eq!(latch, IRQ_LATCH, "latch must survive serialization");
        counters.push(counter);
    }
    assert!(
        counters.iter().any(|c| *c >= 1),
        "no save point caught the scanline counter mid-countdown \
         (counters {counters:?}) — statistically impossible with latch \
         {IRQ_LATCH} and ~241 clocks/frame; investigate determinism",
    );
    assert!(
        src.get_state().ram[0x11] > 0,
        "the scanline IRQ handler never ran during warmup — the fixture's \
         IRQ chain is broken and this test would prove nothing",
    );
    assert_ne!(
        saved_filters[0],
        FilterState::default(),
        "the fixture's pulse playback must charge the filter chain so the \
         ST1 component is non-default and its round trip is observable",
    );

    // The divergence harness: for each save point, restore the snapshot
    // into a fresh machine and continue BOTH machines on the same input
    // script, comparing per frame — RAM bytes, $4015, the IRQ line, the
    // whole nes::State digest, the OAM-DMA snapshot and the ST1 filter
    // component.
    for (i, blob) in blobs.iter().enumerate() {
        let save_frame = SAVE_POINTS[i];
        // `src` above has already run past this save point, so the
        // reference is a fresh unbroken run brought up to it.
        let mut src = mmc3_nes(&rom);
        for frame in 0..save_frame {
            advance_one_frame(&mut src, input_for(frame));
        }
        let mut restored = mmc3_nes(&rom);
        let (state, oam_dma, odo, filter) = decode_state(blob).expect("v6 decode");
        // ST1: the v6 filter component arrives intact and is applied —
        // the restored mixer continues the source's filter history.
        assert_eq!(
            filter, saved_filters[i],
            "filter component lost between encode and decode (frame {save_frame})"
        );
        apply_decoded(&mut restored, &state, &oam_dma, &odo, &filter);
        assert_eq!(
            restored.apu.get_filter_state(),
            saved_filters[i],
            "filter accumulators must survive the restore (frame {save_frame})"
        );

        for k in 0..CONTINUATION_FRAMES {
            let frame = save_frame + k;
            advance_one_frame(&mut src, input_for(frame));
            advance_one_frame(&mut restored, input_for(frame));
            assert_eq!(
                frame_signature(&src),
                frame_signature(&restored),
                "banked-mapper trajectory diverged at frame {frame} \
                 (save point {save_frame})",
            );
            assert_eq!(
                bincode::serialize(&src.get_state()).expect("serialize"),
                bincode::serialize(&restored.get_state()).expect("serialize"),
                "nes::State digest diverged at frame {frame} (save point {save_frame})",
            );
            assert_eq!(
                src.oam_dma.get_state(),
                restored.oam_dma.get_state(),
                "OAM-DMA snapshot diverged at frame {frame}",
            );
            assert_eq!(
                src.apu.get_filter_state(),
                restored.apu.get_filter_state(),
                "filter continuity forked at frame {frame}",
            );
        }
    }
}
