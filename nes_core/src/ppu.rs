use crate::mapper::{Mapper, MapperEnum};
use crate::sink::*;

use bit_reverse::ParallelReverse;
use bitflags::bitflags;
use serde_derive::{Deserialize, Serialize};

use std::default::Default;
use std::ops::{Deref, DerefMut};

pub const SCREEN_WIDTH: usize = 256;
pub const SCREEN_HEIGHT: usize = 240;

const CYCLES_PER_SCANLINE: u64 = 341;
/// Total PPU dots in one frame ignoring the odd-frame pre-render skip:
/// 262 scanlines × 341. The authoritative event predictors add the odd
/// skip separately (`next_odd_skip_dot`).
const FRAME_TOTAL_DOTS: u64 = 262 * CYCLES_PER_SCANLINE;

// Rung-0 batchable-fraction instrumentation (feature `ppu_batch_stats`).
// One bit per observable-event class that lands on a visible scanline;
// accumulated into `Ppu::batch_scanline_flags` as the line runs and
// classified into `PpuBatchStats` at the scanline boundary. A visible
// line carrying none of the "blocking" classes is one a scanline-
// granular `advance` (Rung 1/2/3) could fast-forward in closed form.
#[cfg(feature = "ppu_batch_stats")]
mod batch_ev {
    /// Any $2000-$2007 read or write landed mid-line (dot >= 1) — a
    /// slice boundary that splits the scanline. Superset of the
    /// REG_WRITE / STATUS_READ / RENDER_TOGGLE refinements below.
    pub const MMIO: u8 = 1 << 0;
    /// The mid-line MMIO included at least one $2000-$2007 *write*.
    pub const REG_WRITE: u8 = 1 << 1;
    /// The mid-line MMIO included at least one $2002 (PPUSTATUS) read
    /// — the sprite-0 / vblank poll that hands the PPU short slices.
    pub const STATUS_READ: u8 = 1 << 2;
    /// Line began with sprite 0 in range and the sprite-0-hit flag not
    /// yet latched: the hit dot must be found per-dot (exact, no math).
    pub const SPRITE0_PREHIT: u8 = 1 << 3;
    /// SPRITE_OVERFLOW was set during this line's sprite evaluation.
    pub const OVERFLOW: u8 = 1 << 4;
    /// A genuine A12 scanline-IRQ clock fired on this line (mapper
    /// reports `uses_scanline_irq`). Handled by the Rung-3 IRQ horizon,
    /// so it blocks the strict (Rung-1) fraction but not the horizon one.
    pub const A12: u8 = 1 << 5;
    /// A mid-line PPUMASK write toggled rendering on/off (subset of
    /// MMIO; reported for diagnosis of raster-split games).
    pub const RENDER_TOGGLE: u8 = 1 << 6;
    /// A mapper register write ($4018-$FFFF) landed mid-line. Under
    /// skip_render the closed-form advance does no CHR fetch, so this
    /// does NOT block batching — reported for context only.
    pub const MAPPER_WRITE: u8 = 1 << 7;
}

/// Per-visible-scanline event histogram for the event-driven-PPU
/// campaign's Rung-0 measurement (feature `ppu_batch_stats`). Every
/// field accumulates across the frames run since the last
/// `reset_batch_stats`. `lines_batchable_*` are the headline: the
/// count of visible lines a scanline-granular `advance` could
/// fast-forward, under two models — `strict` (Rung 1, A12 lines fall
/// to per-dot) and `with_a12` (Rung 2/3, the A12 clock is emitted from
/// the batch via the IRQ horizon).
#[cfg(feature = "ppu_batch_stats")]
#[derive(Default, Clone, Copy, Debug)]
pub struct PpuBatchStats {
    pub frames: u64,
    pub visible_lines: u64,
    pub lines_mmio: u64,
    pub lines_reg_write: u64,
    pub lines_status_read: u64,
    pub lines_sprite0_prehit: u64,
    pub lines_overflow: u64,
    pub lines_a12: u64,
    pub lines_render_toggle: u64,
    pub lines_mapper_write: u64,
    pub lines_batchable_strict: u64,
    pub lines_batchable_with_a12: u64,
}

const VISIBLE_START_SCANLINE: u16 = 0;
pub const VISIBLE_END_SCANLINE: u16 = 239;
const VBLANK_START_SCANLINE: u16 = 241;
const PRE_RENDER_SCANLINE: u16 = 261;

// Memory-mapped register addresses
const PPUCTRL_ADDRESS: u16 = 0x2000;
const PPUMASK_ADDRESS: u16 = 0x2001;
const PPUSTATUS_ADDRESS: u16 = 0x2002;
const OAMADDR_ADDRESS: u16 = 0x2003;
pub const OAMDATA_ADDRESS: u16 = 0x2004;
const PPUSCROLL_ADDRESS: u16 = 0x2005;
const PPUADDR_ADDRESS: u16 = 0x2006;
const PPUDATA_ADDRESS: u16 = 0x2007;

pub struct Ppu {
    pub cycles: u64,
    regs: Regs,

    // When reading while the VRAM address is in the range 0-$3EFF (i.e., before the palettes),
    // the read will return the contents of an internal read buffer. This internal buffer is
    // updated only when reading PPUDATA, and so is preserved across frames. After the CPU reads
    // and gets the contents of the internal buffer, the PPU will immediately update the internal
    // buffer with the byte at the current VRAM address. Thus, after setting the VRAM address, one
    // should first read this register and discard the result.
    // Reading palette data from $3F00-$3FFF works differently. The palette data is placed
    // immediately on the data bus, and hence no dummy read is required. Reading the palettes still
    // updates the internal buffer though, but the data placed in it is the mirrored nametable data
    // that would appear "underneath" the palette.
    ppu_data_read_buffer: u8,

    // PPU address space
    pub mem: MemMap,

    // Object Attribute Memory
    oam: Oam,

    pub scanline: u16,

    // The cycle that the current scanline started at
    scanline_start_cycle: u64,

    pub frame: u64,

    // --- PPU scroll odometer (wideNES-class; docs/proposals/
    // ODOMETER_CORE_SPEC_2026-08-23.md). Per-line scroll origins are
    // captured at LINE START (after the previous line's dot-257 h-copy,
    // before this line's fetches increment coarse X — sampling at dot
    // 256 as the literature suggests would read a coarse X the fetch
    // pipeline has already advanced ~32 times). The frame's playfield
    // scroll is the MODE over visible lines, which is HUD-immune by
    // construction. Deltas are wrap-aware and accumulate into i64
    // odometers that serialize in the version-3 envelope so Go-Explore
    // restores stay coherent. Scratch arrays are per-frame and never
    // serialized — but the cycle-locked advance (29781 CPU cycles vs
    // ~29780.5 per PPU frame) drifts, so saves routinely land
    // mid-visible-frame with line votes in flight: every restore path
    // (apply_odo_state, and odo_reanchor for payload-less blobs) must
    // clear the scratch rather than assume frame alignment.
    pub odometer_enabled: bool,
    pub odometer_x: i64,
    pub odometer_y: i64,
    // Scene ordinal: bumped on a RENDERED scroll discontinuity (a cut,
    // wipe, or room flip that never blanks). The delta is NOT
    // integrated across a cut — a stage transition must not read as a
    // 512-px walk backwards (measured: Ninja Gaiden's Act-1 boss-room
    // entry aliased to dx=-511 and pinned the search frontier at the
    // cut for 2.5 h). Blank-gap re-anchors (death fades, door loads)
    // do NOT bump the scene: they already re-anchor without
    // integrating, and a respawn is not a new scene.
    pub odometer_scene: u32,
    // Dropped-fold counter: bumped every time a frame folds with fewer
    // than 120 rendered lines (the OTHER re-anchor branch odo_fold_frame
    // has — a blackout, not a cut: stage wipe, level-load blank, death
    // fade). The position delta is never trustworthy here either, but
    // unlike a scene cut there is no discontinuity to measure — only an
    // absence of one. Counting the absences turns that blindness into
    // transition evidence instead of silence (clear_detect.py's
    // scene_cut signal is the first consumer). Never bumped on a
    // rendered fold (n >= 120), scene-cut or otherwise, and never on
    // the first SHORT fold after a savestate restore or an odometer
    // enable — that frame is spliced, not blacked out (see
    // `odo_splice_pending`).
    pub odo_blank: u32,
    odo_prev_modal_x: i32,
    odo_prev_modal_y: i32,
    odo_have_prev: bool,
    // The next fold belongs to a SPLICED frame: a savestate restore (or
    // an odometer enable) landed part-way through it, so the line votes
    // it carries are whatever happened to remain after the splice. Such
    // a frame folds with fewer than 120 lines for a reason that has
    // nothing to do with the picture, and counting it as a blackout
    // fabricates transition evidence out of the observer's own
    // machinery. Measured before this flag existed: the clear detector's
    // differential input-lock probe (two load_state round-trips every
    // 20 frames) bumped odo_blank once per probe, so a scene-cut signal
    // read a null of "+1 blank per probe" instead of the 0 the game
    // actually produced. Runtime-only: it describes the act of
    // restoring, not the restored state, so it is deliberately NOT part
    // of OdoState.
    odo_splice_pending: bool,
    odo_line_x: Vec<i32>,
    odo_line_y: Vec<i32>,
    odo_line_n: usize,
    // Last fold's diagnostics (not serialized): modal origin + how many
    // rendered lines voted. Surfaced to Python for onboarding triage —
    // "flat odometer" splits into no-votes / votes-but-static / mode-
    // capture-bug in one read.
    pub odo_last_mx: i32,
    pub odo_last_my: i32,
    pub odo_last_n: usize,

    frame_buffer: Box<[u8]>,

    // The PPU has an internal data bus that it uses for communication with the CPU.
    // This bus, called _io_db in Visual 2C02 and PPUGenLatch in FCEUX,[1] behaves as an
    // 8-bit dynamic latch due to capacitance of very long traces that run to various parts
    // of the PPU. Writing any value to any PPU port, even to the nominally read-only
    // PPUSTATUS, will fill this latch. Reading any readable port (PPUSTATUS, OAMDATA, or PPUDATA)
    // also fills the latch with the bits read. Reading a nominally "write-only" register returns
    // the latch's current value, as do the unused bits of PPUSTATUS.
    ppu_gen_latch: u8,

    // Registers used during rendering to hold background data
    name_table_byte: u8,
    attribute_table_byte: u8,
    tile_bitmap_byte_lo: u8,
    tile_bitmap_byte_hi: u8,
    // Packed 4-lane background shift registers — pattern_lo,
    // pattern_hi, palette_lo, palette_hi in indices 0..3. Stored as
    // a single `[u16; 4]` so `shift_background_registers` can issue
    // a single NEON `vshl_n_u16` over all four lanes per cycle (the
    // function fires ~272× per visible/pre-render scanline).
    bg_shift: [u16; 4],

    // Registers used during rendering to hold sprite data
    sprite_pattern_shifts_lo: [u8; 8],
    sprite_pattern_shifts_hi: [u8; 8],
    sprite_attribute_latches: [SpriteAttributes; 8],
    sprite_x_counters: [u8; 8],
    sprite_0_on_scanline: bool,

    pub nmi_occurred: bool,
    pub nmi_output: bool,

    // Skip-render fast path. When `true`, render_pixel and clear_pixel
    // bypass the per-pixel color resolution and frame_buffer write,
    // but sprite-0 hit detection still runs (the CPU observes it via
    // PPUSTATUS reads). All cycle-accurate side effects (tile fetches,
    // shift register updates, sprite evaluation, NMI/vblank timing,
    // mapper IRQ A12 ticks) are unchanged.
    //
    // Use case: RL training with frame_skip=N runs the emulator for N
    // frames per agent observation but only needs the FINAL frame
    // rendered. Setting skip_render=true on the first N-1 frames
    // gives a 3-5x speedup with no behavior change visible to either
    // the CPU or the consumer of the final frame.
    //
    // Not part of `State` — transient flag, not part of save snapshots.
    skip_render: bool,

    // Per-scanline tile-fetch buffer for the batched render kernel
    // (`ppu_neon::render_scanline`). Populated at every
    // `load_background_registers` call; consumed at end of each
    // visible scanline once the batched path is wired in. Transient
    // — not serialized.
    //
    // Layout (by the time cycle 256 of a visible scanline fires):
    //   index 0, 1: tiles loaded during cycles 328, 336 of the PREVIOUS
    //              scanline (the two pre-fetch tiles that fine_x scroll
    //              can peek into when rendering the FIRST pixels).
    //   index 2..=33: tiles loaded during cycles 8, 16, ..., 248, 256
    //              of the CURRENT scanline.
    //   index 34, 35: tiles loaded during the prefetch window (cycles
    //              328, 336) of the CURRENT scanline. These are the
    //              first two tiles of the NEXT scanline — carry over
    //              as indices 0, 1 at scanline boundary.
    bg_tile_buffer: [crate::ppu_neon::BgTile; 36],
    // Monotonic counter of `load_background_registers` calls since
    // the last scanline boundary. Used to index `bg_tile_buffer`.
    bg_tile_load_count: u16,

    // Per-scanline sprite snapshot for the batched render kernel.
    // Captured at scanline boundary — right after sprite fetches
    // for the new scanline complete at cycle 320 of the previous
    // one. The live `sprite_pattern_shifts_*` arrays get shifted
    // during rendering (as sprites are drawn), so we need a
    // pre-render snapshot to feed the batched kernel.
    scanline_sprites: [crate::ppu_neon::Sprite; 8],

    // Scratch space for the batched render. When the per-scanline
    // path is fully wired in, this replaces the per-pixel frame
    // buffer writes. Until then it's a diagnostic staging area.
    batched_scanline_buf: [u8; 256],

    // Set true by any palette-RAM write during cycles 1..=256 of the
    // current visible scanline. When true, run_batched_scanline bails
    // (the single end-of-scanline palette snapshot can't reproduce the
    // per-pixel path's live reads). Reset at scanline start.
    batched_scanline_invalid: bool,

    // Per-scanline prediction history: was scanline N clean-rendered
    // (no invalidation) in the PREVIOUS frame? In Replace mode, a
    // clean history entry lets us skip per-pixel framebuffer writes
    // at the START of THIS frame's scanline — the batched kernel at
    // cycle 256 writes the final row. Indexed by scanline number
    // (0..240). A miss means we paid per-pixel cost; a hit skips it
    // entirely (the actual perf win of Batch D).
    //
    // If THIS frame's scanline invalidates (mid-scanline state change
    // we didn't predict), the flag gets flipped to dirty so the NEXT
    // frame falls back to per-pixel for that scanline until several
    // clean frames land.
    clean_scanline_history: [bool; 240],

    // Cached at scanline start: are we skipping per-pixel framebuffer
    // writes on THIS scanline? Set to true only when mode=Replace AND
    // the prior frame's same scanline was clean. render_pixel reads
    // this and short-circuits the color/framebuffer write; sprite-0
    // hit detection still runs (CPU-observable side effect).
    skip_pixel_writes_this_scanline: bool,

    // Runtime mode control for the batched PPU renderer:
    //   * `verify`  — run batched path in parallel with per-cycle
    //                 path, count divergences. No behavior change.
    //   * `replace` — run batched path ONLY; skip per-pixel
    //                 framebuffer writes. Requires `verify` to have
    //                 previously proven parity on the game in use.
    // Both default off; the live pixel writes win. Caller flips on
    // via `set_batched_render_mode`. `scanlines_verified` /
    // `scanlines_diverged` accumulate across frames so a caller
    // can gauge parity confidence before flipping to `replace`.
    batched_render_mode: BatchedRenderMode,
    pub scanlines_verified: u64,
    pub scanlines_diverged: u64,

    // Diagnostic knob: when true, the batched path reverts to the
    // old "broad" invalidation (any $2007 / any CTRL-MASK-SCROLL-ADDR
    // register / any mapper write during visible cycles flips the
    // flag). Used for A/B stats comparison; default is the narrowed
    // ruleset. Gated on `ppu_neon_stats` — unused in release builds.
    #[cfg(feature = "ppu_neon_stats")]
    pub batched_invalidation_broad: bool,

    // Diagnostic counters for the batched PPU renderer. Gated on
    // `ppu_neon_stats` so the default build pays zero cost.
    //
    //   * `batched_scanlines_total`: visible scanlines where the
    //     batched path was asked to run (cycle 256 of scanlines 0..=239,
    //     with mode != Off).
    //   * `batched_scanlines_fallback`: subset of above that fell
    //     back to per-pixel output (invalidation flag set).
    //   * `batched_invalidations_by_source[N]`: which write source
    //     flipped the flag. Indices:
    //       0 = palette RAM write via $2007
    //       1 = nametable/CHR write via $2007 (non-palette)
    //       2 = PPUCTRL/MASK/SCROLL/ADDR mid-scanline write
    //       3 = mapper write ($4018-$FFFF) during render window
    //     Incremented at most once per source per scanline (after the
    //     first invalidation fires on a given source, further writes
    //     from that source don't re-count).
    #[cfg(feature = "ppu_neon_stats")]
    pub batched_scanlines_total: u64,
    #[cfg(feature = "ppu_neon_stats")]
    pub batched_scanlines_fallback: u64,
    #[cfg(feature = "ppu_neon_stats")]
    pub batched_invalidations_by_source: [u64; 4],
    #[cfg(feature = "ppu_neon_stats")]
    batched_source_fired_this_scanline: [bool; 4],

    /// Cached raw pointer to the mapper's static 8 KB CHR window.
    /// Set when the mapper guarantees no runtime CHR banking via
    /// `Mapper::chr_static_ptr()`. Bypasses the per-fetch
    /// `MapperEnum` virtual dispatch on PPU CHR reads (~5M reads/
    /// sec/worker for typical games). `null` when the mapper banks
    /// CHR at runtime (MMC1, MMC3, …); CHR reads then fall back to
    /// the dispatched `mapper.chr_read_byte` path. PPU refreshes
    /// this at every scanline boundary. Placed at the END of the
    /// struct so it lives on its own cache line — earlier attempt
    /// to put it inside MemMap (which sits in the hot read path)
    /// regressed N=12 by ~30% via cache-line layout displacement.
    chr_cache_ptr: *const u8,

    /// Packed snapshot of the four PPUMASK rendering bits used in
    /// the per-pixel hot path: bit 0 = SHOW_BACKGROUND, bit 1 =
    /// SHOW_SPRITES, bit 2 = SHOW_BACKGROUND_LEFT_8, bit 3 =
    /// SHOW_SPRITES_LEFT_8. Cached so that `background_pixel`,
    /// `sprite_pixel_and_index`, and `render_pixel`'s sprite-0
    /// hit check use one byte load + bit-test instead of 4
    /// separate `bitflags::contains` calls per pixel call (8-12
    /// per pixel total, ~5M pixels/sec/worker on full-render
    /// frames). Refreshed in `write_ppu_mask` (only place PPUMASK
    /// changes — via $2001 MMIO write).
    ppu_mask_cache: u8,

    /// Per-pixel palette-index AND mask for the PPUMASK greyscale bit
    /// (bit 0). `0x3F` when greyscale is off (identity — the full 6-bit
    /// index passes through); `0x30` when on (restricts selection to
    /// the grey column $00/$10/$20/$30, matching real PPU behavior).
    /// Applied at the frame-buffer write in `render_pixel` and the
    /// batched scanline copy. Refreshed alongside `ppu_mask_cache`, so
    /// the default (greyscale off) path stays byte-identical.
    grey_mask: u8,

    /// Runtime kill-switch for the refined skip-render idle-HBlank
    /// early-return fast path. Default `true` (the path is active
    /// whenever `skip_render` is also set). Set to `false` to force the
    /// full per-cycle tick body — the exact pre-optimization behaviour —
    /// for A/B measurement, byte-exactness verification, or as a safety
    /// fallback. Never a correctness lever: both settings must produce
    /// byte-identical CPU-observable state.
    refined_skip_render: bool,

    /// Runtime kill-switch for the scanline-granular `advance` fast path
    /// (event-driven-PPU campaign, Rung 1 / Level A). When `true` (and
    /// `skip_render` is active), the Nes CPU-PPU catch-up loops call
    /// `Ppu::advance` in place of a per-cycle `tick_three` loop; it
    /// fast-forwards whole event-free scanlines — vblank / post-render,
    /// forced-blank visible lines, and (when a slice owns a full 341-dot
    /// line) rendering-enabled visible lines — in closed form. Default
    /// mirrors `refined_skip_render`. Never a correctness lever: ON and
    /// OFF must produce byte-identical CPU-observable state. See
    /// `set_ppu_scanline_advance`.
    ppu_scanline_advance: bool,

    /// Rung-0 batchable-fraction accumulator (feature `ppu_batch_stats`).
    /// Cleared by `reset_batch_stats`; read via `batch_stats`.
    #[cfg(feature = "ppu_batch_stats")]
    batch_stats: PpuBatchStats,
    /// Event flags (`batch_ev::*`) set as the current visible scanline
    /// runs; classified + cleared at the scanline boundary.
    #[cfg(feature = "ppu_batch_stats")]
    batch_scanline_flags: u8,

    /// Test-only capture of the PPU dot (`self.cycles`) at which the most
    /// recent `$2002` (PPUSTATUS) read was serviced — the sub-cycle
    /// bus-catch-up landing (event-driven PPU Stage 3). Absent from
    /// production builds (no `Ppu::tick` layout-gate / `ppu::State`
    /// serialization impact) and only written under `#[cfg(test)]`.
    #[cfg(test)]
    pub last_status_read_dot: u64,
}

// SAFETY: chr_cache_ptr aliases memory owned by the same Nes that
// owns this Ppu. The pointer is only dereferenced while the owning
// mapper is held by the same Nes (enforced by Nes ownership). Pool
// workers each own their own Nes which Rayon ships across threads —
// the existing PPU is already required to be Send/Sync.
unsafe impl Send for Ppu {}
unsafe impl Sync for Ppu {}

/// Modes for the batched PPU render path. See `Ppu::batched_render_mode`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum BatchedRenderMode {
    /// Per-pixel rendering only (the historical path). Zero cost
    /// from the batched kernel. The default now because `Replace`
    /// produces visible palette divergence on Contra (mountains
    /// flicker red/purple/green) and similar mapper-CHR-RAM games
    /// where the batched kernel's mid-scanline state tracking drops
    /// attribute-table updates. Flip to `Replace` only when the
    /// trainer explicitly needs the perf win and rendering
    /// correctness is unnecessary (net sees grayscale anyway).
    #[default]
    Off,
    /// Run BOTH the per-pixel and batched paths; compare outputs and
    /// count mismatches. Diagnostic — slower but lets callers prove
    /// parity before committing to `Replace`.
    Verify,
    /// Run the batched path only (no per-pixel framebuffer writes);
    /// keeps per-cycle sprite-0 hit detection. ~+26% single-env on
    /// Contra / Castlevania (CPU-heavy mapper games), ~+3% on Mario
    /// Bros (already PPU-cheap). Per-pixel divergence on games with
    /// mid-scanline raster effects shows up as wrong colors in the
    /// GUI but is acceptable for headless training (net only consumes
    /// downsampled 84×84 grayscale).
    Replace,
}

#[derive(Deserialize, Serialize)]
pub struct State {
    pub cycles: u64,
    pub regs: Regs,
    pub ppu_data_read_buffer: u8,
    pub vram: Vram,
    pub palette_ram: PaletteRam,
    pub oam: Oam,
    pub scanline: u16,
    pub scanline_start_cycle: u64,
    pub frame: u64,
    pub ppu_gen_latch: u8,
    pub name_table_byte: u8,
    pub attribute_table_byte: u8,
    pub tile_bitmap_byte_lo: u8,
    pub tile_bitmap_byte_hi: u8,
    pub background_pattern_shift_lo: u16,
    pub background_pattern_shift_hi: u16,
    pub background_palette_shift_lo: u16,
    pub background_palette_shift_hi: u16,
    pub sprite_pattern_shifts_lo: [u8; 8],
    pub sprite_pattern_shifts_hi: [u8; 8],
    pub sprite_attribute_latches: [SpriteAttributes; 8],
    pub sprite_x_counters: [u8; 8],
    pub sprite_0_on_scanline: bool,
    pub nmi_occurred: bool,
    pub nmi_output: bool,
}

impl Ppu {
    pub fn new() -> Ppu {
        Ppu {
            cycles: 0,
            regs: Regs::new(),
            ppu_data_read_buffer: 0,
            mem: MemMap::new(),
            oam: Oam::new(),
            scanline: 0,
            scanline_start_cycle: 0,
            frame: 0,
            odometer_enabled: false,
            odometer_x: 0,
            odometer_y: 0,
            odometer_scene: 0,
            odo_blank: 0,
            odo_prev_modal_x: 0,
            odo_prev_modal_y: 0,
            odo_have_prev: false,
            odo_splice_pending: false,
            odo_line_x: vec![0; 240],
            odo_line_y: vec![0; 240],
            odo_line_n: 0,
            odo_last_mx: 0,
            odo_last_my: 0,
            odo_last_n: 0,
            frame_buffer: Box::new([0; SCREEN_WIDTH * SCREEN_HEIGHT]),
            ppu_gen_latch: 0,
            name_table_byte: 0,
            attribute_table_byte: 0,
            tile_bitmap_byte_lo: 0,
            tile_bitmap_byte_hi: 0,
            bg_shift: [0; 4],
            sprite_pattern_shifts_lo: [0; 8],
            sprite_pattern_shifts_hi: [0; 8],
            sprite_attribute_latches: [SpriteAttributes(0); 8],
            sprite_x_counters: [0; 8],
            sprite_0_on_scanline: false,
            nmi_occurred: false,
            nmi_output: false,
            skip_render: false,
            bg_tile_buffer: [crate::ppu_neon::BgTile::default(); 36],
            bg_tile_load_count: 0,
            scanline_sprites: [crate::ppu_neon::Sprite::default(); 8],
            batched_scanline_buf: [0u8; 256],
            batched_scanline_invalid: false,
            clean_scanline_history: [false; 240],
            skip_pixel_writes_this_scanline: false,
            batched_render_mode: BatchedRenderMode::default(),
            scanlines_verified: 0,
            scanlines_diverged: 0,
            #[cfg(feature = "ppu_neon_stats")]
            batched_scanlines_total: 0,
            #[cfg(feature = "ppu_neon_stats")]
            batched_scanlines_fallback: 0,
            #[cfg(feature = "ppu_neon_stats")]
            batched_invalidations_by_source: [0; 4],
            #[cfg(feature = "ppu_neon_stats")]
            batched_source_fired_this_scanline: [false; 4],
            #[cfg(feature = "ppu_neon_stats")]
            batched_invalidation_broad: false,
            chr_cache_ptr: core::ptr::null(),
            ppu_mask_cache: 0,
            grey_mask: 0x3F,
            refined_skip_render: true,
            // Default OFF: at bulk=1 the Level-A slices are 3 dots, so
            // per-slice classification runs ~89k times/frame and regresses
            // the 16-worker pool ~28% (PGO A/B 2026-07-15). Rung 2's
            // owed-dots horizon flips the economics; enable via
            // set_ppu_scanline_advance for rung testing until then.
            ppu_scanline_advance: false,
            #[cfg(feature = "ppu_batch_stats")]
            batch_stats: PpuBatchStats::default(),
            #[cfg(feature = "ppu_batch_stats")]
            batch_scanline_flags: 0,
            #[cfg(test)]
            last_status_read_dot: 0,
        }
    }

    /// Snapshot the Rung-0 batchable-fraction histogram accumulated
    /// since the last `reset_batch_stats`. See `PpuBatchStats`.
    #[cfg(feature = "ppu_batch_stats")]
    pub fn batch_stats(&self) -> PpuBatchStats {
        self.batch_stats
    }

    /// Zero the Rung-0 histogram (call after warm-up so the measurement
    /// window covers only steady-state gameplay).
    #[cfg(feature = "ppu_batch_stats")]
    pub fn reset_batch_stats(&mut self) {
        self.batch_stats = PpuBatchStats::default();
        self.batch_scanline_flags = 0;
    }

    /// Record a $2000-$2007 CPU access for the Rung-0 histogram. A
    /// no-op unless it lands mid-visible-line (dot >= 1), where it is a
    /// slice boundary that blocks whole-line batching. Compiles to
    /// nothing without `ppu_batch_stats`.
    #[inline(always)]
    #[allow(unused_variables)]
    fn note_ppu_reg_access(&mut self, address: u16, is_write: bool, value: u8) {
        #[cfg(feature = "ppu_batch_stats")]
        {
            if self.scanline <= VISIBLE_END_SCANLINE && self.scanline_cycle() >= 1 {
                self.batch_scanline_flags |= batch_ev::MMIO;
                let reg = address & 0x2007;
                if is_write {
                    self.batch_scanline_flags |= batch_ev::REG_WRITE;
                    if reg == PPUMASK_ADDRESS {
                        // SHOW_BACKGROUND (1<<3) | SHOW_SPRITES (1<<4).
                        let new_render = value & 0x18 != 0;
                        if new_render != self.rendering_enabled() {
                            self.batch_scanline_flags |= batch_ev::RENDER_TOGGLE;
                        }
                    }
                } else if reg == PPUSTATUS_ADDRESS {
                    self.batch_scanline_flags |= batch_ev::STATUS_READ;
                }
            }
        }
    }

    /// Flag the current visible line as a sprite-0 pre-hit line (must
    /// run per-dot to latch the hit on its true dot) when sprite 0 is
    /// in range and not yet latched. Called at dot 1, after
    /// `sprite_evaluation_init`. Compiles out without `ppu_batch_stats`.
    #[inline(always)]
    fn note_sprite0_prehit(&mut self) {
        #[cfg(feature = "ppu_batch_stats")]
        {
            if self.sprite_0_on_scanline
                && !self.regs.ppu_status.contains(PpuStatus::SPRITE_ZERO_HIT)
            {
                self.batch_scanline_flags |= batch_ev::SPRITE0_PREHIT;
            }
        }
    }

    /// Read a CHR byte ($0000-$1FFF). Uses the cached static-CHR
    /// pointer (refreshed at scanline boundary) when the active
    /// mapper guarantees no runtime banking; otherwise dispatches
    /// through `mapper.chr_read_byte`.
    #[inline(always)]
    fn read_chr_byte(&self, mapper: &mut MapperEnum, address: u16) -> u8 {
        if !self.chr_cache_ptr.is_null() {
            unsafe { *self.chr_cache_ptr.add(address as usize) }
        } else {
            mapper.chr_read_byte(address)
        }
    }

    /// Pack the four hot PPUMASK rendering bits into `ppu_mask_cache`.
    /// Called from PPUMASK ($2001) write handler.
    #[inline(always)]
    fn refresh_ppu_mask_cache(&mut self) {
        let m = self.regs.ppu_mask;
        let mut packed = 0u8;
        if m.contains(PpuMask::SHOW_BACKGROUND)        { packed |= 0b0001; }
        if m.contains(PpuMask::SHOW_SPRITES)           { packed |= 0b0010; }
        if m.contains(PpuMask::SHOW_BACKGROUND_LEFT_8) { packed |= 0b0100; }
        if m.contains(PpuMask::SHOW_SPRITES_LEFT_8)    { packed |= 0b1000; }
        self.ppu_mask_cache = packed;
        // Greyscale (bit 0): AND every output palette index with 0x30
        // to collapse it onto the grey column; identity mask otherwise.
        self.grey_mask = if m.contains(PpuMask::GREYSCALE) { 0x30 } else { 0x3F };
    }

    #[inline(always)] fn cached_show_bg(&self) -> bool         { self.ppu_mask_cache & 0b0001 != 0 }
    #[inline(always)] fn cached_show_sprites(&self) -> bool    { self.ppu_mask_cache & 0b0010 != 0 }
    #[inline(always)] fn cached_show_bg_left8(&self) -> bool   { self.ppu_mask_cache & 0b0100 != 0 }
    #[inline(always)] fn cached_show_sprites_left8(&self) -> bool { self.ppu_mask_cache & 0b1000 != 0 }

    /// Record that an invalidation source fired for the current scanline.
    /// First-fire-wins per source (avoids double-counting repeated writes
    /// from the same source within a single scanline).
    #[inline(always)]
    #[allow(unused_variables)]
    fn note_invalidation_source(&mut self, source: usize) {
        #[cfg(feature = "ppu_neon_stats")]
        {
            if source < self.batched_source_fired_this_scanline.len()
                && !self.batched_source_fired_this_scanline[source]
            {
                self.batched_source_fired_this_scanline[source] = true;
                self.batched_invalidations_by_source[source] =
                    self.batched_invalidations_by_source[source].saturating_add(1);
            }
        }
    }

    /// Toggle the per-frame skip-render fast path. When `true`, the
    /// PPU skips per-pixel color resolution and frame_buffer writes
    /// (massive perf win for RL training with frame_skip>1) but keeps
    /// all CPU-observable side effects intact: sprite-0 hit, NMI,
    /// vblank, shift registers, mapper IRQ A12 ticks.
    pub fn set_skip_render(&mut self, skip: bool) {
        self.skip_render = skip;
    }

    /// Whether the per-frame skip-render fast path is active. Read by the
    /// Nes catch-up loops: `Ppu::advance` batches unobserved render work,
    /// so it is only engaged while `skip_render` is set (the full-render
    /// path must produce pixels per-dot).
    #[inline(always)]
    pub fn is_skip_render(&self) -> bool {
        self.skip_render
    }

    /// Toggle the refined skip-render idle-HBlank early-return fast
    /// path. Default on. Setting `false` restores the exact full
    /// per-cycle tick body; it is a perf/verification knob only and
    /// must never change CPU-observable output. See `refined_skip_render`.
    pub fn set_refined_skip_render(&mut self, on: bool) {
        self.refined_skip_render = on;
    }

    /// Toggle the scanline-granular `advance` fast path (Rung 1 / Level
    /// A). Default on. Setting `false` makes the Nes catch-up loops fall
    /// back to the exact per-cycle `tick_three` path — a perf/verification
    /// knob only that must never change CPU-observable output. See
    /// `ppu_scanline_advance`.
    pub fn set_ppu_scanline_advance(&mut self, on: bool) {
        self.ppu_scanline_advance = on;
    }

    /// Whether the scanline-granular `advance` fast path is armed. Read
    /// by the Nes catch-up loops to decide between `advance` and the
    /// verbatim `tick_three` loop.
    #[inline(always)]
    pub fn scanline_advance_enabled(&self) -> bool {
        self.ppu_scanline_advance
    }

    /// CPU cycles until the PPU vblank-NMI rising edge fires.
    ///
    /// Returns `None` when no NMI is currently pending in the
    /// foreseeable run path:
    ///   * `nmi_output` is false (PPUCTRL bit 7 disabled — the game
    ///     would have to do a $2000 write to enable it, which is
    ///     MMIO and forces an ASM-batch exit anyway).
    ///   * `nmi_occurred` is already true (vblank already fired this
    ///     frame; the rising edge is in the past).
    ///
    /// Otherwise returns `Some(n)` where `n` is the number of CPU
    /// cycles before `set_vblank()` executes (rounded up). Used by
    /// `Nes::step` to cap the ASM bulk budget so the batch ends at
    /// most one instruction past the vblank fire — matching real
    /// 6502 NMI semantics (NMI services at the next instruction
    /// boundary after the rising edge).
    ///
    /// Approximation: ignores the odd-frame pre-render single-cycle
    /// skip (1 PPU cycle / frame, < 1 CPU cycle of error). The
    /// frame total is fixed at 262 * 341 = 89342 PPU cycles.
    pub fn cpu_cycles_until_nmi_fire(&self) -> Option<u64> {
        if !self.nmi_output || self.nmi_occurred {
            return None;
        }
        // PPU position within the frame, ignoring the odd-frame skip.
        let cur_pos = (self.scanline as u64) * CYCLES_PER_SCANLINE
            + self.scanline_cycle();
        // set_vblank() fires inside the tick whose start state has
        // (scanline=241, scanline_cycle=1) — i.e., frame_pos = 82182.
        let target = (VBLANK_START_SCANLINE as u64) * CYCLES_PER_SCANLINE + 1;
        let frame_total = 262u64 * CYCLES_PER_SCANLINE;
        let ppu_cycles_to_fire = if cur_pos <= target {
            target - cur_pos + 1
        } else {
            frame_total - cur_pos + target + 1
        };
        // CPU cycles = ceil(ppu_cycles / 3). At least 1 to allow
        // forward progress when we're sitting on the firing tick.
        Some(((ppu_cycles_to_fire + 2) / 3).max(1))
    }

    pub fn get_state(&self) -> State {
        State {
            cycles: self.cycles,
            regs: self.regs,
            ppu_data_read_buffer: self.ppu_data_read_buffer,
            vram: self.mem.vram.clone(),
            palette_ram: self.mem.palette_ram.clone(),
            oam: self.oam.clone(),
            scanline: self.scanline,
            scanline_start_cycle: self.scanline_start_cycle,
            frame: self.frame,
            ppu_gen_latch: self.ppu_gen_latch,
            name_table_byte: self.name_table_byte,
            attribute_table_byte: self.attribute_table_byte,
            tile_bitmap_byte_lo: self.tile_bitmap_byte_lo,
            tile_bitmap_byte_hi: self.tile_bitmap_byte_hi,
            background_pattern_shift_lo: self.bg_shift[0],
            background_pattern_shift_hi: self.bg_shift[1],
            background_palette_shift_lo: self.bg_shift[2],
            background_palette_shift_hi: self.bg_shift[3],
            sprite_pattern_shifts_lo: self.sprite_pattern_shifts_lo,
            sprite_pattern_shifts_hi: self.sprite_pattern_shifts_hi,
            sprite_attribute_latches: self.sprite_attribute_latches,
            sprite_x_counters: self.sprite_x_counters,
            sprite_0_on_scanline: self.sprite_0_on_scanline,
            nmi_occurred: self.nmi_occurred,
            nmi_output: self.nmi_output,
        }
    }

    pub fn apply_state(&mut self, state: &State) {
        // OPEN ITEM (audit 2026-12-17, batched-render only): the per-fetch
        // pipeline bytes are restored below, but `bg_tile_buffer` /
        // `bg_tile_load_count` (:257-260) are NOT -- a state restored
        // mid-visible-frame (the savestate tests land at 284/600) renders
        // the remainder of that scanline from the DESTINATION's stale
        // buffer, resetting only at the next scanline boundary. CPU-
        // observable state is unaffected, so tapes stay deterministic;
        // the exposure is frame pixels only IF anything reads pixels on
        // the restored partial scanline (rewards/odometer do not today).
        // Close it by serializing both fields -- a State schema change
        // (v6 envelope) plus golden-fixture regeneration, so it stays
        // documented until someone pays for the version bump.
        // Invalidate the CHR fast-path cache: a state restore makes the
        // cartridge free and re-clone its CHR buffer (cartridge.rs:
        // self.chr = state.chr.clone()), so a stale chr_cache_ptr would
        // dangle into freed memory and read_chr_byte would deref it —
        // a use-after-free on EVERY restore (curriculum, Go-Explore,
        // GUI load-state). Null self-heals: read_chr_byte falls back to
        // the mapper until the render path rebuilds the cache from the
        // new allocation. Mirrors nes.rs refreshing cached_prg_asm_ptr.
        self.chr_cache_ptr = core::ptr::null();
        self.cycles = state.cycles;
        self.regs = state.regs;
        self.refresh_ppu_mask_cache();
        self.ppu_data_read_buffer = state.ppu_data_read_buffer;
        self.mem.vram = state.vram.clone();
        self.mem.palette_ram = state.palette_ram.clone();
        self.oam = state.oam.clone();
        self.scanline = state.scanline;
        self.scanline_start_cycle = state.scanline_start_cycle;
        self.frame = state.frame;
        self.ppu_gen_latch = state.ppu_gen_latch;
        self.name_table_byte = state.name_table_byte;
        self.attribute_table_byte = state.attribute_table_byte;
        self.tile_bitmap_byte_lo = state.tile_bitmap_byte_lo;
        self.tile_bitmap_byte_hi = state.tile_bitmap_byte_hi;
        self.bg_shift = [
            state.background_pattern_shift_lo,
            state.background_pattern_shift_hi,
            state.background_palette_shift_lo,
            state.background_palette_shift_hi,
        ];
        self.sprite_pattern_shifts_lo = state.sprite_pattern_shifts_lo;
        self.sprite_pattern_shifts_hi = state.sprite_pattern_shifts_hi;
        self.sprite_attribute_latches = state.sprite_attribute_latches;
        self.sprite_x_counters = state.sprite_x_counters;
        self.sprite_0_on_scanline = state.sprite_0_on_scanline;
        self.nmi_occurred = state.nmi_occurred;
        self.nmi_output = state.nmi_output;
    }

    pub fn reset(&mut self) {
        self.cycles = 0;
        // scanline_cycle() = cycles - scanline_start_cycle is read on
        // the very first post-reset tick (and every tick after). With
        // cycles zeroed and a stale (large) start cycle left behind,
        // that subtraction UNDERFLOWS: a debug build panics on the
        // first tick after a soft reset; in release the wrapped value
        // is >= 340, so tick one force-closes a scanline that never
        // ran and the fresh boot loses one scanline of PPU phase --
        // on every soft reset, silently. Resetting the base with the
        // counter is required internal coherence, not a hardware claim
        // (scanline itself is left alone: hardware does keep its
        // line counter through a reset).
        self.scanline_start_cycle = 0;
        self.frame = 0;
        *self.regs.ppu_ctrl = 0;
        self.regs.ppu_mask = PpuMask::NONE;
        self.regs.ppu_status = PpuStatus::RESET_VALUE;
        self.ppu_data_read_buffer = 0;
        self.ppu_mask_cache = 0;
        self.grey_mask = 0x3F;
    }

    pub fn initialize_nestest(&mut self) {
        self.scanline = 0;
        self.cycles = 21;
    }

    fn read_ppu_status(&mut self) -> u8 {
        // http://wiki.nesdev.com/w/index.php/PPU_scrolling#.242002_read
        #[cfg(test)]
        {
            // Sub-cycle bus-catch-up landing witness (Stage 3): the PPU
            // dot this poll observes. Under `hw_event_ppu` with a
            // non-default read offset this is `cycle_base + offset + 1`
            // instead of the end-of-cycle `cycle_base + 3`.
            self.last_status_read_dot = self.cycles;
        }
        self.regs.w = WriteToggle::FirstWrite;

        let vblank = if self.nmi_occurred { 0x80 } else { 0x00 };
        let status = vblank | (self.regs.ppu_status.bits() & 0x60) | (self.ppu_gen_latch & 0x1F);

        self.nmi_occurred = false;

        status
    }

    fn read_oam_byte(&self) -> u8 {
        // http://wiki.nesdev.com/w/index.php/PPU_sprite_evaluation
        if self.scanline <= VISIBLE_END_SCANLINE {
            let scanline_cycle = self.scanline_cycle();
            if (1..=64).contains(&scanline_cycle) {
                return 0xFF;
            }
        }

        self.oam[self.regs.oam_addr as usize]
    }

    fn write_oam_byte(&mut self, val: u8) {
        // Ignore writes during rendering
        // http://wiki.nesdev.com/w/index.php/PPU_registers#OAM_data_.28.242004.29_.3C.3E_read.2Fwrite
        if self.rendering_enabled() && self.scanline <= VISIBLE_END_SCANLINE {
            return;
        }

        self.oam[self.regs.oam_addr as usize] = val;
        self.regs.oam_addr = self.regs.oam_addr.wrapping_add(1);
    }

    fn write_ppu_ctrl(&mut self, value: u8) {
        // http://wiki.nesdev.com/w/index.php/PPU_scrolling#.242000_write
        self.regs.t = (self.regs.t & 0xF3FF) | ((value as u16 & 0x03) << 10);
        *self.regs.ppu_ctrl = value;

        self.nmi_output = value & 0x80 != 0;
    }

    fn write_ppu_scroll(&mut self, value: u8) {
        match self.regs.w {
            WriteToggle::FirstWrite => {
                // http://wiki.nesdev.com/w/index.php/PPU_scrolling#.242005_first_write_.28w_is_0.29
                self.regs.t = (self.regs.t & 0xFFE0) | (((value as u16) >> 3) & 0x01F);
                self.regs.x = value & 0x07;
                self.regs.w = WriteToggle::SecondWrite;
            }
            WriteToggle::SecondWrite => {
                // http://wiki.nesdev.com/w/index.php/PPU_scrolling#.242005_second_write_.28w_is_1.29
                self.regs.t = (self.regs.t & 0x0C1F)
                    | (((value & 0x07) as u16) << 12)
                    | (((value & 0xF8) as u16) << 2);
                self.regs.w = WriteToggle::FirstWrite;
            }
        }
    }

    fn inc_ppu_addr(&mut self) {
        // http://wiki.nesdev.com/w/index.php/PPU_scrolling#.242007_reads_and_writes
        if self.rendering_enabled()
            && (self.scanline == PRE_RENDER_SCANLINE || self.scanline <= VISIBLE_END_SCANLINE)
        {
            self.inc_coarse_x_with_wrap();
            self.inc_y_with_wrap();
        } else {
            self.regs.v += match self.regs.ppu_ctrl.vram_address_increment() {
                VramAddressIncrement::Add1Across => 1,
                VramAddressIncrement::Add32Down => 32,
            };
        }
    }

    fn write_ppu_addr(&mut self, value: u8) {
        match self.regs.w {
            WriteToggle::FirstWrite => {
                // http://wiki.nesdev.com/w/index.php/PPU_scrolling#.242006_first_write_.28w_is_0.29
                self.regs.t = (self.regs.t & 0x00FF) | ((value as u16 & 0x3F) << 8);
                self.regs.w = WriteToggle::SecondWrite;
            }
            WriteToggle::SecondWrite => {
                // http://wiki.nesdev.com/w/index.php/PPU_scrolling#.242006_second_write_.28w_is_1.29
                // Per spec: v <- t (full 15 bits, including fine Y bit 2
                // at position 14). The previous mask 0x3FFF cleared bit
                // 14 — wrong when a $2005 second write had set fine Y
                // ∈ {4..7}. EXPERIMENT 2026-04-24: changed to 0x7FFF.
                self.regs.t = (self.regs.t & 0xFF00) | (value as u16);
                self.regs.v = self.regs.t & 0x7FFF;
                self.regs.w = WriteToggle::FirstWrite;
            }
        }
    }

    fn read_ppu_data_byte(&mut self, mapper: &mut MapperEnum) -> u8 {
        let address = self.regs.v;

        let data = if address < PaletteRam::START_ADDRESS {
            // Return contents of read buffer before the read.
            let read_buffer = self.ppu_data_read_buffer;
            self.ppu_data_read_buffer = self.mem.read_byte(mapper, address);
            read_buffer
        } else {
            // Palette data is returned immediately, but we need
            // fill read buffer with VRAM hidden by palette.
            self.ppu_data_read_buffer = self.mem.read_byte(mapper, address - 0x1000);
            self.mem.read_byte(mapper, address)
        };

        self.inc_ppu_addr();

        data
    }

    fn write_ppu_data_byte(&mut self, mapper: &mut MapperEnum, val: u8) {
        let address = self.regs.v;
        // $2007 write divergence analysis:
        //
        //   * **Palette RAM writes** ($3F00-$3FFF): the batched
        //     kernel takes a single palette snapshot at cycle 256,
        //     so a mid-scanline palette write causes divergence
        //     against the per-pixel path (which re-reads palette
        //     per pixel). MUST invalidate.
        //   * **Nametable / pattern writes** (<$3F00): both paths
        //     consume BG fetches captured into `bg_tile_buffer` at
        //     fetch-time. A $2007 write plus the rendering-enabled
        //     `inc_coarse_x/y` side effect mutates `regs.v` going
        //     forward — which alters subsequent tile fetches
        //     identically for BOTH paths. No divergence on fetch
        //     output, so no invalidation needed.
        //
        // Narrowed from the previous blanket-invalidation on ANY
        // $2007 write. Typically a 2-5× reduction in fallback rate
        // on CHR-RAM games that stream tile updates via $2007 and
        // occasionally cross scanline boundaries.
        if self.batched_render_mode != BatchedRenderMode::Off
            && self.scanline <= VISIBLE_END_SCANLINE
            && self.scanline_cycle() <= 256
        {
            let is_palette = address >= PaletteRam::START_ADDRESS;
            if is_palette {
                self.batched_scanline_invalid = true;
                self.note_invalidation_source(0);
            } else {
                // Source 1 = non-palette $2007 write during render.
                // Previously invalidated; now absorbed by the batched
                // path. Counter tracks "would-have-fallen-back under
                // the old rule" so the stats report the narrowing win.
                self.note_invalidation_source(1);
                #[cfg(feature = "ppu_neon_stats")]
                {
                    if self.batched_invalidation_broad {
                        self.batched_scanline_invalid = true;
                    }
                }
            }
        }
        self.mem.write_byte(mapper, address, val);
        self.inc_ppu_addr();
    }

    fn is_sprite_at_y_on_scanline(&self, y: u8) -> bool {
        let y = y as u16;
        let height = self.regs.ppu_ctrl.sprite_size().height() as u16;

        y <= self.scanline && self.scanline < y + height
    }

    fn sprite_evaluation_init(&mut self) {
        // F1 (2026-12-18): the OAMADDR decay itself is now implemented --
        // the tick body zeroes `regs.oam_addr` on every dot 257-320 of
        // visible and pre-render scanlines while rendering is enabled
        // (nesdev PPU sprite evaluation; Mesen validation pending). What
        // REMAINS UNIMPLEMENTED is evaluation starting FROM OAMADDR: on
        // hardware sprite evaluation begins at n = OAMADDR / 4 (the
        // common emulator compromise is to always start at n = 0, and
        // that is still what this code does -- `self.oam.n = 0` below) --
        // so a game that pokes $2003/$2004 mid-render still sees an
        // unshifted evaluation window here. oam_addr is written by the
        // $2003 handler (write_ppu_register's OAMADDR_ADDRESS arm), by
        // $2004 auto-increment (write_oam_byte), and now by the decay in
        // the tick body. Exposure of the remaining gap: OAMADDR-abuse
        // games only; the common path is unaffected because OAM DMA
        // writes $2003 = 0 first (nes.rs:1522, also :1666) before the
        // $4014 write. OPEN ITEM -- needs a Mesen-gated oracle (same
        // doctrine as the frame-counter and x=0 items).
        self.oam.secondary_write_index = 0;
        self.oam.n = 0;
        self.oam.m = 0;
        self.sprite_0_on_scanline = self.oam.sprite_0_found;
        self.oam.sprite_0_found = false;
    }

    fn sprite_evaluation_read_byte(&mut self) {
        let index = (self.oam.n * Oam::BYTES_PER_SPRITE) + self.oam.m;
        if index < self.oam.primary.len() {
            self.oam.last_read_byte = self.oam.primary[index];
        }
    }

    fn sprite_evaluation_write_byte(&mut self) {
        // F2 (2026-12-18): sprite-overflow buggy evaluation -- the
        // m-quirk -- IMPLEMENTED per nesdev PPU sprite evaluation;
        // Mesen validation pending. On hardware, after 8 sprites have
        // been found for the scanline, evaluation continues solely to
        // maintain the overflow flag, but the secondary-OAM write that
        // drives the m counter's increment is suppressed on the
        // in-range cycle -- so m fails to advance and the PPU re-reads
        // the same OAM byte on every subsequent cycle. n keeps
        // advancing on out-of-range bytes with the documented 63→0
        // wrap, so the scan can restart on the sprites it already saw.
        // Implemented here as the standard emulator approximation:
        //
        //   * secondary full + in-range byte → SPRITE_OVERFLOW latches
        //     (genuine-9th detection unchanged from the prior clean
        //     scan) and m is NOT incremented -- the scan re-reads the
        //     aliased OAM[n][m] byte until the dot-256 budget ends the
        //     line's evaluation;
        //   * secondary full + out-of-range byte → n advances with the
        //     63→0 wrap (m untouched, so the re-scan reads genuine Y
        //     bytes and can re-latch the flag on an already-copied
        //     sprite, e.g. wrapped-back sprite 0);
        //   * NOT MODELED (deliberate): the deeper byte-phase
        //     misalignment -- on hardware the suppressed write still
        //     advances the evaluation state machine one byte per cycle
        //     after the first aliased read, so tile-index/attribute/X
        //     bytes get evaluated as Y (blargg's sprite_hit /
        //     sprite_overflow test outcomes depend on this); and the
        //     "reads sprite 0's TILE DATA as Y at the 63→0 wrap"
        //     variant (we re-read sprite 0's genuine Y byte). Both need
        //     a Mesen-gated oracle to model faithfully (same doctrine
        //     as the frame-counter and x=0 items; see background_pixel's
        //     OPEN ITEM note).
        if self.oam.n < Oam::PRIMARY_MAX_SPRITES {
            if self.oam.secondary_write_index < Oam::SECONDARY_SIZE {
                self.oam.secondary[self.oam.secondary_write_index] = self.oam.last_read_byte;
                if self.oam.m == 0 && !self.is_sprite_at_y_on_scanline(self.oam.last_read_byte) {
                    self.oam.n += 1;
                } else {
                    if self.oam.n == 0 && self.oam.m == 0 {
                        self.oam.sprite_0_found = true;
                    }
                    self.oam.secondary_write_index += 1;
                    self.oam.m += 1;
                }
            } else {
                // F2 buggy overflow scan (8 sprites already found --
                // m is always 0 entering this branch, because the copy
                // path wraps m to 0 in the same call that fills
                // secondary OAM).
                if self.is_sprite_at_y_on_scanline(self.oam.last_read_byte) {
                    self.regs.ppu_status.set(PpuStatus::SPRITE_OVERFLOW, true);
                    #[cfg(feature = "ppu_batch_stats")]
                    {
                        self.batch_scanline_flags |= batch_ev::OVERFLOW;
                    }
                    // The quirk: m does NOT increment here (the
                    // secondary-OAM write that drives the increment is
                    // suppressed) -- the next read re-fetches this same
                    // byte.
                } else {
                    // Out-of-range: advance n with the documented
                    // 63→0 wrap; m stays put.
                    self.oam.n = (self.oam.n + 1) % Oam::PRIMARY_MAX_SPRITES;
                }
            }

            if self.oam.m == 4 {
                self.oam.m = 0;
                self.oam.n += 1;
            }
        }
    }

    pub fn rendering_enabled(&self) -> bool {
        self.regs.ppu_mask.contains(PpuMask::SHOW_BACKGROUND)
            || self.regs.ppu_mask.contains(PpuMask::SHOW_SPRITES)
    }

    fn current_name_address(&self) -> u16 {
        0x2000 | (self.regs.v & 0x0FFF)
    }

    fn current_attribute_address(&self) -> u16 {
        let v = self.regs.v;
        0x23C0 | (v & 0x0C00) | ((v >> 4) & 0x38) | ((v >> 2) & 0x07)
    }

    fn current_pattern_address(&self) -> u16 {
        let fine_y = (self.regs.v >> 12) & 0x07;
        self.regs.ppu_ctrl.background_pattern_table_address()
            + (self.name_table_byte as u16 * 16 + fine_y)
    }

    #[inline(always)]
    fn fetch_name_table_byte(&mut self, mapper: &mut MapperEnum) {
        self.name_table_byte = self.mem.read_byte(mapper, self.current_name_address());
    }

    #[inline(always)]
    fn fetch_attribute_table_byte(&mut self, mapper: &mut MapperEnum) {
        self.attribute_table_byte = self.mem.read_byte(mapper, self.current_attribute_address());
    }

    #[inline(always)]
    fn fetch_bitmap_byte_lo(&mut self, mapper: &mut MapperEnum) {
        // BG pattern fetch is always in CHR space ($0000-$1FFF), so
        // we can use the cached CHR pointer fast-path directly
        // instead of going through MemMap::read_byte's address
        // classification + mapper enum dispatch.
        let addr = self.current_pattern_address();
        self.tile_bitmap_byte_lo = self.read_chr_byte(mapper, addr);
    }

    #[inline(always)]
    fn fetch_bitmap_byte_hi(&mut self, mapper: &mut MapperEnum) {
        let addr = self.current_pattern_address() + 8;
        self.tile_bitmap_byte_hi = self.read_chr_byte(mapper, addr);
    }

    /// Called at cycle 256 of each visible scanline when the
    /// batched mode is enabled. Computes a full scanline's 256
    /// palette-indexed bytes from the per-scanline bg tile buffer +
    /// sprite snapshot + palette RAM, then either diffs against the
    /// per-pixel framebuffer (Verify) or overwrites the framebuffer
    /// row with the batched output (Replace).
    fn run_batched_scanline(&mut self) {
        let y = self.scanline as usize;
        #[cfg(feature = "ppu_neon_stats")]
        {
            self.batched_scanlines_total =
                self.batched_scanlines_total.saturating_add(1);
            if self.batched_scanline_invalid {
                self.batched_scanlines_fallback =
                    self.batched_scanlines_fallback.saturating_add(1);
            }
        }
        // Mid-scanline state change we detected — skip the batched
        // render and leave the per-pixel framebuffer authoritative.
        // Don't count as "verified" or "diverged": the metric we care
        // about is "if we'd batched this scanline, would it match?".
        // Invalidated scanlines are a perf hit (we paid per-pixel),
        // not a correctness loss.
        if self.batched_scanline_invalid {
            // Flip history so NEXT frame's same scanline won't try to
            // skip per-pixel writes (we'd mis-predict again).
            if y < self.clean_scanline_history.len() {
                self.clean_scanline_history[y] = false;
            }
            // If we DID skip writes earlier this scanline (mis-
            // prediction), the row is stale. In Replace mode we
            // accept the stale row for one frame — the history flip
            // above ensures next frame falls back. This is the
            // trade-off: near-zero perf cost in exchange for rare
            // 1-frame artifacts on mid-scanline-writing games.
            return;
        }
        let cfg = crate::ppu_neon::ScanlineConfig {
            fine_x: self.regs.x,
            show_bg: self.regs.ppu_mask.contains(PpuMask::SHOW_BACKGROUND),
            show_sprites: self.regs.ppu_mask.contains(PpuMask::SHOW_SPRITES),
            show_bg_left8: self.regs.ppu_mask.contains(PpuMask::SHOW_BACKGROUND_LEFT_8),
            show_sprites_left8: self.regs.ppu_mask.contains(PpuMask::SHOW_SPRITES_LEFT_8),
        };
        // Master-disable path: when neither background nor sprites are
        // being rendered, the per-pixel path calls `clear_pixel`, which
        // outputs the $3F00 backdrop color (hardware forced-blank behavior,
        // Mesen-validated). Mirror that here.
        if !cfg.show_bg && !cfg.show_sprites {
            let backdrop = self.mem.palette_ram.read_byte(0x3F00) & 0x3F;
            for px in self.batched_scanline_buf.iter_mut() {
                *px = backdrop;
            }
            let y = self.scanline as usize;
            let row_start = y * SCREEN_WIDTH;
            let row_end = row_start + SCREEN_WIDTH;
            match self.batched_render_mode {
                BatchedRenderMode::Off => unreachable!(),
                BatchedRenderMode::Verify => {
                    let mut diverged = false;
                    for x in 0..SCREEN_WIDTH {
                        if self.frame_buffer[row_start + x]
                            != self.batched_scanline_buf[x]
                        {
                            diverged = true;
                            break;
                        }
                    }
                    self.scanlines_verified = self.scanlines_verified.saturating_add(1);
                    if diverged {
                        self.scanlines_diverged =
                            self.scanlines_diverged.saturating_add(1);
                    }
                }
                BatchedRenderMode::Replace => {
                    self.frame_buffer[row_start..row_end]
                        .copy_from_slice(&self.batched_scanline_buf);
                }
            }
            return;
        }
        // Materialize a 32-byte palette snapshot for the kernel.
        // Previously this was a 32-byte scalar loop calling
        // `PaletteRam::read_byte` on every index — 240 scanlines ×
        // 32 reads = 7680 function calls per frame. Bulk-copy + patch
        // the 4 mirror entries ($3F10/14/18/1C mirror $3F00/04/08/0C)
        // cuts that to one memcpy + 4 stores.
        let mut palette = *self.mem.palette_ram.raw_bytes();
        palette[0x10] = palette[0x00];
        palette[0x14] = palette[0x04];
        palette[0x18] = palette[0x08];
        palette[0x1C] = palette[0x0C];
        let tile_count = self.bg_tile_load_count.min(34) as usize;
        // Fast path: a full 34 tiles were loaded this scanline (the
        // overwhelmingly common case). Hand the kernel a slice of the
        // existing buffer directly — no per-scanline [BgTile; 34]
        // stack alloc + zero-init + copy (previously 272 bytes × 240
        // scanlines = 65 KB/frame of pointless churn).
        //
        // Slow path: fewer than 34 tiles loaded (off-by-one transition
        // frame). Fall back to padding with defaults so the kernel sees
        // at least 33 entries as its assertion requires.
        if tile_count >= 34 {
            crate::ppu_neon::render_scanline(
                &cfg,
                &self.bg_tile_buffer[..34],
                &self.scanline_sprites,
                &palette,
                &mut self.batched_scanline_buf,
            );
        } else {
            let mut padded: [crate::ppu_neon::BgTile; 34] =
                [crate::ppu_neon::BgTile::default(); 34];
            padded[..tile_count].copy_from_slice(&self.bg_tile_buffer[..tile_count]);
            crate::ppu_neon::render_scanline(
                &cfg,
                &padded,
                &self.scanline_sprites,
                &palette,
                &mut self.batched_scanline_buf,
            );
        }

        // Greyscale (PPUMASK bit 0): restrict every rendered pixel to
        // the grey column, mirroring the per-pixel `render_pixel` path
        // so Verify-mode comparison and Replace-mode output both match.
        // No-op when off (grey_mask == 0x3F) → batched output stays
        // byte-identical by default.
        if self.grey_mask != 0x3F {
            for px in self.batched_scanline_buf.iter_mut() {
                *px &= self.grey_mask;
            }
        }

        let row_start = y * SCREEN_WIDTH;
        let row_end = row_start + SCREEN_WIDTH;

        match self.batched_render_mode {
            BatchedRenderMode::Off => unreachable!(),
            BatchedRenderMode::Verify => {
                let mut diverged = false;
                for x in 0..SCREEN_WIDTH {
                    if self.frame_buffer[row_start + x] != self.batched_scanline_buf[x] {
                        diverged = true;
                        break;
                    }
                }
                self.scanlines_verified = self.scanlines_verified.saturating_add(1);
                // Mark clean (for the prediction heuristic — even in
                // Verify mode we track history so Replace mode can
                // start predicting immediately on switch).
                if !diverged && y < self.clean_scanline_history.len() {
                    self.clean_scanline_history[y] = true;
                } else if y < self.clean_scanline_history.len() {
                    self.clean_scanline_history[y] = false;
                }
                if diverged {
                    self.scanlines_diverged = self.scanlines_diverged.saturating_add(1);
                }
            }
            BatchedRenderMode::Replace => {
                self.frame_buffer[row_start..row_end]
                    .copy_from_slice(&self.batched_scanline_buf);
                // Successfully batched — mark this scanline clean so
                // next frame we skip per-pixel writes. Compounds over
                // frames into the actual perf win.
                if y < self.clean_scanline_history.len() {
                    self.clean_scanline_history[y] = true;
                }
            }
        }
    }

    /// Called by SystemBus on mapper PRG-register writes ($4018-$FFFF).
    ///
    /// **Previously** this invalidated the current scanline's
    /// batched path on any mapper write during cycles 0..=256 of a
    /// visible scanline, out of paranoia about mid-render CHR bank
    /// or mirroring swaps.
    ///
    /// **Divergence analysis**: a mapper register write changes
    /// mapper-internal state (CHR bank, mirroring, IRQ counter).
    /// Subsequent BG tile fetches and sprite tile fetches on this
    /// scanline read the new bank/mirror. The per-pixel path feeds
    /// those fetched bytes into its shift registers; the batched
    /// path captures the same fetched bytes into `bg_tile_buffer`
    /// via `load_background_registers`. Both paths produce
    /// identical output for mid-scanline CHR swaps because the
    /// shared fetch point is post-swap for both.
    ///
    /// The only mapper-write side effect that would actually
    /// diverge is an MMC3-style IRQ that mutates CPU-observable
    /// state mid-scanline, which affects sprite-0-hit timing — and
    /// sprite-0-hit runs on the per-pixel path regardless of
    /// batched mode. So the batched FRAME-buffer output is safe.
    ///
    /// Keep the counter bump for diagnostics; drop the actual
    /// invalidation. Stats-off builds pay zero cost.
    pub fn note_mapper_write_during_render(&mut self) {
        #[cfg(feature = "ppu_neon_stats")]
        {
            if self.batched_render_mode != BatchedRenderMode::Off
                && self.scanline <= VISIBLE_END_SCANLINE
                && self.scanline_cycle() <= 256
            {
                self.note_invalidation_source(3);
                if self.batched_invalidation_broad {
                    self.batched_scanline_invalid = true;
                }
            }
        }
        #[cfg(feature = "ppu_batch_stats")]
        {
            if self.scanline <= VISIBLE_END_SCANLINE && self.scanline_cycle() >= 1 {
                self.batch_scanline_flags |= batch_ev::MAPPER_WRITE;
            }
        }
    }

    /// Set the batched-render mode. See `BatchedRenderMode` for the
    /// Off / Verify / Replace semantics. Also resets the parity
    /// counters so callers measure one run at a time.
    pub fn set_batched_render_mode(&mut self, mode: BatchedRenderMode) {
        self.batched_render_mode = mode;
        self.scanlines_verified = 0;
        self.scanlines_diverged = 0;
        // Reset prediction history on mode change — fresh slate so we
        // don't carry stale "clean" flags from a different run.
        self.clean_scanline_history.fill(false);
        self.skip_pixel_writes_this_scanline = false;
        #[cfg(feature = "ppu_neon_stats")]
        {
            self.batched_scanlines_total = 0;
            self.batched_scanlines_fallback = 0;
            self.batched_invalidations_by_source = [0; 4];
            self.batched_source_fired_this_scanline = [false; 4];
        }
    }

    fn load_background_registers(&mut self) {
        self.bg_shift[0] =
            (self.bg_shift[0] & 0xFF00) | (self.tile_bitmap_byte_lo as u16);
        self.bg_shift[1] =
            (self.bg_shift[1] & 0xFF00) | (self.tile_bitmap_byte_hi as u16);

        let palette_shift = ((self.regs.v >> 4) & 0x04) | (self.regs.v & 0x02);
        let palette = ((self.attribute_table_byte >> palette_shift) & 0x03) as u16;

        self.bg_shift[2] = (self.bg_shift[2] & 0xFF00)
            | (if (palette & 0x01) == 0x01 { 0xFF } else { 0x00 });
        self.bg_shift[3] = (self.bg_shift[3] & 0xFF00)
            | (if (palette & 0x02) == 0x02 { 0xFF } else { 0x00 });

        // Capture into the batched-render tile buffer only when the
        // batched path is active. Default Off mode skips entirely —
        // no struct write, no branch, no memory traffic. Matters
        // because load_background_registers fires 34×/scanline ×
        // 240 scanlines × 60 fps × 16 workers = ~7.8M calls/sec.
        if self.batched_render_mode != BatchedRenderMode::Off {
            let idx = self.bg_tile_load_count as usize;
            if idx < self.bg_tile_buffer.len() {
                // Pre-expand the 8 column bytes here (Sprint 11: move
                // the bg_col expansion out of the per-scanline NEON
                // kernel into fetch-time). `cols[k]` is MSB-first —
                // k=0 is bit 7, k=7 is bit 0. This trades zero
                // per-scanline work for an 8-byte write per tile
                // fetch, cutting Replace-mode overhead to a flat
                // memcpy in the kernel.
                let lo = self.tile_bitmap_byte_lo;
                let hi = self.tile_bitmap_byte_hi;
                let pal_shifted = ((palette as u8) & 0x03) << 2;
                let mut cols = [0u8; 8];
                for k in 0..8 {
                    let bit = 7 - k;
                    let p = ((lo >> bit) & 1) | (((hi >> bit) & 1) << 1);
                    cols[k] = if p == 0 { 0 } else { p | pal_shifted };
                }
                self.bg_tile_buffer[idx] = crate::ppu_neon::BgTile { cols };
            }
            self.bg_tile_load_count = self.bg_tile_load_count.saturating_add(1);
        }
    }

    #[inline(always)]
    fn shift_background_registers(&mut self) {
        // 4 u16 lanes, shifted left by 1 every cycle. Fires ~272×
        // per visible/pre-render scanline = ~65k×/full-render frame
        // = ~17M×/sec/worker at 270 fs=4-frames/sec. Single NEON
        // vshl_n_u16 over the 4-lane array beats 4 separate scalar
        // load+shift+store sequences.
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            use std::arch::aarch64::*;
            let p = self.bg_shift.as_mut_ptr();
            let v = vld1_u16(p);
            let shifted = vshl_n_u16::<1>(v);
            vst1_u16(p, shifted);
            return;
        }
        #[allow(unreachable_code)]
        {
            self.bg_shift[0] <<= 1;
            self.bg_shift[1] <<= 1;
            self.bg_shift[2] <<= 1;
            self.bg_shift[3] <<= 1;
        }
    }

    fn fetch_sprite_tile(&mut self, mapper: &mut MapperEnum, sprite_index: usize) {
        // Don't attempt to fetch tiles for empty sprite slots.
        if sprite_index >= self.oam.secondary_write_index / 4 {
            self.sprite_attribute_latches[sprite_index] = SpriteAttributes(0xFF);
            return;
        }

        let index = sprite_index * Oam::BYTES_PER_SPRITE;
        let sprite =
            Sprite::from_oam_bytes(&self.oam.secondary[index..(index + Oam::BYTES_PER_SPRITE)]);

        let size = self.regs.ppu_ctrl.sprite_size();

        let height: u16 = match size {
            SpriteSize::Size8x8 => 8,
            SpriteSize::Size8x16 => 16,
        };
        // Guard the row: `self.scanline - sprite.y` underflows when
        // scanline < sprite.y (e.g. the pre-render scanline with stale
        // secondary OAM), and the flip subtraction below then produces a
        // pattern address far outside CHR space that read_chr_byte would
        // dereference unmasked via a raw pointer (out-of-bounds read). Real
        // evaluated sprites always have row in [0, height), so this early
        // return never fires for them — rendering stays byte-identical.
        let mut row = match self.scanline.checked_sub(sprite.y as u16) {
            Some(r) if r < height => r,
            _ => {
                self.sprite_attribute_latches[sprite_index] = SpriteAttributes(0xFF);
                return;
            }
        };
        let pattern_addr = match size {
            SpriteSize::Size8x8 => {
                if sprite.flip_vertically() {
                    row = 7 - row;
                }

                (sprite.tile_index as u16) * 16
                    + self.regs.ppu_ctrl.sprite_pattern_table_address()
                    + row
            }
            SpriteSize::Size8x16 => {
                if sprite.flip_vertically() {
                    row = 15 - row;
                }

                let table: u16 = if sprite.tile_index & 0x01 == 0 {
                    0x0000
                } else {
                    0x1000
                };
                let mut tile_index = sprite.tile_index & 0xFE;
                if row > 7 {
                    // Jump to second tile
                    tile_index += 1;
                    row -= 8;
                }

                table + (tile_index as u16) * 16 + row
            }
        };
        // Defensive: constrain the fetch to CHR space ($0000-$1FFF) so a
        // malformed address can never index past the cached CHR pointer. The
        // row guard above keeps this in range for real sprites (no-op there).
        let pattern_addr = pattern_addr & 0x1FFF;

        // Sprite pattern fetch is in CHR space; use cached pointer.
        let mut pattern_lo = self.read_chr_byte(mapper, pattern_addr);
        let mut pattern_hi = self.read_chr_byte(mapper, pattern_addr + 8);

        if sprite.flip_horizontally() {
            pattern_lo = pattern_lo.swap_bits();
            pattern_hi = pattern_hi.swap_bits();
        }

        self.sprite_pattern_shifts_lo[sprite_index] = pattern_lo;
        self.sprite_pattern_shifts_hi[sprite_index] = pattern_hi;
        self.sprite_attribute_latches[sprite_index] = sprite.attributes;
        self.sprite_x_counters[sprite_index] = sprite.x;
    }

    #[inline(always)]
    fn update_sprite_rendering_registers(&mut self) {
        // Per-pixel hot loop (called once per visible cycle = 256 ×
        // 240 = 61440 calls/full-render frame). Each lane updates
        // independently, so all 8 sprites can be processed in a
        // single NEON vector op.
        //
        // LLVM auto-vectorizes the scalar branchless form below, but
        // explicit NEON keeps the 3 dependent ops in the same
        // register file across the full sequence, avoiding the load/
        // store-pair bookkeeping the auto-vectorizer emits between
        // statement boundaries.
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            use std::arch::aarch64::*;
            let xc_ptr = self.sprite_x_counters.as_mut_ptr();
            let lo_ptr = self.sprite_pattern_shifts_lo.as_mut_ptr();
            let hi_ptr = self.sprite_pattern_shifts_hi.as_mut_ptr();
            let xc = vld1_u8(xc_ptr);
            let lo = vld1_u8(lo_ptr);
            let hi = vld1_u8(hi_ptr);
            // is_zero[lane] = 0xFF if x_counter==0 else 0x00.
            let is_zero = vceq_u8(xc, vdup_n_u8(0));
            // Counter: subtract 1 unless already zero. Equivalent to
            // saturating_sub(1 - is_zero) in scalar; expressed as
            // qsub of a per-lane amount (0 or 1).
            let sub_amount = vand_u8(vmvn_u8(is_zero), vdup_n_u8(1));
            let new_xc = vqsub_u8(xc, sub_amount);
            // Pattern shifts: shl by 1 when counter just hit zero.
            let shift_amount = vand_u8(is_zero, vdup_n_u8(1));
            let shift_signed = vreinterpret_s8_u8(shift_amount);
            let new_lo = vshl_u8(lo, shift_signed);
            let new_hi = vshl_u8(hi, shift_signed);
            vst1_u8(xc_ptr, new_xc);
            vst1_u8(lo_ptr, new_lo);
            vst1_u8(hi_ptr, new_hi);
            return;
        }
        // Portable scalar fallback (auto-vectorized on most targets).
        #[allow(unreachable_code)]
        for i in 0..8 {
            let c = self.sprite_x_counters[i];
            let is_zero = (c == 0) as u8;
            self.sprite_x_counters[i] = c.saturating_sub(1 - is_zero);
            self.sprite_pattern_shifts_lo[i] <<= is_zero;
            self.sprite_pattern_shifts_hi[i] <<= is_zero;
        }
    }

    #[inline(always)]
    fn color_from_palette_index(&self, index: u8) -> u8 {
        self.mem
            .palette_ram
            .read_byte(PaletteRam::START_ADDRESS | (index & 0x1F) as u16)
    }

    #[inline(always)]
    fn render_pixel(&mut self) {
        // Skip-render fast path: bail before background+sprite pixel
        // extraction when no CPU-observable side effect can fire this
        // pixel. The only side effect the CPU sees from per-pixel work
        // is the SPRITE_ZERO_HIT sticky bit. We can short-circuit when:
        //   * SPRITE_ZERO_HIT is already latched (sticky until vblank
        //     clears it on the pre-render scanline), OR
        //   * sprite 0 isn't on the current scanline (the hit can only
        //     fire on scanlines that contain sprite 0).
        // For SMB-style games, sprite 0 sits on a single HUD scanline
        // (~scanline 31), so 209 of 240 visible scanlines bail
        // immediately — 209 * 256 = 53504 calls saved per skipped
        // frame of background_pixel + sprite_pixel_and_index work.
        if self.skip_render
            && (self.regs.ppu_status.contains(PpuStatus::SPRITE_ZERO_HIT)
                || !self.sprite_0_on_scanline)
        {
            return;
        }
        // Batched-render predicted-clean path: we've committed to
        // emitting this row from the ppu_neon kernel at cycle 256.
        // Only CPU-observable effect of the per-pixel path is the
        // sprite-0-hit latch. If sprite-0 is already latched OR the
        // current scanline doesn't contain sprite 0, we can bail
        // immediately — pure win, no pixel extraction work at all.
        if self.skip_pixel_writes_this_scanline
            && (!self.sprite_0_on_scanline
                || self.regs.ppu_status.contains(PpuStatus::SPRITE_ZERO_HIT))
        {
            return;
        }

        let x = self.scanline_cycle() - 1;
        let y = self.scanline;

        let background_pixel = self.background_pixel(x);
        let (sprite_pixel, sprite_index) = self.sprite_pixel_and_index(x);

        let background_pattern = background_pixel & 0x03;
        let sprite_pattern = sprite_pixel & 0x03;

        // Sprite-0 hit detection runs unconditionally — it sets a
        // PPUSTATUS bit the CPU reads. Even with skip_render on, we
        // need this side effect.
        if background_pattern > 0
            && sprite_pattern > 0
            && self.sprite_0_on_scanline
            && sprite_index == 0
            && self.cached_show_bg()
            && self.cached_show_sprites()
            && !(x < 8
                && (!self.cached_show_bg_left8()
                    || !self.cached_show_sprites_left8()))
            && x < 255
            && !self.regs.ppu_status.contains(PpuStatus::SPRITE_ZERO_HIT)
        {
            self.regs.ppu_status.set(PpuStatus::SPRITE_ZERO_HIT, true);
        }

        // Color resolution + frame_buffer write — pure render work,
        // never observed by CPU. Skip on the fast path.
        // ALSO skip when the batched renderer has committed to writing
        // this scanline's row at cycle 256 (predicted-clean path).
        if self.skip_render || self.skip_pixel_writes_this_scanline {
            return;
        }

        let color = if background_pattern == 0 && sprite_pattern == 0 {
            self.color_from_palette_index(0x00)
        } else if background_pattern == 0 && sprite_pattern > 0 {
            self.color_from_palette_index(sprite_pixel)
        } else if background_pattern > 0 && sprite_pattern == 0 {
            self.color_from_palette_index(background_pixel)
        } else {
            let attrs = self.sprite_attribute_latches[sprite_index];
            match attrs.priority() {
                SpritePriority::InFrontOfBackground => self.color_from_palette_index(sprite_pixel),
                SpritePriority::BehindBackground => self.color_from_palette_index(background_pixel),
            }
        };

        // `grey_mask` is 0x3F normally (identity on the 6-bit index) and
        // 0x30 when PPUMASK greyscale is on (collapses to the grey column).
        self.frame_buffer[(y as usize * SCREEN_WIDTH) + x as usize] = color & self.grey_mask;
    }

    // Set pixel to black.
    #[inline(always)]
    fn clear_pixel(&mut self) {
        if self.skip_render {
            return;
        }
        let x = self.scanline_cycle() - 1;
        let y = self.scanline;
        // Real hardware (and the LaiNES/Mesen oracle) outputs the backdrop
        // color at palette_ram[$3F00] during forced blank, not a hardcoded
        // NES black. Mask to 6 bits like write_pixel. (Mesen-validated.)
        let backdrop = self.mem.palette_ram.read_byte(0x3F00) & 0x3F;
        self.frame_buffer[(y as usize * SCREEN_WIDTH) + x as usize] = backdrop;
    }

    #[inline(always)]
    fn background_pixel(&self, x: u64) -> u8 {
        // OPEN ITEM -- SCALAR/BATCHED x=0 DIVERGENCE (adjudicated
        // 2026-12-17, NOT fixed blind): an adversarial trace of the dot
        // algebra (shift window 2..=257 ∪ 322..=337, loads at dots ≡0
        // mod 8, render BEFORE the dot's shift) concludes this
        // per-pixel path reads the first prefetch tile one dot late --
        // pixel x=0 shows stream column fine_x+1 (duplicating x=1's
        // column) while the batched kernel (ppu_neon::render_scanline,
        // which maps x -> tiles[(x+f)/8].cols[(x+f)%8] off the dot-328
        // tile) shows column fine_x there. The kernel is plausibly the
        // hardware-correct one, but the hardware direction is NOT
        // decidable from code alone -- every oracle this repo uses
        // (nes-py, Mesen lockstep) compares RAM, not pixels, so nothing
        // on disk arbitrates it. The shipped Verify instrument CAN:
        // tolerance_scanlines_diverged=0 would flag the divergence on
        // any left-8-UNMASKED scanline (the tapes' ROMs mask the left
        // 8, which is why the shipped tapes stay green either way).
        // Closing this needs one Verify-mode run with PPUMASK bit 1
        // cleared -- NOT a blind change to the shift window, which
        // would also move every load/shift phase for tiles B..N.
        //
        // RELATED OPEN ITEM: at dot 1 `sprite_0_on_scanline` still
        // holds the PREVIOUS scanline's evaluation result (sprite
        // evaluation init runs after render_pixel in the same tick),
        // so an x=0 sprite-0 hit consults last line's presence against
        // this line's sprite data. A test pins the as-implemented
        // behavior (whole_line_batch_latches_x0_sprite0_hit_from_stale_
        // flag) -- but that proves advance ≡ tick, not tick ≡ hardware.
        // Same close-it-with-a-measurement rule applies.
        // Use packed PPUMASK cache instead of bitflags::contains() —
        // single byte load + bit test vs ldrb + and + cmp per check.
        if !self.cached_show_bg() || x < 8 && !self.cached_show_bg_left8() {
            return 0;
        }

        let fine_x = self.regs.x;

        ((self.bg_shift[0] >> (15 - fine_x)) & 0x01) as u8
            | ((self.bg_shift[1] >> (14 - fine_x)) & 0x02) as u8
            | ((self.bg_shift[2] >> (13 - fine_x)) & 0x04) as u8
            | ((self.bg_shift[3] >> (12 - fine_x)) & 0x08) as u8
    }

    #[inline(always)]
    fn sprite_pixel_and_index(&self, x: u64) -> (u8, usize) {
        if self.scanline == 0
            || !self.cached_show_sprites()
            || x < 8 && !self.cached_show_sprites_left8()
        {
            return (0, 0);
        }

        // Fast path: check all 8 x-counters at once. A packed zero
        // check lets us skip the per-slot iteration entirely when no
        // sprite is active at this column (the ~common case for most
        // of each scanline).
        let xs = u64::from_ne_bytes(self.sprite_x_counters);
        // Byte-wise "is any lane zero" trick: a byte is zero iff
        // (b - 1) & ~b & 0x80 is set, combined across all 8 lanes.
        // See Hacker's Delight §6-1 / Bit Twiddling Hacks "haszero".
        let any_zero = (xs.wrapping_sub(0x0101_0101_0101_0101))
            & !xs
            & 0x8080_8080_8080_8080;
        if any_zero == 0 {
            return (0, 0);
        }

        // Slow path — at least one sprite is active at this column.
        // Compute the candidate pixel for all 8 sprites in parallel
        // via NEON, then find the first lane that's both active
        // (x_counter==0 AND attr!=0xFF) AND has non-transparent
        // pattern bits.
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        unsafe {
            use std::arch::aarch64::*;
            let xc = vld1_u8(self.sprite_x_counters.as_ptr());
            let attrs = vld1_u8(self.sprite_attribute_latches.as_ptr() as *const u8);
            let lo_shifts = vld1_u8(self.sprite_pattern_shifts_lo.as_ptr());
            let hi_shifts = vld1_u8(self.sprite_pattern_shifts_hi.as_ptr());

            // active[lane] = 0xFF if (x_counter == 0) AND (attr != 0xFF).
            let zero = vdup_n_u8(0);
            let ff = vdup_n_u8(0xFF);
            let xc_zero = vceq_u8(xc, zero);
            let attr_ne_ff = vmvn_u8(vceq_u8(attrs, ff));
            let active = vand_u8(xc_zero, attr_ne_ff);

            // pixel[lane] = (lo>>7 & 1) | (hi>>6 & 2) | ((attr & 0x03) << 2 | 0x10).
            // Note: palette() = (raw & 0x03) | 0x04, so
            // (palette() << 2) & 0x1C = ((raw & 0x03) << 2) | 0x10.
            let lo_bit = vshr_n_u8::<7>(lo_shifts);
            let hi_bit = vand_u8(vshr_n_u8::<6>(hi_shifts), vdup_n_u8(2));
            let palette_bits = vorr_u8(
                vshl_n_u8::<2>(vand_u8(attrs, vdup_n_u8(0x03))),
                vdup_n_u8(0x10),
            );
            let pixel = vorr_u8(vorr_u8(lo_bit, hi_bit), palette_bits);

            // interesting[lane] = 0xFF if active AND (pattern bits nonzero).
            let pattern_bits = vand_u8(pixel, vdup_n_u8(0x03));
            let pattern_nonzero = vmvn_u8(vceq_u8(pattern_bits, zero));
            let interesting = vand_u8(active, pattern_nonzero);

            // Find first lane where interesting != 0. Pack to u64
            // (8 lanes × 0xFF or 0x00) and use trailing_zeros / 8.
            let interesting_u64 =
                vget_lane_u64::<0>(vreinterpret_u64_u8(interesting));
            if interesting_u64 == 0 {
                return (0, 0);
            }
            let lane = (interesting_u64.trailing_zeros() / 8) as usize;
            let pixel_bytes: [u8; 8] = core::mem::transmute(pixel);
            return (pixel_bytes[lane], lane);
        }

        // Portable scalar fallback.
        #[allow(unreachable_code)]
        {
            for i in 0..8 {
                if self.sprite_x_counters[i] == 0 && self.sprite_attribute_latches[i].0 != 0xFF
                {
                    let pixel = ((self.sprite_pattern_shifts_lo[i] >> 7) & 0x01)
                        | ((self.sprite_pattern_shifts_hi[i] >> 6) & 0x02)
                        | ((self.sprite_attribute_latches[i].palette() << 2) & 0x1C);

                    if pixel & 0x03 != 0 {
                        return (pixel, i);
                    }
                }
            }
            (0, 0)
        }
    }

    fn inc_coarse_x_with_wrap(&mut self) {
        if (self.regs.v & 0x001F) == 31 {
            self.regs.v &= !0x001F; // course X = 0
            self.regs.v ^= 0x0400; // switch horizontal nametable
        } else {
            self.regs.v += 1;
        }
    }

    fn inc_y_with_wrap(&mut self) {
        if (self.regs.v & 0x7000) != 0x7000 {
            self.regs.v += 0x1000;
        } else {
            self.regs.v &= !0x7000;
            let mut y = (self.regs.v & 0x03E0) >> 5;
            if y == 29 {
                y = 0;
                self.regs.v ^= 0x0800;
            } else if y == 31 {
                y = 0;
            } else {
                y += 1;
            }

            self.regs.v = (self.regs.v & !0x03E0) | (y << 5);
        }
    }

    fn set_vblank(&mut self) {
        self.nmi_occurred = true;
    }

    fn clear_vblank(&mut self) {
        self.nmi_occurred = false;
    }

    pub fn scanline_cycle(&self) -> u64 {
        self.cycles - self.scanline_start_cycle
    }

    /// Run three PPU cycles in one call. There are 3 PPU cycles
    /// per CPU cycle; this saves the per-cycle function-call
    /// overhead (register save/restore, borrow-checker
    /// bookkeeping) when the caller doesn't need per-cycle hooks
    /// in between (the bulk-step path, for example).
    ///
    /// Behaviourally identical to calling `tick` three times.
    #[inline]
    pub fn tick_three<V: VideoSink>(&mut self, mapper: &mut MapperEnum, video_frame_sink: &mut V) {
        self.tick(mapper, video_frame_sink);
        self.tick(mapper, video_frame_sink);
        self.tick(mapper, video_frame_sink);
    }

    // Tried `tick_n(n)` — regressed 55%, see apu.rs for details.
    // Kept `tick_three` because its 3-iteration unroll is PGO-friendly.

    /// Run one PPU cycle. There are 3 PPU cycles per CPU cycle.
    /// Returns whether an NMI should be requested.
    pub fn tick<V: VideoSink>(&mut self, mapper: &mut MapperEnum, video_frame_sink: &mut V) {
        // Vblank-scanline fast-path (scanlines 240..=260). On vblank
        // scanlines the PPU does no rendering work — no BG fetches,
        // no sprite evaluation, no mapper IRQ tick, no per-pixel
        // render. The only CPU-observable side effect is
        // `set_vblank()` at (241, 1). Skipping the rest of the tick
        // body for these 21 scanlines × 341 cycles = 7161 PPU ticks
        // per frame (~8% of all ticks) is pure perf, no correctness
        // risk. Batched-render boundary work is also skipped here
        // because it would be a no-op during vblank — `bg_tile_load
        // _count` and `batched_scanline_invalid` get re-initialized
        // when scanline 261 (pre-render) starts via the main path.
        let scanline = self.scanline;
        if scanline > VISIBLE_END_SCANLINE && scanline < PRE_RENDER_SCANLINE {
            let scanline_cycle = self.scanline_cycle();
            if scanline == VBLANK_START_SCANLINE && scanline_cycle == 1 {
                self.set_vblank();
            }
            self.cycles += 1;
            if scanline_cycle >= CYCLES_PER_SCANLINE - 1 {
                self.scanline_start_cycle = self.cycles;
                self.scanline += 1;
                // Refresh cached CHR pointer at every scanline
                // boundary, including vblank → pre-render (260 →
                // 261). Pre-render does CHR reads via BG fetches.
                self.chr_cache_ptr = mapper.chr_static_ptr().unwrap_or(core::ptr::null());
                // Vblank-scanline transitions never reach pre-render
                // boundary state that batched_render needs, so skip
                // the boundary work entirely — it gets done when we
                // transition into 261 (pre-render) via the main path.
            }
            return;
        }

        // Refined skip-render fast path #1: idle-HBlank early-return.
        // On a VISIBLE scanline (0..=239), dots 258..=320 do NO
        // CPU-observable or PPU-state work EXCEPT (a) sprite tile
        // fetches at dots 264,272,…,320 (multiples of 8), (b) the
        // MMC3 A12 scanline-IRQ trigger at dot 260, and -- since F1
        // (2026-12-18) -- (c) the OAMADDR decay to 0 when rendering is
        // enabled, which the early-return below mirrors. Every other dot in
        // that window only advances the cycle counter: no render_pixel
        // (dot>256), no bg/sprite shift (2..=257 / 322..=337), no bg
        // fetch (1..=256 / 321..=336), no sprite evaluation (1..=256),
        // no scroll copy (dot 257, or pre-render 280..=304). So the
        // whole tick body collapses to `cycles += 1` for those dots.
        //
        // Restricted to VISIBLE scanlines: the pre-render scanline (261)
        // performs the vertical v<-t scroll copy at dots 280..=304 —
        // inside this window and CPU-observable — so it must run the
        // full body. Preserving dot 260 and the multiple-of-8 sprite
        // fetches keeps this byte-exact for A12-IRQ mappers too (the
        // fetch address stream and its cpu-cycle timing are unchanged),
        // so no mapper gate is needed. Only active under `skip_render`
        // (via the runtime kill-switch) so the full-render path — every
        // frame the agent actually sees, and the parity/oracle gates —
        // is byte-identical to the pre-optimization tick.
        if self.refined_skip_render && self.skip_render && scanline <= VISIBLE_END_SCANLINE {
            let dot = self.scanline_cycle();
            if (258..=320).contains(&dot) && dot % 8 != 0 && dot != 260 {
                // F1 (2026-12-18) mirror: with rendering enabled, every
                // dot of 257-320 also decays OAMADDR to 0 (see the
                // sprite-fetch window in the main body) -- that is now a
                // third CPU-observable effect in this window besides the
                // sprite fetches and the dot-260 A12 trigger, so the
                // early-return must perform it too or a CPU $2003/$2004
                // write landing on a skipped dot would strand a stale
                // address up to 7 dots longer than the full body (and
                // than hardware) would. Mesen validation pending.
                if self.rendering_enabled() {
                    self.regs.oam_addr = 0;
                }
                self.cycles += 1;
                return;
            }
        }

        // `skip_render` is a pixel-write fast path, NOT a whole-PPU
        // bypass. The main tick body runs as normal so that sprite-0
        // hit, mapper scanline IRQs, scroll register reloads (v from
        // t at cycle 257 / cycles 280-304), sprite evaluation, and
        // every other CPU-observable PPU side effect fire on their
        // exact cycles. `render_pixel` and `clear_pixel` themselves
        // honor `skip_render` and return early before the
        // frame_buffer write — that's where the perf saving lives.
        //
        // Historical context: an earlier revision delegated
        // immediately to a `tick_skip_render` function here, which
        // bypassed everything except vblank and the scanline
        // counter. That broke every sprite-0-hit-timed game: SMB
        // HUD, Zelda HUD, MMC3 status-bar splits. The CPU runs at
        // full speed across the frame_skip batch, reads $2002 for
        // sprite-0 mid-frame, and without the PPU firing that bit
        // on skipped frames, the CPU took wrong branches and the
        // batch's final "full render" frame had corrupted scroll.
        // See tests/skip_render_parity.rs.

        let scanline_cycle = self.scanline_cycle();

        let on_prerender_scanline = self.scanline == PRE_RENDER_SCANLINE;
        let on_visible_scanline = self.scanline <= VISIBLE_END_SCANLINE;
        let on_visible_cycle = (1..=256).contains(&scanline_cycle);
        // Cache once: the PPUMASK SHOW_BACKGROUND/SHOW_SPRITES bits
        // can only change via a CPU $2001 write, which is MMIO and
        // routes through the bus (outside this tick body). So the
        // value is constant for the duration of one tick and we can
        // hoist the bitflag check + or out of the 3-call hot loop.
        let rendering_enabled = self.rendering_enabled();

        // MMC3-style scanline IRQ hook. Fires once per visible +
        // pre-render scanline on the rising edge of PPU A12, which
        // depends on PPUCTRL pattern-table selection:
        //
        //   * BG=$0000, sprites=$1000 (most common, e.g. SMB3 status
        //     bar split): A12 transitions low→high at cycle 260 when
        //     the first sprite tile pattern fetch starts.
        //   * BG=$1000, sprites=$0000 (e.g. some MM3/Crystalis
        //     scenes): A12 transitions low→high at cycle 324 when
        //     BG fetches resume after the sprite fetch window.
        //   * Both tables same: A12 stays at one level the entire
        //     scanline → no rise → no IRQ tick.
        //
        // Mappers that don't use scanline IRQs have a no-op default.
        if rendering_enabled
            && (on_visible_scanline || on_prerender_scanline)
        {
            let bg = self.regs.ppu_ctrl.background_pattern_table_address();
            let sp = self.regs.ppu_ctrl.sprite_pattern_table_address();
            let trigger_cycle: Option<u64> = match (bg, sp) {
                (0x0000, 0x1000) => Some(260),
                (0x1000, 0x0000) => Some(324),
                _ => None,
            };
            if Some(scanline_cycle) == trigger_cycle {
                mapper.on_scanline_tick();
                #[cfg(feature = "ppu_batch_stats")]
                {
                    // Only a mapper that actually clocks a scanline IRQ
                    // makes this a batching-relevant A12 line; a no-op
                    // `on_scanline_tick` (e.g. NROM with split tables)
                    // does not.
                    if mapper.uses_scanline_irq() {
                        self.batch_scanline_flags |= batch_ev::A12;
                    }
                }
            }

            // F3 (2026-12-18): MMC5-shaped rendered-scanline emit, per
            // the `on_rendered_scanline` trait doc in mapper.rs. Fires
            // ONCE per rendered scanline -- every visible scanline AND
            // the pre-render scanline -- at the FIXED dot 320, the last
            // sprite-tile fetch dot: MMC5 detects rendered scanlines
            // from PPU fetch activity (nesdev MMC5), so the end of the
            // dots-257-320 sprite-fetch window is the point at which a
            // full line's fetches have been observed, wholly
            // independent of the PPUCTRL pattern-table split that gates
            // `on_scanline_tick` above (that heuristic is the F2 freeze
            // bug for MMC5: it goes silent when bg == sp tables or
            // under 8x16 sprites). Mapper5's `on_scanline_tick`
            // forwarder is deleted as of this change, so this is the
            // counter's ONLY clock path -- no double-count. Batched-render
            // exclusion: this emit lives on the per-dot body only; the
            // `advance` batched classes never deliver it, which is
            // sound because Mapper5 has no `chr_static_ptr` and is
            // therefore never batch-skipped (see `mapper_batchable` in
            // `advance`) -- if MMC5 ever gains a static CHR window, the
            // batchable predicate must grow
            // `!uses_rendered_scanline_signal` or the counter will
            // freeze on batched lines. MMC5 lockstep
            // validation pending (no MMC5 tape exists yet -- CPU-
            // observable change for MMC5 games).
            if scanline_cycle == 320 {
                mapper.on_rendered_scanline();
            }
        }

        // Pre-fetch tiles for the next scanline
        let on_bg_prefetch_cycle = (321..=336).contains(&scanline_cycle);
        let on_bg_fetch_cycle = on_visible_cycle || on_bg_prefetch_cycle;

        if on_visible_scanline && on_visible_cycle {
            if rendering_enabled {
                // Scanline-level skip: when Replace mode has committed
                // to emitting this row at cycle 256 AND sprite-0 is
                // either not on this scanline or already latched, the
                // per-pixel call has zero side effects. Bailing here
                // skips 256 call+branch+return dead cycles per such
                // scanline. On a 240-visible-scanline frame this wipes
                // out roughly 61K function calls — the bulk of what
                // render_pixel would have done anyway when the batched
                // path owns output.
                let skip_pixel_call = self.skip_pixel_writes_this_scanline
                    && (!self.sprite_0_on_scanline
                        || self.regs.ppu_status.contains(PpuStatus::SPRITE_ZERO_HIT));
                if !skip_pixel_call {
                    self.render_pixel();
                }
            } else {
                // Set the pixel in the frame buffer to black when not rendering.
                // This fixes an issue with "Wizard's and Warriors", where garbage pixels would
                // remain in the frame buffer right above the status bar.
                self.clear_pixel();
            }
        }

        // End of visible portion of a visible scanline — both bg
        // tile buffer and sprite snapshot have everything the
        // batched kernel needs for THIS scanline's output. Invoke
        // when the caller has asked for Verify / Replace mode.
        if on_visible_scanline
            && scanline_cycle == 256
            && self.batched_render_mode != BatchedRenderMode::Off
            && !self.skip_render
        {
            self.run_batched_scanline();
        }

        // Odometer: sample the line's scroll origin at its first dot,
        // before background fetches advance coarse X.
        if on_visible_scanline && scanline_cycle == 1 {
            self.odo_capture_line();
        }

        if rendering_enabled {
            // Handle backgrounds
            {
                if on_visible_scanline || on_prerender_scanline {
                    if (2..=257).contains(&scanline_cycle)
                        || (322..=337).contains(&scanline_cycle)
                    {
                        self.shift_background_registers();
                    }

                    if on_bg_fetch_cycle {
                        match scanline_cycle % 8 {
                            1 => self.fetch_name_table_byte(mapper),
                            3 => self.fetch_attribute_table_byte(mapper),
                            5 => self.fetch_bitmap_byte_lo(mapper),
                            7 => self.fetch_bitmap_byte_hi(mapper),
                            0 => self.load_background_registers(),
                            _ => (),
                        }
                    }

                    // Unused NT fetches
                    if scanline_cycle == 337 || scanline_cycle == 339 {
                        self.mem.read_byte(mapper, self.current_name_address());
                    }

                    // Increment the effective x scroll coordinate every 8 cycles
                    if on_bg_fetch_cycle && scanline_cycle.is_multiple_of(8) {
                        self.inc_coarse_x_with_wrap();
                    }

                    if scanline_cycle == 256 {
                        self.inc_y_with_wrap();
                    } else if scanline_cycle == 257 {
                        // Copy bits related to horizontal position from t to v
                        self.regs.v = (self.regs.v & !0x041F) | (self.regs.t & 0x041F);
                    }
                }

                if self.scanline == PRE_RENDER_SCANLINE && (280..=304).contains(&scanline_cycle) {
                    // Copy bits related to vertical position from t to v
                    self.regs.v = (self.regs.v & !0x7BE0) | (self.regs.t & 0x7BE0);
                }
            }

            // Handle sprites
            {
                if on_visible_scanline {
                    if on_visible_cycle {
                        self.update_sprite_rendering_registers();
                    }

                    // Sprite evaluation
                    match scanline_cycle {
                        1 => {
                            self.sprite_evaluation_init();
                            self.note_sprite0_prehit();
                        }
                        2..=64 => {
                            if scanline_cycle.is_multiple_of(2) {
                                self.oam.secondary[((scanline_cycle / 2) - 1) as usize] = 0xFF;
                            }
                        }
                        65..=256 => {
                            if scanline_cycle % 2 == 1 {
                                self.sprite_evaluation_read_byte();
                            } else {
                                self.sprite_evaluation_write_byte();
                            }
                        }
                        _ => (),
                    }
                }

                if on_visible_scanline || on_prerender_scanline {
                    // F1 (2026-12-18): OAMADDR decay during rendering --
                    // nesdev PPU sprite evaluation: "OAMADDR is set to 0
                    // during dots 257-320 of the visible and pre-render
                    // scanlines" (rendering-enabled scans only; Mesen
                    // validation pending). Applied on EVERY dot of the
                    // window, not just the fetch dots, so a CPU
                    // $2003/$2004 write landing mid-window is re-cleared
                    // on the next dot exactly as on hardware. Exposure
                    // change: $2004 reads in this window now return
                    // OAM[0]-relative data -- previously the address
                    // persisted through the window (and across the
                    // scanline). Evaluation still starts at n = 0 (see
                    // sprite_evaluation_init): eval-from-OAMADDR remains
                    // an unimplemented, documented open item.
                    if (257..=320).contains(&scanline_cycle) {
                        self.regs.oam_addr = 0;
                    }

                    // Fetch sprite tile data for the _next_ scanline.
                    if (257..=320).contains(&scanline_cycle) && scanline_cycle.is_multiple_of(8) {
                        self.fetch_sprite_tile(mapper, ((scanline_cycle - 264) / 8) as usize);
                    }
                }
            }
        }

        // VBLANK_START set_vblank is handled by the vblank-scanline
        // fast-path at the top of this function. Only PRE_RENDER's
        // clear_vblank lands in the main body, and only at cycle 1.
        // Replace the always-evaluated `match self.scanline` with a
        // single conditional that's almost always false.
        if on_prerender_scanline && scanline_cycle == 1 {
            self.clear_vblank();
            self.regs.ppu_status.set(PpuStatus::SPRITE_OVERFLOW, false);
            self.regs.ppu_status.set(PpuStatus::SPRITE_ZERO_HIT, false);
        }

        self.cycles += 1;

        // End of scanline
        if scanline_cycle >= CYCLES_PER_SCANLINE - 1 ||
            // On pre-render scanline, for odd frames, the cycle at the end of the scanline is skipped
            (rendering_enabled &&
            self.scanline == PRE_RENDER_SCANLINE &&
            scanline_cycle == CYCLES_PER_SCANLINE - 2 &&
            !self.frame.is_multiple_of(2))
        {
            // Rung-0 histogram: classify the finishing scanline (still
            // `self.scanline` here, pre-increment) from its accumulated
            // event flags, then clear for the next line. Visible lines
            // only; vblank lines take the fast path above and pre-render
            // (261) is not counted.
            #[cfg(feature = "ppu_batch_stats")]
            {
                if self.scanline <= VISIBLE_END_SCANLINE {
                    let f = self.batch_scanline_flags;
                    self.batch_stats.visible_lines += 1;
                    if f & batch_ev::MMIO != 0 { self.batch_stats.lines_mmio += 1; }
                    if f & batch_ev::REG_WRITE != 0 { self.batch_stats.lines_reg_write += 1; }
                    if f & batch_ev::STATUS_READ != 0 { self.batch_stats.lines_status_read += 1; }
                    if f & batch_ev::SPRITE0_PREHIT != 0 { self.batch_stats.lines_sprite0_prehit += 1; }
                    if f & batch_ev::OVERFLOW != 0 { self.batch_stats.lines_overflow += 1; }
                    if f & batch_ev::A12 != 0 { self.batch_stats.lines_a12 += 1; }
                    if f & batch_ev::RENDER_TOGGLE != 0 { self.batch_stats.lines_render_toggle += 1; }
                    if f & batch_ev::MAPPER_WRITE != 0 { self.batch_stats.lines_mapper_write += 1; }
                    // Blocking sets: `strict` = Rung-1 (A12 falls to
                    // per-dot); `with_a12` = Rung-2/3 (A12 clock emitted
                    // from the batch). Mapper writes never block under
                    // skip_render (no CHR fetch in the closed form).
                    const STRICT: u8 =
                        batch_ev::MMIO | batch_ev::SPRITE0_PREHIT | batch_ev::OVERFLOW | batch_ev::A12;
                    const WITH_A12: u8 =
                        batch_ev::MMIO | batch_ev::SPRITE0_PREHIT | batch_ev::OVERFLOW;
                    if f & STRICT == 0 { self.batch_stats.lines_batchable_strict += 1; }
                    if f & WITH_A12 == 0 { self.batch_stats.lines_batchable_with_a12 += 1; }
                }
                self.batch_scanline_flags = 0;
            }
            self.scanline_start_cycle = self.cycles;
            self.scanline += 1;
            // Refresh cached CHR pointer at every scanline boundary.
            // For static-CHR mappers (NROM, etc.) the pointer never
            // changes; refresh is a single Option-unwrap. For
            // banked-CHR mappers (MMC1, MMC3) the trait method
            // returns None and reads fall back to enum dispatch.
            self.chr_cache_ptr = mapper.chr_static_ptr().unwrap_or(core::ptr::null());
            // End of frame: scanline only changes here, so the
            // overflow check belongs in the same branch — fires once
            // per scanline transition (262×/frame) instead of once
            // per PPU tick (89342×/frame).
            if self.scanline > PRE_RENDER_SCANLINE {
                // Color-emphasis (PPUMASK bits 5-7): carry the 3 bits
                // alongside the frame buffer so the sink can tint via
                // its 512-entry LUT. bit5=red→0x01, bit6=green→0x02,
                // bit7=blue→0x04. Emphasis 0 is the byte-identical
                // default path.
                let emphasis = (self.regs.ppu_mask.bits() >> 5) & 0x07;
                video_frame_sink.set_emphasis(emphasis);
                video_frame_sink.write_frame(&self.frame_buffer);
                self.scanline = VISIBLE_START_SCANLINE;
                self.frame += 1;
                self.odo_fold_frame();
                #[cfg(feature = "ppu_batch_stats")]
                {
                    self.batch_stats.frames += 1;
                }
                // Clear skip_render so the first cycles of the new frame
                // always render. Bulk-step CPU paths (try_bulk_step,
                // cpu_asm) tick the PPU in batches that can cross a frame
                // boundary; without this reset, the overshoot ticks into
                // the new frame keep the outgoing frame's skip_render
                // value. On a skip→full transition (frame_skip>1, last
                // frame of the batch) that leaves the new frame's first
                // ~50-100 scanline-0 pixels unrendered — they retain
                // whatever frame_buffer content was there from the last
                // full-render frame, producing ~50-68 px of row-0 drift
                // vs frame_skip=1. Callers always set skip_render before
                // each advance_one_frame, so forcing it off at the frame
                // boundary is semantically safe: the tiny prefix that
                // renders without the skip optimization costs ~50-100
                // pixel writes per frame (0.1% of per-frame work) and
                // guarantees correct output.
                self.skip_render = false;
            }
            // Batched-render scanline boundary work. Gated on mode
            // != Off so the default path stays zero-cost:
            //   * Rollover prefetch tiles (cycles 328/336 → [0]/[1]).
            //   * Reset load counter + invalidation flag.
            //   * Predict per-scanline skip-per-pixel from history.
            //   * Snapshot sprite state for the new scanline.
            // This block fires once per scanline transition ×
            // 262 scanlines × 60 fps × 16 workers ≈ 250k times/sec,
            // so skipping it in Off mode is a real win.
            if self.batched_render_mode != BatchedRenderMode::Off {
                if self.bg_tile_load_count >= 36 {
                    self.bg_tile_buffer[0] = self.bg_tile_buffer[34];
                    self.bg_tile_buffer[1] = self.bg_tile_buffer[35];
                }
                self.bg_tile_load_count = 2;
                self.batched_scanline_invalid = false;
                #[cfg(feature = "ppu_neon_stats")]
                {
                    self.batched_source_fired_this_scanline = [false; 4];
                }
                self.skip_pixel_writes_this_scanline = matches!(
                    self.batched_render_mode,
                    BatchedRenderMode::Replace,
                ) && (self.scanline as usize) < self.clean_scanline_history.len()
                    && self.clean_scanline_history[self.scanline as usize];
                // P7 FIX 2026-12-18: suppress sprite lanes when the
                // snapshot targets scanline 0. This snapshot runs at
                // every scanline boundary in batched mode, so at the
                // 261→0 frame boundary its lanes describe the sprites
                // FETCHED during the pre-render line -- including
                // sprites with Y in [246,255] that the fetch-time row
                // guard (update_sprite_rendering_registers'
                // `scanline - sprite.y < height` early return) evaluated
                // as in-range on scanline 261 (261-255=6 < 8 in 8x8
                // mode; 261-246=15 < 16 in 8x16). The per-pixel path
                // never paints those: `sprite_pixel_and_index` bails on
                // scanline 0 (ppu.rs:~1739, the `self.scanline == 0`
                // early return -- intended hardware behavior: the
                // pre-render line's sprite fetch results are not
                // rendered). The batched kernel (ppu_neon::render_
                // scanline) is scanline-agnostic and reads these lanes
                // with no scanline-0 suppression, so without this it
                // painted sprites on scanline 0 where the scalar path
                // shows backdrop. Scanline-0 pixel-only divergence,
                // batched path only: the kernel never touches
                // ppu_status, and sprite-0 hit detection stays scalar
                // (ppu_neon.rs:~114-118). Mirroring the scalar bail
                // here -- in the snapshot builder, not inside the
                // kernel -- keeps the kernel pure and fixes both the
                // scalar and NEON specializations at once.
                let snapshot_targets_scanline_0 = self.scanline == 0;
                for i in 0..8 {
                    let attr = self.sprite_attribute_latches[i];
                    let in_front = matches!(
                        attr.priority(),
                        SpritePriority::InFrontOfBackground,
                    );
                    self.scanline_sprites[i] = crate::ppu_neon::Sprite {
                        x: self.sprite_x_counters[i],
                        pattern_lo: self.sprite_pattern_shifts_lo[i],
                        pattern_hi: self.sprite_pattern_shifts_hi[i],
                        palette: attr.palette(),
                        in_front,
                        oam_index: i as u8,
                        active: attr.0 != 0xFF && !snapshot_targets_scanline_0,
                    };
                }
            }
        }
    }

    // ===================================================================
    // Event-driven-PPU campaign — Rung 1 / Level A: scanline-granular
    // `advance`. These functions are the ON-path fast-forward; `tick`
    // and `tick_three` above are UNCHANGED (they remain the full-render
    // path, the per-dot reference the fallback delegates to, and the
    // parity oracle). All logic here lives in separate `#[inline(never)]`
    // symbols so the layout gate's `Ppu::tick` fingerprint is untouched.
    //
    // Design (see docs/proposals/ppu_event_driven_catchup.md §3, §8):
    // `advance` reproduces every CPU-observable scanline-boundary side
    // effect the per-dot body would — the `v` scroll register, sprite
    // evaluation + secondary OAM (including the overflow flag), the
    // vblank/NMI edge, and the counters — while DELIBERATELY skipping the
    // render pipeline (pixel output, BG/sprite CHR fetches, and the
    // shift/latch registers those feed) that `skip_render` already
    // discards. Those pipeline registers are read only by `render_pixel`;
    // under `skip_render` no CPU-observable state depends on them, so
    // `advance` is observably identical to — though NOT bitwise identical
    // in those unobserved intermediates to — an equivalent run of `tick`.
    // ===================================================================

    /// Fast-forward the PPU by `dots` cycles (always a multiple of 3;
    /// callers pass `cpu_cycles * 3`). Batches whole event-free scanlines
    /// in closed form; delegates any line that could carry an observable
    /// event to the reference per-dot `tick`. Observably identical to
    /// `(dots / 3)` calls to `tick_three`.
    #[inline(never)]
    pub fn advance<V: VideoSink>(
        &mut self,
        dots: u64,
        mapper: &mut MapperEnum,
        video_frame_sink: &mut V,
    ) {
        // Level-A mapper gate. Skipping a batched line's CHR fetches is
        // observable only when the mapper (a) latches banks off a CHR
        // read (MMC2/MMC4) or (b) clocks an A12 scanline IRQ (MMC3/MMC5)
        // whose per-scanline tick must land on its exact dot. A mapper
        // that exposes a STATIC CHR window cannot do (a) — the per-dot
        // path itself reads through the cached pointer and never calls
        // `chr_read_byte` — and `!uses_scanline_irq()` rules out (b).
        // Both are conservative over-approximations of "must run per-dot":
        // any excluded mapper simply runs the verbatim reference loop, at
        // no fidelity cost. (`chr_static_ptr()` reflects the mapper's
        // CURRENT banking, re-queried every call, so an MMC1 that toggles
        // its static window mid-run is always classified correctly.)
        let mapper_batchable =
            mapper.chr_static_ptr().is_some() && !mapper.uses_scanline_irq();
        // `advance` is a skip-render fast path: its closed forms omit the
        // pixel writes (`render_pixel` / `clear_pixel`) that the
        // full-render path performs, so it must never batch while
        // `skip_render` is off. Under full render — or a non-batchable
        // mapper — run the byte-identical reference loop instead (exactly
        // what the caller would otherwise run; `dots` is a multiple of 3).
        if !self.skip_render || !mapper_batchable {
            for _ in 0..(dots / 3) {
                self.tick_three(mapper, video_frame_sink);
            }
            return;
        }

        // `rendering_enabled()` is constant across the whole call: it can
        // change only via a $2001 MMIO write, which is a slice boundary
        // and never lands inside a catch-up `advance`.
        let rendering = self.rendering_enabled();

        let mut remaining = dots;
        while remaining > 0 {
            let dot = self.scanline_cycle();
            let line = self.scanline;
            // Every line `advance` is allowed to batch is a full-length
            // 341-dot line (the pre-render line — the only 340-dot line,
            // on odd frames — is always delegated below), so the dots
            // left on the current line is `341 - dot`.
            let line_span = CYCLES_PER_SCANLINE - dot;
            let span = remaining.min(line_span);

            // Class 1 — pure-counter lines: post-render (240) and vblank
            // (242..=260), plus forced-blank visible lines (rendering
            // off). The per-dot body does nothing here but `cycles += 1`
            // (clear_pixel is a no-op under skip_render, and the vblank
            // fast path already collapses to the counter). Batch ANY
            // span, partial or whole. Line 241 (set_vblank) and 261
            // (clear_vblank + flag clears + vertical v<-t copy + prefetch
            // + odd-frame skip + frame boundary) are NOT counter lines —
            // they fall through to the exact per-dot body.
            let counter_line = line == VISIBLE_END_SCANLINE + 1
                || (line > VBLANK_START_SCANLINE && line < PRE_RENDER_SCANLINE)
                || (line <= VISIBLE_END_SCANLINE && !rendering);
            if counter_line {
                self.cycles += span;
                if span == line_span {
                    self.scanline_boundary_advance(mapper);
                }
                remaining -= span;
                continue;
            }

            // Class 2 — a whole rendering-enabled visible line owned from
            // dot 0 with no observable event. TWO sprite-0 flags gate the
            // batch, because the per-dot eval pipeline is split at dot 1:
            //   * `oam.sprite_0_found` — the prior line's evaluation
            //     result, i.e. "sprite 0 is on THIS line". Dot 1's
            //     `sprite_evaluation_init` publishes it into
            //     `sprite_0_on_scanline`, so it gates `render_pixel` for
            //     x = 1..=255.
            //   * `sprite_0_on_scanline` — at dot 0 this still holds the
            //     line-BEFORE-LAST's evaluation. The x = 0 pixel's
            //     `render_pixel` runs BEFORE dot 1's init swap and
            //     consults THIS flag, so an x=0 hit can latch off it
            //     even when `sprite_0_found` is false (regression test:
            //     `whole_line_batch_latches_x0_sprite0_hit_from_stale_flag`).
            // If either flag is set and the hit is not already latched,
            // the line must run per-dot so `render_pixel` latches the hit
            // on its true dot (conservative — over-approximates, batching
            // only lines that provably carry no sprite-0 hit at ANY dot,
            // x = 0 included).
            if dot == 0
                && span == CYCLES_PER_SCANLINE
                && line <= VISIBLE_END_SCANLINE
                && rendering
                && ((!self.oam.sprite_0_found && !self.sprite_0_on_scanline)
                    || self.regs.ppu_status.contains(PpuStatus::SPRITE_ZERO_HIT))
            {
                self.step_whole_visible_scanline(mapper);
                remaining -= CYCLES_PER_SCANLINE;
                continue;
            }

            // Fallback — the reference per-dot body for this span. Covers
            // line 241, the pre-render line 261, sprite-0 pre-hit lines,
            // and any partial rendering-enabled visible span (dot != 0,
            // or a slice too short to own the whole line — the common case
            // for bulk<=64 mappers, where no slice owns a full 341-dot
            // line). Drive it in `tick_three` chunks so this reference
            // path keeps the exact PGO-friendly 3-tick unroll the original
            // catch-up loop used (`tick_three == 3 x tick` byte-for-byte),
            // then finish the <3 remainder per-dot. Each tick self-syncs
            // the scanline/frame counters (incl. the odd-frame pre-render
            // dot skip), so the chunked loop is exact even across a line
            // boundary.
            let mut left = span;
            while left >= 3 {
                self.tick_three(mapper, video_frame_sink);
                left -= 3;
            }
            for _ in 0..left {
                self.tick(mapper, video_frame_sink);
            }
            remaining -= span;
        }
    }

    /// Advance the scanline counter across a batched line boundary,
    /// matching the per-dot body's end-of-line bookkeeping for the lines
    /// `advance` batches (vblank / post-render / forced-blank visible /
    /// rendering-enabled visible). Those never cross the frame boundary
    /// (that happens only at pre-render 261 -> 0, which is always
    /// delegated per-dot), so no `write_frame` / frame++ / skip_render
    /// reset is needed here.
    #[inline(always)]
    fn scanline_boundary_advance(&mut self, mapper: &mut MapperEnum) {
        self.scanline_start_cycle = self.cycles;
        self.scanline += 1;
        self.chr_cache_ptr = mapper.chr_static_ptr().unwrap_or(core::ptr::null());
    }

    /// Closed form for a whole rendering-enabled visible scanline
    /// (0..=239) owned from dot 0. Precondition (guaranteed by the
    /// `advance` caller): rendering on, sprite 0 absent this line AND
    /// absent the prior line's stale dot-0 flag — or its hit already
    /// latched — and mapper batchable. Reproduces the per-dot
    /// body's CPU-observable side effects — sprite evaluation (incl. the
    /// overflow flag) and the `v` scroll sequence — for exactly 341 dots,
    /// then advances the line. Skips the unobserved render pipeline.
    #[inline(never)]
    fn step_whole_visible_scanline(&mut self, mapper: &mut MapperEnum) {
        // Odometer: batched lines carry no MMIO by construction, so v at
        // entry IS the line-start scroll origin — same sample the
        // per-dot path takes at dot 1.
        self.odo_capture_line();

        // --- Sprite evaluation, verbatim per-dot schedule ---
        // dot 1: init — publishes `sprite_0_on_scanline` from the prior
        // line's scan and resets n/m/secondary_write_index/sprite_0_found.
        self.sprite_evaluation_init();
        // dots 2..=64 (even): clear the 32-byte secondary OAM to 0xFF.
        for b in self.oam.secondary.iter_mut() {
            *b = 0xFF;
        }
        // dots 65..=256: read (odd) then write (even) — 96 pairs. The
        // overflow flag latches inside `sprite_evaluation_write_byte`
        // exactly as per-dot; no mid-line $2002 read can observe an
        // intermediate value because a batched line carries no MMIO by
        // construction (an MMIO access is a slice boundary, splitting the
        // line so it is never owned whole).
        for _ in 0..96 {
            self.sprite_evaluation_read_byte();
            self.sprite_evaluation_write_byte();
        }

        // --- `v` scroll, verbatim per-dot order ---
        // 32 coarse-X increments (dots 8,16,..,256), the dot-256 Y
        // increment, the dot-257 horizontal v<-t copy, then the two
        // prefetch coarse-X increments (dots 328, 336).
        for _ in 0..32 {
            self.inc_coarse_x_with_wrap();
        }
        self.inc_y_with_wrap();
        self.regs.v = (self.regs.v & !0x041F) | (self.regs.t & 0x041F);
        self.inc_coarse_x_with_wrap();
        self.inc_coarse_x_with_wrap();

        // F1 (2026-12-18) mirror: this closed form only runs for
        // RENDERING-ENABLED visible lines (the `advance` Class-2
        // precondition), and the per-dot body zeroes OAMADDR on every
        // dot 257-320 of such lines -- so the line must end with
        // oam_addr == 0 here too, or `regs` (which `observable`
        // serializes, oam_addr included) diverges between the batched
        // and per-dot paths. Mesen validation pending.
        self.regs.oam_addr = 0;

        // --- counters + boundary (visible lines are always 341 dots;
        // the odd-frame skip applies only to pre-render 261) ---
        self.cycles += CYCLES_PER_SCANLINE;
        self.scanline_boundary_advance(mapper);
    }

    // ===================================================================
    // Event-driven-PPU campaign — Stage 1/2: `advance_to(target)`.
    //
    // The absolute-dot entry point the event design anchors on (bus
    // catch-up flushes to an exact target dot). `advance_to(target)`
    // advances the PPU clock to `target` and is observably identical to
    // `(target - self.cycles)` calls to `tick`, in EVERY flag / render /
    // mapper configuration — proven by construction (Stage 1 is a pure
    // per-dot loop; Stage 2 delegates the multiple-of-3 bulk to the
    // already-proven `advance` batcher and finishes the <3 remainder
    // per-dot). Like `advance`, it is an `#[inline(never)]` symbol in its
    // own region so the layout gate's `Ppu::tick` fingerprint is
    // untouched, and `tick`/`tick_three` remain the unmodified reference.
    // See docs/proposals/event_driven_ppu_design_2026-07-31.md §3.1.
    // ===================================================================

    /// Fast-forward the PPU clock to the absolute dot `target` (on the
    /// PPU's own monotonic `cycles` counter). Observably identical to
    /// `(target - self.cycles)` calls to `tick`. `target` need not be a
    /// multiple of 3 past `self.cycles` (the bus-catch-up sub-cycle
    /// offset lands mid-CPU-cycle), so the <3-dot remainder is always
    /// finished per-dot.
    #[inline(never)]
    pub fn advance_to<V: VideoSink>(
        &mut self,
        target: u64,
        mapper: &mut MapperEnum,
        video_frame_sink: &mut V,
    ) {
        debug_assert!(
            target >= self.cycles,
            "advance_to target {} is behind the PPU clock {}",
            target,
            self.cycles
        );
        if target <= self.cycles {
            return;
        }
        let remaining = target - self.cycles;
        // Bulk = the multiple-of-3 portion; remainder = the <3-dot tail
        // (present only for a sub-cycle bus-catch-up target).
        let bulk = remaining - (remaining % 3);
        // Stage 2: delegate the aligned bulk to the proven `advance`
        // batcher. `advance` collapses the event-free dot ranges —
        // post-render 240, the 21 vblank lines 242..=260, forced-blank
        // visible lines, and whole rendering-enabled visible lines — into
        // closed-form counter/scanline advances, and delegates the lines
        // that carry a CPU-observable event (241 vblank-set, 261
        // vblank-clear + odd-skip, sprite-0 lines) plus every non-batchable
        // mapper / full-render case to the verbatim per-dot reference. It
        // is proven observably identical to `bulk` ticks (see the
        // `advance_*` equivalence tests), so `advance_to` stays equal by
        // construction. `advance`'s contract requires a multiple of 3;
        // `bulk` satisfies it. (Stage 1 ran this span as a pure per-dot
        // `tick_three` loop — the ONLY Stage 1→2 change is this delegation.)
        if bulk > 0 {
            self.advance(bulk, mapper, video_frame_sink);
        }
        // The <3-dot remainder runs per-dot against the reference `tick`
        // — the exact fallback body `advance` itself uses.
        for _ in 0..(remaining % 3) {
            self.tick(mapper, video_frame_sink);
        }
    }

    /// Absolute frame-base dot for the frame `self.cycles` currently
    /// sits in: the dot at which scanline 0, cycle 0 of this frame began.
    /// The authoritative counter ignores the odd-frame pre-render skip
    /// for this base (the skip is modeled explicitly by
    /// `next_odd_skip_dot`); callers that need skip-exact horizons add it
    /// separately. Used by the event predictors to promote per-frame
    /// positions to absolute dots.
    #[inline(always)]
    fn frame_base_dot(&self) -> u64 {
        // `self.cycles - within_frame_pos`, where within_frame_pos is the
        // PPU position inside the current frame ignoring the odd skip.
        let within = (self.scanline as u64) * CYCLES_PER_SCANLINE + self.scanline_cycle();
        self.cycles - within
    }

    /// The absolute dot of THIS frame's vblank set tick (scanline 241,
    /// cycle 1) — the dot `set_vblank()` runs on. Never rolls forward:
    /// the `$2002` read race (`Nes::hw_vblank_read_race`) is defined
    /// against the set tick of the frame the read lands in, so a read
    /// landing AFTER that tick must still compare against it, not
    /// against the next frame's.
    ///
    /// Callers outside the PPU only: `Ppu::tick` has the (241,1) test
    /// inline and must not grow a call here (it is the fingerprinted hot
    /// body — scripts/ppu_layout_check.sh).
    #[inline(always)]
    pub fn vblank_set_dot(&self) -> u64 {
        self.frame_base_dot() + (VBLANK_START_SCANLINE as u64) * CYCLES_PER_SCANLINE + 1
    }

    /// §1.1 — the soonest absolute dot at which `set_vblank()` fires
    /// (scanline 241, cycle 1). Closed form, independent of scroll/mask.
    /// If the current position is already past this frame's set tick, the
    /// answer is next frame's. Ignores the odd-frame skip (< 1 CPU cycle;
    /// the skip lands on pre-render 261, after the vblank set at 241).
    #[inline(never)]
    pub fn next_vblank_set_dot(&self) -> u64 {
        let set = self.vblank_set_dot();
        if self.cycles <= set {
            set
        } else {
            set + FRAME_TOTAL_DOTS
        }
    }

    /// §1.2 — the soonest absolute dot at which `clear_vblank` + the
    /// sprite-overflow / sprite-0-hit flag clears fire (pre-render 261,
    /// cycle 1). Closed form.
    #[inline(never)]
    pub fn next_vblank_clear_dot(&self) -> u64 {
        let base = self.frame_base_dot();
        let clear = base + (PRE_RENDER_SCANLINE as u64) * CYCLES_PER_SCANLINE + 1;
        if self.cycles <= clear {
            clear
        } else {
            clear + FRAME_TOTAL_DOTS
        }
    }

    /// §1.3 — the soonest absolute dot at which the vblank-NMI rising
    /// edge asserts. `= next_vblank_set_dot()` iff `nmi_output` is enabled
    /// and the edge is still ahead (vblank not already latched this
    /// frame); otherwise `None` (deassert is a bus/flush boundary, never
    /// a forward horizon). The absolute-dot, odd-skip-aware counterpart
    /// of `cpu_cycles_until_nmi_fire`.
    #[inline(never)]
    pub fn next_nmi_edge_dot(&self) -> Option<u64> {
        if !self.nmi_output || self.nmi_occurred {
            return None;
        }
        Some(self.next_vblank_set_dot())
    }

    /// §1.7 — the absolute dot of the odd-frame pre-render single-cycle
    /// skip (scanline 261, cycle 339: the tick that jumps 339→341),
    /// present iff rendering is enabled and the current frame is odd.
    /// `None` when the skip does not apply this frame. The authoritative
    /// counter must honor this so `next_vblank_set_dot` for the FOLLOWING
    /// frame stays dot-exact.
    #[inline(never)]
    pub fn next_odd_skip_dot(&self) -> Option<u64> {
        if !self.rendering_enabled() || self.frame.is_multiple_of(2) {
            // No skip when rendering is off, or on EVEN frames (which run
            // the full 341-dot pre-render line). Only odd frames skip —
            // matching the `tick` end-of-scanline gate `!frame
            // .is_multiple_of(2)`. (`frame` counts from 0.)
            return None;
        }
        let base = self.frame_base_dot();
        let skip = base + (PRE_RENDER_SCANLINE as u64) * CYCLES_PER_SCANLINE + 339;
        if self.cycles <= skip {
            Some(skip)
        } else {
            None
        }
    }

    pub fn read_byte(&mut self, mapper: &mut MapperEnum, address: u16) -> u8 {
        if !((0x2000..=0x3FFF).contains(&address)) {
            panic!(
                "Invalid read from PPU memory-mapped registers: {:X}",
                address
            )
        }

        let address = address & 0x2007;

        self.note_ppu_reg_access(address, false, 0);

        let val = match address {
            PPUSTATUS_ADDRESS => self.read_ppu_status(),
            OAMDATA_ADDRESS => self.read_oam_byte(),
            PPUDATA_ADDRESS => self.read_ppu_data_byte(mapper),
            _ => self.ppu_gen_latch,
        };

        self.ppu_gen_latch = val;

        val
    }

    pub fn peek_byte(&self, address: u16) -> u8 {
        if !((0x2000..=0x3FFF).contains(&address)) {
            panic!(
                "Invalid read from PPU memory-mapped registers: {:X}",
                address
            )
        }

        let address = address & 0x2007;

        let val = match address {
            // Status peek: same value a real read would return, WITHOUT
            // the side effects (read_ppu_status clears vblank and the
            // w-toggle). The vblank bit lives only in `nmi_occurred` --
            // `regs.ppu_status.bits()` never carries it, so the old
            // peek here always showed vblank clear, wrong on every
            // in-vblank sample.
            PPUSTATUS_ADDRESS => {
                let mut v = self.regs.ppu_status.bits();
                if self.nmi_occurred {
                    v |= 0x80;
                }
                v
            }
            OAMDATA_ADDRESS => self.read_oam_byte(),
            // KNOWN LIMITATION (documented, not silent): a $2007 peek
            // cannot be answered correctly without the buffered-read
            // decode -- regs.v selects VRAM vs CHR vs palette with
            // mirroring, and non-palette reads return the DELAYED
            // buffer, all of which needs mapper access this &self
            // method does not have. It used to read VRAM[0x0007]
            // unconditionally (the address was pre-masked to 0x2007),
            // which was worse than honest: it returned a plausible
            // byte from an unrelated location. Returning the stale
            // read buffer at least matches what a real $2007 read
            // returns for non-palette addresses when no refresh write
            // intervened; palette addresses still misreport. Current
            // callers peek only PRG operand addresses; debugger use
            // of $2007 peeks needs a mapper-aware variant.
            PPUDATA_ADDRESS => self.ppu_data_read_buffer,
            _ => self.ppu_gen_latch,
        };

        val
    }

    pub fn write_byte(&mut self, mapper: &mut MapperEnum, address: u16, value: u8) {
        if !((0x2000..0x4000).contains(&address)) {
            panic!(
                "Invalid write to PPU memory-mapped registers, address: {:X}, value: {}",
                address, value
            )
        }

        let address = address & 0x2007;

        // Writes to ANY $2000-$3FFF register fill the I/O bus (PPU
        // generator latch) regardless of whether the register itself
        // honors the write — the value is on the data bus from the
        // CPU's perspective, capacitively held until the next bus
        // operation. Reads of $2002 OR this latch into bits 4-0 of
        // the returned status byte (open bus). Mesen does the same:
        // see Mesen2 NesPpu::WriteRam — `SetOpenBus(0xFF, value)`
        // unconditional, before per-register handling. A previous
        // version of this function early-returned during the
        // 29658-cycle warmup before updating ppu_gen_latch, which
        // caused SMB's first `LDA $2002` to read 0x00 instead of
        // 0x10 (the open-bus low 5 bits of the prior `STA $2000
        // #$10`). That's the first byte-divergence on cold boot.
        self.ppu_gen_latch = value;

        // Rung-0 histogram: note the mid-line register access BEFORE the
        // PPUMASK write below applies, so `rendering_enabled()` still
        // reflects the pre-write state for the rendering-toggle check.
        self.note_ppu_reg_access(address, true, value);

        // Writes to the following registers are ignored if earlier than
        // ~29658 CPU clocks after reset: PPUCTRL, PPUMASK, PPUSCROLL, PPUADDR
        if self.cycles < 3 * 29658
            && (address == PPUCTRL_ADDRESS
                || address == PPUMASK_ADDRESS
                || address == PPUSCROLL_ADDRESS
                || address == PPUADDR_ADDRESS)
        {
            return;
        }

        // Mid-scanline register-write invalidation, narrowed per
        // per-register divergence analysis:
        //
        //   * **PPUMASK** ($2001): changes show_bg / show_sprites /
        //     left-8 masks. Per-pixel path applies immediately; the
        //     batched path uses an end-of-scanline snapshot for the
        //     whole 256 columns. MUST invalidate.
        //   * **PPUSCROLL** ($2005) first write: updates `regs.x`
        //     (fine_x) instantly. Per-pixel reads new fine_x for the
        //     remaining columns; batched uses end-of-scanline fine_x
        //     for all 256. MUST invalidate.
        //   * **PPUSCROLL** ($2005) second write: updates bits of
        //     `regs.t` only; `t→v` doesn't happen until the next
        //     scanline boundary. Subsequent fetches are unaffected
        //     on the current scanline. SAFE to absorb.
        //   * **PPUCTRL** ($2000): pattern-table / nametable-base
        //     changes show up in the NEXT bg fetch. Both paths see
        //     the altered fetch output identically via the tile
        //     buffer. SAFE to absorb.
        //   * **PPUADDR** ($2006) second write: transfers t→v,
        //     disrupting subsequent fetches. Both paths see the
        //     same altered fetches → no per-pixel vs batched
        //     divergence on the already-captured tiles. SAFE to
        //     absorb.
        //
        // Narrowed from invalidating ALL four registers to only the
        // two that actually produce per-pixel vs end-of-scanline
        // divergence.
        if self.batched_render_mode != BatchedRenderMode::Off
            && self.scanline <= VISIBLE_END_SCANLINE
            && self.scanline_cycle() <= 256
        {
            let mask_or_scroll_first =
                address == PPUMASK_ADDRESS
                    || (address == PPUSCROLL_ADDRESS
                        && matches!(self.regs.w, WriteToggle::FirstWrite));
            if mask_or_scroll_first {
                self.batched_scanline_invalid = true;
                self.note_invalidation_source(2);
            } else if matches!(
                address,
                PPUCTRL_ADDRESS | PPUSCROLL_ADDRESS | PPUADDR_ADDRESS,
            ) {
                // Source 2 also tracks the absorbed-by-narrowing
                // writes (so stats distinguish real from phantom).
                self.note_invalidation_source(2);
                #[cfg(feature = "ppu_neon_stats")]
                {
                    if self.batched_invalidation_broad {
                        self.batched_scanline_invalid = true;
                    }
                }
            }
        }

        // P8 FIX 2026-12-18: stale bg_tile_buffer[0..2] after a
        // mid/late-line render re-enable. The prefetch rollover into
        // buffer indices 0/1 (end-of-scanline batched block,
        // `bg_tile_buffer[0] = bg_tile_buffer[34]` under
        // `bg_tile_load_count >= 36`) only fires when the PREVIOUS
        // scanline completed a full 34-fetch line. When rendering is
        // disabled for part or all of a line, the count falls short, so
        // the rollover is skipped and indices 0/1 keep whatever the
        // last fully-rendered line left there. The existing mid-line
        // $2001 invalidation above covers only writes at dots <= 256 --
        // those set `batched_scanline_invalid`, which falls the CURRENT
        // scanline back to per-pixel output but is cleared at the next
        // scanline boundary (the same block that resets the load
        // count), so it cannot protect the NEXT line. A re-enabling
        // write at dots 257-340 therefore leaves the batched kernel
        // reading stale tiles 0/1 with no fallback on the next rendered
        // line (the kernel's left-edge columns, `tiles[(x + fine_x)/8]`
        // for small x). Fix: on the disabled→enabled transition during
        // dots 257-340, zero indices 0/1 directly. Granularity matches
        // the rollover's per-index buffer writes (zeroing whole-scanline
        // fallback here is impossible -- `batched_scanline_invalid` is
        // already consumed by dot 256 of the current line); zeroed
        // columns read as pattern 0, i.e. transparent/universal -- the
        // same value an unrendered fetch would leave, not garbage.
        // Guarded on the PRE-write mask state: `rendering_enabled()`
        // still reflects the pre-write PPUMASK here (the register match
        // that applies the write is below; see the note_ppu_reg_access
        // comment above for the same ordering). A normal mid-frame
        // $2001 write with rendering ALREADY enabled does NOT newly
        // invalidate -- that case keeps today's semantics. Covered
        // windows, then: dots <= 256 (existing flag, current line) and
        // dots 257-340 (this block, next rendered line's left edge).
        // No scanline restriction: a vblank/pre-render re-enable lands
        // here too, where zeroing is harmless -- if the pre-render line
        // then fetches fully, the boundary rollover overwrites 0/1 with
        // correct prefetch tiles anyway.
        if self.batched_render_mode != BatchedRenderMode::Off
            && address == PPUMASK_ADDRESS
            && !self.rendering_enabled()
            && value & 0x18 != 0 // SHOW_BACKGROUND (1<<3) | SHOW_SPRITES (1<<4)
            && (257..=340).contains(&self.scanline_cycle())
        {
            self.bg_tile_buffer[0] = crate::ppu_neon::BgTile::default();
            self.bg_tile_buffer[1] = crate::ppu_neon::BgTile::default();
            self.note_invalidation_source(2);
        }

        match address {
            PPUCTRL_ADDRESS => self.write_ppu_ctrl(value),
            PPUMASK_ADDRESS => {
                self.regs.ppu_mask = PpuMask::from_bits(value).unwrap();
                self.refresh_ppu_mask_cache();
            }
            OAMADDR_ADDRESS => self.regs.oam_addr = value,
            OAMDATA_ADDRESS => self.write_oam_byte(value),
            PPUSCROLL_ADDRESS => self.write_ppu_scroll(value),
            PPUADDR_ADDRESS => self.write_ppu_addr(value),
            PPUDATA_ADDRESS => self.write_ppu_data_byte(mapper, value),
            _ => (),
        }
    }
}

impl Default for Ppu {
    fn default() -> Self {
        Self::new()
    }
}

// VRAM address increment per CPU read/write of PPUDATA
enum VramAddressIncrement {
    Add1Across, // Add 1, going across
    Add32Down,  // Add 32, going down
}

enum SpriteSize {
    Size8x8,
    Size8x16,
}

impl SpriteSize {
    fn height(&self) -> u8 {
        match *self {
            SpriteSize::Size8x8 => 8,
            SpriteSize::Size8x16 => 16,
        }
    }
}

#[derive(Copy, Clone, Deserialize, Serialize)]
struct PpuCtrl {
    val: u8,
}

impl PpuCtrl {
    fn vram_address_increment(self) -> VramAddressIncrement {
        if (self.val & 0x04) == 0 {
            VramAddressIncrement::Add1Across
        } else {
            VramAddressIncrement::Add32Down
        }
    }

    // For 8x8 sprites (ignored in 8x16 mode)
    fn sprite_pattern_table_address(self) -> u16 {
        if (self.val & 0x08) == 0 {
            0x0000
        } else {
            0x1000
        }
    }

    fn background_pattern_table_address(self) -> u16 {
        if (self.val & 0x10) == 0 {
            0x0000
        } else {
            0x1000
        }
    }

    fn sprite_size(self) -> SpriteSize {
        if (self.val & 0x20) == 0 {
            SpriteSize::Size8x8
        } else {
            SpriteSize::Size8x16
        }
    }
}

impl Deref for PpuCtrl {
    type Target = u8;

    fn deref(&self) -> &u8 {
        &self.val
    }
}

impl DerefMut for PpuCtrl {
    fn deref_mut(&mut self) -> &mut u8 {
        &mut self.val
    }
}

bitflags! {
    #[derive(Copy, Clone, Deserialize, Serialize)]
    struct PpuMask: u8 {
        const NONE                   = 0;

        // Greyscale (0: normal color, 1: produce a greyscale display)
        const GREYSCALE              = 1;

        // 1: Show background in leftmost 8 pixels of screen, 0: Hide
        const SHOW_BACKGROUND_LEFT_8 = 1 << 1;

        // 1: Show sprites in leftmost 8 pixels of screen, 0: Hide
        const SHOW_SPRITES_LEFT_8    = 1 << 2;

        const SHOW_BACKGROUND        = 1 << 3;
        const SHOW_SPRITES           = 1 << 4;

        // On PAL, red and green bits are switched
        const EMPHASIZE_RED          = 1 << 5;
        const EMPHASIZE_GREEN        = 1 << 6;
        const EMPHASIZE_BLUE         = 1 << 7;
    }
}

bitflags! {
    #[derive(Copy, Clone, Deserialize, Serialize)]
    struct PpuStatus: u8 {
        const NONE            = 0;
        const SPRITE_OVERFLOW = 1 << 5;
        const SPRITE_ZERO_HIT = 1 << 6;
        // Reset-time PPU status. LaiNES (nes-py) resets this to 0x00:
        // sprite_overflow=false, sprite_zero_hit=false, vblank flag
        // starts clear. Our previous value of `!0x80` (0x7F) had both
        // sprite bits set at reset, causing $2002 to read 0x60 on the
        // very first poll — a value Zelda's startup code branches on
        // differently, cascading into the cave-stuck sword-pickup
        // failure by tape frame ~1000. Diagnosed via bus-access
        // differential trace 2026-04-24; see
        // `docs/proposals/archive/zelda_cave_stuck_investigation.md`.
        const RESET_VALUE     = 0;
    }
}

#[derive(Copy, Clone, Deserialize, Serialize)]
enum WriteToggle {
    FirstWrite,
    SecondWrite,
}

#[derive(Copy, Clone, Deserialize, Serialize)]
pub struct Regs {
    // Registers mapped from CPU address space
    ppu_ctrl: PpuCtrl,     // 0x2000
    ppu_mask: PpuMask,     // 0x2001
    ppu_status: PpuStatus, // 0x2002
    oam_addr: u8,          // 0x2003

    // Internal registers (for scrolling)
    v: u16,         // Current VRAM address (15 bits)
    t: u16,         // Temporary VRAM address (15 bits)
    x: u8,          // Fine X scroll (3 bits)
    w: WriteToggle, // First of second write toggle
}

impl Regs {
    fn new() -> Regs {
        Regs {
            ppu_ctrl: PpuCtrl { val: 0 },
            ppu_mask: PpuMask::NONE,
            ppu_status: PpuStatus::NONE,
            oam_addr: 0,
            v: 0,
            t: 0,
            x: 0,
            w: WriteToggle::FirstWrite,
        }
    }
}

// OAM (Object Attribute Memory) is internal memory inside the PPU that contains
// a display list of up to 64 sprites, where each sprite's information occupies 4 bytes
#[derive(Clone, Deserialize, Serialize)]
pub struct Oam {
    #[serde(with = "serde_bytes")]
    primary: Vec<u8>,
    #[serde(with = "serde_bytes")]
    secondary: Vec<u8>,

    // Used during sprite evaluation
    last_read_byte: u8,
    secondary_write_index: usize,
    sprite_0_found: bool,
    n: usize,
    m: usize,
}

impl Oam {
    const BYTES_PER_SPRITE: usize = 4;
    const PRIMARY_MAX_SPRITES: usize = 64;
    const PRIMARY_SIZE: usize = Oam::PRIMARY_MAX_SPRITES * Oam::BYTES_PER_SPRITE;
    const SECONDARY_MAX_SPRITES: usize = 8;
    const SECONDARY_SIZE: usize = Oam::SECONDARY_MAX_SPRITES * Oam::BYTES_PER_SPRITE;

    fn new() -> Oam {
        Oam {
            primary: vec![0u8; Oam::PRIMARY_SIZE],
            secondary: vec![0u8; Oam::SECONDARY_SIZE],
            last_read_byte: 0,
            secondary_write_index: 0,
            sprite_0_found: false,
            n: 0,
            m: 0,
        }
    }
}

impl Deref for Oam {
    type Target = Vec<u8>;

    fn deref(&self) -> &Self::Target {
        &self.primary
    }
}

impl DerefMut for Oam {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.primary
    }
}

// 2KB internal dedicated Video RAM
#[derive(Clone, Deserialize, Serialize)]
pub struct Vram {
    #[serde(with = "serde_bytes")]
    bytes: Vec<u8>,
}

/// Serialized odometer accumulator — the version-3 envelope tail.
/// Lives OUTSIDE `ppu::State` so version 1/2 blobs stay byte-identical
/// and every banked savestate keeps decoding unchanged.
#[derive(Clone, Default, Deserialize, Serialize)]
pub struct OdoState {
    #[serde(default)]
    pub scene: u32,
    #[serde(default)]
    pub blank: u32,
    pub enabled: bool,
    pub odometer_x: i64,
    pub odometer_y: i64,
    pub prev_modal_x: i32,
    pub prev_modal_y: i32,
    pub have_prev: bool,
}

impl Ppu {
    /// Raw 2KB physical nametable VRAM (mirror-agnostic), for
    /// room-identity fingerprinting. Read-only hardware surface.
    pub fn nametable_snapshot(&self) -> &[u8] {
        self.mem.vram.snapshot()
    }

    /// Raw 256-byte primary OAM (64 sprites x 4 bytes). Read-only.
    pub fn oam_snapshot(&self) -> &[u8] {
        &self.oam
    }

    pub fn get_odo_state(&self) -> OdoState {
        OdoState {
            scene: self.odometer_scene,
            blank: self.odo_blank,
            enabled: self.odometer_enabled,
            odometer_x: self.odometer_x,
            odometer_y: self.odometer_y,
            prev_modal_x: self.odo_prev_modal_x,
            prev_modal_y: self.odo_prev_modal_y,
            have_prev: self.odo_have_prev,
        }
    }

    pub fn apply_odo_state(&mut self, o: &OdoState) {
        self.odometer_scene = o.scene;
        self.odo_blank = o.blank;
        self.odometer_enabled = o.enabled;
        self.odometer_x = o.odometer_x;
        self.odometer_y = o.odometer_y;
        self.odo_prev_modal_x = o.prev_modal_x;
        self.odo_prev_modal_y = o.prev_modal_y;
        self.odo_have_prev = o.have_prev;
        // Saves land mid-visible-frame (cycle-locked drift), so the
        // destination may hold line votes from its own abandoned frame.
        // Those belong to a dead timeline and must not share the first
        // post-restore fold.
        self.odo_line_n = 0;
        self.odo_splice_pending = true;
    }

    /// Re-anchor after restoring a blob that carries no odometer
    /// payload (legacy/v1/v2 — every start-state and Go-Explore cell
    /// minted before the odometer existed). The accumulator and the
    /// enabled flag survive, but the fold anchor and any in-flight
    /// line votes describe the pre-restore timeline: folding them
    /// against the restored one splices a phantom delta or a phantom
    /// scene bump.
    pub fn odo_reanchor(&mut self) {
        self.odo_have_prev = false;
        self.odo_line_n = 0;
        self.odo_splice_pending = true;
    }

    /// Capture this visible line's scroll ORIGIN from loopy_v + fine_x.
    /// Y is normalized to a per-frame origin (absolute Y minus the
    /// scanline index) so a mid-frame $2006 write — Zelda's vertical
    /// room transitions — shows up as a block of lines agreeing on a
    /// DIFFERENT origin, and the mode tracks whichever block dominates.
    #[inline]
    fn odo_capture_line(&mut self) {
        if !self.odometer_enabled {
            return;
        }
        let sl = self.scanline as usize;
        if sl >= 240 || self.odo_line_n >= 240 {
            return;
        }
        // Rendering disabled => v is frozen at whatever the CPU last
        // wrote via $2006 — pure garbage as a scroll sample (observed:
        // SMB death blanking parked v in the attribute rows, +480 of
        // phantom vertical travel). Only rendered lines vote.
        if !self.rendering_enabled() {
            return;
        }
        let v = self.regs.v as i32;
        let fx = self.regs.x as i32;
        let x = ((v >> 10) & 1) * 256 + (v & 0x1F) * 8 + fx;
        let y_abs = ((v >> 11) & 1) * 240 + ((v >> 5) & 0x1F) * 8 + ((v >> 12) & 7);
        let n = self.odo_line_n;
        self.odo_line_x[n] = x;
        self.odo_line_y[n] = y_abs - sl as i32;
        self.odo_line_n = n + 1;
    }

    /// Mode with largest-contiguous-run tie-breaking, allocation-free.
    fn odo_mode(vals: &[i32]) -> i32 {
        let mut sorted: [i32; 240] = [0; 240];
        let n = vals.len().min(240);
        sorted[..n].copy_from_slice(&vals[..n]);
        sorted[..n].sort_unstable();
        let (mut best_val, mut best_len) = (sorted[0], 0usize);
        let (mut cur_val, mut cur_len) = (sorted[0], 0usize);
        for &v in &sorted[..n] {
            if v == cur_val {
                cur_len += 1;
            } else {
                cur_val = v;
                cur_len = 1;
            }
            if cur_len > best_len {
                best_len = cur_len;
                best_val = cur_val;
            }
        }
        best_val
    }

    /// Fold the frame's line samples into the global odometer.
    fn odo_fold_frame(&mut self) {
        if !self.odometer_enabled {
            return;
        }
        let n = self.odo_line_n;
        self.odo_line_n = 0;
        self.odo_last_n = n;
        let spliced = self.odo_splice_pending;
        self.odo_splice_pending = false;
        if n < 120 && spliced {
            // First fold after a restore/enable, and it came up SHORT:
            // a partial frame from a spliced timeline, not a blackout.
            // Re-anchor silently (same as the blank branch) and judge
            // the next, whole frame. A first fold that is WHOLE takes
            // the rendered path below untouched, so a restore still
            // integrates its next frame seamlessly — the property
            // odo_state_round_trips pins.
            self.odo_have_prev = false;
            return;
        }
        if n < 120 {
            // Mostly-blank frame (death fade, level-load blackout,
            // console still warming up): nothing trustworthy to
            // integrate. Drop the anchor so the next rendered frame
            // re-anchors instead of integrating a phantom delta across
            // the discontinuity. A respawn therefore FREEZES the
            // odometer rather than rewinding it; death is flagged by
            // the (separate) discontinuity/lives channel, not by the
            // position integral.
            //
            // The blackout itself is not silence: count it. This is the
            // ONLY place odo_blank moves — a rendered fold (the branch
            // below) never touches it, cut or no cut.
            self.odo_blank = self.odo_blank.wrapping_add(1);
            self.odo_have_prev = false;
            return;
        }
        let mx = Self::odo_mode(&self.odo_line_x[..n]);
        let my = Self::odo_mode(&self.odo_line_y[..n]);
        self.odo_last_mx = mx;
        self.odo_last_my = my;
        if self.odo_have_prev {
            // Wrap-aware deltas over the 2x2 nametable plane. The
            // vertical modulus grows to 512 when either endpoint sits in
            // the attribute-table rows (coarse Y 30..31 -> origin >=
            // 480): the hardware wraps at 31 there, not 29.
            let dx = ((mx - self.odo_prev_modal_x + 256).rem_euclid(512)) - 256;
            let ymod = if my >= 480 || self.odo_prev_modal_y >= 480 {
                512
            } else {
                480
            };
            let dy = ((my - self.odo_prev_modal_y + ymod / 2).rem_euclid(ymod)) - ymod / 2;
            // Rendered scene cut: hardware scroll moves at most ~8 px
            // per frame; a per-frame modal delta past 64 px is a cut,
            // never motion. Bump the scene ordinal and re-anchor
            // WITHOUT integrating — a stage wipe must not read as a
            // 512-px walk backwards (measured: Ninja Gaiden's Act-1
            // boss-room entry aliased to dx=-511 and pinned the search
            // frontier at the cut for 2.5 h).
            if dx.unsigned_abs() > 64 || dy.unsigned_abs() > 64 {
                self.odometer_scene = self.odometer_scene.wrapping_add(1);
            } else {
                self.odometer_x += dx as i64;
                self.odometer_y += dy as i64;
            }
        }
        self.odo_prev_modal_x = mx;
        self.odo_prev_modal_y = my;
        self.odo_have_prev = true;
    }
}

impl Vram {
    const SIZE: usize = 0x0800;

    /// The 2 KB physical nametable RAM, mirror-agnostic — the raw
    /// surface the room-fingerprint hashing consumes.
    pub fn snapshot(&self) -> &[u8] {
        &self.bytes
    }

    fn new() -> Vram {
        Vram {
            bytes: vec![0u8; Vram::SIZE],
        }
    }

    fn read_byte(&self, address: u16) -> u8 {
        // Mask into the 2 KB buffer. Callers typically pass a mirrored
        // address already, but mapper-controlled mirroring can produce
        // unmapped quadrants (Gauntlet, Rad Racer II) that land past
        // the buffer end. Wrap instead of panic.
        self.bytes[address as usize & (Vram::SIZE - 1)]
    }

    fn write_byte(&mut self, address: u16, value: u8) {
        self.bytes[address as usize & (Vram::SIZE - 1)] = value
    }
}

impl Deref for Vram {
    type Target = Vec<u8>;

    fn deref(&self) -> &Self::Target {
        &self.bytes
    }
}

impl DerefMut for Vram {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.bytes
    }
}

#[derive(Clone, Deserialize, Serialize)]
pub struct PaletteRam {
    bytes: [u8; PaletteRam::SIZE],
}

impl PaletteRam {
    const SIZE: usize = 32;
    const START_ADDRESS: u16 = 0x3F00;

    fn new() -> PaletteRam {
        PaletteRam {
            bytes: [0u8; PaletteRam::SIZE],
        }
    }

    #[inline(always)]
    fn index(address: u16) -> usize {
        let index = (address & 0x001F) as usize;
        // Addresses 0x3F10/0x3F14/0x3F18/0x3F1C are mirrors of
        // 0x3F00/0x3F04/0x3F08/0x3F0C. Branchless form: the low 2
        // bits tell us if it's a multiple of 4; bit 4 tells us if
        // it's in the upper half. AND them to mask out bit 4 when
        // both conditions hold.
        let is_mirror = ((index >> 4) & 1) & (((index & 3) == 0) as usize);
        index & !(0x10 * is_mirror)
    }

    #[inline(always)]
    fn read_byte(&self, address: u16) -> u8 {
        self.bytes[PaletteRam::index(address)]
    }

    fn write_byte(&mut self, address: u16, value: u8) {
        self.bytes[PaletteRam::index(address)] = value
    }

    /// Raw 32-byte palette buffer, for fast-path consumers that want
    /// to do a single `copy_from_slice` and handle mirror resolution
    /// themselves (hot-path render path). Addresses 0x10/0x14/0x18/0x1C
    /// hold independent bytes here that may not reflect the mirrored
    /// ones at 0x00/0x04/0x08/0x0C — callers must patch those up if
    /// they care.
    #[inline(always)]
    pub(crate) fn raw_bytes(&self) -> &[u8; 32] {
        &self.bytes
    }
}

pub struct MemMap {
    pub(crate) vram: Vram,
    pub(crate) palette_ram: PaletteRam,
}

impl MemMap {
    pub fn new() -> Self {
        MemMap {
            vram: Vram::new(),
            palette_ram: PaletteRam::new(),
        }
    }

    pub fn read_byte(&mut self, mapper: &mut MapperEnum, address: u16) -> u8 {
        let address = address & 0x3FFF;

        if address < 0x2000 {
            mapper.chr_read_byte(address)
        } else if address < PaletteRam::START_ADDRESS {
            let mirroring = mapper.mirroring();
            self.vram.read_byte(mirroring.mirror_address(address))
        } else if address < 0x4000 {
            // Palette RAM is not configurable, always mapped to the
            // internal palette control in VRAM.
            self.palette_ram.read_byte(address)
        } else {
            panic!("Invalid read from PPU space memory: {:X}", address)
        }
    }

    fn write_byte(&mut self, mapper: &mut MapperEnum, address: u16, value: u8) {
        let address = address & 0x3FFF;

        if address < 0x2000 {
            mapper.chr_write_byte(address, value);
        } else if address < PaletteRam::START_ADDRESS {
            let mirroring = mapper.mirroring();
            self.vram
                .write_byte(mirroring.mirror_address(address) & 0x07FF, value)
        } else if address < 0x4000 {
            // Palette RAM is not configurable, always mapped to the
            // internal palette control in VRAM.
            self.palette_ram.write_byte(address, value);
        } else {
            panic!(
                "Invalid write to PPU-space memory, address: 0x{:04x}, value: 0x{:02x}",
                address, value
            )
        }
    }
}

impl Default for MemMap {
    fn default() -> Self {
        Self::new()
    }
}

enum SpritePriority {
    InFrontOfBackground,
    BehindBackground,
}

#[derive(Clone, Copy, Default, Deserialize, Serialize)]
pub struct SpriteAttributes(u8);

impl SpriteAttributes {
    fn palette(self) -> u8 {
        (self.0 & 0x03) | 0x04
    }

    fn priority(self) -> SpritePriority {
        if self.0 & 0x20 == 0 {
            SpritePriority::InFrontOfBackground
        } else {
            SpritePriority::BehindBackground
        }
    }

    fn flip_horizontally(self) -> bool {
        self.0 & 0x40 == 0x40
    }

    fn flip_vertically(self) -> bool {
        self.0 & 0x80 == 0x80
    }
}

#[derive(Clone, Copy, Default)]
struct Sprite {
    y: u8,
    tile_index: u8,
    attributes: SpriteAttributes,
    x: u8,
}

impl Sprite {
    fn from_oam_bytes(oam_bytes: &[u8]) -> Sprite {
        Sprite {
            y: oam_bytes[0],
            tile_index: oam_bytes[1],
            // OAM attribute bits 2-4 are unimplemented on real hardware and
            // always read back 0. Mask them off (0xE3) so a real sprite's
            // attribute can never collide with the 0xFF empty-slot sentinel
            // used by fetch_sprite_tile and both render paths. (Mesen-validated.)
            attributes: SpriteAttributes(oam_bytes[2] & 0xE3),
            x: oam_bytes[3],
        }
    }

    fn flip_horizontally(self) -> bool {
        self.attributes.flip_horizontally()
    }

    fn flip_vertically(self) -> bool {
        self.attributes.flip_vertically()
    }
}

#[cfg(test)]
mod predict_nmi_tests {
    use super::*;

    fn ppu_at(scanline: u16, scanline_cycle: u64, nmi_output: bool, nmi_occurred: bool) -> Ppu {
        let mut p = Ppu::new();
        p.scanline = scanline;
        p.scanline_start_cycle = 1000;
        p.cycles = 1000 + scanline_cycle;
        p.nmi_output = nmi_output;
        p.nmi_occurred = nmi_occurred;
        p
    }

    #[test]
    fn nmi_disabled_returns_none() {
        let p = ppu_at(0, 0, false, false);
        assert_eq!(p.cpu_cycles_until_nmi_fire(), None);
    }

    #[test]
    fn nmi_already_pending_returns_none() {
        let p = ppu_at(241, 5, true, true);
        assert_eq!(p.cpu_cycles_until_nmi_fire(), None);
    }

    #[test]
    fn at_vblank_fire_state_returns_one() {
        let p = ppu_at(VBLANK_START_SCANLINE, 1, true, false);
        assert_eq!(p.cpu_cycles_until_nmi_fire(), Some(1));
    }

    #[test]
    fn one_ppu_cycle_before_fire() {
        let p = ppu_at(VBLANK_START_SCANLINE, 0, true, false);
        assert_eq!(p.cpu_cycles_until_nmi_fire(), Some(1));
    }

    #[test]
    fn full_frame_distance_when_just_past_fire() {
        let p = ppu_at(VBLANK_START_SCANLINE, 2, true, false);
        let expected_ppu = (262u64 * CYCLES_PER_SCANLINE) - 1;
        let expected_cpu = (expected_ppu + 2) / 3;
        assert_eq!(p.cpu_cycles_until_nmi_fire(), Some(expected_cpu));
    }

    #[test]
    fn cap_shrinks_as_vblank_approaches() {
        let far = ppu_at(0, 0, true, false);
        let close = ppu_at(240, 200, true, false);
        let very_close = ppu_at(241, 0, true, false);
        let f = far.cpu_cycles_until_nmi_fire().unwrap();
        let c = close.cpu_cycles_until_nmi_fire().unwrap();
        let v = very_close.cpu_cycles_until_nmi_fire().unwrap();
        assert!(f > c, "far ({f}) should be greater than close ({c})");
        assert!(c > v, "close ({c}) should be greater than very_close ({v})");
        assert!(v >= 1, "very_close ({v}) must be at least 1 to make progress");
    }

    /// Integration: tick PPU exactly N CPU cycles (3N PPU ticks) and
    /// check that vblank fires precisely when the helper said it would.
    #[test]
    fn helper_matches_actual_vblank_fire() {
        use crate::cartridge::Cartridge;
        use crate::mapper::MapperEnum;
        use crate::sink::VideoSink;

        struct Discard;
        impl VideoSink for Discard {
            fn write_frame(&mut self, _: &[u8]) {}
            fn frame_written(&self) -> bool { false }
            fn pixel_size(&self) -> usize { 4 }
        }

        // Synthesize a minimal NROM cart for the test.
        let mut rom = Vec::new();
        rom.extend_from_slice(b"NES\x1a");
        rom.push(2); // 32KB PRG
        rom.push(1); // 8KB CHR
        rom.extend_from_slice(&[0u8; 10]);
        rom.extend(vec![0u8; 32 * 1024]);
        rom.extend(vec![0u8; 8 * 1024]);
        let cart = Cartridge::load(&mut std::io::Cursor::new(rom)).unwrap();
        let mut mapper = MapperEnum::from_cartridge(cart).unwrap();

        let mut ppu = Ppu::new();
        ppu.nmi_output = true;
        ppu.nmi_occurred = false;
        // Place the PPU at scanline 240 cycle 100 (well-defined,
        // pre-vblank, rendering off so timing is plain CPU:PPU = 1:3).
        ppu.scanline = 240;
        ppu.scanline_start_cycle = 1_000_000;
        ppu.cycles = 1_000_000 + 100;

        let predicted_cpu_cycles = ppu.cpu_cycles_until_nmi_fire()
            .expect("nmi_output=true && nmi_occurred=false");

        let mut sink = Discard;
        let mut fired_at: Option<u64> = None;
        for cpu_cycle in 1..=(predicted_cpu_cycles + 8) {
            ppu.tick_three(&mut mapper, &mut sink);
            if ppu.nmi_occurred && fired_at.is_none() {
                fired_at = Some(cpu_cycle);
            }
        }
        let actual = fired_at.expect("vblank must fire within prediction + slack");
        // Helper rounds up — actual fire must be ≤ predicted (we never
        // under-predict, so the cap never lets the bulk run past fire).
        assert!(
            actual <= predicted_cpu_cycles,
            "predicted {predicted_cpu_cycles}, actually fired at {actual} — under-prediction would let ASM overshoot vblank"
        );
        // And not too pessimistic: actual must be within 1 CPU cycle
        // of prediction (rounding-up tolerance).
        assert!(
            predicted_cpu_cycles - actual <= 1,
            "over-predicted by {} CPU cycles", predicted_cpu_cycles - actual
        );
    }
}

#[cfg(test)]
mod sprite_and_blank_tests {
    use super::*;
    use crate::cartridge::Cartridge;
    use crate::mapper::MapperEnum;

    /// Minimal NROM cart (32 KB PRG, 8 KB CHR of zeros) so the mapper
    /// can back CHR reads.
    fn nrom_mapper() -> MapperEnum {
        let mut rom = Vec::new();
        rom.extend_from_slice(b"NES\x1a");
        rom.push(2); // 32 KB PRG
        rom.push(1); // 8 KB CHR
        rom.extend_from_slice(&[0u8; 10]);
        rom.extend(vec![0u8; 32 * 1024]);
        rom.extend(vec![0u8; 8 * 1024]);
        let cart = Cartridge::load(&mut std::io::Cursor::new(rom)).unwrap();
        MapperEnum::from_cartridge(cart).unwrap()
    }

    // An out-of-range sprite row (scanline < sprite.y) must not underflow
    // into an out-of-bounds CHR fetch; the guard marks the slot inactive.
    #[test]
    fn fetch_sprite_tile_guards_underflow_row() {
        let mut ppu = Ppu::new();
        let mut mapper = nrom_mapper();
        ppu.oam.secondary[0] = 200; // y
        ppu.oam.secondary[1] = 0x00;
        ppu.oam.secondary[2] = 0x00;
        ppu.oam.secondary[3] = 0x00;
        ppu.oam.secondary_write_index = 4;
        ppu.scanline = 10; // above the sprite's y
        ppu.fetch_sprite_tile(&mut mapper, 0);
        assert_eq!(
            ppu.sprite_attribute_latches[0].0, 0xFF,
            "out-of-range sprite row must mark the slot inactive, not fetch OOB"
        );
    }

    // A real sprite whose raw OAM attribute byte is 0xFF must still render:
    // bits 2-4 are unimplemented (read 0), so masking to 0xE3 keeps it
    // distinct from the 0xFF empty-slot sentinel.
    #[test]
    fn sprite_with_raw_attribute_0xff_is_not_dropped() {
        let mut ppu = Ppu::new();
        let mut mapper = nrom_mapper();
        ppu.oam.secondary[0] = 8; // y (scanline 10 -> row 2)
        ppu.oam.secondary[1] = 0x01;
        ppu.oam.secondary[2] = 0xFF; // raw attribute
        ppu.oam.secondary[3] = 40;
        ppu.oam.secondary_write_index = 4;
        ppu.scanline = 10;
        ppu.fetch_sprite_tile(&mut mapper, 0);
        assert_eq!(
            ppu.sprite_attribute_latches[0].0, 0xE3,
            "raw 0xFF attribute must be masked to 0xE3, not dropped as the empty sentinel"
        );
    }

    // Forced blank outputs the palette_ram[$3F00] backdrop, not 0x0F.
    #[test]
    fn clear_pixel_uses_backdrop_color() {
        let mut ppu = Ppu::new();
        ppu.mem.palette_ram.write_byte(0x3F00, 0x21);
        ppu.skip_render = false;
        ppu.scanline = 5;
        ppu.scanline_start_cycle = 0;
        ppu.cycles = 4; // scanline_cycle() = 4 -> x = 3
        ppu.clear_pixel();
        let x = (ppu.scanline_cycle() - 1) as usize;
        let y = ppu.scanline as usize;
        assert_eq!(
            ppu.frame_buffer[y * SCREEN_WIDTH + x], 0x21,
            "forced-blank pixel must use the $3F00 backdrop color"
        );
    }
}

#[cfg(test)]
mod greyscale_tests {
    use super::*;

    #[test]
    fn grey_mask_identity_when_off() {
        let mut p = Ppu::new();
        p.regs.ppu_mask = PpuMask::NONE;
        p.refresh_ppu_mask_cache();
        assert_eq!(p.grey_mask, 0x3F);
        // Every 6-bit palette index passes through unchanged: the
        // default render path is byte-identical to pre-greyscale code.
        for idx in 0u8..64 {
            assert_eq!(idx & p.grey_mask, idx);
        }
    }

    #[test]
    fn grey_mask_collapses_to_grey_column_when_on() {
        let mut p = Ppu::new();
        p.regs.ppu_mask = PpuMask::GREYSCALE;
        p.refresh_ppu_mask_cache();
        assert_eq!(p.grey_mask, 0x30);
        // Masking with 0x30 restricts every index to the four grey
        // entries $00/$10/$20/$30 (NES greyscale behavior).
        for idx in 0u8..64 {
            let masked = idx & p.grey_mask;
            assert!(
                matches!(masked, 0x00 | 0x10 | 0x20 | 0x30),
                "index {idx:#04x} masked to {masked:#04x}, not a grey-column entry"
            );
        }
        // Canonical spot-checks: a color keeps only its luminance column.
        assert_eq!(0x21 & p.grey_mask, 0x20);
        assert_eq!(0x0F & p.grey_mask, 0x00);
        assert_eq!(0x3D & p.grey_mask, 0x30);
    }

    #[test]
    fn greyscale_bit_does_not_disturb_show_bits() {
        // Greyscale must not perturb the packed show/left8 cache used by
        // the per-pixel hot path.
        let mut p = Ppu::new();
        p.regs.ppu_mask = PpuMask::GREYSCALE
            | PpuMask::SHOW_BACKGROUND
            | PpuMask::SHOW_SPRITES;
        p.refresh_ppu_mask_cache();
        assert!(p.cached_show_bg());
        assert!(p.cached_show_sprites());
        assert!(!p.cached_show_bg_left8());
        assert!(!p.cached_show_sprites_left8());
        assert_eq!(p.grey_mask, 0x30);
    }

    #[test]
    fn reset_restores_identity_mask() {
        let mut p = Ppu::new();
        p.regs.ppu_mask = PpuMask::GREYSCALE;
        p.refresh_ppu_mask_cache();
        assert_eq!(p.grey_mask, 0x30);
        p.reset();
        assert_eq!(p.grey_mask, 0x3F);
    }

    #[test]
    fn apply_state_recomputes_mask() {
        let mut p = Ppu::new();
        p.regs.ppu_mask = PpuMask::GREYSCALE;
        let state = p.get_state();
        let mut q = Ppu::new();
        assert_eq!(q.grey_mask, 0x3F);
        q.apply_state(&state);
        assert_eq!(q.grey_mask, 0x30, "grey_mask must be rebuilt from restored PPUMASK");
    }

    #[test]
    fn emphasis_bits_extract_from_high_ppumask_bits() {
        // Mirror of the extraction the write_frame path performs:
        // bit5→red(0x01), bit6→green(0x02), bit7→blue(0x04).
        let extract = |m: PpuMask| (m.bits() >> 5) & 0x07;
        assert_eq!(extract(PpuMask::NONE), 0);
        assert_eq!(extract(PpuMask::EMPHASIZE_RED), 0b001);
        assert_eq!(extract(PpuMask::EMPHASIZE_GREEN), 0b010);
        assert_eq!(extract(PpuMask::EMPHASIZE_BLUE), 0b100);
        assert_eq!(
            extract(
                PpuMask::EMPHASIZE_RED
                    | PpuMask::EMPHASIZE_GREEN
                    | PpuMask::EMPHASIZE_BLUE
            ),
            0b111
        );
        // Rendering/greyscale bits must not leak into the emphasis value.
        assert_eq!(
            extract(PpuMask::GREYSCALE | PpuMask::SHOW_BACKGROUND),
            0
        );
    }

    /// End-to-end: drive a full frame through `tick` with emphasis bits
    /// set in PPUMASK and confirm the value reaches the sink via
    /// `set_emphasis` right before `write_frame`.
    #[test]
    fn emphasis_reaches_sink_through_full_frame_tick() {
        use crate::cartridge::Cartridge;
        use crate::mapper::MapperEnum;
        use crate::sink::VideoSink;

        struct CaptureSink {
            emphasis: u8,
            frames: u32,
        }
        impl VideoSink for CaptureSink {
            fn write_frame(&mut self, _: &[u8]) {
                self.frames += 1;
            }
            fn frame_written(&self) -> bool {
                false
            }
            fn pixel_size(&self) -> usize {
                4
            }
            fn set_emphasis(&mut self, emphasis: u8) {
                self.emphasis = emphasis;
            }
        }

        // Minimal NROM cart (same shape as the vblank helper test).
        let mut rom = Vec::new();
        rom.extend_from_slice(b"NES\x1a");
        rom.push(2);
        rom.push(1);
        rom.extend_from_slice(&[0u8; 10]);
        rom.extend(vec![0u8; 32 * 1024]);
        rom.extend(vec![0u8; 8 * 1024]);
        let cart = Cartridge::load(&mut std::io::Cursor::new(rom)).unwrap();
        let mut mapper = MapperEnum::from_cartridge(cart).unwrap();

        let mut ppu = Ppu::new();
        // Blue + red emphasis, rendering disabled (keeps timing plain).
        ppu.regs.ppu_mask = PpuMask::EMPHASIZE_RED | PpuMask::EMPHASIZE_BLUE;
        ppu.refresh_ppu_mask_cache();

        let mut sink = CaptureSink { emphasis: 0xAA, frames: 0 };
        // One full frame is 262*341 PPU ticks; step generously past it.
        for _ in 0..(263 * 341) {
            ppu.tick(&mut mapper, &mut sink);
            if sink.frames > 0 {
                break;
            }
        }
        assert_eq!(sink.frames, 1, "exactly one frame should have emitted");
        // bit5 (red) → 0x01, bit7 (blue) → 0x04 ⇒ 0b101.
        assert_eq!(sink.emphasis, 0b101, "emphasis bits must reach the sink");
    }
}

/// Load-bearing Rung-1 equivalence proof: `advance(D)` reproduces the
/// exact CPU-observable state that `D` calls to `tick` (under
/// skip_render) would, over an entry lattice spanning a whole frame and
/// many span lengths — the primary defense against the odd-frame /
/// frame-boundary drift risk (§7 risk #5). Deliberately compares only
/// the OBSERVABLE sub-state; `advance` does not reproduce the unobserved
/// render pipeline (BG/sprite shift + fetch latches) that skip_render
/// discards.
#[cfg(test)]
mod advance_equivalence_tests {
    use super::*;
    use crate::mapper::{Mapper, MapperEnum};
    use crate::sink::VideoSink;

    struct Discard;
    impl VideoSink for Discard {
        fn write_frame(&mut self, _: &[u8]) {}
        fn frame_written(&self) -> bool { false }
        fn pixel_size(&self) -> usize { 4 }
    }

    fn synth_mapper(mapper_byte_hi: u8, chr_banks: u8) -> MapperEnum {
        let mut rom = Vec::new();
        rom.extend_from_slice(b"NES\x1a");
        rom.push(2); // 32 KB PRG
        rom.push(chr_banks);
        rom.push(mapper_byte_hi & 0xF0); // flags6: low nibble of mapper
        rom.push(mapper_byte_hi & 0x00); // flags7
        rom.extend_from_slice(&[0u8; 8]);
        rom.extend(vec![0x60u8; 32 * 1024]); // RTS-filled PRG
        let chr_len = (chr_banks as usize).max(1) * 8 * 1024;
        let mut chr = vec![0u8; chr_len];
        for (i, b) in chr.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(31).wrapping_add(7);
        }
        rom.extend(chr);
        let cart = crate::cartridge::Cartridge::load(&mut std::io::Cursor::new(rom))
            .expect("synth iNES");
        MapperEnum::from_cartridge(cart).unwrap()
    }

    fn nrom() -> MapperEnum { synth_mapper(0x00, 1) } // mapper 0, batchable
    fn mmc3() -> MapperEnum { synth_mapper(0x40, 2) } // mapper 4, scanline IRQ
    fn mmc5() -> MapperEnum { synth_mapper(0x50, 1) } // mapper 5, rendered-scanline signal

    /// Everything the CPU can observe, EXCLUDING the render pipeline that
    /// `advance` intentionally leaves stale under skip_render.
    fn observable(p: &Ppu) -> Vec<u8> {
        let s = p.get_state();
        bincode::serialize(&(
            s.cycles,
            s.regs,
            s.vram,
            s.palette_ram,
            s.oam,
            s.scanline,
            s.scanline_start_cycle,
            s.frame,
            s.sprite_0_on_scanline,
            s.nmi_occurred,
            s.nmi_output,
            s.ppu_data_read_buffer,
            s.ppu_gen_latch,
        ))
        .expect("serialize observable ppu state")
    }

    fn seed(scanline: u16, dot: u64, rendering: bool) -> State {
        let mut p = Ppu::new();
        p.scanline = scanline;
        p.scanline_start_cycle = 90_000;
        p.cycles = 90_000 + dot;
        p.frame = 1; // odd frame — exercises the pre-render dot skip
        if rendering {
            p.regs.ppu_mask = PpuMask::SHOW_BACKGROUND | PpuMask::SHOW_SPRITES;
        }
        p.refresh_ppu_mask_cache();
        p.regs.t = 0x2C15 & 0x7FFF;
        p.regs.v = 0x0800;
        p.regs.x = 5;
        p.nmi_output = true;
        // Seed OAM: sprites at assorted Y so evaluation fills secondary
        // OAM, sets sprite_0_found, and (where >8 land on a line) trips
        // the overflow flag.
        for i in 0..64usize {
            let y = ((i * 7) % 256) as u8;
            p.oam.primary[i * 4] = y;
            p.oam.primary[i * 4 + 1] = (i as u8) | 1;
            p.oam.primary[i * 4 + 2] = (i as u8) & 0xE3;
            p.oam.primary[i * 4 + 3] = ((i * 5) % 256) as u8;
        }
        p.get_state()
    }

    fn restore(state: &State) -> Ppu {
        let mut p = Ppu::new();
        p.apply_state(state);
        p.skip_render = true; // advance is a skip-render fast path
        p
    }

    /// Run `advance(D)` on one PPU and `D` per-dot ticks on a fresh copy
    /// from the same seed; assert observable equality.
    fn assert_equiv(state: &State, mapper: &mut MapperEnum, d: u64) {
        let msnap = mapper.get_state();
        let mut sink = Discard;

        let mut a = restore(state);
        a.advance(d, mapper, &mut sink);
        let obs_a = observable(&a);

        mapper.apply_state(&msnap);
        let mut b = restore(state);
        for _ in 0..d {
            b.tick(mapper, &mut sink);
        }
        let obs_b = observable(&b);

        mapper.apply_state(&msnap);
        assert!(
            obs_a == obs_b,
            "advance({d}) diverged from {d}x tick at entry \
             (scanline={}, dot={}): scanline_advance is NOT observably exact",
            b.scanline, // post-run, but useful context
            b.scanline_cycle(),
        );
    }

    #[test]
    fn advance_matches_tick_over_entry_lattice_nrom() {
        let mut m = nrom();
        // Entry lines spanning the frame: visible, sprite-0 band, the
        // vblank set/clear lines, and the pre-render line.
        let lines = [0u16, 7, 8, 30, 100, 239, 240, 241, 242, 260, 261];
        let dots = [0u64, 1, 100, 255, 256, 257, 260, 340];
        // Spans: sub-line, whole-line, multi-line, near-frame, full-frame.
        let ds = [3u64, 9, 30, 342, 684, 1023, 1026, 2049, 6000, 89342];
        for &line in &lines {
            for &dot in &dots {
                if dot >= CYCLES_PER_SCANLINE {
                    continue;
                }
                let s_on = seed(line, dot, true);
                let s_off = seed(line, dot, false);
                for &d in &ds {
                    assert_equiv(&s_on, &mut m, d);
                    assert_equiv(&s_off, &mut m, d);
                }
            }
        }
    }

    #[test]
    fn advance_matches_tick_non_batchable_mmc3() {
        // A scanline-IRQ mapper always takes advance's reference path;
        // prove it is byte-for-byte a `tick` loop (incl. the mapper's own
        // IRQ-counter mutations under D that are multiples of 3).
        let mut m = mmc3();
        for &line in &[0u16, 100, 240, 261] {
            for &d in &[3u64, 342, 1023, 6000] {
                assert_equiv(&seed(line, 0, true), &mut m, d);
            }
        }
    }

    #[test]
    fn advance_off_under_full_render_is_reference_loop() {
        // With skip_render off, advance must delegate entirely (it omits
        // pixel work): it must equal a plain tick loop and touch the
        // framebuffer-independent observable state identically.
        let mut m = nrom();
        let state = seed(50, 0, true);
        let mut sink = Discard;
        let msnap = m.get_state();

        let mut a = restore(&state);
        a.skip_render = false;
        a.advance(1023, &mut m, &mut sink);
        let obs_a = observable(&a);

        m.apply_state(&msnap);
        let mut b = restore(&state);
        b.skip_render = false;
        for _ in 0..1023 {
            b.tick(&mut m, &mut sink);
        }
        assert!(obs_a == observable(&b), "advance under full render must equal tick loop");
    }

    /// Regression: the x=0 sprite-0 edge case that forces the Class-2
    /// gate to consult BOTH sprite-0 flags.
    ///
    /// At dot 1 the per-dot body calls `render_pixel` (x = 0) BEFORE
    /// `sprite_evaluation_init` swaps the eval pipeline, so the x=0
    /// pixel is gated by the line-BEFORE-LAST's `sprite_0_on_scanline`
    /// (E(K-2)), not by `oam.sprite_0_found` (E(K-1)). Construct exactly
    /// that state — sprite 0's last visible line was K-2, so
    /// E(K-2)=true / E(K-1)=false — with an opaque background pixel and
    /// an opaque decoy sprite in lane 0 at x=0, left-8 clipping enabled
    /// for both planes, and no prior hit. The per-dot reference latches
    /// SPRITE_ZERO_HIT at x=0; a whole-line batch keyed on
    /// `sprite_0_found` alone would skip it. The gate must therefore
    /// require both flags clear before batching the line.
    #[test]
    fn whole_line_batch_latches_x0_sprite0_hit_from_stale_flag() {
        let mut m = nrom();
        let mut sink = Discard;
        let k: u16 = 9;
        let setup = |p: &mut Ppu| {
            p.skip_render = true; // advance is a skip-render fast path
            p.scanline = k;
            p.scanline_start_cycle = 90_000;
            p.cycles = 90_000; // dot 0 — line owned whole
            p.frame = 2; // even frame — a plain 341-dot visible line
            p.regs.ppu_mask = PpuMask::SHOW_BACKGROUND
                | PpuMask::SHOW_SPRITES
                | PpuMask::SHOW_BACKGROUND_LEFT_8
                | PpuMask::SHOW_SPRITES_LEFT_8;
            p.refresh_ppu_mask_cache();
            p.regs.x = 0;
            // Background opaque at x=0: bit 15 of plane-0 shift set.
            p.bg_shift = [0x8000, 0, 0, 0];
            // Decoy sprite in lane 0 (loaded from line K-1's fetch of
            // sprite 0): active at x=0 with an opaque plane-0 bit.
            p.sprite_x_counters = [0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
            p.sprite_pattern_shifts_lo = [0x80, 0, 0, 0, 0, 0, 0, 0];
            p.sprite_pattern_shifts_hi = [0; 8];
            p.sprite_attribute_latches = [SpriteAttributes(0); 8];
            // The crux: E(K-2)=true (sprite 0 rendered on line K-1, flag
            // still stale at dot 0), E(K-1)=false (sprite 0 NOT on K).
            p.sprite_0_on_scanline = true;
            p.oam.sprite_0_found = false;
            p.regs.ppu_status.set(PpuStatus::SPRITE_ZERO_HIT, false);
        };

        let mut a = Ppu::new();
        setup(&mut a);
        a.advance(CYCLES_PER_SCANLINE, &mut m, &mut sink);
        let hit_advance = a.regs.ppu_status.contains(PpuStatus::SPRITE_ZERO_HIT);

        let mut b = Ppu::new();
        setup(&mut b);
        for _ in 0..CYCLES_PER_SCANLINE {
            b.tick(&mut m, &mut sink);
        }
        let hit_tick = b.regs.ppu_status.contains(PpuStatus::SPRITE_ZERO_HIT);

        // Guard against the scenario rotting into a vacuous pass: the
        // per-dot reference MUST latch the hit at x=0 here.
        assert!(
            hit_tick,
            "scenario no longer fires the x=0 sprite-0 hit per-dot; \
             regression test needs re-derivation"
        );
        assert_eq!(
            hit_advance, hit_tick,
            "advance(341) skipped an x=0 sprite-0 hit the per-dot \
             reference latches via the stale dot-0 sprite_0_on_scanline: \
             the Class-2 gate must require BOTH sprite-0 flags clear"
        );
    }

    // ================================================================
    // Event-driven-PPU campaign — Stage 1/2: `advance_to` + predictors.
    // ================================================================

    fn restore_render(state: &State, skip_render: bool) -> Ppu {
        let mut p = Ppu::new();
        p.apply_state(state);
        p.skip_render = skip_render;
        p
    }

    /// `advance_to(cycles + off)` must be observably identical to `off`
    /// sequential `tick`s from the same seed, for arbitrary `off` (incl.
    /// non-multiples of 3 — the sub-cycle bus-catch-up target) and both
    /// render modes.
    fn assert_advance_to_equiv(
        state: &State,
        mapper: &mut MapperEnum,
        off: u64,
        skip_render: bool,
    ) {
        let msnap = mapper.get_state();
        let mut sink = Discard;

        let mut a = restore_render(state, skip_render);
        let target = a.cycles + off;
        a.advance_to(target, mapper, &mut sink);
        assert_eq!(a.cycles, target, "advance_to must land exactly on target");
        let obs_a = observable(&a);

        mapper.apply_state(&msnap);
        let mut b = restore_render(state, skip_render);
        for _ in 0..off {
            b.tick(mapper, &mut sink);
        }
        let obs_b = observable(&b);

        mapper.apply_state(&msnap);
        assert!(
            obs_a == obs_b,
            "advance_to(+{off}) diverged from {off}x tick \
             (skip_render={skip_render}) at post-run scanline={}, dot={}",
            b.scanline,
            b.scanline_cycle(),
        );
    }

    #[test]
    fn advance_to_matches_tick_over_entry_lattice_nrom() {
        let mut m = nrom();
        let lines = [0u16, 7, 8, 30, 100, 239, 240, 241, 242, 260, 261];
        let dots = [0u64, 1, 100, 255, 256, 257, 260, 340];
        // Offsets: sub-cycle (1,2), sub-line, whole-line, multi-line,
        // near-frame, full-frame, and non-multiple-of-3 tails.
        let offs = [1u64, 2, 3, 5, 9, 30, 341, 342, 683, 1024, 6001, 89342];
        for &line in &lines {
            for &dot in &dots {
                if dot >= CYCLES_PER_SCANLINE {
                    continue;
                }
                let s_on = seed(line, dot, true);
                let s_off = seed(line, dot, false);
                for &off in &offs {
                    // skip_render true exercises the closed-form path;
                    // false forces the per-dot reference. Both must match.
                    assert_advance_to_equiv(&s_on, &mut m, off, true);
                    assert_advance_to_equiv(&s_on, &mut m, off, false);
                    assert_advance_to_equiv(&s_off, &mut m, off, true);
                    assert_advance_to_equiv(&s_off, &mut m, off, false);
                }
            }
        }
    }

    #[test]
    fn advance_to_matches_tick_non_batchable_mmc3() {
        // A scanline-IRQ mapper always takes the per-dot reference inside
        // `advance`; advance_to must still equal a tick loop (incl. the
        // mapper's own IRQ-counter mutations), both render modes.
        let mut m = mmc3();
        for &line in &[0u16, 100, 240, 261] {
            for &off in &[1u64, 2, 342, 1024, 6001] {
                assert_advance_to_equiv(&seed(line, 0, true), &mut m, off, true);
                assert_advance_to_equiv(&seed(line, 0, true), &mut m, off, false);
            }
        }
    }

    /// Run per-dot from `state` until `pred(&p)` becomes true or `cap`
    /// ticks elapse; return the `cycles` value at the START of the tick
    /// that first satisfies `pred`. Used to check the event predictors.
    fn run_until<F: Fn(&Ppu) -> bool>(
        mut p: Ppu,
        mapper: &mut MapperEnum,
        cap: u64,
        pred: F,
    ) -> Option<u64> {
        let mut sink = Discard;
        for _ in 0..cap {
            let before = p.cycles;
            p.tick(mapper, &mut sink);
            if pred(&p) {
                return Some(before);
            }
        }
        None
    }

    #[test]
    fn next_vblank_set_dot_matches_actual() {
        let mut m = nrom();
        // Positions strictly before this frame's 241,1: same-frame set,
        // exact (the cross-frame wraparound shares cpu_cycles_until_nmi
        // _fire's documented odd-skip approximation and is not asserted).
        for &line in &[0u16, 50, 100, 239, 240] {
            let mut p = restore(&seed(line, 0, false));
            p.nmi_occurred = false;
            let predicted = p.next_vblank_set_dot();
            let actual = run_until(p, &mut m, 100_000, |p| p.nmi_occurred)
                .expect("vblank set must fire within a frame");
            assert_eq!(
                predicted, actual,
                "next_vblank_set_dot mispredicted from scanline {line}"
            );
        }
    }

    #[test]
    fn next_nmi_edge_dot_matches_actual() {
        let mut m = nrom();
        // nmi_output on + edge ahead → Some(vblank set dot); the edge
        // (nmi_output && nmi_occurred low→high) fires at that dot.
        let mut p = restore(&seed(100, 0, false));
        p.nmi_output = true;
        p.nmi_occurred = false;
        let predicted = p.next_nmi_edge_dot();
        assert_eq!(predicted, Some(p.next_vblank_set_dot()));
        let actual = run_until(p, &mut m, 100_000, |p| {
            p.nmi_output && p.nmi_occurred
        })
        .expect("nmi edge must fire");
        assert_eq!(predicted, Some(actual), "next_nmi_edge_dot mispredicted");

        // nmi_output off → None (no forward edge).
        let mut q = restore(&seed(100, 0, false));
        q.nmi_output = false;
        q.nmi_occurred = false;
        assert_eq!(q.next_nmi_edge_dot(), None);

        // nmi_occurred already latched → None (edge is in the past).
        let mut r = restore(&seed(100, 0, false));
        r.nmi_output = true;
        r.nmi_occurred = true;
        assert_eq!(r.next_nmi_edge_dot(), None);
    }

    #[test]
    fn next_vblank_clear_dot_matches_actual() {
        let mut m = nrom();
        // Seed in vblank (after 241,1) with the sprite-0 hit latched and
        // rendering off, so no path re-sets it before the 261,1 clear.
        for &line in &[242u16, 250, 260] {
            let mut p = restore(&seed(line, 0, false));
            p.regs.ppu_mask = PpuMask::empty();
            p.refresh_ppu_mask_cache();
            p.regs.ppu_status.set(PpuStatus::SPRITE_ZERO_HIT, true);
            let predicted = p.next_vblank_clear_dot();
            let actual = run_until(p, &mut m, 100_000, |p| {
                !p.regs.ppu_status.contains(PpuStatus::SPRITE_ZERO_HIT)
            })
            .expect("vblank/flag clear must fire at 261,1");
            assert_eq!(
                predicted, actual,
                "next_vblank_clear_dot mispredicted from scanline {line}"
            );
        }
    }

    #[test]
    fn next_odd_skip_dot_matches_actual() {
        let mut m = nrom();
        let mut sink = Discard;
        // Count ticks for a whole pre-render line (261 -> 0) in each
        // configuration; assert the odd-frame rendering line is 340 dots
        // (skip fired) and the predictor points at scanline_cycle 339.
        let mut line_len = |frame: u64, rendering: bool| -> (u64, Option<u64>) {
            let mut p = Ppu::new();
            p.scanline = PRE_RENDER_SCANLINE;
            p.scanline_start_cycle = 90_000;
            p.cycles = 90_000;
            p.frame = frame;
            if rendering {
                p.regs.ppu_mask = PpuMask::SHOW_BACKGROUND | PpuMask::SHOW_SPRITES;
            }
            p.refresh_ppu_mask_cache();
            p.skip_render = rendering; // exercise the render mode faithfully
            let predicted = p.next_odd_skip_dot();
            let start = p.cycles;
            let mut n = 0u64;
            while p.scanline == PRE_RENDER_SCANLINE {
                p.tick(&mut m, &mut sink);
                n += 1;
                if n > 400 {
                    break;
                }
            }
            (n, predicted.map(|d| d - start))
        };

        // Odd frame + rendering: 340 dots, skip predicted at offset 339.
        let (n_odd, pred_odd) = line_len(1, true);
        assert_eq!(n_odd, 340, "odd-frame pre-render must skip one dot");
        assert_eq!(pred_odd, Some(339), "odd skip must be predicted at dot 339");

        // Even frame + rendering: full 341 dots, no skip.
        let (n_even, pred_even) = line_len(2, true);
        assert_eq!(n_even, 341, "even-frame pre-render is a full line");
        assert_eq!(pred_even, None);

        // Odd frame + rendering off: no skip (341 dots).
        let (n_off, pred_off) = line_len(1, false);
        assert_eq!(n_off, 341, "no skip when rendering is disabled");
        assert_eq!(pred_off, None);
    }

    // ---- F1 (2026-12-18): OAMADDR decay during rendering ------------

    /// nesdev PPU sprite evaluation: "OAMADDR is set to 0 during dots
    /// 257-320 of the visible and pre-render scanlines" (rendering-
    /// enabled scans). Mesen validation pending.
    #[test]
    fn oamaddr_decays_through_sprite_fetch_window_when_rendering() {
        let mut m = nrom();
        let mut sink = Discard;

        // Rendering on: 64 ticks from dot 257 span the whole window;
        // the address must end at 0.
        let mut p = restore(&seed(5, 257, true));
        p.regs.oam_addr = 0x42;
        for _ in 0..64 {
            p.tick(&mut m, &mut sink); // dots 257..=320
        }
        assert_eq!(p.scanline_cycle(), 321, "window fully covered");
        assert_eq!(p.regs.oam_addr, 0, "OAMADDR must decay to 0 across 257-320");

        // Rendering off: no decay -- the address persists.
        let mut q = restore(&seed(5, 257, false));
        q.regs.oam_addr = 0x42;
        for _ in 0..64 {
            q.tick(&mut m, &mut sink);
        }
        assert_eq!(q.regs.oam_addr, 0x42, "decay must not run with rendering off");

        // The refined skip-render fast path early-returns for most dots
        // of the window; its F1 mirror must keep the decay exact, so a
        // mid-window $2003-style write is re-cleared on the very next
        // dot even when that dot is fast-path-skipped (dot 258 is:
        // 258 % 8 != 0, != 260).
        let mut r = restore(&seed(5, 257, true));
        r.tick(&mut m, &mut sink); // dot 257: full body zeroes
        r.regs.oam_addr = 0x42; // as if a $2003 write landed here
        r.tick(&mut m, &mut sink); // dot 258: fast path -- mirror re-zeroes
        assert_eq!(r.regs.oam_addr, 0, "fast-path dots must decay too");
    }

    // ---- F2 (2026-12-18): sprite-overflow m-quirk --------------------

    /// After 8 sprites are found, the buggy scan latches
    /// SPRITE_OVERFLOW on the 9th in-range Y but does NOT advance m, so
    /// evaluation re-reads the same aliased byte for the rest of the
    /// scan. Hand-computed: 12 sprites with Y=5 on scanline 5 (8x8) --
    /// the 96 read/write pairs of dots 65..=256 copy sprites 0-7 in
    /// pairs 1-32 (n=8, m=0, secondary full); pair 33 reads OAM[8][0]=5,
    /// in range → flag set, m frozen at 0; pairs 34-96 re-read the same
    /// byte and re-latch the same flag. Sprites 9-11 are never reached.
    /// Mesen validation pending.
    #[test]
    fn sprite_overflow_quirk_freezes_m_on_in_range_after_eight() {
        let mut p = restore(&seed(5, 0, true));
        for i in 0..12usize {
            p.oam.primary[i * 4] = 5; // Y = 5 → in range on scanline 5
        }
        p.sprite_evaluation_init();
        for b in p.oam.secondary.iter_mut() {
            *b = 0xFF; // the dots 2..=64 secondary-OAM clear
        }
        for _ in 0..96 {
            p.sprite_evaluation_read_byte();
            p.sprite_evaluation_write_byte();
        }
        assert!(
            p.regs.ppu_status.contains(PpuStatus::SPRITE_OVERFLOW),
            "genuine 9th detection must still latch the flag"
        );
        assert_eq!(p.oam.n, 8, "scan frozen on the 9th sprite (m-quirk)");
        assert_eq!(p.oam.m, 0, "m never advanced past the aliased Y read");
        assert_eq!(p.oam.last_read_byte, 5, "re-reads OAM[8][0]");
    }

    /// Hand-computed wrap: sprites 0-7 in range (fill secondary), 8-63
    /// all out of range. Pairs 1-32 copy the 8; the 64 remaining pairs
    /// walk n through 8..=63 (56 out-of-range advances), wrap 63→0, and
    /// re-scan sprite 0 -- whose Y (=5) is in range, so the buggy re-scan
    /// re-latches SPRITE_OVERFLOW on an already-copied sprite and
    /// freezes (m=0) for the last 8 pairs. This is the documented
    /// "evaluation can restart on the sprites it already saw" exposure.
    /// Mesen validation pending.
    #[test]
    fn sprite_overflow_scan_wraps_63_to_0_and_rescans_sprite0() {
        let mut p = restore(&seed(5, 0, true));
        for i in 0..8usize {
            p.oam.primary[i * 4] = 5; // in range: fill secondary OAM
        }
        for i in 8..64usize {
            p.oam.primary[i * 4] = 250; // out of range for scanline 5
        }
        p.sprite_evaluation_init();
        for b in p.oam.secondary.iter_mut() {
            *b = 0xFF;
        }
        for _ in 0..96 {
            p.sprite_evaluation_read_byte();
            p.sprite_evaluation_write_byte();
        }
        assert!(
            p.regs.ppu_status.contains(PpuStatus::SPRITE_OVERFLOW),
            "the 63→0 wrap re-scan must re-latch on sprite 0's in-range Y"
        );
        assert_eq!(p.oam.n, 0, "frozen on the re-scanned sprite 0");
        assert_eq!(p.oam.m, 0);
    }

    // ---- F3 (2026-12-18): MMC5 rendered-scanline emit ----------------

    /// The PPU-side `on_rendered_scanline` emit at dot 320 must clock
    /// the MMC5 scanline counter exactly once per rendered scanline --
    /// including the F2 freeze case where bg == sp pattern tables (the
    /// MMC3-shaped `on_scanline_tick` heuristic is silent there) -- and
    /// must not double-count when the heuristic also fires (Mapper5's
    /// forwarder is deleted, so `on_scanline_tick` is a no-op for MMC5).
    /// Register state is hand-constructed through MMIO: $5203 = 1
    /// (compare target 1), $5204 = 0x80 (enable). After one rendered
    /// line's dot-320 emit the counter is 1, so $5204 reads
    /// 0xC0 (pending | in-frame). Mesen lockstep validation pending
    /// (no MMC5 tape exists yet).
    #[test]
    fn mmc5_counter_clocks_once_per_rendered_scanline_regardless_of_ppuctrl() {
        let mut sink = Discard;
        // (bg table bit, sp table bit): bg==sp is the F2 freeze case;
        // (0x00, 0x08) makes the heuristic fire at dot 260 (a potential
        // double-count source); (0x10, 0x00) fires at 324 (outside the
        // ticked span).
        for (bg, sp) in [(0x00u8, 0x08u8), (0x10, 0x08), (0x10, 0x00)] {
            let mut m = mmc5();
            m.prg_write_byte(0x5203, 1); // irq_compare = 1
            m.prg_write_byte(0x5204, 0x80); // irq_enable = true
            let mut p = restore(&seed(5, 250, true));
            p.regs.ppu_ctrl.val = bg | sp;
            for _ in 0..71 {
                p.tick(&mut m, &mut sink); // dots 250..=320
            }
            assert_eq!(
                m.prg_read_byte(0x5204),
                0xC0,
                "bg={bg:#02x} sp={sp:#02x}: counter must clock exactly once at dot 320"
            );

            // And once per line, not once per frame: 341 more dots land
            // on line 6's dot 320 → counter = 2. The first read above
            // ACKed line 5's latch, so re-arm the compare to 2 before
            // the second line; its match re-latches pending.
            m.prg_write_byte(0x5203, 2);
            for _ in 0..341 {
                p.tick(&mut m, &mut sink);
            }
            assert_eq!(
                m.prg_read_byte(0x5204),
                0xC0,
                "bg={bg:#02x} sp={sp:#02x}: second line must clock the counter again"
            );
        }

        // Rendering off: no rendered scanline → no clock, not even
        // in-frame.
        let mut m = mmc5();
        m.prg_write_byte(0x5203, 1);
        m.prg_write_byte(0x5204, 0x80);
        let mut p = restore(&seed(5, 250, false));
        for _ in 0..411 {
            p.tick(&mut m, &mut sink);
        }
        assert_eq!(
            m.prg_read_byte(0x5204),
            0x00,
            "no rendered scanline must leave the counter untouched"
        );

        // Pre-render scanline is a rendered scanline too: from counter 0
        // on line 261, the dot-320 emit clocks once.
        let mut m = mmc5();
        m.prg_write_byte(0x5203, 1);
        m.prg_write_byte(0x5204, 0x80);
        let mut p = restore(&seed(261, 250, true));
        for _ in 0..71 {
            p.tick(&mut m, &mut sink);
        }
        assert_eq!(
            m.prg_read_byte(0x5204),
            0xC0,
            "pre-render line must clock the counter once"
        );
    }
}

#[cfg(test)]
mod ppu_coverage_tests {
    use super::*;
    use crate::cartridge::{Cartridge, Mirroring};

    // Minimal NROM cart (32 KB PRG, 8 KB CHR of zeros; flags6=0 -> the
    // default Horizontal mirroring) so the mapper can back CHR/mirror
    // resolution for the memory-map path.
    fn nrom_mapper() -> MapperEnum {
        let mut rom = Vec::new();
        rom.extend_from_slice(b"NES\x1a");
        rom.push(2); // 32 KB PRG
        rom.push(1); // 8 KB CHR
        rom.extend_from_slice(&[0u8; 10]);
        rom.extend(vec![0u8; 32 * 1024]);
        rom.extend(vec![0u8; 8 * 1024]);
        let cart = Cartridge::load(&mut std::io::Cursor::new(rom)).unwrap();
        MapperEnum::from_cartridge(cart).unwrap()
    }

    // ---- Gap 1: VRAM read buffer semantics -------------------------------

    // A $2007 read in the $0000-$3EFF range returns the PREVIOUS buffer
    // contents (one-read delay) and then refills the buffer with the byte
    // at the current VRAM address. Bites if the buffered/return order is
    // swapped so the read returns the freshly-fetched byte immediately.
    #[test]
    fn ppudata_nametable_read_is_one_read_delayed() {
        let mut ppu = Ppu::new();
        let mut mapper = nrom_mapper();
        // Page-0 nametable maps 1:1 to VRAM offsets 0 and 1 under both
        // Horizontal and Vertical, so these bytes are deterministic.
        ppu.mem.vram.write_byte(0, 0xAB);
        ppu.mem.vram.write_byte(1, 0xCD);
        ppu.regs.v = 0x2000;
        ppu.ppu_data_read_buffer = 0x11; // stale seed

        let first = ppu.read_ppu_data_byte(&mut mapper);
        assert_eq!(first, 0x11, "first read must return the stale buffer, not $2000's byte");
        // Buffer now holds $2000's byte; v advanced to $2001.
        let second = ppu.read_ppu_data_byte(&mut mapper);
        assert_eq!(second, 0xAB, "second read returns what the first read buffered");
    }

    // A $2007 read in the palette range $3F00-$3FFF returns the palette
    // byte IMMEDIATELY (no one-read delay) but still refills the buffer
    // with the nametable byte "underneath" (address - $1000). Bites if
    // the palette branch is dropped (would return the stale buffer) or if
    // the underneath refill reads the wrong address.
    #[test]
    fn ppudata_palette_read_is_immediate_and_buffers_underneath() {
        let mut ppu = Ppu::new();
        let mut mapper = nrom_mapper();
        // $2F00 mirrors to physical VRAM 0x700 under Horizontal/Vertical.
        ppu.mem.vram.write_byte(0x700, 0x5C);
        ppu.mem.palette_ram.write_byte(0x3F00, 0x2A);
        ppu.regs.v = 0x3F00;
        ppu.ppu_data_read_buffer = 0x77; // stale seed that must be ignored

        let val = ppu.read_ppu_data_byte(&mut mapper);
        assert_eq!(val, 0x2A, "palette read returns immediately, no one-read delay");
        assert_eq!(
            ppu.ppu_data_read_buffer, 0x5C,
            "palette read refills the buffer from the mirrored nametable underneath ($2F00)"
        );
    }

    // ---- Gap 2: address auto-increment (1 vs 32) -------------------------

    // PPUCTRL bit 2 clear -> $2007 access advances the VRAM address by 1.
    #[test]
    fn ppudata_increment_by_one_when_ctrl_bit2_clear() {
        let mut ppu = Ppu::new();
        let mut mapper = nrom_mapper();
        *ppu.regs.ppu_ctrl = 0x00; // bit 2 clear -> +1
        ppu.regs.v = 0x2000;
        ppu.read_ppu_data_byte(&mut mapper);
        assert_eq!(ppu.regs.v, 0x2001, "increment must be +1 with PPUCTRL bit 2 clear");
    }

    // PPUCTRL bit 2 set -> $2007 access advances the VRAM address by 32.
    #[test]
    fn ppudata_increment_by_thirtytwo_when_ctrl_bit2_set() {
        let mut ppu = Ppu::new();
        let mut mapper = nrom_mapper();
        *ppu.regs.ppu_ctrl = 0x04; // bit 2 set -> +32
        ppu.regs.v = 0x2000;
        ppu.read_ppu_data_byte(&mut mapper);
        assert_eq!(ppu.regs.v, 0x2020, "increment must be +32 with PPUCTRL bit 2 set");
    }

    // The increment also applies on a $2007 WRITE, not just reads.
    #[test]
    fn ppudata_write_also_increments_address() {
        let mut ppu = Ppu::new();
        let mut mapper = nrom_mapper();
        *ppu.regs.ppu_ctrl = 0x04; // +32
        ppu.regs.v = 0x2100;
        ppu.write_ppu_data_byte(&mut mapper, 0x55);
        assert_eq!(ppu.regs.v, 0x2120, "a $2007 write must advance v by the configured stride");
    }

    // ---- Gap 3: increment wrap / address-bus fold ------------------------

    // With rendering disabled the $2007 stride is a plain arithmetic add:
    // stepping +32 walks coarse-Y past 29 and 30 into the attribute region
    // and only rolls the nametable-select bit on natural carry — it does
    // NOT apply the rendering-time coarse-Y=29 skip. Bites if the plain
    // increment is ever routed through the inc_y wrap helper.
    #[test]
    fn nonrendering_increment_walks_rows_without_coarse_y_skip() {
        let mut ppu = Ppu::new();
        *ppu.regs.ppu_ctrl = 0x04; // +32 (one row per step)
        assert!(!ppu.rendering_enabled(), "test assumes rendering off");
        ppu.regs.v = 0x2000 | (29u16 << 5); // coarse-Y = 29
        ppu.inc_ppu_addr();
        assert_eq!(ppu.regs.v, 0x2000 | (30u16 << 5), "+32 walks coarse-Y 29 -> 30, no skip");
        ppu.inc_ppu_addr();
        assert_eq!(ppu.regs.v, 0x2000 | (31u16 << 5), "+32 walks coarse-Y 30 -> 31");
        ppu.inc_ppu_addr();
        assert_eq!(ppu.regs.v, 0x2400, "coarse-Y 31 + 32 carries into the nametable-select bit");
    }

    // The PPU address bus is 14 bits: MemMap folds any access mod $4000.
    // Bites if the top-level `& 0x3FFF` mask is widened/removed (a
    // $6800 access would then miss the $2800 physical byte, or panic).
    #[test]
    fn ppu_address_bus_folds_mod_0x4000() {
        let mut ppu = Ppu::new();
        let mut mapper = nrom_mapper();
        ppu.mem.write_byte(&mut mapper, 0x2800, 0x9E);
        let wrapped = ppu.mem.read_byte(&mut mapper, 0x6800); // 0x6800 & 0x3FFF == 0x2800
        assert_eq!(wrapped, 0x9E, "PPU address bus must fold accesses mod $4000");
    }

    // ---- Gap 4: palette mirroring ($3F10/$14/$18/$1C -> $3F00/$04/$08/$0C)

    // The universal-backdrop entries at $3F10/$3F14/$3F18/$3F1C alias the
    // backdrops at $3F00/$3F04/$3F08/$3F0C. Bites if the branchless mirror
    // fold in PaletteRam::index drops or mis-targets bit 4.
    #[test]
    fn palette_backdrop_entries_mirror_to_lower_half() {
        for (mirror, base) in [
            (0x3F10u16, 0x3F00u16),
            (0x3F14, 0x3F04),
            (0x3F18, 0x3F08),
            (0x3F1C, 0x3F0C),
        ] {
            let mut ppu = Ppu::new();
            ppu.mem.palette_ram.write_byte(base, 0x0A);
            ppu.mem.palette_ram.write_byte(mirror, 0x15); // must alias `base`
            assert_eq!(
                ppu.mem.palette_ram.read_byte(base), 0x15,
                "${mirror:04X} must write through to ${base:04X}"
            );
            assert_eq!(
                ppu.mem.palette_ram.read_byte(mirror), 0x15,
                "${mirror:04X} reads its aliased backdrop"
            );
        }
    }

    // Non-backdrop palette entries are independent: $3F15 must NOT alias
    // $3F05 (only the multiples-of-4 in the upper half mirror down).
    #[test]
    fn palette_non_backdrop_entries_are_independent() {
        let mut ppu = Ppu::new();
        ppu.mem.palette_ram.write_byte(0x3F05, 0x30);
        ppu.mem.palette_ram.write_byte(0x3F15, 0x31); // distinct cell
        assert_eq!(
            ppu.mem.palette_ram.read_byte(0x3F05), 0x30,
            "$3F15 is not a mirror of $3F05 — only $3F10/14/18/1C mirror"
        );
    }

    // ---- Gap 5: scroll/address write toggle (w latch) --------------------

    // $2005 first write loads coarse-X + fine-X and flips w; second write
    // loads coarse-Y + fine-Y and flips w back. Bites if the two writes'
    // t/x routing is swapped or the toggle fails to alternate.
    #[test]
    fn ppuscroll_write_toggle_routes_first_then_second() {
        let mut ppu = Ppu::new();
        ppu.regs.t = 0;
        ppu.regs.w = WriteToggle::FirstWrite;

        ppu.write_ppu_scroll(0x7D); // coarse-X = 0x0F, fine-X = 5
        assert_eq!(ppu.regs.x, 0x05, "first $2005 write sets fine-X");
        assert_eq!(ppu.regs.t & 0x001F, 0x0F, "first $2005 write sets coarse-X in t");
        assert!(matches!(ppu.regs.w, WriteToggle::SecondWrite), "w flips to second after first write");

        ppu.write_ppu_scroll(0x5E); // fine-Y = 6, coarse-Y = 0x0B
        assert_eq!(ppu.regs.t, 0x616F, "second $2005 write folds coarse-Y + fine-Y into t");
        assert!(matches!(ppu.regs.w, WriteToggle::FirstWrite), "w flips back to first after second write");
    }

    // $2006 first write is the high 6 bits of t; second write is the low 8
    // and copies t into v. Bites if the hi/lo routing is swapped or the
    // t->v transfer is dropped.
    #[test]
    fn ppuaddr_write_toggle_routes_hi_then_lo_and_copies_v() {
        let mut ppu = Ppu::new();
        ppu.regs.t = 0;
        ppu.regs.v = 0;
        ppu.regs.w = WriteToggle::FirstWrite;

        ppu.write_ppu_addr(0x3C); // high byte (masked to 6 bits)
        assert_eq!(ppu.regs.t, 0x3C00, "first $2006 write is the high 6 bits of t");
        assert!(matches!(ppu.regs.w, WriteToggle::SecondWrite));

        ppu.write_ppu_addr(0xA5); // low byte
        assert_eq!(ppu.regs.t, 0x3CA5, "second $2006 write is the low 8 bits of t");
        assert_eq!(ppu.regs.v, 0x3CA5, "second $2006 write copies t into v");
        assert!(matches!(ppu.regs.w, WriteToggle::FirstWrite));
    }

    // Reading $2002 (PPUSTATUS) resets the shared write toggle to the
    // first-write state. Bites if read_ppu_status stops clearing w — a
    // classic scroll-glitch regression.
    #[test]
    fn status_read_resets_write_toggle() {
        let mut ppu = Ppu::new();
        ppu.regs.w = WriteToggle::FirstWrite;
        ppu.write_ppu_addr(0x20); // leaves w in SecondWrite
        assert!(matches!(ppu.regs.w, WriteToggle::SecondWrite), "precondition: one $2006 write pending");
        let _ = ppu.read_ppu_status();
        assert!(matches!(ppu.regs.w, WriteToggle::FirstWrite), "$2002 read must reset the w latch");
    }

    // ---- Gap 6: coarse-X / coarse-Y increment helpers --------------------

    // Coarse-X below 31 just increments; the horizontal nametable bit is
    // untouched.
    #[test]
    fn inc_coarse_x_plain_increment_below_31() {
        let mut ppu = Ppu::new();
        ppu.regs.v = 0x0005; // coarse-X = 5
        ppu.inc_coarse_x_with_wrap();
        assert_eq!(ppu.regs.v, 0x0006, "coarse-X < 31 increments in place");
    }

    // Coarse-X at 31 wraps to 0 and toggles the horizontal nametable bit
    // ($0400). Bites if the wrap fails to clear coarse-X or forgets the NT
    // flip.
    #[test]
    fn inc_coarse_x_wraps_at_31_and_toggles_horizontal_nametable() {
        let mut ppu = Ppu::new();
        ppu.regs.v = 0x001F; // coarse-X = 31, NT bit clear
        ppu.inc_coarse_x_with_wrap();
        assert_eq!(ppu.regs.v, 0x0400, "coarse-X 31 -> 0 and flips the horizontal nametable bit");
    }

    // Fine-Y below 7 increments the fine-Y field ($1000 step) and leaves
    // coarse-Y alone.
    #[test]
    fn inc_y_increments_fine_y_below_7() {
        let mut ppu = Ppu::new();
        ppu.regs.v = 0x0000; // fine-Y = 0
        ppu.inc_y_with_wrap();
        assert_eq!(ppu.regs.v, 0x1000, "fine-Y < 7 increments the fine-Y field");
    }

    // Coarse-Y = 29 with fine-Y wrapping: coarse-Y resets to 0 AND the
    // vertical nametable bit ($0800) toggles (the 30-row visible field).
    // Bites if the 29-special-case is lost (would leak into the attribute
    // rows) or the NT toggle is dropped.
    #[test]
    fn inc_y_wraps_at_coarse_y_29_and_toggles_vertical_nametable() {
        let mut ppu = Ppu::new();
        ppu.regs.v = 0x7000 | (29u16 << 5); // fine-Y = 7, coarse-Y = 29
        ppu.inc_y_with_wrap();
        assert_eq!(ppu.regs.v, 0x0800, "coarse-Y 29 -> 0, fine-Y -> 0, vertical NT toggled");
    }

    // Coarse-Y = 31 (in the attribute region) with fine-Y wrapping: coarse-Y
    // resets to 0 with NO nametable toggle. Bites if 31 is treated like 29.
    #[test]
    fn inc_y_wraps_at_coarse_y_31_without_nametable_toggle() {
        let mut ppu = Ppu::new();
        ppu.regs.v = 0x7000 | (31u16 << 5); // fine-Y = 7, coarse-Y = 31
        ppu.inc_y_with_wrap();
        assert_eq!(ppu.regs.v, 0x0000, "coarse-Y 31 -> 0, fine-Y -> 0, no NT toggle");
    }

    // ---- Gap 7: nametable mirroring dispatch -----------------------------

    // Horizontal mirroring: NT0 & NT1 share the lower 1 KB bank, NT2 & NT3
    // share the upper bank; the intra-page offset is preserved.
    #[test]
    fn mirroring_horizontal_pairs_top_and_bottom() {
        let m = Mirroring::Horizontal;
        assert_eq!(m.mirror_address(0x2000), 0x000, "NT0 -> bank 0");
        assert_eq!(m.mirror_address(0x2400), 0x000, "NT1 -> bank 0 (shares with NT0)");
        assert_eq!(m.mirror_address(0x2800), 0x400, "NT2 -> bank 1");
        assert_eq!(m.mirror_address(0x2C00), 0x400, "NT3 -> bank 1 (shares with NT2)");
        assert_eq!(m.mirror_address(0x2456), 0x056, "offset within the page is preserved");
    }

    // Vertical mirroring: NT0 & NT2 share the lower bank, NT1 & NT3 share
    // the upper bank.
    #[test]
    fn mirroring_vertical_pairs_left_and_right() {
        let m = Mirroring::Vertical;
        assert_eq!(m.mirror_address(0x2000), 0x000, "NT0 -> bank 0");
        assert_eq!(m.mirror_address(0x2400), 0x400, "NT1 -> bank 1");
        assert_eq!(m.mirror_address(0x2800), 0x000, "NT2 -> bank 0 (shares with NT0)");
        assert_eq!(m.mirror_address(0x2C00), 0x400, "NT3 -> bank 1 (shares with NT1)");
    }

    // Single-screen lower/upper collapse all four nametables to one bank.
    #[test]
    fn mirroring_single_screen_collapses_to_one_bank() {
        let lower = Mirroring::OneScreenLower;
        let upper = Mirroring::OneScreenUpper;
        for nt in [0x2000u16, 0x2400, 0x2800, 0x2C00] {
            let offset = nt & 0x03FF;
            assert_eq!(lower.mirror_address(nt), offset, "single-screen lower stays in bank 0");
            assert_eq!(upper.mirror_address(nt), 0x400 + offset, "single-screen upper stays in bank 1");
        }
        assert_eq!(Mirroring::OneScreenLower.mirror_address(0x2456), 0x056);
        assert_eq!(Mirroring::OneScreenUpper.mirror_address(0x2456), 0x456);
    }

    // Four-screen mirroring is identity over the four distinct 1 KB pages;
    // the $3000-$3EFF range folds down onto $2000-$2EFF first.
    #[test]
    fn mirroring_four_screen_is_identity_after_fold() {
        let m = Mirroring::FourScreen;
        assert_eq!(m.mirror_address(0x2000), 0x000);
        assert_eq!(m.mirror_address(0x2400), 0x400);
        assert_eq!(m.mirror_address(0x2800), 0x800);
        assert_eq!(m.mirror_address(0x2C00), 0xC00);
        // $3456 folds to $2456 before dispatch.
        assert_eq!(m.mirror_address(0x3456), m.mirror_address(0x2456), "$3xxx folds onto $2xxx");
    }
}

// Test-only access to the private odometer scratch, shared with the
// serialize tests (the restore-path regressions drive folds through
// `apply_decoded`, which lives outside this module).
#[cfg(test)]
impl Ppu {
    /// Feed one whole visible frame of identical line votes and fold.
    pub(crate) fn odo_test_fold_uniform(&mut self, x: i32, y: i32) {
        self.odo_line_x.iter_mut().for_each(|v| *v = x);
        self.odo_line_y.iter_mut().for_each(|v| *v = y);
        self.odo_line_n = 240;
        self.odo_fold_frame();
    }

    /// Seed `n` in-flight line votes at origin (x, y) without folding —
    /// the shape of a worker abandoned mid-frame by a cycle-locked save.
    pub(crate) fn odo_test_seed_lines(&mut self, n: usize, x: i32, y: i32) {
        let n = n.min(240);
        self.odo_line_x[..n].iter_mut().for_each(|v| *v = x);
        self.odo_line_y[..n].iter_mut().for_each(|v| *v = y);
        self.odo_line_n = n;
    }

    pub(crate) fn odo_test_line_n(&self) -> usize {
        self.odo_line_n
    }
}

#[cfg(test)]
mod odometer_tests {
    use super::*;

    fn odo_ppu() -> Ppu {
        let mut p = Ppu::new();
        p.odometer_enabled = true;
        // Rendering must be on for lines to vote (blank-frame guard).
        p.regs.ppu_mask.insert(PpuMask::SHOW_BACKGROUND);
        p.refresh_ppu_mask_cache();
        p
    }

    /// Feed one whole frame of identical line samples and fold.
    fn fold_uniform_frame(p: &mut Ppu, x: i32, y: i32) {
        p.odo_line_x.iter_mut().for_each(|v| *v = x);
        p.odo_line_y.iter_mut().for_each(|v| *v = y);
        p.odo_line_n = 240;
        p.odo_fold_frame();
    }

    #[test]
    fn mode_picks_majority_value() {
        let mut vals = [7i32; 240];
        // HUD: 40 lines locked at 0 must not outvote 200 playfield lines.
        vals[..40].iter_mut().for_each(|v| *v = 0);
        assert_eq!(Ppu::odo_mode(&vals), 7);
    }

    #[test]
    fn mode_tie_breaks_on_longest_run_deterministically() {
        // Exact tie 120/120: sort-based scan keeps the first (smallest)
        // run — what matters is that it is deterministic, not which.
        let mut vals = [0i32; 240];
        vals[120..].iter_mut().for_each(|v| *v = 9);
        let m = Ppu::odo_mode(&vals);
        assert_eq!(m, Ppu::odo_mode(&vals));
        assert!(m == 0 || m == 9);
    }

    #[test]
    fn capture_line_decodes_loopy_v() {
        let mut p = odo_ppu();
        p.scanline = 0;
        // coarse X = 3, fine x = 5, NT bit 10 set -> x = 256 + 24 + 5
        p.regs.v = (1 << 10) | 3;
        p.regs.x = 5;
        p.odo_capture_line();
        assert_eq!(p.odo_line_x[0], 256 + 3 * 8 + 5);
        // coarse Y = 2, fine Y = 4, NT bit 11 set -> y = 240 + 16 + 4,
        // normalized by scanline index (0 here). Samples compact, so
        // this second capture lands at index 1.
        p.regs.v = (1 << 11) | (4 << 12) | (2 << 5);
        p.odo_capture_line();
        assert_eq!(p.odo_line_n, 2);
        assert_eq!(p.odo_line_y[1], 240 + 2 * 8 + 4);
    }

    #[test]
    fn capture_line_normalizes_y_by_scanline() {
        let mut p = odo_ppu();
        p.scanline = 37;
        // Origin y=100: at line 37 the hardware v carries y=137.
        let y = 137;
        p.regs.v = (((y % 240) / 8) << 5 | (y % 240) % 8 << 12) as u16;
        p.odo_capture_line();
        // Compacted: first valid sample of the frame -> index 0.
        assert_eq!(p.odo_line_y[0], 100);
    }

    #[test]
    fn first_fold_establishes_anchor_without_delta() {
        let mut p = odo_ppu();
        fold_uniform_frame(&mut p, 300, 100);
        assert_eq!((p.odometer_x, p.odometer_y), (0, 0));
    }

    #[test]
    fn rightward_seam_wrap_accumulates_forward() {
        let mut p = odo_ppu();
        fold_uniform_frame(&mut p, 504, 0);
        fold_uniform_frame(&mut p, 8, 0); // 504 -> 8 across the 512 seam
        assert_eq!(p.odometer_x, 16);
        assert_eq!(p.odometer_y, 0);
    }

    #[test]
    fn leftward_seam_wrap_accumulates_backward() {
        let mut p = odo_ppu();
        fold_uniform_frame(&mut p, 8, 0);
        fold_uniform_frame(&mut p, 504, 0);
        assert_eq!(p.odometer_x, -16);
    }

    #[test]
    fn vertical_wrap_uses_480_modulus() {
        let mut p = odo_ppu();
        fold_uniform_frame(&mut p, 0, 470);
        fold_uniform_frame(&mut p, 0, 10); // 470 -> 10 across the 480 seam
        assert_eq!(p.odometer_y, 20);
    }

    #[test]
    fn attribute_row_endpoint_switches_to_512_modulus() {
        let mut p = odo_ppu();
        // An endpoint in coarse-Y 30..31 territory (origin >= 480) must
        // widen the modulus to 512, matching the hardware wrap at 31.
        fold_uniform_frame(&mut p, 0, 500);
        fold_uniform_frame(&mut p, 0, 505);
        assert_eq!(p.odometer_y, 5);
        // and the delta out of the attribute rows stays small-signed:
        fold_uniform_frame(&mut p, 0, 2); // 505 -> 2 over mod 512 = +9
        assert_eq!(p.odometer_y, 14);
    }

    #[test]
    fn disabled_odometer_folds_nothing() {
        let mut p = Ppu::new();
        assert!(!p.odometer_enabled);
        fold_uniform_frame(&mut p, 300, 100);
        fold_uniform_frame(&mut p, 316, 100);
        assert_eq!((p.odometer_x, p.odometer_y), (0, 0));
        assert!(!p.odo_have_prev);
    }

    #[test]
    fn blank_frame_reanchors_instead_of_integrating() {
        let mut p = odo_ppu();
        fold_uniform_frame(&mut p, 300, 0);
        fold_uniform_frame(&mut p, 316, 0);
        assert_eq!(p.odometer_x, 16);
        // Death fade: only 40 rendered lines carrying garbage scroll.
        p.odo_line_x.iter_mut().for_each(|v| *v = 999);
        p.odo_line_n = 40;
        p.odo_fold_frame();
        assert_eq!(p.odometer_x, 16, "blank frame must not integrate");
        assert!(!p.odo_have_prev, "blank frame must drop the anchor");
        // Respawn renders at scroll 0: re-anchor, still no delta.
        fold_uniform_frame(&mut p, 0, 0);
        assert_eq!(p.odometer_x, 16);
        // ...and motion resumes normally from the new anchor.
        fold_uniform_frame(&mut p, 8, 0);
        assert_eq!(p.odometer_x, 24);
    }

    #[test]
    fn unrendered_lines_do_not_vote() {
        let mut p = odo_ppu();
        p.scanline = 0;
        p.regs.v = 3;
        p.odo_capture_line();
        assert_eq!(p.odo_line_n, 1);
        p.regs.ppu_mask.remove(PpuMask::SHOW_BACKGROUND);
        p.refresh_ppu_mask_cache();
        p.odo_capture_line();
        assert_eq!(p.odo_line_n, 1, "disabled rendering must not sample");
    }

    #[test]
    fn rendered_cut_bumps_scene_and_does_not_integrate() {
        let mut p = odo_ppu();
        fold_uniform_frame(&mut p, 300, 0);
        fold_uniform_frame(&mut p, 316, 0);
        assert_eq!((p.odometer_x, p.odometer_scene), (16, 0));
        // A wipe teleports the modal origin far beyond hardware speed.
        fold_uniform_frame(&mut p, 100, 0);
        assert_eq!(p.odometer_x, 16, "cut must not integrate");
        assert_eq!(p.odometer_scene, 1);
        // Motion resumes from the new anchor in the new scene.
        fold_uniform_frame(&mut p, 108, 0);
        assert_eq!((p.odometer_x, p.odometer_scene), (24, 1));
    }

    #[test]
    fn blank_gap_does_not_bump_scene() {
        let mut p = odo_ppu();
        fold_uniform_frame(&mut p, 300, 0);
        p.odo_line_n = 40;   // death fade: mostly blank
        p.odo_fold_frame();
        fold_uniform_frame(&mut p, 0, 0); // respawn far away, re-anchor
        assert_eq!(p.odometer_scene, 0, "blank re-anchor is not a cut");
    }

    #[test]
    fn a_restore_does_not_fabricate_a_blank_fold() {
        // THE MEASURED DEFECT. clear_detect's differential input-lock
        // probe save/load_states twice every 20 frames; before the
        // splice flag existed odo_blank rose by exactly 1 per probe, so
        // a Bubble Bobble replay that produced ZERO real blackouts
        // before its clear read a null of ~100 of them. A signal cannot
        // be calibrated against a null its own observer manufactures.
        let mut p = odo_ppu();
        fold_uniform_frame(&mut p, 0, 0);
        fold_uniform_frame(&mut p, 8, 0);
        let before = p.odo_blank;
        let saved = p.get_odo_state();

        // Restore lands mid-visible-frame, so the frame that folds next
        // carries only the lines that happened after the splice.
        p.apply_odo_state(&saved);
        p.odo_line_n = 90;
        p.odo_fold_frame();
        assert_eq!(p.odo_blank, before,
                   "a spliced partial frame is not a blackout");

        // ...and only the FIRST fold is excused: a real blackout on the
        // very next frame still counts, so the flag cannot be a blanket
        // mute.
        p.odo_line_n = 90;
        p.odo_fold_frame();
        assert_eq!(p.odo_blank, before + 1,
                   "the second short fold is a real blackout");
    }

    #[test]
    fn odo_blank_counts_exactly_the_dropped_folds() {
        let mut p = odo_ppu();
        assert_eq!(p.odo_blank, 0);

        // n < 120: a dropped fold (death fade / level-load blackout).
        p.odo_line_n = 119;
        p.odo_fold_frame();
        assert_eq!(p.odo_blank, 1, "a 119-line fold is the blackout branch");
        assert!(!p.odo_have_prev, "a blank fold must not anchor");

        // The boundary itself (n == 120) takes the RENDERED path, not
        // the blank one. This is also the first-ever rendered fold, so
        // it only establishes the anchor (nothing to diff yet) -- must
        // not bump the blank counter either way.
        p.odo_line_x[..120].iter_mut().for_each(|v| *v = 0);
        p.odo_line_n = 120;
        p.odo_fold_frame();
        assert_eq!(p.odo_blank, 1, "n == 120 is rendered, not blank");
        assert!(p.odo_have_prev, "the rendered fold must anchor");

        // Ordinary motion well under the 64px cut threshold -- another
        // rendered fold, still must not bump it.
        fold_uniform_frame(&mut p, 8, 0);
        assert_eq!(p.odo_blank, 1);
        assert_eq!(p.odometer_scene, 0, "sanity: ordinary motion is not a cut");

        // A rendered fold that DOES trigger a scene cut is independent
        // evidence from a blank fold -- must still not bump odo_blank.
        fold_uniform_frame(&mut p, 900, 0);
        assert_eq!(p.odometer_scene, 1, "sanity: the teleport did cut");
        assert_eq!(p.odo_blank, 1, "a rendered cut must not bump odo_blank");

        // A second, third blackout in a row counts every one of them --
        // this is a counter, not a flag.
        p.odo_line_n = 0;
        p.odo_fold_frame();
        p.odo_line_n = 50;
        p.odo_fold_frame();
        assert_eq!(p.odo_blank, 3);
    }

    #[test]
    fn odo_state_round_trips() {
        let mut p = odo_ppu();
        fold_uniform_frame(&mut p, 100, 0);
        fold_uniform_frame(&mut p, 132, 0);
        // Set directly rather than through an actual blank fold: a real
        // fold would also drop `have_prev`, which would change what the
        // rest of THIS test (anchor continuity) is exercising. blank is
        // an independent counter, not entangled with the fold anchor.
        p.odo_blank = 4;
        let snap = p.get_odo_state();
        assert_eq!(snap.odometer_x, 32);
        assert_eq!(snap.blank, 4);

        let mut q = Ppu::new();
        q.apply_odo_state(&snap);
        assert!(q.odometer_enabled);
        assert_eq!(q.odometer_x, 32);
        assert_eq!(q.odo_blank, 4, "blank count must survive a restore");
        // Restored anchor continues seamlessly: next frame at 140 adds 8.
        fold_uniform_frame(&mut q, 140, 0);
        assert_eq!(q.odometer_x, 40);
    }

    // Audit 2026-08 regression: cycle-locked saves land mid-visible-
    // frame, so a restore target can hold line votes from its own
    // abandoned frame. apply_odo_state must drop them or the dead
    // timeline shares (and can win) the first post-restore fold.
    #[test]
    fn restore_does_not_mix_stale_line_votes_into_first_fold() {
        // Source machine: anchored at origin 300, scene 0.
        let mut src = odo_ppu();
        fold_uniform_frame(&mut src, 292, 0);
        fold_uniform_frame(&mut src, 300, 0);
        let snap = src.get_odo_state();
        assert_eq!(snap.scene, 0);

        // Destination worker abandoned mid-frame: 130 stale votes at
        // origin 999 from its own (dead) timeline.
        let mut dst = odo_ppu();
        dst.odo_line_x[..130].iter_mut().for_each(|v| *v = 999);
        dst.odo_line_y[..130].iter_mut().for_each(|v| *v = 0);
        dst.odo_line_n = 130;

        dst.apply_odo_state(&snap);

        // Post-restore lines vote the true origin 300 (a full frame of
        // them now that the scratch was cleared).
        let n0 = dst.odo_line_n;
        for i in n0..240 {
            dst.odo_line_x[i] = 300;
            dst.odo_line_y[i] = 0;
        }
        dst.odo_line_n = 240;
        dst.odo_fold_frame();

        assert_eq!(
            dst.odometer_scene, 0,
            "phantom scene bump: stale dead-timeline votes won the fold (modal x = {})",
            dst.odo_last_mx
        );
        // snap carried +8 (292 -> 300); the fold at 300 adds nothing.
        assert_eq!(dst.odometer_x, 8, "restored anchor must integrate no delta");
    }

    #[test]
    fn restore_clears_line_scratch() {
        let mut src = odo_ppu();
        fold_uniform_frame(&mut src, 300, 0);
        let snap = src.get_odo_state();
        let mut dst = odo_ppu();
        dst.odo_line_n = 130;
        dst.apply_odo_state(&snap);
        assert_eq!(dst.odo_line_n, 0, "apply_odo_state must clear line scratch");
    }

    #[test]
    fn reanchor_drops_anchor_and_scratch_but_keeps_accumulator() {
        let mut p = odo_ppu();
        fold_uniform_frame(&mut p, 300, 0);
        fold_uniform_frame(&mut p, 316, 0);
        assert_eq!(p.odometer_x, 16);
        p.odo_line_n = 87; // mid-frame votes in flight

        p.odo_reanchor();

        assert!(p.odometer_enabled, "reanchor must not disable");
        assert_eq!(p.odometer_x, 16, "accumulator survives");
        assert!(!p.odo_have_prev, "fold anchor dropped");
        assert_eq!(p.odo_line_n, 0, "line scratch dropped");
        // Next fold re-anchors instead of integrating.
        fold_uniform_frame(&mut p, 380, 0);
        assert_eq!(p.odometer_x, 16);
        assert_eq!(p.odometer_scene, 0);
    }
}
