//! Rung-0 batchable-fraction profiler for the event-driven-PPU
//! catch-up campaign (docs/proposals/ppu_event_driven_catchup.md).
//!
//! Boots a ROM, applies an optional in-game start state, warms up, then
//! runs the skip-render (training) workload while the `ppu_batch_stats`
//! instrumentation classifies every visible scanline by the
//! observable-event classes that would force a per-dot advance. Prints
//! the per-class histogram and the resulting batchable fraction — the
//! share of visible lines a scanline-granular `advance` (Rung 1/2/3)
//! could fast-forward in closed form. These numbers validate or refute
//! the Rung 1-2 gain projections, so they are measured over PROF_REPS
//! consecutive windows and printed as mean and sample sd across the
//! windows: one window's count says nothing about how stable it is.
//!
//! Build + run (the feature is required — a plain build prints a hint):
//!   cargo run --release --features ppu_batch_stats \
//!     --example ppu_batch_profile
//!
//! Env vars:
//!   PROF_ROM    = path to the .nes ROM (required in practice)
//!   PROF_STATE  = path to an NCST start state, or "none"/unset for
//!                 power-on (a longer warm-up is used then)
//!   PROF_FRAMES = visible frames per measurement window (default 900)
//!   PROF_REPS   = measurement windows, run back to back (default 5)
//!   PROF_FS     = frame_skip cadence for the skip-render loop (16)
//!   PROF_WARM   = warm-up frames before the measurement window
//!                 (default 120 with a state, 400 without)

#[cfg(feature = "ppu_batch_stats")]
mod imp {
    use nes_core::cartridge::Cartridge;
    use nes_core::nes::Nes;
    use nes_core::ppu;
    use nes_core::sink::{AudioSink, Xrgb8888VideoSink};

    const FRAME_PIXELS: usize = ppu::SCREEN_WIDTH * ppu::SCREEN_HEIGHT;
    const CPU_CYCLES_PER_FRAME: usize = 29781;

    struct Null;
    impl AudioSink for Null {
        fn write_sample(&mut self, _: f32) {}
        fn samples_written(&self) -> usize {
            0
        }
    }

    fn load_state(nes: &mut Nes, path: &str) {
        let raw = std::fs::read(path).expect("state file");
        // Strip repeated NCST\x01 prefixes (mirror python.rs loader).
        let magic = b"NCST\x01";
        let mut body = &raw[..];
        while body.len() >= magic.len() && &body[..magic.len()] == magic {
            body = &body[magic.len()..];
        }
        let state: nes_core::nes::State =
            bincode::deserialize(body).expect("bincode state");
        nes.apply_state(&state);
    }

    /// One frame of cycle-locked advance, mirroring
    /// python.rs::advance_one_frame. `skip` toggles the PPU pixel-write
    /// fast path (the training / spectator-subframe behaviour).
    #[inline]
    fn advance_one_frame(
        nes: &mut Nes,
        video_buf: &mut [u32],
        audio: &mut Null,
        target: &mut usize,
        skip: bool,
    ) {
        nes.set_skip_render(skip);
        let mut video = Xrgb8888VideoSink::new(video_buf);
        *target += CPU_CYCLES_PER_FRAME;
        let margin = nes.asm_bulk_cycles_margin();
        while nes.cycles + margin < *target {
            if nes.oam_dma.active {
                nes.tick(&mut video, audio);
            } else {
                nes.step(&mut video, audio);
            }
        }
        while nes.cycles < *target {
            nes.tick(&mut video, audio);
        }
    }

    fn pct(num: u64, den: u64) -> f64 {
        if den == 0 {
            0.0
        } else {
            100.0 * num as f64 / den as f64
        }
    }

    /// Mean and sample standard deviation (n - 1) of one value per window.
    fn mean_sd(xs: &[f64]) -> (f64, f64) {
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        let sd = if xs.len() > 1 {
            (xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)).sqrt()
        } else {
            0.0
        };
        (mean, sd)
    }

    fn fmt_list(xs: &[f64]) -> String {
        xs.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" ")
    }

    pub fn run() {
        let rom = std::env::var("PROF_ROM")
            .unwrap_or_else(|_| "roms/Super Mario Bros. (World).nes".into());
        let state = std::env::var("PROF_STATE").unwrap_or_default();
        let have_state = !state.is_empty() && state != "none";
        let frames: usize = std::env::var("PROF_FRAMES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(900);
        let fs: usize = std::env::var("PROF_FS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16)
            .max(1);
        let warm: usize = std::env::var("PROF_WARM")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(if have_state { 120 } else { 400 });
        let reps: usize = std::env::var("PROF_REPS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5)
            .max(1);

        let bytes = std::fs::read(&rom).unwrap_or_else(|e| panic!("read rom {rom}: {e}"));
        let cart = Cartridge::load(&mut std::io::Cursor::new(bytes)).expect("ines");
        let mut nes = Nes::new(cart);
        if have_state {
            load_state(&mut nes, &state);
        }

        let mut video_buf = vec![0u32; FRAME_PIXELS];
        let mut audio = Null;
        let mut target = nes.cycles;

        // Warm-up: reach steady in-game rendering before measuring.
        for _ in 0..warm {
            advance_one_frame(&mut nes, &mut video_buf, &mut audio, &mut target, false);
        }

        // Measure the skip-render workload: skip on all but the last
        // frame of each frame_skip batch (the trainer / spectator path).
        // One window is one sample; `reps` windows run back to back on
        // the same warmed-up machine and the spread across them is what
        // says whether the fraction is stable.
        let mut windows: Vec<ppu::PpuBatchStats> = Vec::with_capacity(reps);
        for _ in 0..reps {
            nes.ppu.reset_batch_stats();
            for i in 0..frames {
                let is_last = (i % fs) == fs - 1;
                advance_one_frame(&mut nes, &mut video_buf, &mut audio, &mut target, !is_last);
            }
            windows.push(nes.ppu.batch_stats());
        }

        let total_frames: u64 = windows.iter().map(|s| s.frames).sum();
        let v: u64 = windows.iter().map(|s| s.visible_lines).sum();

        println!("== ppu_batch_profile (Rung-0 batchable fraction) ==");
        println!("rom:    {rom}");
        println!(
            "state:  {}",
            if have_state { state.as_str() } else { "(power-on)" }
        );
        println!(
            "frames: {total_frames} measured over {reps} windows of {frames} \
             ({v} visible scanlines; fs={fs}, warm={warm})"
        );
        println!();
        println!(
            "  {:<26} {:>12} {:>9} {:>8} {:>10}",
            "event class", "lines", "%visible", "sd", "per-frame"
        );
        // Per class: lines summed over all windows, %visible as mean and
        // sample sd across windows, per-frame from the summed counts.
        let row = |name: &str, get: fn(&ppu::PpuBatchStats) -> u64| {
            let n: u64 = windows.iter().map(|s| get(s)).sum();
            let pf = if total_frames == 0 { 0.0 } else { n as f64 / total_frames as f64 };
            let per_window: Vec<f64> =
                windows.iter().map(|s| pct(get(s), s.visible_lines)).collect();
            let (mean, sd) = mean_sd(&per_window);
            println!("  {name:<26} {n:>12} {mean:>8.2}% {sd:>8.2} {pf:>10.2}");
        };
        row("mid-line MMIO (any)", |s| s.lines_mmio);
        row("  -- $2000-7 reg write", |s| s.lines_reg_write);
        row("  -- $2002 status read", |s| s.lines_status_read);
        row("  -- rendering toggle", |s| s.lines_render_toggle);
        row("sprite-0 pre-hit line", |s| s.lines_sprite0_prehit);
        row("sprite-overflow line", |s| s.lines_overflow);
        row("A12 scanline-IRQ line", |s| s.lines_a12);
        row("mapper write (non-block)", |s| s.lines_mapper_write);
        println!();
        println!(
            "  HEADLINE, batchable fraction (visible lines a slice could fast-forward), \
             mean and sd over {reps} windows:"
        );
        let headline = |name: &str, get: fn(&ppu::PpuBatchStats) -> u64| {
            let n: u64 = windows.iter().map(|s| get(s)).sum();
            let per_window: Vec<f64> =
                windows.iter().map(|s| pct(get(s), s.visible_lines)).collect();
            let (mean, sd) = mean_sd(&per_window);
            println!(
                "    {name:<34} {n:>12} / {v}  = {mean:>6.2}% sd {sd:.2}  [{}]",
                fmt_list(&per_window)
            );
        };
        headline("strict  (Rung 1; A12 -> per-dot)", |s| s.lines_batchable_strict);
        headline("horizon (Rung 2/3; A12 batched)", |s| s.lines_batchable_with_a12);
    }
}

#[cfg(feature = "ppu_batch_stats")]
fn main() {
    imp::run();
}

#[cfg(not(feature = "ppu_batch_stats"))]
fn main() {
    eprintln!(
        "ppu_batch_profile requires the ppu_batch_stats feature:\n  \
         cargo run --release --features ppu_batch_stats --example ppu_batch_profile"
    );
}
