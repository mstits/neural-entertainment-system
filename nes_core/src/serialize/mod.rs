//! Versioned savestate envelope.
//!
//! State blobs have historically been raw untagged bincode of
//! `nes::State` — their first 8 bytes are the u64 length prefix of the
//! RAM vector (always 2048 = `00 08 00 00 00 00 00 00`), which is what
//! makes a magic-tagged envelope safe to introduce: no legacy blob can
//! ever begin with the envelope magic (see
//! `tests::legacy_bytes_never_alias_envelope_magic`).
//!
//! Envelope wire format (all little-endian):
//!
//! ```text
//! [u32 magic 0x5341_5645 "SAVE"] [u32 version] [payload]
//! ```
//!
//! * version 1 — payload is `bincode(nes::State)`; the OAM-DMA engine
//!   is not captured and defaults to inactive on load (identical to a
//!   legacy untagged blob).
//! * version 2 — payload is `bincode((nes::State, oam_dma::State))`;
//!   an in-flight sprite-upload DMA survives the round trip, so a
//!   restore at a mid-DMA cycle-locked frame boundary resumes
//!   byte-identically instead of dropping the remaining stall.
//!
//! Writes use the version-2 envelope by default as of 2026-12-17: the
//! legacy untagged write silently DROPPED an in-flight OAM DMA (the
//! reader forced `oam_dma::State::default()` -- inactive), so a savestate
//! taken in the 513/514-cycle $4014 window restarted without the
//! remaining ~500-cycle stall, and every downstream replay of that
//! blob diverged from the run that minted it. The envelope was already
//! unconditional for odometer-on paths (v5), so the "default write path
//! is byte-identical to the pre-envelope core" story was already
//! conditional in practice. As of 2026-12-18 the default envelope is v6
//! (it additionally carries the APU filter-chain accumulators, ST1 --
//! the same defect class: state the legacy write silently dropped and
//! every downstream replay forked on). `NES_STATE_V2=0` opts OUT
//! explicitly for a caller that needs the legacy bytes -- the knob's
//! "v2" name is historical; it now selects "any envelope" vs the
//! untagged format. The reader accepts every format unconditionally.

use std::sync::OnceLock;

use super::nes;
use super::nes::Nes;
use crate::oam_dma;

/// "SAVE" read as big-endian text; serialized little-endian, so the
/// on-disk bytes are `45 56 41 53`.
pub const ENVELOPE_MAGIC: u32 = 0x5341_5645;
pub const ENVELOPE_VERSION_1: u32 = 1;
pub const ENVELOPE_VERSION_2: u32 = 2;
/// version 3 — payload is `bincode((nes::State, oam_dma::State,
/// ppu::OdoState))`. Written only when the PPU odometer is enabled.
/// (2026-12-17: this comment used to claim default saves stay
/// byte-identical to the previous writer and every consumer that has
/// not opted in sees no format change at all -- false since the
/// default write flipped to the version-2 envelope; see the module
/// header, `NES_STATE_V2=0` opts out. What follows concerns a
/// different dimension, the OdoState history:) The
/// odometer accumulator MUST travel inside the savestate: Go-Explore
/// restores states thousands of times per run, and an external
/// accumulator desyncs on the first restore.
pub const ENVELOPE_VERSION_3: u32 = 3;
/// version 4 — same triple as v3 but `ppu::OdoState` now carries the
/// scene ordinal. bincode is positional, so the field addition needs
/// its own version; v3 blobs decode through `OdoStateV3` and get
/// scene = 0.
pub const ENVELOPE_VERSION_4: u32 = 4;
/// version 5 — same triple as v4 but `ppu::OdoState` now also carries
/// the dropped-fold (blank) counter. Same reasoning as the v3->v4
/// bump: bincode is positional, so the field addition needs its own
/// version; v4 blobs decode through `OdoStateV4` and get blank = 0.
pub const ENVELOPE_VERSION_5: u32 = 5;
/// version 6 -- same triple as v5 plus a fourth component:
/// `apu::FilterState`, the mixer filter chain's accumulators (ST1,
/// savestate audit 2026-12-18). Before this version the filter chain was
/// the one undocumented unserialized field: a restore started it from
/// zero -- an audible transient on resume, and audio-tape continuity
/// forked at the restore point while CPU state did not. The state does
/// NOT ride inside `nes::State` (that struct is the frozen version-1
/// payload and bincode is positional -- `apu::State` is followed in the
/// stream by `input::State` and `cycles`, so appended fields would shift
/// their decode and EOF-fail every legacy blob; `#[serde(default)]` is
/// inert under bincode). Legacy blobs (untagged/v1-v5) carry no filter
/// component and decode with the zeroed default, which `apply_decoded`
/// declines to apply -- the restore leaves the destination's filters
/// untouched, exactly the pre-2026-12-18 behavior. Audio-only state:
/// nothing here is CPU-observable.
/// The fifth component is `mapper::StateExt`, the mapper fields that
/// postdate the frozen layout of `mapper::State`.
pub const ENVELOPE_VERSION_6: u32 = 6;

/// The v3-era odometer payload layout, kept only to decode old blobs.
#[derive(serde_derive::Deserialize)]
struct OdoStateV3 {
    enabled: bool,
    odometer_x: i64,
    odometer_y: i64,
    prev_modal_x: i32,
    prev_modal_y: i32,
    have_prev: bool,
}

/// The v4-era odometer payload layout (adds `scene` over v3, predates
/// `blank`), kept only to decode old blobs.
#[derive(serde_derive::Deserialize)]
struct OdoStateV4 {
    scene: u32,
    enabled: bool,
    odometer_x: i64,
    odometer_y: i64,
    prev_modal_x: i32,
    prev_modal_y: i32,
    have_prev: bool,
}
pub const ENVELOPE_HEADER_LEN: usize = 8;

/// Knob for the write format, read once per process: flipping the
/// variable mid-run cannot produce a mixed-format save stream. The
/// DEFAULT is the current envelope (v6 as of 2026-12-18 -- an in-flight
/// OAM DMA has survived since the 2026-12-17 v2 flip, and the APU
/// filter accumulators since v6; the legacy writer dropped both
/// silently, see the module header). `NES_STATE_V2=0` opts OUT
/// explicitly for a caller that needs the legacy untagged bytes. The
/// "v2" name is historical -- it now gates "envelope" vs "legacy".
pub fn v2_writes_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("NES_STATE_V2")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Encode with the process-default format (the v6 envelope as of
/// 2026-12-18 unless `NES_STATE_V2=0` opts out into the legacy untagged
/// bytes).
pub fn encode_state(nes: &Nes) -> bincode::Result<Vec<u8>> {
    encode_state_with(nes, v2_writes_enabled())
}

/// Encode with an explicit format choice. `v2 == false` is the legacy
/// untagged writer, byte-identical to `bincode::serialize(&get_state())`.
/// `v2 == true` is the current default envelope -- v6 as of 2026-12-18
/// (the name is historical; see `v2_writes_enabled`).
pub fn encode_state_with(nes: &Nes, v2: bool) -> bincode::Result<Vec<u8>> {
    // Odometer on -> envelope unconditionally: coherence across
    // restores is the entire point of carrying it in the blob.
    // Otherwise the knob opts out into the legacy untagged bytes.
    // v6 carries the odometer payload (superseding v5's triple) plus
    // the APU filter accumulators (ST1, 2026-12-18).
    if !nes.ppu.odometer_enabled && !v2 {
        return bincode::serialize(&nes.get_state());
    }
    let state = nes.get_state();
    let mapper_ext = state.mapper.ext();
    let payload = bincode::serialize(&(
        state,
        nes.oam_dma.get_state(),
        nes.ppu.get_odo_state(),
        nes.apu.get_filter_state(),
        mapper_ext,
    ))?;
    let mut blob = Vec::with_capacity(ENVELOPE_HEADER_LEN + payload.len());
    blob.extend_from_slice(&ENVELOPE_MAGIC.to_le_bytes());
    blob.extend_from_slice(&ENVELOPE_VERSION_6.to_le_bytes());
    blob.extend_from_slice(&payload);
    Ok(blob)
}

/// True when `body` carries the versioned envelope header.
pub fn has_envelope(body: &[u8]) -> bool {
    body.len() >= ENVELOPE_HEADER_LEN && body[..4] == ENVELOPE_MAGIC.to_le_bytes()
}

/// Decode a state blob of any supported format. Legacy and version-1
/// blobs yield a default (inactive) OAM-DMA snapshot; every blob older
/// than v6 yields the zeroed `apu::FilterState` default, which
/// `apply_decoded` declines to apply (see its comment) -- the restore
/// leaves the destination's filter chain exactly as the pre-2026-12-18
/// reader did.
pub fn decode_state(
    body: &[u8],
) -> bincode::Result<(
    nes::State,
    oam_dma::State,
    crate::ppu::OdoState,
    crate::apu::FilterState,
)> {
    if !has_envelope(body) {
        let state: nes::State = bincode::deserialize(body)?;
        return Ok((
            state,
            oam_dma::State::default(),
            Default::default(),
            Default::default(),
        ));
    }
    let version = u32::from_le_bytes(body[4..8].try_into().expect("length checked"));
    let payload = &body[ENVELOPE_HEADER_LEN..];
    match version {
        ENVELOPE_VERSION_1 => {
            let state: nes::State = bincode::deserialize(payload)?;
            Ok((
                state,
                oam_dma::State::default(),
                Default::default(),
                Default::default(),
            ))
        }
        ENVELOPE_VERSION_2 => {
            let (s, o) = bincode::deserialize::<(nes::State, oam_dma::State)>(payload)?;
            Ok((s, o, Default::default(), Default::default()))
        }
        ENVELOPE_VERSION_3 => {
            let (s, o, v3) = bincode::deserialize::<(
                nes::State,
                oam_dma::State,
                OdoStateV3,
            )>(payload)?;
            Ok((s, o, crate::ppu::OdoState {
                scene: 0,
                blank: 0,
                enabled: v3.enabled,
                odometer_x: v3.odometer_x,
                odometer_y: v3.odometer_y,
                prev_modal_x: v3.prev_modal_x,
                prev_modal_y: v3.prev_modal_y,
                have_prev: v3.have_prev,
            }, Default::default()))
        }
        ENVELOPE_VERSION_4 => {
            let (s, o, v4) = bincode::deserialize::<(
                nes::State,
                oam_dma::State,
                OdoStateV4,
            )>(payload)?;
            Ok((s, o, crate::ppu::OdoState {
                scene: v4.scene,
                blank: 0,
                enabled: v4.enabled,
                odometer_x: v4.odometer_x,
                odometer_y: v4.odometer_y,
                prev_modal_x: v4.prev_modal_x,
                prev_modal_y: v4.prev_modal_y,
                have_prev: v4.have_prev,
            }, Default::default()))
        }
        ENVELOPE_VERSION_5 => {
            let (s, o, od) = bincode::deserialize::<(
                nes::State,
                oam_dma::State,
                crate::ppu::OdoState,
            )>(payload)?;
            Ok((s, o, od, Default::default()))
        }
        ENVELOPE_VERSION_6 => {
            let (mut s, o, od, f, ext) = bincode::deserialize::<(
                nes::State,
                oam_dma::State,
                crate::ppu::OdoState,
                crate::apu::FilterState,
                crate::mapper::StateExt,
            )>(payload)?;
            s.mapper.set_ext(ext);
            Ok((s, o, od, f))
        }
        v => Err(Box::new(bincode::ErrorKind::Custom(format!(
            "unsupported savestate envelope version {v} \
             (this build reads versions 1..={ENVELOPE_VERSION_6})"
        )))),
    }
}

/// Apply a decoded tuple. The OAM-DMA snapshot is applied
/// unconditionally: a legacy/version-1 decode carries the inactive
/// default, so a restore never inherits a stale in-flight transfer
/// from the destination machine.
pub fn apply_decoded(
    nes: &mut Nes,
    state: &nes::State,
    oam_dma: &oam_dma::State,
    odo: &crate::ppu::OdoState,
    filter: &crate::apu::FilterState,
) {
    nes.apply_state(state);
    nes.oam_dma.apply_state(oam_dma);
    // A v1/v2 blob carries the zeroed default. Restoring it would erase
    // a live odometer on every legacy-rooted restore, so a default-and-
    // disabled snapshot leaves the current odometer configuration
    // alone; a v3 snapshot is applied verbatim (that IS coherence).
    if odo.enabled {
        nes.ppu.apply_odo_state(odo);
    } else {
        // The accumulator survives, but the fold anchor and in-flight
        // line votes still point at the pre-restore timeline; the
        // first fold after the restore would otherwise integrate a
        // phantom delta (or bump the scene) across two unrelated
        // timelines.
        nes.ppu.odo_reanchor();
    }
    // ST1 (2026-12-18): the filter component arrived with v6. A legacy
    // blob carries the zeroed default and carries no filter knowledge
    // at all -- applying it would erase the destination's accumulator
    // charge on legacy-rooted restores into an already-running machine,
    // a behavior CHANGE, not a repair -- so the default is declined and
    // the destination's filters are left untouched, exactly as the
    // pre-v6 reader did. A non-default snapshot is applied verbatim
    // (that IS audio-tape coherence: the restored machine's mixer
    // continues the source's filter history instead of restarting it).
    if *filter != crate::apu::FilterState::default() {
        nes.apu.apply_filter_state(filter);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge::Cartridge;
    use crate::sink::{AudioSink, VideoSink};
    use std::path::PathBuf;

    const CPU_CYCLES_PER_FRAME: usize = 29781;

    struct NullVideo;
    impl VideoSink for NullVideo {
        fn write_frame(&mut self, _: &[u8]) {}
        fn frame_written(&self) -> bool {
            false
        }
        fn pixel_size(&self) -> usize {
            4
        }
    }
    struct NullAudio;
    impl AudioSink for NullAudio {
        fn write_sample(&mut self, _: f32) {}
        fn samples_written(&self) -> usize {
            0
        }
    }

    /// Synthetic 32 KB NROM whose PRG repeats INC $0F / STA $4014:
    /// RAM $0F ticks every loop pass and each STA arms an OAM DMA, so
    /// cycle-locked frame boundaries land mid-transfer almost always
    /// (same trick as `pool.rs`'s
    /// `advance_one_frame_stays_cycle_locked_across_oam_dma`).
    /// Reset vector -> $8000.
    fn fixture_rom() -> Vec<u8> {
        let mut rom = Vec::with_capacity(16 + 32 * 1024);
        rom.extend_from_slice(b"NES\x1a");
        rom.push(2); // PRG = 2 × 16 KB = 32 KB
        rom.push(0); // CHR = 0 → CHR-RAM
        rom.push(0); // flags6: mapper 0 low nibble, H-mirror
        rom.push(0); // flags7: mapper 0 high nibble
        rom.extend_from_slice(&[0u8; 8]);
        let mut prg = vec![0u8; 32 * 1024];
        const FILL: &[u8] = &[0xE6, 0x0F, 0x8D, 0x14, 0x40];
        let mut i = 0;
        while i + FILL.len() <= prg.len() {
            prg[i..i + FILL.len()].copy_from_slice(FILL);
            i += FILL.len();
        }
        let n = prg.len();
        prg[n - 4] = 0x00; // low byte of $8000
        prg[n - 3] = 0x80; // high byte of $8000
        rom.extend(prg);
        rom
    }

    fn fixture_nes() -> Nes {
        let cart = Cartridge::load(&mut std::io::Cursor::new(fixture_rom()))
            .expect("synthetic NROM should parse");
        Nes::new(cart)
    }

    fn tick_to_cycle(nes: &mut Nes, target: usize) {
        let mut v = NullVideo;
        let mut a = NullAudio;
        while nes.cycles < target {
            nes.tick(&mut v, &mut a);
        }
    }

    fn advance_frames(nes: &mut Nes, frames: usize) {
        tick_to_cycle(nes, nes.cycles + frames * CPU_CYCLES_PER_FRAME);
    }

    /// The exact machine the golden legacy fixture was captured from:
    /// the fixture ROM ticked to the 3-frame cycle mark. Both the
    /// (ignored) regenerator and the characterization tests go through
    /// here so the recipe can never drift from the golden bytes.
    fn fixture_machine() -> Nes {
        let mut nes = fixture_nes();
        tick_to_cycle(&mut nes, 3 * CPU_CYCLES_PER_FRAME);
        nes
    }

    /// A machine frozen strictly mid-OAM-DMA: transfer armed and part
    /// way through the 256-byte copy.
    fn mid_dma_machine() -> Nes {
        let mut nes = fixture_machine();
        let mut v = NullVideo;
        let mut a = NullAudio;
        let cap = nes.cycles + 4 * CPU_CYCLES_PER_FRAME;
        while nes.cycles < cap {
            nes.tick(&mut v, &mut a);
            if nes.oam_dma.active && nes.oam_dma.count >= 8 && nes.oam_dma.count < 200 {
                break;
            }
        }
        assert!(
            nes.oam_dma.active && nes.oam_dma.count >= 8 && nes.oam_dma.count < 200,
            "fixture ROM should reach a mid-transfer OAM DMA window",
        );
        nes
    }

    fn fixture_path() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("legacy_state_v1.bin")
    }

    fn state_digest(nes: &Nes) -> Vec<u8> {
        bincode::serialize(&nes.get_state()).expect("serialize nes state")
    }

    /// One-shot generator for the golden legacy fixture. Ignored so a
    /// routine test run can never silently rewrite the golden bytes;
    /// run explicitly (`cargo test --lib regenerate_legacy_fixture --
    /// --ignored`) only when the fixture is intentionally re-captured.
    #[test]
    #[ignore]
    fn regenerate_legacy_fixture() {
        let path = fixture_path();
        std::fs::create_dir_all(path.parent().unwrap()).expect("create fixtures dir");
        std::fs::write(&path, state_digest(&fixture_machine())).expect("write fixture");
    }

    /// The legacy writer must stay byte-identical to the golden blob
    /// captured before the envelope landed — the default (knob-off)
    /// write path is characterized, not merely trusted.
    #[test]
    fn golden_legacy_fixture_matches_current_legacy_writer() {
        let golden = std::fs::read(fixture_path()).expect("golden fixture present");
        let now = encode_state_with(&fixture_machine(), false).expect("legacy encode");
        assert_eq!(
            golden, now,
            "legacy write path drifted from the pre-envelope golden bytes",
        );
        assert_eq!(golden[..8], 2048u64.to_le_bytes());
    }

    /// Golden legacy blob through the envelope-aware reader resumes a
    /// 60-frame trajectory byte-identically to the pre-envelope reader.
    #[test]
    fn golden_legacy_fixture_resumes_identically_through_new_reader() {
        let golden = std::fs::read(fixture_path()).expect("golden fixture present");

        let mut old_nes = fixture_nes();
        let state: nes::State =
            bincode::deserialize(&golden).expect("old reader parses golden blob");
        old_nes.apply_state(&state);

        let mut new_nes = fixture_nes();
        let (state, oam_dma, odo, filter) =
            decode_state(&golden).expect("new reader parses golden blob");
        apply_decoded(&mut new_nes, &state, &oam_dma, &odo, &filter);

        assert_eq!(state_digest(&old_nes), state_digest(&new_nes));
        for frame in 0..60 {
            advance_frames(&mut old_nes, 1);
            advance_frames(&mut new_nes, 1);
            assert_eq!(
                state_digest(&old_nes),
                state_digest(&new_nes),
                "trajectory diverged at frame {frame}",
            );
            assert_eq!(old_nes.oam_dma.get_state(), new_nes.oam_dma.get_state());
        }
    }

    /// Non-aliasing proof: every legacy blob starts with the RAM
    /// vector's u64 length prefix (2048), so its first four bytes are
    /// `00 08 00 00` — never the envelope magic in either byte order.
    #[test]
    fn legacy_bytes_never_alias_envelope_magic() {
        let golden = std::fs::read(fixture_path()).expect("golden fixture present");
        let fresh = encode_state_with(&mid_dma_machine(), false).expect("legacy encode");
        for blob in [&golden[..], &fresh[..]] {
            assert_eq!(blob[..8], 2048u64.to_le_bytes());
            assert_ne!(blob[..4], ENVELOPE_MAGIC.to_le_bytes()); // 45 56 41 53
            assert_ne!(blob[..4], ENVELOPE_MAGIC.to_be_bytes()); // 53 41 56 45
            assert!(!has_envelope(blob));
        }
        // The 2048 prefix is structural, not incidental: it IS the
        // serialized RAM length, pinned by the RAM array size.
        let (state, _, _, _) = decode_state(&golden).expect("decode golden");
        assert_eq!(state.ram.len(), 0x0800);

        let v2 = encode_state_with(&mid_dma_machine(), true).expect("v2 encode");
        assert!(has_envelope(&v2));
        assert_eq!(v2[..4], ENVELOPE_MAGIC.to_le_bytes());
        // `v2 == true` selects the current default envelope -- v6 as of
        // 2026-12-18 (ST1); the version constant here tracks it.
        assert_eq!(
            u32::from_le_bytes(v2[4..8].try_into().unwrap()),
            ENVELOPE_VERSION_6,
        );
    }

    /// V2 round trip from a strictly mid-transfer machine: the DMA
    /// snapshot survives, and the restored machine tracks the source
    /// byte-for-byte for 60 frames.
    #[test]
    fn v2_round_trip_preserves_in_flight_dma() {
        let mut src = mid_dma_machine();
        let blob = encode_state_with(&src, true).expect("v2 encode");

        let (state, oam_dma, odo, filter) = decode_state(&blob).expect("v2 decode");
        assert_eq!(oam_dma, src.oam_dma.get_state());
        assert!(oam_dma.active, "mid-transfer DMA must survive the round trip");

        let mut restored = fixture_nes();
        apply_decoded(&mut restored, &state, &oam_dma, &odo, &filter);
        assert_eq!(state_digest(&src), state_digest(&restored));
        assert_eq!(restored.oam_dma.get_state(), src.oam_dma.get_state());

        for frame in 0..60 {
            advance_frames(&mut src, 1);
            advance_frames(&mut restored, 1);
            assert_eq!(
                state_digest(&src),
                state_digest(&restored),
                "trajectory diverged at frame {frame}",
            );
            assert_eq!(src.oam_dma.get_state(), restored.oam_dma.get_state());
        }
    }

    /// Legacy and version-1 blobs decode to an inactive DMA default,
    /// and applying them forces the destination's DMA inactive even
    /// when the destination machine is itself mid-transfer.
    #[test]
    fn legacy_and_v1_envelope_default_dma_inactive() {
        let src = mid_dma_machine();

        let legacy = encode_state_with(&src, false).expect("legacy encode");
        let (state, oam_dma, odo, filter) = decode_state(&legacy).expect("legacy decode");
        assert!(!oam_dma.active);
        assert_eq!(oam_dma, crate::oam_dma::State::default());

        let mut v1 = Vec::new();
        v1.extend_from_slice(&ENVELOPE_MAGIC.to_le_bytes());
        v1.extend_from_slice(&ENVELOPE_VERSION_1.to_le_bytes());
        v1.extend_from_slice(&bincode::serialize(&src.get_state()).expect("serialize"));
        let (v1_state, v1_dma, _v1_odo, _v1_filter) = decode_state(&v1).expect("v1 envelope decode");
        assert!(!v1_dma.active);
        assert_eq!(
            bincode::serialize(&v1_state).expect("serialize"),
            bincode::serialize(&state).expect("serialize"),
        );

        let mut target = mid_dma_machine();
        assert!(target.oam_dma.active);
        apply_decoded(&mut target, &state, &oam_dma, &odo, &filter);
        assert!(
            !target.oam_dma.active,
            "legacy restore must not inherit the destination's stale DMA",
        );
    }

    /// An enveloped blob with a version this build does not know must
    /// fail loudly instead of feeding the payload to the wrong layout.
    #[test]
    fn unsupported_envelope_version_is_a_clear_error() {
        let src = fixture_machine();
        let mut blob = Vec::new();
        blob.extend_from_slice(&ENVELOPE_MAGIC.to_le_bytes());
        blob.extend_from_slice(&99u32.to_le_bytes());
        blob.extend_from_slice(&bincode::serialize(&src.get_state()).expect("serialize"));
        let err = match decode_state(&blob) {
            Ok(_) => panic!("version 99 must not decode"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("version"),
            "error should name the version problem, got: {err}",
        );
    }

    /// Knob-on default (2026-12-17 flip; superseded to v6 on
    /// 2026-12-18 -- ST1): with `NES_STATE_V2` unset, `encode_state`
    /// produces a version-6 envelope -- an in-flight OAM DMA and the APU
    /// filter accumulators both survive, state the legacy default
    /// silently dropped. The golden LEGACY bytes are still pinned, via
    /// the explicit opt-out in `legacy_write_round_trips_golden_bytes`
    /// below, and the legacy blob itself is pinned unchanged as a
    /// DECODE fixture.
    #[test]
    fn envelope_writes_default_on() {
        if std::env::var_os("NES_STATE_V2").is_some() {
            return; // an explicit override is respected either way
        }
        assert!(v2_writes_enabled());
        let blob = encode_state(&fixture_machine()).expect("encode");
        assert!(has_envelope(&blob));
        let version = u32::from_le_bytes(blob[4..8].try_into().unwrap());
        assert_eq!(version, ENVELOPE_VERSION_6);
        // And the envelope body parses through the universal reader
        // (which still accepts legacy blobs -- that path is pinned by
        // the fixture decode tests).
        decode_state(&blob).expect("decode");
    }

    /// ST1 (2026-12-18): the filter accumulators ride the v6 component
    /// and are applied on restore -- audio-tape coherence -- while a
    /// legacy blob's absent component is declined by `apply_decoded`,
    /// leaving the destination's filter charge untouched (the pre-v6
    /// behavior).
    #[test]
    fn v6_round_trips_filter_accumulators_and_legacy_declines() {
        let mut nes = fixture_machine();
        // Charge via the public apply path (the fixture ROM's audio is
        // silent, so a tick-driven charge would leave the accumulators
        // at zero and prove nothing).
        let charged = crate::apu::FilterState {
            low_pass_last_out: 0.125,
            high_pass_1_last_in: -0.5,
            high_pass_1_last_out: 1.25e-2,
            high_pass_2_last_in: 2.0,
            high_pass_2_last_out: -7.5e-3,
        };
        nes.apu.apply_filter_state(&charged);

        // Explicit format choice, not `encode_state`, so the test is
        // deterministic under the `NES_STATE_V2` knob either way.
        let v6 = encode_state_with(&nes, true).expect("v6 encode");
        let (state, oam_dma, odo, filter) = decode_state(&v6).expect("v6 decode");
        assert_eq!(filter, charged, "v6 blob must carry the filter snapshot");
        apply_decoded(&mut nes, &state, &oam_dma, &odo, &filter);
        assert_eq!(
            nes.apu.get_filter_state(),
            charged,
            "v6 restore must apply the filter snapshot verbatim"
        );

        // Legacy bytes carry no filter component: the decode yields the
        // zeroed default and the apply leaves the destination alone.
        let legacy = encode_state_with(&nes, false).expect("legacy encode");
        let (state, oam_dma, odo, filter) = decode_state(&legacy).expect("legacy decode");
        assert_eq!(filter, crate::apu::FilterState::default());
        // The destination is carrying the charged snapshot (re-affirmed
        // so the next assertion is against a known state) -- the legacy
        // apply must leave it exactly as it is.
        nes.apu.apply_filter_state(&charged);
        apply_decoded(&mut nes, &state, &oam_dma, &odo, &filter);
        assert_eq!(
            nes.apu.get_filter_state(),
            charged,
            "legacy restore must not touch the destination's filter charge"
        );
    }

    /// The explicit opt-out still produces exactly the golden legacy
    /// bytes, so a caller that needs the pre-envelope format has a
    /// pinned path to it.
    #[test]
    fn legacy_write_round_trips_golden_bytes() {
        if std::env::var_os("NES_STATE_V2").is_some() {
            return;
        }
        let legacy =
            encode_state_with(&fixture_machine(), false).expect("legacy encode");
        assert!(!has_envelope(&legacy));
        assert_eq!(
            legacy,
            std::fs::read(fixture_path()).expect("golden fixture present"),
        );
    }

    /// Renamed from `odometer_off_keeps_writer_byte_identical`
    /// (2026-12-18, ST1): that name's premise -- the odometer-off
    /// default write stays byte-identical to the pre-odometer core --
    /// was already invalidated by the 2026-12-17 v2-default flip (the
    /// old body asserted `!has_envelope` on the DEFAULT write, which
    /// the v2 flip made false). Pin the actual contract today: the
    /// explicit opt-out still produces the untagged legacy bytes, and
    /// the default envelope write is v6.
    #[test]
    fn opt_out_writes_untagged_and_default_writes_v6() {
        let nes = fixture_machine();
        assert!(!nes.ppu.odometer_enabled);
        let opt_out = encode_state_with(&nes, false).expect("opt-out encode");
        assert!(!has_envelope(&opt_out));
        assert_eq!(
            opt_out,
            std::fs::read(fixture_path()).expect("golden fixture present"),
        );
        let default = encode_state(&nes).expect("default encode");
        let version = u32::from_le_bytes(default[4..8].try_into().unwrap());
        assert_eq!(version, ENVELOPE_VERSION_6);
    }

    #[test]
    fn v3_blob_decodes_with_scene_zero() {
        // A v3-era blob (pre-scene OdoState layout) must decode with
        // scene = 0 rather than misparsing positionally.
        let mut nes = fixture_machine();
        nes.ppu.apply_odo_state(&crate::ppu::OdoState {
            scene: 0,
            blank: 0,
            enabled: true,
            odometer_x: 777,
            odometer_y: -3,
            prev_modal_x: 12,
            prev_modal_y: 34,
            have_prev: true,
        });
        // Hand-build the v3 payload with the old layout.
        #[derive(serde_derive::Serialize)]
        struct OldOdo {
            enabled: bool,
            odometer_x: i64,
            odometer_y: i64,
            prev_modal_x: i32,
            prev_modal_y: i32,
            have_prev: bool,
        }
        let payload = bincode::serialize(&(
            nes.get_state(),
            nes.oam_dma.get_state(),
            OldOdo { enabled: true, odometer_x: 777, odometer_y: -3,
                     prev_modal_x: 12, prev_modal_y: 34, have_prev: true },
        )).expect("v3 payload");
        let mut blob = Vec::new();
        blob.extend_from_slice(&ENVELOPE_MAGIC.to_le_bytes());
        blob.extend_from_slice(&ENVELOPE_VERSION_3.to_le_bytes());
        blob.extend_from_slice(&payload);
        let (_, _, odo, _) = decode_state(&blob).expect("v3 decode");
        assert!(odo.enabled);
        assert_eq!(odo.odometer_x, 777);
        assert_eq!(odo.scene, 0);
        assert_eq!(odo.blank, 0);
    }

    #[test]
    fn v4_blob_decodes_with_blank_zero() {
        // A v4-era blob (pre-blank OdoState layout) must decode with
        // blank = 0 rather than misparsing positionally.
        let mut nes = fixture_machine();
        nes.ppu.apply_odo_state(&crate::ppu::OdoState {
            scene: 9,
            blank: 0,
            enabled: true,
            odometer_x: 555,
            odometer_y: -8,
            prev_modal_x: 20,
            prev_modal_y: 40,
            have_prev: true,
        });
        // Hand-build the v4 payload with the old (pre-blank) layout.
        #[derive(serde_derive::Serialize)]
        struct OldOdo {
            scene: u32,
            enabled: bool,
            odometer_x: i64,
            odometer_y: i64,
            prev_modal_x: i32,
            prev_modal_y: i32,
            have_prev: bool,
        }
        let payload = bincode::serialize(&(
            nes.get_state(),
            nes.oam_dma.get_state(),
            OldOdo { scene: 9, enabled: true, odometer_x: 555, odometer_y: -8,
                     prev_modal_x: 20, prev_modal_y: 40, have_prev: true },
        )).expect("v4 payload");
        let mut blob = Vec::new();
        blob.extend_from_slice(&ENVELOPE_MAGIC.to_le_bytes());
        blob.extend_from_slice(&ENVELOPE_VERSION_4.to_le_bytes());
        blob.extend_from_slice(&payload);
        let (_, _, odo, _) = decode_state(&blob).expect("v4 decode");
        assert!(odo.enabled);
        assert_eq!(odo.odometer_x, 555);
        assert_eq!(odo.scene, 9, "scene must still decode correctly through the v4 path");
        assert_eq!(odo.blank, 0);
    }

    #[test]
    fn odometer_on_writes_v6_and_round_trips() {
        // Renamed from `..._writes_v5_...` (2026-12-18, ST1): the v6
        // envelope superseded v5's write path -- same odometer triple
        // plus the ST1 filter component -- so an odometer-on machine
        // now writes v6. v5 blobs remain READABLE (decode test above).
        let mut nes = fixture_machine();
        nes.ppu.apply_odo_state(&crate::ppu::OdoState {
            scene: 0,
            blank: 0,
            enabled: true,
            odometer_x: 12345,
            odometer_y: -67,
            prev_modal_x: 300,
            prev_modal_y: 100,
            have_prev: true,
        });
        nes.ppu.odometer_scene = 5;
        nes.ppu.odo_blank = 7;
        let blob = encode_state(&nes).expect("v6 encode");
        assert!(has_envelope(&blob));
        let version = u32::from_le_bytes(blob[4..8].try_into().unwrap());
        assert_eq!(version, ENVELOPE_VERSION_6);

        let (state, oam_dma, odo, filter) = decode_state(&blob).expect("v6 decode");
        assert!(odo.enabled);
        assert_eq!(odo.scene, 5);
        assert_eq!(odo.blank, 7);
        assert_eq!(odo.odometer_x, 12345);
        assert_eq!(odo.odometer_y, -67);
        assert_eq!(odo.prev_modal_x, 300);

        let mut target = fixture_nes();
        apply_decoded(&mut target, &state, &oam_dma, &odo, &filter);
        assert!(target.ppu.odometer_enabled);
        assert_eq!(target.ppu.odometer_x, 12345);
        assert_eq!(target.ppu.odometer_y, -67);
        assert_eq!(target.ppu.odo_blank, 7);
    }

    #[test]
    fn restore_reverts_odometer_to_saved_value() {
        // Savestate coherence — the reason the odometer lives in the
        // blob at all. Save at x=1000, drift to x=2000, restore: the
        // odometer must read 1000 again, not 2000 and not 3000.
        let mut nes = fixture_machine();
        nes.ppu.apply_odo_state(&crate::ppu::OdoState {
            scene: 0,
            blank: 0,
            enabled: true,
            odometer_x: 1000,
            odometer_y: 0,
            prev_modal_x: 0,
            prev_modal_y: 0,
            have_prev: true,
        });
        let blob = encode_state(&nes).expect("encode at 1000");
        nes.ppu.odometer_x = 2000;
        let (state, oam_dma, odo, filter) = decode_state(&blob).expect("decode");
        apply_decoded(&mut nes, &state, &oam_dma, &odo, &filter);
        assert_eq!(nes.ppu.odometer_x, 1000);
    }

    #[test]
    fn legacy_blob_restore_leaves_live_odometer_alone() {
        // Go-Explore restores legacy-rooted states constantly. A v1/v2
        // blob carries no odometer; restoring one must not zero a live
        // accumulator (the disabled-default guard in apply_decoded).
        let mut nes = fixture_machine();
        let legacy = encode_state(&nes).expect("legacy encode");
        nes.ppu.apply_odo_state(&crate::ppu::OdoState {
            scene: 0,
            blank: 0,
            enabled: true,
            odometer_x: 777,
            odometer_y: 42,
            prev_modal_x: 5,
            prev_modal_y: 6,
            have_prev: true,
        });
        let (state, oam_dma, odo, filter) = decode_state(&legacy).expect("legacy decode");
        assert!(!odo.enabled);
        apply_decoded(&mut nes, &state, &oam_dma, &odo, &filter);
        assert!(nes.ppu.odometer_enabled, "restore must not disable");
        assert_eq!(nes.ppu.odometer_x, 777);
        assert_eq!(nes.ppu.odometer_y, 42);
    }

    // Audit 2026-08 regressions: a blob without an odometer payload
    // (legacy/v1/v2 — every start-state and Go-Explore cell minted
    // before the odometer existed) keeps the accumulator but must
    // re-anchor the fold, or the first post-restore fold splices the
    // pre-restore timeline into the restored one.

    #[test]
    fn legacy_restore_does_not_splice_phantom_delta() {
        let mut nes = fixture_machine();
        let legacy = encode_state(&nes).expect("legacy encode");
        nes.ppu.odometer_enabled = true;
        nes.ppu.odo_test_fold_uniform(300, 0);
        nes.ppu.odo_test_fold_uniform(316, 0);
        assert_eq!(nes.ppu.odometer_x, 16);

        let (state, oam_dma, odo, filter) = decode_state(&legacy).expect("legacy decode");
        assert!(!odo.enabled);
        apply_decoded(&mut nes, &state, &oam_dma, &odo, &filter);

        // First fold after the restore comes from the restored
        // timeline's origin. A stale anchor at 316 would read 380 as
        // motion and integrate a phantom +64; a re-anchored fold
        // integrates nothing.
        nes.ppu.odo_test_fold_uniform(380, 0);
        assert_eq!(nes.ppu.odometer_x, 16, "phantom delta spliced across restore");
        assert_eq!(nes.ppu.odometer_scene, 0);
        // The anchor is live again: the next fold integrates normally.
        nes.ppu.odo_test_fold_uniform(388, 0);
        assert_eq!(nes.ppu.odometer_x, 24);
    }

    #[test]
    fn legacy_restore_does_not_bump_scene() {
        let mut nes = fixture_machine();
        let legacy = encode_state(&nes).expect("legacy encode");
        nes.ppu.odometer_enabled = true;
        nes.ppu.odo_test_fold_uniform(300, 0);
        nes.ppu.odo_test_fold_uniform(316, 0);

        let (state, oam_dma, odo, filter) = decode_state(&legacy).expect("legacy decode");
        apply_decoded(&mut nes, &state, &oam_dma, &odo, &filter);

        // Restored origin far from the stale anchor (|100 - 316| > 64):
        // a stale anchor would read it as a rendered cut.
        nes.ppu.odo_test_fold_uniform(100, 0);
        assert_eq!(nes.ppu.odometer_scene, 0, "phantom scene bump across restore");
        assert_eq!(nes.ppu.odometer_x, 16);
    }

    #[test]
    fn legacy_restore_clears_in_flight_line_votes() {
        let mut nes = fixture_machine();
        let legacy = encode_state(&nes).expect("legacy encode");
        nes.ppu.odometer_enabled = true;
        // Worker abandoned mid-frame by a cycle-locked save.
        nes.ppu.odo_test_seed_lines(130, 999, 0);

        let (state, oam_dma, odo, filter) = decode_state(&legacy).expect("legacy decode");
        apply_decoded(&mut nes, &state, &oam_dma, &odo, &filter);
        assert_eq!(
            nes.ppu.odo_test_line_n(),
            0,
            "dead-timeline line votes survived the restore",
        );
    }

    #[test]
    fn cycle_locked_saves_land_mid_visible_frame() {
        // Premise behind the re-anchor guards above: the cycle-locked
        // advance (29781 CPU cycles) drifts against the true PPU frame
        // (~29780.5), so save boundaries sweep the visible region
        // rather than resting at vblank. Measured 284/600 mid-visible
        // on this fixture when the guard was written.
        let mut nes = fixture_machine();
        let mut mid_visible = 0usize;
        for _ in 0..600 {
            advance_frames(&mut nes, 1);
            if (1..240).contains(&nes.ppu.scanline) {
                mid_visible += 1;
            }
        }
        assert!(
            mid_visible > 100,
            "cycle-locked boundaries no longer land mid-frame ({mid_visible}/600); \
             if the advance became frame-aligned, the restore scratch guards \
             and this premise test can both be retired together",
        );
    }
}
