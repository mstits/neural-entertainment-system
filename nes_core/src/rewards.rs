//! Per-step reward functions for every supported game.
//!
//! Ports `src/utils/reward_functions/` from Python to Rust. The hot
//! path is called once per worker per step (16 workers × thousands of
//! steps per gen), so moving it off Python eliminates a noticeable
//! GIL-serialized chunk from `_evaluate_batch`.
//!
//! Each game is a single struct with per-frame state (previous RAM
//! values, sets of visited screens, "already died" flags, etc.) and
//! one `compute(ram, action) -> RewardOutput` method. Semantics match
//! the Python originals byte-for-byte — verified via
//! `scripts/test_rewards_parity.py` which feeds synthetic RAM to both
//! implementations and diffs the outputs.
//!
//! The Python trainer constructs these through
//! `nes_core.build_reward_function(game_profile_dict)` — a factory
//! that reads `profile["reward_id"]` (defaulting to `"generic"`) and
//! `profile["reward_weights"]` and dispatches to the right enum
//! variant. The profile's DISPLAY NAME is never consulted: it used to
//! be, by substring, which silently handed Zelda's quarantined win
//! predicate to every profile whose title contained "Zelda".
//!
//! # Provenance convention (2026-08-27)
//!
//! `configs/` was swept for unwitnessed semantics on 2026-08-27
//! (`docs/research/UNWITNESSED_SEMANTICS_2026-08-27.md`, 7 quarantined /
//! 24 downgraded / 963 kept). That sweep named its own scope limit:
//! quarantining a YAML entry retracts the DOCUMENTATION claim, not the
//! Rust constant. This file is the executing layer, and it carries the
//! same class of claim. This is the follow-up.
//!
//! The discriminant is unchanged and mechanical:
//!
//! > **An assertion of semantics tied to an event this project has never
//! > witnessed is injected knowledge, because it could not have been
//! > measured here.**
//!
//! Constants that fail it are tagged in place with a four-line block:
//!
//! ```text
//! /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
//! /// ASSERTS: <the semantic claim, restated plainly>
//! /// NO WITNESS: <the event nobody here has ever seen, + the receipt
//! ///   that establishes the null where one exists>
//! /// EARNS IT: <the observation that would convert the claim>
//! ```
//!
//! The tag is a disclosure, not a retraction: **no reward arithmetic was
//! changed by the annotation pass**, so no banked run moves. SMB's
//! constants are untagged and untouched — they fired 32 times in a single
//! cold-boot tape with `state_loads=0` and a rendered ending frame, and
//! they are earned.
//!
//! Two corollaries kept the pass from eating good work, carried over
//! verbatim from the config sweep:
//!
//! * **An honest null is not a breach.** "held 0 across 300k+ frames" is
//!   a measurement of absence, correctly reported, and stays. What does
//!   not stay is a false-positive RATE asserted on top of that null —
//!   "never a false positive" cannot be known from zero observed events.
//! * **Over-withdrawal is its own defect.** Contra's `clear_screen == 255`
//!   sentinel, Gradius's "NO byte is trustworthy as the stage index yet",
//!   Ghosts' disabled `stage_addr`, Bubble Bobble's `enemy_count_addr` and
//!   Kung Fu's opt-in `$04A5` are already the right discipline and were
//!   left exactly as they were.
//!
//! `WIN_WITNESS_LEDGER` below is the machine-readable half: it classifies
//! every arm's `episode_success()` so a reported success is never SILENT.

use std::collections::{HashMap, HashSet};

/// Output of `compute()` — reward for this step, whether the episode
/// should terminate, the level-ID string the trainer uses for the
/// curriculum stats, and the per-signal breakdown delta this step
/// contributed. The trainer accumulates the breakdown across the
/// episode.
pub struct RewardOutput {
    pub reward: f64,
    pub done: bool,
    pub level_id: String,
    /// Only populated when the caller asks for the breakdown (the
    /// narrator path). Hot-path `compute()` callers pass
    /// `want_breakdown=false` and the vec stays empty.
    pub breakdown_delta: Vec<(&'static str, f64)>,
}

/// The enum of per-game reward functions. Boxed inside the PyO3
/// wrapper so adding a game is a single variant + match arm.
pub enum Reward {
    Zelda(ZeldaReward),
    Mario(MarioReward),
    Contra(ContraReward),
    MegaMan(MegaManReward),
    Castlevania(CastlevaniaReward),
    Metroid(MetroidReward),
    Tetris(TetrisReward),
    BubbleBobble(BubbleBobbleReward),
    PunchOut(PunchOutReward),
    KungFu(KungFuReward),
    Gradius(GradiusReward),
    Excitebike(ExcitebikeReward),
    Ghosts(GhostsReward),
    DuckTales(DuckTalesReward),
    KidIcarus(KidIcarusReward),
    DoubleDragon(DoubleDragonReward),
    /// Fallback for any ROM without a hand-crafted reward function.
    /// Uses generic progress signals: RAM churn as motion proxy,
    /// survival-per-step, time penalty, and auto-detected score
    /// bytes (addresses that monotonically increase during play).
    /// Every one of the 794 library ROMs can train on this out of
    /// the box; hand-authored rewards per game replace it as they
    /// get written.
    Generic(GenericReward),
}

impl Reward {
    /// The `reward_id` this variant corresponds to. Round-trips with
    /// `build_reward`: `build_reward(r.kind(), w)` rebuilds the same
    /// arm. Exposed to Python as `RewardFunction.kind`.
    pub fn kind(&self) -> &'static str {
        match self {
            Reward::Zelda(_) => "zelda",
            Reward::Mario(_) => "mario",
            Reward::Contra(_) => "contra",
            Reward::MegaMan(_) => "mega_man",
            Reward::Castlevania(_) => "castlevania",
            Reward::Metroid(_) => "metroid",
            Reward::Tetris(_) => "tetris",
            Reward::BubbleBobble(_) => "bubble_bobble",
            Reward::PunchOut(_) => "punch_out",
            Reward::KungFu(_) => "kung_fu",
            Reward::Gradius(_) => "gradius",
            Reward::Excitebike(_) => "excitebike",
            Reward::Ghosts(_) => "ghosts",
            Reward::DuckTales(_) => "ducktales",
            Reward::KidIcarus(_) => "kid_icarus",
            Reward::DoubleDragon(_) => "double_dragon",
            Reward::Generic(_) => "generic",
        }
    }

    pub fn reset(&mut self) {
        match self {
            Reward::Zelda(r) => r.reset(),
            Reward::Mario(r) => r.reset(),
            Reward::Contra(r) => r.reset(),
            Reward::MegaMan(r) => r.reset(),
            Reward::Castlevania(r) => r.reset(),
            Reward::Metroid(r) => r.reset(),
            Reward::Tetris(r) => r.reset(),
            Reward::BubbleBobble(r) => r.reset(),
            Reward::PunchOut(r) => r.reset(),
            Reward::KungFu(r) => r.reset(),
            Reward::Gradius(r) => r.reset(),
            Reward::Excitebike(r) => r.reset(),
            Reward::Ghosts(r) => r.reset(),
            Reward::DuckTales(r) => r.reset(),
            Reward::KidIcarus(r) => r.reset(),
            Reward::DoubleDragon(r) => r.reset(),
            Reward::Generic(r) => r.reset(),
        }
    }

    pub fn compute(&mut self, ram: &[u8], action: u8, want_breakdown: bool) -> RewardOutput {
        match self {
            Reward::Zelda(r) => r.compute(ram, action, want_breakdown),
            Reward::Mario(r) => r.compute(ram, action, want_breakdown),
            Reward::Contra(r) => r.compute(ram, action, want_breakdown),
            Reward::MegaMan(r) => r.compute(ram, action, want_breakdown),
            Reward::Castlevania(r) => r.compute(ram, action, want_breakdown),
            Reward::Metroid(r) => r.compute(ram, action, want_breakdown),
            Reward::Tetris(r) => r.compute(ram, action, want_breakdown),
            Reward::BubbleBobble(r) => r.compute(ram, action, want_breakdown),
            Reward::PunchOut(r) => r.compute(ram, action, want_breakdown),
            Reward::KungFu(r) => r.compute(ram, action, want_breakdown),
            Reward::Gradius(r) => r.compute(ram, action, want_breakdown),
            Reward::Excitebike(r) => r.compute(ram, action, want_breakdown),
            Reward::Ghosts(r) => r.compute(ram, action, want_breakdown),
            Reward::DuckTales(r) => r.compute(ram, action, want_breakdown),
            Reward::KidIcarus(r) => r.compute(ram, action, want_breakdown),
            Reward::DoubleDragon(r) => r.compute(ram, action, want_breakdown),
            Reward::Generic(r) => r.compute(ram, action, want_breakdown),
        }
    }

    pub fn episode_success(&self) -> bool {
        match self {
            Reward::Zelda(r) => r.episode_success(),
            Reward::Mario(r) => r.episode_success(),
            Reward::Contra(r) => r.episode_success(),
            Reward::MegaMan(r) => r.episode_success(),
            Reward::Castlevania(r) => r.episode_success(),
            Reward::Metroid(r) => r.episode_success(),
            Reward::Tetris(r) => r.episode_success(),
            Reward::BubbleBobble(r) => r.episode_success(),
            Reward::PunchOut(r) => r.episode_success(),
            Reward::KungFu(r) => r.episode_success(),
            Reward::Gradius(r) => r.episode_success(),
            Reward::Excitebike(r) => r.episode_success(),
            Reward::Ghosts(r) => r.episode_success(),
            Reward::DuckTales(r) => r.episode_success(),
            Reward::KidIcarus(r) => r.episode_success(),
            Reward::DoubleDragon(r) => r.episode_success(),
            Reward::Generic(r) => r.episode_success(),
        }
    }
}

// ============================================================
// Generic reward — works on any NES ROM with no hand-authored
// RAM knowledge. Uses dynamic signals the trainer can compute
// purely from the RAM observation + step count.
// ============================================================

/// State for the fallback reward function.
///
/// **Signals combined:**
/// - **motion**: fraction of 2 KB RAM bytes that changed since the
///   last step. Proxies "something is happening" — interactive
///   screens, scrolling, enemies moving, etc.
/// - **survival**: small positive per step. Offsets the time penalty
///   so trivially-stuck games don't train to suicide.
/// - **time penalty**: small negative per step. Biases toward
///   completing the scenario rather than stalling.
/// - **score hunt**: tracks per-byte monotonic-increase frequency
///   over a warmup window (first 300 steps). Any byte that increased
///   much more than it decreased joins the "score candidates" set;
///   positive deltas on those bytes earn score_weight × delta reward.
/// - **stuck detection**: if RAM has had zero bytes change for
///   stuck_steps consecutive ticks, episode ends (probably on a
///   menu / pause screen / post-death).
#[derive(Clone)]
pub struct GenericReward {
    // Configurable weights (from profile reward_weights, defaults below).
    motion_weight: f64,
    survival_weight: f64,
    time_penalty: f64,
    score_weight: f64,
    stuck_steps: usize,
    warmup_steps: usize,

    // Dynamic state.
    last_ram: Vec<u8>,
    total: f64,
    steps: usize,
    stuck_counter: usize,
    // For each RAM byte, how many times it increased and decreased
    // during the warmup window. After warmup, we freeze the set of
    // "score candidate" addresses (increased much more than
    // decreased) and reward positive deltas on those only.
    byte_increased: Vec<u32>,
    byte_decreased: Vec<u32>,
    score_candidates: HashSet<usize>,
    score_frozen: bool,
}

impl GenericReward {
    pub fn new(
        motion_weight: f64,
        survival_weight: f64,
        time_penalty: f64,
        score_weight: f64,
        stuck_steps: usize,
        warmup_steps: usize,
    ) -> Self {
        Self {
            motion_weight,
            survival_weight,
            time_penalty,
            score_weight,
            stuck_steps,
            warmup_steps,
            last_ram: Vec::new(),
            total: 0.0,
            steps: 0,
            stuck_counter: 0,
            byte_increased: vec![0; 2048],
            byte_decreased: vec![0; 2048],
            score_candidates: HashSet::new(),
            score_frozen: false,
        }
    }

    pub fn reset(&mut self) {
        self.last_ram.clear();
        self.total = 0.0;
        self.steps = 0;
        self.stuck_counter = 0;
        self.byte_increased.iter_mut().for_each(|v| *v = 0);
        self.byte_decreased.iter_mut().for_each(|v| *v = 0);
        self.score_candidates.clear();
        self.score_frozen = false;
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let mut accum = RewardAccum::new(want_breakdown);

        // First call per episode: initialise last_ram to current state.
        // No motion signal this step — we need a baseline to diff
        // against.
        if self.last_ram.is_empty() || self.last_ram.len() != ram.len() {
            self.last_ram = ram.to_vec();
            self.steps += 1;
            accum.add("survival", self.survival_weight);
            return RewardOutput {
                reward: accum.total,
                done: false,
                level_id: "stage_1".to_string(),
                breakdown_delta: accum.breakdown,
            };
        }

        // 1. Motion signal — fraction of bytes that changed.
        let mut changed = 0usize;
        let limit = ram.len().min(self.last_ram.len()).min(2048);
        for i in 0..limit {
            let cur = ram[i];
            let prev = self.last_ram[i];
            if cur != prev {
                changed += 1;
                // Score-hunt bookkeeping during warmup.
                if !self.score_frozen {
                    if cur > prev {
                        self.byte_increased[i] =
                            self.byte_increased[i].saturating_add(1);
                    } else {
                        self.byte_decreased[i] =
                            self.byte_decreased[i].saturating_add(1);
                    }
                }
            }
        }
        let motion = changed as f64 / (limit.max(1) as f64);
        accum.add("motion", self.motion_weight * motion);

        // 2. Survival + time penalty.
        accum.add("survival", self.survival_weight);
        accum.add("time", self.time_penalty);

        // 3. Score-candidate reward once warmup is done.
        //
        // Freeze candidates at warmup_steps: any byte that increased
        // at least 4× as often as it decreased (and increased at
        // least 3 times total) is a plausible score counter. Empirically
        // covers most NES score displays without false-positiving
        // animation counters that flap up/down.
        if !self.score_frozen && self.steps >= self.warmup_steps {
            // A per-frame timer / animation counter increments on (almost)
            // every step (up ~= steps) — an idle agent then farms it as "score"
            // (measured: 96.8% of an idle episode's reward). A real score
            // display increments SPORADICALLY (on kills/pickups), so require
            // the byte to rise on well under half the observed steps. This
            // frequency guard excludes monotonic frame counters.
            let max_up = ((self.steps / 2).max(3)) as u32;
            for i in 0..limit {
                let up = self.byte_increased[i];
                let down = self.byte_decreased[i];
                if up >= 3 && up >= down.saturating_mul(4) && up <= max_up {
                    self.score_candidates.insert(i);
                }
            }
            self.score_frozen = true;
        }
        if self.score_frozen && self.score_weight != 0.0 {
            let mut score_delta = 0.0f64;
            for &addr in self.score_candidates.iter() {
                let cur = ram[addr] as i32;
                let prev = self.last_ram[addr] as i32;
                let diff = cur - prev;
                if diff > 0 {
                    score_delta += diff as f64;
                }
            }
            if score_delta > 0.0 {
                accum.add("score", self.score_weight * score_delta);
            }
        }

        // 4. Stuck detection — done when RAM is frozen long enough
        // that the game is almost certainly on a menu or in a dead-end
        // state we can't escape from.
        if changed == 0 {
            self.stuck_counter = self.stuck_counter.saturating_add(1);
        } else {
            self.stuck_counter = 0;
        }
        let done = self.stuck_counter >= self.stuck_steps;

        let n = self.last_ram.len().min(ram.len());
        self.last_ram[..n].copy_from_slice(&ram[..n]);
        self.steps += 1;
        self.total += accum.total;

        RewardOutput {
            reward: accum.total,
            done,
            level_id: "stage_1".to_string(),
            breakdown_delta: accum.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        // The generic fallback has NO game-specific notion of winning, so it
        // must NOT claim success. The old `total > 0.0` was trivially true
        // (the survival term 0.01 alone beats the time penalty 0.001), so it
        // reported "success" at step 1 for any game — poisoning the narrator,
        // the BC-success cache, and curriculum auto-promotion with non-wins.
        // A real win needs a hand-authored reward; until then, never succeed.
        false
    }
}

/// Helper used by every game — accumulates a reward component into a
/// running total AND records it in the breakdown delta when asked.
struct RewardAccum {
    total: f64,
    made_progress: bool,
    breakdown: Vec<(&'static str, f64)>,
    want_breakdown: bool,
}
impl RewardAccum {
    fn new(want_breakdown: bool) -> Self {
        Self {
            total: 0.0,
            made_progress: false,
            breakdown: Vec::new(),
            want_breakdown,
        }
    }
    fn add(&mut self, signal: &'static str, amount: f64) {
        self.total += amount;
        if amount > 0.0 {
            self.made_progress = true;
        }
        if amount != 0.0 && self.want_breakdown {
            self.breakdown.push((signal, amount));
        }
    }
}

// ============================================================
// Zelda — the 443-line beast, ported
// ============================================================

#[derive(Clone)]
pub struct ZeldaReward {
    // Weights
    exploration_bonus: f64,
    rupee_weight: f64,
    heart_container: f64,
    heart_recovery: f64,
    triforce_piece: f64,
    damage_penalty: f64,
    death_penalty: f64,
    time_penalty: f64,
    motion_weight: f64,
    stagnation_penalty: f64,
    stagnation_window: usize,
    wall_bump_penalty: f64,
    enemy_kill: f64,
    dungeon_enter_bonus: f64,
    new_item_bonus: f64,
    item_tier_upgrade_bonus: f64,
    first_sword_bonus: f64,
    key_collected_bonus: f64,
    magic_key_bonus: f64,
    map_compass_bonus: f64,
    item_used_bonus: f64,
    item_cycle_bonus: f64,
    activity_timeout_steps: usize,
    // Win-chain milestone weights (progress-to-Ganon must dominate the
    // exploration bonus so the motion/explore local optimum can't win).
    all_fragments_bonus: f64,
    level9_enter_bonus: f64,
    ganon_reached_bonus: f64,
    win_bonus: f64,
    // State
    won: bool,
    all_fragments_awarded: bool,
    level9_entered: bool,
    ganon_reached: bool,
    visited: HashSet<(u8, u8)>,
    dungeons_entered: HashSet<u8>,
    prev_hearts_byte: u8,
    prev_partial_hearts: u8,
    prev_rupees: u8,
    prev_triforce: u8,
    prev_link_x: u8,
    prev_link_y: u8,
    prev_kill_count: u8,
    idle_steps: usize,
    prev_inventory: [u8; 16], // RAM $0657..$0666 (inclusive)
    prev_b_item: u8,
    /// Steps since the last item_cycle payment. Rate gate for the
    /// item-cycle bonus (2026-12-17): the raw change-detector alone was
    /// +0.5 per select press, forever. Starts "armed" (u32::MAX) so the
    /// episode's first legitimate cycle isn't suppressed by a cooldown
    /// that hasn't started counting yet; reset() re-arms it.
    steps_since_item_cycle: u32,
    /// Rate-gate counters for heart_recovery and rupee (2026-12-17
    /// audit), same "armed at u32::MAX" pattern as steps_since_item_cycle
    /// above: the episode's first legitimate event isn't suppressed by a
    /// cooldown that hasn't started counting; reset() re-arms both.
    steps_since_heart_recovery: u32,
    steps_since_rupee: u32,
    prev_bombs: u8,
    prev_arrows: u8,
    prev_keys: u8,
    first_sword_awarded: bool,
    steps_since_progress: usize,
    prev_magic_key: u8,
    prev_map_bits: u8,
    prev_compass_bits: u8,
    died: bool,
    first_step: bool,
}

impl ZeldaReward {
    const RAM_LINK_X: usize = 0x0070;
    const RAM_LINK_Y: usize = 0x0084;
    const RAM_MAP_X: usize = 0x00EB;
    const RAM_MAP_Y: usize = 0x00EC;
    // PURITY: MEASURED-CONTRADICTED (2026-12-17 audit). The code reads
    // $066F as low nibble = current hearts / high nibble = max hearts
    // (`hearts_current` / `hearts_max` below), but the measured HP ladder
    // (configs/zelda.yaml solve block; repro
    // docs/receipts/games/zelda_hp_ladder_probe.py) contradicts that
    // reading: stepping the game from full health to death shows
    //     $0670   255  127  254  126  253  125    0
    //     $066F    34   34   33   33   32   32   32
    // i.e. $066F SATURATES at 32 through 1.0, 0.5 AND 0.0 hearts while
    // $0670 carries every distinct HP level (a half-heart-resolution HP
    // register, 0 = dead). The nibble semantics this code assumes are
    // CONTRADICTED by measurement; every signal keyed on them
    // (heart_container, heart_recovery, damage) is shaped by a reading no
    // instrument here has ever confirmed. Death detection additionally
    // keys on $0670 == 0 (the measured-exact dead byte) and survives the
    // contradiction only via that partial-heart guard. Rewiring to
    // measurement-faithful semantics requires a live differential run --
    // deliberately NOT done in this audit, which changes NO behavior.
    const RAM_HEARTS: usize = 0x066F;
    // Fill level of Link's current (topmost, partially-filled) heart.
    // Nonzero means Link still has a fraction of a heart left even when
    // the full-heart nibble of $066F already reads 0.
    const RAM_PARTIAL_HEARTS: usize = 0x0670;
    const RAM_RUPEES: usize = 0x066D;
    const RAM_TRIFORCE: usize = 0x0671;
    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27) — the VALUE 9, not the byte.
    /// ASSERTS: `dungeon_level == 9` is the final dungeon, the one worth a
    ///   30000-point `level9_enter` milestone.
    /// NO WITNESS: no Zelda dungeon 9 has ever been entered here — every
    ///   Zelda `solutions/` directory across 8 run trees holds 0 files. That
    ///   dungeon 9 is the last one is roster knowledge, the same class as
    ///   Punch-Out's "Glass Joe = 0". The BYTE itself is positional and is
    ///   not in dispute: it also serves as a depth key in
    ///   `depth_tracker.rs`, where no win or boss semantics attach to it.
    /// EARNS IT: enter dungeon 9 here and log the byte on entry.
    /// Lower severity than the win chain below because it pays a milestone
    ///   rather than declaring a win — but it is the same class of claim.
    const RAM_DUNGEON_LEVEL: usize = 0x10;

    // PURITY: UNWITNESSED-EXTERNAL (2026-08-27) [group: zelda_win_chain]
    // — the whole win chain.
    // ASSERTS: the comment this replaces described the chain as
    //   "aldonunez disassembly + empirically verified against the captured
    //   zelda_*.state.bin on this emulator", and called $0672 "the ONE
    //   reliable 'game effectively won' flag":
    //     $0672 LastBossDefeated — 0 while Ganon lives, set to 1 the instant
    //       his death fanfare ends; monotonic 0->1.
    //     $0609 Song — one-hot active track: 0x10 = Ending theme (Zelda
    //       rescued / credits), 0x02 = Ganon-fight theme.
    // NO WITNESS: **Ganon has never been defeated here and the ending has
    //   never played.** Every Zelda `solutions/` directory across 8 run
    //   trees holds 0 files. So "empirically verified" cannot have covered
    //   the transitions these constants are ABOUT — at most it covered that
    //   the addresses are readable, which is not the claim. A named
    //   third-party disassembly in live code is the provenance tell;
    //   `configs/legend_of_zelda.yaml` already calls this "its quarantined
    //   0x0672 predicate", and the Rust copy was not quarantined.
    // MEASURED NULL, and it cuts against a suspicion rather than for it:
    //   from the training start state `roms/zelda_start_ctrl.state.bin`,
    //   $0609 held 1 across 600 NOOP steps and 60,000 random-action steps —
    //   0 frames equal to SONG_ENDING (0x10) and 0 frames with SONG_GANON
    //   (0x02) set. A spurious `ganon_reached` payout of 30000 from this
    //   start state is therefore REFUTED, not merely unobserved.
    // CONTESTED, and recorded as such: this repo holds a receipt that
    //   assigns $0609 a DIFFERENT identity —
    //   `docs/receipts/rediscovery/legend_of_zelda_discover_2026-08-26.json`
    //   identifies addr 1545 (= $0609) as a LIVES-shaped byte (starts 1,
    //   drops by 1, spends its stock, 5/5 runs agreeing, behaviour gate
    //   PASS). Two incompatible identities and one receipt; the receipt is
    //   the half that was measured here. Neither reading is asserted over
    //   the other above.
    // EARNS IT: defeat Ganon here, or reach the ending, and log $0672 and
    //   $0609 across it.
    // Gates `win_bonus` (100000) via `song == SONG_ENDING` and
    //   `ganon_reached` (30000) via `song & SONG_GANON`. Behaviour
    //   unchanged; declared `WinWitness::Unwitnessed` in
    //   `WIN_WITNESS_LEDGER`. Receipt for the null:
    //   `docs/receipts/purity/rust_unwitnessed_probe_2026-08-27.json`.
    // $0671 == 0xFF (all 8 fragments) only opens Level 9 — a MILESTONE, not
    // a win; the old episode_success() wrongly treated it as victory.
    const RAM_GANON_DEFEATED: usize = 0x0672;
    const RAM_SONG: usize = 0x0609; // [group: zelda_win_chain]
    const SONG_ENDING: u8 = 0x10;
    const SONG_GANON: u8 = 0x02;
    // PURITY: UNWITNESSED-EXTERNAL (2026-12-17 audit)
    // [group: zelda_live_shaping] -- every live-shaping constant below:
    // $0627, $0656, the $0657 16-byte inventory window, $0659, $0664,
    // $0667, $0668. Unlike the win chain above, these drive the reward's
    // largest RECURRING weights (enemy_kill 75, new_item 80, map_compass
    // 200/transition, magic_key 500 in configs/zelda.yaml) yet appeared
    // in NO quarantine block and carried NO provenance annotation until
    // this audit tagged them here and appended them to
    // configs/zelda.yaml + configs/zelda_gui_tuned.yaml.
    // ASSERTS (address identity AND semantics, all external --
    //   aldonunez/zelda1-disassembly + Data Crystal class):
    //   $0627 kill count -- monotonic enemy-kill counter (enemy_kill).
    //   $0656 B item -- selected secondary item's index (item_cycle gate).
    //   $0657..$0666 -- 16-byte inventory window (new_item / tier
    //     upgrade). Two of its bytes are RENEWABLE AMMO counters and are
    //     masked out of new_item below for exactly that reason:
    //     $0658 bombs, $0659 arrows. They stay wired only to their own
    //     item_used drain signals.
    //   $0664 magic key -- one-shot acquisition (magic_key 500).
    //   $0667 compass bits / $0668 map bits -- per-dungeon bitfields
    //     (map_compass 200 per new bit).
    // NO WITNESS: no in-repo measurement exists for ANY of these bytes --
    //   no differential rollout, no receipt, no re-derivation by this
    //   project's own discovery tools. Everything that pays on them is
    //   quarantined from Learned claims until re-derived per the
    //   rediscovery_rule in the configs.
    // SECOND-LARGEST-RECURRING-WEIGHT RISK, named explicitly: map_compass
    //   pays 200 per new bit on $0667/$0668. If $0667 is in fact the
    //   room/transition byte rather than a compass bitfield, EVERY
    //   bit-gaining screen transition pays as "compass" -- a
    //   transition-farming attractor wearing a milestone's name. The same
    //   class of doubt covers $0627 (enemy_kill 75 -- if $0627 is
    //   transition-shaped, every screen crossing pays as a kill) and
    //   $0664 (magic_key 500). Zeroing or differentially verifying these
    //   weights is an OPERATOR DECISION that is recorded nowhere yet;
    //   this comment is the record that it has not been made.
    // EARNS IT: drive the verified start state, watch each byte move under
    //   input, record wrap / reversibility / saturation-and-persistence
    //   evidence in a receipt, and promote into a NEW RAM table entry --
    //   never by deleting the q_ prefix in place.
    const RAM_KILL_COUNT: usize = 0x0627;
    const RAM_INVENTORY_START: usize = 0x0657;
    const RAM_B_ITEM: usize = 0x0656;
    const RAM_BOMBS: usize = 0x0658;
    const RAM_ARROWS: usize = 0x0659;
    const RAM_MAGIC_KEY: usize = 0x0664;
    const RAM_KEYS: usize = 0x066E;
    const RAM_MAP_BITS: usize = 0x0668;
    const RAM_COMPASS_BITS: usize = 0x0667;
    const DIRECTIONAL_MASK: u8 = 0x80 | 0x40 | 0x20 | 0x10;
    /// Minimum steps between item_cycle payments (2026-12-17). The gate
    /// counts AGENT steps, not emulated frames -- `compute()` runs once per
    /// agent action, so 30 steps is 480 frames (~8 s of game time) at the
    /// trainer's frame_skip=16 and 120 frames (~2 s) at the Go-Explore
    /// solver's frame_skip=4 (configs/zelda.yaml deliberately leaves
    /// frame_skip unset; see its divergence note). Slower than any
    /// deliberate select-cycling walk between two adjacent items, tight
    /// enough that mashing the button can't juice the bonus faster than
    /// one payment per window.
    const ITEM_CYCLE_MIN_INTERVAL_STEPS: u32 = 30;
    /// Minimum steps between heart_recovery payments (2026-12-17 audit).
    /// Same agent-step cadence as ITEM_CYCLE_MIN_INTERVAL_STEPS above
    /// (30 agent steps = 480 frames at trainer frame_skip=16, 120 at
    /// solver frame_skip=4). Heart drops from respawning overworld
    /// enemies are renewable; without the gate, walk-in-place + collect
    /// cycles farmed the +20/heart recovery weight indefinitely. Gated
    /// in the UNDER-payment direction like item_cycle: an event inside
    /// the cooldown window pays nothing, never a reduced amount, so
    /// wrap-around/backward time can never manufacture a payment.
    const HEART_RECOVERY_MIN_INTERVAL_STEPS: u32 = 30;
    /// Minimum steps between rupee payments (2026-12-17 audit). Rupees
    /// are denser than items (screens respawn their pickups on re-entry),
    /// so a shorter window than item_cycle's 30 -- 10 agent steps is 160
    /// frames at trainer frame_skip=16, 40 at solver frame_skip=4. Same
    /// under-payment direction: an event inside the window pays nothing;
    /// a decrease (spending) or a wallet wrap-around never pays at all.
    const RUPEE_MIN_INTERVAL_STEPS: u32 = 10;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        exploration_bonus: f64,
        rupee_weight: f64,
        heart_container: f64,
        heart_recovery: f64,
        triforce_piece: f64,
        damage_penalty: f64,
        death_penalty: f64,
        time_penalty: f64,
        motion_weight: f64,
        stagnation_penalty: f64,
        stagnation_window: usize,
        wall_bump_penalty: f64,
        enemy_kill: f64,
        dungeon_enter_bonus: f64,
        new_item_bonus: f64,
        item_tier_upgrade_bonus: f64,
        first_sword_bonus: f64,
        key_collected_bonus: f64,
        magic_key_bonus: f64,
        map_compass_bonus: f64,
        item_used_bonus: f64,
        item_cycle_bonus: f64,
        activity_timeout_steps: usize,
        all_fragments_bonus: f64,
        level9_enter_bonus: f64,
        ganon_reached_bonus: f64,
        win_bonus: f64,
    ) -> Self {
        Self {
            exploration_bonus,
            rupee_weight,
            heart_container,
            heart_recovery,
            triforce_piece,
            damage_penalty,
            death_penalty,
            time_penalty,
            motion_weight,
            stagnation_penalty,
            stagnation_window,
            wall_bump_penalty,
            enemy_kill,
            dungeon_enter_bonus,
            new_item_bonus,
            item_tier_upgrade_bonus,
            first_sword_bonus,
            key_collected_bonus,
            magic_key_bonus,
            map_compass_bonus,
            item_used_bonus,
            item_cycle_bonus,
            activity_timeout_steps,
            all_fragments_bonus,
            level9_enter_bonus,
            ganon_reached_bonus,
            win_bonus,
            won: false,
            all_fragments_awarded: false,
            level9_entered: false,
            ganon_reached: false,
            visited: HashSet::new(),
            dungeons_entered: HashSet::new(),
            prev_hearts_byte: 0,
            prev_partial_hearts: 0,
            prev_rupees: 0,
            prev_triforce: 0,
            prev_link_x: 0,
            prev_link_y: 0,
            prev_kill_count: 0,
            idle_steps: 0,
            prev_inventory: [0; 16],
            prev_b_item: 0,
            steps_since_item_cycle: u32::MAX,
            steps_since_heart_recovery: u32::MAX,
            steps_since_rupee: u32::MAX,
            prev_bombs: 0,
            prev_arrows: 0,
            prev_keys: 0,
            first_sword_awarded: false,
            steps_since_progress: 0,
            prev_magic_key: 0,
            prev_map_bits: 0,
            prev_compass_bits: 0,
            died: false,
            first_step: true,
        }
    }

    pub fn reset(&mut self) {
        self.visited.clear();
        self.dungeons_entered.clear();
        self.prev_hearts_byte = 0;
        self.prev_partial_hearts = 0;
        self.prev_rupees = 0;
        self.prev_triforce = 0;
        self.prev_link_x = 0;
        self.prev_link_y = 0;
        self.prev_kill_count = 0;
        self.idle_steps = 0;
        self.prev_inventory = [0; 16];
        self.prev_b_item = 0;
        self.steps_since_item_cycle = u32::MAX;
        self.steps_since_heart_recovery = u32::MAX;
        self.steps_since_rupee = u32::MAX;
        self.prev_bombs = 0;
        self.prev_arrows = 0;
        self.prev_keys = 0;
        self.first_sword_awarded = false;
        self.steps_since_progress = 0;
        self.prev_magic_key = 0;
        self.prev_map_bits = 0;
        self.prev_compass_bits = 0;
        self.won = false;
        self.all_fragments_awarded = false;
        self.level9_entered = false;
        self.ganon_reached = false;
        self.died = false;
        self.first_step = true;
    }

    fn hearts_current(byte: u8) -> u8 {
        byte & 0x0F
    }
    fn hearts_max(byte: u8) -> u8 {
        (byte >> 4) & 0x0F
    }

    pub fn compute(&mut self, ram: &[u8], action: u8, want_breakdown: bool) -> RewardOutput {
        let map_cell = (ram[Self::RAM_MAP_X], ram[Self::RAM_MAP_Y]);
        let hearts_byte = ram[Self::RAM_HEARTS];
        let partial_hearts = ram[Self::RAM_PARTIAL_HEARTS];
        let rupees = ram[Self::RAM_RUPEES];
        let triforce_bits = ram[Self::RAM_TRIFORCE];
        let link_x = ram[Self::RAM_LINK_X];
        let link_y = ram[Self::RAM_LINK_Y];
        let dungeon_level = ram[Self::RAM_DUNGEON_LEVEL];
        let kill_count = ram[Self::RAM_KILL_COUNT];
        let mut inventory = [0u8; 16];
        for (i, slot) in inventory.iter_mut().enumerate() {
            *slot = ram[Self::RAM_INVENTORY_START + i];
        }
        let b_item = ram[Self::RAM_B_ITEM];
        let bombs = ram[Self::RAM_BOMBS];
        let arrows = ram[Self::RAM_ARROWS];
        let keys = ram[Self::RAM_KEYS];
        let sword = inventory[0];  // the sword tier is the window's first byte
        let magic_key = ram[Self::RAM_MAGIC_KEY];
        let map_bits = ram[Self::RAM_MAP_BITS];
        let compass_bits = ram[Self::RAM_COMPASS_BITS];

        // Boot-frame latch (2026-12-17 audit): captured BEFORE the
        // first_step block consumes the flag, mirroring Mario's
        // boot_frame pattern. A CONTINUE-menu warm start restores a
        // mid-game state whose milestone bytes ($0671, $0010, $0609,
        // $0672) may already sit at their latched values -- the first
        // post-restore compute would pay the whole milestone back-catalog
        // in one lump, none of it earned in this episode. The milestone
        // block below latches those already-true conditions SILENTLY on
        // the boot frame (Mario's checkpoint cursor skips rungs behind
        // the restore the same way); detection on every later step is
        // unchanged.
        let boot_frame = self.first_step;

        if self.first_step {
            self.prev_hearts_byte = hearts_byte;
            self.prev_partial_hearts = partial_hearts;
            self.prev_rupees = rupees;
            self.prev_triforce = triforce_bits;
            self.prev_link_x = link_x;
            self.prev_link_y = link_y;
            self.prev_kill_count = kill_count;
            self.prev_inventory = inventory;
            self.prev_b_item = b_item;
            self.prev_bombs = bombs;
            self.prev_arrows = arrows;
            self.prev_keys = keys;
            self.first_sword_awarded = sword != 0;
            self.prev_magic_key = magic_key;
            self.prev_map_bits = map_bits;
            self.prev_compass_bits = compass_bits;
            self.visited.insert(map_cell);
            // Latched here, ahead of the dungeon_enter payment below: the
            // restored dungeon was not entered in this episode.
            if dungeon_level != 0 {
                self.dungeons_entered.insert(dungeon_level);
            }
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        if !self.visited.contains(&map_cell) {
            self.visited.insert(map_cell);
            acc.add("exploration", self.exploration_bonus);
        }

        let dx = (link_x as i32 - self.prev_link_x as i32).unsigned_abs();
        let dy = (link_y as i32 - self.prev_link_y as i32).unsigned_abs();
        if self.motion_weight > 0.0 {
            acc.add("motion", self.motion_weight * (dx + dy) as f64);
        }

        if dx == 0 && dy == 0 {
            self.idle_steps += 1;
            if self.idle_steps > self.stagnation_window && self.stagnation_penalty != 0.0 {
                acc.add("stagnation", self.stagnation_penalty);
            }
        } else {
            self.idle_steps = 0;
        }

        if self.wall_bump_penalty != 0.0
            && (action & Self::DIRECTIONAL_MASK) != 0
            && dx == 0
            && dy == 0
        {
            acc.add("wall_bump", self.wall_bump_penalty);
        }

        self.prev_link_x = link_x;
        self.prev_link_y = link_y;

        // Rupee rate gate (2026-12-17 audit): the per-event payment had no
        // rate limit, and Zelda's screens respawn their pickups on
        // re-entry, so a leave-and-return walk farmed rupee_weight per
        // event indefinitely. Same machinery as the item_cycle gate:
        // a minimum interval between payments, under-payment direction
        // only (an event inside the window pays nothing; a decrease or
        // a wrap-around pays nothing at all).
        self.steps_since_rupee = self.steps_since_rupee.saturating_add(1);
        if rupees > self.prev_rupees
            && self.steps_since_rupee >= Self::RUPEE_MIN_INTERVAL_STEPS
        {
            acc.add("rupee", self.rupee_weight * (rupees - self.prev_rupees) as f64);
            self.steps_since_rupee = 0;
        }
        self.prev_rupees = rupees;

        if dungeon_level != 0 && !self.dungeons_entered.contains(&dungeon_level) {
            self.dungeons_entered.insert(dungeon_level);
            acc.add("dungeon_enter", self.dungeon_enter_bonus);
        }

        if kill_count > self.prev_kill_count {
            acc.add(
                "enemy_kill",
                self.enemy_kill * (kill_count - self.prev_kill_count) as f64,
            );
        }
        self.prev_kill_count = kill_count;

        let prev_max = Self::hearts_max(self.prev_hearts_byte);
        let curr_max = Self::hearts_max(hearts_byte);
        if curr_max > prev_max {
            acc.add(
                "heart_container",
                self.heart_container * (curr_max - prev_max) as f64,
            );
        }
        let prev_cur = Self::hearts_current(self.prev_hearts_byte);
        let curr_cur = Self::hearts_current(hearts_byte);
        // Heart-recovery rate gate (2026-12-17 audit). The asymmetry with
        // damage below (+20 per full heart regained vs -5 per heart lost
        // in the tuned profile) was farmable on its own: heart drops from
        // respawning overworld enemies are renewable, so fight-fade-
        // collect cycles harvested +20/heart forever. Same rate-gate
        // machinery as item_cycle/rupee -- minimum interval between
        // payments, under-payment direction (an event inside the window
        // pays nothing; damage below is untouched and stays per-event).
        self.steps_since_heart_recovery = self
            .steps_since_heart_recovery
            .saturating_add(1);
        if curr_cur > prev_cur
            && curr_max == prev_max
            && self.steps_since_heart_recovery >= Self::HEART_RECOVERY_MIN_INTERVAL_STEPS
        {
            acc.add(
                "heart_recovery",
                self.heart_recovery * (curr_cur - prev_cur) as f64,
            );
            self.steps_since_heart_recovery = 0;
        }
        if curr_cur < prev_cur {
            acc.add(
                "damage",
                self.damage_penalty * (prev_cur - curr_cur) as f64,
            );
        }
        self.prev_hearts_byte = hearts_byte;

        // Link is dead only when BOTH the full-heart nibble ($066F low
        // nibble) AND the partial-heart byte ($0670) reach zero. A
        // remaining half heart (partial_hearts != 0) means Link is still
        // alive even though the full-heart nibble already reads 0, so it
        // must not trigger the death penalty / episode end. The previous
        // partial value is tracked so the *actual* death — which lands one
        // or more steps after the full-heart nibble first hits 0 — is
        // still detected (by then prev_cur is already 0).
        //
        // PURITY: MEASURED-CONTRADICTED (2026-12-17 audit) -- see the tag
        // on RAM_HEARTS. The measured HP ladder
        //     $0670   255  127  254  126  253  125    0
        //     $066F    34   34   33   33   32   32   32
        // (configs/zelda.yaml solve block) shows $066F saturating at 32
        // through 1.0/0.5/0.0 hearts, so this gate's "low nibble = current
        // hearts" reading is contradicted by measurement, and the gate
        // survives ONLY because it additionally keys on $0670 == 0 -- the
        // one measured-exact dead byte. Changing the nibble semantics
        // requires a live differential run; NO behavior changes here.
        let was_alive = prev_cur > 0 || self.prev_partial_hearts > 0;
        if was_alive
            && curr_cur == 0
            && partial_hearts == 0
            && !boot_frame
        {
            acc.add("death", self.death_penalty);
            self.died = true;
            done = true;
        }
        self.prev_partial_hearts = partial_hearts;

        if !self.first_sword_awarded && sword != 0 {
            acc.add("first_sword", self.first_sword_bonus);
            self.first_sword_awarded = true;
        }

        let mut newly_acquired = 0u32;
        let mut upgrades = 0u32;
        for (i, (&prev, &cur)) in self
            .prev_inventory
            .iter()
            .zip(inventory.iter())
            .enumerate()
        {
            if prev == 0 && cur != 0 {
                // 2026-12-17 audit: $0658 (bombs) and $0659 (arrows) sit
                // inside this window and are RENEWABLE AMMO counters --
                // buy / drop-replenish cycles re-trigger the
                // "first acquisition" shape forever (+80 per cycle in the
                // tuned profile, with item_used paying +3 per drain on
                // the way out). They are masked out of new_item ONLY;
                // the quarantined ammo bytes stay wired to their own
                // item_used signals below, and the other item bytes in
                // the window keep their legitimately repeatable
                // across-episodes semantics (this is deliberately NOT a
                // latch of the whole signal). Ammo *upgrades* (prev != 0,
                // cur > prev) still count as tier upgrades below.
                if i != Self::RAM_BOMBS - Self::RAM_INVENTORY_START
                    && i != Self::RAM_ARROWS - Self::RAM_INVENTORY_START
                {
                    newly_acquired += 1;
                }
            } else if cur > prev && prev != 0 {
                upgrades += 1;
            }
        }
        if newly_acquired > 0 {
            acc.add("new_item", self.new_item_bonus * newly_acquired as f64);
        }
        if upgrades > 0 {
            acc.add(
                "item_tier_upgrade",
                self.item_tier_upgrade_bonus * upgrades as f64,
            );
        }
        self.prev_inventory = inventory;

        if keys > self.prev_keys && self.key_collected_bonus != 0.0 {
            acc.add(
                "key_collected",
                self.key_collected_bonus * (keys - self.prev_keys) as f64,
            );
        }
        self.prev_keys = keys;

        if magic_key > self.prev_magic_key {
            acc.add("magic_key", self.magic_key_bonus);
        }
        self.prev_magic_key = magic_key;

        let new_map_bits = (map_bits & !self.prev_map_bits).count_ones() as f64;
        let new_compass_bits = (compass_bits & !self.prev_compass_bits).count_ones() as f64;
        if new_map_bits > 0.0 {
            acc.add("map", self.map_compass_bonus * new_map_bits);
        }
        if new_compass_bits > 0.0 {
            acc.add("compass", self.map_compass_bonus * new_compass_bits);
        }
        self.prev_map_bits = map_bits;
        self.prev_compass_bits = compass_bits;

        if bombs < self.prev_bombs {
            acc.add(
                "item_used",
                self.item_used_bonus * (self.prev_bombs - bombs) as f64,
            );
        }
        if arrows < self.prev_arrows {
            acc.add(
                "item_used",
                self.item_used_bonus * (self.prev_arrows - arrows) as f64,
            );
        }
        self.prev_bombs = bombs;
        self.prev_arrows = arrows;

        // Item-cycle gate (2026-12-17). The old arm paid on EVERY B-item
        // change ($0656 != prev, both nonzero) with no direction or rate
        // gate: select-mashing with 2+ B items earned +0.5 per step
        // indefinitely -- the same "spam an input in place for free
        // reward" shape Mario's air bonus was gated against (see that
        // struct's comment). Two gates:
        //   1. Direction: pay only when the B-item byte INCREASES over
        //      the previous one. Legitimate select-cycling walks the
        //      byte forward; mash-back-and-forth oscillates and pays at
        //      most once per direction flip. The wrap-around leg
        //      (cycling past the last owned item back to the first) is
        //      NOT credited -- the owned-item set needed to tell it apart
        //      from a backward mash is not witnessed here, and this gate
        //      errs on under-payment, never over.
        //   2. Rate: a minimum interval between payments
        //      (ITEM_CYCLE_MIN_INTERVAL_STEPS), so even the legitimate
        //      forward walk cannot be juiced by rapid select taps. The
        //      counter saturates at "armed" until the first payment.
        self.steps_since_item_cycle = self.steps_since_item_cycle.saturating_add(1);
        if b_item != self.prev_b_item
            && self.prev_b_item != 0
            && b_item != 0
            && b_item > self.prev_b_item
            && self.steps_since_item_cycle >= Self::ITEM_CYCLE_MIN_INTERVAL_STEPS
        {
            acc.add("item_cycle", self.item_cycle_bonus);
            self.steps_since_item_cycle = 0;
        }
        self.prev_b_item = b_item;

        let new_pieces = (triforce_bits & !self.prev_triforce).count_ones() as f64;
        if new_pieces > 0.0 {
            acc.add("triforce", self.triforce_piece * new_pieces);
        }
        self.prev_triforce = triforce_bits;

        // Win-chain milestones (each fires ONCE) so progress toward Ganon is
        // the dominant attractor over exploration. Ordered by lateness:
        //   all 8 fragments ($0671==0xFF, Level 9 openable) -> +all_fragments
        //   entered Level 9 ($0010==9)                      -> +level9_enter
        //   reached the Ganon fight (song 0x02)             -> +ganon_reached
        //   Ganon defeated ($0672!=0) / ending song (0x10)  -> +win_bonus, WIN
        let ganon_defeated_byte = ram[Self::RAM_GANON_DEFEATED];
        let song = ram[Self::RAM_SONG];
        // Boot-frame gate (2026-12-17 audit): a CONTINUE-menu warm start
        // can restore a state whose milestone bytes already sit at their
        // latched values. On the boot frame we latch those conditions
        // SILENTLY -- skipped, never paid, exactly like Mario's checkpoint
        // cursor arming past rungs behind a mid-level restore -- so the
        // back-catalog cannot be lump-paid on (or after) the first
        // post-restore step. Restoring an already-won state reports
        // success via `won` without re-firing the jackpot or ending the
        // episode. Milestones reached through PLAY pay as before.
        if boot_frame {
            if triforce_bits == 0xFF {
                self.all_fragments_awarded = true;
            }
            if dungeon_level == 9 {
                self.level9_entered = true;
            }
            if song == Self::SONG_GANON {
                self.ganon_reached = true;
            }
            if ganon_defeated_byte != 0 || song == Self::SONG_ENDING {
                self.won = true;
            }
        } else {
            if !self.all_fragments_awarded && triforce_bits == 0xFF {
                acc.add("all_fragments", self.all_fragments_bonus);
                self.all_fragments_awarded = true;
            }
            if !self.level9_entered && dungeon_level == 9 {
                acc.add("level9_enter", self.level9_enter_bonus);
                self.level9_entered = true;
            }
            // 2026-12-17 audit: this milestone bit-ANDed the one-hot song
            // byte (`song & SONG_GANON != 0`), so any track code sharing
            // the 0x02 bit -- e.g. 0x03 -- paid +30000 without the Ganon
            // fight existing. The win test three lines below already
            // argues (and tests) EQUALITY for the same reason: the song
            // byte is a one-hot active-track code, not a bitfield. The
            // milestone now matches it.
            if !self.ganon_reached && song == Self::SONG_GANON {
                acc.add("ganon_reached", self.ganon_reached_bonus);
                self.ganon_reached = true;
            }
            // Terminal: Ganon dead (the monotonic $0672 flag) or the ending theme
            // playing (Zelda rescued). Fire the jackpot once and end the episode.
            // `song` is a one-hot active-track byte, so test the ending track by
            // EQUALITY (not a bit-AND): the Level-9 ($20) and Ganon-fight ($02)
            // tracks are distinct values that must never satisfy the win.
            if !self.won && (ganon_defeated_byte != 0 || song == Self::SONG_ENDING) {
                acc.add("win", self.win_bonus);
                self.won = true;
                done = true;
            }
        }

        acc.add("time_penalty", self.time_penalty);

        if self.activity_timeout_steps > 0 {
            if acc.made_progress {
                self.steps_since_progress = 0;
            } else {
                self.steps_since_progress += 1;
            }
            if self.steps_since_progress >= self.activity_timeout_steps {
                done = true;
            }
        }

        let level_id = format!("map_{:02x}_{:02x}", map_cell.0, map_cell.1);
        RewardOutput {
            reward: acc.total,
            done,
            level_id,
            breakdown_delta: acc.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        // WIN = Ganon defeated ($0672) / Zelda rescued (ending song), latched
        // in `won`. The old predicate (all 8 fragments collected) declared
        // victory ~3 dungeons + the final boss too early — collecting every
        // fragment only OPENS Level 9; it is not winning the game.
        //
        // UNCONFIRMED when true: both paths into `won` are
        // UNWITNESSED-EXTERNAL (see the win-chain tag), and $0609 has a
        // conflicting in-repo receipt. Declared `WinWitness::Unwitnessed`
        // in `WIN_WITNESS_LEDGER`.
        self.won && !self.died
    }
}

// ============================================================
// Mario — Super Mario Bros. NES
// ============================================================

#[derive(Clone)]
pub struct MarioReward {
    forward_weight: f64,
    score_weight: f64,
    death_penalty: f64,
    completion_bonus: f64,
    time_penalty: f64,
    /// Multiplier on per-checkpoint bonuses. `0.0` disables the dense
    /// reward shaping entirely (recovers the prior pure-progress
    /// behavior). `1.0` is the recommended default for tile-mode
    /// training, where PPO needs strong intermediate signal to learn.
    checkpoint_scale: f64,
    /// Per-step bonus when Mario is airborne AND moving right. Targets
    /// the "needs to learn jumping" failure mode observed at
    /// depth_scalar=1275 (first pipe before staircase) where the
    /// policy converged on "run right on flat ground" but couldn't
    /// commit to the run+jump action sequence required to clear
    /// pipes. `forward_weight * vel_x` rewards horizontal speed only;
    /// `air_bonus_weight` adds a vertical signal so PPO sees positive
    /// gradient on action 4 (right+A+B = run-jump-right).
    ///
    /// Gating on vel_x>0 is critical — otherwise the agent learns to
    /// jump in place (action 5 = "A") for free reward without
    /// progressing. With the gate, the bonus only fires when Mario
    /// is genuinely jumping while running forward.
    ///
    /// 0.0 disables. Suggested values: 0.5 to 1.0. Higher than
    /// forward_weight × Mario's max speed (~30) would dominate the
    /// per-step gradient and over-bias toward jumping.
    air_bonus_weight: f64,
    /// Death-cause differentiation. The base `death_penalty` always
    /// fires on death; these add an EXTRA penalty depending on HOW
    /// Mario died, giving PPO a sharper gradient than a single
    /// undifferentiated -15:
    ///
    /// * `pit_fall_extra`: triggered when Mario was airborne with
    ///   Y > 200 at the moment of death (he was falling through a
    ///   pit). Suggested -15 to -30. Teaches the policy to commit
    ///   to jumps EARLIER on approach to gaps.
    /// * `enemy_death_extra`: triggered when an active enemy is
    ///   within 1 tile of Mario at the moment of death. Teaches
    ///   the policy that enemy contact while small is dangerous
    ///   (vs. jumping ON top of an enemy, which DOESN'T fire this
    ///   penalty because the contact frame typically has the enemy
    ///   already despawned/transitioning).
    ///
    /// Both 0.0 = backward compat (single death penalty as before).
    pit_fall_extra: f64,
    enemy_death_extra: f64,
    /// Periodic "still alive" bonus. Fires +`survival_bonus` once
    /// every `survival_block_steps` compute() calls. Both 0 disables
    /// (back-compat default). Useful for breaking plateaus where the
    /// agent needs gradient on "stay alive long enough to attempt the
    /// hard maneuver" — episodes that die early earn nothing, episodes
    /// that survive past the first 150 steps get +300, etc. Stacks
    /// across blocks: surviving 600 steps earns 4× the bonus.
    survival_bonus: f64,
    survival_block_steps: u32,
    /// Counts compute() calls within the current episode. Reset in
    /// reset() (between episodes) but NOT on level transition — the
    /// "still alive" signal is genuinely about episode duration, and
    /// resetting would make level transitions briefly erase the
    /// progress credit.
    step_count: u32,
    /// Bonus fired ONCE per successful jump landing where Mario covered
    /// `jump_clear_min_dx` X-units of forward progress while airborne.
    /// Approximates "cleared a pit / hopped a Goomba" without needing
    /// per-tile pit detection: any productive jump-and-land pattern
    /// fires it. Designed as positive-reinforcement counterpart to
    /// pit_fall_extra (which the same scheme PUNISHES). Set both:
    /// pit_fall_extra=0 + jump_clear_bonus>0 = pure carrot.
    jump_clear_bonus: f64,
    jump_clear_min_dx: u32,
    /// Was Mario on the ground at the previous compute() call. Used to
    /// detect ground→air and air→ground transitions for the bonus.
    prev_on_ground: bool,
    /// X-position at the moment Mario left the ground. Difference vs
    /// current x at landing-time = horizontal distance covered in air.
    air_start_x: u32,
    prev_x: u32,
    /// Furthest X position reached this episode. Used to gate the
    /// `forward` reward on NEW progress only — backtracking earns 0,
    /// not negative — which prevents the agent from learning "always
    /// press right out of fear of losing reward" and lets it back up
    /// to time jumps. Reset on LEVEL change (a new level restarts x
    /// small; a same-level sub-area flip only pins it -- see the
    /// 2026-12-17 note in compute) + episode start.
    max_x_visited: u32,
    /// Index of the next checkpoint not yet awarded this episode. We
    /// only fire each checkpoint once — once Mario has crossed
    /// `CHECKPOINTS[i].0`, the bonus is added and `next_checkpoint`
    /// advances. Reset on episode start + LEVEL change (level identity
    /// = world + displayed level; a same-level sub-area flip keeps the
    /// cursor so a rung can't be re-paid -- see the 2026-12-17 note in
    /// compute).
    next_checkpoint: usize,
    prev_lives: u8,
    prev_score: u64,
    prev_world: u8,
    prev_level: u8,
    prev_display_level: u8,
    completed: bool,
    won: bool,
    /// Durable per-episode "cleared at least one level" latch. Set on any
    /// flagpole touch OR castle clear; reset only on episode start. Unlike
    /// `completed` it is never re-armed on a level change, and unlike the old
    /// predicate it is not gated on `!died` — drives `episode_success` so a real
    /// clear followed by a later death still counts (see the note there).
    cleared_any: bool,
    died: bool,
    first_step: bool,
}

impl MarioReward {
    // PURITY: WITNESSED (2026-08-27) — the whole block, deliberately.
    // Every constant below describes an event this project has watched, on
    // a game it has completely solved: all 32 levels cleared on ONE
    // cold-boot tape with `state_loads=0` and a rendered ending frame.
    // $001D float_state == 3 (flagpole) and $075C == 3 (x-4 castle) fired
    // 32 times in that tape; $0760's area-byte correction is itself a
    // banked result. The 2026-08-27 provenance pass tagged 23 constants in
    // this file UNWITNESSED-EXTERNAL and tagged NONE of these, because the
    // discriminant does not bite where the event was witnessed.
    // **These are maximally load-bearing and fully earned. Do not move
    // them** — a behaviour change to SMB's reward invalidates banked runs,
    // and stripping an earned constant to look rigorous is over-withdrawal,
    // the same error wearing the opposite mask.
    const RAM_X_PAGE: usize = 0x006D;
    const RAM_X_LOW: usize = 0x0086;
    const RAM_LIVES: usize = 0x075A;
    const RAM_PLAYER_STATE: usize = 0x000E;
    const RAM_WORLD: usize = 0x075F;
    const RAM_LEVEL: usize = 0x0760;
    /// Displayed level-within-world (0-3): x-1=0 .. x-4=3. Emulator-verified.
    /// The robust "was in an x-4 castle" signal — warps come from x-2 (=1),
    /// so a world increment with prev_display_level==3 is a real castle clear.
    const RAM_DISPLAY_LEVEL: usize = 0x075C;
    const DISPLAY_LEVEL_CASTLE: u8 = 3; // x-4
    const RAM_FLOAT_STATE: usize = 0x001D;
    const PLAYER_STATE_DYING: u8 = 0x0B;
    const PLAYER_STATE_DEAD: u8 = 0x06;

    /// Per-level progress milestones (x-position threshold, base bonus).
    /// Bonuses are scaled by the `checkpoint_scale` weight at runtime
    /// so users can tune the strength globally without per-checkpoint
    /// YAML knobs.
    ///
    /// Why per-level tables instead of one shared list: 1-1 has a
    /// staircase at x=2700; 1-2 is a vertical underground level with
    /// no staircase at all and totally different obstacle x-positions.
    /// Sharing the table would have 1-1's bonuses fire opportunistically
    /// at random spots in 1-2 and provide no signal at the actual
    /// 1-2 obstacles. Per-level tables preserve dense gradient signal
    /// across the curriculum.
    ///
    /// `checkpoints_for(world, level)` returns the right table; the
    /// `next_checkpoint` cursor is reset on every level-identity change
    /// (world byte or displayed level; a same-level sub-area flip keeps
    /// it -- see the 2026-12-17 note in `compute`).
    const LEVEL_1_1: &'static [(u32, f64)] = &[
        (350, 50.0),    // past first pipe
        (720, 100.0),   // past first pit
        (1100, 150.0),  // past first horizontal pipe
        (1640, 250.0),  // past large pit
        // 2026-05-07 — bridge the 1640→2100 dead zone. The
        // population pinned at depth ≈1956 for 50+ gens because no
        // dense signal exists between the large-pit reward and the
        // obstacle-complex reward. A genome that crosses 1640 has
        // 460 units of "blind walking" before the next reinforcement,
        // and any death in that zone (the pipe-cluster + Goombas at
        // ~1700-1900) wipes the gradient. Two thin intermediates fill
        // the gap.
        (1800, 175.0),  // past pipe-cluster + Goomba lane
        (1980, 300.0),  // approach to obstacle complex
        (2100, 400.0),  // past obstacle complex
        (2700, 600.0),  // at staircase base
        // 2026-05-09 — bridge the 2700→2900 staircase dead zone.
        // Same mechanism that broke the 1640→2100 wall: with no
        // dense signal across the multi-jump staircase, PPO has
        // nothing to gradient-descent on. Empirical evidence: 142-
        // gen run pinned at depth=2753 (one tile past 2700) for
        // 127 consecutive generations. A genome that crosses 2700
        // gets +600 once, then 199 units of reward silence until
        // 2900 — and the boosted +2000 at the top is unreachable
        // without solving the staircase jump pattern PPO can't
        // signal-find. +800 at 2820 (≈halfway up the staircase)
        // turns "make ANY progress on the staircase" into a
        // gradient-detectable event.
        (2820, 800.0),
        // 2026-05-08 — boost top-of-staircase from 1000 -> 2000.
        // Run gen 117-465 plateau'd at depth 3161 with only ~3
        // clears in last 50 gens. Doubling this checkpoint makes
        // "reach the staircase top" a much stronger attractor and
        // tightens the gradient on the multi-jump motor pattern
        // separating staircase-base (2700) from flagpole (3160).
        (2900, 2000.0),  // top of staircase, near flag
        // 2026-05-08 — new beyond-flag checkpoint. Mario at x>=3000
        // has cleared the flagpole (flag is at x≈2960; agent slides
        // off pole onto castle area at x=3050+). Firing +1500 here
        // gives the policy a final terminal landmark that's distinct
        // from the +2000 staircase-top reward, so the policy gets
        // gradient on the last 200 X-units (the actual flag-touch
        // motor pattern) rather than only on reaching-the-staircase.
        (3000, 1500.0),
    ];

    /// World 2-1 dense ladder — calibrated from the 2026-07-16/17
    /// campaign's empirical hazard map (pit-trap ~1640, enemy pack
    /// ~1658, 4-tall piranha pipe ~1904, pit to ~1963, corridor to the
    /// staircase, flag ~3161). Without this table 2-1 trained on
    /// forward-progress alone; at gamma 0.9 the completion bonus is
    /// invisible >~200px out and the pool provably collapsed to a
    /// frozen death line at ~1891 after touching x=3300.
    const LEVEL_2_1: &'static [(u32, f64)] = &[
        (400, 50.0),    // past the opening enemies
        (800, 100.0),   // mid approach
        (1200, 150.0),  // approach to the runway
        (1421, 200.0),  // the runway line
        (1640, 275.0),  // pit-trap edge survived
        (1760, 350.0),  // past the enemy pack
        (1904, 425.0),  // at the piranha pipe
        (1990, 550.0),  // PAST the pipe+pit compound (the campaign wall)
        (2200, 600.0),  // corridor
        (2600, 675.0),  // corridor deep
        (2900, 750.0),  // staircase base
        (3100, 850.0),  // final approach
    ];

    /// Generic dense ladder for any level with no calibrated table:
    /// a checkpoint every 256px. Coarse, but it guarantees NO level
    /// ever again trains in a reward desert (the World-2 fallthrough
    /// oversight): with gamma 0.9, some forward signal must exist
    /// within every ~200px or distant progress cannot be credited.
    const GENERIC_LADDER: &'static [(u32, f64)] = &[
        (256, 40.0), (512, 80.0), (768, 120.0), (1024, 160.0),
        (1280, 200.0), (1536, 240.0), (1792, 280.0), (2048, 320.0),
        (2304, 360.0), (2560, 400.0), (2816, 440.0), (3072, 480.0),
        (3328, 520.0), (3584, 560.0), (3840, 600.0),
    ];
    // Note: a previous revision (commit 7bb95b4) added 5 dense
    // intermediate checkpoints at 1850/2000/2200/2400/2600 — the
    // population stalled at depth=1275 long before the dense zone.
    // The current 2-checkpoint addition is narrower: only the
    // bridge between known-reachable depth (1956) and the next
    // existing milestone (2100). If the agent never reaches 1800
    // anyway, the new checkpoints don't change anything; if it
    // does, they should pull it past the obstacle complex.

    /// 1-2 UNDERGROUND MAIN (area byte 2). The long underground half of
    /// 1-2. Obstacles: jumping pipes (~x=400), green pipe gauntlet
    /// (~x=1300), final descent to warp zone OR continuation gauntlet
    /// (~x=2300). Calibrated from emulator playthrough — not as
    /// obstacle-dense as 1-1 but still has clear chokepoints worth
    /// signaling. Mapped to area byte 2 (see `checkpoints_for`).
    const LEVEL_1_2: &'static [(u32, f64)] = &[
        (400, 50.0),    // past first jumping-pipe section
        (900, 100.0),   // past mid-level brick clusters
        // 2026-06-25 — split the 900→1300 reward gap. Standard dead-zone
        // bridge (cf. 1-1's 1640→2100 / 2700→2900): a 400-unit reward-
        // silent span gets a thin intermediate so crossing it is
        // gradient-detectable. NOTE: an A/B warm-started directly in the
        // underground showed it is learnable WITHOUT this bridge — both
        // the dense and no-shaping arms reach x~980 trivially, so the
        // greedy 1-1 policy's x~980 stall was a replay artifact, not a
        // training wall. The real binding stall is later: both arms
        // plateaued at ~2435/2618, inside the 2300→2700 gap. This 1150
        // entry is harmless density; the data-motivated future bridge is
        // ~2500 (see follow-up).
        (1150, 150.0),  // splits the 900→1300 gap (harmless density)
        (1300, 200.0),  // past green pipe gauntlet
        (1900, 350.0),  // past long-jump section
        (2300, 500.0),  // approach to warp zone / level end
        (2700, 1000.0), // near pipe to overworld / 1-3
    ];

    /// 1-3 (area byte 3). The above-ground floating-platform level. Ladder
    /// is APPROXIMATE — evenly-spaced with the dead-zone-bridge principle
    /// (no >450px reward-silent span) rather than per-obstacle calibrated,
    /// since no 1-3-clearing policy exists yet to map the real chokepoints.
    /// Refine from a clearing replay once available. Mapped to area byte 3.
    const LEVEL_1_3: &'static [(u32, f64)] = &[
        (250, 50.0),
        (600, 90.0),
        (1000, 140.0),
        (1400, 220.0),
        (1800, 340.0),
        // 2026-06-25 — bridge the 1800→2200 gap: the seed policy's
        // stochastic reach plateaued at x~1872 here (just past 1800),
        // so split the dead zone to make progress past it detectable.
        (2000, 420.0),
        (2200, 520.0),
        (2560, 900.0),  // approach to flagpole / level end
    ];

    /// 1-4 (area byte 4 — the castle: lava pits, firebars, the bridge/
    /// axe at the end). APPROXIMATE evenly-spaced ladder with the
    /// dead-zone-bridge principle; refine from a clearing replay. Mapped
    /// to area byte 4 (confirmed empirically: a 1-3-clearing policy
    /// transitions to displaylvl 3 / area byte 4 = 1-4).
    const LEVEL_1_4: &'static [(u32, f64)] = &[
        (300, 60.0),
        (700, 110.0),
        // 2026-06-26 — DENSE ramp through the x814→994 platform-hop.
        // Trajectory investigation: x814 is a jump-UP onto an elevated
        // platform-hop section (the furthest env hops platforms at
        // y~80-112; the collapsed policy stays at the bottom y~176,
        // oscillating against the step, never jumping). The 700→1100 gap
        // had NO dense reward, so the high-variance jump path competed
        // against the safe-stall with zero reinforcement → risk-aversion
        // collapse to x814. Dense, increasing checkpoints through the
        // platform-hop reward each successful hop so attempting the path
        // beats stalling.
        (840, 250.0),
        (920, 350.0),
        (1000, 450.0),
        (1100, 550.0),
        (1300, 700.0),
        (1500, 850.0),
        (1700, 1000.0),
        (1900, 1200.0),
        (2100, 1450.0),
        (2300, 1700.0),
        // 2026-06-26 — densify the final Bowser-bridge (2430→2560). The
        // agent reaches the bridge approach (~x2430) regularly but only
        // crosses into world 2 ~10% of iters; dense reward across the
        // bridge reinforces each step of the rare crossing to raise the
        // rate (toward consolidation).
        (2430, 1900.0),  // bridge approach (reached regularly)
        (2500, 2150.0),  // mid-bridge
        (2560, 2400.0),  // the axe / world-2 crossing
    ];

    /// Look up the dense-reward checkpoints for a given (world, level).
    /// Returns an empty slice for levels we haven't tuned, which means
    /// only the baseline forward_progress + completion_bonus fire on
    /// those levels. Not harmful — just less dense signal until the
    /// table is calibrated.
    fn checkpoints_for(world: u8, level: u8) -> &'static [(u32, f64)] {
        // NOTE: `level` here is the raw AREA byte ($0760), NOT the
        // displayed level number ($075C). A single displayed level can
        // span multiple area bytes. Verified empirically by replaying a
        // 1-1-clearing policy and logging ($075F, $075C, $0760):
        //   area 0 = 1-1 (full level, x up to ~3266)
        //   area 1 = 1-2 ENTRANCE (short above-ground bit, ~125 steps)
        //   area 2 = 1-2 UNDERGROUND MAIN (the long pipe-gauntlet half)
        //   area 3 = 1-3
        // The 1-2 obstacle ladder (LEVEL_1_2: pipes at 400, gauntlet at
        // 1300, warp at 2300) describes the UNDERGROUND, so it belongs on
        // area 2 — NOT area 1. It was previously mis-wired to area 1 (the
        // brief entrance), which left the underground main — where the
        // policy demonstrably stalls at x~980 — with ZERO dense signal,
        // and fired the underground bonuses on the wrong geometry.
        match (world, level) {
            (0, 0) => Self::LEVEL_1_1,
            // area 1 = 1-2 entrance: short and easy; no dense table
            // needed (forward + completion carry it).
            (0, 1) => &[],
            (0, 2) => Self::LEVEL_1_2,
            (0, 3) => Self::LEVEL_1_3,
            (0, 4) => Self::LEVEL_1_4,
            // World 2-1: calibrated (see LEVEL_2_1). Every other
            // uncalibrated level gets the generic every-256px ladder —
            // never again a reward desert (the World-2 fallthrough that
            // cost 2-1 seventeen machine-hours).
            (1, 0) => Self::LEVEL_2_1,
            _ => Self::GENERIC_LADDER,
        }
    }

    pub fn new(
        forward_weight: f64,
        score_weight: f64,
        death_penalty: f64,
        completion_bonus: f64,
        time_penalty: f64,
        checkpoint_scale: f64,
        air_bonus_weight: f64,
        pit_fall_extra: f64,
        enemy_death_extra: f64,
        survival_bonus: f64,
        survival_block_steps: u32,
        jump_clear_bonus: f64,
        jump_clear_min_dx: u32,
    ) -> Self {
        Self {
            forward_weight,
            score_weight,
            death_penalty,
            completion_bonus,
            time_penalty,
            checkpoint_scale,
            air_bonus_weight,
            pit_fall_extra,
            enemy_death_extra,
            survival_bonus,
            // Guard against zero (would div-by-zero on the modulo);
            // 1 means "fire every step" — degenerate but valid.
            survival_block_steps: survival_block_steps.max(1),
            step_count: 0,
            jump_clear_bonus,
            jump_clear_min_dx,
            prev_on_ground: true,
            air_start_x: 0,
            prev_x: 0,
            max_x_visited: 0,
            next_checkpoint: 0,
            prev_lives: 0,
            prev_score: 0,
            prev_world: 0,
            prev_level: 0,
            prev_display_level: 0,
            completed: false,
            won: false,
            cleared_any: false,
            died: false,
            first_step: true,
        }
    }
    pub fn reset(&mut self) {
        self.step_count = 0;
        self.prev_on_ground = true;
        self.air_start_x = 0;
        self.prev_x = 0;
        self.max_x_visited = 0;
        self.next_checkpoint = 0;
        self.prev_lives = 0;
        self.prev_score = 0;
        self.prev_world = 0;
        self.prev_level = 0;
        self.prev_display_level = 0;
        self.completed = false;
        self.won = false;
        self.cleared_any = false;
        self.died = false;
        self.first_step = true;
    }

    fn read_x(ram: &[u8]) -> u32 {
        256 * ram[Self::RAM_X_PAGE] as u32 + ram[Self::RAM_X_LOW] as u32
    }
    fn read_score(ram: &[u8]) -> u64 {
        let mut score: u64 = 0;
        for d in &ram[0x07DE..0x07E4] {
            score = score * 10 + *d as u64;
        }
        score
    }

    /// Map the internal SMB area byte (`$0760`) to the displayed level
    /// label (e.g. "1-2"). `$0760` is an internal area *index*, not a
    /// 0-indexed level number: several area indices collapse onto a single
    /// displayed level and the numbering is non-contiguous, so the naive
    /// `area + 1` mislabels every level from the underground onward — the
    /// underground lives at area byte 2, which `+1` wrongly reports as
    /// "1-3". This mirrors the empirically-verified `AREA_TO_LEVEL` table
    /// the Python trainer uses so Rust and Python telemetry agree.
    fn level_label(world: u8, area: u8) -> String {
        let world_num = world as u16 + 1;
        match area {
            0 => format!("{}-1", world_num),
            1 => format!("{}-1->2", world_num),
            2 => format!("{}-2", world_num),
            5 => format!("{}-3", world_num),
            6 => format!("{}-4", world_num),
            other => format!("{}-area{}", world_num, other),
        }
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let x = Self::read_x(ram);
        let score = Self::read_score(ram);
        let lives = ram[Self::RAM_LIVES];
        let world = ram[Self::RAM_WORLD];
        let level = ram[Self::RAM_LEVEL];
        let display_level = ram[Self::RAM_DISPLAY_LEVEL];
        // Boot-frame latch (2026-12-17): captured BEFORE the first_step
        // block consumes the flag. A warm start restored mid-death-
        // animation ($000E == 0x0B) used to pay the full death penalty on
        // the very first compute of the episode -- a death the agent did
        // not earn in this episode. Detection on every later frame is
        // unchanged.
        let boot_frame = self.first_step;

        if self.first_step {
            self.prev_x = x;
            self.max_x_visited = x;
            self.prev_score = score;
            self.prev_lives = lives;
            self.prev_world = world;
            self.prev_level = level;
            self.prev_display_level = display_level;
            // Arm the checkpoint cursor at the episode's TRUE starting
            // position: a mid-level restore (curriculum warm start,
            // archive return, backplay rung) must not lump-pay every
            // rung behind it on step 1. Rungs behind the start are
            // skipped, never paid — a level-entrance restore skips
            // nothing, so forward play from the start is unchanged.
            let checkpoints = Self::checkpoints_for(world, level);
            while self.next_checkpoint < checkpoints.len()
                && x >= checkpoints[self.next_checkpoint].0
            {
                self.next_checkpoint += 1;
            }
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        if world != self.prev_world || level != self.prev_level {
            let world_incremented = world > self.prev_world;
            // 2026-12-17 -- split the transition into NEW-LEVEL vs
            // SAME-LEVEL sub-area. The level identity is (world,
            // displayed level) = $075F + $075C; the area byte $0760 also
            // flips for sub-areas of the SAME displayed level (1-1's
            // underground coin room, 1-2's entrance->underground pair),
            // and x restarts small inside those. The old unconditional
            // `next_checkpoint = 0` re-armed the ladder on every such
            // flip: entering 1-1's coin room at x~1630 and piping back
            // out re-paid every 1-1 rung <= the return x (~+550 x
            // checkpoint_scale per round trip, farmable). Now the cursor
            // resets only on a level-identity change -- a new level where
            // x restarts small, preserving the documented re-fire for
            // 1-2+ -- and a sub-area flip keeps the cursor, so each rung
            // pays at most once per episode per level. max_x_visited is
            // pinned rather than clobbered on the sub-area leg so the
            // round trip earns no forward either. Coherence assumption:
            // $075C and $0760 land on the same transition frame, the
            // same coherence the castle gate below already relies on
            // (F52); if $075C lagged a frame the reset would heal on the
            // next area change, since a sub-area entry re-seeds the scan
            // at small x with the entrance tables empty or behind it.
            let level_changed =
                world != self.prev_world || display_level != self.prev_display_level;
            self.prev_x = x;
            if level_changed {
                self.max_x_visited = x;
                // Reset checkpoint cursor on every level transition so
                // the bonuses re-fire on the new level. Without this,
                // levels 1-2+ would never produce checkpoint signal
                // because all were "consumed" during 1-1.
                self.next_checkpoint = 0;
            } else {
                // Same level, different sub-area: keep the cursor (no
                // re-payment) and pin forward progress to the furthest x
                // already reached -- the sub-area's small restarted x must
                // not lower the bar.
                self.max_x_visited = self.max_x_visited.max(x);
            }
            // A LEGITIMATE castle clear = the world byte incremented AND Mario
            // was in an x-4 castle (display level $075C == 3). SMB castles end
            // with the axe/Bowser walk (no flagpole), so float_state never
            // reaches 3 and the flagpole predicate below can't credit it. But
            // a raw world-byte rise ALSO happens on warp-zone pipes (1-2's
            // warp jumps to 2-1/3-1/4-1), which must NOT count as beating a
            // castle — warps leave from x-2 ($075C==1), so gating on the
            // previous display level distinguishes them. (F52; the earlier
            // fix credited every world rise, wrongly rewarding warps.)
            if world_incremented && self.prev_display_level == Self::DISPLAY_LEVEL_CASTLE {
                if !self.won {
                    acc.add("completion", self.completion_bonus);
                }
                self.won = true; // durable success latch (survives the reset below)
                self.cleared_any = true; // durable "cleared a level" latch for curriculum/BC
            }
            // Always re-arm the flagpole-completion latch on ANY level change
            // so the next level's flag-touch fires its own bonus. Without this,
            // only the first level's clear would pay out. (Castle clears set
            // `won` above and still re-arm here, so the NEXT world's x-1
            // flagpole is not suppressed — the previous fix left it latched.)
            self.completed = false;
            self.prev_world = world;
            self.prev_level = level;
            self.prev_display_level = display_level;
        }
        // Reward NEW forward progress only — the delta between current x
        // and the furthest x reached this episode. Backtracking yields 0
        // (not negative), so the agent can back up to time a jump
        // without paying for the retreat. The reward magnitude is
        // unchanged when Mario only moves forward; the change kicks in
        // exactly when he reverses direction.
        let new_progress = (x as i64 - self.max_x_visited as i64).max(0);
        acc.add("forward", self.forward_weight * new_progress as f64);
        if x > self.max_x_visited {
            self.max_x_visited = x;
        }
        self.prev_x = x;

        // Air bonus: reward Mario for being airborne while moving right.
        // RAM[$001D] (float_state) is 0 when on ground, nonzero when in
        // air. RAM[$0057] is signed Mario X velocity. The gate ensures
        // we only pay for productive jumps (running through pipes,
        // clearing pits) — not stationary jumping in place.
        let on_ground = ram[Self::RAM_FLOAT_STATE] == 0;
        if self.air_bonus_weight != 0.0 {
            let vel_x = ram[0x0057] as i8 as i32;
            if !on_ground && vel_x > 0 {
                acc.add("air", self.air_bonus_weight);
            }
        }

        // Jump-clear bonus: fires once per successful airborne arc that
        // covered at least `jump_clear_min_dx` of forward progress.
        // Detect transitions: ground → air (record air_start_x), and
        // air → ground (compare current x to air_start_x). Approximates
        // "cleared an obstacle" without needing tile-level pit detection.
        if self.jump_clear_bonus != 0.0 {
            if self.prev_on_ground && !on_ground {
                // Just left the ground — record where the jump started.
                self.air_start_x = x;
            } else if !self.prev_on_ground && on_ground {
                // Just landed — credit if we covered enough horizontal
                // distance during the air period. saturating_sub guards
                // against backward-jump landings (rare but possible if
                // Mario hits a wall mid-air and lands further left).
                let dx = x.saturating_sub(self.air_start_x);
                if dx >= self.jump_clear_min_dx {
                    acc.add("jump_clear", self.jump_clear_bonus);
                }
            }
        }
        self.prev_on_ground = on_ground;

        // Periodic survival bonus. Increment first, then check the
        // boundary so step 150 (not step 0) gets the first credit.
        self.step_count = self.step_count.wrapping_add(1);
        if self.survival_bonus != 0.0
            && self.step_count.is_multiple_of(self.survival_block_steps)
        {
            acc.add("survival", self.survival_bonus);
        }

        // Dense progress checkpoints. Each crossing fires once per
        // episode and gives PPO a strong intermediate value signal at
        // the obstacle — much easier to learn from than a single
        // sparse "+2000 at the flag" reward at the trajectory tail.
        // Checkpoints are sorted by x so a single-pointer scan suffices.
        // Per-level tables: world/level lookup runs once per step
        // (constant time) so the cost is negligible vs the GPU/Pool work.
        if self.checkpoint_scale != 0.0 {
            let checkpoints = Self::checkpoints_for(world, level);
            while self.next_checkpoint < checkpoints.len() {
                let (threshold, bonus) = checkpoints[self.next_checkpoint];
                if x < threshold {
                    break;
                }
                acc.add("checkpoint", self.checkpoint_scale * bonus);
                self.next_checkpoint += 1;
            }
        }

        acc.add(
            "score",
            self.score_weight * (score as i64 - self.prev_score as i64).max(0) as f64,
        );
        self.prev_score = score;

        let player_state = ram[Self::RAM_PLAYER_STATE];
        if !self.died
            && !boot_frame
            && (player_state == Self::PLAYER_STATE_DYING
                || player_state == Self::PLAYER_STATE_DEAD
                || lives < self.prev_lives)
        {
            acc.add("death", self.death_penalty);
            // Differentiate cause-of-death so PPO sees a sharper
            // gradient on each failure mode. Detection runs at the
            // moment of death state-transition (per-step compute is
            // edge-triggered by `!self.died`), so we read fresh RAM.
            //
            // Pit fall: Mario's screen-Y > 200 means he's well below
            // the normal jump arc — he was airborne and falling. The
            // floor of an SMB screen is ~Y=224; by the time the death
            // animation starts he's cleared visible level geometry.
            // Combined with !on_ground we know it wasn't an enemy
            // touching him on solid floor.
            if self.pit_fall_extra != 0.0 {
                let mario_y = ram[0x00CE] as u32;
                let on_ground = ram[0x001D] == 0;
                if mario_y > 200 && !on_ground {
                    acc.add("pit_fall", self.pit_fall_extra);
                }
            }
            // Enemy contact: scan the 5 enemy slots; if any active
            // enemy is within 1 tile (16 px) of Mario in both X and
            // Y, attribute the death to enemy contact. Computing
            // world-X for both Mario and enemy via the page+low
            // pair to handle screen wraps.
            if self.enemy_death_extra != 0.0 {
                let mario_x_world: i32 =
                    ((ram[0x006D] as i32) << 8) | (ram[0x0086] as i32);
                let mario_y_screen: i32 = ram[0x00CE] as i32;
                let mut enemy_nearby = false;
                for slot in 0..5 {
                    if ram[0x000F + slot] == 0 {
                        continue; // slot inactive
                    }
                    let ex_world: i32 = ((ram[0x006E + slot] as i32) << 8)
                        | (ram[0x0087 + slot] as i32);
                    let ey_screen: i32 = ram[0x00CF + slot] as i32;
                    let dx = (ex_world - mario_x_world).abs();
                    let dy = (ey_screen - mario_y_screen).abs();
                    if dx <= 16 && dy <= 16 {
                        enemy_nearby = true;
                        break;
                    }
                }
                if enemy_nearby {
                    acc.add("enemy_death", self.enemy_death_extra);
                }
            }
            self.died = true;
            done = true;
        }
        self.prev_lives = lives;

        let float_state = ram[Self::RAM_FLOAT_STATE];
        if !self.completed && float_state == 3 {
            acc.add("completion", self.completion_bonus);
            self.completed = true;
            self.cleared_any = true; // durable clear latch — survives the per-level re-arm + a later death
            // DON'T fire done — let the SMB cutscene play through and
            // the next level load naturally. Episode continues across
            // levels; level-change detection above re-arms `completed`
            // so the next level's flagpole touch fires its own bonus.
            // Episode only ends on actual Mario death (player_state
            // DYING/DEAD or lives drop, handled above).
        }

        acc.add("time_penalty", self.time_penalty);

        let level_id = Self::level_label(world, level);
        RewardOutput {
            reward: acc.total,
            done,
            level_id,
            breakdown_delta: acc.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        // Success for curriculum/BC = cleared AT LEAST ONE level this episode.
        // `cleared_any` is a durable latch set on every flagpole touch AND every
        // castle clear; unlike `completed` it is never re-armed on a level change
        // and, unlike the old predicate, it is NOT gated on `!died`. The normal
        // way a long SMB episode ends is a death in a LATER level, so the old
        // `(completed || won) && !died` scored every real clear-then-die as a
        // failure — `completed` was already re-armed to false by the level change
        // and the trailing death negated the result, so the curriculum could
        // never advance in tile mode even while agents cleared 1-1 into 1-2/1-3.
        self.cleared_any
    }
}

// ============================================================
// Contra
// ============================================================

#[derive(Clone)]
pub struct ContraReward {
    forward_weight: f64,
    score_weight: f64,
    weapon_upgrade_bonus: f64,
    death_penalty: f64,
    time_penalty: f64,
    screen_progress_bonus: f64,
    completion_bonus: f64,
    // Stage-1-end screen number that counts as a clear. 255 = disabled
    // (must be measured from a telemetry run before it can fire).
    clear_screen: u8,
    prev_x: u8,
    prev_screen: u8,
    prev_score: u64,
    prev_weapon: u8,
    prev_lives: u8,
    max_screen: u8,
    // 2026-12-17 audit (C7): high-water mark on the composite
    // screen*256+x position, gating `forward` against oscillation
    // re-earning. Initialized on the first step alongside max_screen.
    max_pos: i32,
    // 2026-12-17 audit (C7): weapon-upgrade rate gate, armed at u32::MAX
    // (same pattern as ZeldaReward's steps_since_item_cycle).
    steps_since_weapon_upgrade: u32,
    completed: bool,
    died: bool,
    first_step: bool,
}

impl ContraReward {
    // Fine-scroll position within the current screen — pairs with
    // RAM_SCREEN exactly as this formula's `screen*256 + x` assumes:
    // verified live, $0065 wraps 255->0 on every $0064 increment. WAS
    // 0x0031 (confirmed live: constant 0 across 2000 frames of varied
    // real play — the same dead byte configs/contra.yaml's solve.progress
    // and its player_x entry were already independently corrected away
    // from; this struct's own copy was never updated). Before this fix,
    // `forward` reduced to `screen_delta*256` — every within-screen
    // pixel of movement (the vast majority of real gameplay) scored zero
    // forward reward; only full-screen-boundary crossings counted.
    const RAM_PLAYER_X: usize = 0x0065;
    const RAM_SCREEN: usize = 0x0064;
    // NOT the same "corrected" byte configs/contra.yaml's RAM table
    // uses (0x0090) — that byte was independently verified THIS SESSION
    // to free-run a 0->1->2 animation cycle even after lives hits 0,
    // making it unusable for death detection. Left at the historical
    // (also-nonfunctional but harmless) 0x002C: death is already caught
    // correctly below via the `lives < self.prev_lives` OR-clause alone.
    const RAM_PLAYER_STATE: usize = 0x002C;
    const RAM_LIVES: usize = 0x0032;
    const RAM_WEAPON: usize = 0x00AA;
    const SCORE_START: usize = 0x07E2;
    const SCORE_END: usize = 0x07E8;
    const DEAD_STATES: [u8; 2] = [0x01, 0x02];
    // 2026-12-17 audit (C7): minimum agent-step interval between
    // weapon_upgrade payments. 30 matches the house rate-gate cadence
    // (ITEM_CYCLE_MIN_INTERVAL_STEPS); weapon pickups are rarer than
    // item selections, so legitimate upgrades comfortably clear it.
    const WEAPON_UPGRADE_MIN_INTERVAL_STEPS: u32 = 30;

    pub fn new(
        forward_weight: f64,
        score_weight: f64,
        weapon_upgrade_bonus: f64,
        death_penalty: f64,
        time_penalty: f64,
        screen_progress_bonus: f64,
        completion_bonus: f64,
        clear_screen: u8,
    ) -> Self {
        Self {
            forward_weight,
            score_weight,
            weapon_upgrade_bonus,
            death_penalty,
            time_penalty,
            screen_progress_bonus,
            completion_bonus,
            clear_screen,
            prev_x: 0,
            prev_screen: 0,
            prev_score: 0,
            prev_weapon: 0,
            prev_lives: 0,
            max_screen: 0,
            max_pos: 0,
            steps_since_weapon_upgrade: u32::MAX,
            completed: false,
            died: false,
            first_step: true,
        }
    }
    pub fn reset(&mut self) {
        self.prev_x = 0;
        self.prev_screen = 0;
        self.prev_score = 0;
        self.prev_weapon = 0;
        self.prev_lives = 0;
        self.max_screen = 0;
        self.max_pos = 0;
        self.steps_since_weapon_upgrade = u32::MAX;
        self.completed = false;
        self.died = false;
        self.first_step = true;
    }
    fn read_score(ram: &[u8]) -> u64 {
        let mut s: u64 = 0;
        for d in &ram[Self::SCORE_START..Self::SCORE_END] {
            s = s * 10 + *d as u64;
        }
        s
    }
    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let x = ram[Self::RAM_PLAYER_X];
        let screen = ram[Self::RAM_SCREEN];
        let score = Self::read_score(ram);
        let weapon = ram[Self::RAM_WEAPON];
        let lives = ram[Self::RAM_LIVES];
        let state = ram[Self::RAM_PLAYER_STATE];

        if self.first_step {
            self.prev_x = x;
            self.prev_screen = screen;
            self.prev_score = score;
            self.prev_weapon = weapon;
            self.prev_lives = lives;
            self.max_screen = screen;
            self.max_pos = (screen as i32) * 256 + x as i32;
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        // 2026-12-17 audit (C7): `forward` was a bare per-step delta
        // (.max(0)) with no high-water gate, so right/left oscillation
        // re-earned forward_weight (2.0) on EVERY rightward re-crossing,
        // indefinitely. The screen_progress_bonus below was already
        // high-water gated; forward now gates on the same idea over the
        // composite screen*256+x position. Monotone within an episode
        // (a death ends the episode, so no cross-respawn hazard), and
        // the per-step delta is still what's paid -- only the re-crossing
        // of already-paid ground no longer pays.
        let pos = (screen as i32) * 256 + x as i32;
        let forward = (pos - self.max_pos).max(0) as f64;
        acc.add("forward", self.forward_weight * forward);
        if pos > self.max_pos {
            self.max_pos = pos;
        }
        self.prev_x = x;
        self.prev_screen = screen;

        // Milestone bonus on each new max screen reached. Gated to the
        // high-water mark so it rewards genuine progress, not pacing
        // back and forth across a screen boundary. Also surfaces as
        // `reward_screen_progress` in metrics for progress telemetry.
        if screen > self.max_screen {
            acc.add(
                "screen_progress",
                self.screen_progress_bonus * (screen - self.max_screen) as f64,
            );
            self.max_screen = screen;
        }

        // Terminal win signal. `clear_screen == 255` (default) means
        // "disabled" — the real stage-1-end screen must be measured from
        // a telemetry run before this can fire. Drives `episode_success`
        // and the trainer's `completion`-keyed clears counter.
        if !self.completed && self.clear_screen != 255 && screen >= self.clear_screen {
            acc.add("completion", self.completion_bonus);
            self.completed = true;
        }

        let score_delta = (score as i64 - self.prev_score as i64).max(0) as f64;
        acc.add("score", self.score_weight * score_delta);
        self.prev_score = score;

        // 2026-12-17 audit (C7): weapon_upgrade fired on ANY change to a
        // nonzero weapon, so repeated pickup/swap cycles each paid 5.0.
        // Rate-gated now (same machinery as Zelda's item_cycle /
        // heart_recovery gates): minimum interval between payments,
        // under-payment direction -- a legitimate second upgrade more than
        // a window later still pays, rapid swap cycling does not.
        self.steps_since_weapon_upgrade = self
            .steps_since_weapon_upgrade
            .saturating_add(1);
        if weapon != self.prev_weapon
            && weapon != 0
            && self.steps_since_weapon_upgrade >= Self::WEAPON_UPGRADE_MIN_INTERVAL_STEPS
        {
            acc.add("weapon_upgrade", self.weapon_upgrade_bonus);
            self.steps_since_weapon_upgrade = 0;
        }
        self.prev_weapon = weapon;

        if !self.died && (Self::DEAD_STATES.contains(&state) || lives < self.prev_lives) {
            acc.add("death", self.death_penalty);
            self.died = true;
            done = true;
        }
        self.prev_lives = lives;

        acc.add("time_penalty", self.time_penalty);

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("screen_{:02x}", screen),
            breakdown_delta: acc.breakdown,
        }
    }
    pub fn episode_success(&self) -> bool {
        // Reaching the measured stage-end screen (`completed`) is a durable clear
        // latch that is never re-armed. It does NOT fire `done`, so the run can
        // continue past the clear and end on a later death — the old
        // `completed && !died` therefore mis-scored a genuine clear-then-die as a
        // failure (the same died-negation-after-durable-clear shape as the Mario
        // tile-mode curriculum bug). A real stage clear stays a success
        // regardless of any subsequent death.
        self.completed
    }
}

// ============================================================
// Mega Man
// ============================================================

#[derive(Clone)]
pub struct MegaManReward {
    forward_weight: f64,
    health_delta_weight: f64,
    boss_damage_weight: f64,
    boss_killed_bonus: f64,
    death_penalty: f64,
    time_penalty: f64,
    prev_x_page: u8,
    prev_health: u8,
    prev_boss: u8,
    prev_lives: u8,
    boss_killed: bool,
    died: bool,
    first_step: bool,
}

impl MegaManReward {
    // PURITY: UNWITNESSED-EXTERNAL (2026-08-27) [group: megaman_block]
    // — whole address block.
    // ASSERTS: nothing, in writing. Until this pass these four constants
    //   carried NO comment at all — the only provenance anywhere in the
    //   engine was an aside inside `episode_success()` asserting they "are
    //   the Mega Man 2 map, which is CORRECT". That made this the one
    //   reward struct in the file whose address block was entirely
    //   unannotated, so nothing named it and nothing could check it.
    // NO WITNESS: **no Mega Man clear, and no Mega Man boss room, has ever
    //   been reached here.** There is no in-repo measurement of any of
    //   these four bytes across the events their names claim. An
    //   identity taken from a ROM map is external whether or not the map
    //   is right; "which is CORRECT" is an assertion, not a receipt.
    // MEASURED NULL, and it covers the WHOLE block rather than just the
    //   boss byte: driven with uniform-random actions from
    //   `roms/Mega Man 2 (USA)_start.state.bin`, $06C1, $06C0 and $00A8
    //   each held a SINGLE value across 15,000 steps (0, 28 and 3
    //   respectively). Not one of the three has been observed moving here,
    //   so none of their identities rests on an in-repo observation.
    //   Receipt: `docs/receipts/purity/rust_unwitnessed_probe_2026-08-27.json`.
    // EARNS IT: drive this ROM here and log each byte across the event it
    //   names — damage taken, a screen-page change, a life lost, a boss
    //   meter draining. Forward/health/death shaping is unchanged.

    /// Covered by the block tag above [group: megaman_block].
    /// Feeds the forward-progress term only.
    const RAM_PLAYER_X_PAGE: usize = 0x0460;
    /// Covered by the block tag above [group: megaman_block].
    /// Feeds health shaping AND the death
    /// branch (`health == 0` ends the episode), so a wrong identity here
    /// truncates episodes rather than being a silent no-op.
    const RAM_PLAYER_HEALTH: usize = 0x06C0;
    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
    /// ASSERTS: boss health — a meter that drains as a boss is damaged and
    ///   reaches 0 at the kill.
    /// NO WITNESS: **Mega Man has never reached a boss room here.** The
    ///   byte has never been observed doing anything. `configs/megaman.yaml`
    ///   quarantined its copy as `q_boss_health` on 2026-08-27 and named
    ///   THIS LINE as the one the config quarantine could not reach; this
    ///   tag closes that gap.
    /// EARNS IT: reach a boss room here and log the meter across the fight.
    /// STILL LIVE: `episode_success()` is hard-false, so no WIN rests on
    ///   this — but `boss_damage` 5.0 and `boss_killed` 75.0 are live
    ///   weights in `configs/megaman.yaml`, so it is an ACTIVE SHAPING term
    ///   on an unwitnessed identity. Gating it off is a behaviour change
    ///   and is deliberately NOT done here; it is named as a separate step.
    const RAM_BOSS_HEALTH: usize = 0x06C1;
    /// Covered by the block tag above [group: megaman_block].
    /// Feeds the death branch via `lives < prev_lives`.
    const RAM_LIVES: usize = 0x00A8;
    pub fn new(
        forward_weight: f64,
        health_delta_weight: f64,
        boss_damage_weight: f64,
        boss_killed_bonus: f64,
        death_penalty: f64,
        time_penalty: f64,
    ) -> Self {
        Self {
            forward_weight,
            health_delta_weight,
            boss_damage_weight,
            boss_killed_bonus,
            death_penalty,
            time_penalty,
            prev_x_page: 0,
            prev_health: 28,
            prev_boss: 0,
            prev_lives: 0,
            boss_killed: false,
            died: false,
            first_step: true,
        }
    }
    pub fn reset(&mut self) {
        self.prev_x_page = 0;
        self.prev_health = 28;
        self.prev_boss = 0;
        self.prev_lives = 0;
        self.boss_killed = false;
        self.died = false;
        self.first_step = true;
    }
    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let x_page = ram[Self::RAM_PLAYER_X_PAGE];
        let health = ram[Self::RAM_PLAYER_HEALTH];
        let boss = ram[Self::RAM_BOSS_HEALTH];
        let lives = ram[Self::RAM_LIVES];
        if self.first_step {
            self.prev_x_page = x_page;
            self.prev_health = health;
            self.prev_boss = boss;
            self.prev_lives = lives;
            self.first_step = false;
        }
        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        acc.add(
            "forward",
            self.forward_weight
                * (x_page as i32 - self.prev_x_page as i32).max(0) as f64,
        );
        self.prev_x_page = x_page;

        if health < self.prev_health {
            acc.add(
                "health_delta",
                self.health_delta_weight * (self.prev_health - health) as f64,
            );
        }
        self.prev_health = health;

        if boss < self.prev_boss && self.prev_boss > 0 {
            acc.add(
                "boss_damage",
                self.boss_damage_weight * (self.prev_boss - boss) as f64,
            );
        }
        if boss == 0 && self.prev_boss > 0 {
            acc.add("boss_killed", self.boss_killed_bonus);
            self.boss_killed = true;
        }
        self.prev_boss = boss;

        if !self.died && (health == 0 || lives < self.prev_lives) {
            acc.add("death", self.death_penalty);
            self.died = true;
            done = true;
        }
        self.prev_lives = lives;

        acc.add("time_penalty", self.time_penalty);

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("page_{:02x}", x_page),
            breakdown_delta: acc.breakdown,
        }
    }
    pub fn episode_success(&self) -> bool {
        // NOT the game win. `boss_killed` latches on ANY single boss-HP meter
        // ($06C1) hitting 0 — one Robot Master, or even a stage mini-boss that
        // shares the meter — so it fired on the first kill, wildly overstating
        // "beat Mega Man" (which needs all 6 Masters + Wily). Return false
        // until a verified all-Masters ($009A mask) + Wily predicate exists;
        // `boss_killed` remains a shaping signal. The addresses ($06C0 health,
        // $06C1 boss, $00A8 lives) are the Mega Man 2 map — believed right for
        // the ROM the pipeline actually loads (DEFAULT_ROMS maps `megaman` ->
        // Mega Man 2 (USA).nes), but UNWITNESSED-EXTERNAL: see the tag on the
        // address block. "which is CORRECT" is retracted; no boss room has
        // been reached here to check any of it. (An empirical pass on Mega
        // Man 1 found these dead — MM1 uses $006A/$00A6/$06C1 — which is
        // evidence the block is ROM-specific, not evidence it is right for
        // MM2; supporting MM1 would need a ROM-hash-gated address map, not
        // overwriting these.) There is no
        // reliable all-Robot-Masters flag reachable in RAM, so keeping this
        // false is correct — a false "win" poisons curriculum/eval; a missing
        // one only forgoes a bonus.
        false
    }
}

// ============================================================
// Castlevania
// ============================================================

#[derive(Clone)]
pub struct CastlevaniaReward {
    forward_weight: f64,
    health_delta_weight: f64,
    heart_weight: f64,
    boss_damage_weight: f64,
    boss_killed_bonus: f64,
    stage_cleared_bonus: f64,
    death_penalty: f64,
    time_penalty: f64,
    prev_x_screen: u8,
    prev_x: u8,
    /// Furthest combined position (screen * 256 + x) reached this
    /// stage. Same backtrack-penalty fix as MarioReward — without
    /// this, retreating to time a jump produces a negative forward
    /// reward and the agent learns "always press right out of fear
    /// of losing reward." Reset on stage transition + episode start.
    max_progress_visited: i32,
    prev_health: u8,
    prev_hearts: u8,
    prev_boss: u8,
    prev_stage: u8,
    prev_lives: u8,
    died: bool,
    first_step: bool,
    /// Latched true only on the real game-completion event — killing the
    /// final-block (Dracula) boss. episode_success reads this, so a
    /// mid-game block clear no longer counts as "beat Castlevania".
    completed: bool,
}

impl CastlevaniaReward {
    /// MEASURED-HERE. Simon's life bar. `configs/castlevania.yaml` flagged
    /// $0044 vs $0045 as CONTESTED, because the RAM_HEARTS comment below
    /// used to assert that "$0045 is actually Simon's real HP" three lines
    /// under a constant declaring $0044 to be the health address. The
    /// contradiction is settled by measurement, not by preference: driven
    /// with uniform-random actions from the shipped start state, $0044 takes
    /// 65 distinct values spanning 0..64 — a smooth draining bar — while
    /// $0045 takes 9 over the same window. **The constant is right and the
    /// old comment was wrong.** The comment was fixed; the address was not
    /// touched. Receipt:
    /// `docs/receipts/purity/rust_unwitnessed_probe_2026-08-27.json`.
    const RAM_PLAYER_HEALTH: usize = 0x0044;

    /// WITNESSED. The stage/level key, and the one Castlevania address on
    /// this repo's witness ledger: the power-on chain $0028 0->1->2->3 is
    /// replay-verified across five run trees, and it is `solve.level_key`
    /// for this profile. Earned; do not move it. (Note the scope: the STAGE
    /// CHAIN is witnessed, the WIN is not — see DRACULA_STAGE.)
    const RAM_STAGE: usize = 0x0028;
    const RAM_LIVES: usize = 0x002A;

    /// MEASURED-HERE. Sub-weapon ammo (hearts). Was 0x0045, which made the
    /// "heart" bonus fire on HP changes rather than heart pickups.
    /// `configs/castlevania.yaml` objected that the replacement $0071 "has
    /// no receipt anywhere under docs/ or runs/". **It has one now**, from
    /// this pass: driven with uniform-random actions from the shipped start
    /// state, $0071 starts at 5 and takes 11 distinct values across 0..10 —
    /// a small-range counter that both rises and falls, which is what
    /// sub-weapon ammo does (picked up, then thrown). Note what this
    /// receipt does NOT say: a preliminary reading of it as "rising only"
    /// is contradicted by the measurement (min 0) and is not asserted here.
    /// What it does settle is the config's objection — the byte is no
    /// longer unreceipted, and its 0..10 range is incompatible with the
    /// 0..64 health bar it was confused with. The increase-only heart term
    /// reads it correctly either way. The constant stays. Receipt:
    /// `docs/receipts/purity/rust_unwitnessed_probe_2026-08-27.json`.
    const RAM_HEARTS: usize = 0x0071;

    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
    /// ASSERTS: $01A9 is the boss-health slot. The comment it replaces said
    ///   so in its own words — "(Data Crystal + tasvideos; reads 64 idle).
    ///   Researched, not yet Dracula-fight-verified" — an admission of
    ///   external provenance sitting in live code.
    /// NO WITNESS: **no Castlevania boss fight has ever been witnessed
    ///   here**, and no boss defeat has ever been witnessed on ANY game in
    ///   this repo. Half the old claim IS ours now: MEASURED, $01A9 held 64
    ///   across 20,000 random-action steps from the shipped start state (1
    ///   distinct value), so "reads 64 idle" is reproducible here. The other
    ///   half — that 64 is a HEALTH POOL rather than any other constant —
    ///   remains external, because nothing here has ever made it move. The
    ///   predecessor it replaced ($04A0) is separately graded `churn 0.0/1k`
    ///   in `docs/receipts/ram_verify/castlevania.json` and quarantined as
    ///   `q_boss_health` in `configs/castlevania.yaml`.
    /// EARNS IT: reach a boss fight here and log $01A9 across it.
    /// STILL LIVE: `boss_damage` 3.0 and `boss_killed` 50.0 are live
    ///   weights, so a wrong identity is an ACTIVE SHAPING term, not just a
    ///   dormant win predicate. Gating it off is a behaviour change and is
    ///   deliberately NOT done here. Receipt:
    ///   `docs/receipts/purity/rust_unwitnessed_probe_2026-08-27.json`.
    const RAM_BOSS_HEALTH: usize = 0x01A9;
    const RAM_X_SCREEN: usize = 0x003F;
    const RAM_X: usize = 0x0040;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        forward_weight: f64,
        health_delta_weight: f64,
        heart_weight: f64,
        boss_damage_weight: f64,
        boss_killed_bonus: f64,
        stage_cleared_bonus: f64,
        death_penalty: f64,
        time_penalty: f64,
    ) -> Self {
        Self {
            forward_weight,
            health_delta_weight,
            heart_weight,
            boss_damage_weight,
            boss_killed_bonus,
            stage_cleared_bonus,
            death_penalty,
            time_penalty,
            prev_x_screen: 0,
            prev_x: 0,
            max_progress_visited: 0,
            prev_health: 16,
            prev_hearts: 0,
            prev_boss: 0,
            prev_stage: 0,
            prev_lives: 0,
            died: false,
            first_step: true,
            completed: false,
        }
    }
    pub fn reset(&mut self) {
        self.prev_x_screen = 0;
        self.prev_x = 0;
        self.max_progress_visited = 0;
        self.prev_health = 16;
        self.prev_hearts = 0;
        self.prev_boss = 0;
        self.prev_stage = 0;
        self.prev_lives = 0;
        self.died = false;
        self.first_step = true;
        self.completed = false;
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let x_screen = ram[Self::RAM_X_SCREEN];
        let x = ram[Self::RAM_X];
        let health = ram[Self::RAM_PLAYER_HEALTH];
        let hearts = ram[Self::RAM_HEARTS];
        let boss = ram[Self::RAM_BOSS_HEALTH];
        let stage = ram[Self::RAM_STAGE];
        let lives = ram[Self::RAM_LIVES];

        let progress = x_screen as i32 * 256 + x as i32;
        if self.first_step {
            self.prev_x_screen = x_screen;
            self.prev_x = x;
            self.max_progress_visited = progress;
            self.prev_health = health;
            self.prev_hearts = hearts;
            self.prev_boss = boss;
            self.prev_stage = stage;
            self.prev_lives = lives;
            self.first_step = false;
        }
        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        if stage != self.prev_stage {
            self.prev_x_screen = x_screen;
            self.prev_x = x;
            self.max_progress_visited = progress;
        }
        // Reward only NEW forward progress beyond the furthest point
        // reached this stage. Backtracking yields 0 (not negative), so
        // the agent can retreat to time a jump or cycle a sub-weapon
        // without paying for it.
        let new_progress = (progress - self.max_progress_visited).max(0);
        acc.add("forward", self.forward_weight * new_progress as f64);
        if progress > self.max_progress_visited {
            self.max_progress_visited = progress;
        }
        self.prev_x_screen = x_screen;
        self.prev_x = x;

        if health < self.prev_health {
            acc.add(
                "health_delta",
                self.health_delta_weight * (self.prev_health - health) as f64,
            );
        }
        self.prev_health = health;

        if hearts > self.prev_hearts {
            acc.add(
                "heart",
                self.heart_weight * (hearts - self.prev_hearts) as f64,
            );
        }
        self.prev_hearts = hearts;

        if boss < self.prev_boss && self.prev_boss > 0 {
            acc.add(
                "boss_damage",
                self.boss_damage_weight * (self.prev_boss - boss) as f64,
            );
        }
        if boss == 0 && self.prev_boss > 0 {
            acc.add("boss_killed", self.boss_killed_bonus);
            // Killing the boss on the final stage is TAKEN to be the
            // game-completion event; a boss-kill on any earlier stage is only
            // progress.
            //
            // PURITY: UNWITNESSED-EXTERNAL (2026-08-27) — DRACULA_STAGE.
            // ASSERTS: the final stage's $0028 value is 0x12.
            // NO WITNESS: no Dracula fight, and no Castlevania game
            //   completion, has ever been witnessed here — the witnessed
            //   chain stops at $0028 == 3. **This is the sharpest purity
            //   breach in the file**, and it is a different kind from the
            //   rest: the comment it replaces did not merely cite an
            //   external RAM map, it resolved the question by reading the
            //   ROM's disassembled code and quoted an instruction as proof
            //   — "proven by the game's own code: LoadStage indexes a
            //   22-entry StageDataTable and the ending is a special-case
            //   `cmp #$12`". That is exactly the Tier-3 line: a question
            //   answered by knowing the game rather than by measuring it.
            //   The proof is withdrawn. The VALUE is left in place, because
            //   removing it changes behaviour and because its predecessor
            //   (`>= 17`, from a wrong "0-indexed block 18" inference) was
            //   worse; but 0x12 is now recorded as believed, not proven.
            // EARNS IT: reach the final stage here and log $0028 at the
            //   completion. `RAM_STAGE` itself is witnessed and earned —
            //   what is unwitnessed is this one VALUE of it.
            // Gates `completed`, i.e. Castlevania's `episode_success()`;
            // declared `WinWitness::Unwitnessed` in `WIN_WITNESS_LEDGER`.
            const DRACULA_STAGE: u8 = 0x12;
            if stage == DRACULA_STAGE {
                self.completed = true;
                done = true;
            }
        }
        self.prev_boss = boss;

        if stage > self.prev_stage {
            acc.add("stage_cleared", self.stage_cleared_bonus);
        }
        self.prev_stage = stage;

        if !self.died && (health == 0 || lives < self.prev_lives) {
            acc.add("death", self.death_penalty);
            self.died = true;
            done = true;
        }
        self.prev_lives = lives;

        acc.add("time_penalty", self.time_penalty);

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("stage_{:02x}", stage),
            breakdown_delta: acc.breakdown,
        }
    }
    pub fn episode_success(&self) -> bool {
        // Beating Castlevania = defeating Dracula (final-block boss),
        // latched in compute() — not merely clearing a block or spawning
        // past block 0 under a warm-start.
        //
        // UNCONFIRMED when true: `completed` needs BOTH unwitnessed halves
        // — $01A9 behaving as a boss meter and $0028 == 0x12 being the
        // final stage. Castlevania's STAGE CHAIN is witnessed; its WIN is
        // not, and no boss defeat has ever been witnessed here on any game.
        // Declared `WinWitness::Unwitnessed` in `WIN_WITNESS_LEDGER`.
        self.completed && !self.died
    }
}

// ============================================================
// Metroid
// ============================================================

#[derive(Clone)]
pub struct MetroidReward {
    exploration_bonus: f64,
    missile_weight: f64,
    energy_tank_bonus: f64, // was _energy_tank_bonus — now the filled-tank milestone
    _new_item_bonus: f64,   // item flags live in WRAM (unreachable) — see note below
    mb_hit_weight: f64,     // was _boss_damage_weight — per Mother-Brain hit
    win_bonus: f64,         // was _boss_killed_bonus — terminal (MB dead + escaped)
    health_delta_weight: f64,
    death_penalty: f64,
    time_penalty: f64,
    visited: HashSet<(u8, u8)>,
    prev_missiles: u8,
    prev_health_total: u32,
    prev_tanks: u8,
    prev_mb_hits: u8,
    mb_defeated: bool,
    won: bool,
    died: bool,
    first_step: bool,
}

impl MetroidReward {
    const RAM_HEALTH: usize = 0x0106;
    const RAM_HEALTH_TENS: usize = 0x0107;
    const RAM_MISSILES: usize = 0x0109;
    const RAM_ROOM: usize = 0x0050;
    const RAM_AREA: usize = 0x0074;
    // Win chain, using only get_ram-accessible bytes (item/equipment flags
    // live in cartridge WRAM $6000-$7FFF, which the 2 KB RAM snapshot cannot
    // reach — the old predicate read $006A, an unrelated zero-page byte that
    // is always noise). The addresses are verified REACHABLE on this
    // emulator; nothing more than that was verified.
    //
    // PURITY: UNWITNESSED-EXTERNAL (2026-08-27) [group: metroid_win_chain]
    // — all four bytes and the
    //   32-hit threshold.
    // ASSERTS: $0098 is Mother Brain's state machine (values 3..7 = the
    //   death chain, 8 = fight-init); $0099 is her hit counter and she dies
    //   at 32; $007A is the "write ending message" flag and $007B the
    //   credits-rolling flag, either of which reading 1 IS the terminal win.
    // NO WITNESS: **Mother Brain has never been reached here**, and no boss
    //   defeat has ever been witnessed on any game in this repo. The block
    //   already self-declared "the fight/ending VALUES are from the
    //   disassembly + Data Crystal, NOT yet fight-verified" — that
    //   admission is the right FORM, and it is kept, but the constants it
    //   describes are live and had no tag naming them as unearned.
    // MEASURED NULL: $0098, $0099, $007A and $007B each held 0 across
    //   15,000 random-action steps from `roms/Metroid (USA)_start.state.bin`
    //   — a measurement of absence, correctly reported, which is not itself
    //   a breach. What is imported is the meaning attached to values none
    //   of them has ever taken. The number 32 is the plainest case: a
    //   boss-death threshold for a fight never reached.
    // EARNS IT: reach Mother Brain here and log the four bytes across the
    //   fight and the escape.
    // This is Metroid's ENTIRE `episode_success()` chain; behaviour is
    //   unchanged and it is declared `WinWitness::Unwitnessed` in
    //   `WIN_WITNESS_LEDGER`. Receipt for the null:
    //   `docs/receipts/purity/rust_unwitnessed_probe_2026-08-27.json`.
    const RAM_MB_STATE: usize = 0x0098; // Mother Brain state machine
    const RAM_MB_HITS: usize = 0x0099; // [group: metroid_win_chain] hit counter
    const RAM_ENDING_MSG: usize = 0x007A; // [group: metroid_win_chain] ending flag
    const RAM_CREDITS: usize = 0x007B; // [group: metroid_win_chain] credits flag
    const MB_DEATH_HITS: u8 = 32; // [group: metroid_win_chain] the asserted kill count

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        exploration_bonus: f64,
        missile_weight: f64,
        energy_tank_bonus: f64,
        new_item_bonus: f64,
        boss_damage_weight: f64,
        boss_killed_bonus: f64,
        health_delta_weight: f64,
        death_penalty: f64,
        time_penalty: f64,
    ) -> Self {
        Self {
            exploration_bonus,
            missile_weight,
            energy_tank_bonus,
            _new_item_bonus: new_item_bonus,
            mb_hit_weight: boss_damage_weight,
            win_bonus: boss_killed_bonus,
            health_delta_weight,
            death_penalty,
            time_penalty,
            visited: HashSet::new(),
            prev_missiles: 0,
            prev_health_total: 0,
            prev_tanks: 0,
            prev_mb_hits: 0,
            mb_defeated: false,
            won: false,
            died: false,
            first_step: true,
        }
    }
    pub fn reset(&mut self) {
        self.visited.clear();
        self.prev_missiles = 0;
        self.prev_health_total = 0;
        self.prev_tanks = 0;
        self.prev_mb_hits = 0;
        self.mb_defeated = false;
        self.won = false;
        self.died = false;
        self.first_step = true;
    }

    /// Filled energy-tank count = high nibble of the health hi-byte (BCD
    /// hundreds). Accessible without WRAM; a good progress milestone.
    fn filled_tanks(ram: &[u8]) -> u8 {
        ram[Self::RAM_HEALTH_TENS] >> 4
    }

    fn health_total(ram: &[u8]) -> u32 {
        let lo = ram[Self::RAM_HEALTH] as u32;
        let hi = ram[Self::RAM_HEALTH_TENS] as u32;
        100 * (hi >> 4) + 10 * (hi & 0xF) + (lo & 0xF)
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let area = ram[Self::RAM_AREA];
        let room = ram[Self::RAM_ROOM];
        let missiles = ram[Self::RAM_MISSILES];
        let tanks = Self::filled_tanks(ram);
        let mb_hits = ram[Self::RAM_MB_HITS];
        let health_total = Self::health_total(ram);

        if self.first_step {
            self.prev_missiles = missiles;
            self.prev_health_total = health_total;
            self.prev_tanks = tanks;
            self.prev_mb_hits = mb_hits;
            self.visited.insert((area, room));
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        let cell = (area, room);
        if !self.visited.contains(&cell) {
            self.visited.insert(cell);
            acc.add("exploration", self.exploration_bonus);
        }

        if missiles > self.prev_missiles {
            acc.add(
                "missile",
                self.missile_weight * (missiles - self.prev_missiles) as f64,
            );
        }
        self.prev_missiles = missiles;

        // Filled-energy-tank milestone (accessible proxy for major progress).
        if tanks > self.prev_tanks {
            acc.add("energy_tank", self.energy_tank_bonus * (tanks - self.prev_tanks) as f64);
        }
        self.prev_tanks = tanks;

        // Mother Brain fight: reward each new hit, and latch mb_defeated at 32
        // hits (she dies then) or once the state machine enters the death
        // chain (>=3, but NOT 8 = fight-init). prev_mb_hits guards the reset
        // between rooms where the counter clears.
        if mb_hits > self.prev_mb_hits {
            acc.add("mb_hit", self.mb_hit_weight * (mb_hits - self.prev_mb_hits) as f64);
        }
        self.prev_mb_hits = mb_hits;
        let mb_state = ram[Self::RAM_MB_STATE];
        if !self.mb_defeated
            && (mb_hits >= Self::MB_DEATH_HITS || (mb_state >= 3 && mb_state <= 7))
        {
            self.mb_defeated = true;
        }

        // Terminal WIN: the ending fires (credits rolling / ending message),
        // which only happens after escaping Zebes post-MB-death. Gate on
        // mb_defeated to make it airtight. Ends the episode.
        let ending = ram[Self::RAM_ENDING_MSG] == 1 || ram[Self::RAM_CREDITS] == 1;
        if !self.won && self.mb_defeated && ending {
            acc.add("win", self.win_bonus);
            self.won = true;
            done = true;
        }

        if health_total < self.prev_health_total {
            acc.add(
                "health_delta",
                self.health_delta_weight
                    * (self.prev_health_total - health_total) as f64,
            );
        }

        if health_total == 0 && self.prev_health_total > 0 {
            acc.add("death", self.death_penalty);
            self.died = true;
            done = true;
        }
        self.prev_health_total = health_total;

        acc.add("time_penalty", self.time_penalty);

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("area_{:02x}_room_{:02x}", area, room),
            breakdown_delta: acc.breakdown,
        }
    }
    pub fn episode_success(&self) -> bool {
        // WIN = Mother Brain defeated AND escaped (ending fired), latched in
        // `won`. The old predicate (item_flags.count_ones() >= 8) read $006A —
        // an unrelated zero-page byte (the real item flags are in unreachable
        // WRAM), so it fired on noise. This is the accessible chain; the
        // fight/ending values are researched but not yet fight-verified.
        //
        // UNCONFIRMED when true: every byte in the chain is
        // UNWITNESSED-EXTERNAL and each is a measured null here. Declared
        // `WinWitness::Unwitnessed` in `WIN_WITNESS_LEDGER`.
        self.won && !self.died
    }
}

// ============================================================
// Factory — reads a game_profile-like weights dict.
// ============================================================

/// Convenience: weight lookup with default fallback.
// ============================================================
// Tetris (NES, Nintendo) — puzzle, axis-free
// ============================================================

#[derive(Clone)]
pub struct TetrisReward {
    line_clear_bonus: f64,
    score_weight: f64,
    top_out_penalty: f64,
    height_penalty: f64,
    hole_penalty: f64,
    survival_weight: f64,
    time_penalty: f64,
    line_goal: u32,
    board_shaping: f64,
    prev_lines: u32,
    prev_score: u64,
    start_level: u8,
    prev_level: u8,
    max_lines: u32,
    prev_agg_height: i32,
    prev_holes: i32,
    goal_reached: bool,
    topped_out: bool,
    first_step: bool,
}

impl TetrisReward {
    const RAM_SCORE: [usize; 3] = [0x0053, 0x0054, 0x0055];
    const RAM_LINES: [usize; 2] = [0x0050, 0x0051];
    const RAM_LEVEL: usize = 0x0044;
    const RAM_GAME_OVER: usize = 0x0058;
    const RAM_BOARD: usize = 0x0400;
    const BOARD_ROWS: usize = 20;
    const BOARD_COLS: usize = 10;
    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
    /// ASSERTS: 0xEF is the empty-cell sentinel on the $0400 playfield.
    /// NO WITNESS: "widely cited as 0xEF" is an external-provenance tell
    ///   with no source named and no in-repo reading of the playfield
    ///   behind it — the comment already carried its own "VERIFY against a
    ///   live RAM dump" TODO, which is an admission that nobody here has.
    ///   Tetris IS on this repo's witness ledger, but for the LINE/LEVEL
    ///   bytes (pre-registered byte_change, rendered LINES-000/SUCCESS);
    ///   the board sentinel is not part of that receipt.
    /// EARNS IT: dump $0400..$0400+200 from a live board here and read the
    ///   value the empty cells actually hold.
    /// Lowest priority in this file's semantic set, and correctly gated:
    ///   only the OPT-IN board shaping reads it (`board_shaping != 0`,
    ///   default 0.0), so a wrong value cannot touch the core
    ///   line/score/top-out signals or `episode_success()`.
    const EMPTY_CELL: u8 = 0xEF;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        line_clear_bonus: f64,
        score_weight: f64,
        top_out_penalty: f64,
        height_penalty: f64,
        hole_penalty: f64,
        survival_weight: f64,
        time_penalty: f64,
        line_goal: u32,
        board_shaping: f64,
    ) -> Self {
        Self {
            line_clear_bonus,
            score_weight,
            top_out_penalty,
            height_penalty,
            hole_penalty,
            survival_weight,
            time_penalty,
            line_goal,
            board_shaping,
            prev_lines: 0,
            prev_score: 0,
            start_level: 0,
            prev_level: 0,
            max_lines: 0,
            prev_agg_height: 0,
            prev_holes: 0,
            goal_reached: false,
            topped_out: false,
            first_step: true,
        }
    }

    pub fn reset(&mut self) {
        self.prev_lines = 0;
        self.prev_score = 0;
        self.start_level = 0;
        self.prev_level = 0;
        self.max_lines = 0;
        self.prev_agg_height = 0;
        self.prev_holes = 0;
        self.goal_reached = false;
        self.topped_out = false;
        self.first_step = true;
    }

    /// Little-endian packed BCD: addrs[0] is least significant, 2 BCD
    /// digits/byte. NES Tetris score/lines use this — do NOT reuse
    /// MarioReward's big-endian decode.
    fn read_bcd(ram: &[u8], addrs: &[usize]) -> u64 {
        let (mut val, mut mul) = (0u64, 1u64);
        for &a in addrs {
            let b = ram[a];
            val += ((b & 0x0F) as u64 + (b >> 4) as u64 * 10) * mul;
            mul *= 100;
        }
        val
    }

    /// Aggregate column height + buried holes (Dellacherie features).
    fn board_potential(ram: &[u8]) -> (i32, i32) {
        let (mut agg_h, mut holes) = (0i32, 0i32);
        for c in 0..Self::BOARD_COLS {
            let mut top: Option<usize> = None;
            for r in 0..Self::BOARD_ROWS {
                let filled = ram[Self::RAM_BOARD + r * Self::BOARD_COLS + c]
                    != Self::EMPTY_CELL;
                if filled && top.is_none() {
                    top = Some(r);
                }
                if !filled && top.is_some() {
                    holes += 1;
                }
            }
            if let Some(t) = top {
                agg_h += (Self::BOARD_ROWS - t) as i32;
            }
        }
        (agg_h, holes)
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let lines = Self::read_bcd(ram, &Self::RAM_LINES) as u32;
        let score = Self::read_bcd(ram, &Self::RAM_SCORE);
        let level = ram[Self::RAM_LEVEL];
        let game_over = ram[Self::RAM_GAME_OVER];

        if self.first_step {
            self.prev_lines = lines;
            self.prev_score = score;
            self.start_level = level;
            self.prev_level = level;
            self.max_lines = lines;
            if self.board_shaping != 0.0 {
                let (h, holes) = Self::board_potential(ram);
                self.prev_agg_height = h;
                self.prev_holes = holes;
            }
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        // Line clear — the dominant signal.
        let dl = lines.saturating_sub(self.prev_lines);
        if dl > 0 {
            acc.add("lines", self.line_clear_bonus * dl as f64);
            self.max_lines = self.max_lines.max(lines);
        }
        self.prev_lines = lines;

        // Score delta captures the multi-line (Tetris/40-100-300-1200 x
        // level) premium on top of the flat per-line bonus.
        acc.add(
            "score",
            self.score_weight * (score as i64 - self.prev_score as i64).max(0) as f64,
        );
        self.prev_score = score;

        // Board shaping (opt-in via board_shaping != 0): penalize INCREASES
        // only, so a line clear (which lowers the stack) never double-counts.
        if self.board_shaping != 0.0 {
            let (h, holes) = Self::board_potential(ram);
            let dh = (h - self.prev_agg_height).max(0) as f64;
            let dholes = (holes - self.prev_holes).max(0) as f64;
            acc.add("height", self.board_shaping * self.height_penalty * dh);
            acc.add("holes", self.board_shaping * self.hole_penalty * dholes);
            self.prev_agg_height = h;
            self.prev_holes = holes;
        }

        acc.add("survival", self.survival_weight);
        acc.add("time_penalty", self.time_penalty);

        // Success = reached the line goal OR leveled up (no "beat the game").
        if self.max_lines >= self.line_goal || level > self.start_level {
            self.goal_reached = true;
        }
        self.prev_level = level;

        // Top-out ends the episode (one-shot penalty).
        if !self.topped_out && game_over != 0 {
            acc.add("top_out", self.top_out_penalty);
            self.topped_out = true;
            done = true;
        }

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("level_{:02}", level),
            breakdown_delta: acc.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        self.goal_reached
    }
}

// ============================================================
// Bubble Bobble (NES) — single-screen clear-all-enemies arcade
// ============================================================

#[derive(Clone)]
pub struct BubbleBobbleReward {
    round_clear_bonus: f64,
    score_weight: f64,
    enemy_defeat_bonus: f64,
    death_penalty: f64,
    survival_weight: f64,
    time_penalty: f64,
    round_goal: u8,
    /// 0 = DISABLED. The NES Bubble Bobble RAM map documents no enemy-count
    /// byte, so per-enemy shaping is off until a verified address is set
    /// (the core loop keys off round-increment = "all enemies defeated").
    enemy_count_addr: usize,
    prev_round: u8,
    start_round: u8,
    prev_lives: u8,
    prev_score: u64,
    prev_enemy_count: u8,
    rounds_cleared: u32,
    died: bool,
    first_step: bool,
}

impl BubbleBobbleReward {
    const RAM_ROUND: usize = 0x0401;
    const RAM_LIVES: usize = 0x002E;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        round_clear_bonus: f64,
        score_weight: f64,
        enemy_defeat_bonus: f64,
        death_penalty: f64,
        survival_weight: f64,
        time_penalty: f64,
        round_goal: u8,
        enemy_count_addr: usize,
    ) -> Self {
        Self {
            round_clear_bonus,
            score_weight,
            enemy_defeat_bonus,
            death_penalty,
            survival_weight,
            time_penalty,
            round_goal,
            // Clamp to valid 2 KB RAM range: a misconfigured out-of-range
            // address is treated as disabled (0) rather than panicking on
            // `ram[addr]` in compute().
            enemy_count_addr: if enemy_count_addr < 2048 { enemy_count_addr } else { 0 },
            prev_round: 0,
            start_round: 0,
            prev_lives: 0,
            prev_score: 0,
            prev_enemy_count: 0,
            rounds_cleared: 0,
            died: false,
            first_step: true,
        }
    }

    pub fn reset(&mut self) {
        self.prev_round = 0;
        self.start_round = 0;
        self.prev_lives = 0;
        self.prev_score = 0;
        self.prev_enemy_count = 0;
        self.rounds_cleared = 0;
        self.died = false;
        self.first_step = true;
    }

    /// $0445 (millions) .. $044A (tens), digit-per-byte big-endian; returns
    /// the true score / 10 (units are always 0). These are HUD TILE bytes, and
    /// a blank cell reads as a non-digit tile (0x27), NOT 0 — summed raw that
    /// makes a true score of 0 read ~3,999,990, and HUD tile transitions
    /// produce huge farmable deltas (measured +216k in one step). Clamp each
    /// byte to a real digit; treat any non-digit tile as 0. (Address/tile map
    /// unverified — if the real digit tiles are offset this reads 0, which is
    /// safe: no reward rather than garbage. Prefer score_delta small until
    /// verified against a live score.)
    fn read_score(ram: &[u8]) -> u64 {
        let mut s = 0u64;
        for a in 0x0445..=0x044A {
            let d = ram[a] as u64;
            s = s * 10 + if d <= 9 { d } else { 0 };
        }
        s
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let round = ram[Self::RAM_ROUND];
        let lives = ram[Self::RAM_LIVES];
        let score = Self::read_score(ram);

        if self.first_step {
            self.prev_round = round;
            self.start_round = round;
            self.prev_lives = lives;
            self.prev_score = score;
            if self.enemy_count_addr != 0 {
                self.prev_enemy_count = ram[self.enemy_count_addr];
            }
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        // Round clear = all enemies defeated ($0401 increments on screen clear).
        if round > self.prev_round {
            let adv = (round - self.prev_round) as f64;
            acc.add("round_clear", self.round_clear_bonus * adv);
            self.rounds_cleared += (round - self.prev_round) as u32;
        }
        self.prev_round = round;

        // Score delta — per-enemy-defeat + item proxy.
        acc.add(
            "score",
            self.score_weight * (score as i64 - self.prev_score as i64).max(0) as f64,
        );
        self.prev_score = score;

        // Optional enemy-defeat shaping (gated on a verified address).
        if self.enemy_count_addr != 0 {
            let c = ram[self.enemy_count_addr];
            if c < self.prev_enemy_count {
                acc.add(
                    "enemy_defeat",
                    self.enemy_defeat_bonus * (self.prev_enemy_count - c) as f64,
                );
            }
            self.prev_enemy_count = c;
        }

        acc.add("survival", self.survival_weight);
        acc.add("time_penalty", self.time_penalty);

        // First life loss ends the episode (repo single-life convention; no
        // dedicated game-over byte is documented for this ROM).
        if !self.died && lives < self.prev_lives {
            acc.add("death", self.death_penalty);
            self.died = true;
            done = true;
        }
        self.prev_lives = lives;

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("round_{:02}", round),
            breakdown_delta: acc.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        self.rounds_cleared >= self.round_goal as u32
    }
}

// ============================================================
// Punch-Out!! (NES, Nintendo) — boxing, single-bout KO/TKO
// ============================================================
//
// The BOUT-DYNAMICS addresses are VERIFIED-LIVE on the Mike Tyson's Punch-Out!!
// (Japan, USA) (Rev A) dump (md5 c119a5a9…, mapper 9 / MMC2) from the captured
// Glass Joe opening-bell state, driving the emulator with real inputs:
//   $0398 opponent HP  — 0..0x60; drops on every LANDED Mac punch, REFILLS
//                        (increase) when a downed opponent gets back up.
//                        Mirror at $0399 tracks it 1:1.
//   $0392 Little Mac HP — 0..0x60; drops when Mac is hit. Mirror at $0391.
//   $03D1 opponent-down flag — rises 0->1 the frame the OPPONENT is knocked
//                        down (opp-specific: stayed 0 while Mac was down).
//   $03D0 Mac-down flag — rises 0->1 the frame LITTLE MAC is knocked down.
//   $0342 stars — banked star punches (earned by clean counters).
// The OUTCOME addresses ($0001 win latch, $000A losses, $0002 opponent index)
// are NOT covered by that pass and are tagged UNWITNESSED-EXTERNAL on the
// constants below: no Punch-Out bout has ever been won OR lost by TKO here, so
// the blanket "all addresses VERIFIED-LIVE" this header used to open with could
// not have applied to them. It has been scoped to what was actually driven.
// Damage is counted on HP DECREASES only, so a get-up refill (an increase)
// never scores and the between-knockdown bounce can't be farmed. The win and
// loss are keyed off dedicated latches, never off HP==0 (which occurs on
// every ordinary knockdown), so the milestone strictly dominates shaping.

#[derive(Clone)]
pub struct PunchOutReward {
    // Weights
    opp_damage: f64,
    knockdown_bonus: f64,
    star_bonus: f64,
    mac_damage: f64,
    mac_knockdown: f64,
    win_bonus: f64,
    loss_penalty: f64,
    time_penalty: f64,
    // State
    prev_opp_hp: i32,
    prev_mac_hp: i32,
    prev_opp_down: u8,
    prev_mac_down: u8,
    prev_stars: u8,
    start_matchid: u8,
    start_losses: u8,
    won: bool,
    lost: bool,
    first_step: bool,
}

impl PunchOutReward {
    const RAM_OPP_HP: usize = 0x0398; // opponent current health (0..0x60); mirror $0399
    const RAM_MAC_HP: usize = 0x0392; // Little Mac current health (0..0x60); mirror $0391
    const RAM_OPP_DOWN: usize = 0x03D1; // opponent knocked-down flag (0 up / !=0 down)
    const RAM_MAC_DOWN: usize = 0x03D0; // Little Mac knocked-down flag
    const RAM_STARS: usize = 0x0342; // banked star punches

    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
    /// ASSERTS: this byte is a win latch — 0 through the whole bout and
    ///   through a loss, nonzero ONLY at the winning KO/TKO, and therefore
    ///   (the annotation's own words) "a never-false-positive win flag".
    /// NO WITNESS: **no Punch-Out bout win has ever occurred in this repo.**
    ///   `runs/fight_gate/smoke/solutions/` holds 0 files;
    ///   `archive.stats.json` best_score is 81 against a 96 cap. The
    ///   config annotation this mirrored cited Data Crystal and TASVideos
    ///   and is now quarantined as `q_match_id` in `configs/punchout.yaml`.
    ///   A false-positive RATE cannot be known from zero observations —
    ///   that clause is retracted. Worse than unwitnessed, it is
    ///   FALSIFIED at the one moment we could check: from the archived
    ///   knockdown state (opp_hp=0, opp_down=1) a pure-NOOP continuation
    ///   refills opp_hp 0->96 at step 120 while this byte stays constant 0
    ///   (`runs/clear_gap/punchout/s8_remeasure_verdict.json`).
    /// MEASURED NULL, with a built-in control: driven with uniform-random
    ///   actions from the shipped opening-bell state, $0001 and $000A each
    ///   held 0 across 15,000 steps while $0398 took 40 distinct values
    ///   across 0..96 over the SAME window. So the bout was genuinely being
    ///   fought — punches landed and the opponent's meter moved — and the
    ///   outcome bytes still never moved. Receipt:
    ///   `docs/receipts/purity/rust_unwitnessed_probe_2026-08-27.json`.
    /// EARNS IT: win a bout here — land the KO/TKO with the tape kept —
    ///   and log this byte across the transition. Until then a success
    ///   reported by this arm is UNCONFIRMED, which `WIN_WITNESS_LEDGER`
    ///   states for the record.
    /// Behaviour is UNCHANGED: this still drives `won` / `done` /
    ///   `episode_success()`. Disarming it is a behaviour change and was
    ///   deliberately not made here.
    const RAM_MATCH_ID: usize = 0x0001;

    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
    /// ASSERTS: career loss counter that increments the frame Mac is TKO'd.
    /// NO WITNESS: no Mac TKO is receipted anywhere in the run trees, so
    ///   the increment has never been seen here either. This one carries
    ///   an asymmetry its sibling does not: a spurious increase TRUNCATES
    ///   the episode and pays `loss_penalty`, so a wrong identity here is
    ///   not a silent no-op the way an unreachable win would be.
    /// EARNS IT: take a TKO here and log $000A across it. Sibling of
    ///   $0001 — annotating one and not the other would be a half-fix.
    const RAM_LOSSES: usize = 0x000A;

    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
    /// ASSERTS: opponent index, with Glass Joe at 0.
    /// NO WITNESS: the roster order is external knowledge — only one
    ///   opponent has ever been played here, so no second value of this
    ///   byte has been observed to compare against.
    /// EARNS IT: reach a second opponent and log the byte across the
    ///   change. Lowest severity on this file's list: it feeds the
    ///   `level_id` label only, never reward or termination.
    const RAM_OPP_ID: usize = 0x0002;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        opp_damage: f64,
        knockdown_bonus: f64,
        star_bonus: f64,
        mac_damage: f64,
        mac_knockdown: f64,
        win_bonus: f64,
        loss_penalty: f64,
        time_penalty: f64,
    ) -> Self {
        Self {
            opp_damage,
            knockdown_bonus,
            star_bonus,
            mac_damage,
            mac_knockdown,
            win_bonus,
            loss_penalty,
            time_penalty,
            prev_opp_hp: 0,
            prev_mac_hp: 0,
            prev_opp_down: 0,
            prev_mac_down: 0,
            prev_stars: 0,
            start_matchid: 0,
            start_losses: 0,
            won: false,
            lost: false,
            first_step: true,
        }
    }

    pub fn reset(&mut self) {
        self.prev_opp_hp = 0;
        self.prev_mac_hp = 0;
        self.prev_opp_down = 0;
        self.prev_mac_down = 0;
        self.prev_stars = 0;
        self.start_matchid = 0;
        self.start_losses = 0;
        self.won = false;
        self.lost = false;
        self.first_step = true;
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let opp_hp = ram[Self::RAM_OPP_HP] as i32;
        let mac_hp = ram[Self::RAM_MAC_HP] as i32;
        let opp_down = ram[Self::RAM_OPP_DOWN];
        let mac_down = ram[Self::RAM_MAC_DOWN];
        let stars = ram[Self::RAM_STARS];
        let matchid = ram[Self::RAM_MATCH_ID];
        let losses = ram[Self::RAM_LOSSES];

        if self.first_step {
            self.prev_opp_hp = opp_hp;
            self.prev_mac_hp = mac_hp;
            self.prev_opp_down = opp_down;
            self.prev_mac_down = mac_down;
            self.prev_stars = stars;
            self.start_matchid = matchid;
            self.start_losses = losses;
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        // Opponent damage — the dense signal. Reward HP DECREASES only, so a
        // downed opponent's get-up refill (an increase) never scores.
        let opp_dmg = (self.prev_opp_hp - opp_hp).max(0) as f64;
        acc.add("opp_damage", self.opp_damage * opp_dmg);
        self.prev_opp_hp = opp_hp;

        // Knockdown dealt — rising edge of the opponent-down flag (fires once
        // per knockdown even though the flag stays set through the count).
        if self.prev_opp_down == 0 && opp_down != 0 {
            acc.add("knockdown", self.knockdown_bonus);
        }
        self.prev_opp_down = opp_down;

        // Star banked (clean counter) — reward increments.
        if stars > self.prev_stars {
            acc.add("star", self.star_bonus * (stars - self.prev_stars) as f64);
        }
        self.prev_stars = stars;

        // Damage taken — Mac HP decreases only (dodging avoids this penalty).
        let mac_dmg = (self.prev_mac_hp - mac_hp).max(0) as f64;
        acc.add("mac_damage", self.mac_damage * mac_dmg);
        self.prev_mac_hp = mac_hp;

        // Knockdown taken — rising edge of the Mac-down flag.
        if self.prev_mac_down == 0 && mac_down != 0 {
            acc.add("mac_knockdown", self.mac_knockdown);
        }
        self.prev_mac_down = mac_down;

        acc.add("time_penalty", self.time_penalty);

        // WIN — an increase of $0001 is TAKEN to be the winning KO/TKO. See
        // that constant's UNWITNESSED-EXTERNAL tag: no bout win has been
        // witnessed here, so "this can only mark a real match win" is
        // retracted — it is what the byte is believed to do, not what anybody
        // here has watched it do. Behaviour is unchanged; a success reported
        // through this branch is UNCONFIRMED per `WIN_WITNESS_LEDGER`.
        if !self.won && matchid > self.start_matchid {
            acc.add("win", self.win_bonus);
            self.won = true;
            done = true;
        }

        // LOSE — the career loss counter increments when Mac is TKO'd.
        if !self.lost && losses > self.start_losses {
            acc.add("loss", self.loss_penalty);
            self.lost = true;
            done = true;
        }

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("opp_{:02}", ram[Self::RAM_OPP_ID]),
            breakdown_delta: acc.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        // UNCONFIRMED when true: `won` can only be set by an increase of
        // $0001, whose win-latch identity is UNWITNESSED-EXTERNAL (no bout
        // win has ever happened here) and is falsified at the one moment we
        // could check. Declared `WinWitness::Unwitnessed` in
        // `WIN_WITNESS_LEDGER` so this cannot report success silently.
        self.won
    }
}

// ============================================================
// Kung Fu (NES, 1985 — Nintendo's port of Irem's "Kung-Fu Master" /
// Famicom "Spartan X"). Side-scrolling beat-'em-up.
//
// PURITY: UNWITNESSED-EXTERNAL (2026-08-27) — the header this replaces.
// ASSERTS: it described the whole progression structure — Thomas ascends
//   the Devil's Temple one floor at a time, defeating each floor's boss,
//   which "increments the floor byte $0058 and opens the door up", to
//   rescue Sylvia on the 5th floor — and certified the lot with the words
//   "RAM verified live on this ROM".
// NO WITNESS: **no Kung Fu floor clear has ever been witnessed here**, so
//   nothing about a floor-clear increment could have been verified live.
//   The claim and this repo's own measurement contradicted each other in
//   the same tree: `runs/clear_census/kungfu/s7_verdict.json` records
//   $0058 == 0 in 32 of 32 banked cells across ~719,500 steps, disposition
//   NOT_WITNESSABLE_FROM_HERE. `configs/kungfu.yaml` had already retracted
//   the identity as CROSS-SOURCED; this header had not. It also pointed at
//   `configs/kung-fu.yaml`, a file that does not exist — the profile is
//   `configs/kungfu.yaml`, whose downgraded annotation is the live record.
// EARNS IT: clear a floor here and log $0058 across the transition.
// The floor-count STRUCTURE (five floors, then Sylvia) is game knowledge
// and is not re-asserted above; what remains is what the code does with
// the byte, which is unchanged.
// ============================================================

#[derive(Clone)]
pub struct KungFuReward {
    forward_progress: f64,
    score_weight: f64,
    floor_clear_bonus: f64,
    game_clear_bonus: f64,
    /// Opt-in boss-HP shaping (default 0 = disabled). $04A5 is cross-sourced
    /// as the boss/enemy-energy byte but was never seen behaving as boss HP in
    /// live play (it idles at 0x30 and only hits 0 on the death reset), so it
    /// stays off until verified — mirrors Tetris board_shaping / BubbleBobble
    /// enemy_count_addr. When enabled it is guarded against the death-frame
    /// reset so 0x30->0 can never pay out as boss damage.
    boss_damage: f64,
    health_penalty: f64,
    death_penalty: f64,
    time_penalty: f64,
    survival_weight: f64,
    floor_goal: u8,
    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
    /// ASSERTS: the $0058 value that means the game is beaten / Sylvia
    ///   rescued. Its factory default is the hardcoded magic number 5.
    /// NO WITNESS: five-floors-then-Sylvia is pure game knowledge, and
    ///   this repo has never seen $0058 hold ANY value but 0 (32/32 banked
    ///   cells, ~719,500 steps). Same class as Punch-Out's $0001: a
    ///   terminal-win threshold for an event with zero observations. It is
    ///   a magic value in the engine, not just a config key, so
    ///   quarantining `configs/kungfu.yaml` could not reach it.
    /// EARNS IT: reach the final floor here and log the byte at the
    ///   completion. Left live and unchanged — it cannot fire while
    ///   $0058 is pinned at 0, so disarming it would buy nothing and
    ///   would be a behaviour change.
    game_clear_floor: u8,

    // Dynamic state.
    start_floor: u8,
    prev_floor: u8,
    floors_cleared: u32,
    max_world_x: u32,
    prev_score: u64,
    prev_health: u8,
    prev_lives: u8,
    prev_boss_hp: u8,
    died: bool,
    game_cleared: bool,
    first_step: bool,
}

impl KungFuReward {
    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
    /// ASSERTS: current floor, 0=1F .. 4=5F, +1 per floor clear.
    /// NO WITNESS: no Kung Fu floor clear has happened here, so the "+1 per
    ///   floor clear" half has never been observed. MEASURED NULL, and an
    ///   exact one: $0058 == 0 in 32/32 banked cells over ~719,500 steps
    ///   (`runs/clear_census/kungfu/s7_verdict.json`). The null is honest
    ///   and stays; `configs/kungfu.yaml`'s retraction of "it can only rise
    ///   on a real floor clear" applies equally here — unfalsified is not
    ///   verified.
    /// EARNS IT: clear a floor here and log $0058 across the transition.
    const RAM_FLOOR: usize = 0x0058;
    const RAM_LIVES: usize = 0x005C;    // remaining lives (boots at 3)
    const RAM_HEALTH: usize = 0x04A6;   // player energy bar; drains + damage; underflows 0->255 at death
    const RAM_BOSS_HP: usize = 0x04A5;  // cross-sourced boss/enemy energy (opt-in shaping only)
    const RAM_PX_HI: usize = 0x0081;    // player world-X high byte
    const RAM_PX_LO: usize = 0x0090;    // player world-X low byte
    /// Score bytes: ONE DECIMAL DIGIT PER BYTE, big-endian ($0531 most
    /// significant). One Gripper KO = +100 pts = +1 on $0534 (hundreds);
    /// read_score() returns score/10 (the ones digit is always 0).
    const RAM_SCORE: [usize; 5] = [0x0531, 0x0532, 0x0533, 0x0534, 0x0535];
    /// The energy bar tops out near 0x30; a single-step loss can never exceed a
    /// full bar. Capping the counted drop (and excluding the 0xFF underflow
    /// sentinel) keeps the death/respawn reset from paying out as "damage".
    const HEALTH_DROP_CAP: u8 = 64;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        forward_progress: f64,
        score_weight: f64,
        floor_clear_bonus: f64,
        game_clear_bonus: f64,
        boss_damage: f64,
        health_penalty: f64,
        death_penalty: f64,
        time_penalty: f64,
        survival_weight: f64,
        floor_goal: u8,
        game_clear_floor: u8,
    ) -> Self {
        Self {
            forward_progress,
            score_weight,
            floor_clear_bonus,
            game_clear_bonus,
            boss_damage,
            health_penalty,
            death_penalty,
            time_penalty,
            survival_weight,
            floor_goal,
            game_clear_floor,
            start_floor: 0,
            prev_floor: 0,
            floors_cleared: 0,
            max_world_x: 0,
            prev_score: 0,
            prev_health: 0,
            prev_lives: 0,
            prev_boss_hp: 0,
            died: false,
            game_cleared: false,
            first_step: true,
        }
    }

    pub fn reset(&mut self) {
        self.start_floor = 0;
        self.prev_floor = 0;
        self.floors_cleared = 0;
        self.max_world_x = 0;
        self.prev_score = 0;
        self.prev_health = 0;
        self.prev_lives = 0;
        self.prev_boss_hp = 0;
        self.died = false;
        self.game_cleared = false;
        self.first_step = true;
    }

    fn world_x(ram: &[u8]) -> u32 {
        ram[Self::RAM_PX_HI] as u32 * 256 + ram[Self::RAM_PX_LO] as u32
    }

    /// Big-endian digit-per-byte decode of the 5 score bytes. Each byte holds
    /// one decimal digit (0-9); any non-digit (a glitch/uninitialised frame)
    /// reads as 0 so a corrupt frame yields no reward rather than garbage.
    /// Returns score/10 (the ones digit is always 0 and not stored), which is
    /// monotonic — a digit rollover never makes it decrease.
    fn read_score(ram: &[u8]) -> u64 {
        let mut s = 0u64;
        for &a in Self::RAM_SCORE.iter() {
            let d = ram[a] as u64;
            s = s * 10 + if d <= 9 { d } else { 0 };
        }
        s
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let floor = ram[Self::RAM_FLOOR];
        let lives = ram[Self::RAM_LIVES];
        let health = ram[Self::RAM_HEALTH];
        let boss_hp = ram[Self::RAM_BOSS_HP];
        let wx = Self::world_x(ram);
        let score = Self::read_score(ram);

        if self.first_step {
            self.start_floor = floor;
            self.prev_floor = floor;
            self.max_world_x = wx;
            self.prev_score = score;
            self.prev_health = health;
            self.prev_lives = lives;
            self.prev_boss_hp = boss_hp;
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        let floor_advanced = floor > self.prev_floor;

        // Forward progress: reward only a NEW maximum world-X, so pacing back
        // and forth can't farm it. Skipped on the floor-advance step (world-X
        // resets to the left edge of the next floor).
        if !floor_advanced && wx > self.max_world_x {
            acc.add("forward", self.forward_progress * (wx - self.max_world_x) as f64);
            self.max_world_x = wx;
        }

        // Score delta = enemies hit/defeated (Grippers, knife-throwers, ...).
        // Positive only; read_score is monotonic so a digit rollover never
        // pays negative.
        acc.add(
            "score",
            self.score_weight * (score as i64 - self.prev_score as i64).max(0) as f64,
        );
        self.prev_score = score;

        // Floor clear ($0058 increments) = that floor's boss defeated + door to
        // the next floor. The dominant milestone: floor_clear_bonus dwarfs a
        // whole floor's forward+score shaping, so clearing strictly beats
        // camping. Terminal game_clear when the top floor is reached (Sylvia).
        if floor_advanced {
            let adv = (floor - self.prev_floor) as u32;
            acc.add("floor_clear", self.floor_clear_bonus * adv as f64);
            self.floors_cleared += adv;
            self.max_world_x = 0; // earn progress from scratch on the new floor
            if !self.game_cleared && floor >= self.game_clear_floor {
                acc.add("game_clear", self.game_clear_bonus);
                self.game_cleared = true;
                done = true;
            }
        }
        self.prev_floor = floor;

        // Optional boss-HP shaping (opt-in; $04A5 unverified). Skipped on the
        // death step (lives just dropped) so the 0x30->0 reset can't be
        // mistaken for boss damage.
        if self.boss_damage != 0.0 && lives >= self.prev_lives && boss_hp < self.prev_boss_hp {
            acc.add(
                "boss_damage",
                self.boss_damage * (self.prev_boss_hp - boss_hp) as f64,
            );
        }
        self.prev_boss_hp = boss_hp;

        // Damage / drain penalty on the energy bar ($04A6), decreases only.
        // The bar underflows 0->255 at death (an INCREASE -> excluded by the
        // `<` test) and refills on a new life/floor; excluding the 0xFF
        // sentinel and capping the per-step drop keeps those resets from
        // paying out as spurious damage.
        if health < self.prev_health
            && self.prev_health != 0xFF
            && (self.prev_health - health) <= Self::HEALTH_DROP_CAP
        {
            acc.add(
                "health",
                self.health_penalty * (self.prev_health - health) as f64,
            );
        }
        self.prev_health = health;

        acc.add("survival", self.survival_weight);
        acc.add("time_penalty", self.time_penalty);

        // First life lost ends the episode (one-shot death penalty).
        if !self.died && lives < self.prev_lives {
            acc.add("death", self.death_penalty);
            self.died = true;
            done = true;
        }
        self.prev_lives = lives;

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("floor_{:02}", floor),
            breakdown_delta: acc.breakdown,
        }
    }

    /// A REAL win: cleared at least `floor_goal` floors (each clear = a floor
    /// boss defeated, i.e. $0058 incremented). Default goal 1 = clear the first
    /// floor; raise to 4 to require reaching the 5th floor, and pair with
    /// game_clear_floor for the full Sylvia rescue.
    pub fn episode_success(&self) -> bool {
        // UNCONFIRMED when true: `floors_cleared` only advances on an
        // increase of $0058, which is UNWITNESSED-EXTERNAL and measured at
        // 0 in 32/32 banked cells over ~719,500 steps. Declared
        // `WinWitness::Unwitnessed` in `WIN_WITNESS_LEDGER`.
        self.floors_cleared >= self.floor_goal as u32
    }
}

// ============================================================
// Gradius (NES) — horizontal auto-scrolling shoot-'em-up
// ============================================================

/// Reward for Gradius (Konami, 1986). The stage scrolls automatically, so the
/// ship's on-screen X is NOT stage progress — staying alive IS progress (the
/// world advances past the ship while it lives). The dominant dense signal is
/// therefore SURVIVAL, layered with the game's signature power-up mechanic
/// (collect capsules -> advance the meter -> spend for Speed/Missile/Double/
/// Laser/Option/Shield) and, on top, a stage-clear (Big-Core boss defeated)
/// milestone that strictly dominates everything else.
///
/// Empirically VERIFIED-LIVE on this emulator from the repo start-state
/// (`roms/Gradius (USA)_start.state.bin`):
///   * $00A4 player X — RIGHT raises it (0x50->0x77), LEFT lowers it (->0x29).
///   * $00A5 player Y — DOWN raises it (0x60->0x87), UP lowers it (->0x39).
///   * $0020 lives — starts 3, decremented to 2 on a collision death.
///   * $0100 status — 1 while alive, flips to 2 during the death/explosion
///     animation (leads the $0020 decrement by ~120 frames).
/// Power-up bytes ($0040 Speed / $0041 Missile / $0042 meter selector /
/// $0044 Weapon / $0045 Options / $0046 Shield) are the datacrystal RAM-map
/// values, cross-checked against fresh-ship base == 0; scripted play could not
/// grab a capsule to delta-verify them live, so they feed INCREASE-only shaping
/// (a wrong address is a no-op, never a farmable bonus).
///
/// Stage number: undocumented on datacrystal, and every stable-looking zero-page
/// candidate ($0004/$000A/$001E/$002A/$002B/$0037 == 1 at stage 1) proved to
/// change mid-stage under live probing, so NO byte is trustworthy as the stage
/// index yet. `stage_addr` is therefore DISABLED by default (0): the stage-clear
/// win stays conservatively unreachable — never a false positive — until the
/// real byte is read off a genuine stage-1->2 transition and set in the profile.
/// This mirrors Contra's `clear_screen == 255` sentinel.
#[derive(Clone)]
pub struct GradiusReward {
    survival_weight: f64,
    powerup_bonus: f64,
    capsule_bonus: f64,
    stage_clear_bonus: f64,
    death_penalty: f64,
    time_penalty: f64,
    /// Address of the current-stage byte. 0 == DISABLED (the never-false-
    /// positive default): with no verified stage byte, the stage-clear win
    /// cannot fire. Set to the real address (verified from a live stage
    /// transition) to enable Big-Core-defeated win detection.
    stage_addr: usize,
    prev_lives: u8,
    prev_power: i32,
    prev_sel: u8,
    max_stage: u8,
    stages_cleared: u32,
    died: bool,
    first_step: bool,
}

impl GradiusReward {
    const RAM_LIVES: usize = 0x0020;
    const RAM_STATUS: usize = 0x0100;
    // PURITY: UNWITNESSED-EXTERNAL (2026-08-27) [group: gradius_capsule_block]
    // — the six power-up bytes.
    // ASSERTS: $0040 Speed, $0041 Missile, $0042 meter selector, $0044
    //   Weapon, $0045 Options, $0046 Shield.
    // NO WITNESS: these are the datacrystal RAM-map values, and the block's
    //   own header says why they could not be confirmed here — "scripted
    //   play could not grab a capsule to delta-verify them live". **No
    //   Gradius capsule pickup has ever been observed here**, so the
    //   identities rest entirely on the external map; the cross-check that
    //   was done (fresh-ship base == 0) is consistent with almost any byte.
    // EARNS IT: grab a capsule here and log the six bytes across the spend.
    // MITIGATED, NOT EARNED, and left exactly as it is: the arithmetic is
    //   INCREASE-ONLY, so a wrong address is a no-op rather than a farmable
    //   bonus. This block is otherwise the best-disciplined in the file —
    //   `stage_addr` is disabled by default with an explicit "NO byte is
    //   trustworthy as the stage index yet" — which is why the disposition
    //   here is annotate, not disarm.
    const RAM_SPEED: usize = 0x0040;
    const RAM_MISSILE: usize = 0x0041;
    const RAM_SEL: usize = 0x0042;
    const RAM_WEAPON: usize = 0x0044;
    const RAM_OPTIONS: usize = 0x0045;
    const RAM_SHIELD: usize = 0x0046; // [group: gradius_capsule_block]
    /// $0100 == this value means the Vic Viper is dead/exploding.
    const DEAD_STATUS: u8 = 0x02;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        survival_weight: f64,
        powerup_bonus: f64,
        capsule_bonus: f64,
        stage_clear_bonus: f64,
        death_penalty: f64,
        time_penalty: f64,
        stage_addr: usize,
    ) -> Self {
        Self {
            survival_weight,
            powerup_bonus,
            capsule_bonus,
            stage_clear_bonus,
            death_penalty,
            time_penalty,
            // Clamp to valid 2 KB RAM range: an out-of-range address is treated
            // as DISABLED (0) rather than panicking on `ram[addr]` in compute().
            stage_addr: if stage_addr < 2048 { stage_addr } else { 0 },
            prev_lives: 0,
            prev_power: 0,
            prev_sel: 0,
            max_stage: 0,
            stages_cleared: 0,
            died: false,
            first_step: true,
        }
    }

    pub fn reset(&mut self) {
        self.prev_lives = 0;
        self.prev_power = 0;
        self.prev_sel = 0;
        self.max_stage = 0;
        self.stages_cleared = 0;
        self.died = false;
        self.first_step = true;
    }

    /// Composite "power level" = sum of the applied upgrades. Increases only
    /// when the ship actually gets stronger (spend a capsule); resets to 0 on
    /// death. Weapon is a mode (0=Normal,1=Laser,2=Double), so it contributes a
    /// flat +1 once armed rather than its raw value.
    fn power_level(ram: &[u8]) -> i32 {
        ram[Self::RAM_SPEED] as i32
            + ram[Self::RAM_MISSILE] as i32
            + ram[Self::RAM_OPTIONS] as i32
            + ram[Self::RAM_SHIELD] as i32
            + if ram[Self::RAM_WEAPON] != 0 { 1 } else { 0 }
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let lives = ram[Self::RAM_LIVES];
        let status = ram[Self::RAM_STATUS];
        let sel = ram[Self::RAM_SEL];
        let power = Self::power_level(ram);
        // stage_addr == 0 => stage detection DISABLED (win unreachable).
        let stage = if self.stage_addr != 0 {
            ram[self.stage_addr]
        } else {
            0
        };

        if self.first_step {
            self.prev_lives = lives;
            self.prev_sel = sel;
            self.prev_power = power;
            self.max_stage = stage;
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        // SURVIVAL — the dominant dense signal: every alive step is the stage
        // scrolling forward past the ship.
        acc.add("survival", self.survival_weight);
        acc.add("time_penalty", self.time_penalty);

        // Capsule pickup: the power-up meter selector ($0042) advances by 1 each
        // time a capsule is collected. Reward positive deltas only, so spending
        // the meter (reset to 0) and the death-reset never subtract.
        if sel > self.prev_sel {
            acc.add("capsule", self.capsule_bonus * (sel - self.prev_sel) as f64);
        }
        self.prev_sel = sel;

        // Power-up applied: composite Speed/Missile/Double-or-Laser/Options/
        // Shield level went up (a capsule was spent). Increase-only, so the
        // death-reset to 0 costs nothing (death is penalized once, below).
        let dpow = (power - self.prev_power).max(0) as f64;
        if dpow > 0.0 {
            acc.add("powerup", self.powerup_bonus * dpow);
        }
        self.prev_power = power;

        // STAGE CLEAR (THE win = Big-Core boss defeated -> next stage loads).
        // Fires only on a strict increase of a real stage byte, which cannot
        // happen mid-stage — so with a correctly-set `stage_addr` it is never a
        // false positive, and with the default (0) it simply never fires.
        if self.stage_addr != 0 && stage > self.max_stage {
            acc.add(
                "stage_clear",
                self.stage_clear_bonus * (stage - self.max_stage) as f64,
            );
            self.stages_cleared += (stage - self.max_stage) as u32;
            self.max_stage = stage;
        }

        // Death: the ship exploded ($0100 -> dead state) or a life was lost.
        // First death ends the episode (single-life convention, as Contra /
        // Bubble Bobble). Losing a life wipes all power-ups — captured here as
        // the episode simply ending.
        if !self.died && (status == Self::DEAD_STATUS || lives < self.prev_lives) {
            acc.add("death", self.death_penalty);
            self.died = true;
            done = true;
        }
        self.prev_lives = lives;

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("stage_{:02}", 1 + self.stages_cleared),
            breakdown_delta: acc.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        // A REAL win = at least one genuine stage transition (Big Core beaten).
        // Never `total > 0`. With `stage_addr` disabled this is always false.
        self.stages_cleared >= 1
    }
}

// ============================================================
// Excitebike (NES, Nintendo) — solo time-trial (Selection A / Design A).
// No enemies, no health, no time limit. The bike races a fixed track;
// the ONLY way the race ends is by crossing the FINISH LINE (verified
// live: idling forever never times out, the clock just wraps 0-59).
// Win = finish the track. Turbo (B) is faster but overheats the engine,
// which stalls the bike until it cools.
// ============================================================

#[derive(Clone)]
pub struct ExcitebikeReward {
    // Weights
    forward_progress: f64,
    section_bonus: f64,
    speed_bonus: f64,
    crash_penalty: f64,
    overheat_penalty: f64,
    completion_bonus: f64,
    time_penalty: f64,
    // State
    prev_section_dist: i32,
    prev_section: u8,
    start_section: u8,
    prev_bike_status: u8,
    prev_temp: u8,
    finished: bool,
    first_step: bool,
}

impl ExcitebikeReward {
    /// Section index 0..3. VERIFIED-LIVE: increments by exactly 1 at every
    /// track-section boundary (when RAM_SECTION_DIST resets 129->~2), climbs
    /// 0->1->2->3, then resets to 0 as the race restarts. Reaching the final
    /// section == the finish line has been crossed.
    const RAM_SECTION: usize = 0x03A4;
    /// Distance within the current section, 0..~129, RESETS to ~0 at each
    /// section boundary. VERIFIED-LIVE: advances only while moving forward
    /// (stays put under NOOP). Used for dense forward-motion shaping via its
    /// positive delta; the reset discontinuity is absorbed by `max(0, .)`.
    const RAM_SECTION_DIST: usize = 0x00ED;
    /// Bike speed 0..48 (A tops at 47, turbo B at 48). VERIFIED-LIVE.
    const RAM_SPEED: usize = 0x00F3;
    /// Engine temperature. VERIFIED-LIVE: starts at 8, climbs ~1/20f while
    /// holding turbo (B), cools fast otherwise; at 32 the engine OVERHEATS
    /// and speed collapses to ~1 until it cools. (datacrystal lists 0x03E3
    /// for this, but on the Japan/USA dump 0x03E3 stays 0 — 0x03B6 is the
    /// real gauge, confirmed by a sustained-turbo overheat/stall/cooldown run.)
    const RAM_TEMP: usize = 0x03B6;
    /// Bike status: 0 = racing normally, 2 = crash/tumble, 4 = remounting
    /// after an overheat stall. VERIFIED-LIVE. Crash penalty fires on the
    /// edge into 2 only (overheat is penalized separately, so the 4 state is
    /// not double-counted).
    const RAM_BIKE_STATUS: usize = 0x00F2;

    /// Final section index: crossing into it == the finish line. VERIFIED-LIVE
    /// as the terminal section (never observed as 4; the race resets after).
    const FINAL_SECTION: u8 = 3;
    /// Temperature at which the engine overheats and stalls. VERIFIED-LIVE.
    const OVERHEAT_THRESHOLD: u8 = 32;
    /// Bike-status value for a crash/tumble. VERIFIED-LIVE.
    const CRASH_STATUS: u8 = 2;
    /// Top speed, for normalizing the speed shaping term. VERIFIED-LIVE.
    const MAX_SPEED: f64 = 48.0;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        forward_progress: f64,
        section_bonus: f64,
        speed_bonus: f64,
        crash_penalty: f64,
        overheat_penalty: f64,
        completion_bonus: f64,
        time_penalty: f64,
    ) -> Self {
        Self {
            forward_progress,
            section_bonus,
            speed_bonus,
            crash_penalty,
            overheat_penalty,
            completion_bonus,
            time_penalty,
            prev_section_dist: 0,
            prev_section: 0,
            start_section: 0,
            prev_bike_status: 0,
            prev_temp: 0,
            finished: false,
            first_step: true,
        }
    }

    pub fn reset(&mut self) {
        self.prev_section_dist = 0;
        self.prev_section = 0;
        self.start_section = 0;
        self.prev_bike_status = 0;
        self.prev_temp = 0;
        self.finished = false;
        self.first_step = true;
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let section = ram[Self::RAM_SECTION];
        let section_dist = ram[Self::RAM_SECTION_DIST] as i32;
        let speed = ram[Self::RAM_SPEED];
        let temp = ram[Self::RAM_TEMP];
        let bike_status = ram[Self::RAM_BIKE_STATUS];

        if self.first_step {
            self.prev_section_dist = section_dist;
            self.prev_section = section;
            self.start_section = section;
            self.prev_bike_status = bike_status;
            self.prev_temp = temp;
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        // Dense forward motion. Only POSITIVE deltas count, so a section
        // boundary (section_dist 129 -> ~2) contributes 0 rather than a
        // spurious negative — the boundary is rewarded by section_bonus.
        let dd = (section_dist - self.prev_section_dist).max(0) as f64;
        acc.add("forward", self.forward_progress * dd);
        self.prev_section_dist = section_dist;

        // Section milestone — a chunk of the track completed.
        if section > self.prev_section {
            acc.add("section", self.section_bonus);
        }

        // Small throttle-holding shaping, normalized to <= speed_bonus/step.
        acc.add("speed", self.speed_bonus * (speed as f64 / Self::MAX_SPEED));

        // Crash: one-shot on the edge into a tumble (prev != 2 && now == 2).
        if self.prev_bike_status != Self::CRASH_STATUS && bike_status == Self::CRASH_STATUS {
            acc.add("crash", self.crash_penalty);
        }
        self.prev_bike_status = bike_status;

        // Overheat: one-shot on crossing the overheat threshold (which stalls
        // the bike). Recoverable (it cools when turbo is released), so it is a
        // penalty, not a terminal.
        if self.prev_temp < Self::OVERHEAT_THRESHOLD && temp >= Self::OVERHEAT_THRESHOLD {
            acc.add("overheat", self.overheat_penalty);
        }
        self.prev_temp = temp;

        acc.add("time_penalty", self.time_penalty);

        // Completion = crossing the finish line. VERIFIED-LIVE: the section
        // index reaching FINAL_SECTION fires the instant the bike crosses the
        // line (still at speed), the race then stops and resets. Guarded by
        // `section > start_section` so a corrupt start-state already at the
        // final section can never false-positive. Terminal + one-shot.
        if !self.finished && section >= Self::FINAL_SECTION && section > self.start_section {
            acc.add("completion", self.completion_bonus);
            self.finished = true;
            done = true;
        }
        self.prev_section = section;

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("section_{}", section),
            breakdown_delta: acc.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        self.finished
    }
}

// ============================================================
// Ghosts'n Goblins (NES, Capcom/Micronics) — brutal side-scroll
// action platformer. Arthur runs right through a stage, throwing
// weapons; 2-hit armor (armored -> underwear -> death), instant
// pits/water, a stage timer, and multiple lives. Win = clear a
// stage (the infamous must-loop-twice true ending is out of reach
// for a per-stage trainer, so a stage clear is the practical win).
// ============================================================

#[derive(Clone)]
pub struct GhostsReward {
    // Weights
    forward_weight: f64,
    kill_weight: f64,
    armor_loss_penalty: f64,
    death_penalty: f64,
    stage_clear_bonus: f64,
    survival_weight: f64,
    time_penalty: f64,
    // Win config
    clear_min_progress: i32,
    reset_threshold: i32,
    stage_addr: usize,
    score_addr: usize,
    // State
    prev_lives: u8,
    prev_armor: u8,
    prev_score: u8,
    start_stage: u8,
    max_stage: u8,
    max_world_x: i32,
    prev_world_x: i32,
    cleared: bool,
    died: bool,
    first_step: bool,
}

impl GhostsReward {
    // VERIFIED-LIVE on this ROM (emulator, from the shipped Stage-1 start
    // state). See notes in configs/ghosts-n-goblins.yaml.
    /// Player-1 lives. Reads 2 in the start state; decrements by 1 on each
    /// death (VERIFIED 2->1). Cross-sourced: the Ghosts'n Goblins Game Genie
    /// "infinite lives P1" code targets $0715 (P2 is $0716).
    const RAM_LIVES: usize = 0x0715;
    /// Game/player mode. 0x08 while in ACTIVE gameplay; 0x0A on the title,
    /// during the death sequence, and the attract demo's non-play frames
    /// (VERIFIED: 8 during play, flips to 0x0A on death). Used as a hard
    /// "we are really playing" gate so no clear can be reported off a menu,
    /// banner, or death frame.
    const RAM_MODE: usize = 0x0028;
    /// Armor flag: 1 = armored (Arthur in his knight suit, can survive one
    /// hit), 0 = underwear (next hit kills). VERIFIED: holds 1 until the
    /// exact frame Arthur's sprite turns from silver to red on his first
    /// hit, then holds 0 (matches the game's two-hit health model).
    const RAM_ARMOR: usize = 0x0585;
    /// Horizontal world / camera position, signed 16-bit little-endian.
    /// VERIFIED to respond to horizontal input (holding LEFT at spawn drives
    /// it to 0xFFF8 = -8; RIGHT increases it). Near 0 at the stage start.
    /// The exact per-stage scale is NOT verified (the opening is too hard to
    /// traverse under scripted play), so it drives dense shaping + the
    /// conservative Path-B win, both tunable, never a hard-coded milestone.
    const RAM_SCROLL_LO: usize = 0x005D;
    const RAM_SCROLL_HI: usize = 0x005E;
    /// $0028 value that means "active gameplay".
    const MODE_PLAY: u8 = 0x08;
    /// Plausibility clamp for the optional stage-byte win path: a real stage
    /// clear advances the index by 1 (sometimes 2 across an area split), never
    /// by a large jump — a large jump means the wrong byte was configured.
    const MAX_STAGE_JUMP: u8 = 2;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        forward_weight: f64,
        kill_weight: f64,
        armor_loss_penalty: f64,
        death_penalty: f64,
        stage_clear_bonus: f64,
        survival_weight: f64,
        time_penalty: f64,
        clear_min_progress: i32,
        reset_threshold: i32,
        stage_addr: usize,
        score_addr: usize,
    ) -> Self {
        Self {
            forward_weight,
            kill_weight,
            armor_loss_penalty,
            death_penalty,
            stage_clear_bonus,
            survival_weight,
            time_penalty,
            clear_min_progress,
            reset_threshold,
            // Clamp optional addresses to the 2 KB RAM range: a misconfigured
            // out-of-range address is treated as disabled (0), never a panic
            // on `ram[addr]` in compute() (mirrors BubbleBobble).
            stage_addr: if stage_addr < 2048 { stage_addr } else { 0 },
            score_addr: if score_addr < 2048 { score_addr } else { 0 },
            prev_lives: 0,
            prev_armor: 0,
            prev_score: 0,
            start_stage: 0,
            max_stage: 0,
            max_world_x: 0,
            prev_world_x: 0,
            cleared: false,
            died: false,
            first_step: true,
        }
    }

    pub fn reset(&mut self) {
        self.prev_lives = 0;
        self.prev_armor = 0;
        self.prev_score = 0;
        self.start_stage = 0;
        self.max_stage = 0;
        self.max_world_x = 0;
        self.prev_world_x = 0;
        self.cleared = false;
        self.died = false;
        self.first_step = true;
    }

    /// Signed 16-bit world/camera x from $005D (lo) / $005E (hi). Near spawn
    /// the value is a small negative (Arthur nudged against the left edge), so
    /// it is decoded as signed and callers clamp to >= 0 for progress.
    fn world_x(ram: &[u8]) -> i32 {
        let raw = ram[Self::RAM_SCROLL_LO] as i32 | ((ram[Self::RAM_SCROLL_HI] as i32) << 8);
        if raw >= 0x8000 { raw - 0x10000 } else { raw }
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let lives = ram[Self::RAM_LIVES];
        let armor = ram[Self::RAM_ARMOR];
        let mode = ram[Self::RAM_MODE];
        let wx = Self::world_x(ram).max(0);
        let stage = if self.stage_addr != 0 { ram[self.stage_addr] } else { 0 };
        let score = if self.score_addr != 0 { ram[self.score_addr] } else { 0 };

        if self.first_step {
            self.prev_lives = lives;
            self.prev_armor = armor;
            self.prev_score = score;
            self.start_stage = stage;
            self.max_stage = stage;
            self.max_world_x = wx;
            self.prev_world_x = wx;
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        // Death = first life lost (VERIFIED: $0715 decrements on death). Ends
        // the episode (single-life convention, like Contra/Castlevania). The
        // death frame contributes ONLY the death penalty and wipes the
        // progress tracker, so the respawn's scroll-reset can never be
        // mistaken for a stage clear (Path B below).
        if !self.died && lives < self.prev_lives {
            acc.add("death", self.death_penalty);
            self.died = true;
            done = true;
            self.max_world_x = 0;
        }
        self.prev_lives = lives;

        if !self.died {
            // Forward progress — backtrack-safe: reward only NEW furthest
            // world-x (retreating to time a jump costs nothing), mirroring
            // MarioReward / CastlevaniaReward's max_progress_visited.
            let dprog = (wx - self.max_world_x).max(0);
            acc.add("forward", self.forward_weight * dprog as f64);

            // Kills / score proxy — OPT-IN (score_addr != 0). No clean score
            // byte was isolated on this ROM (the HUD score lives in a tile
            // buffer, not a single BCD byte), so this is disabled by default;
            // when a verified byte is supplied, positive deltas only, so a
            // display wrap can never pay negative or farm.
            if self.score_addr != 0 {
                let ds = (score as i32 - self.prev_score as i32).max(0);
                acc.add("kills", self.kill_weight * ds as f64);
            }

            // Armor loss (armored 1 -> underwear 0): one-shot penalty per
            // transition (the 1->0 edge fires once; staying underwear does
            // not re-charge).
            if armor < self.prev_armor {
                acc.add("armor_loss", self.armor_loss_penalty);
            }

            acc.add("survival", self.survival_weight);
            acc.add("time_penalty", self.time_penalty);

            // Stage clear — the dominant terminal signal. Two conservative,
            // never-false-positive paths, both gated on active gameplay:
            if !self.cleared && mode == Self::MODE_PLAY {
                // Path A (opt-in via a VERIFIED stage byte, stage_addr != 0):
                // a strict, small increment of the stage index. Disabled by
                // default because no stage byte is verified on this ROM yet.
                let path_a = self.stage_addr != 0
                    && stage > self.start_stage
                    && stage <= self.start_stage.saturating_add(Self::MAX_STAGE_JUMP)
                    && stage > self.max_stage;
                // Path B (verified-address-only, default): the "area/stage
                // reload" signature — deep forward progress (>= clear_min_
                // progress) followed by world-x collapsing to ~0 (< reset_
                // threshold) while STILL alive and in active play. Traversing
                // a whole area then seeing the next one load at x~0 is a real
                // clear; a death cannot trigger it (death drops a life, wipes
                // max_world_x, and ends the episode above). The thresholds are
                // tunable — set clear_min_progress very high to disable Path B
                // if a stage byte (Path A) is verified and preferred.
                let path_b = self.max_world_x >= self.clear_min_progress
                    && wx < self.reset_threshold;
                if path_a || path_b {
                    acc.add("stage_clear", self.stage_clear_bonus);
                    self.cleared = true;
                    done = true;
                    if stage > self.max_stage {
                        self.max_stage = stage;
                    }
                }
            }

            if wx > self.max_world_x {
                self.max_world_x = wx;
            }
        }

        self.prev_armor = armor;
        self.prev_score = score;
        self.prev_world_x = wx;

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("stage_{:02x}_x{}", self.max_stage, self.max_world_x),
            breakdown_delta: acc.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        // A stage clear (latched in compute), and not a death. Never
        // `total > 0` — a positive-reward episode that merely inched forward
        // or lost armor without clearing is NOT a win.
        //
        // UNCONFIRMED when true, for a reason unlike the rest of this
        // group. The ADDRESSES here are earned (each carries a live delta,
        // and Path A's stage byte is correctly disabled); what is
        // unwitnessed is the Path-B INFERENCE that a deep-x run followed by
        // a collapse below `reset_threshold` is a stage clear. No
        // Ghosts'n Goblins stage transition has ever been seen on this ROM
        // to calibrate those thresholds against, so the header's own
        // "must be tuned to a real Stage-1 length once a stage transition is
        // reachable" is still outstanding. Declared
        // `WinWitness::Unwitnessed` in `WIN_WITNESS_LEDGER`.
        self.cleared && !self.died
    }
}

#[derive(Clone)]
pub struct DuckTalesReward {
    forward_progress: f64,
    treasure_weight: f64,
    level_clear_bonus: f64,
    damage_penalty: f64,
    death_penalty: f64,
    survival_weight: f64,
    time_penalty: f64,
    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
    /// ASSERTS: a single-step money jump this large can ONLY be a boss's
    ///   main treasure ($1,000,000), because the largest gem is a $50,000
    ///   red diamond — i.e. that the jump IS a boss defeat.
    /// NO WITNESS: **no DuckTales level clear has ever been witnessed
    ///   here**, no level past the start level has been reached, and no
    ///   boss defeat has ever been witnessed on any game in this repo. The
    ///   whole argument is a false-positive rate asserted for an event with
    ///   zero observations, which is the same defect as Punch-Out's
    ///   "never-false-positive win flag" wearing different clothes.
    /// NOT AN ADDRESS: this is why the address-shaped sweeps missed it. The
    ///   semantics live in two dollar figures — the $1,000,000 boss treasure
    ///   and the $50,000 largest gem — so a `ram_mapping` audit could not see
    ///   it and `configs/ducktales.yaml` never carried it. Both figures are
    ///   game knowledge, not measurements. Paired with `TREASURE_CAP`.
    /// EARNS IT: claim a main treasure here and log the money field across
    ///   the pickup, together with the largest single gem observed.
    /// Behaviour unchanged; declared `WinWitness::Unwitnessed` in
    ///   `WIN_WITNESS_LEDGER`. The money FIELD itself ($0324..=$032A) is
    ///   measured and earned — what is unwitnessed is the threshold.
    win_treasure_value: u64,
    level_goal: u32,
    prev_x: u8,
    prev_money: u64,
    prev_hp: u8,
    levels_cleared: u32,
    cleared: bool,
    died: bool,
    first_step: bool,
}

impl DuckTalesReward {
    // Screen-relative X ($0008): RIGHT increments, LEFT decrements; wraps on
    // scroll. VERIFIED-LIVE. Weak local forward-progress nudge (non-linear game).
    const RAM_X: usize = 0x0008;
    // Hit points = the HUD hearts ($00DD): 3 at the Amazon start, rock-stable,
    // and equal to the on-screen heart count. VERIFIED-LIVE (value = hearts).
    const RAM_HP: usize = 0x00DD;
    // Current level index ($00F6): 0=Amazon 1=Transylvania 2=African Mines
    // 3=Himalayas 4=Moon. VERIFIED-LIVE (=0 in the Amazon; persists in play).
    const RAM_LEVEL: usize = 0x00F6;
    // Money HUD digit field: 7 tiles $0324..=$032A, most-significant first.
    // VERIFIED-LIVE ($0 -> $2000 on a gem, updated atomically in one frame).
    const RAM_MONEY: usize = 0x0324;
    const MONEY_LEN: usize = 7;
    // Reject screen-wrap / level-transition jumps in the X progress term.
    const MAX_FORWARD_DX: i32 = 32;
    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27) — sibling of
    ///   `win_treasure_value`; see that field's tag for the full case.
    /// ASSERTS: $50,000 is the largest single gem (a red diamond), so
    ///   capping the money-shaping delta there stops any pickup swamping
    ///   the level-clear bonus.
    /// NO WITNESS: the size of the largest gem is game knowledge; no gem
    ///   census has been taken here. Annotating only `win_treasure_value`
    ///   and leaving this untagged would be a half-fix — the two figures
    ///   are one claim, and the win argument ("a jump this large can ONLY
    ///   be a main treasure") is exactly the gap between them.
    /// EARNS IT: observe the money field across a range of pickups here and
    ///   record the largest single-step delta.
    /// Shaping only, and conservative in the safe direction: too low a cap
    ///   under-shapes, it cannot manufacture a win.
    const TREASURE_CAP: u64 = 50_000;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        forward_progress: f64,
        treasure_weight: f64,
        level_clear_bonus: f64,
        damage_penalty: f64,
        death_penalty: f64,
        survival_weight: f64,
        time_penalty: f64,
        win_treasure_value: u64,
        level_goal: u32,
    ) -> Self {
        Self {
            forward_progress,
            treasure_weight,
            level_clear_bonus,
            damage_penalty,
            death_penalty,
            survival_weight,
            time_penalty,
            win_treasure_value,
            level_goal,
            prev_x: 0,
            prev_money: 0,
            prev_hp: 0,
            levels_cleared: 0,
            cleared: false,
            died: false,
            first_step: true,
        }
    }

    pub fn reset(&mut self) {
        self.prev_x = 0;
        self.prev_money = 0;
        self.prev_hp = 0;
        self.levels_cleared = 0;
        self.cleared = false;
        self.died = false;
        self.first_step = true;
    }

    /// Money read from the 7-tile HUD digit field $0324..=$032A (verified
    /// live: $0 -> $2000 on a gem pickup, updated atomically in one frame).
    /// Digit tiles are the raw values 0-9; blank/leading tiles are 0x24 (36)
    /// and any non-digit is treated as 0. Max display is $9,999,999.
    fn read_money(ram: &[u8]) -> u64 {
        let mut v = 0u64;
        for a in Self::RAM_MONEY..(Self::RAM_MONEY + Self::MONEY_LEN) {
            let t = ram[a];
            v = v * 10 + if t <= 9 { t as u64 } else { 0 };
        }
        v
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let x = ram[Self::RAM_X];
        let hp = ram[Self::RAM_HP];
        let level = ram[Self::RAM_LEVEL];
        let money = Self::read_money(ram);

        if self.first_step {
            self.prev_x = x;
            self.prev_money = money;
            self.prev_hp = hp;
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        // Forward progress: reward only small rightward screen-X deltas.
        // $0008 is screen-relative and wraps on scroll, so a large jump
        // (wrap / level transition) is ignored; the game is non-linear so
        // this is a weak local nudge, not the main signal.
        let dx = x as i32 - self.prev_x as i32;
        if dx > 0 && dx <= Self::MAX_FORWARD_DX {
            acc.add("forward", self.forward_progress * dx as f64);
        }
        self.prev_x = x;

        // Treasure / money — positive deltas only, capped for shaping.
        let dm = money.saturating_sub(self.prev_money);
        if dm > 0 {
            let shaped = dm.min(Self::TREASURE_CAP) as f64;
            acc.add("treasure", self.treasure_weight * shaped);

            // Level clear = the boss's main treasure ($1,000,000) claimed in
            // a single pickup. The biggest gem is a $50,000 red diamond, so a
            // single-step jump this large can ONLY be a main treasure — i.e.
            // the level's boss was defeated. Per-step (not cumulative), so
            // gem-farming can never reach it. Latched once per episode.
            if !self.cleared && dm >= self.win_treasure_value {
                acc.add("level_clear", self.level_clear_bonus);
                self.levels_cleared += 1;
                self.cleared = true;
                done = true;
            }
        }
        self.prev_money = money;

        // Damage / death via HP ($00DD = the HUD hearts). A drop is damage;
        // reaching 0 from a positive value is death (single-life episode
        // convention). Skipped on the clear frame so a return-to-map screen
        // transition can never stack a spurious death onto a win.
        if !self.cleared {
            if !self.died && self.prev_hp > 0 && hp == 0 {
                acc.add("death", self.death_penalty);
                self.died = true;
                done = true;
            } else {
                let dhp = self.prev_hp as i32 - hp as i32;
                if dhp > 0 {
                    acc.add("damage", self.damage_penalty * dhp as f64);
                }
            }
        }
        self.prev_hp = hp;

        acc.add("survival", self.survival_weight);
        acc.add("time_penalty", self.time_penalty);

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("level_{:02}", level),
            breakdown_delta: acc.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        // UNCONFIRMED when true: `levels_cleared` only advances on a money
        // jump >= `win_treasure_value`, whose "can ONLY be a main treasure"
        // argument is UNWITNESSED-EXTERNAL — a false-positive rate asserted
        // for a boss defeat with zero observations here. Declared
        // `WinWitness::Unwitnessed` in `WIN_WITNESS_LEDGER`.
        self.levels_cleared >= self.level_goal
    }
}

// ============================================================
// Kid Icarus (NES, Nintendo, 1986) — vertical-scroll platformer
// ============================================================

#[derive(Clone)]
pub struct KidIcarusReward {
    // Weights
    score_weight: f64,
    health_delta_weight: f64,
    stage_cleared_bonus: f64,
    boss_damage_weight: f64,
    boss_killed_bonus: f64,
    death_penalty: f64,
    time_penalty: f64,
    // Opt-in vertical-climb shaping (like Tetris `board_shaping` /
    // BubbleBobble `enemy_count_addr`). DISABLED by default: no verified
    // vertical-scroll accumulator exists on this ROM. When enabled it
    // rewards positive deltas of the byte at `altitude_addr` (must be a
    // monotonic climb counter where larger = higher). altitude_addr == 0
    // (default) turns it off and its unverified address can never break
    // the core score/health/stage/boss signals.
    altitude_weight: f64,
    altitude_addr: usize,
    // State
    prev_score: u64,
    prev_health: u8,
    prev_stage: u8,
    start_stage: u8,
    prev_boss: u8,
    prev_altitude: i32,
    cleared_any: bool,
    boss_killed: bool,
    died: bool,
    first_step: bool,
}

impl KidIcarusReward {
    // VERIFIED-LIVE on this ROM from the Stage-1 start state:
    //   $00A6 reads 7 at spawn and decrements 7->6->..->0 as Pit takes
    //   damage ($0728 invincibility jumps to 127 and counts down on each
    //   hit); it reaches 0 on death (fall off the bottom or HP depleted).
    const RAM_HEALTH: usize = 0x00A6;
    // Score: 3-byte LITTLE-ENDIAN BINARY (NOT BCD). VERIFIED-LIVE: a kill
    // advanced $0131 0->100->200, then it wrapped to 44 with a carry of 1
    // into $0132 (= 300 total). Increases on enemy kills / heart pickups.
    const RAM_SCORE: [usize; 3] = [0x0131, 0x0132, 0x0133];
    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
    /// ASSERTS: stage index for vertical-scrolling levels, cited in-comment
    ///   to Data Crystal, plus — the part that fails the discriminant —
    ///   that a strict increase beyond the episode's start stage is "an
    ///   unambiguous stage clear (never a false positive)".
    /// NO WITNESS: no Kid Icarus stage clear has ever been witnessed here;
    ///   the 0->1 increment has never been reached under any play.
    /// THE POINT, and it is the structural finding of this pass:
    ///   `configs/kid_icarus.yaml` had ALREADY retracted that exact
    ///   sentence on 2026-08-27 — it quotes "an unambiguous stage clear
    ///   (never a false positive)" and rules that "a false-positive rate
    ///   cannot be known from zero observed increments, so that clause is
    ///   retracted." The retracted clause survived VERBATIM here, in the
    ///   layer that executes. A configs-only sweep moved the documentation
    ///   while the wiring stayed put, so the two layers disagreed in
    ///   writing. The clause is now retracted in both.
    /// THE NULL STANDS AND IS NOT A BREACH: held 0 across 300k+ frames and
    ///   did not change on death; reproduced by this pass at 0 across
    ///   15,000 random-action steps. A measurement of absence, correctly
    ///   reported. What is withdrawn is the false-positive RATE asserted on
    ///   top of it — unfalsified is not verified.
    /// EARNS IT: clear a stage here and log $0130 across the increment.
    /// Gates `stage_cleared` (300) and half of `episode_success()`, so
    ///   every clear this arm reports is UNCONFIRMED. Receipt:
    ///   `docs/receipts/purity/rust_unwitnessed_probe_2026-08-27.json`.
    const RAM_STAGE: usize = 0x0130;

    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27)
    /// ASSERTS: fortress boss health, cited in-comment to Data Crystal.
    /// NO WITNESS: **no Kid Icarus fortress has ever been reached here**,
    ///   and no boss defeat has ever been witnessed on any game in this
    ///   repo. MEASURED NULL: held 0 across 15,000 random-action steps
    ///   (consistent with the existing "reads 0 at Stage-1 spawn" note,
    ///   which stays — an honest null is not a breach).
    /// EARNS IT: reach a fortress boss here and log $006B across the fight.
    /// STILL LIVE: `boss_killed` is 500.0 and this is the other half of
    ///   `episode_success()`. The >0 -> 0 gate means it cannot latch from
    ///   the start state, which bounds the risk but does not earn the
    ///   identity. Receipt:
    ///   `docs/receipts/purity/rust_unwitnessed_probe_2026-08-27.json`.
    const RAM_BOSS: usize = 0x006B;

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        score_weight: f64,
        health_delta_weight: f64,
        stage_cleared_bonus: f64,
        boss_damage_weight: f64,
        boss_killed_bonus: f64,
        death_penalty: f64,
        time_penalty: f64,
        altitude_weight: f64,
        altitude_addr: usize,
    ) -> Self {
        Self {
            score_weight,
            health_delta_weight,
            stage_cleared_bonus,
            boss_damage_weight,
            boss_killed_bonus,
            death_penalty,
            time_penalty,
            altitude_weight,
            // Clamp to the 2 KB RAM range: an out-of-range address is treated
            // as disabled (0) rather than panicking on ram[addr] in compute().
            altitude_addr: if altitude_addr < 2048 { altitude_addr } else { 0 },
            prev_score: 0,
            prev_health: 7,
            prev_stage: 0,
            start_stage: 0,
            prev_boss: 0,
            prev_altitude: 0,
            cleared_any: false,
            boss_killed: false,
            died: false,
            first_step: true,
        }
    }

    pub fn reset(&mut self) {
        self.prev_score = 0;
        self.prev_health = 7;
        self.prev_stage = 0;
        self.start_stage = 0;
        self.prev_boss = 0;
        self.prev_altitude = 0;
        self.cleared_any = false;
        self.boss_killed = false;
        self.died = false;
        self.first_step = true;
    }

    /// Score is little-endian BINARY: addrs[0] least significant.
    fn read_score(ram: &[u8]) -> u64 {
        let mut val: u64 = 0;
        for (i, &a) in Self::RAM_SCORE.iter().enumerate() {
            val += (ram[a] as u64) << (8 * i as u64);
        }
        val
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let score = Self::read_score(ram);
        let health = ram[Self::RAM_HEALTH];
        let stage = ram[Self::RAM_STAGE];
        let boss = ram[Self::RAM_BOSS];
        let altitude = if self.altitude_addr != 0 {
            ram[self.altitude_addr] as i32
        } else {
            0
        };

        if self.first_step {
            self.prev_score = score;
            self.prev_health = health;
            self.prev_stage = stage;
            self.start_stage = stage;
            self.prev_boss = boss;
            self.prev_altitude = altitude;
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        // Combat / heart progress (kills climbing the tower). VERIFIED-LIVE.
        let score_delta = (score as i64 - self.prev_score as i64).max(0) as f64;
        acc.add("score", self.score_weight * score_delta);
        self.prev_score = score;

        // Opt-in vertical-climb shaping (disabled unless altitude_addr set).
        if self.altitude_addr != 0 {
            let dz = (altitude - self.prev_altitude).max(0) as f64;
            acc.add("altitude", self.altitude_weight * dz);
            self.prev_altitude = altitude;
        }

        // Damage penalty (HP lost). VERIFIED-LIVE.
        if health < self.prev_health {
            acc.add(
                "health_delta",
                self.health_delta_weight * (self.prev_health - health) as f64,
            );
        }
        self.prev_health = health;

        // Stage clear — the dominant vertical-progress milestone. $0130 only
        // increases on a real stage advance (verified stable otherwise), so
        // each increment is a cleared sub-stage; the latch requires advancing
        // strictly beyond the episode's start stage (safe under warm-starts).
        if stage > self.prev_stage {
            acc.add(
                "stage_cleared",
                self.stage_cleared_bonus * (stage - self.prev_stage) as f64,
            );
            if stage > self.start_stage {
                self.cleared_any = true;
            }
        }
        self.prev_stage = stage;

        // Fortress boss. boss_damage is dense per HP removed; boss_killed
        // latches the fortress clear. Gated on prev_boss > 0 so a spawn-time
        // 0 (no boss loaded) can never count as a kill.
        if boss < self.prev_boss && self.prev_boss > 0 {
            acc.add(
                "boss_damage",
                self.boss_damage_weight * (self.prev_boss - boss) as f64,
            );
        }
        if boss == 0 && self.prev_boss > 0 {
            acc.add("boss_killed", self.boss_killed_bonus);
            self.boss_killed = true;
        }
        self.prev_boss = boss;

        // Death: HP depleted OR fell off the bottom of the vertical scroll —
        // both drive $00A6 to 0 (VERIFIED-LIVE for HP depletion). One-shot.
        if !self.died && health == 0 {
            acc.add("death", self.death_penalty);
            self.died = true;
            done = true;
        }

        acc.add("time_penalty", self.time_penalty);

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("stage_{:02x}", stage),
            breakdown_delta: acc.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        // A Kid Icarus win is TAKEN to be clearing a stage ($0130 advanced
        // beyond the episode's start stage) OR defeating a fortress boss
        // ($006B >0 -> 0). Both are gated so they can never latch from the
        // start state, and the stage byte is measured stable (no drift, no
        // change on death) — but "so neither path can false-positive" is
        // RETRACTED: a false-positive rate cannot be known from zero observed
        // increments, and neither event has ever been witnessed here.
        //
        // UNCONFIRMED when true. Declared `WinWitness::Unwitnessed` in
        // `WIN_WITNESS_LEDGER`; see the tags on RAM_STAGE and RAM_BOSS.
        self.cleared_any || self.boss_killed
    }
}

// ============================================================
// Double Dragon (NES, Technos/Tradewest, 1988) — beat-'em-up, mission-clear win
// ============================================================
//
// All addresses VERIFIED-LIVE on the Double Dragon (USA) dump (md5 79aa8195…,
// MMC1 / mapper 1) from the mashed Mode-A 1P Mission-1 start (title sequence
// NOOP~120, SELECT~6, NOOP~20, START~8, NOOP~1000 — the generic masher fails;
// SELECT arms the mode menu, START alone at the title does nothing), driving
// the emulator with real inputs:
//   $03B4 player health — 64 full; ROCK-STEADY during safe walking, drops ONLY
//                         in combat, hits 0 exactly at death, and drives the
//                         on-screen bar tiles at $0469+. Cross-sourced:
//                         GameHacking "player energy" = address 948 = $03B4.
//   $0043 lives         — starts 2 (Mode A). Counts DOWN per death 2->1->0
//                         (each respawn refills health to 64, x to 72); the
//                         death AT zero wraps 0->255 = GAME OVER. Cross-sourced:
//                         retro data.json addr 67, GameFAQs "$0043".
//   $005A player x       — 72 start; +RIGHT / -LEFT; saturates ~234 at a
//                         camera-locked enemy gate (mirror $037E).
//   $0042 heart-progress — rises per ENEMY DEFEATED (0 while passive, 1..2 as
//                         kills land); fills a heart then bumps $0040. The
//                         camera stays locked until the wave is cleared, so
//                         this is the dense, NON-FARMABLE gate-progression key.
//   $0040 hearts        — heart count / move unlock; bumps when $0042 fills.
//                         Cross-sourced: GG "Start With All Hearts 0040:07".
//   $0044-$0046 score   — little-endian; rises only when a strike lands.
//                         Cross-sourced: retro data.json addr 68 type <d3.
//   $0030 mission/scene  — MEASURED constant (=1) through ALL of Mission 1
//   [win key]             incl. combat + two deaths; transitions 0->1 at
//                         Mission-1 start. That null is honest and stays.
//                         PURITY: UNWITNESSED-EXTERNAL (2026-08-27) for the
//                         INCREMENT. Its increment could not be observed
//                         (clearing Mission 1 needs real combat, out of a
//                         scripted probe's reach), so the mission-CLEAR
//                         increment is cross-sourced-by-structure — and **no
//                         Double Dragon mission clear has ever been witnessed
//                         here**, so nothing about the increment could have
//                         been measured here. RETRACTED: "it never
//                         false-positives on score/motion/damage, and if
//                         $0030 is not the counter the win simply never fires
//                         (safe under-trigger)". `configs/double_dragon.yaml`
//                         had already retracted the equivalent sentence
//                         ("never a false positive; if wrong, it simply never
//                         fires") and noted that this key "hard-defaults to
//                         48 = 0x0030 in nes_core/src/rewards.rs, so this key
//                         is documentation, not the wiring" — the wiring kept
//                         carrying the retracted claim until now. Sharpened by
//                         the ledger: this profile's banked `sol_000` is a
//                         WITHDRAWN FALSE POSITIVE (`start_wd []`,
//                         `clear_wd []`, fired by the confluence detector with
//                         no independent witness), so it has already produced
//                         a fake clear once. EARNS IT: clear Mission 1 here
//                         and log $0030 across the increment. Still a
//                         parameter (mission_addr) so a verified address can
//                         replace it without a recompile.
//   $03B2 coarse-scroll  — advances in steps as the world scrolls (opt-in
//                         cross-section progress, section_scale; default off
//                         because it jitters under the combat-lock).
// Health is counted on DECREASES only (respawn/section refills never score);
// forward progress is a per-section high-water (knockback/backtracking can't be
// farmed); each life lost is penalized but only GAME OVER ends the episode; and
// the mission-clear bonus dominates every shaping term.

#[derive(Clone)]
pub struct DoubleDragonReward {
    // Weights
    forward_weight: f64,
    enemy_defeat: f64,
    heart_earned: f64,
    score_weight: f64,
    health_penalty: f64,
    death_penalty: f64,
    mission_clear_bonus: f64,
    time_penalty: f64,
    section_scale: f64,
    /// PURITY: UNWITNESSED-EXTERNAL (2026-08-27) — see the `$0030` entry in
    /// this arm's header for the full case.
    /// ASSERTS: the byte this points at is the mission/scene counter, and
    ///   an INCREASE of it is a mission clear.
    /// NO WITNESS: no Double Dragon mission clear has ever been witnessed
    ///   here, and the increment could not be driven even under a
    ///   purpose-built probe. Nominally a parameter, but it HARD-DEFAULTS
    ///   to 48 = $0030 in `build_reward`, which is why
    ///   `configs/double_dragon.yaml` records that its own `mission` key
    ///   "is documentation, not the wiring" — **this field is the wiring**,
    ///   and it kept the retracted "never a false positive" claim after the
    ///   config gave it up. Sharpened by the ledger: this profile's banked
    ///   `sol_000` is a withdrawn false positive.
    /// EARNS IT: clear Mission 1 here and log the byte across the increment.
    /// It is the sole path into `mission_cleared`, i.e. into
    ///   `episode_success()`.
    mission_addr: usize,
    // State
    prev_hp: i32,
    prev_lives: u8,
    prev_hprog: u8,
    prev_hearts: u8,
    prev_score: u64,
    max_x: i32,
    prev_section: i32,
    start_mission: u8,
    mission_cleared: bool,
    game_over: bool,
    first_step: bool,
}

impl DoubleDragonReward {
    const RAM_HEALTH: usize = 0x03B4; // player life bar, 0..64 (VERIFIED-LIVE + GameHacking addr 948)
    const RAM_LIVES: usize = 0x0043; // lives; 2 start, counts down, 0->255 = game over
    const RAM_PLAYER_X: usize = 0x005A; // player screen-x, 72 start (mirror $037E)
    const RAM_HEART_PROGRESS: usize = 0x0042; // rises per enemy defeated
    const RAM_HEARTS: usize = 0x0040; // heart count (move unlock)
    const RAM_SCORE: [usize; 3] = [0x0044, 0x0045, 0x0046]; // little-endian score
    const RAM_SCROLL_COARSE: usize = 0x03B2; // coarse world-scroll / screen column
    const GAME_OVER_MIN: u8 = 200; // lives wraps to 255 on the death at 0 life
    const SECTION_RESET_DX: i32 = 48; // x drop this big = section reload / respawn

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        forward_weight: f64,
        enemy_defeat: f64,
        heart_earned: f64,
        score_weight: f64,
        health_penalty: f64,
        death_penalty: f64,
        mission_clear_bonus: f64,
        time_penalty: f64,
        mission_addr: usize,
        section_scale: f64,
    ) -> Self {
        Self {
            forward_weight,
            enemy_defeat,
            heart_earned,
            score_weight,
            health_penalty,
            death_penalty,
            mission_clear_bonus,
            time_penalty,
            section_scale,
            mission_addr,
            prev_hp: 0,
            prev_lives: 0,
            prev_hprog: 0,
            prev_hearts: 0,
            prev_score: 0,
            max_x: 0,
            prev_section: 0,
            start_mission: 0,
            mission_cleared: false,
            game_over: false,
            first_step: true,
        }
    }

    pub fn reset(&mut self) {
        self.prev_hp = 0;
        self.prev_lives = 0;
        self.prev_hprog = 0;
        self.prev_hearts = 0;
        self.prev_score = 0;
        self.max_x = 0;
        self.prev_section = 0;
        self.start_mission = 0;
        self.mission_cleared = false;
        self.game_over = false;
        self.first_step = true;
    }

    /// Little-endian score at $0044-$0046. Only positive deltas are used (a
    /// strike-landed counter), so the exact encoding is not load-bearing.
    fn read_score(ram: &[u8]) -> u64 {
        (ram[Self::RAM_SCORE[0]] as u64)
            + ((ram[Self::RAM_SCORE[1]] as u64) << 8)
            + ((ram[Self::RAM_SCORE[2]] as u64) << 16)
    }

    pub fn compute(&mut self, ram: &[u8], _action: u8, want_breakdown: bool) -> RewardOutput {
        let hp = ram[Self::RAM_HEALTH] as i32;
        let lives = ram[Self::RAM_LIVES];
        let x = ram[Self::RAM_PLAYER_X] as i32;
        let hprog = ram[Self::RAM_HEART_PROGRESS];
        let hearts = ram[Self::RAM_HEARTS];
        let score = Self::read_score(ram);
        let section = ram[Self::RAM_SCROLL_COARSE] as i32;
        let mission = if self.mission_addr < ram.len() {
            ram[self.mission_addr]
        } else {
            0
        };

        if self.first_step {
            self.prev_hp = hp;
            self.prev_lives = lives;
            self.prev_hprog = hprog;
            self.prev_hearts = hearts;
            self.prev_score = score;
            self.max_x = x;
            self.prev_section = section;
            self.start_mission = mission;
            self.first_step = false;
        }

        let mut acc = RewardAccum::new(want_breakdown);
        let mut done = false;

        // Forward progress: reward new rightward high-water. A big backward jump
        // (x drops past SECTION_RESET_DX) is a section reload / respawn, so reset
        // the water there; small knockback never resets it, so backtracking and
        // getting-hit-bounces can't be farmed.
        if x + Self::SECTION_RESET_DX < self.max_x {
            self.max_x = x;
        }
        let fwd = (x - self.max_x).max(0) as f64;
        acc.add("forward", self.forward_weight * fwd);
        if x > self.max_x {
            self.max_x = x;
        }

        // Enemies defeated — heart-progress ($0042) rises per enemy killed and
        // the camera stays locked until the wave is cleared, so this is the
        // dense, NON-FARMABLE gate-progression signal. Reward INCREASES only
        // (the fill-to-heart reset is a decrease and is ignored; the heart bump
        // is captured below).
        let dkill = hprog.saturating_sub(self.prev_hprog);
        if dkill > 0 {
            acc.add("enemy_defeat", self.enemy_defeat * dkill as f64);
        }
        self.prev_hprog = hprog;

        // Heart earned ($0040) — a full heart-progress cycle unlocks a move.
        if hearts > self.prev_hearts {
            acc.add(
                "heart_earned",
                self.heart_earned * (hearts - self.prev_hearts) as f64,
            );
        }
        self.prev_hearts = hearts;

        // Score delta — minor shaping; only rises when a strike lands.
        acc.add(
            "score",
            self.score_weight * (score as i64 - self.prev_score as i64).max(0) as f64,
        );
        self.prev_score = score;

        // Health lost ($03B4) — penalize DECREASES only, so the respawn/section
        // refill (an increase) never scores.
        let dmg = (self.prev_hp - hp).max(0) as f64;
        acc.add("health_loss", self.health_penalty * dmg);
        self.prev_hp = hp;

        // Optional cross-section coarse-scroll progress ($03B2), high-water. OFF
        // by default (section_scale 0) because the byte jitters under the
        // combat-lock; a verified screen-high byte can arm it later.
        if self.section_scale != 0.0 {
            if section + Self::SECTION_RESET_DX < self.prev_section {
                self.prev_section = section;
            }
            let ds = (section - self.prev_section).max(0) as f64;
            acc.add("section", self.section_scale * ds);
            if section > self.prev_section {
                self.prev_section = section;
            }
        }

        acc.add("time_penalty", self.time_penalty);

        // Death / game-over. Lives ($0043) start at 2 and count DOWN per death
        // (2->1->0), respawning each time; the death AT zero wraps 0->255 = GAME
        // OVER. Penalize each life lost; end the episode only on game over. A
        // legitimate extra-life pickup (lives increases but stays < 200) is
        // neither a death nor a game over.
        let life_lost = lives < self.prev_lives;
        let game_over = lives >= Self::GAME_OVER_MIN && self.prev_lives < Self::GAME_OVER_MIN;
        if life_lost || game_over {
            acc.add("death", self.death_penalty);
        }
        if game_over && !self.game_over {
            self.game_over = true;
            done = true;
        }
        self.prev_lives = lives;

        // WIN — mission cleared. The mission/scene counter ($0030) is MEASURED
        // stable through an entire mission (constant across combat + deaths),
        // and an INCREASE is TAKEN to mark a mission clear. RETRACTED: "and
        // never false-positives on score / motion / damage" — the increment
        // has never been observed here, so a false-positive rate cannot be
        // known from it (see the $0030 entry in this arm's header). Latch +
        // end the episode. Guarded to lives < GAME_OVER_MIN so a game-over
        // frame can never masquerade as a clear.
        if !self.mission_cleared && mission > self.start_mission && lives < Self::GAME_OVER_MIN {
            acc.add("mission_clear", self.mission_clear_bonus);
            self.mission_cleared = true;
            done = true;
        }

        RewardOutput {
            reward: acc.total,
            done,
            level_id: format!("mission_{:02}", mission),
            breakdown_delta: acc.breakdown,
        }
    }

    pub fn episode_success(&self) -> bool {
        // UNCONFIRMED when true: `mission_cleared` can only be set by an
        // increase of the byte at `mission_addr` (default $0030), whose
        // INCREMENT is UNWITNESSED-EXTERNAL — never observed here, and the
        // "safe under-trigger / never false-positives" defence is retracted.
        // This profile's banked `sol_000` is already a withdrawn false
        // positive. Declared `WinWitness::Unwitnessed` in
        // `WIN_WITNESS_LEDGER`.
        self.mission_cleared
    }
}

fn w(weights: &HashMap<String, f64>, key: &str, default: f64) -> f64 {
    weights.get(key).copied().unwrap_or(default)
}

/// Every reward arm a profile may declare through its top-level
/// `reward_id` key. This table is the complete selector set: an id
/// outside it yields `None`, which the Python boundary turns into a
/// loud `ValueError` rather than a silent downgrade to `generic`.
///
/// Exported to Python as `nes_core.reward_ids()` so the roster lint
/// derives its valid-id set from the code instead of a second copy.
pub const REWARD_IDS: &[&str] = &[
    "generic",
    "mario",
    "zelda",
    "contra",
    "mega_man",
    "castlevania",
    "metroid",
    "tetris",
    "bubble_bobble",
    "punch_out",
    "kung_fu",
    "gradius",
    "excitebike",
    "ghosts",
    "ducktales",
    "kid_icarus",
    "double_dragon",
];

/// How much this repository actually knows about the event a reward arm's
/// `episode_success()` reports.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WinWitness {
    /// The success event has been WITNESSED here, with a receipt anybody
    /// can open. A reported success means what it says.
    Witnessed,
    /// `episode_success()` can return true, but only through semantics
    /// tied to an event NOBODY HERE HAS EVER SEEN. A reported success is
    /// UNCONFIRMED — it may be real, and it may be the predicate misfiring
    /// on a byte whose meaning was imported rather than measured.
    Unwitnessed,
    /// `episode_success()` cannot return true at all under the shipped
    /// factory defaults — a hard `false`, or a sentinel that gates the
    /// only path (Contra's `clear_screen == 255`, Gradius's
    /// `stage_addr == 0`). Nothing to disclose because nothing can fire.
    Disarmed,
}

/// One row of the win-witness ledger.
pub struct WinWitnessRow {
    /// The canonical `reward_id` (as it appears in [`REWARD_IDS`]).
    pub reward_id: &'static str,
    pub status: WinWitness,
    /// What `episode_success()` actually keys on.
    pub predicate: &'static str,
    /// For `Witnessed`: the receipt. For `Unwitnessed`: the event with no
    /// witness here, and the null that establishes it where one is
    /// measured. For `Disarmed`: what holds it shut.
    pub basis: &'static str,
}

/// **Every reward arm, classified by whether its success event has ever
/// been witnessed in this repository.**
///
/// This table is DATA. Nothing in the reward path reads it, so a row here
/// changes no arithmetic, no episode boundary and no banked run — that is
/// deliberate. Its job is that a success reported by an arm resting on
/// semantics nobody here has ever observed cannot be reported SILENTLY:
/// `win_witness(reward_id)` answers, for any arm, whether a reported
/// success is confirmed by a witness or is UNCONFIRMED.
///
/// The table is TOTAL over [`REWARD_IDS`] and `rewards_ledger_is_total`
/// enforces it, so adding a reward arm forces a classification rather
/// than defaulting into silence. `unwitnessed_arms_can_actually_report_
/// success` drives each `Unwitnessed` arm to a reported success on
/// synthetic RAM, and `disarmed_arms_cannot_report_success` proves each
/// `Disarmed` arm cannot — so neither label can rot into a decoration
/// that describes nothing.
///
/// Exported to Python as `nes_core.win_witness_ledger()`.
///
/// The witness ledger itself (which games have a witnessed clear) is
/// established in `docs/research/UNWITNESSED_SEMANTICS_2026-08-27.md`.
/// **No boss defeat has ever been witnessed here, on any game.**
pub const WIN_WITNESS_LEDGER: &[WinWitnessRow] = &[
    WinWitnessRow {
        reward_id: "mario",
        status: WinWitness::Witnessed,
        predicate: "cleared_any — flagpole ($001D float_state == 3) or an x-4 castle clear",
        basis: "all 32 levels cleared on ONE cold-boot tape, state_loads=0, \
                ending frame rendered. The most-witnessed predicate here.",
    },
    WinWitnessRow {
        reward_id: "excitebike",
        status: WinWitness::Witnessed,
        predicate: "finished — $03A4 track section reaching FINAL_SECTION (3)",
        basis: "1144-action power-on tape with a rendered FINISH frame; the \
                section chain 0->1->2->3 was observed, so FINAL_SECTION fired.",
    },
    WinWitnessRow {
        reward_id: "bubble_bobble",
        status: WinWitness::Witnessed,
        predicate: "rounds_cleared >= round_goal — increases of the $0401 round byte",
        basis: "rounds 1->99 chained, each entrance minted from the prior \
                clear. NOTE: the ROUND CLEAR is witnessed; Bubble Bobble's \
                BOSS is explicitly falsified (12 banked states x 6 arms; \
                $0496 stayed 7) and no boss term keys this predicate.",
    },
    WinWitnessRow {
        reward_id: "tetris",
        status: WinWitness::Witnessed,
        predicate: "goal_reached — max_lines >= line_goal, or a level-up past start_level",
        basis: "pre-registered byte_change with a rendered LINES-000/SUCCESS \
                frame; line/level bytes are measured, not cited.",
    },
    WinWitnessRow {
        reward_id: "zelda",
        status: WinWitness::Unwitnessed,
        predicate: "won — $0672 LastBossDefeated going nonzero, or $0609 == SONG_ENDING (0x10)",
        basis: "Ganon has never been defeated here and the ending has never \
                played: every Zelda solutions/ directory across 8 run trees \
                holds 0 files. $0672 is sourced in-code to the aldonunez \
                disassembly. MEASURED NULL on $0609 from the training start \
                state: held 1 across 600 NOOP and 60,000 random-action steps \
                — 0 frames == 0x10, 0 frames with bit 0x02 set.",
    },
    WinWitnessRow {
        reward_id: "castlevania",
        status: WinWitness::Unwitnessed,
        predicate: "completed — $01A9 boss health falling >0 -> 0 WHILE $0028 == DRACULA_STAGE (0x12)",
        basis: "no Castlevania boss fight has ever been witnessed here and no \
                Dracula state is reachable. The STAGE CHAIN is witnessed \
                ($0028 0->1->2->3 across five run trees) but the WIN is not: \
                $01A9 is sourced to Data Crystal + tasvideos, and 0x12 is \
                justified by quoting the ROM's own disassembled `cmp #$12`.",
    },
    WinWitnessRow {
        reward_id: "metroid",
        status: WinWitness::Unwitnessed,
        predicate: "won — $007A ending-message or $007B credits flag reading 1, after \
                    the $0098/$0099 Mother-Brain chain",
        basis: "Mother Brain has never been reached here. MEASURED NULL: \
                $0098, $0099, $007A and $007B each held 0 across 15,000 \
                random-action steps from the shipped start state. The block \
                self-declares its fight/ending values as \"from the \
                disassembly + Data Crystal, NOT yet fight-verified\".",
    },
    WinWitnessRow {
        reward_id: "punch_out",
        status: WinWitness::Unwitnessed,
        predicate: "won — $0001 rising above its first-step value",
        basis: "NO Punch-Out bout win has ever been witnessed here. \
                runs/fight_gate/smoke/solutions/ holds 0 files; \
                archive.stats.json best_score is 81 against a 96 cap. \
                FALSIFIER on the win latch itself: from the archived \
                knockdown state (opp_hp=0, opp_down=1) a pure-NOOP \
                continuation refills opp_hp 0->96 at step 120 while $0001 \
                stays constant 0 \
                (runs/clear_gap/punchout/s8_remeasure_verdict.json).",
    },
    WinWitnessRow {
        reward_id: "kung_fu",
        status: WinWitness::Unwitnessed,
        predicate: "floors_cleared >= floor_goal — increases of the $0058 floor byte",
        basis: "no Kung Fu floor clear has ever been witnessed here. \
                MEASURED NULL, and an exact one: runs/clear_census/kungfu/\
                s7_verdict.json records $0058 == 0 in 32 of 32 banked cells \
                across ~719,500 steps, disposition NOT_WITNESSABLE_FROM_HERE.",
    },
    WinWitnessRow {
        reward_id: "ducktales",
        status: WinWitness::Unwitnessed,
        predicate: "levels_cleared >= level_goal — a single-step money jump >= win_treasure_value",
        basis: "no DuckTales level clear has ever been witnessed here and no \
                level past the start level has been reached — DuckTales is on \
                the NO-WITNESSED-CLEAR side of the ledger in \
                docs/research/UNWITNESSED_SEMANTICS_2026-08-27.md, and its \
                solutions/ trees hold no clear tape. The predicate is not an \
                address at all: it is the game-knowledge pair $1,000,000 boss \
                treasure vs $50,000 largest gem, encoded as two dollar \
                figures, which is why address-shaped sweeps missed it.",
    },
    WinWitnessRow {
        reward_id: "kid_icarus",
        status: WinWitness::Unwitnessed,
        predicate: "cleared_any || boss_killed — $0130 rising past the start stage, \
                    or $006B falling >0 -> 0",
        basis: "no Kid Icarus stage clear or fortress-boss kill has ever been \
                witnessed here. MEASURED NULL: $0130 and $006B each held 0 \
                across 15,000 random-action steps (and $0130 across 300k+ \
                frames in the earlier pass). Both addresses are cited to Data \
                Crystal in code.",
    },
    WinWitnessRow {
        reward_id: "double_dragon",
        status: WinWitness::Unwitnessed,
        predicate: "mission_cleared — an increase of the byte at mission_addr (default $0030)",
        basis: "no Double Dragon mission clear has ever been witnessed here \
                (see the witness ledger in \
                docs/research/UNWITNESSED_SEMANTICS_2026-08-27.md); the \
                INCREMENT was never observed even under a purpose-built \
                probe. Sharpened by the ledger: this profile's banked \
                sol_000 is a WITHDRAWN FALSE POSITIVE (start_wd [] and \
                clear_wd [], fired by the confluence detector with no \
                independent witness), so it has already produced a fake clear.",
    },
    WinWitnessRow {
        reward_id: "ghosts",
        status: WinWitness::Unwitnessed,
        predicate: "cleared — Path A (a verified stage byte, DISABLED) or Path B \
                    (max_world_x >= clear_min_progress then a collapse below reset_threshold)",
        basis: "no Ghosts'n Goblins stage clear has ever been witnessed here \
                (see the witness ledger in \
                docs/research/UNWITNESSED_SEMANTICS_2026-08-27.md; its \
                solutions/ trees hold no clear tape). \
                Unlike the rest of this group the live path is POSITIONAL, \
                not a RAM identity claim — Path A's stage byte is correctly \
                disabled, and the address block ($0715/$0028/$0585) is \
                earned. What is unwitnessed is the inference that a deep-x \
                run followed by a collapse to ~0 IS a stage clear; no such \
                transition has been seen on this ROM to calibrate it.",
    },
    WinWitnessRow {
        reward_id: "generic",
        status: WinWitness::Disarmed,
        predicate: "hard `false` — the arm has no notion of winning at all",
        basis: "the generic fallback has no game-specific notion of winning \
                and must not claim one. The old `total > 0.0` was trivially \
                true, so it reported success at step 1 for every game.",
    },
    WinWitnessRow {
        reward_id: "mega_man",
        status: WinWitness::Disarmed,
        predicate: "hard `false` — held shut in code, not by a sentinel",
        basis: "`boss_killed` latches on ANY $06C1 meter reaching 0, which \
                wildly overstates \"beat Mega Man\", so episode_success is \
                held false deliberately. NOTE: that disarms the WIN only — \
                boss_damage 5.0 / boss_killed 75.0 remain live SHAPING on an \
                unwitnessed identity. See RAM_BOSS_HEALTH's tag.",
    },
    WinWitnessRow {
        reward_id: "contra",
        status: WinWitness::Disarmed,
        predicate: "completed — screen >= clear_screen, gated on `clear_screen != 255`",
        basis: "clear_screen defaults to the 255 = DISABLED sentinel, so the \
                win cannot fire until a real stage-end screen is measured \
                from a telemetry run. The model the rest of this file should \
                copy. (Contra's stage-boss kill is separately FALSIFIED: \
                81,244 alive steps, 830 zero-hits, 0/15 sustaining >=20 zero \
                steps — the joint-zero is a live-suppression multiplexing \
                read, not a kill.)",
    },
    WinWitnessRow {
        reward_id: "gradius",
        status: WinWitness::Disarmed,
        predicate: "stages_cleared >= 1 — increases of the byte at stage_addr",
        basis: "stage_addr defaults to 0 = DISABLED. Every stable-looking \
                zero-page candidate proved to change mid-stage under live \
                probing, so NO byte is trustworthy as the stage index yet and \
                the block says so.",
    },
];

/// How much this repo knows about the success event `reward_id` reports.
///
/// Returns `None` for an id outside [`REWARD_IDS`] — which
/// `build_reward` also rejects, so an unknown id never reaches a
/// classification silently.
pub fn win_witness(reward_id: &str) -> Option<&'static WinWitnessRow> {
    let id = normalise_reward_id(reward_id);
    WIN_WITNESS_LEDGER.iter().find(|r| r.reward_id == id)
}

/// Canonicalise a declared id before lookup: trim, lowercase, and fold
/// `-` / ` ` to `_`. So `"Kung Fu"`, `"kung-fu"` and `"kung_fu"` all
/// resolve to the same arm.
pub fn normalise_reward_id(id: &str) -> String {
    id.trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if c == '-' || c == ' ' { '_' } else { c })
        .collect()
}

/// Build the reward arm a profile explicitly declared.
///
/// Takes the profile's `reward_id`, NEVER its display name. The display
/// name is not a parameter of this function, so selecting a reward by
/// matching on it is structurally impossible here — that is the point.
/// Substring dispatch on `name` previously handed Zelda's quarantined
/// win predicate to any profile whose title contained "Zelda" (including
/// configs/legend_of_zelda.yaml, which declares no reward at all) while
/// withholding Mario's reward from configs/smb_4_4_micro.yaml, whose
/// title does not contain "mario". The name is not a usable selector in
/// either direction.
///
/// Returns `None` for an id outside `REWARD_IDS`. Callers must surface
/// that as an error; falling back to `generic` would recreate the silent
/// downgrade this change exists to remove.
pub fn build_reward(reward_id: &str, weights: &HashMap<String, f64>) -> Option<Reward> {
    let id = normalise_reward_id(reward_id);
    match id.as_str() {
        "mario" => {
            Some(Reward::Mario(MarioReward::new(
                w(weights, "forward_progress", 1.0),
                w(weights, "score_delta", 0.025),
                w(weights, "death_penalty", -15.0),
                w(weights, "completion_bonus", 100.0),
                w(weights, "time_penalty", -0.01),
                // Dense progress checkpoints (default off for back-compat —
                // tile-mode profiles set 1.0 to enable).
                w(weights, "checkpoint_scale", 0.0),
                // Air bonus: per-step reward when airborne AND vel_x>0.
                // 0.0 (default) preserves existing behavior. tile-mode
                // profiles can opt in (~0.5-1.0) to give PPO direct
                // gradient on jump-while-running, addressing the
                // observed "stuck before staircase" failure mode.
                w(weights, "air_bonus", 0.0),
                // Death-cause differentiation (both default 0 = back-
                // compat). Negative values strengthen the death signal
                // for the specific failure mode; e.g. pit_fall_extra
                // -15 doubles the penalty for falling vs running into
                // an enemy, teaching PPO to commit to jumps earlier.
                w(weights, "pit_fall_extra", 0.0),
                w(weights, "enemy_death_extra", 0.0),
                // Periodic survival bonus — defaults disabled.
                w(weights, "survival_bonus", 0.0),
                w(weights, "survival_block_steps", 150.0) as u32,
                // Jump-clear bonus — defaults disabled. Fires when Mario
                // lands at least min_dx X-units past the takeoff point.
                w(weights, "jump_clear_bonus", 0.0),
                w(weights, "jump_clear_min_dx", 16.0) as u32,
            )))
        }
        "zelda" => {
            Some(Reward::Zelda(ZeldaReward::new(
                w(weights, "exploration_bonus", 20.0),
                w(weights, "rupee_collected", 2.0),
                w(weights, "heart_container", 30.0),
                w(weights, "heart_recovery", 5.0),
                w(weights, "triforce_piece", 50.0),
                w(weights, "damage_taken", -5.0),
                w(weights, "death_penalty", -20.0),
                w(weights, "time_penalty", -0.001),
                w(weights, "motion", 0.0),
                w(weights, "stagnation", -0.05),
                w(weights, "stagnation_window", 30.0) as usize,
                w(weights, "wall_bump", -0.5),
                w(weights, "enemy_kill", 3.0),
                w(weights, "dungeon_enter", 15.0),
                w(weights, "new_item", 25.0),
                w(weights, "item_tier_upgrade", 15.0),
                w(weights, "first_sword", 100.0),
                w(weights, "key_collected", 10.0),
                w(weights, "magic_key", 30.0),
                w(weights, "map_compass", 8.0),
                w(weights, "item_used", 3.0),
                w(weights, "item_cycle", 0.5),
                w(weights, "activity_timeout_steps", 120.0) as usize,
                // Win-chain milestones. Defaults dwarf the exploration bonus
                // (128 screens x 50 = 6400) so reaching Ganon strictly dominates
                // map-wandering: all-fragments 3000, Level-9 entry 5000, Ganon
                // fight 5000, the win 20000. Tunable per profile.
                w(weights, "all_fragments", 3000.0),
                w(weights, "level9_enter", 5000.0),
                w(weights, "ganon_reached", 5000.0),
                w(weights, "win_bonus", 20000.0),
            )))
        }
        "contra" => {
            Some(Reward::Contra(ContraReward::new(
                w(weights, "forward_progress", 0.5),
                w(weights, "score_delta", 0.01),
                w(weights, "weapon_upgrade", 5.0),
                w(weights, "death_penalty", -25.0),
                w(weights, "time_penalty", -0.005),
                w(weights, "screen_progress_bonus", 0.0),
                w(weights, "completion_bonus", 0.0),
                w(weights, "clear_screen", 255.0) as u8,
            )))
        }
        "mega_man" => {
            Some(Reward::MegaMan(MegaManReward::new(
                w(weights, "forward_progress", 0.1),
                w(weights, "health_delta", -2.0),
                w(weights, "boss_damage", 5.0),
                w(weights, "boss_killed", 75.0),
                w(weights, "death_penalty", -30.0),
                w(weights, "time_penalty", -0.002),
            )))
        }
        "castlevania" => {
            Some(Reward::Castlevania(CastlevaniaReward::new(
                w(weights, "forward_progress", 0.5),
                w(weights, "health_delta", -1.5),
                w(weights, "heart_collected", 0.5),
                w(weights, "boss_damage", 3.0),
                w(weights, "boss_killed", 50.0),
                w(weights, "stage_cleared", 100.0),
                w(weights, "death_penalty", -25.0),
                w(weights, "time_penalty", -0.005),
            )))
        }
        "metroid" => {
            Some(Reward::Metroid(MetroidReward::new(
                w(weights, "exploration_bonus", 8.0),
                w(weights, "missile_collected", 3.0),
                w(weights, "energy_tank", 200.0),   // filled-tank milestone (accessible)
                w(weights, "new_item", 30.0),       // unused: item flags are WRAM-only
                w(weights, "boss_damage", 20.0),    // per Mother-Brain hit
                w(weights, "boss_killed", 5000.0),  // TERMINAL win (MB dead + escaped)
                w(weights, "health_delta", -1.0),
                w(weights, "death_penalty", -25.0),
                w(weights, "time_penalty", -0.002),
            )))
        }
        "tetris" => {
            Some(Reward::Tetris(TetrisReward::new(
                w(weights, "line_clear_bonus", 100.0),
                w(weights, "score_delta", 0.1),
                w(weights, "top_out_penalty", -50.0),
                w(weights, "height_penalty", -0.5),
                w(weights, "hole_penalty", -2.0),
                w(weights, "survival_weight", 0.01),
                w(weights, "time_penalty", -0.001),
                w(weights, "line_goal", 10.0) as u32,
                // Board shaping (aggregate height / holes) is opt-in like Mario's
                // checkpoint_scale — 0.0 disables it (and its unverified
                // EMPTY_CELL sentinel). Profiles set 1.0 to enable.
                w(weights, "board_shaping", 0.0),
            )))
        }
        "bubble_bobble" => {
            Some(Reward::BubbleBobble(BubbleBobbleReward::new(
                w(weights, "round_clear_bonus", 200.0),
                w(weights, "score_delta", 0.05),
                w(weights, "enemy_defeat", 10.0),
                w(weights, "death_penalty", -25.0),
                w(weights, "survival_weight", 0.01),
                w(weights, "time_penalty", -0.002),
                w(weights, "round_goal", 1.0) as u8,
                // 0 = enemy-count shaping DISABLED until a verified address exists.
                w(weights, "enemy_count_addr", 0.0) as usize,
            )))
        }
        // "punch-out" only (NOT bare "punch"): the library also ships "Power Punch
        // II", whose RAM layout differs — it must fall through to Generic.
        "punch_out" => {
            Some(Reward::PunchOut(PunchOutReward::new(
                w(weights, "opp_damage", 0.5), // per opp-HP unit lost (landed punches)
                w(weights, "knockdown_bonus", 25.0), // each opponent knockdown
                w(weights, "star_bonus", 2.0), // each star banked (clean counter)
                w(weights, "mac_damage", -0.3), // per Mac-HP unit lost
                w(weights, "mac_knockdown", -20.0), // each knockdown Mac takes
                w(weights, "win_bonus", 500.0), // TERMINAL: match won (dominates shaping)
                w(weights, "loss_penalty", -50.0), // TERMINAL: Mac TKO'd (losses++)
                w(weights, "time_penalty", -0.002),
            )))
        }
        "kung_fu" => {
            Some(Reward::KungFu(KungFuReward::new(
                w(weights, "forward_progress", 0.05),
                w(weights, "score_delta", 0.05),
                w(weights, "floor_clear_bonus", 500.0),
                w(weights, "game_clear_bonus", 5000.0),
                // Boss-HP shaping OFF by default: $04A5 is cross-sourced but was
                // never seen behaving as boss HP in live play (idles at 0x30, only
                // 0 on the death reset). Set >0 once verified to add per-hit boss
                // shaping (guarded against the death-frame reset in compute()).
                w(weights, "boss_damage", 0.0),
                w(weights, "health_penalty", -0.05),
                w(weights, "death_penalty", -25.0),
                w(weights, "time_penalty", -0.005),
                w(weights, "survival_weight", 0.01),
                // floors_cleared >= floor_goal is TAKEN to be a stage-clear win
                // (default 1 = clear Floor 1); game_clear_floor is TAKEN to be the
                // $0058 value meaning the game is beaten. Both are
                // UNWITNESSED-EXTERNAL — see the tags on RAM_FLOOR and
                // game_clear_floor. $0058 has never been observed off 0 here, so
                // neither has ever fired.
                w(weights, "floor_goal", 1.0) as u8,
                w(weights, "game_clear_floor", 5.0) as u8,
            )))
        }
        "gradius" => {
            Some(Reward::Gradius(GradiusReward::new(
                // SURVIVAL is the dense progress signal for an auto-scroller; over a
                // full 2500-step episode it tops out near 0.05*2500 = 125, so the
                // stage-clear win (1000) strictly dominates it and the power-ups.
                w(weights, "survival_weight", 0.05),
                w(weights, "powerup_bonus", 5.0),
                w(weights, "capsule_bonus", 2.0),
                w(weights, "stage_clear_bonus", 1000.0),
                w(weights, "death_penalty", -25.0),
                w(weights, "time_penalty", -0.002),
                // 0 = stage-clear WIN detection DISABLED (never-false-positive
                // default): Gradius's stage-number byte is undocumented and no
                // empirical candidate proved stable mid-stage, so the win stays
                // unreachable until the real address is verified off a live
                // stage-1->2 transition and set here (as Contra's clear_screen).
                w(weights, "stage_addr", 0.0) as usize,
            )))
        }
        "excitebike" => {
            Some(Reward::Excitebike(ExcitebikeReward::new(
                // Per unit of within-section distance (0x00ED). A full clean race
                // accrues ~265 distance total, so at 1.0 the shaping sum stays well
                // under the completion bonus.
                w(weights, "forward_progress", 1.0),
                // Milestone each time a track section is completed (0x03A4 +1);
                // ~3 fire per race.
                w(weights, "section_bonus", 25.0),
                // Small throttle-holding shaping, <= this per step (normalized).
                w(weights, "speed_bonus", 0.02),
                // One-shot on a crash/tumble (0x00F2 -> 2).
                w(weights, "crash_penalty", -8.0),
                // One-shot on the engine overheating and stalling (0x03B6 >= 32).
                w(weights, "overheat_penalty", -5.0),
                // TERMINAL: crossing the finish line (0x03A4 reaches the final
                // section). Dominates the entire shaping sum (~365) so finishing
                // strictly beats forever-accruing distance; there is no time limit
                // and the episode ends here, so laps cannot be farmed.
                w(weights, "completion_bonus", 1000.0),
                w(weights, "time_penalty", -0.005),
            )))
        }
        "ghosts" => {
            Some(Reward::Ghosts(GhostsReward::new(
                w(weights, "forward_progress", 0.05),
                w(weights, "kill_weight", 0.05),
                w(weights, "armor_hit_penalty", -8.0),
                w(weights, "death_penalty", -25.0),
                w(weights, "stage_cleared", 500.0),
                w(weights, "survival_weight", 0.01),
                w(weights, "time_penalty", -0.005),
                // Path-B "area reload" win: deep world-x then a collapse to ~0.
                // clear_min_progress must be tuned to a real Stage-1 length once a
                // stage transition is reachable; keep it above spawn noise so it
                // can never false-fire. Set very high to disable Path B.
                w(weights, "clear_min_progress", 1500.0) as i32,
                w(weights, "reset_threshold", 200.0) as i32,
                // 0 = optional VERIFIED-stage-byte win path DISABLED (no stage byte
                // is verified on this ROM yet). 0 = score/kill shaping DISABLED (no
                // clean score byte isolated). Set to a verified address to enable.
                w(weights, "stage_addr", 0.0) as usize,
                w(weights, "score_addr", 0.0) as usize,
            )))
        }
        "ducktales" => {
            Some(Reward::DuckTales(DuckTalesReward::new(
                w(weights, "forward_progress", 0.01),
                w(weights, "treasure_weight", 0.0005),
                // Dominant win: a level boss's $1,000,000 main treasure = a clear.
                w(weights, "level_clear_bonus", 2000.0),
                w(weights, "damage_penalty", -5.0),
                w(weights, "death_penalty", -25.0),
                w(weights, "survival_weight", 0.01),
                w(weights, "time_penalty", -0.001),
                // Single-step money jump marking a boss's main treasure
                // ($1,000,000) vs the largest gem (a $50,000 red diamond).
                w(weights, "win_treasure_value", 500000.0) as u64,
                w(weights, "level_goal", 1.0) as u32,
            )))
        }
        "kid_icarus" => {
            Some(Reward::KidIcarus(KidIcarusReward::new(
                w(weights, "score_delta", 0.02),
                w(weights, "health_delta", -3.0),
                w(weights, "stage_cleared", 300.0),
                w(weights, "boss_damage", 5.0),
                w(weights, "boss_killed", 500.0),
                w(weights, "death_penalty", -25.0),
                w(weights, "time_penalty", -0.005),
                // Opt-in vertical-climb shaping. DISABLED by default (weight 0 /
                // addr 0): no verified vertical-scroll accumulator exists on this
                // ROM (Pit's on-screen Y lives in OAM; blind play never scrolled
                // the camera to expose a monotonic altitude byte). Set both to
                // enable once a climb byte (larger = higher) is verified.
                w(weights, "altitude_weight", 0.0),
                w(weights, "altitude_addr", 0.0) as usize,
            )))
        }
        // Base Double Dragon only. The library also ships "Battletoads-Double
        // Dragon", "Double Dragon II", and "Double Dragon III" — different RAM
        // maps. They no longer need excluding by name: a profile gets this arm
        // only by declaring `reward_id: double_dragon`, and those three declare
        // `generic`.
        "double_dragon" => {
            Some(Reward::DoubleDragon(DoubleDragonReward::new(
                w(weights, "forward_progress", 0.5), // per new-ground px (per-section high-water)
                w(weights, "enemy_defeat", 25.0),    // per enemy killed ($0042 rise) — dense gate signal
                w(weights, "heart_earned", 15.0),    // per heart / move unlock ($0040 rise)
                w(weights, "score_delta", 0.01),     // tiny strike-landed shaping ($0044-46)
                w(weights, "health_penalty", -0.2),  // per life-bar unit lost ($03B4 drop)
                w(weights, "death_penalty", -30.0),  // per life lost + on game over
                w(weights, "mission_clear", 2000.0), // TERMINAL win — dominates all shaping
                w(weights, "time_penalty", -0.01),
                // 0x0030 best-effort mission/scene counter (win key). Replace with a
                // verified address post assisted Mission-1 clear; no recompile needed.
                w(weights, "mission_addr", 48.0) as usize,
                // Opt-in coarse-scroll ($03B2) cross-section progress; 0 = disabled.
                w(weights, "section_scale", 0.0),
            )))
        }
        // The default arm, and the safe one. Axis-free progress signals
        // (RAM-churn motion proxy, survival, auto-detected monotonic score
        // bytes, stuck detection) — it reads no hand-authored address and
        // carries no win predicate, so it can never manufacture an
        // `episode_success()` a profile did not ask for. A profile that
        // forgets to declare `reward_id` lands here, on a reward that cannot
        // witness a clear, rather than on one that can.
        "generic" => {
            Some(Reward::Generic(GenericReward::new(
                w(weights, "motion_weight", 0.01),
                w(weights, "survival_weight", 0.01),
                w(weights, "time_penalty", -0.001),
                w(weights, "score_weight", 0.1),
                w(weights, "stuck_steps", 240.0) as usize,
                w(weights, "warmup_steps", 60.0) as usize,
            )))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn zram() -> Vec<u8> {
        vec![0u8; 2048]
    }

    #[test]
    fn castlevania_win_only_on_final_block_boss() {
        let weights = HashMap::new();
        // A boss-kill on an EARLY block must NOT count as beating the game.
        // Dracula's internal stage $0028 is 0x12 (18) per the game's
        // StageDataTable. A boss-kill on any earlier stage (0x11 = 17) must
        // NOT count as beating the game.
        let mut r = build_reward("castlevania", &weights).unwrap();
        let mut ram = zram();
        ram[0x0044] = 16; // player health (alive)
        ram[0x002A] = 3; // lives (alive)
        ram[0x0028] = 0x11; // stage 17 (one before Dracula) — NOT a win
        ram[0x01A9] = 100; // boss health (real slot)
        r.compute(&ram, 0, false); // first step baselines prev_boss=100
        ram[0x01A9] = 0; // a boss killed on stage 17
        r.compute(&ram, 0, false);
        assert!(
            !r.episode_success(),
            "a boss-kill before Dracula's stage must NOT beat Castlevania"
        );

        // A boss-kill on DRACULA'S stage ($0028 == 0x12) IS the win.
        let mut r2 = build_reward("castlevania", &weights).unwrap();
        let mut ram2 = zram();
        ram2[0x0044] = 16;
        ram2[0x002A] = 3;
        ram2[0x0028] = 0x12; // Dracula's internal stage (18)
        ram2[0x01A9] = 100;
        r2.compute(&ram2, 0, false);
        ram2[0x01A9] = 0; // Dracula killed
        let out = r2.compute(&ram2, 0, false);
        assert!(
            r2.episode_success(),
            "defeating Dracula on the final block must be a win"
        );
        assert!(out.done, "the game-completion event ends the episode");
    }

#[test]
    fn punchout_win_only_on_match_id_latch() {
        // A knockdown is NOT a win: only the match-id latch ($0001) going
        // 0 -> nonzero (the winning KO/TKO) counts as beating the opponent.
        let weights = HashMap::new();
        let mut r = build_reward("punch-out", &weights).unwrap();
        let mut ram = zram();
        ram[0x0398] = 0x60; // opponent full HP
        ram[0x0392] = 0x60; // Little Mac full HP
        ram[0x0001] = 0; // match-id latch clear
        ram[0x000A] = 0; // no losses
        r.compute(&ram, 0, false); // seed baselines

        // Non-final opponent knockdown: opp HP hits 0 and the down-flag rises,
        // but the match-id latch is still 0 -> must NOT be a win.
        ram[0x0398] = 0;
        ram[0x03D1] = 1; // opponent-down flag
        let kd = r.compute(&ram, 0, false);
        assert!(!kd.done, "a knockdown mid-bout must not end the episode");
        assert!(
            !r.episode_success(),
            "knocking the opponent down is not yet a match win"
        );

        // The winning KO/TKO: the match-id latch goes 0 -> nonzero.
        ram[0x0001] = 1;
        let win = r.compute(&ram, 0, false);
        assert!(win.done, "the match-win latch ends the episode");
        assert!(
            r.episode_success(),
            "match-id latch 0->nonzero is the real win"
        );
    }

    #[test]
    fn punchout_loss_is_never_success() {
        // The career loss counter ($000A) incrementing (Mac TKO'd) ends the
        // episode as a LOSS, never a success.
        let weights = HashMap::new();
        let mut r = build_reward("punch-out", &weights).unwrap();
        let mut ram = zram();
        ram[0x0398] = 0x60;
        ram[0x0392] = 0x60;
        r.compute(&ram, 0, false);
        ram[0x000A] = 1; // Mac is TKO'd
        let out = r.compute(&ram, 0, false);
        assert!(out.done, "a loss ends the episode");
        assert!(!r.episode_success(), "a loss is never a success");
    }

    #[test]
    fn punchout_opp_damage_knockdown_and_refill() {
        let mut weights = HashMap::new();
        weights.insert("opp_damage".to_string(), 1.0);
        weights.insert("knockdown_bonus".to_string(), 10.0);
        weights.insert("mac_damage".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("punch-out", &weights).unwrap();
        let mut ram = zram();
        ram[0x0398] = 0x60; // opp HP 96
        ram[0x0392] = 0x60; // Mac HP 96
        r.compute(&ram, 0, false); // seed

        // Land punches: opp HP 96 -> 91 = 5 damage.
        ram[0x0398] = 0x5B;
        let o1 = r.compute(&ram, 0, false);
        assert!((o1.reward - 5.0).abs() < 1e-6, "5 HP lost * 1.0 = 5.0");

        // Knock the opponent down: opp HP 91 -> 0 (91 damage) + rising-edge
        // knockdown bonus (10).
        ram[0x0398] = 0;
        ram[0x03D1] = 1;
        let o2 = r.compute(&ram, 0, false);
        assert!((o2.reward - (91.0 + 10.0)).abs() < 1e-6);

        // Opponent gets up: HP refills (an INCREASE — must not score) and the
        // down-flag clears (must not re-fire the knockdown bonus).
        ram[0x0398] = 0x60;
        ram[0x03D1] = 0;
        let o3 = r.compute(&ram, 0, false);
        assert!(
            o3.reward.abs() < 1e-6,
            "a get-up HP refill and flag reset must score nothing"
        );
    }

#[test]
fn kung_fu_floor_clear_is_the_win() {
    // Floor clear ($0058 increments) is BOTH the dominant reward and the real
    // win; camping/score can never trip episode_success.
    let mut weights = HashMap::new();
    weights.insert("survival_weight".to_string(), 0.0);
    weights.insert("time_penalty".to_string(), 0.0);
    weights.insert("health_penalty".to_string(), 0.0);
    weights.insert("score_delta".to_string(), 0.0);
    weights.insert("forward_progress".to_string(), 0.0);
    let mut r = build_reward("kung fu", &weights).unwrap();
    let mut ram = vec![0u8; 2048];
    ram[0x0058] = 0; // floor 1
    ram[0x005C] = 3; // 3 lives
    ram[0x04A6] = 48; // full energy
    let _ = r.compute(&ram, 0, false); // seed
    assert!(!r.episode_success(), "no clear yet -> not a win");

    // Clear floor 1 -> floor byte increments to 1.
    ram[0x0058] = 1;
    let o1 = r.compute(&ram, 0, false);
    assert!(
        (o1.reward - 500.0).abs() < 1e-6,
        "a floor clear pays floor_clear_bonus"
    );
    assert!(
        r.episode_success(),
        "one floor cleared == a real stage-clear win"
    );
    assert!(!o1.done, "an intermediate floor clear does not end the episode");
}

#[test]
fn kung_fu_game_clear_is_terminal_and_dominates() {
    // Synthetic: IF the floor byte reaches game_clear_floor (5th-floor boss
    // beaten), the terminal jackpot fires and dominates score/motion.
    let weights = HashMap::new(); // defaults: floor_clear 500, game_clear 5000, floor 5
    let mut r = build_reward("kung fu", &weights).unwrap();
    let mut ram = vec![0u8; 2048];
    ram[0x0058] = 4; // on the 5th/top floor
    ram[0x005C] = 3;
    ram[0x04A6] = 48;
    let _ = r.compute(&ram, 0, false); // seed
    ram[0x0058] = 5; // final boss beaten -> Sylvia rescued
    let o = r.compute(&ram, 0, false);
    assert!(o.done, "reaching the top floor ends the episode");
    assert!(o.reward > 5000.0, "game_clear jackpot dominates (>> score/motion)");
    assert!(r.episode_success());
}

#[test]
fn kung_fu_no_false_win_on_death_and_no_underflow_reward() {
    // Deaths must NOT increment floors_cleared, and the energy-bar underflow
    // (0->255) must pay no spurious reward.
    let mut weights = HashMap::new();
    weights.insert("survival_weight".to_string(), 0.0);
    weights.insert("time_penalty".to_string(), 0.0);
    weights.insert("forward_progress".to_string(), 0.0);
    weights.insert("score_delta".to_string(), 0.0);
    weights.insert("health_penalty".to_string(), -1.0);
    let mut r = build_reward("kung fu", &weights).unwrap();
    let mut ram = vec![0u8; 2048];
    ram[0x0058] = 0;
    ram[0x005C] = 3;
    ram[0x04A6] = 5;
    let _ = r.compute(&ram, 0, false); // seed
    // Take one point of damage -> health_penalty * 1.
    ram[0x04A6] = 4;
    let od = r.compute(&ram, 0, false);
    assert!(
        (od.reward + 1.0).abs() < 1e-6,
        "1 energy lost -> health_penalty*1"
    );
    // Energy underflows 0->255 at death; that is an INCREASE -> no reward.
    ram[0x04A6] = 0xFF;
    let ou = r.compute(&ram, 0, false);
    assert!(ou.reward.abs() < 1e-6, "the 0->255 underflow must not pay out");
    // Life lost -> one-shot death penalty + done; floor never advanced.
    ram[0x005C] = 2;
    let ox = r.compute(&ram, 0, false);
    assert!(
        ox.done && (ox.reward + 25.0).abs() < 1e-6,
        "death: -25 once, ends the episode"
    );
    let oy = r.compute(&ram, 0, false); // penalty must not re-fire
    assert!(oy.reward.abs() < 1e-6);
    assert!(!r.episode_success(), "dying is never a win");
}

#[test]
fn kung_fu_forward_progress_rewards_only_new_ground() {
    // Forward reward fires on a NEW max world-X only; retreating (needed to
    // dodge) earns nothing, so it can't be farmed by pacing.
    let mut weights = HashMap::new();
    weights.insert("survival_weight".to_string(), 0.0);
    weights.insert("time_penalty".to_string(), 0.0);
    weights.insert("health_penalty".to_string(), 0.0);
    weights.insert("score_delta".to_string(), 0.0);
    weights.insert("forward_progress".to_string(), 1.0);
    let mut r = build_reward("kung fu", &weights).unwrap();
    let mut ram = vec![0u8; 2048];
    ram[0x005C] = 3;
    ram[0x04A6] = 48;
    ram[0x0081] = 0;
    ram[0x0090] = 10; // world_x = 10
    let _ = r.compute(&ram, 0, false); // seed max_world_x = 10
    ram[0x0090] = 30; // advance to 30 -> +20 new ground
    let o1 = r.compute(&ram, 0, false);
    assert!(
        (o1.reward - 20.0).abs() < 1e-6,
        "new ground pays forward_progress * dx"
    );
    ram[0x0090] = 20; // retreat -> not a new max -> nothing
    let o2 = r.compute(&ram, 0, false);
    assert!(o2.reward.abs() < 1e-6, "retreating earns nothing (non-farmable)");
}

// --- Gradius ------------------------------------------------------------
    fn gradius_ram_alive() -> Vec<u8> {
        let mut ram = zram();
        ram[0x0020] = 3; // lives
        ram[0x0100] = 1; // status = alive
        ram
    }

    #[test]
    fn gradius_win_only_on_real_stage_transition() {
        // With a stage byte configured, the win fires ONLY when that byte
        // strictly increases (Big Core beaten -> next stage loads). Use an
        // arbitrary safe address (0x0300) as the stand-in stage byte.
        let mut weights = HashMap::new();
        weights.insert("stage_addr".to_string(), 0x0300 as f64);
        let mut r = build_reward("gradius", &weights).unwrap();
        let mut ram = gradius_ram_alive();
        ram[0x0300] = 1; // stage 1 at baseline
        r.compute(&ram, 0, false); // first step: start_stage = max_stage = 1
        // Surviving in-stage (no stage change) is NOT a win, even though the
        // survival term makes the running total positive.
        let out = r.compute(&ram, 0, false);
        assert!(out.reward > 0.0, "survival should net positive per step");
        assert!(
            !r.episode_success(),
            "staying alive in a stage must NOT count as clearing it"
        );
        // Stage byte 1 -> 2: a genuine stage clear.
        ram[0x0300] = 2;
        let out = r.compute(&ram, 0, true);
        assert!(
            out.breakdown_delta.iter().any(|(k, v)| *k == "stage_clear" && *v >= 1000.0),
            "stage transition must pay the dominant stage_clear bonus"
        );
        assert!(
            r.episode_success(),
            "a real stage transition IS a Gradius win"
        );
    }

    #[test]
    fn gradius_no_false_win_when_stage_addr_disabled() {
        // Default profile => stage_addr disabled (0). Even a run that stays
        // alive for many steps (total >> 0) must never report success.
        let weights = HashMap::new();
        let mut r = build_reward("gradius", &weights).unwrap();
        let ram = gradius_ram_alive();
        let mut total = 0.0;
        for _ in 0..50 {
            total += r.compute(&ram, 0, false).reward;
        }
        assert!(total > 0.0, "survival accrues positive reward");
        assert!(
            !r.episode_success(),
            "episode_success must never be the `total > 0` proxy"
        );
    }

    #[test]
    fn gradius_death_penalizes_and_ends_episode() {
        let weights = HashMap::new();
        let mut r = build_reward("gradius", &weights).unwrap();
        let mut ram = gradius_ram_alive();
        r.compute(&ram, 0, false); // baseline: 3 lives, alive
        // Lose a life (3 -> 2): first death ends the episode with a penalty.
        ram[0x0020] = 2;
        let out = r.compute(&ram, 0, true);
        assert!(out.done, "losing a life ends the episode");
        assert!(
            out.breakdown_delta.iter().any(|(k, v)| *k == "death" && *v < 0.0),
            "death must apply a negative penalty"
        );
        assert!(!r.episode_success(), "dying is not a win");
    }

    #[test]
    fn gradius_rewards_power_up_collection() {
        let weights = HashMap::new();
        let mut r = build_reward("gradius", &weights).unwrap();
        let mut ram = gradius_ram_alive();
        r.compute(&ram, 0, false); // baseline: no upgrades
        // Spend a capsule for a Speed-up ($0040: 0 -> 1) => powerup reward.
        ram[0x0040] = 1;
        let out = r.compute(&ram, 0, true);
        assert!(
            out.breakdown_delta.iter().any(|(k, v)| *k == "powerup" && *v > 0.0),
            "applying a power-up must be rewarded"
        );
        // The death-reset of that upgrade ($0040 -> 0) must NOT be a penalty.
        ram[0x0040] = 0;
        let out = r.compute(&ram, 0, true);
        assert!(
            !out.breakdown_delta.iter().any(|(k, _)| *k == "powerup"),
            "losing power-ups (a decrease) must not add or subtract powerup reward"
        );
    }

#[test]
    fn excitebike_dispatches_and_wins_only_on_finish() {
        let weights = HashMap::new();
        assert!(matches!(
            build_reward("excitebike", &weights),
            Some(Reward::Excitebike(_))
        ));

        let mut r = build_reward("excitebike", &weights).unwrap();
        let mut ram = zram();
        // Start-state baseline: section 0, at the line.
        ram[0x03A4] = 0; // section index
        ram[0x00ED] = 0; // section distance
        ram[0x03B6] = 8; // engine temp (cold)
        let _ = r.compute(&ram, 0, false); // first_step seeds baselines

        // Race sections 1 then 2 — NOT a win, no terminal.
        for sec in 1u8..=2 {
            ram[0x03A4] = sec;
            ram[0x00ED] = 5;
            let out = r.compute(&ram, 0, false);
            assert!(!out.done, "mid-track section boundary must not end the episode");
            assert!(
                !r.episode_success(),
                "reaching section {sec} is NOT finishing the track"
            );
        }

        // Cross into the final section (0x03A4 == 3) == finish line crossed.
        ram[0x03A4] = 3;
        let out = r.compute(&ram, 0, true);
        assert!(out.done, "crossing the finish line must end the episode");
        assert!(
            r.episode_success(),
            "reaching the final section is a real win (finished the track)"
        );
        assert!(
            out.breakdown_delta.iter().any(|(k, v)| *k == "completion" && *v >= 1000.0),
            "the completion bonus must fire and dominate"
        );

        // Terminal + one-shot: staying at the finish must not re-fire.
        let out2 = r.compute(&ram, 0, false);
        assert!(!out2.done && out2.reward.abs() < 1.0);
    }

    #[test]
    fn excitebike_shaping_forward_crash_and_no_false_win() {
        let mut weights = HashMap::new();
        weights.insert("forward_progress".to_string(), 1.0);
        weights.insert("section_bonus".to_string(), 0.0);
        weights.insert("speed_bonus".to_string(), 0.0);
        weights.insert("crash_penalty".to_string(), -8.0);
        weights.insert("overheat_penalty".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("excitebike", &weights).unwrap();
        let mut ram = zram();
        ram[0x00ED] = 10; // section distance baseline
        let _ = r.compute(&ram, 0, false); // seed

        // Forward motion: +10 units of distance -> +10 reward.
        ram[0x00ED] = 20;
        let o1 = r.compute(&ram, 0, false);
        assert!((o1.reward - 10.0).abs() < 1e-6);

        // A section reset (129 -> 2) must NOT produce a negative forward term.
        ram[0x00ED] = 129;
        let _ = r.compute(&ram, 0, false);
        ram[0x00ED] = 2;
        let o2 = r.compute(&ram, 0, false);
        assert!(o2.reward.abs() < 1e-6, "section reset must clamp to 0, not go negative");

        // Crash edge (0 -> 2) fires once; holding 2 does not re-penalize.
        ram[0x00F2] = 2;
        let o3 = r.compute(&ram, 0, false);
        assert!((o3.reward + 8.0).abs() < 1e-6);
        let o4 = r.compute(&ram, 0, false);
        assert!(o4.reward.abs() < 1e-6, "a held crash status must not re-fire the penalty");

        // Never reached the final section -> not a win.
        assert!(!r.episode_success());
    }

// Place inside the existing `#[cfg(test)] mod tests { ... }` block in
// nes_core/src/rewards.rs (reuses that module's `zram()` -> vec![0u8; 2048]).

    fn gng_set_wx(ram: &mut [u8], wx: i32) {
        let v = (wx as i64 & 0xFFFF) as u16;
        ram[0x005D] = (v & 0xFF) as u8;
        ram[0x005E] = (v >> 8) as u8;
    }

    #[test]
    fn ghosts_win_on_area_reload_after_deep_progress() {
        // Path B: deep world-x, then a collapse to ~0 while alive & playing =
        // the next area/stage loaded = a real clear. Uses only verified bytes.
        let mut r = GhostsReward::new(
            0.05, 0.05, -8.0, -25.0, 500.0, 0.01, -0.005, 1000, 200, 0, 0,
        );
        let mut ram = zram();
        ram[0x0028] = 0x08; // mode = active gameplay
        ram[0x0715] = 2; // lives
        ram[0x0585] = 1; // armored
        gng_set_wx(&mut ram, 0);
        r.compute(&ram, 0, false); // first step baselines

        for x in (100..=1200).step_by(100) {
            gng_set_wx(&mut ram, x);
            r.compute(&ram, 0, false);
        }
        assert!(!r.episode_success(), "must not win merely by advancing");

        gng_set_wx(&mut ram, 0); // area reload: scroll collapses
        let out = r.compute(&ram, 0, false);
        assert!(out.done, "clear must end the episode");
        assert!(r.episode_success(), "deep progress + reload = stage clear");
        assert!(
            out.reward > 400.0,
            "stage_clear_bonus must dominate (got {})",
            out.reward
        );
    }

    #[test]
    fn ghosts_no_win_on_death_respawn() {
        // Dying deep in a stage then respawning (scroll back to 0) must NOT be
        // read as a clear: the life-loss ends the episode and wipes progress.
        let mut r = GhostsReward::new(
            0.05, 0.05, -8.0, -25.0, 500.0, 0.01, -0.005, 1000, 200, 0, 0,
        );
        let mut ram = zram();
        ram[0x0028] = 0x08;
        ram[0x0715] = 2;
        ram[0x0585] = 1;
        gng_set_wx(&mut ram, 0);
        r.compute(&ram, 0, false);
        for x in (100..=1200).step_by(100) {
            gng_set_wx(&mut ram, x);
            r.compute(&ram, 0, false);
        }
        ram[0x0715] = 1; // died
        gng_set_wx(&mut ram, 0); // respawn scroll reset (same frame)
        let out = r.compute(&ram, 0, false);
        assert!(out.done, "death ends the episode");
        assert!(!r.episode_success(), "death is never a win");
        assert!(out.reward < 0.0, "death frame must be net-negative");
    }

    #[test]
    fn ghosts_armor_loss_penalized_once() {
        // Path B disabled (huge clear_min_progress); survival/time zeroed so
        // the reward on the transition is exactly the armor penalty.
        let mut r = GhostsReward::new(
            0.05, 0.05, -8.0, -25.0, 500.0, 0.0, 0.0, 1_000_000, 200, 0, 0,
        );
        let mut ram = zram();
        ram[0x0028] = 0x08;
        ram[0x0715] = 2;
        ram[0x0585] = 1; // armored
        gng_set_wx(&mut ram, 0);
        r.compute(&ram, 0, false);

        ram[0x0585] = 0; // armored -> underwear
        let out = r.compute(&ram, 0, false);
        assert!((out.reward - (-8.0)).abs() < 1e-9, "one-shot armor penalty");

        let out2 = r.compute(&ram, 0, false); // stays underwear
        assert!(out2.reward.abs() < 1e-9, "no repeat armor penalty");
        assert!(!r.episode_success());
    }

// Paste into the `mod tests` block in nes_core/src/rewards.rs (it already has
// `use super::*;`). Verifies the win predicate + the damage shaping term on
// synthetic RAM.

/// Write the 7-tile HUD money field $0324-$032A (MSB first, digit tiles 0-9).
fn dt_set_money(ram: &mut [u8], dollars: u64) {
    let s = format!("{:07}", dollars.min(9_999_999));
    for (i, c) in s.bytes().enumerate() {
        ram[0x0324 + i] = c - b'0';
    }
}

#[test]
fn ducktales_level_clear_only_on_main_treasure() {
    let weights = HashMap::new();
    let mut r = build_reward("ducktales", &weights).unwrap();
    let mut ram = vec![0u8; 2048];
    ram[0x00DD] = 3; // alive, so HP never ends the episode here
    dt_set_money(&mut ram, 0);
    r.compute(&ram, 0, false); // first step baselines money = 0

    // A $50,000 red diamond (the largest gem) is NOT a level clear.
    dt_set_money(&mut ram, 50_000);
    let out = r.compute(&ram, 0, false);
    assert!(!r.episode_success(), "a $50k gem must NOT clear a level");
    assert!(!out.done, "a gem pickup does not end the episode");

    // The boss's $1,000,000 main treasure, claimed in one pickup, IS the clear.
    dt_set_money(&mut ram, 1_050_000); // +1,000,000 single-step jump
    let out = r.compute(&ram, 0, false);
    assert!(r.episode_success(), "the $1,000,000 main treasure = level clear");
    assert!(out.done, "clearing a level ends the episode");
}

#[test]
fn ducktales_cumulative_gems_never_win() {
    // Gems that SUM past the threshold must not win: each single-step delta
    // stays at/below the $50k red-diamond cap.
    let weights = HashMap::new();
    let mut r = build_reward("ducktales", &weights).unwrap();
    let mut ram = vec![0u8; 2048];
    ram[0x00DD] = 3;
    r.compute(&ram, 0, false);
    let mut total = 0u64;
    for _ in 0..40 {
        total += 50_000; // a red diamond each step -> $2,000,000 cumulative
        dt_set_money(&mut ram, total);
        let out = r.compute(&ram, 0, false);
        assert!(!out.done, "gem-by-gem farming must never end the episode");
    }
    assert!(!r.episode_success(), "cumulative gem money is NOT a level clear");
}

#[test]
fn ducktales_damage_penalty_and_death() {
    let weights = HashMap::new();
    let mut r = build_reward("ducktales", &weights).unwrap();
    let mut ram = vec![0u8; 2048];
    ram[0x00DD] = 3;
    r.compute(&ram, 0, false); // baseline hp = 3

    ram[0x00DD] = 2; // took a hit
    let out = r.compute(&ram, 0, false);
    assert!(out.reward < 0.0, "losing a heart must be penalized");
    assert!(!r.episode_success(), "a hit is not a win");

    ram[0x00DD] = 0; // out of hearts -> death
    let out2 = r.compute(&ram, 0, false);
    assert!(out2.done, "HP reaching 0 ends the episode");
    assert!(!r.episode_success(), "dying is not a win");
}

#[test]
    fn kid_icarus_win_only_on_stage_clear_or_boss() {
        let weights = HashMap::new();
        // Stage clear: $0130 advancing beyond the episode's start stage wins.
        let mut r = build_reward("kid icarus", &weights).unwrap();
        let mut ram = zram();
        ram[0x00A6] = 7; // alive
        ram[0x0130] = 0; // start stage
        r.compute(&ram, 0, false); // baseline start_stage = 0
        assert!(!r.episode_success(), "no win at the start of a stage");
        ram[0x0130] = 1; // reached the next sub-stage
        let out = r.compute(&ram, 0, false);
        assert!(r.episode_success(), "advancing the stage index is a stage clear");
        assert!(out.reward > 100.0, "the stage-clear milestone dominates score/motion");

        // Death alone is NOT a win, and ends the episode.
        let mut r2 = build_reward("kid icarus", &weights).unwrap();
        let mut ram2 = zram();
        ram2[0x00A6] = 7;
        ram2[0x0130] = 0;
        r2.compute(&ram2, 0, false);
        ram2[0x00A6] = 0; // fell off the bottom / HP depleted
        let out2 = r2.compute(&ram2, 0, false);
        assert!(out2.done, "hp==0 ends the episode");
        assert!(!r2.episode_success(), "dying is never a win");

        // Fortress boss defeat ($006B >0 -> 0) wins; a spawn-time 0 does not.
        let mut r3 = build_reward("kid icarus", &weights).unwrap();
        let mut ram3 = zram();
        ram3[0x00A6] = 7;
        ram3[0x0130] = 3;
        ram3[0x006B] = 0; // boss=0 at spawn
        r3.compute(&ram3, 0, false);
        assert!(!r3.episode_success(), "boss=0 at spawn must not count as a kill");
        ram3[0x006B] = 40; // boss appears
        r3.compute(&ram3, 0, false);
        ram3[0x006B] = 0; // boss defeated
        r3.compute(&ram3, 0, false);
        assert!(r3.episode_success(), "defeating a fortress boss is a real win");

        // Pure score farming (no stage advance) is never a win.
        let mut r4 = build_reward("kid icarus", &weights).unwrap();
        let mut ram4 = zram();
        ram4[0x00A6] = 7;
        ram4[0x0130] = 0;
        r4.compute(&ram4, 0, false);
        ram4[0x0131] = 250; // farmed kills, no stage advance
        r4.compute(&ram4, 0, false);
        assert!(!r4.episode_success(), "score farming is not a win");
    }

    #[test]
    fn kid_icarus_score_and_damage_shaping() {
        let mut weights = HashMap::new();
        weights.insert("score_delta".to_string(), 0.1);
        weights.insert("health_delta".to_string(), -2.0);
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("kid icarus", &weights).unwrap();
        let mut ram = zram();
        ram[0x00A6] = 7;
        ram[0x0131] = 0;
        ram[0x0132] = 0;
        ram[0x0133] = 0;
        r.compute(&ram, 0, false); // baseline
        // Score is little-endian BINARY: 300 => lo 44 + mid 1*256.
        ram[0x0131] = 100; // +100 for a kill
        let out = r.compute(&ram, 0, false);
        assert!((out.reward - 10.0).abs() < 1e-9, "score +100 * 0.1 = +10");
        ram[0x00A6] = 6; // damage 7 -> 6
        let out2 = r.compute(&ram, 0, false);
        assert!((out2.reward - (-2.0)).abs() < 1e-9, "losing 1 HP * -2.0 = -2");
    }

// Drop into `mod tests` (uses the existing zram()). Mirrors the punchout tests.

#[test]
fn double_dragon_win_only_on_mission_increment() {
    // Killing enemies and walking right is NOT a mission clear — only the
    // mission/scene counter ($0030) INCREASING above its start value is.
    let weights = HashMap::new();
    let mut r = build_reward("double dragon", &weights).unwrap();
    let mut ram = zram();
    ram[0x03B4] = 64; // full health
    ram[0x0043] = 2; // 2 lives
    ram[0x005A] = 72; // start x
    ram[0x0030] = 1; // mission 1
    r.compute(&ram, 0, false); // seed baselines

    ram[0x0042] = 3; // 3 enemies defeated
    ram[0x005A] = 200; // walked right
    let mid = r.compute(&ram, 0, false);
    assert!(!mid.done, "combat / forward progress must not end the episode");
    assert!(!r.episode_success(), "killing enemies is not a mission clear");

    ram[0x0030] = 2; // mission counter 1 -> 2: the real clear
    let win = r.compute(&ram, 0, false);
    assert!(win.done, "a mission increment ends the episode");
    assert!(r.episode_success(), "mission 1->2 is the real win");
}

#[test]
fn double_dragon_game_over_only_on_wrap_never_success() {
    // Lives count DOWN per death (respawn each) and only the 0->255 wrap is
    // game over; game over is never a success.
    let weights = HashMap::new();
    let mut r = build_reward("double dragon", &weights).unwrap();
    let mut ram = zram();
    ram[0x03B4] = 64;
    ram[0x0043] = 2;
    ram[0x0030] = 1;
    r.compute(&ram, 0, false); // seed lives=2

    ram[0x0043] = 1; // 2 -> 1: penalized, NOT done (respawns)
    let d1 = r.compute(&ram, 0, false);
    assert!(!d1.done, "losing one of several lives must not end the episode");
    assert!(d1.reward < 0.0, "a lost life is penalized");

    ram[0x0043] = 0; // 1 -> 0: still alive on the last life
    let d2 = r.compute(&ram, 0, false);
    assert!(!d2.done, "the last life is still in play");

    ram[0x0043] = 255; // 0 -> 255 (death at zero): GAME OVER
    let go = r.compute(&ram, 0, false);
    assert!(go.done, "the 0->255 wrap is game over");
    assert!(!r.episode_success(), "game over is never a mission clear");
}

#[test]
fn double_dragon_enemy_defeat_and_health_are_delta_gated() {
    // enemy_defeat scores $0042 INCREASES; the fill-to-heart reset (a decrease)
    // must not score, and the health refill on that frame must not penalize.
    let mut weights = HashMap::new();
    weights.insert("forward_progress".to_string(), 0.0);
    weights.insert("time_penalty".to_string(), 0.0);
    weights.insert("enemy_defeat".to_string(), 25.0);
    weights.insert("health_penalty".to_string(), -1.0);
    let mut r = build_reward("double dragon", &weights).unwrap();
    let mut ram = zram();
    ram[0x03B4] = 64;
    ram[0x0043] = 2;
    ram[0x0030] = 1;
    r.compute(&ram, 0, false); // seed

    ram[0x0042] = 2; // 2 kills (+50)
    ram[0x03B4] = 54; // took 10 damage (-10)
    let o1 = r.compute(&ram, 0, false);
    assert!((o1.reward - (50.0 - 10.0)).abs() < 1e-6, "2 kills*25 - 10 dmg = 40");

    ram[0x0042] = 0; // heart fills: $0042 resets 2->0 (decrease, must not score)
    ram[0x0040] = 1; // a heart earned
    ram[0x03B4] = 64; // health refills (increase, no penalty)
    let o2 = r.compute(&ram, 0, false);
    assert!(o2.reward >= 0.0, "a heart-fill reset must never produce a penalty");
    assert!(!o2.done);
}

#[test]
fn double_dragon_forward_is_high_water_not_farmable() {
    let mut weights = HashMap::new();
    weights.insert("forward_progress".to_string(), 1.0);
    weights.insert("time_penalty".to_string(), 0.0);
    let mut r = build_reward("double dragon", &weights).unwrap();
    let mut ram = zram();
    ram[0x03B4] = 64;
    ram[0x0043] = 2;
    ram[0x0030] = 1;
    ram[0x005A] = 72;
    r.compute(&ram, 0, false); // seed max_x=72

    ram[0x005A] = 120; // +48 new ground
    let a = r.compute(&ram, 0, false);
    assert!((a.reward - 48.0).abs() < 1e-6, "advancing 48 px earns 48");

    ram[0x005A] = 100; // small knockback — no reward, no high-water reset
    let b = r.compute(&ram, 0, false);
    assert!(b.reward.abs() < 1e-6, "backtracking earns nothing");

    ram[0x005A] = 120; // re-cover ground — still nothing (high-water)
    let c = r.compute(&ram, 0, false);
    assert!(c.reward.abs() < 1e-6, "re-covering ground can't be farmed");

    ram[0x005A] = 130; // new ground beyond the high-water
    let d = r.compute(&ram, 0, false);
    assert!((d.reward - 10.0).abs() < 1e-6, "only new ground scores");
}

    #[test]
    fn build_reward_dispatches_on_the_declared_id_only() {
        let weights = HashMap::new();
        // A game with no hand-authored reward declares `generic` and
        // gets a working axis-free reward, not None.
        assert!(
            matches!(build_reward("generic", &weights), Some(Reward::Generic(_))),
            "the generic id must construct GenericReward"
        );
        // An id outside REWARD_IDS is an ERROR, not a silent downgrade.
        // `galaga` and `pac-man` were game names that used to reach this
        // function; they are not reward ids and must not resolve to one.
        assert!(build_reward("galaga", &weights).is_none());
        assert!(build_reward("pac-man", &weights).is_none());
        assert!(build_reward("mrio", &weights).is_none());
        // The defect this replaced, asserted directly: a DISPLAY NAME
        // containing a game token no longer selects that game's arm.
        assert!(build_reward("The Legend of Zelda", &weights).is_none());
        assert!(build_reward("Super Mario Bros.", &weights).is_none());
        // Named games still dispatch to their specific reward.
        assert!(matches!(
            build_reward("mario", &weights),
            Some(Reward::Mario(_))
        ));
        assert!(matches!(
            build_reward("contra", &weights),
            Some(Reward::Contra(_))
        ));
        // Tetris + Bubble Bobble now have bespoke axis-free rewards.
        assert!(matches!(
            build_reward("tetris", &weights),
            Some(Reward::Tetris(_))
        ));
        assert!(matches!(
            build_reward("bubble_bobble", &weights),
            Some(Reward::BubbleBobble(_))
        ));
    }

    #[test]
    fn every_reward_id_constructs_and_round_trips_through_kind() {
        let weights = HashMap::new();
        for id in REWARD_IDS {
            let r = build_reward(id, &weights)
                .unwrap_or_else(|| panic!("REWARD_IDS lists {id:?} but build_reward returns None"));
            assert_eq!(
                r.kind(),
                *id,
                "kind() must round-trip the id build_reward was given"
            );
        }
    }

    #[test]
    fn reward_ids_are_normalised_before_lookup() {
        let weights = HashMap::new();
        for spelling in ["Kung Fu", "kung-fu", "  KUNG_FU  "] {
            assert_eq!(
                build_reward(spelling, &weights).map(|r| r.kind()),
                Some("kung_fu"),
                "{spelling:?} must normalise to kung_fu"
            );
        }
        assert_eq!(
            build_reward("Punch-Out", &weights).map(|r| r.kind()),
            Some("punch_out")
        );
    }

    #[test]
    fn generic_reward_computes_without_panicking_on_arbitrary_ram() {
        let weights = HashMap::new();
        let mut r = build_reward("generic", &weights).unwrap();
        let mut ram = zram();
        // A few steps with changing RAM must produce finite rewards.
        for i in 0..8u8 {
            ram[0x0040] = i.wrapping_mul(17);
            let out = r.compute(&ram, 0, true);
            assert!(out.reward.is_finite());
        }
    }

    #[test]
    fn tetris_line_clear_and_topout() {
        let mut weights = HashMap::new();
        weights.insert("board_shaping".to_string(), 0.0);
        weights.insert("score_delta".to_string(), 0.0);
        weights.insert("survival_weight".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("tetris", &weights).unwrap();
        let mut ram = zram();
        let _ = r.compute(&ram, 0, false); // first_step seed (lines=0)
        ram[0x0050] = 0x01; // BCD 1 line cleared
        let o1 = r.compute(&ram, 0, false);
        assert!((o1.reward - 100.0).abs() < 1e-6); // line_clear_bonus
        assert!(!r.episode_success());
        ram[0x0058] = 0x01; // top-out flag set
        let o2 = r.compute(&ram, 0, false);
        assert!(o2.done && (o2.reward + 50.0).abs() < 1e-6); // -50 once
        let o3 = r.compute(&ram, 0, false); // penalty must not re-fire
        assert!(o3.reward.abs() < 1e-6);
    }

    #[test]
    fn tetris_success_latches_at_line_goal() {
        let mut weights = HashMap::new();
        weights.insert("line_goal".to_string(), 3.0);
        let mut r = build_reward("tetris", &weights).unwrap();
        let mut ram = zram();
        let _ = r.compute(&ram, 0, false);
        ram[0x0050] = 0x03; // BCD 3 lines
        let _ = r.compute(&ram, 0, false);
        assert!(r.episode_success());
    }

    #[test]
    fn tetris_holes_counted_under_surface() {
        // Col 0: filled top cell, empty beneath = holes; EMPTY=0xEF.
        let mut ram = zram();
        for i in 0x0400..0x04C8 {
            ram[i] = 0xEF;
        }
        ram[0x0400] = 0x7B; // col 0, row 0 filled
        let (h, holes) = TetrisReward::board_potential(&ram);
        assert_eq!(holes, 19); // rows 1..19 empty under the top
        assert_eq!(h, 20); // column height = 20 - 0
    }

    #[test]
    fn bubble_bobble_round_clear_and_death() {
        let mut weights = HashMap::new();
        weights.insert("score_delta".to_string(), 0.0);
        weights.insert("survival_weight".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("bubble_bobble", &weights).unwrap();
        let mut ram = zram();
        ram[0x0401] = 1; // round 1
        ram[0x002E] = 3; // 3 lives
        let _ = r.compute(&ram, 0, false); // seed
        assert!(!r.episode_success());
        ram[0x0401] = 2; // cleared round 1 -> round 2
        let o1 = r.compute(&ram, 0, false);
        assert!((o1.reward - 200.0).abs() < 1e-6);
        assert!(r.episode_success()); // rounds_cleared >= round_goal(1)
        ram[0x002E] = 2; // lost a life
        let o2 = r.compute(&ram, 0, false);
        assert!(o2.done && (o2.reward + 25.0).abs() < 1e-6);
        let o3 = r.compute(&ram, 0, false); // death penalty must not re-fire
        assert!(o3.reward.abs() < 1e-6);
    }

    #[test]
    fn bubble_bobble_optional_enemy_shaping() {
        let mut weights = HashMap::new();
        weights.insert("enemy_count_addr".to_string(), 0x0300 as f64);
        weights.insert("enemy_defeat".to_string(), 10.0);
        weights.insert("score_delta".to_string(), 0.0);
        weights.insert("survival_weight".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("bubble_bobble", &weights).unwrap();
        let mut ram = zram();
        ram[0x0401] = 1;
        ram[0x002E] = 3;
        ram[0x0300] = 5; // 5 enemies
        let _ = r.compute(&ram, 0, false);
        ram[0x0300] = 3; // 2 defeated
        let o = r.compute(&ram, 0, false);
        assert!((o.reward - 20.0).abs() < 1e-6); // 2 * enemy_defeat
    }

    #[test]
    fn zelda_exploration_fires_on_new_cell() {
        let weights = HashMap::new();
        let mut r = build_reward("zelda", &weights).unwrap();
        let mut ram = zram();
        // First-step anchor.
        ram[0x00EB] = 7;
        ram[0x00EC] = 7;
        let o1 = r.compute(&ram, 0, false);
        // Move to new cell — should fire exploration bonus.
        ram[0x00EB] = 8;
        let o2 = r.compute(&ram, 0, false);
        assert!(o2.reward > o1.reward, "new cell should reward more");
    }

    #[test]
    fn metroid_win_requires_mb_defeat_and_escape_not_item_flags() {
        // Old bug: success = item_flags($006A).count_ones() >= 8 — read a
        // garbage zero-page byte. New: Mother Brain defeated + ending fired.
        let weights = HashMap::new();
        let mut r = build_reward("metroid", &weights).unwrap();
        let mut ram = zram();
        ram[0x0107] = 0x30; // health hi (3 tanks / 0 tens) — alive
        ram[0x0106] = 0x00;
        let _ = r.compute(&ram, 0, false); // anchor
        // Random noise in $006A must NOT win (the old bug).
        ram[0x006A] = 0xFF;
        let _ = r.compute(&ram, 0, false);
        assert!(!r.episode_success(), "item-flag noise must not be a win");
        // Mother Brain takes 32 hits -> defeated, but no escape yet.
        ram[0x0099] = 32;
        let _ = r.compute(&ram, 0, false);
        assert!(!r.episode_success(), "MB dead but not escaped is not a win yet");
        // Ending fires (credits) after escape -> win.
        ram[0x007B] = 1;
        let o = r.compute(&ram, 0, false);
        assert!(r.episode_success() && o.done, "MB defeated + ending = win");
    }

    #[test]
    fn metroid_ending_without_mb_defeat_does_not_win() {
        // Guard: the ending flags must be gated on MB actually being defeated
        // (a stray flag can't shortcut the win).
        let weights = HashMap::new();
        let mut r = build_reward("metroid", &weights).unwrap();
        let mut ram = zram();
        ram[0x0107] = 0x30;
        let _ = r.compute(&ram, 0, false);
        ram[0x007B] = 1; // ending flag but MB never defeated
        let _ = r.compute(&ram, 0, false);
        assert!(!r.episode_success(), "ending without MB defeat is not a win");
    }

    #[test]
    fn zelda_win_only_on_ganon_defeated_not_all_fragments() {
        // The bug this guards: collecting all 8 Triforce fragments only OPENS
        // Level 9 — it is NOT winning. Victory requires Ganon defeated ($0672).
        let weights = HashMap::new();
        let mut r = build_reward("zelda", &weights).unwrap();
        let mut ram = zram();
        ram[0x066F] = 0x33; // 3 max / 3 current hearts (alive)
        ram[0x0670] = 0xFF;
        let _ = r.compute(&ram, 0, false); // first-step anchor
        // All 8 fragments collected, but Ganon still alive.
        ram[0x0671] = 0xFF;
        let o1 = r.compute(&ram, 0, false);
        assert!(!r.episode_success(), "all fragments != win (Level 9 not beaten)");
        assert!(!o1.done, "all-fragments milestone must not end the episode");
        // Now Ganon defeated.
        ram[0x0672] = 1;
        let o2 = r.compute(&ram, 0, false);
        assert!(r.episode_success(), "Ganon defeated ($0672) is the win");
        assert!(o2.done, "the win must end the episode");
        assert!(o2.reward > 1000.0, "win jackpot should fire, got {}", o2.reward);
    }

    #[test]
    fn zelda_ending_song_also_counts_as_win() {
        let weights = HashMap::new();
        let mut r = build_reward("zelda", &weights).unwrap();
        let mut ram = zram();
        ram[0x066F] = 0x33;
        ram[0x0670] = 0xFF;
        let _ = r.compute(&ram, 0, false);
        ram[0x0609] = 0x10; // ending theme = Zelda rescued
        let o = r.compute(&ram, 0, false);
        assert!(r.episode_success() && o.done, "ending song is a win");
    }

    #[test]
    fn zelda_win_bonus_fires_once() {
        let weights = HashMap::new();
        let mut r = build_reward("zelda", &weights).unwrap();
        let mut ram = zram();
        ram[0x066F] = 0x33;
        ram[0x0670] = 0xFF;
        let _ = r.compute(&ram, 0, false);
        ram[0x0672] = 1;
        let o1 = r.compute(&ram, 0, false);
        let o2 = r.compute(&ram, 0, false); // win latched — no second jackpot
        assert!(o1.reward > o2.reward + 1000.0, "win bonus must not re-fire");
    }

    #[test]
    fn zelda_item_cycle_mash_pays_at_most_once_per_window() {
        // 2026-12-17: item_cycle paid +0.5 on EVERY B-item change
        // ($0656 != prev, both nonzero) with no direction or rate gate --
        // select-mashing between two B items earned +0.5 per step,
        // indefinitely. Now it pays only on a FORWARD (increasing)
        // B-item change AND at most once per ITEM_CYCLE_MIN_INTERVAL_
        // STEPS, so the mash 1<->2 pays on the first 1->2 step, goes
        // quiet for the rest of the window, and never pays the 2->1 leg.
        let mut weights = HashMap::new();
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("motion".to_string(), 0.0);
        weights.insert("stagnation".to_string(), 0.0);
        let mut r = build_reward("zelda", &weights).unwrap();
        let mut ram = zram();
        ram[0x0656] = 0x01; // B item A
        let _ = r.compute(&ram, 0, false); // anchor
        // Mash: 1 -> 2 -> 1 -> 2 ... every step.
        let mut payments = 0;
        let mut last_payment_step: i64 = -1000;
        let mut first_step_paid = false;
        for step in 0..60 {
            ram[0x0656] = if step % 2 == 0 { 0x02 } else { 0x01 };
            let o = r.compute(&ram, 0, false);
            if (o.reward - 0.5).abs() < 1e-6 {
                payments += 1;
                assert!(
                    step as i64 - last_payment_step >= 30,
                    "item_cycle paid twice within the 30-step window \
                     (steps {} and {})",
                    last_payment_step,
                    step
                );
                last_payment_step = step as i64;
                if step == 0 {
                    first_step_paid = true;
                }
            } else {
                assert!(
                    o.reward.abs() < 1e-6,
                    "mash step {} must be silent (item_cycle is the only \
                     live signal), got {}",
                    step,
                    o.reward
                );
            }
        }
        assert!(
            first_step_paid,
            "a legitimate forward cycle (1->2) must still pay +0.5"
        );
        assert!(
            payments <= 2,
            "60 mash steps must pay at most twice (once per window), got {}",
            payments
        );
    }

    #[test]
    fn zelda_new_item_ignores_renewable_ammo_counters() {
        // 2026-12-17 audit (Z2): $0658 (bombs) and $0659 (arrows) sit in
        // the $0657..$0666 inventory window and are RENEWABLE ammo
        // counters -- the 0->N "acquisition" shape re-fires on every
        // buy/drop-replenish cycle (+80 per cycle in the tuned profile).
        // They are masked out of new_item; the unmasked item bytes keep
        // paying, and the ammo bytes keep paying their own item_used
        // drain signal.
        let mut weights = HashMap::new();
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("stagnation".to_string(), 0.0);
        let mut r = build_reward("zelda", &weights).unwrap();
        let mut ram = zram();
        ram[0x066F] = 0x33; // alive
        ram[0x0670] = 0xFF;
        let _ = r.compute(&ram, 0, false); // anchor: empty inventory
        // Bombs appear "from nothing" -- the farmable acquisition shape.
        ram[0x0658] = 4;
        let o = r.compute(&ram, 0, false);
        assert!(
            o.reward.abs() < 1e-6,
            "a bomb-counter 0->N must not pay new_item, got {}",
            o.reward
        );
        // Drain (pays item_used, its own signal) then replenish:
        // the replenish leg must NOT re-fire new_item.
        ram[0x0658] = 0;
        let o = r.compute(&ram, 0, false);
        assert!(
            (o.reward - 12.0).abs() < 1e-6,
            "bomb drain must pay item_used only (4 x 3.0), got {}",
            o.reward
        );
        ram[0x0658] = 4;
        let o = r.compute(&ram, 0, false);
        assert!(
            o.reward.abs() < 1e-6,
            "the replenish leg of an ammo cycle must not pay new_item, got {}",
            o.reward
        );
        // Same for arrows.
        ram[0x0659] = 30;
        let o = r.compute(&ram, 0, false);
        assert!(
            o.reward.abs() < 1e-6,
            "an arrow-counter 0->N must not pay new_item, got {}",
            o.reward
        );
        // Control: a genuinely non-renewable item byte in the same window
        // still pays new_item on first acquisition.
        ram[0x065A] = 1;
        let o = r.compute(&ram, 0, false);
        assert!(
            (o.reward - 25.0).abs() < 1e-6,
            "an unmasked item byte's first acquisition must still pay \
             new_item (25.0), got {}",
            o.reward
        );
    }

    #[test]
    fn zelda_heart_recovery_mash_pays_at_most_once_per_window() {
        // 2026-12-17 audit (Z3): heart_recovery paid per event with no
        // rate gate, and heart drops from respawning enemies are
        // renewable -- a fight/fade/collect mash farmed +20/heart in the
        // tuned profile forever. Now at most one payment per
        // HEART_RECOVERY_MIN_INTERVAL_STEPS, under-payment direction,
        // and a single legitimate recovery still pays.
        let mut weights = HashMap::new();
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("stagnation".to_string(), 0.0);
        let mut r = build_reward("zelda", &weights).unwrap();
        let mut ram = zram();
        ram[0x066F] = 0x33; // 3 of 3 hearts
        ram[0x0670] = 0xFF;
        let _ = r.compute(&ram, 0, false); // anchor
        // Mash: 2 hearts <-> 3 hearts every step. Current hearts are the
        // LOW nibble; toggling the high one would move max hearts and pay
        // heart_container instead. The up-leg (0x32 -> 0x33) is the
        // recovery event (+5.0 = weight 5 x 1 heart); the
        // down-leg pays damage (-5.0), never recovery.
        let mut payments = 0;
        let mut last_payment_step: i64 = -1000;
        let mut first_recovery_paid = false;
        for step in 0..60 {
            ram[0x066F] = if step % 2 == 0 { 0x32 } else { 0x33 };
            let o = r.compute(&ram, 0, false);
            if (o.reward - 5.0).abs() < 1e-6 {
                payments += 1;
                assert!(
                    step as i64 - last_payment_step >= 30,
                    "heart_recovery paid twice within the 30-step window \
                     (steps {} and {})",
                    last_payment_step,
                    step
                );
                last_payment_step = step as i64;
                if step == 1 {
                    first_recovery_paid = true;
                }
            } else {
                assert!(
                    o.reward.abs() < 1e-6 || (o.reward + 5.0).abs() < 1e-6,
                    "mash step {} must be damage-only (-5.0) or a gated \
                     silent up-leg (0.0), got {}",
                    step,
                    o.reward
                );
            }
        }
        assert!(
            first_recovery_paid,
            "a single legitimate heart recovery must still pay +5.0"
        );
        assert!(
            payments <= 2,
            "60 mash steps must pay heart_recovery at most twice (once \
             per window), got {}",
            payments
        );
    }

    #[test]
    fn zelda_rupee_mash_pays_at_most_once_per_window() {
        // 2026-12-17 audit (Z3): rupee_collected paid per event with no
        // rate gate and screens respawn pickups on re-entry -- a
        // leave-and-return walk farmed rupee_weight per event forever.
        // Now at most one payment per RUPEE_MIN_INTERVAL_STEPS (10),
        // under-payment direction, and a single legitimate pickup still
        // pays.
        let mut weights = HashMap::new();
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("stagnation".to_string(), 0.0);
        let mut r = build_reward("zelda", &weights).unwrap();
        let mut ram = zram();
        let _ = r.compute(&ram, 0, false); // anchor: 0 rupees
        // Mash: 0 <-> 1 rupee every step. Only the up-leg (+2.0 = weight
        // 2 x 1 rupee) is the pickup event; the down-leg pays nothing.
        let mut payments = 0;
        let mut last_payment_step: i64 = -1000;
        let mut first_pickup_paid = false;
        for step in 0..60 {
            ram[0x066D] = if step % 2 == 0 { 1 } else { 0 };
            let o = r.compute(&ram, 0, false);
            if (o.reward - 2.0).abs() < 1e-6 {
                payments += 1;
                assert!(
                    step as i64 - last_payment_step >= 10,
                    "rupee paid twice within the 10-step window (steps {} \
                     and {})",
                    last_payment_step,
                    step
                );
                last_payment_step = step as i64;
                if step == 0 {
                    first_pickup_paid = true;
                }
            } else {
                assert!(
                    o.reward.abs() < 1e-6,
                    "rupee down-step {} must be silent, got {}",
                    step,
                    o.reward
                );
            }
        }
        assert!(
            first_pickup_paid,
            "a single legitimate rupee pickup must still pay +2.0"
        );
        assert!(
            payments == 6,
            "60 mash steps must pay exactly 6 rupee pickups (steps \
             0,10,20,30,40,50), got {}",
            payments
        );
    }

    #[test]
    fn zelda_ganon_reached_requires_exact_one_hot_track() {
        // 2026-12-17 audit (Z6): the milestone bit-ANDed the one-hot
        // song byte, so any track code sharing the 0x02 bit (0x03 =
        // Ganon-fight | bit0) paid +30000 (profile weight) without the
        // Ganon fight existing. Equality is the one-hot argument the
        // win test already makes three lines below.
        let mut weights = HashMap::new();
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("stagnation".to_string(), 0.0);
        let mut r = build_reward("zelda", &weights).unwrap();
        let mut ram = zram();
        ram[0x066F] = 0x33; // alive
        ram[0x0670] = 0xFF;
        let _ = r.compute(&ram, 0, false); // anchor (boot frame)
        // A track code SHARING the Ganon-fight bit must not pay.
        ram[0x0609] = 0x03;
        let o = r.compute(&ram, 0, false);
        assert!(
            o.reward.abs() < 1e-6,
            "a bit-sharing track code (0x03) must not pay ganon_reached, \
             got {}",
            o.reward
        );
        assert!(
            !r.episode_success(),
            "a bit-sharing track code must not latch the milestone"
        );
        // Positive control: the exact Ganon-fight track still pays.
        ram[0x0609] = 0x02;
        let o = r.compute(&ram, 0, false);
        assert!(
            (o.reward - 5000.0).abs() < 1e-6,
            "the exact Ganon-fight track (0x02) must pay ganon_reached \
             (5000.0), got {}",
            o.reward
        );
        assert!(
            !r.episode_success(),
            "reaching the Ganon fight is a milestone, not the win"
        );
    }

    #[test]
    fn zelda_warm_start_milestone_back_catalog_pays_nothing_on_boot_frame() {
        // 2026-12-17 audit (Z10), mirroring
        // mario_warm_start_mid_death_pays_nothing_on_boot_frame: Zelda
        // had NO boot-frame suppression, so a CONTINUE-menu warm start
        // restoring a mid-game state lump-paid the whole milestone
        // back-catalog on the first post-restore step. Now the boot
        // frame latches already-true milestones SILENTLY (skipped, never
        // paid -- Mario's checkpoint-cursor semantics); milestones
        // reached through play still pay.
        let mut weights = HashMap::new();
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("stagnation".to_string(), 0.0);
        // Zeroed so the pins below isolate the MILESTONE lump: with the
        // default weight, the 0x0671 byte would also carry the separate
        // per-piece triforce signal (8 x 50), which is not what this
        // test is about.
        weights.insert("triforce_piece".to_string(), 0.0);
        let mut r = build_reward("zelda", &weights).unwrap();
        let mut ram = zram();
        // Restored mid-game: alive, all 8 fragments, already inside
        // Level 9, Ganon-fight theme playing, Ganon still alive.
        ram[0x066F] = 0x33;
        ram[0x0670] = 0xFF;
        ram[0x0671] = 0xFF;
        ram[0x0010] = 9;
        ram[0x0609] = 0x02;
        let boot = r.compute(&ram, 0, false);
        assert!(
            !boot.done && boot.reward.abs() < 1e-6,
            "the boot frame must not lump-pay the milestone back-catalog \
             or end the episode, got reward={} done={}",
            boot.reward,
            boot.done
        );
        // The silently-latched milestones must stay latched: later
        // no-change steps pay nothing either.
        for _ in 0..3 {
            let o = r.compute(&ram, 0, false);
            assert!(
                o.reward.abs() < 1e-6,
                "post-boot steps must not re-fire the skipped milestones, \
                 got {}",
                o.reward
            );
        }
        // A real death after the warm start still pays exactly once
        // (the death gate itself is anchored-safe on the boot frame;
        // this pins that the latch did not weaken later detection).
        // The step also carries the 3-heart damage delta (-15), so the
        // total is negative; what matters is done and no second payment.
        ram[0x066F] = 0x30; // current hearts (low nibble) -> 0
        ram[0x0670] = 0x00; // partial heart drains -> dead
        let dead = r.compute(&ram, 0, false);
        assert!(
            dead.done && dead.reward < 0.0,
            "a real death after a warm start must pay the penalty and \
             end the episode, got reward={} done={}",
            dead.reward,
            dead.done
        );
        let after = r.compute(&ram, 0, false);
        assert!(
            after.reward.abs() < 1e-6,
            "the died latch must prevent a second penalty, got {}",
            after.reward
        );
        // Positive control on a FRESH instance: the same milestone bytes
        // reached through play (written after the boot frame) pay.
        let mut r2 = build_reward("zelda", &weights).unwrap();
        let mut ram2 = zram();
        ram2[0x066F] = 0x33;
        ram2[0x0670] = 0xFF;
        let _ = r2.compute(&ram2, 0, false); // boot: nothing satisfied
        ram2[0x0671] = 0xFF;
        ram2[0x0010] = 9;
        ram2[0x0609] = 0x02;
        let played = r2.compute(&ram2, 0, false);
        assert!(
            (played.reward - (3000.0 + 5000.0 + 5000.0 + 15.0)).abs() < 1e-6,
            "milestones reached through play must pay in full \
             (3000 all_fragments + 5000 level9_enter + 5000 ganon_reached \
             + 15 dungeon_enter), got {}",
            played.reward
        );
    }

    #[test]
    fn mario_death_once_only() {
        let mut weights = HashMap::new();
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();
        ram[0x075A] = 1;
        let _ = r.compute(&ram, 0, false); // live first frame anchors baselines
        ram[0x000E] = 0x0B; // dying state
        let o1 = r.compute(&ram, 0, false);
        assert!(o1.done);
        let o2 = r.compute(&ram, 0, false);
        // second step should NOT re-apply -15 death penalty (guarded by died flag)
        assert!(o2.reward > o1.reward);
    }

    #[test]
    fn mario_warm_start_mid_death_pays_nothing_on_boot_frame() {
        // 2026-12-17: a warm start restored mid-death-animation
        // ($000E == 0x0B) paid the full death penalty on the boot frame --
        // a death the agent did not earn in this episode. The death check
        // now skips the boot frame only; detection on later frames is
        // unchanged, so a death reached through normal play still pays
        // exactly once (pinned by mario_death_once_only).
        let mut weights = HashMap::new();
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();
        ram[0x000E] = 0x0B; // restored mid-death-animation
        ram[0x075A] = 1;
        let boot = r.compute(&ram, 0, false);
        assert!(
            !boot.done && boot.reward.abs() < 1e-6,
            "boot frame must not pay a death penalty or end the episode, \
             got reward={} done={}",
            boot.reward,
            boot.done
        );
        // A death on a LATER frame, reached through play, pays exactly once.
        ram[0x000E] = 0x00; // back alive
        let _ = r.compute(&ram, 0, false);
        ram[0x000E] = 0x0B; // dies for real
        let dead = r.compute(&ram, 0, false);
        assert!(
            dead.done && (dead.reward + 15.0).abs() < 1e-6,
            "a real death must pay -15 exactly once, got reward={} done={}",
            dead.reward,
            dead.done
        );
        let after = r.compute(&ram, 0, false);
        assert!(
            after.reward > dead.reward,
            "the died latch must prevent a second penalty"
        );
    }

    #[test]
    fn mario_forward_rewards_only_new_progress() {
        // Verify the visited_x_max gating: walking forward then
        // backward should reward only the forward portion, not punish
        // the backtrack. Confirms the agent can retreat to time a
        // jump without losing reward.
        let mut weights = HashMap::new();
        weights.insert("forward_progress".to_string(), 1.0);
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();

        // Initial position: x = 0x0040 (page 0, low 64).
        ram[0x006D] = 0; ram[0x0086] = 0x40;
        let _ = r.compute(&ram, 0, false);   // first_step seeds prev_x

        // Step right: x = 0x0050 → forward delta = 16, all new.
        // Reward includes a small time_penalty (~-0.01) so allow slop.
        ram[0x0086] = 0x50;
        let o1 = r.compute(&ram, 0, false);
        assert!((o1.reward - 16.0).abs() < 1.0,
                "expected forward ~+16 on new progress, got {}", o1.reward);

        // Step LEFT: x = 0x0048. max_x is still 0x50, so no new
        // progress → forward reward is 0 (NOT -8, the old behavior).
        ram[0x0086] = 0x48;
        let o2 = r.compute(&ram, 0, false);
        // time_penalty is the only non-zero contribution; forward = 0.
        // Default mario time_penalty is -0.01 (per impl); allow some slop.
        assert!(o2.reward.abs() < 1.0,
                "backtrack should yield ~0 forward reward, got {}", o2.reward);

        // Step right past previous max: x = 0x0058 → only the part
        // beyond max_x_visited (0x50) is new = 8.
        ram[0x0086] = 0x58;
        let o3 = r.compute(&ram, 0, false);
        assert!((o3.reward - 8.0).abs() < 1.0,
                "should reward only new progress beyond max (=8), got {}", o3.reward);
    }

    #[test]
    fn mario_score_drop_is_clamped_not_penalized() {
        // Regression guard: SMB's on-screen score is decoded digit-by-digit
        // from RAM $07DE-$07E3 and rolls over from 999999 back to 000000
        // once the 6-digit counter overflows during a long/high-scoring
        // episode. Before this fix, the "score" term was the only
        // score-delta reward in the file that was NOT clamped to
        // non-negative, so a rollover (or any transient misread) produced
        // an unbounded negative spike (~0.025 * -999900) with no
        // corresponding death/termination. Every other hand-authored
        // game's score term (Contra, Castlevania, Metroid, KungFu,
        // KidIcarus, DoubleDragon) clamps with `.max(0)`; Mario must too.
        let mut weights = HashMap::new();
        weights.insert("score_delta".to_string(), 1.0);
        weights.insert("forward_progress".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("checkpoint_scale".to_string(), 0.0);

        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();
        // Keep x, lives, and player_state constant throughout so the
        // score term is the only non-zero contribution.
        ram[0x006D] = 0;
        ram[0x0086] = 0x40;
        let _ = r.compute(&ram, 0, false); // first_step seeds prev_score=0

        // Score climbs to 999900 (digits 9,9,9,9,0,0 at $07DE-$07E3).
        ram[0x07DE] = 9;
        ram[0x07DF] = 9;
        ram[0x07E0] = 9;
        ram[0x07E1] = 9;
        ram[0x07E2] = 0;
        ram[0x07E3] = 0;
        let up = r.compute(&ram, 0, false);
        assert!(
            (up.reward - 999900.0).abs() < 1.0,
            "expected the positive score delta to pass through unclamped, got {}",
            up.reward
        );

        // Score wraps back to 000000 — a real NES rollover, or any
        // transient misread of the digit window. The agent is still
        // alive (no death/lives-drop), so this must NOT punch a huge
        // negative reward through.
        ram[0x07DE] = 0;
        ram[0x07DF] = 0;
        ram[0x07E0] = 0;
        ram[0x07E1] = 0;
        ram[0x07E2] = 0;
        ram[0x07E3] = 0;
        let wrap = r.compute(&ram, 0, false);
        assert!(
            wrap.reward >= 0.0,
            "a decreasing/wrapped score must be clamped to a non-negative \
             reward contribution, got {} (unclamped would be ~-999900)",
            wrap.reward
        );
        assert!(!wrap.done, "a score wraparound alone must not end the episode");
    }

    #[test]
    fn smb_checkpoint_tables_aligned_to_area_bytes() {
        // Regression guard for the area-byte misalignment fixed
        // 2026-06-25. `checkpoints_for` keys off the raw AREA byte
        // ($0760), verified by replaying a 1-1-clearing policy:
        //   area 0 = 1-1, area 1 = 1-2 ENTRANCE (short), area 2 = 1-2
        //   UNDERGROUND MAIN (the obstacle ladder's real home).
        // The underground ladder MUST live on area 2, not the entrance
        // (area 1) — the bug left the underground (where the policy
        // stalls at x~980) with zero dense signal.
        assert_eq!(MarioReward::checkpoints_for(0, 0), MarioReward::LEVEL_1_1);
        assert!(
            MarioReward::checkpoints_for(0, 1).is_empty(),
            "area byte 1 (1-2 entrance) must carry no dense table"
        );
        assert_eq!(
            MarioReward::checkpoints_for(0, 2),
            MarioReward::LEVEL_1_2,
            "area byte 2 (1-2 underground main) must carry the obstacle ladder"
        );
        assert!(!MarioReward::checkpoints_for(0, 2).is_empty());
    }

    #[test]
    fn smb_dense_checkpoint_fires_in_underground_not_entrance() {
        // End-to-end through compute(): the dense 1-2 ladder fires in the
        // underground main (area byte 2) and stays silent in the brief
        // entrance (area byte 1). x is packed ($006D<<8 | $0086); the
        // first checkpoint is x=400 (=0x190).
        let mut weights = HashMap::new();
        weights.insert("checkpoint_scale".to_string(), 1.0);
        weights.insert("forward_progress".to_string(), 0.0); // isolate checkpoint
        weights.insert("time_penalty".to_string(), 0.0);

        // Underground main (area byte 2): crossing x=400 fires +50.
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();
        ram[0x075F] = 0;
        ram[0x0760] = 2; // world 1, area byte 2 (underground main)
        ram[0x006D] = 0;
        ram[0x0086] = 0x10; // x=16, before first checkpoint
        let _ = r.compute(&ram, 0, false); // seed first_step
        ram[0x006D] = 1;
        ram[0x0086] = 0x90; // x=0x190=400 -> crosses checkpoint[0]
        let under = r.compute(&ram, 0, false);

        // Entrance (area byte 1): same crossing fires nothing.
        let mut r2 = build_reward("mario", &weights).unwrap();
        let mut ram2 = zram();
        ram2[0x075F] = 0;
        ram2[0x0760] = 1; // world 1, area byte 1 (entrance)
        ram2[0x006D] = 0;
        ram2[0x0086] = 0x10;
        let _ = r2.compute(&ram2, 0, false);
        ram2[0x006D] = 1;
        ram2[0x0086] = 0x90; // x=400
        let entrance = r2.compute(&ram2, 0, false);

        assert!(
            under.reward - entrance.reward >= 49.0,
            "underground (area 2) must fire the ~+50 dense checkpoint that \
             the entrance (area 1) does not: underground={} entrance={}",
            under.reward,
            entrance.reward
        );
    }

    #[test]
    fn smb_checkpoint_cursor_resets_on_area_transition() {
        // THE mechanism the area-byte fix depends on in real play: the
        // agent enters 1-2 at area byte 1 (empty table), then transitions
        // mid-episode to area byte 2 (the underground ladder). The
        // checkpoint cursor MUST reset on that 1->2 transition for the
        // LEVEL_1_2 ladder to ever fire. The other tests seed a single
        // area byte, so this transition-reset path was untested — and
        // deleting the reset clause would silently break the fix while
        // they still pass. This crosses the transition within ONE reward
        // instance and asserts the ladder fires only after it.
        let mut weights = HashMap::new();
        weights.insert("checkpoint_scale".to_string(), 1.0);
        weights.insert("forward_progress".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();

        // Enter at area byte 1 (1-2 entrance), low x → seed first_step.
        ram[0x075F] = 0;
        ram[0x0760] = 1;
        ram[0x006D] = 0;
        ram[0x0086] = 0x10;
        let _ = r.compute(&ram, 0, false);
        // Cross x=400 in the entrance: empty table → nothing fires.
        ram[0x006D] = 1;
        ram[0x0086] = 0x90;
        let in_entrance = r.compute(&ram, 0, false);
        assert!(
            in_entrance.reward.abs() < 1e-6,
            "entrance (area 1) must fire no checkpoint, got {}",
            in_entrance.reward
        );
        // Transition to area byte 2 (underground), x resets low. This is
        // the world/level change that must reset the cursor.
        ram[0x0760] = 2;
        ram[0x006D] = 0;
        ram[0x0086] = 0x10;
        let _ = r.compute(&ram, 0, false);
        // Now cross x=400 in the underground: the ladder's first
        // checkpoint must fire (+50) — proving the cursor reset.
        ram[0x006D] = 1;
        ram[0x0086] = 0x90;
        let after_transition = r.compute(&ram, 0, false);
        assert!(
            (after_transition.reward - 50.0).abs() < 1e-6,
            "after the 1->2 area transition the underground ladder must \
             re-fire from x=400 (+50); cursor reset failed if this is 0. \
             got {}",
            after_transition.reward
        );
    }

    #[test]
    fn smb_coin_room_round_trip_does_not_repay_checkpoints() {
        // 2026-12-17: the transition handler reset the checkpoint cursor
        // on ANY (world, area) byte change. 1-1's underground coin room
        // flips $0760 while $075C (displayed level) still reads 1-1 and x
        // restarts small inside, so piping out and back re-paid every
        // 1-1 rung <= the return x (~+550 x checkpoint_scale per round
        // trip, farmable). The fix scopes the cursor reset to the level
        // identity ($075F + $075C): same level, different sub-area ->
        // the cursor (and the forward max) survive the trip.
        let mut weights = HashMap::new();
        weights.insert("checkpoint_scale".to_string(), 1.0);
        weights.insert("forward_progress".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();
        // 1-1 main (area 0, display level 0). Seed at x=0.
        ram[0x075F] = 0;
        ram[0x075C] = 0;
        ram[0x0760] = 0;
        ram[0x006D] = 0;
        ram[0x0086] = 0x00;
        let _ = r.compute(&ram, 0, false);
        // Run right to x=1716: the cursor walk pays the 350/720/1100/1640
        // rungs in this one step (+550).
        ram[0x006D] = 6;
        ram[0x0086] = 0xB4; // x = 6*256 + 180 = 1716
        let run = r.compute(&ram, 0, false);
        assert!(
            (run.reward - 550.0).abs() < 1e-6,
            "forward 1-1 play must pay the first four rungs (+550), got {}",
            run.reward
        );
        // Drop into the coin room: $0760 flips, x restarts small, the
        // displayed level is UNCHANGED. The cursor must survive.
        ram[0x0760] = 0x02; // sub-area table
        ram[0x006D] = 0;
        ram[0x0086] = 0x20; // x=32 inside the coin room
        let in_room = r.compute(&ram, 0, false);
        assert!(
            in_room.reward.abs() < 1e-6,
            "entering the 1-1 coin room must pay nothing (cursor kept, x \
             below the next rung), got {}",
            in_room.reward
        );
        // Pipe back out into 1-1 main just past the entrance: the old
        // code re-paid 350+720+1100+1640 here; the fix pays nothing.
        ram[0x0760] = 0;
        ram[0x006D] = 6;
        ram[0x0086] = 0xC8; // x = 6*256 + 200 = 1736
        let back = r.compute(&ram, 0, false);
        assert!(
            back.reward.abs() < 1e-6,
            "returning to 1-1 past already-paid rungs must NOT re-pay \
             them, got {}",
            back.reward
        );
    }

    #[test]
    fn smb_new_level_still_resets_checkpoint_cursor() {
        // The other half of the 2026-12-17 level-scoping fix: a genuine
        // level-identity change must STILL reset the cursor so 1-2+ ever
        // produce checkpoint signal. Both identity legs are pinned -- the
        // world byte changing (1-1 -> 2-1) and the displayed level
        // changing with the world byte held (2-1 -> 2-2).
        let mut weights = HashMap::new();
        weights.insert("checkpoint_scale".to_string(), 1.0);
        weights.insert("forward_progress".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();
        // 1-1: pay rungs up to x=1716 (cursor parked at rung 4).
        ram[0x075F] = 0;
        ram[0x075C] = 0;
        ram[0x0760] = 0;
        ram[0x006D] = 0;
        ram[0x0086] = 0x00;
        let _ = r.compute(&ram, 0, false);
        ram[0x006D] = 6;
        ram[0x0086] = 0xB4; // x=1716 -> +550
        let _ = r.compute(&ram, 0, false);
        // New level via the WORLD byte (1-1 -> 2-1), x restarts small.
        ram[0x075F] = 1;
        ram[0x0760] = 0;
        ram[0x006D] = 0;
        ram[0x0086] = 0x10; // x=16
        let _ = r.compute(&ram, 0, false);
        // Cross 2-1's first rung (x=400): must fire (+50) -- proof the
        // cursor reset on the level change.
        ram[0x006D] = 1;
        ram[0x0086] = 0x90; // x=400
        let second = r.compute(&ram, 0, false);
        assert!(
            (second.reward - 50.0).abs() < 1e-6,
            "a NEW level must re-arm the ladder (2-1's +50 at x=400), \
             got {}",
            second.reward
        );
        // New level via the DISPLAYED-LEVEL byte (2-1 -> 2-2, world byte
        // held at 1): also a level-identity change, also resets.
        ram[0x075C] = 1;
        ram[0x0760] = 2;
        ram[0x006D] = 0;
        ram[0x0086] = 0x10;
        let _ = r.compute(&ram, 0, false);
        ram[0x006D] = 1;
        ram[0x0086] = 0x00; // x=256 -> GENERIC_LADDER[0] = +40
        let third = r.compute(&ram, 0, false);
        assert!(
            (third.reward - 40.0).abs() < 1e-6,
            "a displayed-level change (2-1 -> 2-2) must reset the cursor \
             too (generic +40 at x=256), got {}",
            third.reward
        );
    }

    #[test]
    fn smb_checkpoint_tables_strictly_ascending() {
        // The compute() checkpoint loop is a single forward cursor that
        // breaks on the first threshold above x — correctness REQUIRES
        // each table be strictly ascending. Guards hand-inserted entries
        // (e.g. the 1150 bridge) against a future ordering typo.
        for (name, table) in [
            ("LEVEL_1_1", MarioReward::LEVEL_1_1),
            ("LEVEL_1_2", MarioReward::LEVEL_1_2),
            ("LEVEL_1_3", MarioReward::LEVEL_1_3),
            ("LEVEL_1_4", MarioReward::LEVEL_1_4),
        ] {
            for w in table.windows(2) {
                assert!(
                    w[0].0 < w[1].0,
                    "{name} checkpoint thresholds must be strictly \
                     ascending; found {} then {}",
                    w[0].0,
                    w[1].0
                );
            }
        }
        // World 1 levels 1-3 (area 3) and 1-4 (area 4) are calibrated;
        // 2-1 has its own calibrated table; every other uncalibrated
        // level gets the generic every-256px ladder (never again a
        // reward desert — the World-2 fallthrough that cost 2-1
        // seventeen machine-hours).
        assert_eq!(MarioReward::checkpoints_for(0, 3), MarioReward::LEVEL_1_3);
        assert_eq!(MarioReward::checkpoints_for(0, 4), MarioReward::LEVEL_1_4);
        assert_eq!(MarioReward::checkpoints_for(1, 0), MarioReward::LEVEL_2_1);
        assert_eq!(
            MarioReward::checkpoints_for(2, 0),
            MarioReward::GENERIC_LADDER
        );
    }

    #[test]
    fn contra_progress_and_completion_signals() {
        // Isolate the new screen_progress + completion signals by zeroing
        // forward/score/time so only the milestone terms contribute.
        let mut weights = HashMap::new();
        weights.insert("forward_progress".to_string(), 0.0);
        weights.insert("score_delta".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("death_penalty".to_string(), 0.0);
        weights.insert("screen_progress_bonus".to_string(), 10.0);
        weights.insert("completion_bonus".to_string(), 100.0);
        weights.insert("clear_screen".to_string(), 5.0);
        let mut r = build_reward("contra", &weights).unwrap();
        let mut ram = zram();
        ram[0x0032] = 3; // lives (avoid spurious death)

        // First step seeds prev/max at screen 0.
        ram[0x0064] = 0;
        let _ = r.compute(&ram, 0, false);
        assert!(!r.episode_success());

        // Advance one screen → screen_progress fires (+10), no completion.
        ram[0x0064] = 1;
        let o1 = r.compute(&ram, 0, false);
        assert!((o1.reward - 10.0).abs() < 1e-6,
                "new max screen should reward +10, got {}", o1.reward);
        assert!(!r.episode_success());

        // Backtrack → no new max, zero progress reward (can't be farmed).
        ram[0x0064] = 0;
        let o2 = r.compute(&ram, 0, false);
        assert!(o2.reward.abs() < 1e-6, "backtrack should not reward, got {}", o2.reward);

        // Reach the clear screen → progress for the 1→5 jump (+40) plus
        // completion (+100); episode_success flips true.
        ram[0x0064] = 5;
        let o3 = r.compute(&ram, 0, false);
        assert!((o3.reward - 140.0).abs() < 1e-6,
                "clear should reward progress+completion = 140, got {}", o3.reward);
        assert!(r.episode_success(),
                "episode_success must be true after reaching clear_screen");

        // Completion fires once only.
        let o4 = r.compute(&ram, 0, false);
        assert!(o4.reward.abs() < 1e-6, "completion must not re-fire, got {}", o4.reward);
    }

    #[test]
    fn contra_completion_disabled_by_default() {
        // With no clear_screen weight set, the sentinel (255) keeps the
        // completion/win signal off so it can never falsely fire before
        // the real stage-end screen is measured.
        let weights = HashMap::new();
        let mut r = build_reward("contra", &weights).unwrap();
        let mut ram = zram();
        ram[0x0032] = 3;
        let _ = r.compute(&ram, 0, false);
        for s in 1u8..=254 {
            ram[0x0064] = s;
            let _ = r.compute(&ram, 0, false);
            assert!(!r.episode_success(),
                    "completion must stay disabled at screen {} when clear_screen unset", s);
        }
    }

    #[test]
    fn contra_clear_then_death_still_success() {
        // Contra's completion (reaching the measured stage-end screen) is a
        // durable latch that does NOT end the episode, so a genuine clear can be
        // followed by a later death. That must still count as success — the same
        // died-negation-after-durable-clear shape fixed for Mario in ISSUE-7.
        let mut weights = HashMap::new();
        weights.insert("forward_progress".to_string(), 0.0);
        weights.insert("score_delta".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("death_penalty".to_string(), 0.0);
        weights.insert("completion_bonus".to_string(), 100.0);
        weights.insert("clear_screen".to_string(), 5.0);
        let mut r = build_reward("contra", &weights).unwrap();
        let mut ram = zram();
        ram[0x0032] = 3; // lives
        ram[0x0064] = 0; // seed at screen 0
        let _ = r.compute(&ram, 0, false);
        // Reach the clear screen -> completion latches, success true.
        ram[0x0064] = 5;
        let _ = r.compute(&ram, 0, false);
        assert!(r.episode_success(), "reaching clear_screen must latch success");
        // Die afterwards (lives drop): the episode ends but the clear stands.
        ram[0x0032] = 2;
        let o = r.compute(&ram, 0, false);
        assert!(o.done, "a life lost must end the episode");
        assert!(
            r.episode_success(),
            "a real stage clear followed by a later death is still a success"
        );
    }

    #[test]
    fn castlevania_forward_rewards_only_new_progress() {
        // Same backtrack-no-penalty contract as the Mario test:
        // walking forward then back then forward should reward only
        // the genuinely-new progress, not penalize the retreat.
        let mut weights = HashMap::new();
        weights.insert("forward_progress".to_string(), 1.0);
        let mut r = build_reward("castlevania", &weights).unwrap();
        let mut ram = zram();
        ram[0x0044] = 16;  // start at full health so death doesn't fire

        // Initial: x_screen=0, x=0x40 → progress = 64.
        ram[0x003F] = 0; ram[0x0040] = 0x40;
        let _ = r.compute(&ram, 0, false);

        // Walk right: x=0x60 → +32 new progress.
        ram[0x0040] = 0x60;
        let o1 = r.compute(&ram, 0, false);
        assert!((o1.reward - 32.0).abs() < 1.0,
                "expected forward ~+32, got {}", o1.reward);

        // Walk LEFT: x=0x50. max is still 0x60, so 0 forward
        // (NOT -16, the old buggy behavior).
        ram[0x0040] = 0x50;
        let o2 = r.compute(&ram, 0, false);
        assert!(o2.reward.abs() < 1.0,
                "backtrack should yield ~0 forward reward, got {}", o2.reward);

        // Walk past previous max: x=0x70 → +16 new progress
        // (only the part beyond the old max).
        ram[0x0040] = 0x70;
        let o3 = r.compute(&ram, 0, false);
        assert!((o3.reward - 16.0).abs() < 1.0,
                "should reward only NEW progress (=16), got {}", o3.reward);
    }

    #[test]
    fn mario_castle_clear_credits_completion_on_world_increment() {
        // F52: SMB castles (x-4) end with the axe/Bowser walk, not a
        // flagpole, so float_state never reaches 3. Beating 1-4 increments
        // the world byte ($075F); that transition must credit completion and
        // count as success (the flagpole predicate alone never could).
        let mut weights: HashMap<String, f64> = HashMap::new();
        weights.insert("completion_bonus".to_string(), 1000.0);
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();
        ram[0x075A] = 3; // lives (avoid the death path)
        ram[0x075F] = 0; // world byte 0 => world 1
        ram[0x075C] = 3; // display level 3 => x-4 castle (emulator-verified)
        let _ = r.compute(&ram, 0, false); // first step seeds prev state
        assert!(!r.episode_success(), "castle not cleared yet");
        // Beat the castle: world byte increments to 1 (world 2), level resets 0.
        ram[0x075F] = 1;
        ram[0x075C] = 0;
        let o = r.compute(&ram, 0, false);
        assert!(
            o.reward > 500.0,
            "castle clear must fire the completion bonus, got {}",
            o.reward
        );
        assert!(
            r.episode_success(),
            "beating a castle (world++ from x-4) must count as success"
        );
    }

    #[test]
    fn mario_warp_pipe_world_jump_is_not_a_castle_clear() {
        // F52 regression: a warp-zone pipe (1-2, display level 1) jumps the
        // world byte WITHOUT beating a castle. It must NOT fire completion or
        // count as success (the earlier fix wrongly credited every world rise).
        let mut weights: HashMap<String, f64> = HashMap::new();
        weights.insert("completion_bonus".to_string(), 1000.0);
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("forward_progress".to_string(), 0.0);
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();
        ram[0x075A] = 3;
        ram[0x075F] = 0; // world 1
        ram[0x075C] = 1; // display level 1 => x-2 (the warp-zone level)
        let _ = r.compute(&ram, 0, false);
        // Warp: world jumps to 3 (world 4), from x-2 — NOT a castle clear.
        ram[0x075F] = 3;
        ram[0x075C] = 0;
        let o = r.compute(&ram, 0, false);
        assert!(o.reward < 500.0, "a warp must not fire the completion bonus, got {}", o.reward);
        assert!(!r.episode_success(), "a warp-zone world jump is not a win");
    }

    #[test]
    fn mario_within_world_level_change_still_re_arms() {
        // Guard the F52 change: a within-world level change (1-1 -> 1-2, world
        // byte unchanged) must STILL re-arm completed=false so each flagpole
        // clear re-fires its own bonus — the working 1-1/1-2/1-3 recipe must be
        // untouched. Re-arm is now verified via the reward output (the 1-2
        // flagpole re-fires completion), NOT via episode_success, which is a
        // durable per-episode latch (`cleared_any`) that must survive the change.
        let mut weights: HashMap<String, f64> = HashMap::new();
        weights.insert("completion_bonus".to_string(), 1000.0);
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("forward_progress".to_string(), 0.0);
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();
        ram[0x075A] = 3;
        ram[0x075F] = 0; // world 1 throughout
        ram[0x0760] = 0; // 1-1
        let _ = r.compute(&ram, 0, false);
        ram[0x001D] = 3; // flagpole slide -> completion latches
        let o1 = r.compute(&ram, 0, false);
        assert!(o1.reward > 500.0, "1-1 flagpole must fire completion, got {}", o1.reward);
        assert!(r.episode_success(), "flagpole clear latches success");
        // Advance to 1-2 (area 2), world byte unchanged -> `completed` re-arms
        // for reward purposes, but the durable success latch must persist.
        ram[0x001D] = 0;
        ram[0x0760] = 2;
        let _ = r.compute(&ram, 0, false);
        assert!(
            r.episode_success(),
            "durable clear latch must survive the level change (curriculum can advance)"
        );
        // Touch the 1-2 flagpole -> completion must fire AGAIN, proving `completed`
        // re-armed (the working per-level bonus recipe is untouched).
        ram[0x001D] = 3;
        let o2 = r.compute(&ram, 0, false);
        assert!(
            o2.reward > 500.0,
            "re-armed `completed` must let the 1-2 flagpole re-fire completion, got {}",
            o2.reward
        );
    }

    #[test]
    fn mario_clear_then_level_change_then_death_is_success() {
        // ISSUE-7: an agent that clears 1-1 (flagpole), transitions to 1-2 (which
        // re-arms `completed`), then dies in 1-2 — the normal way a long SMB
        // episode ends — must STILL report episode_success. The old
        // `(completed || won) && !died` predicate scored every such real clear as
        // a failure, so the ga_ppo tile-mode curriculum (keyed on the rolling
        // stage_success_rate) could never advance despite agents reaching 1-2/1-3.
        let mut weights: HashMap<String, f64> = HashMap::new();
        weights.insert("completion_bonus".to_string(), 1000.0);
        weights.insert("time_penalty".to_string(), 0.0);
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();
        ram[0x075A] = 3; // lives
        ram[0x075F] = 0; // world 1
        ram[0x0760] = 0; // 1-1
        let _ = r.compute(&ram, 0, false); // seed prev state
        // Clear 1-1 via the flagpole slide.
        ram[0x001D] = 3;
        let _ = r.compute(&ram, 0, false);
        assert!(r.episode_success(), "flagpole clear must latch success");
        // Transition to 1-2 (area 2): re-arms `completed` to false.
        ram[0x001D] = 0;
        ram[0x0760] = 2;
        let _ = r.compute(&ram, 0, false);
        // Die in 1-2: lives drop -> death latches and the episode ends.
        ram[0x075A] = 2;
        let o = r.compute(&ram, 0, false);
        assert!(o.done, "a life lost must end the episode");
        assert!(
            r.episode_success(),
            "a real 1-1 clear followed by a later death is a curriculum success"
        );
    }

    #[test]
    fn mario_death_without_clear_is_not_success() {
        // Negative case: an episode that never touches a flagpole or beats a
        // castle and ends in death must NOT report success — `cleared_any` stays
        // false, so the durable latch cannot false-positive from a plain death.
        let weights: HashMap<String, f64> = HashMap::new();
        let mut r = build_reward("mario", &weights).unwrap();
        let mut ram = zram();
        ram[0x075A] = 3; // lives
        let _ = r.compute(&ram, 0, false); // seed prev state
        assert!(!r.episode_success(), "no clear yet -> not a success");
        // Die with no prior clear.
        ram[0x075A] = 2;
        let o = r.compute(&ram, 0, false);
        assert!(o.done, "a life lost must end the episode");
        assert!(!r.episode_success(), "death without any clear is not a success");
    }

    #[test]
    fn mario_level_id_maps_area_byte_to_displayed_level() {
        // $0760 is an internal AREA index, not a 0-indexed level. The
        // underground level sits at area byte 2 and must read "1-2"; the
        // old `area + 1` reported it as "1-3", over-counting the
        // curriculum by one level from the underground onward.
        let weights: HashMap<String, f64> = HashMap::new();
        let label_for = |area: u8| -> String {
            let mut r = build_reward("mario", &weights).unwrap();
            let mut ram = zram();
            ram[0x075F] = 0; // world byte 0 -> "1-..."
            ram[0x0760] = area; // internal area index
            r.compute(&ram, 0, false).level_id
        };
        assert_eq!(label_for(0), "1-1");
        assert_eq!(label_for(1), "1-1->2");
        assert_eq!(label_for(2), "1-2");
        assert_eq!(label_for(5), "1-3");
        assert_eq!(label_for(6), "1-4");
    }

    #[test]
    fn zelda_half_heart_is_not_death() {
        // Full-heart nibble 0 with a nonzero partial-heart byte ($0670)
        // means Link still has a sliver of health — not a death. Only when
        // the partial byte also reaches 0 is Link actually dead.
        let weights = HashMap::new();
        let mut r = build_reward("zelda", &weights).unwrap();
        let mut ram = zram();
        // Anchor: 3 max containers, 1 full heart, no partial.
        ram[0x066F] = 0x31; // high nibble = max = 3, low nibble = full = 1
        ram[0x0670] = 0x00;
        let _ = r.compute(&ram, 0, false);

        // Lose the last full heart but keep half a heart -> still alive.
        ram[0x066F] = 0x30; // full = 0
        ram[0x0670] = 0x80; // half heart remaining
        let o1 = r.compute(&ram, 0, false);
        assert!(!o1.done, "half heart remaining must not be declared death");

        // Lose the final half heart -> now dead.
        ram[0x0670] = 0x00;
        let o2 = r.compute(&ram, 0, false);
        assert!(o2.done, "zero full and zero partial hearts must be death");
    }

    #[test]
    fn contra_weapon_upgrade() {
        let weights = HashMap::new();
        let mut r = build_reward("contra", &weights).unwrap();
        let mut ram = zram();
        let _ = r.compute(&ram, 0, false);
        ram[0x00AA] = 1;
        let o = r.compute(&ram, 0, false);
        assert!(o.reward >= 5.0 - 0.01);
    }

    #[test]
    fn contra_forward_reward_tracks_fine_scroll_not_the_dead_byte() {
        // RAM_PLAYER_X was 0x0031 (verified live: constant 0 across 2000
        // frames of real varied play) until this fix moved it to 0x0065,
        // the fine-scroll register that empirically wraps 255->0 exactly
        // on every $0064 screen increment — matching the `screen*256 + x`
        // formula's own assumption. Before the fix this test's within-
        // screen movement would have scored zero forward reward.
        let mut weights = HashMap::new();
        weights.insert("forward_progress".to_string(), 1.0);
        weights.insert("score_delta".to_string(), 0.0);
        weights.insert("time_penalty".to_string(), 0.0);
        weights.insert("death_penalty".to_string(), 0.0);
        let mut r = build_reward("contra", &weights).unwrap();
        let mut ram = zram();
        ram[0x0032] = 3; // lives
        ram[0x0064] = 0; // screen
        ram[0x0065] = 10; // fine-scroll x
        let _ = r.compute(&ram, 0, false); // seeds prev_x/prev_screen

        // Within-screen movement (no screen-boundary crossing) must reward.
        ram[0x0065] = 40;
        let o1 = r.compute(&ram, 0, false);
        assert!((o1.reward - 30.0).abs() < 1e-6,
                "within-screen fine-scroll movement should reward +30, got {}",
                o1.reward);

        // A screen-boundary crossing (fine wraps low, screen increments)
        // must still reward the full 256*screen_delta + new-x amount.
        ram[0x0064] = 1;
        ram[0x0065] = 5;
        let o2 = r.compute(&ram, 0, false);
        assert!((o2.reward - (256.0 + 5.0 - 40.0)).abs() < 1e-6,
                "screen-boundary crossing should reward 256+5-40=221, got {}",
                o2.reward);
    }
}

// ==========================================================================
// The win-witness guard (2026-08-27)
//
// `WIN_WITNESS_LEDGER` is data, so the danger is that it becomes a
// decoration: a table describing nothing, kept green by a test that only
// reads it. These four tests exist to make that impossible. They drive the
// actual reward arms and require the ledger's labels to be TRUE OF THE CODE:
//
//   * totality — every id in REWARD_IDS is classified exactly once, so a new
//     arm cannot land unclassified;
//   * `Unwitnessed` arms must ACTUALLY be able to report success through the
//     named byte (a ledger row pointing at a dead predicate would be a lie in
//     the flattering direction);
//   * `Disarmed` arms must actually be unable to, under factory defaults;
//   * `Witnessed` arms must be exactly the four games with a receipted clear.
//
// A behaviour change that silently re-arms a disarmed win, or that moves a
// win onto a different byte, fails here.
// ==========================================================================
#[cfg(test)]
mod win_witness_guard {
    use super::*;

    fn zram() -> Vec<u8> {
        vec![0u8; 2048]
    }

    /// Every reward arm is classified, exactly once.
    ///
    /// This is the anti-vacuity spine: a ledger that simply omitted the
    /// awkward arms would pass every other test in this module.
    #[test]
    fn ledger_is_total_over_reward_ids() {
        let mut seen: Vec<&str> = WIN_WITNESS_LEDGER.iter().map(|r| r.reward_id).collect();
        seen.sort_unstable();
        let dup = seen.windows(2).find(|w| w[0] == w[1]);
        assert!(dup.is_none(), "duplicate ledger row: {dup:?}");

        for id in REWARD_IDS {
            assert!(
                win_witness(id).is_some(),
                "reward arm `{id}` has no WIN_WITNESS_LEDGER row. Every arm \
                 must be classified: a success it reports is either backed by \
                 a witnessed event here or it is UNCONFIRMED, and silence is \
                 not a third option."
            );
        }
        for row in WIN_WITNESS_LEDGER {
            assert!(
                REWARD_IDS.contains(&row.reward_id),
                "ledger row `{}` is not a real reward id",
                row.reward_id
            );
        }
        assert_eq!(WIN_WITNESS_LEDGER.len(), REWARD_IDS.len());
    }

    /// Every row says something: a non-empty predicate and a basis that
    /// names evidence, not a shrug.
    #[test]
    fn every_ledger_row_states_a_predicate_and_a_basis() {
        for row in WIN_WITNESS_LEDGER {
            assert!(
                row.predicate.len() > 12,
                "{}: predicate must name what episode_success() keys on",
                row.reward_id
            );
            assert!(
                row.basis.len() > 40,
                "{}: basis must cite the receipt (witnessed), the \
                 unwitnessed event (unwitnessed), or what holds it shut \
                 (disarmed)",
                row.reward_id
            );
        }
    }

    /// The four arms labelled `Witnessed` are exactly the games with a
    /// receipted clear in this repo, and no others.
    ///
    /// Pinning the SET both ways is the over-withdrawal guard: promoting an
    /// unwitnessed arm to `Witnessed` fails, and so does demoting SMB.
    #[test]
    fn witnessed_set_is_exactly_the_receipted_clears() {
        let mut got: Vec<&str> = WIN_WITNESS_LEDGER
            .iter()
            .filter(|r| r.status == WinWitness::Witnessed)
            .map(|r| r.reward_id)
            .collect();
        got.sort_unstable();
        assert_eq!(
            got,
            vec!["bubble_bobble", "excitebike", "mario", "tetris"],
            "the Witnessed set must match the witness ledger in \
             docs/research/UNWITNESSED_SEMANTICS_2026-08-27.md. Adding an arm \
             here claims a clear this repo can show a receipt for; removing \
             one throws away earned work."
        );
    }

    /// Each `Unwitnessed` arm can genuinely be driven to a reported success
    /// through the byte its ledger row names.
    ///
    /// Without this the label is unfalsifiable — a row could point at a dead
    /// predicate and nothing would notice. Each case writes ONLY the bytes
    /// the ledger row names, so if a win moves onto a different address this
    /// fails rather than quietly passing.
    #[test]
    fn unwitnessed_arms_can_actually_report_success() {
        let w = HashMap::new();

        // punch_out — $0001 rising above its first-step value. THE concrete
        // case: no bout win has ever been witnessed here, the byte is
        // falsified from the archived knockdown state, and it still drives
        // won/done/episode_success().
        let mut r = build_reward("punch_out", &w).unwrap();
        let mut ram = zram();
        ram[0x0398] = 0x60;
        ram[0x0392] = 0x60;
        r.compute(&ram, 0, false);
        assert!(!r.episode_success(), "punch_out must not start won");
        ram[0x0001] = 1;
        let out = r.compute(&ram, 0, false);
        assert!(
            r.episode_success() && out.done,
            "punch_out's win is still keyed on $0001; if this stopped being \
             true the ledger row is describing the wrong byte"
        );

        // kung_fu — an increase of $0058.
        let mut r = build_reward("kung_fu", &w).unwrap();
        let mut ram = zram();
        ram[0x04A6] = 0x30;
        ram[0x005C] = 3;
        r.compute(&ram, 0, false);
        assert!(!r.episode_success());
        ram[0x0058] = 1;
        r.compute(&ram, 0, false);
        assert!(r.episode_success(), "kung_fu's win is keyed on $0058");

        // kid_icarus — an increase of $0130 past the start stage.
        let mut r = build_reward("kid_icarus", &w).unwrap();
        let mut ram = zram();
        ram[0x00A6] = 7;
        r.compute(&ram, 0, false);
        assert!(!r.episode_success());
        ram[0x0130] = 1;
        r.compute(&ram, 0, false);
        assert!(r.episode_success(), "kid_icarus's win is keyed on $0130");

        // double_dragon — an increase of the mission byte (default $0030).
        let mut r = build_reward("double_dragon", &w).unwrap();
        let mut ram = zram();
        ram[0x03B4] = 64;
        ram[0x0043] = 2;
        ram[0x0030] = 1;
        r.compute(&ram, 0, false);
        assert!(!r.episode_success());
        ram[0x0030] = 2;
        r.compute(&ram, 0, false);
        assert!(
            r.episode_success(),
            "double_dragon's win is keyed on the mission_addr byte, which \
             hard-defaults to 48 = $0030"
        );

        // castlevania — boss meter >0 -> 0 WHILE $0028 == DRACULA_STAGE.
        let mut r = build_reward("castlevania", &w).unwrap();
        let mut ram = zram();
        ram[0x0044] = 16;
        ram[0x002A] = 3;
        ram[0x0028] = 0x12;
        ram[0x01A9] = 64;
        r.compute(&ram, 0, false);
        assert!(!r.episode_success());
        ram[0x01A9] = 0;
        r.compute(&ram, 0, false);
        assert!(
            r.episode_success(),
            "castlevania's win still needs BOTH unwitnessed halves: $01A9 \
             falling to 0 and $0028 == 0x12"
        );

        // metroid — the ending flag.
        let mut r = build_reward("metroid", &w).unwrap();
        let mut ram = zram();
        ram[0x0106] = 0x99;
        ram[0x0107] = 0x00;
        r.compute(&ram, 0, false);
        assert!(!r.episode_success());
        ram[0x0099] = 32; // MB_DEATH_HITS
        r.compute(&ram, 0, false);
        ram[0x007A] = 1;
        r.compute(&ram, 0, false);
        assert!(r.episode_success(), "metroid's win is keyed on $007A/$007B");

        // ducktales — a single-step money jump >= win_treasure_value.
        let mut r = build_reward("ducktales", &w).unwrap();
        let mut ram = zram();
        ram[0x00DD] = 3;
        r.compute(&ram, 0, false);
        assert!(!r.episode_success());
        for (i, c) in format!("{:07}", 1_000_000u64).bytes().enumerate() {
            ram[0x0324 + i] = c - b'0';
        }
        r.compute(&ram, 0, false);
        assert!(
            r.episode_success(),
            "ducktales' win is keyed on the money-jump threshold, not an \
             address — which is why address-shaped sweeps missed it"
        );

        // zelda — the ending song value.
        let mut r = build_reward("zelda", &w).unwrap();
        let mut ram = zram();
        ram[0x066F] = 0x22;
        r.compute(&ram, 0, false);
        assert!(!r.episode_success());
        ram[0x0609] = 0x10; // SONG_ENDING
        r.compute(&ram, 0, false);
        assert!(r.episode_success(), "zelda's win is keyed on $0609/$0672");

        // ghosts — Path B, the positional inference (Path A is disabled).
        let mut r = build_reward("ghosts", &w).unwrap();
        let mut ram = zram();
        ram[0x0715] = 2;
        ram[0x0028] = 0x08;
        ram[0x0585] = 1;
        ram[0x005D] = 0x00; // scroll lo
        ram[0x005E] = 0x08; // scroll hi -> world_x 2048 >= clear_min_progress
        r.compute(&ram, 0, false);
        assert!(!r.episode_success());
        ram[0x005D] = 0x08; // collapse to world_x 8 < reset_threshold
        ram[0x005E] = 0x00;
        r.compute(&ram, 0, false);
        assert!(
            r.episode_success(),
            "ghosts' only live win path is the Path-B progress collapse, \
             whose thresholds no witnessed stage transition has calibrated"
        );
    }

    /// Each `Disarmed` arm really cannot report success under the shipped
    /// factory defaults, driven hard at the bytes that would otherwise win.
    ///
    /// This is the half that would catch a sentinel being quietly removed —
    /// Contra's `clear_screen == 255` or Gradius's `stage_addr == 0` going
    /// away turns an unwitnessed claim into a live one.
    #[test]
    fn disarmed_arms_cannot_report_success() {
        let w = HashMap::new();

        // contra — clear_screen defaults to the 255 DISABLED sentinel.
        let mut r = build_reward("contra", &w).unwrap();
        let mut ram = zram();
        ram[0x0032] = 3;
        r.compute(&ram, 0, false);
        for s in 1..=254u8 {
            ram[0x0064] = s;
            r.compute(&ram, 0, false);
        }
        assert!(
            !r.episode_success(),
            "contra's clear_screen sentinel (255 = disabled) must hold the \
             win shut: no Contra stage clear has been witnessed here"
        );

        // gradius — stage_addr defaults to 0 = DISABLED.
        let mut r = build_reward("gradius", &w).unwrap();
        let mut ram = zram();
        ram[0x0020] = 3;
        ram[0x0100] = 1;
        r.compute(&ram, 0, false);
        for a in [0x0004usize, 0x000A, 0x001E, 0x002A, 0x002B, 0x0037] {
            ram[a] = 2;
            r.compute(&ram, 0, false);
        }
        assert!(
            !r.episode_success(),
            "gradius has no trustworthy stage byte yet; stage_addr == 0 must \
             keep the stage-clear win unreachable"
        );

        // mega_man — episode_success is hard false even after a boss kill.
        let mut r = build_reward("mega_man", &w).unwrap();
        let mut ram = zram();
        ram[0x06C0] = 28;
        ram[0x00A8] = 3;
        ram[0x06C1] = 28;
        r.compute(&ram, 0, false);
        ram[0x06C1] = 0;
        r.compute(&ram, 0, false);
        assert!(
            !r.episode_success(),
            "mega_man's episode_success is deliberately hard-false: a single \
             $06C1 meter reaching 0 is not 'beat Mega Man'"
        );

        // generic — no game-specific notion of winning.
        let mut r = build_reward("generic", &w).unwrap();
        let ram = zram();
        for _ in 0..64 {
            r.compute(&ram, 0, false);
        }
        assert!(!r.episode_success(), "the generic arm must never claim a win");
    }
}
