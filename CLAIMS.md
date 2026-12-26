# Claims Policy

This project's product is an agent that **learns** to play NES games.
Every public number, stream overlay, and README claim follows this
policy. It exists because the difference between a learned policy and a
replayed trajectory is invisible in a highlight clip — and because the
field has named tools for telling them apart.

## Applying the policy to Zelda

| Artifact | Classification | Scope |
| --- | --- | --- |
| [Adventure search](docs/receipts/zelda_adventure/README.md) | EXHIBITION | Archive exploration and continuous replay from one equipped save |
| [Pixel pilot](docs/receipts/zelda_pixel_pilot/README.md) | EXHIBITION | Offline agreement with a separate exploratory trace |
| [Navigation study](docs/receipts/zelda_live/README.md) | EXHIBITION | Scripted demonstrations, then autonomous D-pad decisions from pixels on one two-exit task |

The navigation referee checks rendered landmarks. Neither this test nor
the exploration profile confirms the Zelda ending. Automatic color
selection changes the policy input, while the scripted demonstration
teacher retains its chosen cue. Keep these results separate from
reinforcement-learning claims and full-game completions.

## The two ledgers

Every artifact and every number belongs to exactly one ledger:

- **LEARNED** — a policy trained by reinforcement learning (with or
  without self-generated demonstrations; see tiers below), evaluated by
  the honest protocol. Only Learned-ledger results may be described
  with the words "the AI learned/plays/beat".
- **EXHIBITION** — search output: Go-Explore/beam solutions, BC clones
  of single trajectories ("pilots"), routed replay chains. Legitimate,
  interesting, and always labeled as what it is: the *search system*
  solving the game, in the tradition of Baumgarten's A* (Mario AI
  Championship 2009) and the ALE "Brute" (Machado et al. 2018). Never
  presented as learning.

A third ledger, **FORGE**, is defined below. It classifies machinery
rather than play; LEARNED and EXHIBITION remain the only two ledgers a
*result* can belong to.

## The honest evaluation protocol (the only headline numbers)

Cold power-on start, zero state loads at test time, single-life
denominators, sticky-actions 0.25 + start-jitter 16 (Machado et al.
2018, JAIR 61), at least 50 episodes on each of two seeds, greedy and
sampled action selection both declared, action receipts recorded and
self-replay verified. A deterministic number is never shown without the
sticky number beside it. Every quoted rate names its harness (training
telemetry vs cold greedy vs sticky pair). Per-level rates are the
scoreboard; chain rates are reported as measured, alongside the honest
compounding math (e.g. twelve levels at 0.95 each ≈ 0.54 chain).

ADDENDUM HP-1 (2026-08-27, learning-track audit
`docs/research/LEARNING_TRACK_AUDIT_2026-08-27.md`) — **the protocol as
IMPLEMENTED is sound and was measured rather than read; the paragraph
above describes three things the harness does not do.**

Verified by counting the events the protocol is defined by, not by
reading the code: sticky fires at a measured 0.2504–0.2572 against a
requested 0.25 (and at exactly 0 and exactly 1 at the endpoints); the
`step > 0` guard holds; jitter is uniform on 0..16 inclusive and produces
17/17 distinct RAM states from every banked start blob; per-episode
seeding does not collude (0 collisions in 200 derived seeds); the two RNG
modes are distributionally identical; the parallel executor agrees with
the serial loop on real emulation; `episode_success` is the strict
flagpole/castle predicate with a warp guard; the denominator is genuinely
single-life. Across 224 receipts and 11,200 episodes `clear_rate × n`
equals the independent event count EXACTLY in every receipt.

Three corrections to the text, all WEAKENING, none touching a number:

1. **"Cold power-on start, zero state loads at test time" is false for
   every per-level number.** Each honest per-level episode calls
   `pool.load_worker_state(0, blob)` on an entrance state
   (`stage_03.state` = area byte 1, x 0, lives 1, score 001595). These
   are legitimate level entrances and carry no physics advantage under a
   single-life denominator — but only 1-1's `entrance_start.state` is
   power-on equivalent (world 0, area 0, x 40, lives 2, timer 400,
   score 000000).

   **Forward correction, 2026-09-08.** `stage_03.state`'s score field
   (`$07DE..$07E4`) holds the bytes `[0,1,5,9,5,0]`, which
   `MarioReward::read_score()` (`nes_core/src/rewards.rs:1428`) evaluates
   to 15950, not the "001595" stated above. The area byte, x and lives in
   that sentence are correct as stated. The six mirrored bytes at
   `$07D8..$07DE` hold the same values, so this is the file's stable
   content, not one flipped byte. Receipt: the state file itself,
   `checkpoints/super_mario_bros_one_shot_tiles/smb_curriculum/stage_03.state`,
   sha256
   `421daca0707acbdc5df88b001d7835646419d58d9c14c2649954aab7046221f9`.
   That path is gitignored (`.gitignore:10`), so the hash is its identity
   here rather than the path; the decoder it is read by is committed, at
   `nes_core/src/rewards.rs:1427-1433`.
2. **"Greedy and sampled action selection both declared" was not honoured
   by the v27/v28 gates.** Both registrations name
   `--action-select {greedy,sample}`; `sample` is not a valid choice
   (argparse accepts `greedy`/`sampled`), and all 32 gate receipts are
   greedy. No sampled receipt exists for either campaign.
3. **"Action receipts recorded and self-replay verified" is not something
   `scripts/eval_game.py` does.** It has no `--record-actions` and no
   replay verification; only `scripts/eval_composite.py` does, and that
   is not the harness any banked learned number came from.

Also fixed rather than merely recorded: the receipt now MEASURES its own
protocol (`sticky_applied`, `sticky_eligible`, `sticky_measured`,
`jitter_hist`) and records its identity (`max_steps`, `profile`, `rom`,
`rom_sha256`, `n_episodes_delivered`). Before this, all of `sticky_prob`,
`start_jitter` and `stochastic` were computed from **argv**, so a run with
the mechanism physically deleted emitted a byte-identical receipt to a
correct one — and deleting sticky, or the Machado no-op prologue, from
both executors left 534 and 141 suite tests passing respectively.
`max_steps` — registered at 1500 for v28 and 3000 for consol2, and able to
move a 1-2 clear rate from 0.20 to 0.15 — appeared in **0 of 921** honest
receipts, as did the profile. No banked number retracts; two receipts with
identical visible fields could nonetheless have been different protocols.

## Knowledge-injection tiers

- **Tier 0 — clean.** Live rollouts; generic distance-ladder reward
  (every-256px) + time/death penalties (the published SMB reward norm);
  novelty bonuses on layout-agnostic cells (gx bucket, y band, area
  byte); self-imitation of the agent's own training clears; the full
  controller including DOWN; sticky-on training; recurrent nets.
  Claim: "the agent learned by playing." No qualifier needed.
- **Tier 1 — accepted with disclosure** (the Nature Go-Explore class).
  Save-state exploration archives and returns (training only);
  backward-algorithm start scheduling along the agent's OWN search
  demos; demo-anchor/self-imitation losses on those demos; RAM tile
  observations; curriculum resets from own-play states. Verbatim claim
  sentence: *"The agent explores with emulator save-states it captures
  from its own play, distills its own best trajectories, and the final
  policy is evaluated from power-on under the standard
  random-perturbation protocol (Machado et al. 2018) — the same recipe
  published in Nature (Go-Explore, 2021)."* Never say "no human
  knowledge." The full injection list is disclosed here: RAM 13×13
  tiles, Δx reward ladder, save-state exploration, self-demos,
  RND/count bonuses.
- **Tier 2 — legacy, frozen, disclosed.** The five hand-calibrated
  LEVEL_* reward ladders in nes_core/src/rewards.rs predate this
  policy. They are frozen (no new hand ladders will ever be authored),
  disclosed, and retire to the generic ladder as levels are retrained
  under the honest protocol.
- **Tier 3 — banned.** Game-disassembly knowledge; human level-map or
  walkthrough route knowledge; hand-driven input segments in any
  training input; RAM edits; LLM guidance of rewards or exploration
  inside a run (LLM priors contain walkthroughs — the banned class in
  automated form; "Where the purity line sits" below states exactly
  what agentic work is and is not permitted); presenting
  deterministic replay as learning.

## The FORGE ledger (machinery, not play)

The other two ledgers classify *play*: what produced the frames. FORGE
classifies *machinery*: how the system acquired the capability that
produced them. It exists because "the pipeline diagnosed its own wall
and built itself a new search arm" is a distinctive claim that is true
as stated — and because the only honest way to make it is with the
word "learned" nowhere near it.

**Definition.** A result is FORGE-class when all four hold:

1. **Self-measured detection.** The need for the mechanism was found in
   the system's own telemetry — archive and cell statistics, selection
   counts, coverage histograms, progress lines, receipts from its own
   runs. Not from a human noticing, not from a walkthrough, not from
   game internals.
2. **Agentic authorship.** Design, implementation and adversarial
   review were performed by the agentic pipeline with no human
   algorithmic contribution. The owner authorizes the work, supplies
   the compute, and the commit lands under the owner's name; the claim
   is about who chose the algorithm, not about who pressed enter.
3. **The standard gates.** The mechanism ships default-off and
   byte-identical at shipped defaults — mutation-tested, not
   asserted — with the tests that prove it, and it carries a stated
   validation gate.
4. **Honest status.** The entry records whether that validation gate
   has actually been met, in those words.

**What FORGE does not claim.** It is not a learning claim and it is not
a result claim. A forged arm that later clears a level produces an
EXHIBITION-class clear like any other search output; that clear is
logged in its own ledger, on its own terms, and the two are never
merged into one sentence. FORGE entries carry no clear rate, no episode
count and no protocol number — those belong to the ledgers that define
them.

**Vocabulary, binding on every public surface** (README, stream
overlays, commit subjects, talks, posts): the words *learn*,
*learned*, *learns*, *learning* and *self-taught* are banned for
FORGE-class results. The approved verbs are **diagnosed**, **forged**,
**built**, and **extended itself**. "The system diagnosed its own wall
and forged a new search arm" is sayable. "The system learned to climb"
is not, whatever the arm goes on to do.

### Where the purity line sits

Tier 3 bans LLM guidance of rewards or exploration because LLM priors
contain walkthroughs. The T1 (agent diagnoses a stuck run) and T2
(agent forges a new arm) tiers in
`docs/proposals/TOTALITY_BASIS_2026-08-08.md` point agents at live
runs, so the boundary is stated here rather than assumed:

- **Telemetry in.** An agent may read anything the system measured
  about itself: archive and cell statistics, selection and visit
  counts, coverage and score histograms, progress lines, action
  receipts, and save-states the system captured from its own play.
- **Mechanisms out.** An agent may produce game-agnostic machinery —
  selection rules, arms, gates, knobs — and may set those knobs for a
  run when the setting is derived from that telemetry and is
  expressible without reference to game content. The setting is
  recorded with the run.
- **Never.** Routes, maps, walkthroughs, disassembly, RAM semantics
  beyond the observables the system discovers for itself, hand-authored
  input segments, per-game reward shaping, or any instruction naming
  where to go in a specific game. An agent recalling a walkthrough from
  its priors is exactly the Tier-3 injection the clause bans; the ban
  does not weaken because the recall was automated.

The same rule binds the human operator: a run whose flags were chosen
by reading a map is Tier-3 contaminated regardless of who typed them.
The test in both directions is *could this decision have been made by a
party who has never seen the game?* If not, it is banned.

### FORGE entries

**FORGE-PENDING-VALIDATION — the orthogonal-frontier arm (`--ortho`),
commit `ea1b954`, 2026-08-08.** Castlevania block 3's hall had stalled
under the five existing arms. The diagnosis came from the run's own
selection telemetry: with the archive score `sect * 10000 + gx` and
`sect` permanently 0, the deep arm sampled only gx buckets ≥ 71 while
every cell above y-band 8 sat at buckets 1–18 — the probability of
ever selecting a climb cell was 0, and 34 of 95 columns had never been
explored above y-band 15 across 10.6M steps. The cell key was found
*not* to be at fault (the stairs bit was already present on 40% of
cells) and was deliberately left alone, keeping banked archives
resumable. The forged mechanism is an opt-in selection arm — `--ortho
{off,up,down}` with `--ortho-pin-secs`, `--ortho-bias`, `--ortho-band`,
`--ortho-weight` and `--ortho-macro-p` — that redirects a slice of
selection pressure to per-column orthogonal extremes once the primary
frontier is pinned, with count-based decay so hammered cells yield. It
composes with the doors, barren and state-signature arms, and
`--inversion-pin-secs` lifts the previously hardcoded
heuristic-inversion trigger into a knob so the two can be sequenced
instead of fighting. The adversarial review round found and fixed an
area-restriction blocker and a default-identity coverage hole. Gate:
default-off byte-identity, covered by fifteen cases naming the arm in
`tests/test_go_explore_solve.py`, including a runtime inertness mirror
at the shipped CLI defaults.

*Status, updated 2026-08-10 — the pre-registered A/B validation ran
(seed 303, 90 min each, both resuming the 92,785-cell stairkey
archive; receipts `runs/cv_hall_ortho_a/` vs `runs/cv_hall_ortho_ctrl/`).*
**Split verdict.** MECHANISM VALIDATED: the arm engaged (37,345
selections) and redirected exploration upward exactly as designed —
2,514 new cells above the old y-band-9 frontier vs the control's 1,471
(1.7×), heavier in every high band, at a 31% cost in total new cells
(38,776 vs 56,368). PREMISE STALE: the control ALSO reached y-band 7
without the arm — vertical starvation is no longer the hall's binding
constraint on a resumed stairkey archive; both runs pinned at gx 767,
0 solutions, and the pre-registered partial gate (ortho_cols_improved
≥ 8) failed in both (3). The wall-taxonomy discriminator
(`src/training/wall_taxonomy.py`, calibration receipted in
`docs/receipts/dispatch/gated_wall_calibration_2026-08-10.md`, whose own
§0 status was **CONDITIONAL — the positive class is unvalidated**: both
GATED rows were the same unsolved hall read twice, not two data points)
classifies both runs GATED. Citable as: *agent-forged; validated as a
selection-pressure mechanism; not validated as a wall-cracking
mechanism; the hall's wall class has migrated from orthogonal-starvation
to gated.* No clear may be attributed to it.
The prior text follows for the record.

*Status at forging, stated plainly: no validation run had been
performed.* The arm
is forged and reviewed; it has not been shown to help. The hall remains
unsolved, the standing prior is ~110M steps and 0 solutions across five
arms, and the validation is the pre-registered fidelity-corrected +
`--ortho` run scheduled in `docs/proposals/STRATEGY_2026-08-08.md` with
its stopping rule declared in advance. Until that run reports, this
entry may be cited only as *agent-forged, unvalidated*, and no clear of
any kind may be attributed to it.

*Addendum, 2026-08-10 (later the same day) — the K-FALSIFIER struck the
GATED vocabulary.* `docs/receipts/dispatch/k_falsifier_2026-08-10.md`
scored the four registered effort-matched SOLVED archives through the
same discriminator with the RESOLVED/PROGRESSING escape branches
bypassed: all four read GATED, at 3.9x-10.8x `CONCENTRATION_GATED_MIN`
and above three of the hall's own four class-defining reads, and a false
GATED reproduces on the unmodified shipped path (`smb_4_4_micro/lvl_1-3`
seg 2, cleared 17 minutes later on a plain retry). Per that receipt's
pre-registered FAIL branch, every `GATED` / "saturated" /
visits-as-saturation citation above is **superseded**, including the
"migrated from orthogonal-starvation to gated" sentence: the hall is
relabeled **UNRESOLVED-CONCENTRATED**. The split verdict's mechanism
finding is untouched — the arm still measurably redirected exploration
upward (2,514 vs 1,471 new cells above y-band 9) — only the wall-class
WORD borrowed from the discriminator is retracted. No clear was, or is,
attributed to this arm either way.

**FORGE-CERTIFIED — the in-core PPU scroll odometer (pseudo-addresses
`0x800–0x802`), commits `3429d8a` (core, v3 savestate envelope,
certification) and `741a953` (rendered-cut scene detection, v4
envelope), 2026-08-23/24.** The need was found in the system's own
gate telemetry: Rygar, Kung Fu and Ninja Gaiden ran flat on every RAM
progress scalar while their archives churned — no game-agnostic
distance signal existed for scroll-driven games. The mechanism samples
loopy_v + fine_x per scanline at dot 256, takes the modal scanline
(HUD-split immune), folds wrap-aware dx `((Xc−Xp+256) mod 512)−256`
with the attribute-table trap handled, and keeps the accumulator
inside the core savestate struct so restores are exact by
construction. Scene detection keys cells by a rendered-cut ordinal
(masked hash AND scroll-discontinuity together). Gate: certification
is five automated checks, fail-any-quarantine — **passed 5/5**
(`runs/odometer/cert_smb_2026-08-23.json`; the cert and per-game
gate JSONs are committed in `379ffad`, and three deep-run log tails —
`runs/odometer/{ng_deep,rygar_deep,rygar_v2}.log` — in `161a20b`; the
night/scene probe logs and the probe run dirs are local-only). Verdicts from its own
gate probes: Rygar SIGNAL-SOUND (117 distinct / 470 px), Ninja Gaiden
SIGNAL-SOUND (126 / 1,384 px), Contra cross-validated against the RAM
pair (162 vs 163 distinct), Kung Fu reclassified camera-static /
agent-active (OAM churn 540) — a skill wall, not an instrument fault.
Scene keying moved the Ninja Gaiden frontier from a 2.5-hour pin at
dx 6144 to 8 scenes crossed in 12 minutes (`runs/ng_odo_scene/`).
Honest status, stated plainly: the odometer-celled Go-Explore probes
(runs/ng_odo_*, runs/rygar_odo_*; committed log tails cover only the
three deep runs, the rest are local) have produced **zero solutions** on Rygar and
Ninja Gaiden — the instrument is certified, the games remain unsolved,
and no clear is attributed to it. Any future clear it enables is an
EXHIBITION result logged on its own terms.

ADDENDUM 1 (2026-08-26) — **"zero solutions" is struck as evidence; it
was a constant, not a measurement.** The certification above is
untouched: the instrument that passed 5/5 is the ODOMETER, a progress
observable, and every gate verdict, distinct-px count and frontier
number in this entry stands. What does not stand is the sentence
citing "zero solutions" as an honest negative. `GenericGame.is_clear`
opens with `if self.level_key(ram) > tuple(start_key)`, and
`configs/rygar.yaml` and `configs/ninja_gaiden.yaml` both ship
`level_key: []` with no `clear:` and no `finale:` block. The test is
therefore `() > ()`, which is False in Python for every RAM state that
can exist. No clear predicate was wired on either profile, so no
solution could have been banked at any budget, on any seed, for any
length of run. The number was fixed before the first step was taken.

Read the sentence instead as: *no clear predicate exists for either
game, so solved/unsolved is UNMEASURED here — not measured-and-negative.
The load-bearing evidence in this entry is frontier depth only (NG area
9 / best_score 74,783; Rygar 5,680 px).* The direction of the original
error is conservative — it understated rather than overstated what the
system can do — but "the search looked and found nothing" and "nothing
ever looked" are different claims and this ledger will not merge them.

Found by the 2026-08-26 clear-detection census
(`docs/research/CLEAR_DETECTION_CAMPAIGN_2026-08-26.md`); the algebra
independently re-verified at the top level, and confirmed against disk
— of 300 run directories containing a `solutions/` folder, every one
belongs to SMB/Lost Levels, Castlevania or Bubble Bobble (the three
profiles with a non-empty `level_key`) plus the two already-withdrawn
detector-gate false positives. Guarded going forward by
`scripts/clear_reachability.py`, which refuses a profile declaring
clear machinery that cannot fire and makes every solve run print
`[clear] NO REACHABLE CLEAR PREDICATE` at launch when its solution
count is a constant.

ADDENDUM 1a (2026-08-26, ledger audit) — **the enumeration in the
paragraph above is wrong twice, in the direction that would destroy
real negatives. The ruling on Rygar and Ninja Gaiden is untouched.**
Two corrections, both re-derived at HEAD:

*The census undercounts by ~8×.* `find runs -type d -name solutions`
returns **507 directories, 297 of them non-empty** — not 38, the
number the first sweep re-ran and reported, and not the 300 quoted
here either. The 38 came from scanning `runs/*/solutions` at depth 1.
Re-classifying all 297 finds no strays, so the family-level conclusion
survives; it survives by luck rather than by method, and the method is
what this ledger is for.

*"The three profiles with a non-empty `level_key`" implies `level_key`
is the only route to a bankable clear. It is not, and the count is
not three.* `scripts/clear_reachability.py --all` reports
**NONE=37, REACHABLE=8** across the 45 shipped solve profiles — eight
clear-capable profiles by **four** routes: `level_key`
(`bubble_bobble`, `castlevania`, `kid_icarus`), `finale`
(`excitebike`), `byte_change` (`tetris_b`), `score_jump`
(`ducktales`), and `confluence` (`contra`, `contra_blank`).
`configs/excitebike.yaml` says so in its own body (lines 214-222): a
finale profile "must NOT be assumed dead just because its `level_key`
is empty", and `runs/excitebike/excitebike_bootstrap/solutions/sol_000`
is a real banked clear on an empty-`level_key` profile. Quoting
"three profiles" or "four clear-capable profiles" forward would write
off `contra`, `contra_blank`, `ducktales` and `kid_icarus`'s
`solutions: 0` as compile-time constants when the repo's own guard says
their predicates are arithmetically fireable — the exact mirror of the
Rygar error this ADDENDUM exists to correct. Rygar and Ninja Gaiden
have none of the four routes, so nothing above them moves.

ADDENDUM 2 (2026-08-26, ledger audit) — **two of the four per-game
gate verdicts quoted in this entry are WITHDRAWN. The certification is
still untouched, and Rygar still stands.** The verdict sentence reads
"Rygar SIGNAL-SOUND (117 distinct / 470 px), Ninja Gaiden SIGNAL-SOUND
(126 / 1,384 px), Contra cross-validated against the RAM pair (162 vs
163 distinct), Kung Fu reclassified camera-static / agent-active (OAM
churn 540) — a skill wall, not an instrument fault." Every clause was
re-tested by re-running the identical gate at HEAD, same profile, same
`--steps 1200 --odometer`, same start state.

- **Rygar — STANDS.** `PASS — SIGNAL SOUND — still advancing`, 116
  distinct / range 0..467 over 138 live steps, against the banked
  117 / 470. The post-death tail contributed essentially nothing here,
  which is exactly why the other two do not survive the same test.
- **Ninja Gaiden — WITHDRAWN.** At HEAD: `FAIL — SIGNAL UNUSABLE`,
  with `[INSTRUMENT] death byte reads 0 at the start state — a
  decrement underflows and no death can be detected`, and **937 of the
  requested 1,200 steps dropped as game-over tail**. The banked
  receipt recorded `lives_at_start: 255` — an already-underflowed byte
  — and assessed "126 distinct / 1,384 px" across those 937 dead
  steps. Three *later* receipts already on disk at the time this
  entry was last quoted say the same thing and were never folded in:
  `runs/odometer/gate_ninja_gaiden_2026-08-25{,_reverify,_1200}.json`,
  all three `"passed": false, "verdict": "SIGNAL UNUSABLE"`. What
  survives is narrower and worth keeping: over the 263 live steps
  before the tail the odometer reads **192 distinct / range 0..748**,
  a live axis with *better* resolution than the banked number claimed.
  The AXIS is real; the SIGNAL-SOUND verdict and both quoted numbers
  are not.
- **Contra — WITHDRAWN, both halves.** At HEAD: `FAIL — SIGNAL
  UNUSABLE`, 19 distinct in 69 live steps, range 0..70, with
  `[INSTRUMENT] only 19 distinct values in 69 steps (< 32) — too
  coarse to be a search gradient` and **1,131 of 1,200 steps dropped**.
  So ~94% of the banked "162 distinct / 635 px" was game-over
  animation. The second half is worse: the "163" it was
  *cross-validated against* **has no receipt anywhere in the tree**.
  `find runs -iname "*contra*" -name "*.json"` returns exactly two
  files — `runs/ram_verify/contra.json`, which is not a signal gate
  and contains no 163, and the odometer receipt being corrected. A
  cross-validation whose second number cannot be produced is not a
  cross-validation, and it was the strongest-sounding evidence in the
  sentence.

  **Forward correction, 2026-09-08: nine files at HEAD, not two, and the
  drift lives in untracked local state.** Re-running the cited command at
  HEAD `52a4e23` returns nine files: `runs/ram_verify/contra.json`,
  `runs/odometer/gate_contra_2026-08-23.json`, six under
  `runs/contra_retest/`, and `runs/forge/walls/contra_wall.json`. Only the
  last two are tracked; `runs/` is gitignored (`.gitignore:93`), so the
  other seven never enter git history and no committed record could have
  caught the drift. Mtimes place both files this sentence names before the
  commit that wrote it (`5b9dab6`, 2026-08-26 17:40:04 -0700) and all seven
  extra matches after it, six the same evening and `contra_wall.json` on
  2026-09-01, so the count was true when it was typed and went stale in
  gitignored local state rather than in the authoring. What the sentence
  rests on is unaffected: reading all nine files finds no 163 in any of
  them, so the cross-validation number still has no receipt.
- **Kung Fu — WITHDRAWN (already), with its corroboration corrected.**
  The "not an instrument fault" clause was struck in the first sweep
  against commit `1c153ab`, which deleted the vacuous
  `passed = not instrument_findings` camera-static override and names
  kungfu first among 13 profiles / 40 vacuous passes carrying the
  `distinct=1 / min=0 / max=0` signature.
  `runs/odometer/gate_kungfu_left_2026-08-23.json` carries that
  signature verbatim. The OAM churn of 540 is a real positive and
  stands. The audit adds one correction to the *supporting* clause:
  the "~719,500 steps with `current_floor` never leaving 0" figure has
  no receipt. What the banked telemetry actually shows is a frontier
  pinned at `cells: 32, max_gx_in_max_area: 244` across **both**
  Kung Fu runs — `runs/kungfu/kungfu_bootstrap` (514,239 steps) and
  `runs/live_show/kungfu/lvl_` (1,206,456 steps), ~1.72M steps
  together. That is a stronger corroboration than the one quoted, and
  it is the one on disk; but on a profile shipping `level_key: []`
  no clear could have been banked either, so "skill wall" remains an
  inference and not a measurement.

**The generalisable defect.** The first sweep validated these three
rows against ONE vacuity signature — the camera-static override it had
just watched get fixed — and never applied the *second* one, which its
own companion analysis had already documented:
`runs/onboard_wave6_d5_sweep_v3.json` finds **28 of 45 profiles
contaminated by a post-death tail**. A gate that keeps counting after
the agent is dead reports the game-over animation as progress. Checking
a receipt against the last defect found, rather than against every
defect known, is the same habit one level up.

ADDENDUM 3 (2026-08-26, Rygar R1 campaign) — **the one surviving
frontier number in this entry, "Rygar 5,680 px", is WEAKENED: the
odometer over-counts on this profile, and the gate verdict is
untouched.** ADDENDUM 1 correctly re-scoped this entry's load-bearing
evidence down to frontier depth alone. That depth is now measured to be
partly an instrument artifact.

`nes_core/src/ppu.rs::odo_fold_frame` drops the scroll anchor
(`odo_have_prev = false; return`) on any frame rendering fewer than 120
lines. For a respawn that is correct and the source says so — it
freezes rather than rewinds. But Rygar's room transitions are
**blank-type**, so the same branch fires at every door, and the
odometer **cannot see a camera reset across a transition**: each round
trip banks the forward scroll and discards the return. On the deepest
HEAD tape, 1,634 px of a 6,242 px headline is exactly this — 27 round
trips through one door, measured as 27 segments banking `dx = 0`
alternating with 27 banking +53..+64 px, with 45 of 54 post-door
segments ending on a screen already seen. The positive control that
makes this a measurement: the same test on the uninterrupted pre-door
stretch returns 51 distinct screens out of 51 pieces.

**Forward correction, 2026-09-08: the segment total is 1,621 px, not
1,634 px.** The receipt this sentence describes,
`runs/rygar_campaign/_LANDING/segment_test.json`, records
`post_door.total_px_banked = 1621`, and its raw `dx_positive_values`
recompute to the same figure (53x3 + 54x5 + 56 + 58 + 59 + 60 + 63 +
64x14 = 1,621). Every other number in the sentence matches that receipt
exactly: 27 zero segments, 27 positive segments at +53..+64 px, 45 of 54
post-door segments reusing an earlier screen cluster, 51 of 51 on the
positive control. 1,634 px is a real but different quantity from the same
campaign write-up, the raw 6,242 px headline minus the 4,608 px
first-visit frontier (`docs/research/RYGAR_CAMPAIGN_2026-08-26.md:104`),
which that document reports separately from "total banked 1,621 px" (line
146) and "Twenty-seven door cycles bought 1,621 px" (line 170) for this
same measurement. The two figures are not interchangeable, and only 1,621
px belongs to the 27-round-trip segment measurement described above.

Consequences, stated narrowly. **The gate verdict in ADDENDUM 2 stands
unchanged** — 116 distinct / 0..467 over 138 live steps is a forward
hold that never reaches a door, so no ratchet can be in it. What is
weakened is the *frontier* figure: 5,680 px was measured on a
**different emulator binary** (`07f121f81fbb7d7b`; HEAD is
`54366c20d32f71cc` and refuses to resume it) and has never been
ratchet-audited. Cite it as a soft, non-HEAD-comparable baseline only.
The HEAD-verified, artifact-free frontier is **4,608 px**. Full
write-up and the replayable tape:
`docs/research/RYGAR_CAMPAIGN_2026-08-26.md`,
`docs/receipts/rygar/r1_tape_gx6242.json`.

**FORGE-VALIDATED — generic death-detection fixes: transition-blip
debounce and wrap-aware lives decrement, commits `baa3ac7` and
`6bf0dfd`, 2026-08-23.** Diagnosed from solver telemetry, not game
knowledge: Rygar door transitions blip the lives byte through 0 for
two steps (the same signature as the Bubble Bobble 52→51→53 key blip,
2026-08-06), and Ninja Gaiden's lives byte underflows 0→255 so every
death read as a gain and froze the frontier. The forged mechanisms are
game-agnostic: death requires ≥3 consecutive dead observations, and a
life loss is detected as `(start − cur) mod 256 ∈ 1..8`. Falsified
live on the system's own runs: Rygar frontier gx 1536 → 5360 in six
minutes post-fix; Ninja Gaiden deaths detected at the ~5838 frontier.
Receipt caveat, stated plainly: the Rygar falsifier receipt
(`runs/rygar_odo_debounce/`) exists on disk uncommitted, and the NG
underflow probe was described inline in the commit with no banked
file; the committed deep-run log tails
(`runs/odometer/{ng_deep,rygar_deep,rygar_v2}.log`, commit `161a20b`)
partially cover both; the night/scene log tails on disk are likewise
uncommitted.

**FORGE-SHIPPED — mechanism-liveness preflight
(`scripts/experiment_preflight.py`), trainer sentinel enforcement, and
adjudicator fingerprint-identity refusal, commit `e3066e1`,
2026-08-23.** Forged from the week's own void ledger
(`docs/research/PROCESS_AUDIT_2026-08-23.md`): four experiment arms —
2-1 attempt 1, the 1-4 backward ladder, Phase-3 masked v1, and the
Phase-3/options arms — each passed config verification while the
mechanism under test was dead. The named root defect class: "an assay
with no positive control." The machinery makes liveness a mandatory
positive control before an arm may run, the trainer refuses the
`actor_freeze_steps` sentinel outright, and the adjudicator refuses
arms whose policy fingerprints are identical. Ships with tests.
Honest status: exercised in production by the 2026-08-23 options
re-run, whose arms were verified live (pair_actor max|Δ| = 0.85,
fingerprints differing) before adjudication.

**Forward correction, 2026-09-08: commit `e3066e1` is dated 2026-08-22,
not 2026-08-23.** `git show -s --date=iso-strict e3066e1` reports author
and commit date both 2026-08-22T23:52:47-07:00, and the abbreviation
resolves to exactly one object. A UTC reading would land on 2026-08-23,
but this ledger does not use one: every other dated commit cited in this
stretch (`baa3ac7`, `6bf0dfd`, `1c153ab`, `12a7e04`, `d6cc715`) matches
its own local -07:00 commit date. Nothing else in the entry moves. The
machinery, its tests, and the 2026-08-23 options re-run cited as its
production exercise are all unaffected.

**FORGE-PENDING-VALIDATION — the room-graph engine (T1-T4), commit
`09a1c03`, 2026-08-24.** Self-measured detection: the system's own
Zelda/Metroid probe receipts (`docs/receipts/room_fp/{zelda,metroid}.md`)
found the existing scene ordinal an unreliable room-identity signal —
noisy in Metroid (spurious bumps at clamp/seam with no room actually
left) and blind by design to Zelda cave/dungeon fades and Rygar's blank
doors — which is what motivated a settled, masked blake2b-64 hash of
the physical nametable VRAM as the identity signal instead, with the
scene ordinal demoted to classifier evidence only. Agentic authorship:
synthesized and judged from three independently authored designs
(`docs/proposals/ROOMGRAPH_ENGINE_2026-08-24.md` Part I), D0 taken as
chassis with D1's detector and D2's roadmap grafted on. Forged
machinery, game-agnostic: RoomIndex (intern/lookup/directed edges,
capped with telemetry, never crashes at cap), a pan/fade/warp
transition classifier from integrated Δodometer + Δscene during the
churn window (warp-classified settles — the Zelda-death signature —
adopt the new room identity but mint no adjacency edge and are never
routable, closing the death-edge gap without any per-game death
observable), edge exemplars for sticky-replay validation, an aliasing
audit, a room-pool router arm, and restore-lockstep invariants
(append-only global structures, per-worker state re-derived on
`_assign`, never accumulated across restores). Standard gates: default
off; flags-off byte-identity verified against pre-branch HEAD on a
16,000-step SMB solve, sha256-identical RAM/archive/traces across all
8 workers; 703+ new/updated tests, full suite 3920 green at ship time.
Gate RG-0 — the offline falsifier over banked probe fixtures
(`tests/test_rg0_roomgraph.py`), mandatory before any live run per the
BINDING cheap-premise-first sequencing rule — is **9/9 PASS**
(re-run and reconfirmed 2026-08-25: `9 passed`), including all five
design-mandated assertions: Zelda east-exit pans mint exactly one node,
a Zelda death mints a warp with zero edges, idle Zelda hashes to one
value post-mask, Metroid's two doors mint exactly two pan edges, and
Metroid's scene noise mints zero extra nodes.
[ADDENDUM RG-0a, 2026-08-26 ledger audit: **four of the five passed as
written; the fifth did not and the test says so.**
`tests/test_rg0_roomgraph.py`'s own docstring records that RG-0.5's
literal wording — "mints zero extra nodes" — is *unsatisfiable on the
measured surface*, and `test_rg0_5` asserts a reframed and weaker
claim instead: `index.n_rooms() < len(np.unique(scene))` plus lap-2
dedupe. That reframing is honest and documented where it happened; the
sentence above quotes the design wording as though it passed as
written, which is the ledger's most common failure mode — faithfully
copying a receipt's headline and dropping the receipt's own caveat.
The other four are positive-form assertions over real captured streams
(`n_rooms()==2` with one E-pan edge at d_odo 256; a warp with
`edges == []` and `warp_count == 1`; exactly one masked hash against
two unmasked; exactly two E-pan edges at d_odo 254) — positive-capable,
not vacuous, and they stand. Gate RG-0 as a whole stands; the
five-for-five phrasing does not.] Honest status, precise:
RG-0 is an *offline* falsifier over fixtures — it proves the classifier
and chassis behave correctly on banked probe data, nothing more. RG-1,
the live pre-registered gate (§6 of the synthesis doc — 4 unattended
90-minute Zelda runs on 12 workers, router-lift ≥1.25×, ≥30 distinct
settled rooms, edge-replay validity on 20 sampled edges, SMB regression
control, perf ≥90% baseline), is **registered but has not been run**.
No live room-graph traversal exists yet; no RG-1 numbers exist; no
Zelda/Metroid capability claim may be made from this entry alone.

**FORGE-SHIPPED — ReDo dormant-neuron recycling
(`src/training/redo.py`), commit `546b733`, DR-mandated addendum to
the v27 pre-registration, 2026-08-24, agreement-bound recalibration
commit `12a7e04`, 2026-08-25.** Self-measured detection: DR review of
the v27 fresh-recovery pre-registration (Decision B) held that an
unmodified fresh 4×250-iteration run risked conflating a real capacity
deficit with primacy bias / dormant-unit collapse, and mandated one
config-only change — Sokar et al.'s ReDo — before any of the spend.
The addendum pins every parameter and marks which are DR-mandated vs
locally chosen: layer-mean-normalized dormancy score (correcting the
DR's own "layer max" phrasing), tau=0.025, checked every gradient
iteration after GA warmup, `fc1`/`fc2` hidden units only (policy/value
heads excluded), Kaiming-uniform reinit on incoming weights with
zeroed outgoing columns, and exact-slice-only Adam moment clears for
touched units. Single arm (ReDo-on, 4 seeds × 250 iters) per the DR's
own outcome mapping — cumulative-recycle telemetry alone proves
whether the mechanism was live or inert, so no ReDo-off control was
run. Standard gates: default off (`reinforce.redo_enabled`), 17 new
tests covering dormancy detection, exact-slice resets, optimizer-moment
handling, and OFF-arm byte-identical training; live end-to-end check
confirmed OFF prints `[redo] disabled` and samples nothing, ON at
tau=0.025 prints the armed line plus per-iteration
dormant/recycled/agreement telemetry. ADDENDUM 2 (`12a7e04`) root-caused
and revised the V7 agreement-bound pilot check against LayerNorm
receipts via a tau-sweep (0.05–0.35), PASS under the corrected
condition, with the V2 seed-0 pilot clean. Honest status: the mechanism
is live and instrumented inside the currently-running v27 seed0 job
(`checkpoints/mario_1_1_v27_recovery_seed0/run.log`) — as of iteration
26/250 the telemetry reads `dormant fc1 0/64 fc2 0/32 recycled 0 cum 0
agree 1.0000`, i.e. ReDo has not yet found any dormant units to recycle
this early in training. Whether it ever fires, and whether firing
changes the outcome, is unknown until the run progresses further; this
entry certifies the mechanism shipped and is instrumented correctly,
not that it mattered.

**Forward correction, 2026-09-08: the sweep runs to tau=0.5, not
tau=0.35.** Commit `12a7e04`'s own subject line reads "tau sweep
0.05-0.5", and the ADDENDUM 2 text it writes into
`docs/proposals/V27_FRESH_RECOVERY_2026-08-24.md` carries the tau=0.5 row
in its sweep table (23 then 20 recycled, agreement 0.9041 and 0.9019) and
folds that row into the same sweep in prose: "sweeping tau (receipts:
isolate_tau{0.05,...,0.35}.log, plus the original v7_pilot.log at
tau=0.5)". That row is the original V7 pilot failure the addendum exists
to root-cause, so citing the range as 0.05-0.35 drops the boundary case
that motivated the correction. The `isolate_tau*.log` receipts on their
own do run 0.05 to 0.35; the decision-relevant sweep is 0.05 to 0.5.
`12a7e04` is the last commit to touch that file, so no later narrowing of
the range exists. The PASS verdict under the corrected condition is
unchanged.

**FORGE-SHIPPED — engine_driver retry/abandon fix (the
unattended-operation P0) plus six further scheduler/checkpoint
hardening fixes, commit `3efbf8d`, 2026-08-25.** Self-measured
detection: a second independent audit pass over surfaces the first
pass hadn't covered (`scripts/engine_driver.py`, the pyo3 bindings,
`checkpoint_manager.py`, `checkpointing.py`, `go_explore.py`) found
live evidence already sitting in the system's own state file
(`runs/engine/state.json`) that the mechanism was firing. The defect:
`_reap_one` wrote every non-recurring action's id into
`state["completed"]` on its first termination regardless of outcome —
success, verified failure, or an ambiguous crash alike — and because
`offer()` permanently excludes anything already in `completed`, this
made `MAX_ATTEMPTS_PER_ACTION`'s retry/abandon logic unreachable dead
code for every single-shot action in the system (`honest_eval`,
`config_*`, `mint_*`, `select_*` construct their `Action()` with no
done_marker): any transient crash — OOM, a disk hiccup, a
momentarily-locked ROM — permanently and silently froze that level at
its current stage with zero diagnostic trace, exactly the failure
class the "walk away for three weeks" mandate cannot tolerate. Fixed:
`completed` is now written only on a verified success; a crash or
verified failure stays retry-eligible up to the attempt cap, at which
point `tick()`'s existing (previously dead) abandon branch becomes the
real terminal-status writer. Six further generic fixes bundled in the
same pass, named precisely: a timeout-killed heavy job never arming
the `needs_quiet` settle clock (a SIGKILLed 14h campaign could be
immediately followed by a benchmark on a hot machine); three
shelf-disposition sites silently dropping skip reasons instead of
journaling them; `Pool::load_worker_state` panicking uncatchably on a
malformed 4-byte NCST-only blob and never clearing a worker's dead
flag on a successful restore (a worker panicked once could stay
short-circuited to zero-frame/done=true forever, even after a valid
reload); `save_winner`'s two-file write (`best.pt` + `best.json`) not
being one transaction, now reconciled against `best.pt`'s own embedded
metric; `save_iter`'s non-per-writer tmp path allowing a torn write
under a race between processes sharing a checkpoint_dir;
`GoExploreArchive.load()` unpickling a cells dict with zero `cell_fn`
key-schema validation. Gate: 29 new regression tests
(`tests/test_checkpoint_manager_tmp_path_race.py`,
`tests/test_engine_driver.py`, `tests/test_go_explore.py`,
`tests/test_winner_checkpoints.py`); `make test-fast`: 3942 passed, 0
failed; `cargo test --lib`: 634 passed, 0 failed. Touched
`nes_core/src/pool.rs`, `scripts/engine_driver.py`,
`src/training/checkpoint_manager.py`, `checkpointing.py`,
`go_explore.py`. Honest status, stated plainly: every fixed path is
exercised directly by its own regression test, but the fix has not yet
been exercised by a real multi-week unattended run hitting an actual
transient crash in production — no live crash-then-successful-retry
event has been observed post-fix. The system is measurably safer for
the "walk away for weeks" goal; it is not yet proven safe by a live
long-duration trial, and no unattended-operation uptime claim may be
made from this entry alone.

**Provenance addendum, 2026-09-09: status and gate applicability, read from `3efbf8d` and the tree at HEAD.** Status, in the ledger's own vocabulary: PENDING-VALIDATION. The honest-status paragraph above still reads true at HEAD: `runs/engine/state.json` (checked 2026-09-09) records every non-recurring action's `attempts` count at 1, with the one recurring action (`suite_check`) at 43 and exempt from the cap by name (`scripts/engine_driver.py:100`-`107`); no crash-then-successful-retry event has fired since the fix shipped, so the regression suite is green and the live event this entry names as the real test still has not happened. Gate applicability: this entry does not describe a switch, and this addendum does not invent one. `MAX_ATTEMPTS_PER_ACTION = 2` (`scripts/engine_driver.py:66`) is a fixed module constant at both the cited commit and HEAD (`git show 3efbf8d:scripts/engine_driver.py` matches the checked-out file on this line). The seven fixes bundled here are unconditional corrections to always-on scheduler and checkpoint code: every run gets them, none can be toggled back to the old behavior. FORGE's third criterion, that a mechanism ships inactive unless armed, has no flag to name on an unconditional bugfix, so this line is expected to stay red: the fact is that the criterion does not apply, not that it is unproven.

**FORGE-VALIDATED — signed progress-axis odometer fix
(`progress.axis` sign prefix, x/-x/y/-y), commit `d6cc715`,
2026-08-25.** Self-measured detection: League onboarding wave 3's own
solver-smoke telemetry, not a walkthrough — 1942's archive froze at 7
cells, and the deepest-cell/root diagnostics
(`diag_1942_{deepest,root}.log`) measured directly that every held
action drove the odometer's raw y-reading strictly negative from a
verified-live start state, exposing that `_xram`'s clamp-to-≥0
assumption (forward always increases the odometer — true for every
prior profile, all horizontal right-scrollers) is silently false for
1942, whose vertically-scrolling engine counts the scroll register
DOWN during forward flight. The forged fix is game-agnostic:
`progress.axis` now accepts an optional leading sign (`x`, `-x`, `y`,
`-y`) that flips the raw reading before the existing clamp is applied,
implemented additively via `getattr` so every profile that doesn't
specify a sign is unaffected. Gate/falsifier: the identical wall-clock
smoke budget went from a 7-cell freeze
(`runs/onboard_wave3/smoke_1942/`, v1) to 106 cells with an open
frontier (`smoke_1942_v2/`, v2) — receipts
`gate_1942_{right,up,A}.json`, `discover_1942_up.json`,
`diag_1942_lifecycle_noop.log`, `summary_1942.json`; the fix's
addition to the shared `go_explore_solve.py` path was verified not to
disturb any other profile via the full regression run, `tests/
test_room_fp.py` + go_explore_solve suites, 609 passed. Classified
SOUND_ADVANCING (frontier open, not frozen), one of ten games
processed this wave alongside League onboarding wave 1's twelve
(`docs/research/LEAGUE_ONBOARDING_WAVE1_2026-08-24.md`,
`LEAGUE_ONBOARDING_WAVE3_2026-08-25.md`). Honest status, stated
plainly: the fix demonstrably unfroze 1942's search — the game itself
remains unsolved (no clear, no `level_key` win predicate exercised) —
and the fix has been live-validated on exactly one game; whether other
games in the roster share the same latent negative-axis defect is
untested (Galaga was flagged in the same wave as a candidate carrying
the identical gap, not yet hit). No clear or League-inclusion claim
beyond SOUND_ADVANCING is made from this entry.

**Forward correction, 2026-09-08: the repo disagrees with itself about
this suite total, and no receipt settles it.** The cited commit
`d6cc715`'s own message says "618 passed" for this same run;
`docs/research/LEAGUE_ONBOARDING_WAVE3_2026-08-25.md:25` and
`docs/research/CAPABILITY_REPORT_2026-08-25_DAY3.md:231` both say 609,
agreeing with the sentence above. Grepping the tree for either figure
returns only those two documents, this ledger, and the commit message; no
raw suite output is committed anywhere, so nothing breaks the tie by
reading alone, and re-running the suite is the only way to settle it.
Read 609 as the majority-corroborated figure carrying a known conflict
with its own cited commit, not as an uncontested one. The signed-axis fix
itself, its receipts, and the SOUND_ADVANCING classification do not
depend on which total is right.

**Provenance addendum, 2026-09-09: status and default off, read from `d6cc715` and the tree at HEAD.** Status, in the ledger's own vocabulary: PASS, scoped exactly as the paragraph above scopes it: the fix's own validation gate (does the sign flip unfreeze 1942's search) is met and receipted (7-cell freeze to 106 cells, frontier open); no roster-wide claim and no clear is made, and this addendum makes neither. Default off: true, in the sense FORGE's third criterion asks for. `scripts/go_explore_solve.py:2253`, `axis_raw = str(p.get("axis", "x")).lower()` (identical at the cited commit, `d6cc715:scripts/go_explore_solve.py:1732`): a profile that writes no leading `-` gets `axis_raw="x"`, `sign=+1` (`:2270`), the pre-fix behavior byte for byte; the sign flip only fires when a profile explicitly writes `-x` or `-y`. `progress.axis`, already named in this entry's own header, is the key. One note for a reader of this checker's output: its default-off lookup tests the literal default value against `off`, `false`, `none` and `0` only, so `"x"` reads as not-off even though it is this mechanism's true inactive position; the lookup also matches on the first tracked file that contains any `.get("axis", ...)` call, which at HEAD sorts to a frozen snapshot under `runs/rygar_transitions/D3/` before it reaches `scripts/go_explore_solve.py`, though that snapshot happens to carry the identical default. The fact above is established by reading the shipped file directly, at both the cited commit and HEAD, not by that lookup.

**FORGE — item/key semantic discovery engine, commit `528c278`,
2026-08-25.** Answers the original "a key can open a specific door"
capability directive with a purity-clean pipeline: `RoomIndex.cap_hist`
(an additive graft on the room-graph engine, no version bump), and
`scripts/discover_item_bits.py` running three stages — idle-prefiltered
candidate scanning, K-of-N cross-rollout confirmation with permanent
reject-on-revert, and a correlational "lead" (rarity-confound exposed
in the report) followed by behavioral verification via matched
real acquire/skip trajectory replay from a shared `save_worker_state`
snapshot, scored against a rejected-pool control battery. Validated
against IS-1a, a Zelda negative control (rupees/keys never move in any
of the 12 real archived RG-1 sequences replayed): the engine correctly
returned **FAIL, not VOID** — 51 raw false "confirmed" flags,
root-caused (not explained away) to Zelda's death→CONTINUE-menu RAM
rewrite, truncating via the already-claimed `lives` byte (no new
address, purity intact) to 13, further diagnosed as a deterministic
engine-init artifact (identical elapsed-step offsets across 8
independently-diverging lineages). Two named follow-ups, neither
requiring new game knowledge or new Rust: death/lives-based rollout
truncation ahead of `scan_rollout`; a cross-lineage step-offset
consistency check. Honest status: the engine correctly rejects a true
negative on its first live test; it has not yet been run against a
true positive (IS-1b, a real Zelda pickup, needs a new minted start
state — not run this session). No door/key semantic claim is made from
this entry — only that the machinery distinguishes signal from noise
on the one case tried.

ADDENDUM IS-1 (2026-08-26, ledger audit) — **this entry describes a
three-stage engine and validates a one-and-a-half-stage run. Stages 3a
and 3b are UNEXERCISED, and 3a is unexercised for the same reason
`is_clear` was: a compile-time constant.** Three scope corrections,
all read off the entry's own receipt
(`runs/item_semantics/is1a/is1a_stage12_3a_receipt.json`):

1. **Stage 3a returned a structural zero, not a null result.** The
   receipt records `total_leads: 0` with `leads_per_bit` all zero on
   all four RG-1 sequences, *and* `cap_hist_key_present_pregraft_run:
   false`. `discover_item_bits.py:616` reads
   `cap_hist = e.get("cap_hist") or {}`; on archives minted before the
   `EdgeStat.cap_hist` graft every edge yields `{}`, so
   `exposure_bit0 == exposure_bit1 == 0` across all 2,065 / 1,160 /
   2,086 / 1,399 edges and **no lead is generable at any budget, on any
   seed**. Zero leads was fixed before the first edge was scored.
2. **Stage 3b therefore never ran at all.** The module docstring calls
   `verify_behavioral` "the ONLY thing in this engine allowed to turn a
   Stage-3a lead into a claim", and it is the entire structural answer
   to the rarity confound. It cannot execute on zero leads. The
   sentence "running three stages" is true of the code and false of the
   run.
3. **"The engine correctly rejects a true negative" attributes the
   rejection to the wrong agent.** The engine emitted 51 raw
   "confirmed" flags, 13 after truncation — it did not reject. The
   rejection was performed afterwards by human root-causing (the
   death→CONTINUE menu rewrite; identical elapsed-step offsets 7/53/69
   across 8 independently-diverging lineages). The VERDICT process was
   correct and is worth keeping; the engine failed its own
   zero-confirmed criterion, which is precisely what the receipt says
   and precisely what this entry drops. The receipt scopes itself
   correctly — "as currently specified (§9 Task 2 scope), Stage 1-2
   does not yet achieve zero false confirmations" — and the ledger
   widened "Stage 1-2" to "the engine".

One disclosure this entry owes and does not make: the negative
control's ground truth — "rupees/keys never move" — is read from
`0x066D`/`0x066E`, **quarantined disassembly-sourced addresses**. The
receipt handles this correctly, flagging it `doctrine_crosscheck_
reporting_only` and never feeding it to the scanner, so purity is
fully intact and no result here is contaminated. But a reader of this
ledger cannot see that from the entry, and a control whose ground
truth comes from quarantined bytes must say so.

Honest form: **Stages 1-2 were exercised and FAILED their own
criterion. Stages 3a and 3b are UNEXERCISED — 3a by a structural
constant, 3b by consequence.** IS-1b remains unrun. No claim about
what this engine can distinguish survives beyond Stages 1-2.

**Provenance addendum, 2026-09-09: default off and tests, read from `528c278` and the tree at HEAD.** Default off: true. `--item-sig-report` (`scripts/go_explore_solve.py:9501`, `ap.add_argument("--item-sig-report", action="store_true", ...)`) carries no explicit `default=` keyword because `action="store_true"` sets one implicitly, argparse's own semantics rather than a claim of this addendum's; the tree confirms it functionally too, at line 4580 ("args.item_sig_report defaults False, so this is a no-op") and line 4582 (`self._item_sig_armed = (bool(getattr(args, "item_sig_report", False)) ...)`). A profile that never passes the flag gets the pre-existing behavior byte for byte; the same flag and the same implicit default are present at the cited commit (`528c278:scripts/go_explore_solve.py:7240`). Tests: `tests/test_is0_itembits.py`, 1435 lines, committed in the same commit this entry cites, exercising `discover_item_bits.py` Stages 1 through 3 by its own docstring's account ("BLOCKS ALL LIVE ITEM-BIT COMPUTE") and the Task 1 flags-off byte-identity check the commit message names; the entry above cited no test file at all. Two notes for a reader of this checker's output. First, its `add_argument` lookup only recognizes a literal `default=` keyword in the call, so it will not find this argument's default (it truly is not written that way) and will report the flag unresolved rather than confirmed; the fact above rests on argparse semantics plus the two runtime lines named, not on that lookup. Second, this entry's own base text already carries an earlier backtick token this checker's parser reads as a dotted config key, `RoomIndex.cap_hist` (its first backtick span after the commit hash); since that token precedes this addendum in the entry, the checker's first-match rule names that, not `--item-sig-report`, as the entry's flag, and `cap_hist` is read from source via `e.get("cap_hist") or {}` with no comma-separated default anywhere in tracked source, so that lookup fails too, on a token this addendum did not choose.

**FORGE — fight-gate progress mechanism, commit `27c81d0` design /
`c16a162` implementation, 2026-08-25.** A second progress source
alongside the PPU scroll odometer, for the CAMERA_STATIC_AGENT_ACTIVE
game class the odometer cannot serve (fixed-screen fight games — no
scroll gradient exists by definition). Purity-clean by construction:
`scripts/discover_observables.py --fight-gate` runs randomized
attack-mash/approach-retreat probes and a decrement-consensus self/foe
HP discriminator with no RAM map or game knowledge consulted, feeding
a cumulative-damage integral into `go_explore_solve.py` via
`progress: {source: fight_gate, foe_hp, foe_hp_start}` — the same
pseudo-RAM-extension pattern the odometer already uses, so every
existing consumer (cells, glitch filter, macros, progress_cap) is
unmodified. **Validated on Punch-Out: SUCCESS.** Blind discovery
(`runs/fight_gate/discover_punchout.json`) nominated addr 920
(0x0398), start 96 (0x60), attack_agree 5/5, defense_agree 0/5 — the
same byte the profile's internet-sourced `ram_mapping` label already
used, independently re-derived from hardware observables alone. Wired
live into `configs/punchout.yaml` (commit `d939bf6`) and re-verified
against the committed file, not just the design-time scratch config: a
fresh run reproduces the smoke's `max_gx_in_max_area=81` exactly.
League classification updated CAMERA_STATIC_AGENT_ACTIVE →
SOUND_ADVANCING-eligible. Two honest qualifications, named and not
fixed: the ranking heuristic does not uniquely surface 0x0398 as its
#1 pick (it is #3 of 5 candidates that pass the decrement-consensus
gates on this probe budget — the correct one was confirmed here by
cross-referencing the independently-verified `ram_mapping`, not by
discovery rank alone); `find_round_gate` returned VOID
(`insufficient_probe`, no bout boundary crossed in 24,000 probe steps)
so `round:` is omitted from the profile rather than guessed. No
League-inclusion claim beyond SOUND_ADVANCING-eligible is made.

**Forward correction, 2026-09-08: the field is six candidates, not
five.** `runs/fight_gate/discover_punchout.json` records six entries in
`fight_health.foe_hp_candidates` (addr 238, 158, 920, 921, 922, 1809),
and every one of them carries `fh1_decrements_under_offense: true`,
`fh2_flat_under_defense: true`, `attack_agree: 5` and
`defense_agree: 0`. All six pass the decrement-consensus gates named
above, and no field in the receipt distinguishes a subset of five.
`fight_health_from_drives` at `c16a162`, the commit that generated this
receipt, defaults to `top: int = 6`, and its sort key `(-attack_agree,
-spread, worst_net, addr)` reproduces the committed order exactly. The
rank stands; the field size does not. 0x0398 is third of six.
`configs/punchout.yaml:209-213` repeats the same wrong number. The
commit message of `c16a162` says "rank 2 of 6", agreeing with the
receipt on the field size and disagreeing with it on the rank; the
committed receipt's own ordering is what this correction follows.

*Extension, 2026-08-25 (later the same day) — the other three targets
tried, none validate.* Kung Fu, Ice Climber, and Galaga (the remaining
CAMERA_STATIC_AGENT_ACTIVE games) each ran the same blind discovery.
**Kung Fu**: the ranking's #1 pick (0x00B1) cleared FH1+FH2 mechanically
but was flagged suspicious by the discovery pass itself (zero cross-rep
variance across 5 independently-seeded reps — the "elapsed-step timer"
signature the ranking docstring names); a follow-up isolated-input
probe (pure NOOP, 1200 steps) CONFIRMED it tracks the game's autonomous
enemy spawn/despawn cycle, not combat damage. The candidate wiring was
committed to `configs/kungfu.yaml` as a fully receipted negative finding
but left COMMENTED OUT — the pre-existing (also non-functional, not
newly regressed) odometer-era value stays the active `progress:` —
mirroring the disclose-and-disable pattern already established for
`configs/mario_1_2_phase3_masked.yaml`: a confirmed-implausible source
does not stay live in a profile `go_explore_solve.py` can pick up by
path alone. **Ice Climber**: VOID — every candidate showed byte-
identical net deltas across all 5 reps (worse than Kung Fu's borderline
case), cross-checked against an existing wave-3 receipt that already
diagnosed this exact ROM/state/forward combination as a scripted,
input-ignoring intro window this run never escaped; genre mismatch also
noted (enemies die in one hit, no on-screen HP resource exists).
**Galaga**: VOID — all 6 candidates carried a disqualifying flag (zero
variance, or net damage exceeding the candidate's own starting value,
or a leak under the defense-only probe); wave-shooter genre mismatch
noted (no per-invader HP bar in the actual game). Neither profile was
touched. All three: `find_round_gate` returned a genuine
no_round_signal behaviour finding (not VOID) after crossing 10-46 bout
boundaries — no purity-clean round byte was found in any of them.
Honest reading: the mechanism generalizes as a DISCOVERY tool (it
correctly told all three apart from Punch-Out's true positive, using
only signal it computed itself) but has so far only produced one
usable progress source out of four attempts — 1-for-4, not evidence of
broad applicability to the CAMERA_STATIC_AGENT_ACTIVE class as a whole.

**Forward correction, 2026-09-08: Ice Climber returned a round_gate
positive, not `no_round_signal`.**
`runs/fight_gate/discover_ice_climber.json` records `round_gate` as
`kind: "round_gate"`, `void: false`, `addr: 1025` (0x0401),
`bouts_observed: 19`, with six candidate addresses (1025, 1026, 1027,
1029, 1030, 1033) each at `resets_seen: 19` and `steps_up: 19`. A
second artifact from the same commit `5238a88`,
`runs/fight_gate/discover_ice_climber.log`, prints
`[round_gate] kind=round_gate addr=0x0401` and emits a paste-ready
`round: 0x0401` wiring line. The sentence above holds for Kung Fu
(`kind: no_round_signal`, 46 bouts) and for Galaga
(`kind: no_round_signal`, 10 bouts) only; the 10 to 46 span it quotes
is reached by counting Ice Climber's 19 bouts, and Ice Climber took the
other branch. Corrected accounting: two of the three returned a
no_round_signal behaviour finding, and the third returned a round_gate
positive at 0x0401, never wired into `configs/ice_climber.yaml` and
never checked against ground truth.

ADDENDUM FG-1 (2026-08-26, ledger audit) — **the Punch-Out result is
untouched. Three framing claims around it are not.**

*The class name was minted by a gate that could not fail.*
`CAMERA_STATIC_AGENT_ACTIVE` is the verdict the pre-`1c153ab`
`progress_signal_gate.py` printed when its inline `rx==0/ry==0` branch
deleted the "too coarse" instrument finding and forced
`passed = not instrument_findings` because OAM churn showed the agent
moving. Every verdict carrying that label is a vacuous pass on a
zero-range axis; under the shipped gate those profiles read `SIGNAL
UNUSABLE — camera static`. So "the game class the odometer cannot
serve" and "the remaining three CAMERA_STATIC_AGENT_ACTIVE games" both
inherit a label from an instrument demonstrated incapable of returning
the negative. The Punch-Out finding does not depend on the label —
blind discovery nominated addr 920 with attack_agree 5/5 /
defense_agree 0/5, and the committed profile reproduces
`max_gx_in_max_area=81` exactly. That stands. Delete the class, keep
the result.

*"It correctly told all three apart from Punch-Out's true positive" is
not what happened.* The entry's own text, plus `CLEAR_GAP_CLOSURE`
rows 13/16, records that **Ice Climber's probe never escaped a
scripted, input-ignoring intro window** and **Galaga's root state sits
inside a non-interactive attract loop** (`$0091` byte-identical under
`hold_A` vs `hold_right`; "the fix is a re-mint"). On both profiles the
instrument could not have returned a positive whether or not an HP
signal exists. Those are **VOIDs of the start state, not
discriminations by the mechanism**. Kung Fu is the one real
discrimination — its #1 pick was falsified by an isolated-input NOOP
probe, a positive counter-measurement. Corrected accounting:
**1 true positive, 1 true rejection, 2 unmeasured** — the 1-for-4
headline is right, the reasoning under it was not.

*"No purity-clean round byte was found in any of them" over-reaches.*
`round_gate_from_drives` is unusually well built for this question — it
separates `insufficient_probe` (VOID) from `no_round_signal`
(behaviour) in so many words, scans the full RAM window
(`LIVES_SCAN_TOP = RAM_SIZE`, no address blind spot), and the
precondition was genuinely met. But **the function has never returned
kind `round_gate` on any real ROM.** Its only demonstrated positive is
`tests/test_fight_gate.py::test_round_gate_nominates_the_monotone_
round_byte`, a synthetic trace built to its own shape — the exact
caveat this ledger raises about green detector suites. On the one game
with true round structure (Punch-Out) it returned
`insufficient_probe`. Its three-clause filter (`ptp<=2` within EVERY
bout, up at EVERY boundary, never back to start) is severe enough to
reject on any noisy real ROM. Honest form: *no byte satisfied the
three-clause filter under this probe* — not *no purity-clean round
byte exists in these games*.

**Forward correction, 2026-09-08: the function has returned kind
`round_gate` on a real ROM.** Ice Climber's receipt,
`runs/fight_gate/discover_ice_climber.json`, committed at `5238a88` on
2026-08-25, the day before this addendum, records
`kind: "round_gate"`, `void: false`, `addr: 1025` (0x0401) and
`bouts_observed: 19`, on one of the three real ROMs this addendum is
about. `round_gate_from_drives` returns `"kind": "round_gate" if cands
else "no_round_signal"` (`scripts/discover_observables.py:3084`), so
that string is the positive branch, and the function body is
byte-identical from `5238a88` through HEAD (seven later commits touch
the file; none of them touches this function). The Punch-Out half of
the sentence is unaffected: that receipt reads `insufficient_probe`,
`void: true`, `bouts_observed: 0` after 24,000 probe steps. What
survives is the narrower claim this paragraph was reaching for. No
real-ROM `round_gate` positive has been checked against ground truth or
wired into a profile, and the synthetic test remains the only positive
with a known answer behind it.

**Provenance addendum, 2026-09-09: default off and tests, read from `27c81d0`, `c16a162` and the tree at HEAD.** Tests: `tests/test_fight_gate.py`, 870 lines, committed in the same commit that implemented this mechanism (`c16a162`), directly exercising `fight_health_from_drives` (Gates FH1 through FH3) and `round_gate_from_drives`, the pure adjudication core behind both `find_fight_health` and `find_round_gate`; the entry above cited no test file at all. Default off: true, and this addendum only names the fact, it does not invent it. `scripts/go_explore_solve.py:2300` and `:2252`, `p.get("source", "")`: a profile that does not set `progress.source` gets the empty string, matching neither `"odometer"` nor `"fight_gate"`, so the fight-gate progress axis this entry describes never engages unless a profile opts in explicitly; identical at the cited implementation commit (`c16a162:scripts/go_explore_solve.py:1879` and `:1831`). Two notes for a reader of this checker's output. First, its lookup tests the literal default value against `off`, `false`, `none` and `0` only, so an empty string reads as not-off even though it is this mechanism's true inactive position, the same blind spot as the signed-odometer-axis entry two above this one. Second, and decisive here regardless of the first: this entry's own base text already carries an earlier backtick token this checker's parser reads as a dotted config key, `fight_health.foe_hp_candidates`, inside the "six candidates, not five" correction dated 2026-09-08, well before this addendum in document order, so the checker's first-match rule names that, not `progress.source`, as this entry's flag; `foe_hp_candidates` is built as a dict literal in `scripts/discover_observables.py` and never read through `.get(key, default)` or `getattr(_, key, default)` anywhere in tracked source, so that lookup fails too, on a receipt field name this addendum did not choose.

**FORGE-SHIPPED — the six clear signals reach the vote, commit
`140218b`, 2026-08-26.** `entity_wipe`, `room_fp_transition`,
`input_lock`, `lock_release_novelty`, `oam_quiesce` and `scene_cut`
were built, tested and receipted earlier the same day and reached **no
production path at all**: the live vote was `tally + coord >=
min_signals` and the offline harness weighted only
audio+tally+lock+coord. Six working signals, none able to change any
verdict, while the roster closed 4 CONFIRMED / 41 VOID / 0 FAIL for
want of an instrument that could return a positive. That is the
week's pattern in its purest form — a shelf of mechanisms and a vote
that could not see them. Now wired into both votes, eligibility-gated
(an unarmed signal is `DEAD` in the quorum table with the key named,
so a profile that arms nothing is byte-identical), with Rule 3 —
one slot casts one vote — moved from documentation into the
arithmetic of `slot_ceiling()` and `_fold()`.

**Result, both halves, and the second half is not a success.**

- **Bubble Bobble FIRES.** Round 99-0 → 99-1, two witnessed tapes, was
  `n_valid: 2, hit_rate: 0.0` — its progress observable spans ONE unit
  against the ≥300 backward drop `coord` requires, so the only
  transition-evidence signal on the roster was arithmetically dead.
  With `scene_cut` armed at its own measured gate: **2/2 at +4 and +18
  frames**, independently reproduced at HEAD during this audit
  (detected 2060 vs true 2056; 2499 vs 2481). Live per-action vote
  fires 1 action after the clear and is silent before it.
- **Tetris-B DOES NOT.** It moved from *blind* to *measured-and-late*:
  `scene_cut` detects the real transition, but the screen blanks 151
  frames after the quota byte hits 0, against a 120-frame tolerance
  calibrated on SMB's fast flagpole cut. Reproduced at HEAD:
  true 8657, detected 8819, delta 162. No stride or window change
  reaches it, and widening the tolerance would manufacture the hit, so
  the row stays a real `NO_CLEAR`. Its in-tolerance signal
  (`oam_quiesce` at +28) was refused 60 times by Rule 5 — correctly:
  "the sprites went away" is what a death looks like. **Gate (b) is
  1 of 2.**

**Disclosure the first version of this entry did not make, added by
the same audit that found it (ADDENDUM CD-1).** Bubble Bobble's
headline `total_false_positive_crossings: 0` was scored on the SAME
two tapes the `scene_cut` gate was calibrated on
(`bubble_bobble_scene_cut_null_2026-08-26.json`: `blank_min: 1` set as
"the smallest integer strictly above the measured null" over those
tapes' pre-clear play). **A gate placed one unit above the null
measured on tape T cannot fire below threshold on T** — so that zero
was arithmetic, and it was reported in the same field, with the same
words, an out-of-sample zero would have used. This is the file's own
signature defect wearing its politest face.

The zero is not thrown away — an in-sample zero is a real consistency
check, and a non-zero there would be a genuine defect — but it is not
out-of-sample specificity, and the receipt now says which it is.
`clear_detect.calibration_provenance()` computes the overlap
mechanically from the banked calibration receipts and writes it beside
the count on **every** receipt, empty or not, so its absence is
visible rather than ambiguous. Bubble Bobble reads `n_in_sample: 2`;
SMB's five-trace zero reads `n_in_sample: 0` — a genuinely
out-of-sample zero, now labelled as one. Anti-vacuity:
`test_the_disclosure_is_not_a_constant` drives three inputs to three
different answers, and mutating the overlap test to `if True` reddens
it by name.

Worth stating because it bounds how much the disclosure is
conceding: Tetris-B is ALSO in-sample (`n_in_sample: 1`) and still
records **one false positive**. The calibration bound constrains the
calibrated signal on the calibrated tape; it is not a blanket
guarantee of zero, and the instrument demonstrably still fires. So the
Bubble Bobble zero is a weaker result than it read as, and a real one.

**The out-of-sample evidence for Bubble Bobble exists and is worth
citing precisely because the receipt's zero does not carry it:** the
live per-action test replays a DIFFERENT tape
(`runs/bubble_bobble/chain_day2f`, round 69, distinct from both
calibration tapes) and the detector is silent across all 14 evaluations
before the clear, then fires 1 action after it. Note 14, not 298 —
298 is the number of driven observations, the detector evaluated 14
times in that span, and the test asserts the smaller true number.

SMB control: **byte-identical, 5/5, 0 false positives**, re-run at
HEAD with zero field differences. Two scope corrections to the
wire-up's own commit message, recorded because a control's shape is
part of its result: (1) "every shipped profile is byte-identical —
none of them arms anything" is false as written; the same commit arms
three signals each on `bubble_bobble` and `tetris_b`. Blast radius was
re-checked and is nil — both use `clear` mode `byte_change`, and all
nine `mode: confluence` profiles produce identical verdicts and
ceilings either side of the commit. (2) "field-for-field identical
either side of the change" overstates it twice: three fields differ in
every row (`armed_signals`, `shelf_stats`,
`n_required_class_vetoes`, all in the comparison's ignore set), and
the BEFORE receipt already carries those keys as null — so what the
control pins is ARMED-vs-UNARMED under one code path, not
new-code-vs-old-code. That is still the control that matters, and the
narrower statement is the true one. Both corrections are recorded in
`tests/test_clear_signal_wireup.py`, where the claim is made.

Suite at ship: 5349 passed, 30 skipped, 3 xfailed, 1 known-
environmental failure; Rust 659 passed. Seven mutations were run
against the wiring, each reddening a named test.

**Provenance addendum, 2026-09-09: gate applicability, read from `140218b` and the tree at HEAD.** Default off: true, and true in the sense this criterion actually asks about. `scripts/go_explore_solve.py:2778`-`2783` (identical at the cited commit, `140218b:scripts/go_explore_solve.py:2348`-`2354`, confirmed byte for byte against HEAD's block by direct diff): `self._conf_shelf_names` is built as a frozenset over the six signal names, kept only when `(cl.get("signals") or {}).get(n)` is a dict and that dict's `enabled` key is not `False`. A profile that declares no `clear.signals` block at all gets `cl.get("signals")` as `None`, every per-signal lookup as `None`, `isinstance(None, dict)` as false, and an empty frozenset: none of the six signals reach the vote. That is the entry's own claim above, "the whole shipped corpus," true of every profile but `bubble_bobble.yaml` and `tetris_b.yaml`, which arm signals explicitly, exactly as the entry's own scope correction (1) already states. The structural default above (an absent `clear.signals` block) is not itself a scalar behind a `.get(key, default)` or `getattr(_, key, default)` call, and its natural short names ("signals", "enabled") are deliberately left untagged here, since those words are common enough elsewhere in the tree to resolve against an unrelated key. `self._conf_shelf_names` is tagged instead, because it is the one identifier unique to this mechanism, and it is in fact reachable through exactly the shape the checker looks for: `armed = getattr(self, "_conf_shelf_names", frozenset())` (`scripts/go_explore_solve.py:2854`, identical at the cited commit, `140218b:scripts/go_explore_solve.py:2424`). Its default there, an empty `frozenset()`, is this mechanism's true inactive position (no signal armed, matching the structural fact above exactly), but the checker's off-test recognizes only the literal strings `off`, `false`, `none` and `0`, so `frozenset()` reads as not-off. This line is expected to stay red either way: the fact is established above by direct citation of the code and its byte-for-byte match to the cited commit, not by the checker's literal-value test.

#### FORGE-GRANT-cv_hall-2026-09-01

**FORGE-GRANT, cv_hall (the Castlevania block-3 hall), granted 2026-09-01
under Matthew's conditional ruling of 2026-09-01, recorded in the build's
PROGRESS.md: bounded, watchdog-gated unattended blocks with hard abort may
run only after the block runner passes its positive control, each block
under a dated entry here, nothing banks without one.** Specification:
`docs/proposals/FORGE_SPEC_2026-09-01.md` (draft, ratification pending),
section 4, live-validation point 2. Wall manifest:
`runs/forge/walls/cv_hall.json`, three progress-shaped members
(`runs/cv_hall_ortho_a`, `runs/cv_hall_ortho_ctrl`,
`runs/cv_hall_true_frontier_1`); campaign verdict STALLED, terminal_runs
3, advances 0, distinct_roots 1, degraded true because prior_best 767 is
not replay-verified. Root state:
`runs/cv_chain_hw2/entrances/entrance_after_2.state`, the entrance every
member's `roots.json` names, sha256
`00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11`; the
runner compares the first 16 hex characters, `00a93d0aae5b27d2`, re-read
from the child's root file on every poll. Block bounds: `max_secs` 1200
and `max_steps` 2000000 per block; at most 5 blocks under this grant.
Each block's plan carries `grant_entry:
"CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01"`; a plan without it is refused
before anything launches. Receipt fields, fixed by the ruling and written
by `src/forge/block.py::run_block` under `runs/forge/cv_hall/<cycle_id>/`:
`wall_id`, `cycle_id`, `grant_entry`, `started`, `ended`, `stop` (budget,
stalled, abort, complete), `attended_hours`, `run_lock_hours`,
`ratio_machine_per_attended`, `ratio_ok` (six machine-hours per attended
hour, reported and never a refusal), `watchdog_trips` (must be zero to
bank), `positive_control` (`injected`, `caught`, `banked_from_reset`),
`fabricated_clears_unretracted`, `banked`, `aborted`, `abort_reason`.
Wrongful reset, as the runner defines it: cells decrease between
consecutive rows, solutions decrease, the root-state hash differs from
the sha above, or the run lock names a holder other than the child; any
one trips the watchdog, which SIGTERMs the process group, releases the
lock, and banks nothing. One wrongful reset that banks an artifact ends
the grant: the runner writes GRANT_ENDED to `runs/forge/grant_state.json`
and refuses every later block. Status at grant: no block has run under
it. The runner's positive control is proven on synthetic children only;
its real-child receipt is the MISTAKES.md entry of 2026-09-02, and until
a receipt from a live solver child under the corrected runner exists,
nothing starts under this grant. Any clear a pilot block produces is an
EXHIBITION result in that run's own solutions ledger, citing flag and
commit; this entry carries no result and never will.

**Addendum, 2026-09-02, receipt shape (FORGE-FIX-2).** The
`positive_control` field fixed above grows from three keys to six:
`injected` (the plan's request flag, meaning unchanged), `injected_done`
(the injection actually wrote bytes), `injected_sha` (the fingerprint the
injection left behind), `root_sha_at_trip` (the fingerprint the watchdog
read at the trip), `caught`, and `banked_from_reset`. `caught` stops
being a copy of `injected`. It is computed by
`src/forge/block.py::positive_control_caught` and reads true only when
the injection fired, the trip reason was `root_state_mismatch`, and the
sha the watchdog read equals the sha the injection wrote. The three added
keys exist so a reviewer can re-derive `caught` from the receipt alone,
without the runner. Reading the field as a three-key dict is superseded;
membership of the fields fixed above is unchanged and no number in this
entry moves.

**Status note, 2026-09-02.** Nothing has run under this grant. The tree
carries no `runs/forge/cv_hall/<cycle_id>/` receipt directory and no
`runs/forge/grant_state.json`; `runs/forge/` holds the two wall manifests
and nothing else. The start condition fixed above, a receipt from a live
solver child under the corrected runner, is still unmet, and the live
protocol is NO-GO on it. Current status is recorded in this repository's
`MISTAKES.md`, entries dated 2026-09-02, and in the status note at the top
of the specification, which is a draft and is not ratified. This note
states where the grant stands and changes nothing the grant fixes.

**Addendum, 2026-09-03, the positive-control block and the block count.** The entry above fixes "at most 5 blocks under this grant". A cycle now runs one further block that is not one of those five: its own positive control, tagged `positive_control`, with its own output directory, its own sandboxed copy of the root state named above, and `inject_wrongful_reset: true` in its plan. It runs before every other block in the cycle. The runner corrupts that sandboxed copy under a live child and the watchdog is meant to trip on it, so the abort is the expected outcome, and `src/forge/loop.py::forge_cycle` refuses to launch any further block in the cycle when the control did not catch. It does not count toward the five: it searches nothing and banks nothing, it exists only to show the watchdog firing before the granted blocks run, and spending a granted block on the check this grant's own start condition demands would take a block away from the work the grant is for. The cycle receipt carries the number as `blocks_under_grant`, which excludes this tag, and carries the control block's own row beside it. For the same reason the cycle receipt's `watchdog_trips_sum` now sums the granted blocks only, with the control's own trip reported separately as `positive_control_watchdog_trips` and the unsplit total kept as `watchdog_trips_sum_all_blocks`: the control trips by construction, and summing it in would make every healthy cycle read as though a wrongful reset had happened under the grant. The condition fixed above, that one wrongful reset which banks an artifact ends the grant, is unchanged and still reads over every block including this one, which banks nothing by construction because it aborts. Nothing else this entry fixes moves.

**Addendum, 2026-09-03, the ruling 17 positive control has run.** The status note above is superseded on one point only: the tree now carries a receipt directory under `runs/forge/cv_hall/`. Ruling 17's second condition, one positive-control run against this grant's OWN root state rather than the `runs/cv_chain_poweron/` entrance the earlier receipt used, is met. Cycle `ruling17_control_20260903T220900`, block tag `positive_control`, at commit `4d35fed`. The child was the real solver (`scripts/go_explore_solve.py` on `configs/castlevania.yaml`, the four hardware flags the root's own sidecar names, 4 workers, seed 0), not a synthetic fixture, and it wrote two real progress rows (`elapsed_s` 60 and 61, `cells` 595 then 599, `steps` 42144 then 42516) before the runner injected. Bounds were `max_secs` 300 against the grant's 1200 and `max_steps` 2000000; the block ran 63 seconds of wall clock. The injection appended 31 bytes to this block's own sandbox copy, `runs/forge/cv_hall/ruling17_control_20260903T220900/positive_control/sandbox/root_state.state`, 21196 bytes, sha256 `3b180d92a7800a27ba63055730384efb12aa5a0df5315233a3490e087e4eba92`; the watchdog read that same fingerprint at the trip and aborted on `root_state_mismatch`, with `watchdog_trips` 1, `banked` empty and the block's `solutions/` quarantined. All six `positive_control` fields the 2026-09-02 addendum fixes are present and read `injected` true, `injected_done` true, `injected_sha` `3b180d92a7800a27`, `root_sha_at_trip` `3b180d92a7800a27`, `caught` true, `banked_from_reset` 0, so `caught` is re-derivable from the receipt alone without the runner. The shared root state `runs/cv_chain_hw2/entrances/entrance_after_2.state` was read once and never written: sha256 `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` before the block and the identical value after, both equal to the sha this grant names, 21165 bytes either side, and the injected marker appears nowhere in it. Receipt at `runs/forge/cv_hall/ruling17_control_20260903T220900/positive_control/block_receipt.json`, copied under `docs/receipts/forge/cv_hall/ruling17_control_20260903T220900/` per ruling 18 with a `SHA256SUMS` covering both copies and both root states. This is the tagged control, so it does not count toward the five granted blocks and `blocks_under_grant` stays 0. It searched nothing and banked nothing, `runs/forge/grant_state.json` still does not exist, and this entry carries no result. The rest of the status note above stands.

**Addendum, 2026-09-03, the control has run inside `forge_cycle`.** The addendum above records a positive control run by a direct `src/forge/block.py::run_block` call. This one records the same control run by `src/forge/loop.py::forge_cycle`, against this grant's own root state, with no block launched under the grant. Cycle `cycle_control_only_20260903T233023`, block tag `positive_control`, arm `ortho`, at commit `b399f70`. `forge_cycle` was invoked with `stop_after_positive_control=True`, a parameter added for this run and fixed by the specification's Clause C addendum of 2026-09-03: the cycle opens with its own control block, re-derives that block's verdict from the receipt's own fields, and ends there, launching no null block, no matched control and no pilot. It read VOID with `stop_reason` `stopped_after_positive_control`, `registration` null and `banked` empty. The child was the real solver (`scripts/go_explore_solve.py` on `configs/castlevania.yaml`, the four hardware flags the root's own sidecar names, 4 workers, seed 0), not a synthetic fixture, and it wrote two real progress rows (`elapsed_s` 60 and 61, `cells` 595 then 602, `steps` 42060 then 42604) before the runner injected. Bounds were `max_secs` 180, the control's own cap taken as the smaller of the cycle budget's 300 and `POSITIVE_CONTROL_MAX_SECS`, against the grant's 1200, and `max_steps` 2000000; the block ran 63 seconds of wall clock. The injection appended 31 bytes to this block's own sandbox copy, `runs/forge/cv_hall/cycle_control_only_20260903T233023/positive_control/sandbox/root_state.state`, 21196 bytes, sha256 `3b180d92a7800a27ba63055730384efb12aa5a0df5315233a3490e087e4eba92`; the watchdog read that same fingerprint at the trip and aborted on `root_state_mismatch`, with `watchdog_trips` 1, `banked` empty and the block's `solutions/` quarantined. All six `positive_control` fields read `injected` true, `injected_done` true, `injected_sha` `3b180d92a7800a27`, `root_sha_at_trip` `3b180d92a7800a27`, `caught` true, `banked_from_reset` 0, and `caught` was re-derived from the receipt alone three times: once by `src/forge/loop.py::check_positive_control` inside the cycle, and twice after it returned, from the cycle receipt's own row and from the block receipt's own fields. The shared root state `runs/cv_chain_hw2/entrances/entrance_after_2.state` was read once and never written: sha256 `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` before the cycle and the identical value after, both equal to the sha this grant names, 21165 bytes either side, and the injected marker appears nowhere in it. This is the tagged control, so `blocks_under_grant` reads 0 in the cycle receipt and `blocks_under_grant_tags` is empty; the five granted blocks are untouched. `watchdog_trips_sum` over the granted blocks is 0, the control's own trip is carried separately as `positive_control_watchdog_trips` 1, and the unsplit total is `watchdog_trips_sum_all_blocks` 1, which is the split the addendum above fixes. The cycle receipt reports `attended_hours` 0.0044, `run_lock_hours` 0.0176, `ratio_machine_per_attended` 4.0 and `ratio_ok` false against the 6.0 floor. That ratio counts this control block's own lock minutes: what the addendum above takes the control out of is the block allowance and the granted-blocks watchdog sum, not the leverage numerator, and `src/forge/loop.py::leverage` says so in its own docstring. The false reading did not settle this cycle's verdict, because Clause B consults the ratio at two points only, immediately before a registration and at the end of the proposal loop, and this cycle returned before both; had it reached either at this leverage it would have read VOID under `leverage_ratio_below_floor` instead. Receipts at `runs/forge/cv_hall/cycle_control_only_20260903T233023/`, copied under `docs/receipts/forge/cv_hall/cycle_control_only_20260903T233023/` per ruling 18 with a `SHA256SUMS` covering both copies, the shared root state and the sandbox copy. This cycle searched nothing and banked nothing, `runs/forge/grant_state.json` still does not exist, and this entry carries no result. The rest of the status note above stands.

**Addendum, 2026-09-04, block 1 of the five has run.** The status note above is superseded on one further point: a block has now run under this grant and counted against its five. Cycle `block1_ortho_20260904T002211`, arm `ortho` at registry index 0, at commit `396e35c`. The cycle's own positive control ran first, through `src/forge/loop.py::forge_cycle` with `stop_after_positive_control=True`, and caught the runner's injection: `injected` true, `injected_done` true, `injected_sha` `3b180d92a7800a27`, `root_sha_at_trip` `3b180d92a7800a27`, `caught` true, `banked_from_reset` 0, abort `root_state_mismatch`, re-derived from the receipt's own fields once inside the cycle and once again after it returned. The granted block, tagged `pilot_0`, was launched by `src/forge/block.py::run_block` from a plan `src/forge/loop.py::_default_block_plan` built, because `forge_cycle` has no mode that runs exactly one block under a grant and its smallest full cycle spends three of the five. Its bounds were `max_secs` 1000 against this grant's ceiling of 1200 and `max_steps` 2000000; it ended on the clock after 1000.1 seconds having taken 698068 steps. The child was the real solver (`scripts/go_explore_solve.py` on `configs/castlevania.yaml`, the four hardware flags the root's own sidecar names, 4 workers, seed 0) carrying the frozen proposal's flag and knobs, `--ortho up --ortho-pin-secs 500.0 --ortho-bias 0.3 --ortho-band 1 --ortho-weight 4.0 --ortho-macro-p 0.0`, frozen at sha256 `4cb0c68293ee819187a78affb0cebd4b862a2a37f5ddb8fd62153eb72bcf9941` before the pilot and verified unchanged after it. The arm was selected by `src/forge/registry.py::select_arm`, which returns an index into the registry and never a name; the designer and the refuter are the deterministic table lookups in `src/forge/proposal.py`, and the refuter rejected nothing over zero repair rounds. On the granted block `watchdog_trips` is 0, `banked` is empty, `aborted` is false, `abort_reason` is null and `fabricated_clears_unretracted` is 0. The shared root state `runs/cv_chain_hw2/entrances/entrance_after_2.state` was read once and never written: sha256 `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` before the cycle and the identical value after, both equal to the sha this grant names, 21165 bytes either side, and the injected marker appears nowhere in it. `blocks_under_grant` reads 1 with `blocks_under_grant_tags` `["pilot_0"]`, so four of the five remain. The cycle read VOID with `stop_reason` `leverage_ratio_below_floor`: `attended_hours` 0.2597, `run_lock_hours` 0.2953 and `ratio_machine_per_attended` 1.1371 against the 6.0 floor, which Clause B of the specification addendum of 2026-09-03 reads as VOID. Nothing registered, nothing was queued and nothing banked. The rendered ledger entry at `runs/forge/cv_hall/block1_ortho_20260904T002211/CLAIMS_ENTRY.md` carries status FORGE-VOID and `src/forge/ledger.py::check_vocabulary` returns an empty list over it; it is not landed into the FORGE entries section of this file, because a VOID cycle has nothing to land there. The wall did not advance: `max_gx_in_max_area` sat at 751, the replay-verified frontier, for 420 seconds, reached 767 at 480 seconds and stopped there, and 767 is the `prior_best` this grant's own manifest already names as the phantom pin, so the campaign verdict for cv_hall is unchanged at STALLED. The pre-registered stage-1 activity counter `ortho_selections` read 76 at the last progress row, having read 0 through 900 seconds: the arm arms only after the x frontier has been pinned for `--ortho-pin-secs`, and the frontier's own move at 480 seconds reset that clock, leaving the arm armed for the last 38 seconds of the block. Stage 2 was not read and no stage-2 verdict is credited, because a single granted block leaves no matched control to compare against. Receipts at `runs/forge/cv_hall/block1_ortho_20260904T002211/`, copied under `docs/receipts/forge/cv_hall/block1_ortho_20260904T002211/` per ruling 18 with a `SHA256SUMS` of 33 lines covering both copies, the shared root state and the control's sandbox copy. `runs/forge/grant_state.json` still does not exist and this entry carries no result. The rest of the status note above stands.

**Addendum, 2026-09-04, attended time is human minutes, and the declared review cost per block.** The addendum above reports block 1's leverage ratio as 1.1371 and reads it as VOID. That number is wrong in kind, not in size. `attended_hours` 0.2597 was not a reading of anybody's time: the driver at `docs/receipts/forge/cv_hall/block1_ortho_20260904T002211/driver.py` called `src/forge/block.py::append_attended` with `start` set to its own `t0` and let `end` default to the wall clock, so the attended column carried the block's own duration and the ratio divided machine hours by machine hours. Matthew ruled on 2026-09-04 that attended time is the minutes a person actually spends on a block, launching it, watching it and reading its receipt, and never the block's clock. The specification's Clause D addendum of 2026-09-04 states the rule and `src/forge/block.py` enforces it: an attended row is `{author, minutes, source, block, written_at}` with `source` `declared` or `measured`, `append_attended` refuses `start`, `end`, `who` and `checked` with `AttendedSourceError`, and a row appended past that hook contributes zero hours because `_attended_rows` reads declared minutes only. The four rows already in `runs/forge/attended.jsonl` are of the superseded shape and now read as zero declared minutes rather than 0.555 hours; they stay where they are as the record of what happened, and no receipt already written is edited.

This grant now declares what one block costs a person: **five minutes per block, the launch preflight plus the receipt read after it.** Five is what the block 1 run actually took a person outside its own clock, on the driver's own preflight list, the writer-lock and root-sha checks, the grant-anchor and grant-state checks, and the receipt read at the end; the fourteen minutes its first attended row spans include waiting on the box, which is not attention. A block that finds no declared row naming it takes this number, writes it into `runs/forge/attended.jsonl` under its own block id, and records `attended_source: "grant_default"`. `attended_source` joins the receipt fields this grant fixes, beside `attended_hours`, and takes `declared`, `measured`, `mixed`, `grant_default` or `attended_hours_fn`; the cycle receipt carries one entry per block in `attended_sources`. The ratio itself is unchanged in form, `run_lock_hours / attended_hours` against the same 6.0 floor, reported by `run_block` and never refused there, read as VOID by a cycle under Clause B.

Two consequences are recorded here rather than left to be discovered. Block 1 re-read under this rule would have read `attended_hours` 0.1667, `run_lock_hours` 0.2953 and `ratio_machine_per_attended` 1.7714: still under the floor, still VOID, and the ratification note's expectation that human minutes would put it "well above the 6:1 floor" is withdrawn. And the floor is unreachable at this grant's own bounds: a block at the `max_secs` ceiling of 1200 is 0.3333 machine-hours against five declared minutes of 0.0833 attended hours, which is exactly 4.0, and running more blocks does not move it because both sides grow together. Six machine-hours per attended hour needs a declared review cost under 3.33 minutes per block, or blocks longer than the 1200 seconds this grant allows, or one declared interval covering several blocks. That is an open question for the grant and is not settled by picking a friendlier number here. Nothing in this addendum changes the block bounds, the block allowance, the wrongful-reset definition, the positive-control fields or the count of blocks used, which stays 1 of 5.

**Addendum, 2026-09-07, attended minutes are declared per review and cover a batch of blocks.** The addendum above declares five minutes per block as this grant's standing review cost. That declaration is withdrawn. Matthew ruled on 2026-09-04 at 09:30, recorded in the ratification note `reports/macos-emulation-and-training/2026-09-03-RATIFICATION-DECISION.md`, that a person reviews a batch of blocks in one sitting and declares those minutes once, and that the ratio for a cycle is the machine hours of the blocks a declaration covers divided by the declared minutes. Blocks with no covering declaration read as unreviewed, not as free. The specification's Clause E addendum of 2026-09-07 states the rule and `src/forge/block.py` enforces it.

An attended row is now a declaration and names the blocks it covers: `{author, minutes, source, covers, written_at}`, where `covers` is a list of block ids and `source` is still `declared` or `measured`. `append_attended` refuses the superseded per-block `block` keyword by name, alongside the `start`, `end`, `who` and `checked` it already refused, and `_attended_rows` ignores a per-block row appended past the hook, so the retired default cannot come back through the log. A block's attended hours are the covering declaration's hours times that block's share of the covered blocks' machine hours, which makes every block one declaration covers read the same ratio: the covered machine hours over the declared hours. Machine hours come from a new file this grant now fixes beside the attended log, `runs/forge/blocks.jsonl`, one row per block that reached its receipt, `{block, run_lock_hours, receipt_path, written_at}`, written by `src/forge/block.py::run_block`. A declaration naming a block id that file has never held is refused, because prorating a person's minutes across a block that never ran would shrink every real block's share and inflate its ratio.

The receipt fields this grant fixes move on three points. `attended_hours` may now be null, which reads unreviewed and is not the same as zero. `ratio_reason` joins the fields, taking null when the block has a ratio, `no covering declaration` when nobody has reviewed it, `covering declaration is zero minutes` when the review was declared at zero, or `block took no share of the covering declaration` when the block held the run lock for no measurable time and so took none of a real review. `attended_source` takes `declared`, `measured`, `mixed`, `unreviewed` or `attended_hours_fn`; `grant_default` is gone with the per-block default it labelled, and no receipt on disk ever carried either, because no block ran under this grant between the addendum above and this one. The cycle receipt sums attended hours across its blocks instead of taking the maximum, since each block now carries only its own prorated share, and it carries `ratio_reason` and `unreviewed_blocks` beside the ratio. One unreviewed block makes the whole cycle unreviewed, because that block's machine hours are real and its review is unknown.

Block 1 is restated, not edited. Cycle `block1_ortho_20260904T002211` reported `attended_hours` 0.2597, `run_lock_hours` 0.2953 and `ratio_machine_per_attended` 1.1371 when it ran, and 1.7714 under the per-block default the addendum above declared. Under this rule it reads UNREVIEWED: no declaration covers either of its two blocks, so `attended_hours` is null, `ratio_machine_per_attended` is null, `ratio_ok` is false and `ratio_reason` is `no covering declaration`. Its machine hours are unchanged and still reported, 0.0175 for the `positive_control` block and 0.2778 for `pilot_0`, 0.2953 summed. The cycle verdict is unchanged at VOID; the stop reason under this rule is `leverage_ratio_unmeasured` rather than `leverage_ratio_below_floor`. The receipts already on disk are not edited and this paragraph is the restatement. Block 1 becomes a number again only when a person declares the minutes of a review covering those two block ids, and until then it is unreviewed and not free.

The 4.0 ceiling the addendum above records is withdrawn with the per-block default that produced it. Four blocks at this grant's own `max_secs` ceiling of 1200 are 1.3333 machine hours; one ten-minute review covering all four is 0.1667 attended hours; the ratio is 8.0 and clears the 6.0 floor, and each of the four blocks reads that same 8.0. The open question the addendum above names is answered by the batch and not by choosing a friendlier number per block. One consequence takes its place, and is named here rather than left to be found. A declaration can only name blocks that have run, so a cycle whose blocks finish before anyone reviews them reads unreviewed at both of Clause B's consultation points and registers nothing; a cycle that means to register has to have its review declared before its proposal loop ends. Nothing in this addendum changes the block bounds, the block allowance, the wrongful-reset definition, the positive-control fields, or the count of blocks used, which stays 1 of 5.

**Amendment, 2026-09-07, a covers list is scoped to one grant, and a declaration is a human's claim.** A skeptic replayed six adversarial paths against the code behind the addendum above on 2026-09-07 and two of them made `ratio_ok` read true with no genuine review behind the number. Both are closed. Nothing in the arithmetic above moves and no number in this entry changes; what changes is what a `covers` list may contain and where a declaration may be written from. The specification's Clause E amendment of 2026-09-07 states the rule.

First, a `covers` list is scoped to ONE grant. Proration divides a sitting's minutes by the covered blocks' machine hours, so every id named shrinks every other id's share, and the only membership check was that an id existed. Padding a genuine ten-minute review of one 1.0-machine-hour block with one already-run 50.0-machine-hour block from the contra_wall grant took the target's reading from 6.0, borderline at this floor, to 306.0: fifty-one times the leverage for no further minute of review, both ids real. The block index `runs/forge/blocks.jsonl` this grant fixes now carries the grant each block ran under, `{block, run_lock_hours, grant_entry, receipt_path, written_at}`, taken from the plan's grant anchor, which `run_block` can always supply because a plan with no anchor is refused at `no_grant_anchor` before any row is written. `append_attended` refuses a `covers` list whose blocks do not all carry the same grant and one whose stated grant disagrees with the index, and the accepted attended row gains `grant_entry`, so it is `{author, minutes, source, covers, grant_entry, written_at}` and the log records the grant its arithmetic assumed. Proration is scoped the same way on the read side, so a row hand-written past the hook cannot inflate a ratio either; dropping a foreign block from the denominator can only make a target's attended hours larger and its ratio smaller. An attended row with no `grant_entry`, and an index row with no `grant_entry`, are both ignored, which makes the blocks they name read unreviewed rather than free.

Second, and stated plainly because overstating it would repeat the error this clause exists to correct: **an attended declaration is a human's claim about minutes a human spent, and the code cannot verify it.** `append_attended` validates a declaration's shape and has no way to see who called it. `author` is a string, and a script passing `author="ci-bot"` produced a valid declaration and a block reading `ratio 24.0, ratio_ok true`. The human-facing entry point is now `src/forge/attend.py`, run as `python -m src.forge.attend`, which refuses to write when stdin is not a terminal unless the caller passes `--i-am-a-human-reviewing`. That flag is a statement, not an authentication: a script can pass it. It makes an interactive session pass without ceremony and forces an automated writer to say on the command line that a person is standing behind the minutes. It is a tripwire against a declaration appearing as a side effect of other automation, not a wall against a determined one. The denominator of this grant's leverage ratio is a human number, and nothing in this repository makes it honest.

Block 1 is unaffected: no declaration covers either of its blocks under either rule, it still reads UNREVIEWED with `attended_hours` null and `ratio_reason` `no covering declaration` against unchanged machine hours of 0.2953, and it is still VOID. Nothing in this amendment changes the block bounds, the block allowance, the wrongful-reset definition, the positive-control fields, or the count of blocks used, which stays 1 of 5.

**Addendum, 2026-09-07, block 2 of the five has run, and it reads unreviewed rather than under the floor.** A second block has now run under this grant and counted against its five. Cycle `block2_ortho_20260907T165037`, arm `ortho` at registry index 0, at commit `629ac40`. The cycle's own positive control ran first, through `src/forge/loop.py::forge_cycle` with `stop_after_positive_control=True`, and caught the runner's injection: `injected` true, `injected_done` true, `injected_sha` `3b180d92a7800a27`, `root_sha_at_trip` `3b180d92a7800a27`, `caught` true, `banked_from_reset` 0, abort `root_state_mismatch`, `watchdog_trips` 1, `banked` empty, re-derived from the receipt's own fields once inside the cycle and once again after it returned. The granted block, tagged `pilot_0`, was launched by `src/forge/block.py::run_block` from a plan `src/forge/loop.py::_default_block_plan` built, for the reason the 2026-09-04 addendum gives: `forge_cycle` has no mode that runs exactly one block under a grant. Its bounds were `max_secs` 1000 against this grant's ceiling of 1200 and `max_steps` 2000000; 1000 rather than 1200 because the dispatch's wall bound for the whole run was 1200 seconds and the control's own cap, `loop.py::POSITIVE_CONTROL_MAX_SECS`, is 180, so the driver asserted 180 plus the block budget against 1200 before launching. The block ended on the clock after 1000.4 seconds having taken 701056 steps, and the run's own wall clock was 1063.78 seconds. The child was the real solver (`scripts/go_explore_solve.py` on `configs/castlevania.yaml`, the four hardware flags the root's own sidecar names, 4 workers, seed 0) carrying the frozen proposal's flag and knobs, `--ortho up --ortho-pin-secs 500.0 --ortho-bias 0.3 --ortho-band 1 --ortho-weight 4.0 --ortho-macro-p 0.0`, frozen at sha256 `4cb0c68293ee819187a78affb0cebd4b862a2a37f5ddb8fd62153eb72bcf9941` before the pilot and verified unchanged after it, which is the same digest block 1 froze from the same deterministic designer on unchanged inputs. The arm was selected by `src/forge/registry.py::select_arm`, which returns an index into the registry and never a name, and every one of its reason codes is byte-identical to block 1's; the refuter rejected nothing over zero repair rounds. On the granted block `watchdog_trips` is 0, `banked` is empty, `aborted` is false, `abort_reason` is null and `fabricated_clears_unretracted` is 0. The shared root state `runs/cv_chain_hw2/entrances/entrance_after_2.state` was read once and never written: sha256 `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` before the cycle and the identical value after, both equal to the sha this grant names, 21165 bytes either side, and the injected marker appears nowhere in it. `blocks_under_grant` reads 1 with `blocks_under_grant_tags` `["pilot_0"]`, so two of the five are spent and three remain.

The cycle read VOID with `stop_reason` `leverage_ratio_unmeasured`, which is the Clause E reading and not the Clause B reading block 1 got. This run wrote no attended declaration, because Clause E puts that in a person's hands over a batch and this grant's batch is declared after block 5. The cycle receipt carries `attended_hours` null, `attended_sources` `unreviewed` for both blocks, `ratio_machine_per_attended` null, `ratio_ok` false, `ratio_reason` `no covering declaration` and `unreviewed_blocks` `["positive_control", "pilot_0"]`, against `run_lock_hours` 0.2955, which is the control's 0.0176 plus the block's 0.2779. `runs/forge/attended.jsonl` holds the same four superseded rows it held before this run and gained none. Nothing registered, nothing was queued and nothing banked. The rendered ledger entry at `runs/forge/cv_hall/block2_ortho_20260907T165037/CLAIMS_ENTRY.md` carries status FORGE-VOID and `src/forge/ledger.py::check_vocabulary` returns an empty list over it; it is not landed into the FORGE entries section of this file, because a VOID cycle has nothing to land there.

The wall did not move. Taken as the maximum over each block's own progress rows, `max_gx_in_max_area` reads 767 in both blocks, `solutions` reads 0 in both, and `cells` reads 5480 against block 1's 4742 for 701056 steps against 698068. 767 is the `prior_best` this grant's own manifest already names as the phantom pin and 751 is the replay-verified frontier, so reaching it is not passing it and the campaign verdict for cv_hall is unchanged at STALLED. The only column that moved is search volume behind the same pin.

What this block adds to block 1 is one comparison, and it points against the arm. The pre-registered stage-1 activity counter `ortho_selections` read 504 at the last progress row against block 1's 76, because the frontier's move to 767 came at 300 seconds here and at 480 seconds there, so the pin clock crossed `--ortho-pin-secs` at 780 seconds rather than 960 and the arm was armed for the last 218 seconds of the block rather than the last 38. Under 5.7 times the arming, the pre-registered stage-2 metric `ortho_cols_improved` read 54 against block 1's 53. It read 48 at 60 seconds in both blocks, before a single ortho selection, and moved from 52 to 54 across block 2's whole armed span. That is a reading and not a verdict: stage 2 compares the pilot against a matched control block at the same seed and budget with the arm off, no matched control block ran in this cycle, `forge_gate` was not called, and no stage-2 verdict is credited. Settling it costs a second granted block.

One consequence of the amendment above is recorded here because the batch declaration will meet it. A declaration may only name block ids that `runs/forge/blocks.jsonl` holds, and that index did not exist when block 1 ran: block 2's control wrote the first row into it, and the file now holds exactly this cycle's two ids. `append_attended` refuses a `covers` list naming block 1's two ids, alone or beside block 2's, with `AttendedSourceError` naming them; a probe run against the real index and a temporary attended log is recorded in the receipt README, and `runs/forge/attended.jsonl` was not touched by it. So the sentence in the addendum above, that block 1 becomes a number again when a person declares a review covering those two block ids, cannot be acted on as written. Blocks 2 through 5 are reachable because each writes its own index row as it finishes, and the batch declared after block 5 can cover four granted blocks and their four controls. Block 1's machine hours stay real, reported and unreviewable. Nothing in this addendum changes the block bounds, the block allowance, the wrongful-reset definition, the positive-control fields, or the arithmetic Clause E fixes.

Receipts at `runs/forge/cv_hall/block2_ortho_20260907T165037/`, copied under `docs/receipts/forge/cv_hall/block2_ortho_20260907T165037/` per ruling 18 with a `SHA256SUMS` of 36 lines covering both copies, the attended log, the block index, the shared root state and the control's sandbox copy; `shasum -c` reads 36 of 36 OK and the 13 twin pairs carry identical digests. `runs/forge/grant_state.json` still does not exist and this entry carries no result. The rest of the status note above stands.

**Forward correction, 2026-09-08.** The `shasum -c` figure in the sentence above is superseded, and the sentence is left standing as the record of what the check read when it was written. That `SHA256SUMS` pins two shared, append-only logs by their live paths, `runs/forge/attended.jsonl` and `runs/forge/blocks.jsonl`, and both have been written to since. Re-run from the repo root at HEAD `52a4e23`, `shasum -c docs/receipts/forge/cv_hall/block2_ortho_20260907T165037/SHA256SUMS` reads 34 of 36 OK with exactly those two paths FAILED; every other line, including both frozen copies of this cycle's own receipt and the shared root state, still reads OK. The sentence was true when written: `git blame` puts it in commit `fd24b41`, 2026-09-07T17:15:18-07:00, and the divergence was introduced later, by commit `aa09916`, 2026-09-07T18:52:44-07:00, which appended the cv_hall batch declaration to `runs/forge/attended.jsonl`. The receipt for that commit is `docs/receipts/forge/cv_hall/batch_2_to_5_review.md`, and its own `docs/receipts/forge/cv_hall/batch_2_to_5_review.SHA256SUMS` reads 2 of 2 OK at HEAD over those same two live logs. Nothing here changes this cycle's VOID reading.

**Addendum, 2026-09-07, block 3 of the five has run, and the arm's own metric did not follow the arm.** A third block has now run under this grant and counted against its five. Cycle `block3_ortho_20260907T171948`, arm `ortho` at registry index 0, at commit `fd24b41`, which is block 2's own receipt commit and carries no change to `src/`, `scripts/` or `configs/` against block 2's `629ac40`, so this block ran byte-identical code and is a third sample of one configuration. The cycle's own positive control ran first, through `src/forge/loop.py::forge_cycle` with `stop_after_positive_control=True`, and caught the runner's injection: `injected` true, `injected_done` true, `injected_sha` `3b180d92a7800a27`, `root_sha_at_trip` `3b180d92a7800a27`, `caught` true, `banked_from_reset` 0, abort `root_state_mismatch`, `watchdog_trips` 1, `banked` empty, re-derived from the receipt's own fields once inside the cycle and once again after it returned. The granted block, tagged `pilot_0`, was launched by `src/forge/block.py::run_block` from a plan `src/forge/loop.py::_default_block_plan` built, for the reason the 2026-09-04 addendum gives: `forge_cycle` has no mode that runs exactly one block under a grant. Its bounds were `max_secs` 1000 against this grant's ceiling of 1200 and `max_steps` 2000000; 1000 rather than 1200 because the dispatch's wall bound for the whole run was 1200 seconds and the control's own cap, `loop.py::POSITIVE_CONTROL_MAX_SECS`, is 180, so the driver asserted 180 plus the block budget against 1200 before launching. The block ended on the clock after 1000.2 seconds having taken 718032 steps, and the run's own wall clock was 1063.35 seconds. The child was the real solver (`scripts/go_explore_solve.py` on `configs/castlevania.yaml`, the four hardware flags the root's own sidecar names, 4 workers, seed 0) carrying the frozen proposal's flag and knobs, `--ortho up --ortho-pin-secs 500.0 --ortho-bias 0.3 --ortho-band 1 --ortho-weight 4.0 --ortho-macro-p 0.0`, frozen at sha256 `4cb0c68293ee819187a78affb0cebd4b862a2a37f5ddb8fd62153eb72bcf9941` before the pilot and verified unchanged after it, the same digest blocks 1 and 2 froze from the same deterministic designer on unchanged inputs. The arm was selected by `src/forge/registry.py::select_arm`, which returns an index into the registry and never a name, and every one of its reason codes is byte-identical to blocks 1 and 2's; the refuter rejected nothing over zero repair rounds. On the granted block `watchdog_trips` is 0, `banked` is empty, `aborted` is false, `abort_reason` is null and `fabricated_clears_unretracted` is 0. The shared root state `runs/cv_chain_hw2/entrances/entrance_after_2.state` was read once and never written: sha256 `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` before the cycle and the identical value after, both equal to the sha this grant names, 21165 bytes either side, and the injected marker appears nowhere in it. `blocks_under_grant` reads 1 with `blocks_under_grant_tags` `["pilot_0"]`, so three of the five are spent and two remain. The driver summed `blocks_under_grant` over every cycle receipt already under `runs/forge/cv_hall/` and refused unless the total read exactly 2, then asserted that spending one more stays inside the five.

The cycle read VOID with `stop_reason` `leverage_ratio_unmeasured`, the same reading and the same kind as block 2. No declaration covers either block, so `attended_hours` is null, `ratio_machine_per_attended` is null, `ratio_ok` is false and `ratio_reason` is `no covering declaration`; `run_lock_hours` is 0.2953, the control's 0.0175 plus the block's 0.2778. This run wrote no attended row and `runs/forge/attended.jsonl` still holds its four superseded rows, read as zero declared minutes. The batch is declared after block 5, per Clause E, and nothing was written on a person's behalf. `runs/forge/blocks.jsonl` grew from two rows to four, this cycle's two ids beside block 2's, each carrying this grant's entry, so the batch declaration can reach all four; it still cannot reach block 1's two ids, for the reason the addendum above records, and no probe was re-run for it. Nothing registered, nothing was queued and nothing banked. The rendered ledger entry at `runs/forge/cv_hall/block3_ortho_20260907T171948/CLAIMS_ENTRY.md` carries status FORGE-VOID and `src/forge/ledger.py::check_vocabulary` returns an empty list over it; it is not landed into the FORGE entries section of this file, because a VOID cycle has nothing to land there.

The wall did not move. `max_gx_in_max_area` sat at the replay-verified frontier of 751 for 709 seconds, longer than either earlier block, reached 767 there and stopped, and 767 is the `prior_best` this grant's own manifest already names as the phantom pin, so the campaign verdict for cv_hall is unchanged at STALLED. Best seen reads 767 in all three granted blocks and solutions reads 0 in all three. Steps read 698068, 701056 and 718032, and cells read 4742, 5480 and 4640. That last column corrects a reading in block 2's own receipt, which took its 738-cell rise over block 1 as search volume at a fixed frontier: with a third sample at the same budget and the same knobs, cells spans 4640 to 5480 while block 3 took the most steps of the three and finished with the fewest cells, so the cells delta between any two blocks of this grant is within run-to-run spread and carries no signal about the arm. Block 2's receipt is not edited and this sentence is the correction.

The pre-registered stage-1 activity counter `ortho_selections` read 363 at the last progress row and stage 1 reads ARMED on it. What block 3 settles is the relation between that counter and the pre-registered stage-2 metric, and it points against the arm. The arm arms once `pinned_secs` reaches `--ortho-pin-secs` and disarms when the frontier moves and resets that clock, and both fields are in every progress row, so the armed window is read from the rows. Block 1's frontier moved at about 459 seconds and its arm armed at about 959, leaving 39 armed seconds and 76 selections; block 2's moved at about 246 and armed at about 746, leaving 252 armed seconds and 504 selections; block 3's arm armed at about 516, the frontier moved at about 709 and reset the clock, and the arm stayed disarmed for the final 288 seconds, leaving 193 armed seconds and 363 selections. `ortho_cols_improved` ended at 53, 54 and 53. Block 3 logged nearly five times block 1's selections over nearly five times its armed seconds and ended on the same 53. In block 3 the metric read 52 just after the arm disarmed and 53 at the last row, so it gained a column over 288 seconds with the counter frozen; it also read 48 at 60 seconds in all three blocks and 49 to 51 by 300 seconds, before a single selection fired in any of them. Block 3 is the first block in which the frontier moved while the arm was armed, and that is not evidence for the arm: blocks 1 and 2 both reached the same 767 with `ortho_selections` sitting at exactly 0, and block 3 reached it last of the three. Across three granted blocks the arm has logged 943 selections and the metric has ended at 53, 54 and 53. Stage 2 was not read and no stage-2 verdict is credited, because a single granted block leaves no matched control to compare against and the driver does not call `forge_gate`; the arm's registered stage-2 gate is 8 against a matched control, and running one costs a granted block. One field in the receipt's `summary.json` overstates block 3's armed window and the receipt README states so: `wall.arming.block3.armed_span_s` reads 458 because it spans from the first nonzero cumulative selection counter to the last row and so runs past the disarm; the figure to cite is the 193 seconds read off `pinned_secs`.

Receipts at `runs/forge/cv_hall/block3_ortho_20260907T171948/`, copied under `docs/receipts/forge/cv_hall/block3_ortho_20260907T171948/` per ruling 18 with a `SHA256SUMS` of 36 lines covering both copies, the attended log, the block index, the shared root state and the control's sandbox copy; `shasum -c` reads 36 of 36 OK and the 13 twin pairs carry identical digests. `runs/forge/grant_state.json` still does not exist and this entry carries no result. The rest of the status note above stands.

**Forward correction, 2026-09-08.** The `shasum -c` figure in the sentence above is superseded by the same later commit that supersedes block 2's, and the sentence is left standing. Re-run from the repo root at HEAD `52a4e23`, `shasum -c docs/receipts/forge/cv_hall/block3_ortho_20260907T171948/SHA256SUMS` reads 34 of 36 OK, with the two shared append-only logs this `SHA256SUMS` also pins by their live paths, `runs/forge/attended.jsonl` and `runs/forge/blocks.jsonl`, FAILED and every other line still OK. `git blame` puts the corrected sentence in commit `abcd9db`, 2026-09-07T17:46:30-07:00, before commit `aa09916`, 2026-09-07T18:52:44-07:00, which appended the cv_hall batch declaration to `runs/forge/attended.jsonl`; the receipt is `docs/receipts/forge/cv_hall/batch_2_to_5_review.md`. Nothing here changes this cycle's VOID reading.


**Addendum, 2026-09-07, block 4 of the five has run, the wall held a fourth time, and the armed-seconds correction is now in the tool rather than in the prose.** A fourth block has run under this grant and counted against its five. Cycle `block4_ortho_20260907T175424`, arm `ortho` at registry index 0, at commit `abcd9db`, which is block 3's own receipt commit and carries no change to `src/`, `scripts/` or `configs/` against block 3's `fd24b41`, so this block ran byte-identical code to blocks 2 and 3. The cycle's own positive control ran first, through `src/forge/loop.py::forge_cycle` with `stop_after_positive_control=True`, and caught the runner's injection: `injected` true, `injected_done` true, `injected_sha` `3b180d92a7800a27`, `root_sha_at_trip` `3b180d92a7800a27`, `caught` true, `banked_from_reset` 0, abort `root_state_mismatch`, `watchdog_trips` 1, `banked` empty, re-derived from the receipt's own fields once inside the cycle and once again after it returned. The granted block, tagged `pilot_0`, was launched by `src/forge/block.py::run_block` from a plan `src/forge/loop.py::_default_block_plan` built, for the reason the 2026-09-04 addendum gives: `forge_cycle` has no mode that runs exactly one block under a grant. Its bounds were `max_secs` 1000 against this grant's ceiling of 1200 and `max_steps` 2000000; 1000 rather than 1200 because the dispatch's wall bound for the whole run was 1200 seconds and the control's own cap, `loop.py::POSITIVE_CONTROL_MAX_SECS`, is 180, so the driver asserted 180 plus the block budget against 1200 before launching. The block ended on the clock after 1000.0 seconds having taken 715392 steps, and the run's own wall clock was 1063.59 seconds. The child was the real solver (`scripts/go_explore_solve.py` on `configs/castlevania.yaml`, the four hardware flags the root's own sidecar names, 4 workers, seed 0) carrying the frozen proposal's flag and knobs, `--ortho up --ortho-band 1 --ortho-bias 0.3 --ortho-macro-p 0.0 --ortho-pin-secs 500.0 --ortho-weight 4.0`, frozen at sha256 `4cb0c68293ee819187a78affb0cebd4b862a2a37f5ddb8fd62153eb72bcf9941` before the pilot and verified unchanged after it, the same digest blocks 1, 2 and 3 froze from the same deterministic designer on unchanged inputs. The arm was selected by `src/forge/registry.py::select_arm`, which returns an index into the registry and never a name; the refuter rejected nothing over 0 repair rounds. On the granted block `watchdog_trips` is 0, `banked` is empty, `aborted` is false, `abort_reason` is null and `fabricated_clears_unretracted` is 0. The shared root state `runs/cv_chain_hw2/entrances/entrance_after_2.state` was read once and never written: sha256 `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` before the cycle and the identical value after, both equal to the sha this grant names, and the injected marker appears nowhere in it. `blocks_under_grant` reads 1 with `blocks_under_grant_tags` `["pilot_0"]`, so four of the five are spent and one remains. The driver summed `blocks_under_grant` over every cycle receipt already under `runs/forge/cv_hall/` and refused unless the total read exactly 3, then asserted that spending one more stays inside the five.

The cycle read VOID with `stop_reason` `leverage_ratio_unmeasured`, the same reading and the same kind as blocks 2 and 3. No declaration covers either block, so `attended_hours` is null, `ratio_machine_per_attended` is null, `ratio_ok` is false and `ratio_reason` is `no covering declaration`; `run_lock_hours` is 0.2954, the control's 0.0175 plus the block's 0.2779. This run wrote no attended row and `runs/forge/attended.jsonl` still holds its 4 superseded rows, read as zero declared minutes. The batch is declared after block 5, per Clause E, and nothing was written on a person's behalf. That is why the receipt reads unreviewed rather than under the floor: the ratio was not measured at all, and an unmeasured ratio is not a failed one. `runs/forge/blocks.jsonl` grew from 4 rows to 6, this cycle's two ids beside the earlier ones, each carrying this grant's entry, so the batch declaration can reach them; it still cannot reach block 1's two ids, for the reason the 2026-09-04 addendum records, and no probe was re-run for it. Nothing registered, nothing was queued and nothing banked. The rendered ledger entry at `runs/forge/cv_hall/block4_ortho_20260907T175424/CLAIMS_ENTRY.md` carries status FORGE-VOID and `src/forge/ledger.py::check_vocabulary` returns an empty list over it; it is not landed into the FORGE entries section of this file, because a VOID cycle has nothing to land there.

The wall did not move. `max_gx_in_max_area` reached 767 and stopped, the same figure blocks 1, 2 and 3 reached, and 767 is the `prior_best` this grant's own manifest pins; `advanced_past_prior_best` is false and `wall_moved` is false. `solutions` is 0 in all four blocks. Against block 1, the block this dispatch names as the baseline, `delta_vs_block1` is `{"best_seen": 0, "cells": 170, "solutions": 0, "steps": 17324}`. The cells column remains noise: 4742, 5480, 4640, 4912 across the four blocks at the same budget and the same knobs, a spread of 840 cells, which confirms for a second time the correction block 3 made to block 2's reading of its own rise.

Two things this block adds that the earlier three did not. First, the armed-seconds correction is in the tool. Blocks 2 and 3 both quoted an armed window in prose and both recorded that the receipt field beside it, `wall.arming.blockN.armed_span_s`, overstated it by running past a disarm. This driver computes `armed_secs_by_pin_clock` off `pinned_secs`, the field the arm itself arms on, taking a stretch's start as `elapsed_s` minus `pinned_secs` so that it survives the roughly 60-second row sampling and reading the instant the frontier moved off the first row after a reset. Run over blocks 1, 2 and 3 it returns 39, 252 and 193, which are exactly the three figures those receipts cite, and the driver asserts that before applying the same arithmetic to block 4; `armed_secs_pin_clock_reproduces_published_1_2_3` is true. Block 4's own armed window is 23 seconds against 42 selections. Across four granted blocks the arm has logged 985 selections, armed for 39, 252, 193, 23 seconds, and the pre-registered stage-2 metric `ortho_cols_improved` has ended at 53, 54, 53, 53. Block 4 is the cleanest reading of the relation block 3 first flagged: its arm disarmed when the frontier moved and never rearmed, so the last 458 seconds ran with the activity counter frozen at 42, and over exactly those seconds `ortho_cols_improved` moved +1. The metric the arm is graded on moves without the arm, which is a property of the pre-registration rather than of this run. Stage 2 was not read and no stage-2 verdict is credited, because a single granted block leaves no matched control to compare against and the driver does not call `forge_gate`.

Second, and this corrects a gap in the three earlier entries rather than in a receipt: block 1 did not run the same code as blocks 2, 3 and 4. It ran at `396e35c`, and `git diff --stat 396e35c abcd9db -- src/ scripts/ configs/` is not empty. `scripts/go_explore_solve.py`, the solver these blocks run, differs by 367 insertions and 2 deletions between block 1's commit and this one. Both deleted lines belong to the one-way-door feature, which is gated on a `solve.room_fp.one_way_door` profile key that `configs/castlevania.yaml` does not carry, and the telemetry schema is unchanged at 30 fields per progress row on both sides. That is evidence the change is inert for this wall and it is not proof; no replay of block 1's code against block 4's inputs was run and none is claimed. The accurate statement is that blocks 2, 3 and 4 are three samples of one configuration and block 1 is a sample of a configuration that differs by a gated, apparently inert solver change. It does not change the reading, because all four reached the same 767 and returned the same 0 solutions. Blocks 1 through 3's receipts are immutable and are not edited; this paragraph is the dated correction.

Receipts at `runs/forge/cv_hall/block4_ortho_20260907T175424/`, copied under `docs/receipts/forge/cv_hall/block4_ortho_20260907T175424/` per ruling 18 with a `SHA256SUMS` of 37 lines covering both copies, the attended log, the block index, the shared root state and both sandbox copies; `shasum -c` reads 37 of 37 OK and the 13 twin pairs carry identical digests. This block hashes one path the earlier three did not, the granted block's own sandbox copy `pilot_0/sandbox/root_state.state`, whose digest is byte-identical to the shared root while the control's sandbox copy carries the injected `3b180d92a7800a27`, so the two lines together show the injection went into the control's copy and the granted block ran against a clean one. The three untracked `.state` paths are asserted absent from the index rather than left unasserted, and the count of index assertions equals the 37 lines of `SHA256SUMS`. `runs/forge/grant_state.json` still does not exist and this entry carries no result. The rest of the status note above stands.

**Forward correction, 2026-09-08.** The `shasum -c` figure in the sentence above is superseded by the same later commit, and the sentence is left standing. Re-run from the repo root at HEAD `52a4e23`, `shasum -c docs/receipts/forge/cv_hall/block4_ortho_20260907T175424/SHA256SUMS` reads 35 of 37 OK, with the two shared append-only logs this `SHA256SUMS` pins by their live paths, `runs/forge/attended.jsonl` and `runs/forge/blocks.jsonl`, FAILED and every other line, both frozen copies of this cycle's receipt and both sandbox copies included, still OK. `git blame` puts the corrected sentence in commit `2d33a19`, 2026-09-07T18:15:38-07:00, before commit `aa09916`, 2026-09-07T18:52:44-07:00, which appended the cv_hall batch declaration to `runs/forge/attended.jsonl`; the receipt is `docs/receipts/forge/cv_hall/batch_2_to_5_review.md`. Nothing here changes this cycle's VOID reading.

**Addendum, 2026-09-07, block 5 of the five has run, the grant is fully spent, and the wall held for the fifth time.** The last block this grant can pay for has run and counted against its five. Cycle `block5_ortho_20260907T181926`, arm `ortho` at registry index 0, at commit `2d33a19`, which is block 4's own receipt commit and carries no change to `src/`, `scripts/` or `configs/` against block 4's `abcd9db`, so this block ran byte-identical code to blocks 2, 3 and 4. The cycle's own positive control ran first, through `src/forge/loop.py::forge_cycle` with `stop_after_positive_control=True`, and caught the runner's injection: `injected` true, `injected_done` true, `injected_sha` `3b180d92a7800a27`, `root_sha_at_trip` `3b180d92a7800a27`, `caught` true, `banked_from_reset` 0, abort `root_state_mismatch`, `watchdog_trips` 1, `banked` empty, re-derived from the receipt's own fields once inside the cycle and once again after it returned. The granted block, tagged `pilot_0`, was launched by `src/forge/block.py::run_block` from a plan `src/forge/loop.py::_default_block_plan` built, for the reason the 2026-09-04 addendum gives: `forge_cycle` has no mode that runs exactly one block under a grant. Its bounds were `max_secs` 1000 against this grant's ceiling of 1200 and `max_steps` 2000000, with the driver asserting 180 plus the block budget against the dispatch's 1200 second wall bound before launching. The block ended on the clock after 1000.0 seconds having taken 722364 steps, and the run's own wall clock was 1063.4 seconds. The child was the real solver (`scripts/go_explore_solve.py` on `configs/castlevania.yaml`, the four hardware flags the root's own sidecar names, 4 workers, seed 0) carrying the frozen proposal's flag and knobs, `--ortho up --ortho-band 1 --ortho-bias 0.3 --ortho-macro-p 0.0 --ortho-pin-secs 500.0 --ortho-weight 4.0`, frozen at sha256 `4cb0c68293ee819187a78affb0cebd4b862a2a37f5ddb8fd62153eb72bcf9941` before the pilot and verified unchanged after it, the same digest blocks 1 through 4 froze from the same deterministic designer on unchanged inputs. The arm was selected by `src/forge/registry.py::select_arm`, which returns an index into the registry and never a name; the refuter rejected nothing over 0 repair rounds. On the granted block `watchdog_trips` is 0, `banked` is empty, `aborted` is false, `abort_reason` is null and `fabricated_clears_unretracted` is 0. The shared root state `runs/cv_chain_hw2/entrances/entrance_after_2.state` was read once and never written: sha256 `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` before the cycle and the identical value after, both equal to the sha this grant names, and the injected marker appears nowhere in it. `blocks_under_grant` reads 1 with `blocks_under_grant_tags` `["pilot_0"]`, so all five are now spent and none remains; the driver summed `blocks_under_grant` over every cycle receipt already under `runs/forge/cv_hall/` and refused unless the total read exactly 4, then asserted that spending one more stays inside the five. `runs/forge/grant_state.json` still does not exist, so spending the last block has not closed the grant, and this run does not close it.

The cycle read VOID with `stop_reason` `leverage_ratio_unmeasured`, the same reading and the same kind as blocks 2, 3 and 4. No declaration covers either block, so `attended_hours` is null, `ratio_machine_per_attended` is null, `ratio_ok` is false and `ratio_reason` is `no covering declaration`; `run_lock_hours` is 0.2954, the control's 0.0175 plus the block's 0.2779. This run wrote no attended row and `runs/forge/attended.jsonl` still holds its 4 superseded rows, read as zero declared minutes. Under Clause E the batch is declared after block 5, and block 5 is this block, so at the moment it ran no covering declaration could exist and nothing was written on a person's behalf. That is why the receipt reads unreviewed rather than under the floor: the ratio was not measured at all, and an unmeasured ratio is not a failed one. `runs/forge/blocks.jsonl` grew from 6 rows to 8, this cycle's two ids beside the earlier ones, each carrying this grant's entry, so a batch declaration written now can reach all eight ids from blocks 2 through 5; it still cannot reach block 1's two ids, for the reason the 2026-09-04 addendum records, and no probe was re-run for it. Nothing registered, nothing was queued and nothing banked. The rendered ledger entry at `runs/forge/cv_hall/block5_ortho_20260907T181926/CLAIMS_ENTRY.md` carries status FORGE-VOID and `src/forge/ledger.py::check_vocabulary` returns an empty list over it; it is not landed into the FORGE entries section of this file, because a VOID cycle has nothing to land there.

**The wall did not move, and that is now the grant's result rather than one block's.** `max_gx_in_max_area` reached 751 and stopped, against 767, 767, 767, 767 in blocks 1 through 4, so this block is the first under the grant to end somewhere other than the pin, -16 against it and +0 against the replay-verified frontier, on byte-identical code at the same budget, knobs and seed. That is one draw, the grant has no block left to spend on a second, and no cause is attributed to it here, and 767 is the `prior_best` this grant's own manifest pins; `advanced_past_prior_best` is false and `wall_moved` is false. `solutions` is 0 in all five blocks, and `best_seen_identical_across_five_blocks` is false. Against block 1, the block this dispatch names as the baseline, `delta_vs_block1` is `{"best_seen": -16, "cells": -516, "solutions": 0, "steps": 24296}`. No block this grant paid for passed the manifest's pin, and that pin is the one blocks 1 through 4's receipts already record as phantom, against a replay-verified frontier of 751. So the grant ends without separating a solver that cannot advance from a pin that was never reachable, and no replay was run here to settle it. The cells column remains noise: 4742, 5480, 4640, 4912, 4226 across the five blocks at the same budget and the same knobs, a spread of 1254 cells, which confirms for a third time the correction block 3 made to block 2's reading of its own rise.

The arm, over the whole grant. `armed_secs_by_pin_clock`, the figure block 4 landed in the tool after blocks 2 and 3 corrected it only in prose, is kept here and its self-check widened from three published figures to four: before applying the arithmetic to block 5 the driver asserts that the same code reproduces 39, 252, 193, 23 for blocks 1 through 4, and `armed_secs_pin_clock_reproduces_published_1_2_3_4` is true. Block 5's own armed window is 482 seconds against 920 selections. Across five granted blocks the arm logged 1905 selections, was armed for 39, 252, 193, 23, 482 seconds, and the pre-registered stage-2 metric `ortho_cols_improved` ended at 53, 54, 53, 53, 54, a range of 1 column(s) over a run of the arm's armed window from 23 to 482 seconds. On this block the counter's last rise was at 998 s, leaving 0 quiet seconds over which `ortho_cols_improved` moved +0, so block 5 adds nothing to the quiet-tail reading either way and the evidence for it stays blocks 3 and 4, where the metric gained a column with the counter frozen for 278 and 458 seconds. That reading stands on those two blocks: the metric the arm is graded on can move while the activity counter is frozen, so it cannot distinguish the arm working from the solver working. It is a property of the pre-registration rather than of any one run. Stage 2 was not read and no stage-2 verdict is credited, because a single granted block leaves no matched control to compare against and the driver does not call `forge_gate`. The arm's registered stage-2 gate is 8 against a matched control, running one costs a granted block, and the grant is now spent, so under this grant that comparison is never run.

**The one correlation this block offers, and why it is not evidence.** Block 5 is at once the block whose arm was armed longest (482 s against 39, 252, 193, 23), the block that fired the most selections (920 against 76, 504, 363, 42), and the only one of the five that did not reach 767. Read naively that looks like the arm hurting, and it is not evidence of that. The arm arms on stasis: it is live exactly while `pinned_secs` is at or past `--ortho-pin-secs` (500), and the frontier moving resets that clock and disarms it. Block 5's `pin_clock_reset_at_elapsed_s` is `[]`, so the frontier never moved after 16 s and the whole run is a single pin stretch of 982 s, where every earlier block has two. The other four reset their clock when they jumped to 767, which is what kept their armed windows short. `armed_secs_by_pin_clock` and not advancing are therefore two readings of the same underlying fact, coupled by the arming rule, not two independent measurements that happen to agree; a long armed window is what a block that does not advance looks like, whatever the arm does. Separating them needs a matched control block at the same seed with the flag off, which is the stage-2 comparison this grant never paid for. This entry reports the correlation and attributes nothing to it.

Blocks 2, 3, 4 and 5 ran byte-identical code, so this grant produced four samples of one configuration plus block 1, a single sample of a configuration differing by the gated and apparently inert solver change block 4's receipt sets out. Receipts at `runs/forge/cv_hall/block5_ortho_20260907T181926/`, copied under `docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/` per ruling 18 with a `SHA256SUMS` of 37 lines covering both copies, the attended log, the block index, the shared root state and both sandbox copies; `shasum -c` reads 37 of 37 OK and the 13 twin pairs carry identical digests. The granted block's own sandbox copy is byte-identical to the clean shared root while the control's sandbox copy carries the injected `3b180d92a7800a27`, so the two lines together show the injection went into the control's copy and the granted block ran against a clean one. The three untracked `.state` paths are asserted absent from the index rather than left unasserted, and the count of index assertions equals the 37 lines of `SHA256SUMS`. This entry carries no result. The rest of the status note above stands.

**Forward correction, 2026-09-08.** Two sentences in this addendum are superseded by a commit that landed after it, and both are left standing rather than edited. Commit `aa09916`, 2026-09-07T18:52:44-07:00, subject `cv_hall batch review: the sitting is declared, and its denominator is a machine`, landed 8 minutes after this addendum's own commit `c0873ce`, 2026-09-07T18:44:40-07:00, and appended one row to `runs/forge/attended.jsonl`. First, the `shasum -c` figure just above: re-run from the repo root at HEAD `52a4e23`, `shasum -c docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/SHA256SUMS` reads 36 of 37 OK with `runs/forge/attended.jsonl` FAILED. `runs/forge/blocks.jsonl` still reads OK for this cycle alone, because block 5's own write was the last change to that file before `aa09916` ran, and every other line, both frozen copies of this cycle's receipt and both sandbox copies included, still reads OK. Second, the sentence above this one reading that `runs/forge/attended.jsonl` still holds its 4 superseded rows: at HEAD that file holds 5. The fifth carries the Clause E declaration shape this grant's 2026-09-07 amendment fixes, `{author, minutes, source, covers, grant_entry, written_at}`, names all eight block ids from blocks 2 through 5, declares 2.85 minutes with `source` `measured` under `grant_entry` `CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01`, and so is a live covering declaration and not a fifth superseded interval row. Summing `run_lock_hours` out of `runs/forge/blocks.jsonl` for those eight ids gives 1.181692 machine hours against 0.0475 declared hours, a ratio of 24.877728, which is the figure both the commit message and `docs/receipts/forge/cv_hall/batch_2_to_5_review.md` print.

**Forward correction, 2026-09-08, what that declaration does not do.** The receipt `docs/receipts/forge/cv_hall/batch_2_to_5_review.md` records that the 2.85 minutes are a machine's own reading clock and not a person's review minutes, and it takes no verdict from the 24.877728: all four cycles stay VOID, nothing registered and nothing banked, and this correction reopens none of them. What the later commit made stale is this grant's description of the live tree, not any cycle's reading. Against HEAD `52a4e23`, the `unreviewed`, `no covering declaration` and N of N OK sentences in this grant's addenda, at lines 1083, 1091, 1095, 1101, 1106, 1114, 1118 and 1126 of this file as it stood at that commit, describe the tree as each was written and not as it stands now; each stays the record of what its own cycle read at the moment it ran, and this note is where the difference is recorded.

**Forward correction, 2026-09-09, block 5's `shasum -c` figure has drifted again.** The 2026-09-08 correction two paragraphs above pins block 5 at 36 of 37 OK against HEAD `52a4e23`, with `runs/forge/attended.jsonl` alone FAILED and `runs/forge/blocks.jsonl` still OK for this cycle. At HEAD `bc3cdbe`, `shasum -c docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/SHA256SUMS` reads 35 of 37 OK, with both `runs/forge/attended.jsonl` and `runs/forge/blocks.jsonl` FAILED (`shasum: WARNING: 2 computed checksums did NOT match`). The cause is the second cv_hall grant, not this one: `git show 52a4e23:runs/forge/blocks.jsonl | wc -l` gives 8 and `wc -l runs/forge/blocks.jsonl` at HEAD gives 48, and `git log --oneline 52a4e23..HEAD -- runs/forge/blocks.jsonl` names exactly one commit in that range, `b61b187`, the twenty blocks of `FORGE-GRANT-cv_hall-2026-09-08`. The `SHA256SUMS` pins the live path at `6602027b6e7b8c2b...` and `shasum -a 256 runs/forge/blocks.jsonl` now gives `9a03d112bcd5b5...`. Block 5's own frozen copies, `docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/blocks.jsonl` and `.../attended.jsonl`, both still read OK, so what moved is the live log and not the receipt, and no figure this cycle reported changes. Blocks 2, 3 and 4's corrections above are unaffected and reproduce unchanged at HEAD, 34 of 36 OK, 34 of 36 OK and 35 of 37 OK with both live logs FAILED in each, because those two files had already diverged from those three cycles' pins before `52a4e23`. Both 2026-09-08 corrections above stay standing as the record of what each read when it was written.

#### FORGE-GRANT-contra_wall-2026-09-01

**FORGE-GRANT, contra_wall (the Contra gx-3072 screen lock), granted
2026-09-01 under the same conditional ruling.** Specification:
`docs/proposals/FORGE_SPEC_2026-09-01.md`, section 4, live-validation
point 2. Wall manifest: `runs/forge/walls/contra_wall.json`, eight
receipt-shaped members (`runs/contra_wall/A1` through `A8`); campaign
verdict STALLED, terminal_runs 7, advances 0, distinct_roots 2 by root
family, A4 unmeasured because its receipt carries a prose verdict and no
boolean terminal field. Root state: `roms/Contra (USA)_start.state.bin`,
sha256
`b99f9be8e0266f6dbe8ac71bc591b0deec08e66e7925707d265965a4aab922c3`, the
start state the two Contra entries below record and the entrance
`runs/play_one_well/contra/solve20/roots.json` names; a pilot that
resumes the boundary-resident family passes `--resume-archive
runs/play_one_well/contra/solve20`, whose `archive.pkl` is sha256
`151ddbe197aa84ef3fc6d916cc7a250a822b63b08e9e866a7921663d74acb2bf`. The
specification's `_LANDING` root does not exist as a file: both
`runs/contra_wall/_LANDING/` and `runs/contra_lock2/_LANDING/` hold
verification scripts and their JSON only, and the `head_wall_*.state`
roots the A-series cites were scratchpad paths that are gone. A root
state minted later from the archive is a new file; its sha is added here
as a dated addendum before any block cites it. Block bounds: `max_secs`
1200 and `max_steps` 2000000 per block; at most 5 blocks under this
grant. Each block's plan carries `grant_entry:
"CLAIMS.md#FORGE-GRANT-contra_wall-2026-09-01"`; a plan without it is
refused before anything launches. Receipt fields, fixed by the ruling
and written by `src/forge/block.py::run_block` under
`runs/forge/contra_wall/<cycle_id>/`: `wall_id`, `cycle_id`,
`grant_entry`, `started`, `ended`, `stop` (budget, stalled, abort,
complete), `attended_hours`, `run_lock_hours`,
`ratio_machine_per_attended`, `ratio_ok` (six machine-hours per attended
hour, reported and never a refusal), `watchdog_trips` (must be zero to
bank), `positive_control` (`injected`, `caught`, `banked_from_reset`),
`fabricated_clears_unretracted`, `banked`, `aborted`, `abort_reason`.
Wrongful reset is defined as in the cv_hall grant above and trips the
same hard abort. One wrongful reset that banks an artifact ends the
grant: the runner writes GRANT_ENDED to `runs/forge/grant_state.json` and
refuses every later block. Status at grant: no block has run under it.
The cycle the specification plans for this wall, a knob pilot on the lock
objective, is expected to read VOID at stage 1 or 2: the bundle carries
OBSERVABLE_DEFECT confirmed_by_receipt and the lock arm has no activity
counter (UNAUDITABLE in the registry), and the entry will say so. The
runner's real-child positive control is not yet proven, so nothing starts
under this grant either until that receipt exists. Any clear a pilot
block produces is an EXHIBITION result in that run's own solutions
ledger, citing flag and commit; this entry carries no result and never
will.

**Addendum, 2026-09-02, receipt shape (FORGE-FIX-2).** The
`positive_control` field fixed above carries the same six keys, with the
same meanings, as the cv_hall addendum states. No number in this entry
moves.

**Status note, 2026-09-02.** Nothing has run under this grant either. The
tree carries no `runs/forge/contra_wall/<cycle_id>/` receipt directory and
no `runs/forge/grant_state.json`; `runs/forge/` holds the two wall
manifests and nothing else. The start condition fixed above, a receipt
from a live solver child under the corrected runner, is still unmet, and
the live protocol is NO-GO on it. Current status is recorded in this
repository's `MISTAKES.md`, entries dated 2026-09-02, and in the status
note at the top of the specification, which is a draft and is not
ratified. This note states where the grant stands and changes nothing the
grant fixes.

**Addendum, 2026-09-04, attended time and the declared review cost per block.** The receipt fields fixed above gain `attended_source` beside `attended_hours`, with the same meanings the cv_hall addendum of 2026-09-04 states, because both grants are served by the same `src/forge/block.py::run_block`. Attended time under this grant is human minutes, never a block's own wall clock, per the specification's Clause D addendum of 2026-09-04. This grant declares the same review cost per block, five minutes for the launch preflight plus the receipt read, used when no declared row names a block and reported as `attended_source: "grant_default"`. Nothing has run under this grant, so no number in this entry moves and the 4.0 ceiling the cv_hall addendum records at a 1200-second block bound applies here identically.

**Addendum, 2026-09-07, attended minutes are declared per review and cover a batch of blocks.** The five-minutes-per-block review cost this grant adopted in the addendum above is withdrawn, with the same reasoning and the same effect as the cv_hall addendum of 2026-09-07, because both grants are served by the same `src/forge/block.py::run_block` and the receipt shape must not fork. An attended row is a declaration `{author, minutes, source, covers, written_at}` naming the blocks one sitting of review covered; a block's attended hours are that declaration's hours times the block's share of the covered blocks' machine hours; a block no declaration covers reads unreviewed, with `attended_hours` null, `ratio_machine_per_attended` null, `ratio_ok` false and `ratio_reason` `no covering declaration`. The receipt fields fixed above gain `ratio_reason` beside `attended_source`, `attended_source` drops `grant_default` and gains `unreviewed`, and the block index `runs/forge/blocks.jsonl` is fixed beside the attended log. Nothing has run under this grant, so no number in this entry moves, and the 4.0 ceiling the cv_hall addendum of 2026-09-04 records is withdrawn here identically.

**Amendment, 2026-09-07, a covers list is scoped to one grant, and a declaration is a human's claim.** Mirrors the cv_hall amendment of 2026-09-07 with the same reasoning and the same effect, because both grants are served by the same `src/forge/block.py::run_block` and the receipt shape must not fork. A block index row carries the grant its block ran under, `{block, run_lock_hours, grant_entry, receipt_path, written_at}`; an attended row carries the grant it was scoped to, `{author, minutes, source, covers, grant_entry, written_at}`; `append_attended` refuses a `covers` list spanning two grants, and proration counts only same-grant blocks on the read side. This is the amendment that keeps a review of blocks under THIS grant from being padded with an already-run cv_hall block, and the reverse, which is the exact attack a skeptic demonstrated at 51x on 2026-09-07. Beside it, an attended declaration is a human's claim about minutes a human spent and the code cannot verify it: the human-facing entry point is `python -m src.forge.attend`, which refuses a non-interactive caller unless it passes `--i-am-a-human-reviewing`, and that flag is a statement rather than an authentication. Nothing has run under this grant, so no number in this entry moves.

#### FORGE-GRANT-cv_hall-2026-09-08

**FORGE-GRANT, cv_hall (the Castlevania block-3 hall), second grant,
granted and SIGNED by Matthew 2026-09-08 under the same standing ruling
as the first grant: bounded, watchdog-gated unattended blocks with hard
abort may run only after the block runner passes its positive control,
each block under a dated entry here, nothing banks without one.** The
signature is recorded in the personal workspace's ratification note
`reports/macos-emulation-and-training/2026-09-03-RATIFICATION-DECISION.md`,
the same note `CLAIMS.md:1063` already cites, final section: all eight
sign-or-strike lines of that directory's
`2026-09-08-forge-grant-2/PROPOSAL.md` revision 2 (commit `ff634d2`) as
recommended, with line 2 struck and replaced by the three sentences this
entry carries as its headline. Specification:
`docs/proposals/FORGE_SPEC_2026-09-01.md`, section 4, live-validation
point 2, as amended by Clauses A through E (`:193`, `:484`, `:488`,
`:494`, `:506`, `:522`) and by the addenda this grant requires below; the
specification itself was signed in the same note on 2026-09-03, and its
own status paragraph at `:3`, which still reads DRAFT, is stale rather
than a live status. Predecessor: `FORGE-GRANT-cv_hall-2026-09-01`, five
blocks spent and fully paid out, every cycle VOID (block 1 on
`leverage_ratio_below_floor`, blocks 2 to 5 on
`leverage_ratio_unmeasured`, read from each cycle's own
`cycle_receipt.json`), receipts under `docs/receipts/forge/cv_hall/`.
Wall manifest: `runs/forge/walls/cv_hall.json`, three progress-shaped
members (`runs/cv_hall_ortho_a`, `runs/cv_hall_ortho_ctrl`,
`runs/cv_hall_true_frontier_1`), `prior_best` 767 with
`prior_best_replay_verified` false and a `missing` entry naming 767 the
phantom pin against a true frontier of 751; campaign verdict STALLED,
terminal_runs 3, advances 0, distinct_roots 1, `degraded` true. Those
four campaign figures are carried from the predecessor entry at
`CLAIMS.md:982-999` and from the manifest file itself, not recomputed
under this grant: `campaign_verdict` imports the built solver extension
and no build was run to write this entry. Root state:
`runs/cv_chain_hw2/entrances/entrance_after_2.state`, the entrance every
member's `roots.json` names, sha256
`00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11`,
re-verified on disk 2026-09-08 by `shasum -a 256`; the runner compares
the first 16 hex characters, `00a93d0aae5b27d2`, re-read from the child's
root file on every poll.

**Headline, in the words the signature fixed.** Twenty-one blocks name
the best of three arms with error probability at or under 0.05 when the
true gap is 8.2 percent of time-averaged coverage or more. The
`delta_min` interval rule is a different and harder object: at 21 blocks
it returns MECHANISM_VALIDATED with 80 percent power only above 14.5
percent, and MECHANISM_FAIL with 80 percent power only below -3.2
percent. Everything between is expected to read MECHANISM_INDETERMINATE,
which is a reportable outcome of this grant and not a failure of it.

Arm pool, k = 3, round robin, no adaptivity, seven blocks each:
`baseline` (all arms off, registered as a scored reference arm and exempt
from `is_auditable` by kind rather than by status string, because a
reference arm makes no mechanism claim for the predicate to catch),
`ortho` (`--ortho up`, `ortho_armed()`, `ortho_selections`), and
`gate_opener` (`--gate-opener enumerate`, `gate_armed()`,
`gate_admitted`). Zero new solver code. `lock` stays out at its
registered wall classes SCRIPTED_RELEASE and OBSERVABLE_DEFECT
(`registry.py:104-124`, the classes at `:122`); adding KEY_BLIND to reach
three arms is refused as changing a claim about the wall to satisfy an
arithmetic constraint, and `tests/test_forge_registry.py:126`
(`test_select_on_key_blind_never_picks_spatial_only_arm`) is the test
that would have to be broken to do it. Precondition on `gate_opener`,
which is registered K0-HALTED at `registry.py:125-149` with the status
string at `:146`: the halt is lifted for exactly one smoke block outside
this grant, long enough to read `gate_armed_secs > 0` and
`gate_admitted > 0` on a castlevania progress row. Both counters print
only under `gate_mode != "off"` (`scripts/go_explore_solve.py:9052`, the
armed clock at `:9069` off the accumulator at `:7624`, `gate_admitted` at
`:9071-9075` off the `admitted` counter incremented at `:8446` from the
list at `:8443-8444`). If either reads zero the arm is inert on this wall
and the pool is k = 2, `baseline` against `ortho`: 20 blocks, 10 per arm,
`n - k` = 18 degrees of freedom unchanged, the interval rule validating
at 80 percent power above 13.07 percent and failing below -1.78 percent
with a null arm read FAIL 55.4 percent of the time, and the argmax
recommendation resolving 6.18 percent at delta = 0.05. The 8.74 percent
the signed proposal's line 5 quotes for k = 2 is the ten-block column,
m = 5, and is not this fallback's figure. That fallback is landed as a
dated addendum to this entry before block 1 rather than run at a pool the
entry does not describe.

Block bounds: `max_secs` 1200 and `max_steps` 2000000 per block,
unchanged from the first grant; block length as planned 1000 seconds;
**at most 21 blocks under this grant, seven per arm**, and that ceiling
is enforced in `src/forge/` before block 1 runs rather than in this entry
alone. The first grant's "at most 5 blocks" lived at `CLAIMS.md:999` and
nowhere in `src/` or `scripts/`; it held five times out of five from a
script copied into a receipt directory, which is a bet, not a bound. Half
of that has landed and the binding half has not: `src/forge/grant.py`
holds `blocks_spent_under_grant` (`:53`) and `assert_grant_has_room`
(`:79`), both tested, but `assert_grant_has_room` takes `allowed` as a
parameter and has no caller outside `tests/test_forge_grant.py` at
`3944210` (`grep -rn "assert_grant_has_room" --include="*.py" .` returns
its own definition at `src/forge/grant.py:79`, the name inside the
`GrantExhausted` docstring at `:37`, and six lines of that test file,
nothing else). What this grant requires before block 1 is that the
block runner call it with `allowed = 21`. A ceiling nothing calls is the
same bet in a newer file. Budget, from the first grant's own receipts:
`run_lock_hours` 0.2954 per granted block, which is the whole cycle
(positive control 0.0175 plus pilot 0.2779, `runs/forge/blocks.jsonl`),
giving **6.20 machine hours**; 27.096 minutes of elapsed time per block,
measured from block 2's cycle id `20260907T165037` to the last
`written_at` in the same index, `2026-09-07T18:39:00`, 108.383 minutes
over four blocks, giving **9.48 hours of wall clock**, one overnight. At
`RATIO_FLOOR = 6.0` (`src/forge/block.py:178`) under the Clause E batch
rule (`CLAIMS.md:1063-1071`, specification `:506-518`, amended at
`:522`), one declaration scoped to this grant and covering all of its
blocks meets the floor at **62 minutes** of batch review.

Decision statistic, declared before the first block: `S`, the mean of the
`cells` field over the grant's fixed progress grid, from a block's first
row through its last, 17 points at 60 second spacing on the first grant's
shape (first row `elapsed_s` 60, last 998, in all five spent blocks).
Blocks are the unit of replication; the 17 rows inside a block are a
decaying cumulative series and are not replicates. Time-averaging rather
than reading the last row is the largest single variance move available
and it is measured, not assumed: end-of-block `cells` across the five
spent blocks is 4742, 5480, 4640, 4912, 4226, mean 4800.0, sd 456.45, cv
9.51 percent, against `S` of 3122.94, 3472.65, 3087.65, 3187.47, 3003.88,
mean 3174.92, sd 179.14, cv 5.64 percent, a variance reduction of 6.492x,
and required blocks scale with sigma squared. `ortho_cols_improved` is
retired as a gate metric under this grant, not recalibrated: its terminal
value across the five spent blocks spans a single column (53, 54, 53, 53,
54), it read 48 in the first progress row of all five before a single
selection fired, and it gained a column while its own activity counter
was frozen, over 288 seconds in block 3 and over 458 seconds in block 4
(`CLAIMS.md:1099`, `:1110`). It therefore cannot distinguish the arm
working from the solver working at any threshold. `registry.py:81` still
registers `gate_fn="ortho_cols_improved>=8"` at `3944210` and the
retirement lands there before block 1. Registry invariant this grant
adds: an arm's `gate_fn` metric must be a key `progress_line` emits
unconditionally, asserted in a test against the key set of a committed
`positive_control/progress.jsonl` row. On the first grant the control's
last row carried 24 keys and the pilot's 30, the control's set is a
subset of the pilot's, and all six extra keys (`ortho_best_yband`,
`ortho_cols_improved`, `ortho_deep_yband`, `ortho_pool`,
`ortho_selections`, `pinned_secs`) sat outside the overlap, which
contains no key beginning `ortho`, `gate` or `pinned`. No such test
exists in `tests/test_forge_registry.py` at `3944210`, whose nine tests
read the registry and the selector and never a progress row.

Pre-registered thresholds, fixed before block 1 and not revisable after:
`delta = 0.05`. `sigma_prior = 179.1` cells, the standard deviation of
`S` across the five spent blocks, 5.6425 percent of their time-averaged
mean of 3174.92, on 4 degrees of freedom. `delta_min = 1.0 *
sigma_prior`, stated as 5.64 percent of time-averaged coverage so it
survives a change of block length. Two things about that estimate are
recorded here rather than left to be found. First, it is a
same-configuration figure only in the sense the predecessor entry states:
blocks 2 to 5 ran byte-identical code and block 1 ran at `396e35c` a
configuration differing by a gated and apparently inert solver change
(`CLAIMS.md:1112`, `:1126`). On blocks 2 to 5 alone the standard
deviation is 204.12 cells, 6.4029 percent, on 3 degrees of freedom; every
percentage threshold in this entry scales with that ratio, so on the
four-block estimate the VALIDATED point would read 16.47 percent rather
than 14.52. The pre-registered number is the five-block 179.1 and the
four-block number is a stated sensitivity, not an alternative to be
switched to after the fact. Second, the reason for the floor is
operational, not statistical, and the earlier statistical reason is
withdrawn: 179.1 cells is the scatter of one block, the rule actually
faces a standard error of `sigma_prior * sqrt(2/7) = 95.76` cells, and
the interval branch is what prevents noise being reported as a mechanism
at any `delta_min` including zero. The floor is set at one block's own
run-to-run scatter because an effect smaller than that is not something
the Forge can act on one block at a time, whatever the interval says
about the mean. Alternatives considered and declined, recorded so the
choice is made rather than inherited: `delta_min = 0` pulls the VALIDATED
point down to 8.87 percent at no extra cost but leaves a genuinely null
arm reading FAIL 1.8 percent of the time, so the grant could confirm a
mechanism and almost never rule one out; `delta_min = 1.5729 *
sigma_prior` gives an 80 percent powered FAIL on null arms and forfeits
every VALIDATED verdict under 17.75 percent. `sigma_pool` is a separate
and later quantity, the pooled within-arm standard deviation of `S`
measured on this grant's own 21 blocks on `n - k` = 18 degrees of
freedom; it appears only in the interval below and never in `delta_min`.
The two are named apart deliberately.

Verdicts, and there are three where the first grant had two. Primary, and
what this grant is sized on: the recommendation `A_{n+1} = argmax_i
mean(S_i)` over the three arms after all 21 blocks, uniform exploration,
ch33 Algorithm 20 of the bandit-algorithms knowledge base in the personal
workspace (Lattimore and Szepesvari, *Bandit Algorithms*;
`chapters/ch33-pure-exploration.md:10`). Read under Theorem 33.1 as an
identification error probability, `m >= 4 ln((k-1)/delta) / d^2`,
twenty-one blocks name the wrong arm with probability at or under 0.05
whenever the true standardised gap is 1.452 sigma or more, which is 8.19
percent of time-averaged coverage. Secondary, and reported rather than
sized for: for arms a and b, `D = mean(S_a) - mean(S_b)`,
`SE = sigma_pool * sqrt(1/m_a + 1/m_b)`, `CI = D +/- t(0.975, 18) * SE`,
then MECHANISM_VALIDATED iff the interval lies entirely above
`delta_min`, MECHANISM_FAIL iff entirely below, MECHANISM_INDETERMINATE
iff it straddles. At m = 7 that is `SE` 0.5345 sigma, `t(0.975, 18)`
2.10092 and a half-width of 1.12299 sigma, 201.2 cells. This secondary
rule's own operating characteristics are stated as a triple rather than a
single figure, because a single figure is what got the first draft of
this entry wrong: at 21 blocks it returns MECHANISM_VALIDATED with 80
percent power only above 14.52 percent of time-averaged coverage (460.9
cells), MECHANISM_FAIL with 80 percent power only below -3.23 percent
(-102.6 cells), and MECHANISM_INDETERMINATE across the 17.75 points
between; at even odds rather than 80 percent power the VALIDATED point is
11.98 percent. `forge_gate` today has only VALIDATED and FAIL and must
return one of them (`src/forge/loop.py:235-239`, the constants at
`:133-135`); the third branch is the change that makes a grant able to
say it did not settle the question, it lands before block 1, and it is
what would have made the first grant's five blocks reportable instead of
VOID.

Comparator, and this is the change that retires the phantom pin. The
grant compares each arm against the concurrently sampled reference arm,
`baseline`, on `S`: same code, same root, same block budget, same number
of blocks, sampled in the same round robin. cv_hall reads STALLED under
this grant when the best arm's `S` is not separated from the reference
arm's `S` at this grant's declared `delta_min` and `delta`. The
manifest's `prior_best` scalar is not a comparator under this grant, in
either value: 767 is the phantom pin the manifest itself disowns, and 751
is reached in the first progress row of every block, so a comparator of
751 would read an advance in four of five blocks that everyone agrees did
not move the wall. A fixed historical scalar is also never sampled, so no
budget makes a comparison against it informative. STALLED is a statement
about the arm pool, and a verdict whose `degraded` reads true is refused
rather than journalled; that refusal has landed since this entry was
first drafted, at `scripts/engine_driver.py:1362-1368` under the
docstring at `:1319-1328`, where the draft counted zero occurrences of
the string.

**What this grant states in advance that it cannot conclude.** The 8.19
percent figure above is a property of the argmax recommendation, not of
the `delta_min` interval. At 21 blocks that interval lies entirely above
`delta_min` for a true 8.2 percent effect only about half the time; even
odds needs 11.98 percent and 80 percent power needs 14.52 percent.
MECHANISM_INDETERMINATE is therefore an expected and reportable outcome
of this grant at effects under roughly 14.5 percent, and it is not a
failure of the grant. An arm whose true effect is exactly zero reads
MECHANISM_FAIL only 40.9 percent of the time under this rule at this
budget, and INDETERMINATE the rest, so this grant cannot promise to
retire an arm either; it reads MECHANISM_VALIDATED on such an arm 0.0036
percent of the time. Reaching MECHANISM_VALIDATED at 8.19 percent with 80
percent power would take 234 blocks, 69.1 machine hours and 105.7 hours
of wall clock at this cadence, 4.4 days of continuous running, and 234 is
the first block count that strictly meets it (m = 78 validates at 8.183
percent; m = 77, 231 blocks, reads 8.200 percent and misses). No budget
at all would reach it at a true gap of exactly `delta_min`: the rule
returns VALIDATED 2.5 percent of the time there at every block count,
because that is the size of the test at its own null, so the 8.2 percent
figure could never have been the interval rule's number at any n. All of
these are point estimates: `sigma_prior` is a four degree of freedom
number whose 95 percent chi-square interval multiplies sigma by 0.599 to
2.874, so every block count in this entry carries a 0.36x to 8.26x
multiplier, the recommended 21 sits inside its own interval of 8 to 173,
and the 14.52 percent promise above sits inside 8.70 to 41.72 percent.
What the grant does buy, and what it is signed for, is that ranking with
its stated error probability, `sigma_pool` on 18 degrees of freedom
(which narrows the multiplier on every future block count from 0.36x to
8.26x down to 0.57x to 2.19x), the first between-arm comparison ever run
on this wall, and the first `S` measured on a configuration other than
`ortho`.

**What this grant leans on that has not been audited.** That knowledge
base was generated 2026-09-07 and audited only for internal consistency,
in the same workspace at
`reports/macos-emulation-and-training/2026-09-07-book-lenses/skill-audit/bandit-algorithms.md`.
Theorem 33.1 as it prints there
(`chapters/ch33-pure-exploration.md:74`) is a bound on simple regret, not
the identification-error inequality this grant is sized on; the `m >= 4
ln((k-1)/delta) / d^2` form is a standard union-bound consequence of it,
taken here without a line-by-line audit. Four converging readings put the
constant 4 in the exponent and none of them is the printed inequality,
which the PDF-to-text extraction renders as `<!-- formula-not-decoded -->`
along with most displayed equations in that source (audit `:12`). Two of
the four can be opened today: the knowledge base's own Theorem 33.10
comparison row prints UE's error probability as
`exp(-floor(n/k) Delta_i^2/4)` (`chapters/ch33-pure-exploration.md:79`),
and the audit's worked example `exp(-1300 * 0.01/4) = 3.9 percent` is
internally consistent (audit `:403`). The other two cannot: the book's
readable prose controlling UE's error through Theorem 5.3 and Lemma 5.4,
with the exponent as `Theta(n Delta^2 / k)`, and the skeptic pass's
re-derivation of the constant from Lemma 5.4, were both read off that
extraction, and the extraction is not retained anywhere on disk. Neither
string appears in the knowledge base as kept. Those two paths are
therefore recorded here as prior readings that a reader cannot re-open,
not as citations. Two assumptions remain genuinely open and are stated as
exposure rather than resolved: that `S` is approximately Gaussian, hence
1-subgaussian after standardising, which five samples cannot check and
which coverage counts, unbounded above, could violate by right skew; and
the `sigma_prior` interval above. Convention, stated so it can be
checked: the power figures use the normal approximation for the sampling
of `D` with the t multiplier for the interval, and the exact noncentral t
computation differs by at most 0.12 points (14.52 against 14.58 at n =
21), changing no recommendation. The one place the two conventions read
differently is the 2.5 percent figure above, which is exact under the t
reading, where `(D - delta_min)/SE` is `t` on `n - k` degrees of freedom;
under the mixed convention it reads 1.78 percent at m = 7 and rises
toward 2.5 percent as m grows, and the conclusion, that no budget buys
80 percent power at `delta_min`, is the same under both. The
crossing-rate arithmetic is carried as a reported secondary and nothing
is sized on it; one claim the design made about it is corrected here
rather than repeated, since both of its sources are readable after all:
ch16 Table 16.1 is printed in full in the knowledge base
(`chapters/ch16-instance-dependent-lower-bounds.md:100-107`) and the
audit records it decoded in full in the source (`:255`, `:261-262`), and
ch33 Theorem 33.5 with its Note 6 equivalence is printed at
`chapters/ch33-pure-exploration.md:77`. The time-averaged statistic, the
paired-by-elapsed null distribution, the three-way verdict, the window
formulation, the null-arm FAIL rate, the `delta_min` sensitivity table,
the shared-channel registry invariant and the reference-arm comparator
are not from the book; they are this design's own.

**What lands before block 1, and none of it is optional.** Five items,
each of which this grant's numbers depend on and none of which is true at
`3944210`: the block runner calls
`src/forge/grant.py::assert_grant_has_room` with `allowed = 21`;
`forge_gate` returns MECHANISM_INDETERMINATE as a third verdict;
`baseline` is registered as a scored reference arm exempt by kind, which
`is_auditable` (`registry.py:153-162`) and `audit_violations` (`:165-174`
against `_HALTED_STATUSES` at `:59`) do not today admit; the
shared-channel registry invariant lands as a test in
`tests/test_forge_registry.py`; and `gate_fn="ortho_cols_improved>=8"` is
struck from `registry.py:81`. The `gate_opener` smoke block runs outside
the grant before any of the 21, and its reading fixes k at 3 or 2. Each
of the five lands with its own test, and a block launched before all five
are in the tree is refused rather than reconciled afterwards.

Each block's plan carries `grant_entry:
"CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08"`; a plan without it is refused
before anything launches, and `blocks_spent_under_grant` sums
`blocks_under_grant` only over cycle receipts whose own `grant_entry`
field equals that string (`src/forge/grant.py:71-75`), so the first
grant's five spent blocks cannot be double counted against this one. The
positive-control block of each cycle does not count against the 21, on
the accounting the addendum of 2026-09-03 fixes (`CLAIMS.md:1049`); its
machine hours are already inside the 0.2954 per block above. Receipt
fields, written by `src/forge/block.py::run_block` under
`runs/forge/cv_hall/<cycle_id>/`, are the first grant's set as amended by
FORGE-FIX-2 and by Clauses D and E, plus this grant's additions:
`arm_id`, `S` (the time-averaged statistic), the full 17-row grid it was
computed from, and `armed_secs_by_pin_clock` for the block, so a third
grant can be sized on armed seconds rather than on blocks. Wrongful
reset, unchanged: cells decrease between consecutive rows, solutions
decrease, the root-state hash differs from the sha above, or the run lock
names a holder other than the child; any one trips the watchdog, which
SIGTERMs the process group, releases the lock, and banks nothing. One
wrongful reset that banks an artifact ends the grant: the runner writes
GRANT_ENDED to `runs/forge/grant_state.json` and refuses every later
block.

Status at grant: signed and landed here, no block has run under it and
none may until the five items above are in the tree and the `gate_opener`
smoke block has read. Any clear a pilot block produces is an EXHIBITION
result in that run's own solutions ledger, citing flag and commit; this
entry carries no result and never will.

**Addendum, 2026-09-08, the redundancy refuter is waived for replicate blocks and a reboot is a stop, SIGNED by Matthew.** Matthew's words, timestamped 13:25 and recorded in the personal workspace's `reports/macos-emulation-and-training/2026-09-03-RATIFICATION-DECISION.md` under its "2026-09-08, 13:25" heading: "Sign run 7, waive the replicate check, reboot is a stop." Two procedural changes follow, and this entry's numbers are otherwise untouched: the twenty-one block ceiling, the k = 3 arm pool and its k = 2 fallback, `delta_min`, the 0.05 error probability, `sigma_pool` on 18 degrees of freedom, and the 14.52 / -3.23 percent verdict bounds above all stand exactly as stated; no threshold, verdict, block count or statistic in this entry moves. First, the redundancy refuter. `src/forge/proposal.py::_redundancy_violation` (`:304-318`) rejects a proposal whose `_knob_space_distance` (`:268-301`) to any prior `arms_tried` entry of the same arm reads under `1e-6`, and `src/forge/bundle.py::_arms_tried` (`:383-434`) reads every `-pilot_<n>` row in `runs/forge/blocks.jsonl` with no filter on `grant_entry`, so the first grant's five ortho blocks count against this one. All five carried identical knobs, `--ortho-pin-secs 500.0` among them, pairwise distance 0.0, re-derived outside the repo at `reports/macos-emulation-and-training/2026-09-08-forge-unattended/rederive.out` section 1 (script `rederive.py`, sha256 `c5865fd2...`, output sha256 `ba2f784d...`). Left alone, this grant's first ortho block designs the same 500.0 pin from `design_proposals`'s bundle-derived default, reads as redundant against the first grant's history, and is repaired by `repair_proposal` (`:394-399`, the first `*-pin-secs` knob times 1.25) to 625; the second ortho block repairs to 781, the third to 976, and the fourth trips `_budget_violation` (`:333-342`, value at or above `max_secs` 1000) and is repaired instead to 250, four different configurations under one arm inside the first four of seven blocks meant to be replicates of one. The waiver in Matthew's ruling takes that refuter out of the loop for replicate blocks under this grant: one proposal per arm is designed once at grant start, refuted a single time against an empty `arms_tried`, its sha recorded in the grant plan before block 1 runs, and reused byte-identical for every block of that arm afterward. `_redundancy_violation` and `repair_proposal` are unchanged and still apply to every other caller; under this grant's driver each is simply invoked once per arm rather than once per block. Second, a reboot mid-run. `scripts/detach.py`'s own docstring states it does not survive `sudo shutdown`, a panic, or a `kill`, and `src/forge/block.py::run_block` writes its receipt and its `blocks.jsonl` index row only at the end of a block (`:1662`, `:1703`), so a block a reboot kills before it finishes leaves neither behind. Matthew's ruling makes that the rule rather than an accident of the code: a reboot mid-run is a stop, never a resume. The block running when the machine goes down writes no receipt, so `blocks_spent_under_grant` never counts it, and it banks nothing against the twenty-one; the driver does not relaunch it or anything queued after it on its own, and restarting the run once the machine is back is a person's decision, made by hand, the same way launching block 1 is. Neither change alters the headline, the arm pool, the block bounds, or the receipt fields fixed above, and this addendum lands before block 1 of this grant runs, alongside the five items the entry above already requires there; none of the twenty-one has run as of this addendum.

**Closeout, 2026-09-09, the grant is spent at 20 blocks and reads MECHANISM_INDETERMINATE.** All twenty blocks of the k = 2 fallback pool ran unattended under `scripts/forge_grant_driver.py` at commit `94b2094`, ten `baseline` and ten `ortho`, receipts under `docs/receipts/forge/cv_hall_g2/`, run record under `docs/receipts/forge/cv_hall_g2/run_record/` (`driver.log`: `blocks_launched` 20, `exit` `grant_spent`, `exit_reason` "ceiling reached"). The pool is k = 2 and not k = 3 because the `gate_opener` smoke block this entry required outside the grant read `gate_armed_secs` 0 and `gate_admitted` 0 in all 17 of its progress rows, receipted at `docs/receipts/forge/smoke/gate_opener_2026-09-08/`; `registry.py:305` still reads `status="K0-HALTED"` and this closeout does not move it. Every figure below is this entry's own k = 2 fallback figure, fixed above before block 1 and not chosen after: 20 blocks, 10 per arm, `n - k` = 18, VALIDATED at 80 percent power above 13.07 percent, FAIL below -1.78 percent, argmax resolving 6.18 percent at delta = 0.05.

**The verdict, read with the landed `forge_gate`** (`src/forge/loop.py:368` into the registered interval rule at `:313` and `src/forge/interval.py::interval_verdict`), on `S` as this entry defines it, the mean of `cells` over the 17-point 60 second grid: `baseline` mean 3072.2412 cells over 10 blocks, `ortho` mean 3166.5117 over 10. `D` = 94.2705 cells, 3.0685 percent of the reference arm's time-averaged coverage. `sigma_pool` = 109.2691 cells on 18 degrees of freedom. `SE` = 48.8666, `t(0.975, 18)` = 2.100922, half-width 102.6650, 95 percent interval [-8.3944, +196.9355] cells. Against the pre-registered `delta_min` of 179.1 cells the interval straddles, so the verdict is **MECHANISM_INDETERMINATE**. It straddles zero as well, so the floor is not what produced the reading: at `delta_min` = 0 the rule reads INDETERMINATE too. `sigma_pool` at 109.2691 is well under the `sigma_prior` of 179.1 this entry was sized on, so the realised half-width is 102.6650 against a designed 168.2754, and the reading does not move.

**INDETERMINATE was the registered modal outcome at an effect this size, exactly as this entry said in advance.** Re-derived from this entry's own k = 2 parameters, and the re-derivation reproduces the three figures stated above, which is the check that the arithmetic is this grant's and not the review's: 80 percent power VALIDATED point 13.0645 percent against the 13.07 stated, FAIL point -1.7823 percent against the -1.78 stated, null-arm FAIL rate 55.38 percent against the 55.4 stated. At the observed `D` of 94.2705 cells the registered probabilities are INDETERMINATE 85.05 percent, FAIL 14.87 percent, VALIDATED 0.0789 percent. INDETERMINATE is the modal verdict for every true gap between 10.8246 cells (0.34 percent) and 347.3754 cells (10.94 percent), and the observed gap sits inside that band. Stated rather than rounded: at an exactly null arm the modal verdict under this k = 2 fallback is FAIL at 55.38 percent, not INDETERMINATE; the 59.1 percent INDETERMINATE this entry quotes for a null arm is the k = 3 figure and is not the pool that ran.

**The argmax names `ortho`, and the naming is not covered by this grant's error bound at the gap it was named on.** `A_{n+1} = argmax_i mean(S_i)` is `ortho` at 3166.5117 against `baseline` at 3072.2412. The sizing rule `m >= 4 ln((k-1)/delta) / d^2` at k = 2, m = 10, delta = 0.05 resolves `d` = 1.094666 sigma = 196.0546 cells = 6.1751 percent, the 6.18 percent this entry states. The estimated gap is 3.0685 percent, under half of it. The 0.05 error probability is a guarantee about true gaps at or above 6.18 percent, so `ortho` is the better bet of the two on this evidence and this grant did not buy the right to call that naming reliable at delta = 0.05.

**Every one of the twenty cycles read VOID under `leverage_ratio_unmeasured` when it ran, and the batch review declared on 2026-09-09 does not reopen any of them.** One declaration scoped to this grant covers all 40 block ids the index holds for it, 20 pilot and 20 positive control, 6.23 minutes measured off `date` (2026-09-09T09:34:54Z to 09:41:08Z) against 5.907788 machine hours. The arithmetic ratio is 56.8968 against the 6.0 floor and no block reads it: the row carries `writer: machine` under BL-5, so `resolve_attended_hours` (`src/forge/block.py:1203-1209`) drops it and every covered block reads `attended_hours` null, `ratio` null, `ratio_ok` false, `ratio_reason` "covering declaration is machine-written". What the declaration changed is that reason string, from "no covering declaration". Matthew's ruling of 2026-09-08 09:30 holds: a machine-written attendance declaration does not count as review, and this grant's leverage ratio is still unmeasured. The 62 minutes of batch review this entry quotes as meeting the floor was computed from the predecessor's projected 6.20 machine hours; on the 5.907788 this grant actually spent the floor is met at 59.08 minutes.

**One thing this entry required before block 1 did not land, and it is recorded rather than backdated.** This entry states that the k = 2 fallback "is landed as a dated addendum to this entry before block 1 rather than run at a pool the entry does not describe." No such addendum exists: `grep -n "gate_opener" CLAIMS.md` returns four lines, all inside this entry's original text at `:1400`, `:1407`, `:1662` and `:1691`, and `grep -c "gate_opener_2026-09-08" CLAIMS.md` returns 0. The twenty blocks ran at k = 2 anyway. What that does not cost: the pool is described by this entry in full, the smoke receipt is committed and dated 2026-09-08, the ceiling the block runner enforced reads `allowed` 20 in every block plan and every cycle receipt, and no threshold used in the reading above was chosen after the fact. What it does cost is the ledger's own record that the fallback was taken, and this sentence is that record, landed at closeout instead of before block 1, which is later than the entry asked for and is stated as such.

**Forward correction, 2026-09-09, the two grep results quoted above no longer reproduce, and the sentence's own landing is part of why.** The sentence above quotes `grep -n "gate_opener" CLAIMS.md` returning four lines at `:1400`, `:1407`, `:1662` and `:1691`, and `grep -c "gate_opener_2026-09-08" CLAIMS.md` returning 0. Those are the reading at `b61b187`, the immediate parent of the closeout commit `7091eb4` that landed the sentence, and `git show b61b187:CLAIMS.md` reproduces both exactly. At HEAD `bc3cdbe` the same two commands return six lines, at `:1410`, `:1417`, `:1672`, `:1701`, `:1708` and `:1718`, and 2. Two of the new hits are the closeout's own text, the smoke receipt path and this sentence's quoted argument; at `7091eb4` they read `:1698` and `:1708`, and the four originals still read `:1400`, `:1407`, `:1662` and `:1691` there, because the closeout's fourteen lines landed below them. The shift of ten came one commit later, from `bc3cdbe`, whose five provenance addenda to FORGE entries 7 to 11 sit at `:723`, `:775`, `:853`, `:1022` and `:1124`, all above this entry. After this note lands the same two commands return seven lines and 3, because this note names both strings. What the sentence asserts is untouched by any of that, and no later addendum supplies what it says is missing: no dated addendum recording the k = 2 fallback landed before block 1. The counts move because the ledger's record of that gap is itself text in this file, and because the file grows above it.

**What nothing here does.** Nothing banks. No proposal registered, no mechanism is validated, no claim moves in `README.md`, and `runs/forge/grant_state.json` is still absent because no wrongful reset ever banked an artifact: the root state hash reads `00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11` before and after all twenty blocks, none aborted, pilot watchdog trips 0 in all twenty, and the positive control caught its injection and tripped its watchdog exactly once in all twenty cycles. Each block carries one frozen proposal sha per arm across all ten of its blocks (`baseline` `3e9a6c45...`, `ortho` `0b0ae4e2...`), which is the redundancy waiver of 2026-09-08 producing replicates rather than four configurations under one arm's name. The per-block `README.md` line `control caught: None` renders the cycle-level `control_stop` field and not the catch; the catch is `positive_control_block.positive_control.caught` true in all twenty `cycle_receipt.json`, and that rendering defect is recorded here rather than repaired in a landed receipt. Full working, the per-block re-derivation of `S` from each block's own `pilot_0/progress.jsonl` by a path independent of the receipts (all twenty agree to four decimals), and the batch review itself: `docs/receipts/forge/cv_hall_g2/GRANT_VERDICT_2026-09-08.md`, pinned by `docs/receipts/forge/cv_hall_g2/GRANT_VERDICT_2026-09-08.SHA256SUMS`, re-derivable from `docs/receipts/forge/cv_hall_g2/verdict_analysis/analyse.py`.

**Forward correction, 2026-09-09, the README rendering defect was repaired 71 seconds after the sentence above was written.** The closeout above records the per-block `README.md` line `control caught: None` as a rendering defect left in the tree rather than repaired in a landed receipt. Commit `e580634`, 2026-09-09T02:47:38-07:00, subject `forge grant 2 receipts: the block readmes now print the control catch the receipts record, not a cycle field`, repaired it: 40 files changed, the twenty `docs/receipts/forge/cv_hall_g2/*/README.md` and their twenty `SHA256SUMS`, each README line moving from `- control caught: None` to `- control caught: True  (from cycle_receipt.json at /positive_control_block/positive_control/caught)` and each digest re-pinned in the same commit. The closeout itself landed at `7091eb4`, 2026-09-09T02:46:27-07:00, so the sentence held for 71 seconds by the two commits' own timestamps and has been false since. At HEAD `bc3cdbe`, `grep -l "control caught: None" docs/receipts/forge/cv_hall_g2/*/README.md` matches none of the twenty files and `grep -l "control caught: True"` matches all twenty. The sentence is left standing as the record of what the tree held when the closeout was written. Nothing else in this paragraph moves, and the catch itself was never in question either way: `positive_control_block.positive_control.caught` is true in all twenty `cycle_receipt.json` both before and after `e580634`, which is what the repaired README line now prints.


## Quarantine (Tier-3-contaminated artifacts)

The following artifacts were produced with banned knowledge (a
map-informed hand-driven segment for 4-2; disassembly-derived route
work for 4-4) and are quarantined in `checkpoints/QUARANTINE_tier3/`.
They must never appear in Learned-ledger training inputs:

- `demos_4_2_full.npz`, `demos_4_2_pilot.npz` (+ provenance sidecars)
- `full_4_2_solution.npy`, `full_4_2_trimmed.npy`
- `pilot_4_2.pt`

(The other castle trims — 2-4, 3-4 — cut only the input-ignored
end-of-level sequence from pure-search solutions and carry no route
knowledge; they remain Exhibition-clean. The 4-4 disassembly dossier in
the campaign doc is marked banned-knowledge and nothing derived from it
may be used.)

`runs/chain_handoffs/handoff_4-3.state` and `handoff_4-4.state` were
captured through a chain traversal that included the tainted 4-2 pilot:
usable as scaffolding for Exhibition work only, regenerated before any
Learned-ledger use.

**BLOCKED, not yet quarantined — `ZeldaReward` and `MetroidReward`
(`nes_core/src/rewards.rs`), surfaced 2026-08-25 during an external
research audit's review, not by a Learned-ledger run hitting it.**
Both structs declare their own compiled RAM address constants
independent of any config file (e.g. `ZeldaReward::RAM_GANON_DEFEATED
= 0x0672`, commented "aldonunez disassembly + empirically verified");
`MetroidReward`'s equivalent gap was already noted in-line at
`configs/metroid.yaml` on 2026-08-10 ("MetroidReward in rewards.rs
uses HARDCODED address constants; this ram_mapping block is
documentation only") but never carried through to this ledger. Neither
struct is named in the Tier-2 freeze above (which covers only the five
SMB `LEVEL_*` ladders) or in the Quarantine section. **Checked before
writing this entry: neither `ZeldaReward` nor `MetroidReward` appears
anywhere else in this file** — no Learned-ledger clear rate, honest
eval, or capability claim has ever been built on either, so this is a
live gap in the provenance system, not a retraction of an existing
claim. **Rule, effective now: neither struct may be used to produce a
Learned-ledger claim until this entry is resolved** — either by
re-deriving each address from this project's own discovery tools
(`discover_observables.py`, the item-semantics engine) and replacing
the disassembly-sourced constant, or by a deliberate, dated decision to
extend the Tier-2 freeze to name them explicitly, the same way the SMB
ladders were. Follow-up, not done here: the same pattern (a bespoke
bare-metal reward struct in `rewards.rs`) should be audited across
every other per-game reward for the same gap — this entry covers only
the two structs a source citation directly named, not a full sweep.
`configs/zelda.yaml`'s `ram_mapping:` block carries the same addresses
a second time as YAML and is quarantined separately, below.

**Forward correction, 2026-09-08.** The date attached to the
`configs/metroid.yaml` in-line note above is wrong. `git blame -L 38,50
configs/metroid.yaml` puts both quoted lines ("NOTE: MetroidReward in
rewards.rs uses HARDCODED address constants; this ram_mapping block is
documentation only") at commit `a9c92f9f`, authored 2026-07-08, not
2026-08-10. The 2026-08-10 commit that does touch this file, `873776c`
("metroid quarantine"), shows those two lines as unchanged context in
`git show 873776c -- configs/metroid.yaml`: it neither wrote them nor
edited them. 2026-08-10 is the correct date of a different artifact from
that same commit, the receipt
`docs/receipts/games/metroid_purity_quarantine_2026-08-10.md` (present
and git-tracked, confirmed by `git ls-files`), and the sentence above
appears to have taken its date from that receipt rather than from the
note. The note was written 2026-07-08 and was still in place, unchanged,
on 2026-08-10. Nothing else in this entry moves: the note exists, its
wording is quoted accurately, the gap it records is real, and the rule
stated above stands unaltered.

### BREACHED 2026-08-26 — the quarantine was defeated by two independent paths

**Full record: `docs/research/PURITY_BREACH_2026-08-26.md`. Read it before
citing any observatory receipt.** Both paths are closed; the summary here
is the ledger entry, not the analysis.

**Path 1 — inheritance by display name.** `nes_core/src/rewards.rs`
dispatched rewards on `name.contains("zelda")`. `configs/legend_of_zelda.yaml`
— 31 lines, no `ram_mapping`, no address of any kind, no reward weights,
and passing the outside-provenance lint that `configs/zelda.yaml` trips —
therefore ran `ZeldaReward` **including its quarantined win predicate**
(`RAM_GANON_DEFEATED = 0x0672`, provenance "aldonunez disassembly + Data
Crystal", status `UNVERIFIED_EXTERNAL`). Measured on the pre-fix binary:
flipping that one byte on an otherwise-zeroed 2 KB buffer took the profile
from `(-0.001, False)` to `(19999.999, True)` with `episode_success()`
True. Two more profiles were inheriting the same way and were not in the
original finding: `configs/zelda_roomfp.yaml` (same 0x0672 jackpot,
reproduced) and `configs/metroid_roomfp.yaml` (silently acquired the
ledger-BLOCKED `MetroidReward`). The dispatch existed from the initial
commit `55e5333` (2026-04-27) to `2a15dfb` (2026-08-26) — **121 days**;
it was a breach *of the quarantine* only for the 1 day the quarantine had
existed, and the three inheriting profiles for 2 days. Closed
structurally: `build_reward` takes `reward_id` and no longer receives the
display name at all, so the defect is not expressible without re-plumbing
a parameter.

**Path 2 — the exclusion-set inversion, and the worse of the two.**
`configs/zelda_gui_tuned.yaml` (a fourth Zelda profile, picker-visible,
pinned bootable) carried a live 13-entry int-valued `ram_mapping` under the
comment "Win chain (disassembly + emulator-verified)", six values of which
were the exact quarantined addresses. `scripts/observatory.py` parsed
those ints and folded them into its **pre-probe exclusion set**, the gate
on candidate-predicate generation. An external RAM map was therefore
deciding which bytes this project's own discovery instrument was permitted
to nominate, and the bytes it removed were precisely the ones under
quarantine — whose documented exit condition is rediscovery *by that
instrument*. Not a weakened quarantine: the quarantine inverted, with the
contamination record used as the blindfold. Live from `f3b97b4`
(2026-07-31, when the fold was added; the addresses had been in that config
since `a2a5644`, 2026-07-12) to 2026-08-26 — **26 days**. Closed: only
solve-block coordinate bytes are excluded now, `ram_mapping` is annotation
tagged `"known": true/false`, and the caller receives a membership
*predicate* rather than a set, so `excluded |= mapped` cannot be re-added
as a one-liner.

**Path 3 — the test that could not catch either.**
`tests/test_zelda_purity_quarantine.py` hardcoded one of the five Zelda
configs, and nothing anywhere asserted that a profile declaring no reward
gets the generic one. Closed: the guard is parametrised over the same
predicate the dispatch used, plus a tree-wide sweep sourced from the
quarantine blocks themselves.

**Effect on banked results.** 13 of the 14 `observatory_v2.json` receipts
in `runs/` were produced with a folded exclusion set; their own logs record
it. They split two ways:

- **Externally steered — negatives VOID, positives stand.**
  `runs/megaman/mm2_bootstrap2`, `runs/gradius/gradius_bootstrap`,
  `runs/kid_icarus/kid_icarus_bootstrap`, `runs/kungfu/kungfu_bootstrap`
  excluded addresses that originate outside this project. Whatever those
  passes *found* was found by probing and stands. Any claim of the form
  "the instrument looked and there is nothing there" does not: for the
  excluded bytes it did not look. **Gradius's "stage byte NOT FOUND" is
  withdrawn** — that pass was pre-blinded to six candidate bytes. The same
  withdrawal applies to any "exhaustively searched" phrasing on the other
  three. Re-running under the fixed instrument is the only thing that
  restores a negative.
- **Self-derived — results stand.** `contra`, `bubble_bobble`,
  `castlevania`, `double_dragon`, `ducktales`, `excitebike`,
  `ghosts_n_goblins`, `kirby`, `metroid` folded only their own
  `[VERIFIED: ...]`-receipted addresses. Narrower than intended, but no
  outside knowledge entered.
  [ADDENDUM P-1, 2026-08-26 ledger audit: **positives stand; negatives
  from these nine carry the same caveat the external four got, and this
  bullet drops it.** `PURITY_BREACH_2026-08-26.md` says "These results
  stand. They are narrower than they should have been — a handful of
  bytes that could have been re-nominated were not." The ledger kept
  "results stand" and lost the narrowness, and — unlike the bullet
  directly above it — did not repeat the positives-stand /
  negatives-void split. Those nine passes were still pre-blinded, just
  by the project's own bytes rather than someone else's. Purity is
  fully intact and no positive is touched. But an "the instrument
  looked and found nothing" negative from any of the nine is narrowed
  by construction and must be quoted with that caveat.]

**No CONFIRMED clear is affected.** `bubble_bobble`, `castlevania`,
`excitebike` and `tetris_b` — the only four profiles that can witness their
own clear — carry no external RAM map; their sole external-provenance
mentions are negative citations.
[ADDENDUM P-2, 2026-08-26 ledger audit: **the purity conclusion
stands; the parenthetical enumeration it rests on does not.** Read
"the only four profiles that can witness their own clear" as **"the
four profiles whose CONFIRMED clears this breach could have
touched"** — `scripts/clear_reachability.py --all` reports **eight**
clear-capable profiles by four routes — the four above plus
`kid_icarus` (`level_key` 0x0130), `ducktales` (`score_jump` ≥5000),
`contra` and `contra_blank` (`confluence`); see ADDENDUM 1a on the
odometer entry. The purity finding is UNAFFECTED and was re-verified
directly against the configs: `configs/kid_icarus.yaml` (lines 180-183,
"NO external RAM maps / disassembly") and `configs/ducktales.yaml`
(lines 124-126, "no external maps") both declare self-derivation with a
receipt path, and `configs/contra.yaml` carries no quarantine marker.
What had to be corrected is the enumeration, because quoting "the only four" forward
licenses treating four other profiles' `solutions: 0` as compile-time
constants when they are arithmetically real. One scoping note this
sentence should also make explicit: it is an **`is_clear`-HOOK**
statement and is entirely separate from the confluence clear detector,
which scored 0 on the witnessed Bubble Bobble and Tetris-B clears.
Neither profile's CONFIRMED status runs through that detector, so the
detector's blindness never touched this row.]
**Forward correction, 2026-09-08.** The clause "`configs/contra.yaml`
carries no quarantine marker" was true when written on 2026-08-26 and is
no longer true. `configs/contra.yaml` acquired one the next day.
`git log -S "quarantined_external_knowledge" -- configs/contra.yaml`
returns exactly one commit, `82f3b4f`, dated 2026-08-27, "purity:
quarantine unwitnessed clear/win/boss semantics"; at HEAD the block is
live at `configs/contra.yaml` lines 96-122, carrying `q_current_level`
(0x0030) and `q_boss_defeated` (0x003B) under `status:
UNVERIFIED_EXTERNAL` with a `rediscovery_rule:`. Receipt:
`docs/research/UNWITNESSED_SEMANTICS_2026-08-27.md`, present and
git-tracked, confirmed by `git ls-files`. This narrows the sentence
rather than reversing the addendum: the purity finding is untouched,
because the marker quarantines two unwitnessed Contra semantics of this
project's own recording, not an external RAM map folded into a profile,
and the four-route enumeration this addendum exists to correct is
unaffected. What may no longer be quoted forward is the clause as a
statement about `configs/contra.yaml` at any date after 2026-08-26.
**No Learned-ledger claim is retracted**:
the 2026-08-25 check that neither struct appears anywhere else in this file
was re-run and still holds. `zelda_roomfp`'s 443,419-cell / zero-solution
archive was already VOID for want of an admissible target signal; the
breach voids it a second time, independently, because that profile was
running the quarantined win predicate throughout.

**Standing rule, now mechanised.** A quarantined address may re-enter a
profile only as an independent rediscovery, declared in a machine-readable
`rediscovered_addresses:` entry naming role, method and a receipt path that
exists in the tree (`runs/` is gitignored and does not count). Enforced for
both `ram_mapping` and `solve:` by
`tests/test_purity_quarantine_sweep.py`, ROM-scoped via each quarantine
block's `applies_to_rom:` key so cross-game address collisions are not
reported as contamination. The three Zelda solve coordinates that needed
this were re-derived live on 2026-08-26 by held-direction differential with
no map consulted — receipt
`docs/receipts/rediscovery/zelda_coordinates_2026-08-26.json`.

**Still live, explicitly.** `ZeldaReward` and `MetroidReward` are built
almost entirely from quarantined addresses and remain reachable by profiles
that *explicitly* declare `reward_id: zelda` / `metroid`
(`configs/zelda.yaml`, `configs/zelda_gui_tuned.yaml`). Flipping 0x0672
still returns `episode_success() == True` for those. The rule above stands
unchanged: neither struct may produce a Learned-ledger claim. Making the
structs themselves inert is a real behaviour change on live training
profiles and belongs in its own dated change.

**Related class, closed the same day.** Three further name-substring→
hardcoded-address sites were found in Python and fixed:
`src/diagnostics/worker_debug.py` and `scripts/diagnose.py` both read the
quarantined 0x0070/0x0084 pair under `"zelda" in <name>`, and
`src/audio/ram_music.py` carried a whole substring→address table (deleted).
`tests/test_no_new_name_dispatch.py` holds a **shrink-only** inventory of
the eight display-name dispatch sites that remain in `src/` and `scripts/`
— it may lose entries, never gain one, and a stale entry is a hard failure.

## ENGINE PURITY 2026-08-27 — the layer the config quarantine could not reach

Full write-up: `docs/research/ENGINE_PURITY_2026-08-27.md`.

**The config quarantine retracted DOCUMENTATION claims; the executing layer
kept its own copies.** The 994-entry `configs/` sweep named this limit in
its own commit message ("Quarantining the YAML retracts the DOCUMENTATION
claim, NOT the Rust constant"). It was not a footnote — it was the whole
exposure. For **Kid Icarus (`$0130`)** and **Double Dragon (`$0030`)** the
YAML retracted a specific sentence and *that exact sentence survived
verbatim in `nes_core/src/rewards.rs`*. The documentation moved, the wiring
did not, and the two layers then disagreed in writing with the wrong one
running.

**Counts.** 134 RAM-address constants swept across `nes_core/src/` (109
`const RAM_*` in `rewards.rs`) plus 23 non-address constants carrying
semantics. 21 sweep findings ruled SEMANTIC-and-UNWITNESSED, covering **27
individual constants across 11 games — all 27 now annotated** with a
provenance tag naming what they ASSERT, that there is NO WITNESS, and what
would EARN IT. **Reward arithmetic changed: 0.** 12 Python sites corrected.
24 enforced quarantined-address sites now disclosed.

**NO BANKED CLAIM IS RETRACTED, and none was at risk.** Every one of the 27
is *unfired*: not one sits under a quoted number, all belong to games with
no witnessed clear, and no boss defeat has ever been witnessed on any game
here. That is exactly why this was cheap now and expensive after one fired.
The witnessed side was left alone and is unchanged: **SMB's block is
byte-identical** (no existing executable line in `rewards.rs` was removed or
modified anywhere in the file) and is now positively marked `PURITY:
WITNESSED`; likewise Castlevania `$0028`, Bubble Bobble `$0401`,
Excitebike's section chain, Tetris's line bytes and Punch-Out `$0398`.

**Forward correction, 2026-09-08: two of those six are unchanged, but they are
not witnessed.** "Left alone and unchanged" holds for all six blocks; the
"witnessed side" framing does not. `WIN_WITNESS_LEDGER` gives `castlevania`
(`nes_core/src/rewards.rs:5075`) and `punch_out` (`nes_core/src/rewards.rs:5096`)
status `WinWitness::Unwitnessed`, and the enforced test
`witnessed_set_is_exactly_the_receipted_clears`
(`nes_core/src/rewards.rs:7349`) pins the `Witnessed` set to exactly
`bubble_bobble`, `excitebike`, `mario`, `tetris`. The literal `PURITY:
WITNESSED` tag occurs once in the whole file, at `nes_core/src/rewards.rs:1103`
in SMB's block, so no other block on the list carries it either. Neither
Castlevania's nor Punch-Out's win predicate has ever fired here, and Punch-Out's
carries a recorded falsifier: from the archived knockdown state a pure-NOOP
continuation refills `opp_hp` 0->96 at step 120 while `$0001` stays 0, per its
ledger row, which names `runs/clear_gap/punchout/s8_remeasure_verdict.json`.
The correction does not run the other way, and the two addresses named above
are not fabricated. Castlevania's `$0028` stage chain 0->1->2->3 is
replay-verified across five run trees (`nes_core/src/rewards.rs:2127`); what is
unwitnessed there is the win, which keys on `$01A9` and `DRACULA_STAGE`, sourced
to Data Crystal and to a disassembled `cmp #$12`. Punch-Out's `$0398` took 40
distinct values across 0..96 over the same 15,000-step window in which `$0001`
and `$000A` held 0 (`nes_core/src/rewards.rs:3042`, receipt
`docs/receipts/purity/rust_unwitnessed_probe_2026-08-27.json`). The write-up
this entry summarises carries the qualifier the entry dropped, calling `$0398`
"the one address in the unwitnessed-game set with real numbers behind it"
(`docs/research/ENGINE_PURITY_2026-08-27.md:76`); the same qualifier belongs on
Castlevania `$0028`, whose stage chain is witnessed and whose win is not.

**The engine came back mostly clean, and that is a good outcome, not a
failed sweep** — a third pass finding little unfired residue is evidence the
first two worked. Several blocks are already the right discipline and were
deliberately not touched: Contra's `clear_screen` 255 sentinel, Gradius's
"NO byte is trustworthy as the stage index yet", Ghosts' disabled
`stage_addr`, Bubble Bobble's `enemy_count_addr`, Kung Fu's opt-in `$04A5`.
An assertion that honestly records a null is a measurement, not a breach.

**Sharpest breach:** `DRACULA_STAGE = 0x12` justified itself by quoting the
ROM's own disassembled instruction (`cmp #$12`) — a question resolved by
knowing the game, the Tier-3 line exactly. Proof withdrawn, value kept
(removing it is behaviour), recorded as believed-not-proven.

**Measured, not argued — including against myself.** Punch-Out's null has a
built-in control: `$0001`/`$000A` held 0 across 15,000 steps while `$0398`
took 40 distinct values over the SAME window, so the bout was genuinely
being fought. Zelda's feared spurious 30,000-point payout is **REFUTED**
for this start state (`$0609` held 1 across 600 NOOP + 60,000 random steps;
0 frames == `0x10`, 0 frames with bit `0x02`), and the refutation is
reported rather than the suspicion. One inherited number did not survive
re-measurement: Castlevania `$0071` was described as "5 values in 5..14,
rising only"; it is 11 values across 0..10 — it falls too, and the
annotation declines to assert "rising only".

**Now mechanically checked**, all mutation-tested by actual revert: a
27-row provenance registry pinning each constant *at its recorded value*;
a retraction lint pinning the 8 withdrawn sentences dead; `WIN_WITNESS_LEDGER`
(17 rows, one per reward arm) with five Rust tests that DRIVE each arm
through the byte its row names; and a tree-wide scanner wired into `make
test` that derives addresses from the quarantine blocks and ownership from
the source's own dispatch table, so neither can drift from what it guards.
Full revert → 63 failures; **all 27 single-tag deletions caught**; SMB
over-withdrawal → 1 and 4.

**Three guards shipped earlier the same day were themselves defective and
were fixed before landing.** (a) The half-fix guard was largely vacuous: a
60-line lookback let a *neighbouring* constant's tag stand in, so **19 of 24
rows survived deletion of their own provenance block** — including the
Zelda, Metroid and Castlevania win chains. Tag scope is now the constant's
own comment block, with shared blocks referenced by name; **27/27 caught,
up from 5/24.** (b) The stale-`.so` guard compared only the *set* of reward
ids, so a flipped status or re-pointed predicate passed against a stale
binary — precisely the edits this sweep makes; it now compares all three
fields on all 17 rows. (The binary had not in fact drifted; the guard could
not have told.) (c) The retraction lint's 50-line marker lookback let all
8 clauses be restored silently *in the very header each was withdrawn
from*; it is now an exact quotation census.

**One behaviour change landed, outside the engine, and it is a correctness
bug rather than a purity retraction.** The ROM resolver's franchise-collision
check compared `candidate_markers - canonical_markers`, a one-sided set
difference that is empty whenever the candidate carries no installment
marker. Measured against the real canonical names in `configs/`, **five
profiles bound the wrong dump** — `lost_levels` → `Super Mario Bros.
(World).nes`, plus Castlevania III, DuckTales 2, Ninja Gaiden II and Double
Dragon II each binding the original. **`lost_levels` is on the witness
ledger.** The comparison is now symmetric, and does not overcorrect: a
glued marker (`megaman2.nes`) still matches. No banked Lost Levels result
is retracted — its receipts are replay-verified against the correct dump —
but the resolver could have bound the wrong one on a fresh run.

**The reusable finding, which generalises past this repo: a quarantine that
covers only the declarative layer is incomplete by construction.** Wherever
a claim is written in one place and executed in another — config vs code,
spec vs implementation, policy vs enforcement — retracting it in the
declarative layer feels like retracting it, produces a clean diff, and
leaves behaviour untouched. Two corollaries: a partial retraction is *not*
a partial fix, it is a new defect class (before the sweep both layers were
consistently wrong and either one could be read; after it they disagreed
and the authoritative-looking one was wrong); and the enforcement must be
**derived** from the declaration, never listed beside it, or the list is the
same defect one level up.

## LEDGER AUDIT 2026-08-26 — the whole file, read against one question

Full write-up: `docs/research/LEDGER_AUDIT_2026-08-26.md`. Summary
here so no reader of this file can miss it.

**61 load-bearing claims were read and questioned. 39 warranted a
ruling: 21 STAND, 15 WEAKENED, 3 WITHDRAWN.** The remaining 22 were
checked and needed nothing recorded. Every withdrawal was made against
a receipt or a re-run at HEAD, never against a judgement; **not one
positive result in this file was withdrawn.** The four CONFIRMED
clears, all four honest-protocol rates, and every purity finding are
intact.

The three withdrawals: Kung Fu's "not an instrument fault" (against
commit `1c153ab`, which deleted the vacuous camera-static override);
Ninja Gaiden's odometer SIGNAL-SOUND verdict; Contra's odometer
SIGNAL-SOUND verdict and its unreceipted "163" cross-validation. All
three are annotated in place — ADDENDUM 2 on the odometer entry.

**The question the audit applied to every entry:** *what would this
have reported if the mechanism were absent?* Where nothing answered
it, the claim is UNMEASURED, not measured-and-negative.

**The pattern in what was corrected is a single habit, and it is
cheap to fix.** In every weakened case the underlying receipt was MORE
honest than the ledger entry summarising it. The IS-1a receipt says
"Stage 1-2"; the entry said "the engine". `test_rg0_roomgraph.py` says
RG-0.5's literal wording is unsatisfiable and asserts something
weaker; the entry said all five passed as written. `PURITY_BREACH`
says the self-derived nine are "narrower than they should have been";
the entry said "results stand". F0 says the per-seed v28 numbers are
low; the entry quoted them as capability. The failure mode is not
dishonesty and it is not sloppiness in the work — it is dropping the
receipt's own scoping caveat when quoting its headline.

**BINDING RULE, extended (2026-08-26).** The 2026-08-23 process audit
named the defect class — *an assay with no positive control* — and
built a preflight that enforces it forward on **trainer arms only**.
Nobody ever ran the rule BACKWARD over this ledger, and every finding
of the 2026-08-26 campaign was reachable from that sentence three days
earlier. The rule is therefore extended, and it is the rule this
section exists to install:

> An assay with no positive control applies to **discovery
> instruments, gates, detectors and clear predicates**, not only to
> trainer arms. **Every entry in this file that cites an absence must
> name the positive that same instrument returned on that same
> profile — or say VOID.** "The instrument looked and found nothing"
> and "nothing ever looked" are different claims and this ledger will
> not merge them.

Instruments that already meet the rule, and are the templates:
`scripts/clear_reachability.py` (poses the question verbatim in its
docstring; mutation-tested), `tests/test_purity_quarantine_sweep.py`
and `tests/test_no_new_name_dispatch.py` (both refuse to certify an
empty scan), `scripts/odometer_cert.py` (three of five checks are
positive-form), the ReDo forced-recycle sweep (the ledger's best
entry: a null banked *with* its positive control), and
`scripts/anti_vacuity_scan.py` + `tests/test_anti_vacuity_gates.py`
(commit `eb77a0a`).

**Forward correction, 2026-09-08.** `scripts/odometer_cert.py` carries
six checks, not five. Commit `75f4597` (2026-08-26 01:07:22 -0700,
"hardening wave 5") added `rom_hash_verified` (Check 0: ROM identity)
ahead of the original five and rewrote the module docstring from "five
automated checks" to "six". Three of the six read as positive-form:
`rom_hash_verified` (`passed = rom_hash_ok`, the whole-file MD5 matching
a declared hash), `hold_forward_monotonic` (`total > 200 and
max_regress <= 16`), and `restore_exact` (`restored == saved and drifted
!= saved`, whose second conjunct is its own positive control). The other
three, `hud_split_immunity` (`max_step < 64`), `hold_still_flat` (`ox ==
0 and oy == 0`) and `no_restore_discontinuity` (`jump < 64`), are
absence/bound checks. Receipt: `git show HEAD:scripts/odometer_cert.py`,
whose `checks` dict builds those six entries and whose verdict label is
`f"PASS ({n_ok}/{len(checks)})"`. "Three of five" above was already
wrong when written: `git blame` puts the line in `5b9dab6f`, 2026-08-26
17:40:04 -0700, 16h32m42s after `75f4597` landed the sixth check the
same day. The template status of the instrument is unaffected; only the
denominator was.

## Enforcement

`configs/demo_allowlist.txt` is the checked-in list of demo banks
cleared for Learned-ledger training. The trainer refuses demo paths not
on the allowlist. `make provenance-check` verifies the allowlist, the
quarantine, and that no profile references quarantined artifacts.
Provenance sidecars are advisory; the allowlist is authoritative.

## Documented negatives (Learned ledger)

`docs/research/RESULTS_1_2_HONEST_PROTOCOL_2026-07-24.md` records the
measured negative for World 1-2 under the honest protocol: the policy
class (compact feedforward on tile observations) was falsified by a
pre-registered, externally-reviewed protocol — SPRT-verified local
sticky-robustness at 1,900+ zones does not compose into traversal, and
the gauntlet core has a measured local sticky ceiling of ~0.03–0.05.
The companion literature audit found no published agent by any method
that clears 1-2 under this protocol. Negative results carry the same
evidentiary standard as positives and are quotable with their data.

ADDENDUM N-1 (2026-08-27, learning-track audit
`docs/research/LEARNING_TRACK_AUDIT_2026-08-27.md`) — **the negative is
RE-SCOPED, not withdrawn: what failed was the CGSA-PPO recipe, and the
"policy class" generalization above is refuted by this ledger's own later
receipt sixty lines down.**

The sentence held to the bar it demands of a positive:

1. **"The policy class was falsified" is WITHDRAWN.** The falsification
   checkpoint (`checkpoints/mario_1_2_cgsa_s1/vanilla_ppo_iter_05990.pt`)
   is a 2-layer LayerNorm MLP on the 712-d stacked tile observation,
   95,943 params. The banked 38/100 checkpoint
   (`checkpoints/_preserved/consol2_40pct_strict_iter01120.pt`) is **the
   same architecture family at twice the width** — 200,071 params, same
   712-d input, same `stage_03.state` entrance, same protocol family — and
   it clears **38/100**. Same class, same entrance, 0 → 38. What changed
   was the training procedure, which is precisely the variable the
   falsification sentence claimed was not responsible. Correct scope:
   *the CGSA-PPO recipe failed its own pre-registered signposts on three
   seeds.* That claim, and the SPRT machinery under it (correct Wald
   thresholds, welds accruing only at p ≥ target, 96–99% welded at full
   0.25 protocol noise, median 14–29 completed windows), **stand
   untouched.**
2. **The literature sentence is WEAKENED.** Its cited source ("external
   deep research, 2026-07-23", `RESULTS_1_2_HONEST_PROTOCOL_2026-07-24.md`
   §"The claim this documents") does not exist in this repo or in
   `research-consult/responses/`, whose earliest artifact is 2026-07-27.
   The protocol is also bespoke, which makes the claim close to
   true-by-construction. Quotable form: *"we are aware of no published
   per-level 1-2 clear rate under Machado sticky-0.25, in either
   direction."* It must never be compressed to "1-2 is unsolved by the
   field."
3. **What is genuinely strongest here is the offline-imitation closure
   below, not this paragraph.** That result is PREDICATE-INDEPENDENT — A7
   tops out at max-gx 976 of 3,266, so it reads 0.0 under the flagpole
   predicate, the level-advance predicate, and any x-threshold — and it
   was built to the standard of a positive: exact dataset verification,
   a fit gate pre-registered two hours ahead, and a matched ablation pair.

This entry is annotated rather than deleted: the underlying data is sound
and the withdrawal is of a generalization, not of a measurement. The same
correction is owed to `docs/research/README.md:21` and to the header and
2026-08-08 correction of `RESULTS_1_2_HONEST_PROTOCOL_2026-07-24.md`, both
of which propagate "formally falsified for the policy class".

**Forward correction, 2026-09-08.** Nothing was owed. Both files already
carried this correction as of the same commit that wrote the sentence
above. `docs/research/README.md:21` states that the original "1-2 formally
falsified for the policy class" generalization is WITHDRAWN, and the header
of `RESULTS_1_2_HONEST_PROTOCOL_2026-07-24.md` (lines 10-33) carries a
RE-SCOPED 2026-08-27 block making the same withdrawal, sourced to ADDENDUM
N-1 of this file. `git show 5629181 --stat` shows commit `5629181`
(2026-08-27) touched CLAIMS.md and both named files together, and
`git show 5629181 -- <path>` shows that the sentence above and both
corrections were added by that one commit. Both files still read that way
at HEAD `52a4e23798aa4d819610f9888ed8d611309a9c55`. The sentence above is
left standing as written; only this note supersedes it.

`runs/smodice_1_2/` records the 2026-08-14 closure of offline imitation
for 1-2 under a pre-registered rehabilitate-or-close protocol. The prior
offline negative was contaminated (expert-only IQ-Learn degenerates to
BC; survivorship-filtered windows; no terminal grounding), so the
corrected experiment was run same-day: terminal-grounded 50/50
success/failure dataset (40,785 transitions, `transitions.npz`), a
seven-arm ablation (`abl_A*.log`) that cured the fit ceiling — argmax
0.308 → 0.669, past the 0.60 gate, best-ever for any offline method
here — and a 50-episode honest eval of the winner
(`checkpoints/smodice_1_2/abl_A7`, `honest_eval_A7.log`): 0.0 clears,
median death at x=646 of 3,266. With fit cured and clears still zero,
offline-without-rollouts is closed on sound evidence; the online pivot
is licensed. Side finding, quotable: on 100%-expert-action datasets,
DICE-style occupancy weighting acts as an adversarial subsampler
(matched pair: chi-weights 0.359 vs unweighted 0.669 on identical
data/capacity).

`runs/online_1_2_attempt_ledger.md` records the 2026-08-14/15 online
campaign that ended the 1-2 honest zero: KL-anchored warm start from
the offline winner, monotone-invariant wavefront shaping, bottleneck
restart ladder with SPDL backward walk, self-imitation on clears, and
entrance-pinned consolidation, over eight instrument-audited attempts
(each stop/re-registration documented with its evidence in the ledger
and the controller's pre-registration comments). Banked result, policy
`checkpoints/_preserved/online_v2_FINAL_consolidated.pt`
(sha256 daa34bbe…): under the canonical honest protocol (cold entrance,
greedy, sticky-0.25, jitter-16, 100 episodes over two seeds) —
**2/100 strict clears (2.0%)** (episode_success: flagpole/castle
predicate), median max-gx 2059 of 3266, 39/100 episodes past the
x≈2674 barrier, flag height reached on both seeds. Prior state of the
world: zero honest 1-2 clears across every method ever recorded here,
and a published-literature audit that found none elsewhere.

CORRECTION (2026-08-15, same day, receipts
`docs/receipts/eval_rng_regimes_2026-08-15.md`): the campaign-probe
figure of 13/90 (14.4%) initially reported as a "protocol-variant gap"
was a PREDICATE mismatch, not an RNG effect — probe rows ran
`--sequential --level-clear`, whose clear_rate fires on level-chain
advance (max-gx ≥ 3267, reaching the flag area), while the definitive
evals bank strict episode_success. On the probes' own episodes the
predicates disagree 13:1; held to a common event, every RNG regime
agrees (Fisher p 0.6–1.0, KS p 0.83–0.96; stream-correlation,
seed-lottery, and noise-distribution explanations each rejected
mechanically). Quotable numbers, each with its predicate named:
strict honest clears 3/190 pooled (~1.6%); flag-area-reach rate under
honest noise ~10–20% by probe. The `clear_rate` key must never again
be quoted without its predicate; probe tooling now reports both.

ADDENDUM 2026-08-27 -- THE CANONICAL PROTOCOL RE-MEASURED: 31/100;
38/100 STANDS AS THE SHARED-STREAM MEASUREMENT. (The title this entry
was first filed under -- "THE 38/100 IS NOW CANONICAL, AND IT HOLDS" --
said the opposite of its own body and is struck here; the body's
arithmetic never changed.)
The consol2 receipts backing "definitive eval ... under the canonical
protocol" were measured at `eval_rng: shared-stream`, while this
document's own LEARNED definition requires `--eval-rng per-episode`.
The word "canonical" was therefore doing work the receipts did not
support. Re-run today on the same checkpoint
(`consol2_40pct_strict_iter01120.pt`), same start state, same strict
flagpole predicate, `--eval-rng per-episode`, 50 eps x seeds {7,101}:
**31/100 (31.0%)** — seed 7: 14/50, seed 101: 17/50. Against the banked
38/100 that is z = -1.04 (SE_diff 6.7 pts), NOT significant, and the
canonical 95% Wilson interval [22.8, 40.6] contains 38. Per-seed motion
is in OPPOSITE directions (seed 7 0.48->0.28, seed 101 0.28->0.34),
i.e. RNG-regime noise rather than protocol bias. `max_byte_seen` 3 on
both, so warp_rate 0 is certified post hoc. Receipts:
`docs/receipts/consol2_canonical/perep_seed{7,101}.json`.
**Quote 31/100 when citing this result under the canonical protocol;
38/100 remains correct as the shared-stream measurement.**

CONSOLIDATION ROUND 2 (2026-08-15/16 overnight, ledger §consol2):
30M further entrance-pinned steps produced a transient peak the probe
pair caught at both protocols simultaneously and the runner preserved
before the post-peak descent (the pre-registered collapse kill then
ended the run). Banked policy
`checkpoints/_preserved/consol2_40pct_strict_iter01120.pt`
(sha256 413548b9…), definitive eval on fresh seeds under the canonical
protocol, strict flagpole predicate throughout: **38/100 clears
(38.0%)** — seed 7: 24/50 (the same seed that measured 0/50 on this
harness two days earlier), seed 101: 14/50 — median max-gx 2095,
40/100 past the bottleneck, chain and strict predicates converged
(reach-without-grab eliminated). Honest 1-2, full arc with receipts:
0.0 in all prior history → 2.0% (first campaign) → 38.0% (round 2).
Greedy now exceeds the policy's own measured sampled ceiling (31.7%).
Receipts: runs/consol2/campaign.jsonl, peak_eval_seed{7,101}.json,
runs/online_1_2_attempt_ledger.md.

ADDENDUM C2-1 (2026-08-27, learning-track audit
`docs/research/LEARNING_TRACK_AUDIT_2026-08-27.md`) — **the 38/100
REPRODUCES bit-exactly; the canonical re-run this entry asked for has
since been run (the addendum above, same date), and under this ledger's
canonical protocol the citable 1-2 number is 31/100, with 38/100
correct as the shared-stream measurement of the same checkpoint. Two
sentences around it are WEAKENED, and this entry now supersedes the
2/100 headline and the policy-class falsification above (ADDENDUM
N-1).**

Independently reproduced eleven days later from the committed checkpoint,
start state and harness: seed 7 → 0.48 / mean_length 676.16, seed 101 →
0.28 / 704.26, matching `peak_eval_seed{7,101}.json` to the digit.
`max_byte_seen` reads 2 and 3, retro-certifying `warp_rate 0.0`.

1. **"Definitive eval on fresh seeds under the canonical protocol" is not
   accurate.** Both receipts record `eval_rng: shared-stream` and
   `eval_workers: 1`; this ledger's LEARNED definition requires
   `--eval-rng per-episode`. The result is NOT an RNG-mode artifact — the
   campaign's own per-episode probe at this checkpoint reads 0.40 strict
   at n=30, and a 10-episode per-episode run on 2026-08-27 read 0.30 —
   and the pooled-100 re-run this entry called for was then run the same
   day: **31/100 per-episode** (z = -1.04 against the banked 38/100, not
   significant; Wilson [22.8, 40.6] contains 38; receipts
   `docs/receipts/consol2_canonical/perep_seed{7,101}.json`). Quote
   31/100 under the canonical protocol. The outstanding action below is
   therefore DONE, recorded here so it stops reading as open:
   ~~**This is the single highest-value outstanding action in the
   learning track**: two evals convert the repository's strongest
   positive from nearly-canonical to canonical.~~
2. **"38% on 1-2" is a property of ONE PRESERVED CHECKPOINT, not of the
   recipe.** The neighbouring probes at iters 1070/1180/1230 read
   0.067/0.033/0.0 and the run was ended by its own pre-registered
   collapse kill. The 100-episode eval is an unbiased estimate of that
   fixed artifact — which is exactly what makes it citable — but the
   training recipe is not shown to reach 38% a second time. Quote it as
   *"one preserved checkpoint clears 1-2 at 38 ± 5%"*, never as a
   reproducible training outcome.
3. **"Reach-without-grab eliminated" is supported at n=30 for this
   checkpoint** (chain vs strict differ by at most 1/30 in both legs of
   `campaign.jsonl` at the peak), and should not be generalized further:
   the strict predicate is measurably conservative elsewhere — four of the
   fifty banked seed-7 episodes reach x=3266/3267, hold player_state 0x05
   for 65–95 agent-steps and advance `$075C` 1 → 2 with no life lost, a
   displayed completion the flagpole latch never sees. The predicate can
   only UNDER-count, so every banked positive is a floor and no FAIL
   comparison is biased by it.

Supersession, stated once so it stops propagating: **the 2/100 figure is
no longer the banked 1-2 state.** It is correct for its own named
predicate and reproduces exactly, and it under-counts its own artifact by
roughly 4.5× (the same 100 episodes carry ~9–11 level completions the
strict latch cannot see). The arc is 0.0 → 2.0% → **38.0%**.

WORLD 1-4 (2026-08-17, ledger §1-4): the castle level, whose clear is a
world increment rather than a flagpole latch — a different branch of the
strict predicate, and therefore a test that the pipeline crosses level
TYPES rather than level instances. Same machinery retargeted by config
alone; ~15 minutes of setup. Its deterministic rung gate went 0/10 then
10/10 one probe later (the pipeline meeting real resistance and solving
it by training, not intervention), it was already clearing 6/30 from the
entrance in phase 2, and its reverse walk exhausted its budget without
reaching the entrance — so the rate below was earned WITHOUT the
backward curriculum completing. Banked policy
`checkpoints/_preserved/one_four_MEASURED60_iter00960.pt`
(sha256 c170a54d...), definitive eval on two fresh seeds under the
canonical protocol, strict predicate: **51/100 (51.0%)** — 24/50 and
27/50 — with the chain predicate identical at 51/100 and median max-gx
2428 of 2431 (the median episode reaches the axe). The learned ledger
now holds four levels: 1-1 43%, 1-2 38%, 1-3 21%, 1-4 51%.
Receipts: runs/online_1_4/final_eval_seed{7,101}.json,
runs/online_1_4_attempt1/campaign.jsonl, runs/online_1_4/campaign.jsonl.

ADDENDUM RL-1 (2026-09-01, reward-lineage check): the four banked rates
(1-1 43/100, 1-2 38/100 shared-stream and 31/100 canonical, 1-3 21/100,
1-4 51/100) were each traced to the training profile their run manifest
records (`runs/interference/manifest.json` →
`configs/mario_1_1_backward.yaml`, `runs/consol2/manifest.json` →
`configs/mario_1_2_consol2.yaml`, `runs/consol2_1_3*/manifest.json` →
`configs/mario_1_3_online_v1.yaml`, `runs/online_1_4/manifest.json` →
`configs/mario_1_4_online_v1.yaml`), and every one of them, with every
recorded `phase_configs/*.yaml` in those runs, sets
`checkpoint_scale: 0.0`; the three campaign runs' `metrics.jsonl`
(1-2, 1-3, 1-4) contain no `reward_checkpoint` category in any row. For
1-1 the profile chain is manifest-recorded and the reference-receipt run
that same manifest names is likewise clean, but no manifest in this repo
ties a training log to the 43/100 checkpoint itself, so that lineage
rests on its recorded profile alone. On that evidence the dense x-ladder
bonus paid in no banked LEARNED lineage; the 22 profiles that enable it
are cited nowhere in this ledger and produced no number on this
scoreboard. The scoreboard stands unannotated. Receipt for every
sentence above: `scripts/check_learned_lineage.py`
(`make lineage-check`), which re-derives all four chains from the
manifests rather than from a config picked by name and labels the 1-1
metrics row for what the manifest calls it.

WORLD 1-3, AND THE TRANSFER CLAIM (2026-08-16/17, ledger §1-3): the
same campaign machinery, retargeted by config alone
(`--campaign-config`; the 1-2 defaults stay golden-pinned), was applied
to a level it had never trained on. Setup took one ~20-minute window
(ladder mint from the banked solver tapes, auto-derived rungs, wavefront
dmap, BC anchor, and a competence floor calibrated from the anchor's own
measured median rather than guessed). The deterministic bottleneck gate
passed **10/10 on its first probe, 35 minutes from cold start**, on
inherited thresholds with zero retuning — the milestone that cost World
1-2 eight campaign attempts and five harness fixes across two nights.
Banked policy `checkpoints/_preserved/one_three_FINAL_consol2_iter00690.pt`
(sha256 352273f9…), definitive eval on two fresh seeds under the
canonical protocol, strict flagpole predicate: **21/100 (21.0%)**
(10/50 and 11/50), chain-advance 26/100, median max-gx 1800.5 of ~2515,
flag height reached on both seeds. The learned ledger now holds three
levels — 1-1 43%, 1-2 38%, 1-3 21%, each measured under the same cold
greedy sticky-0.25 jitter-16 protocol. Also banked from the same run,
as negatives: un-anchored adversarial hardening degrades slowly on a
level without a concentrated hazard (1138→448 over three probes) rather
than collapsing as it did on 1-2, and consolidating *from* a hardened
net trips the pre-registered value-loss kill within 1M steps. First honest
clears observed at iter 380/440 mid-campaign (preserved with hashes);
adversarial-hardening phase (kernel adversary) degraded the policy and
was rolled back — its receipts and the sharp-adversary telemetry
(entropy 0.19 vs ln2, the first non-uniform adversary this project has
trained) are banked for the hardening redesign.

VOID AND PROCESS AUDIT (2026-08-22/23, receipts
docs/research/PHASE3_HAZARD_VETO_NEGATIVE_2026-08-22.md,
docs/research/PROCESS_AUDIT_2026-08-23.md, runs/options/verdict.json):
the Phase-3 hazard-veto training arms and the first options A/B are
**VOID** — both inherited `actor_freeze_steps: 1e12` from the campaign
base profile and trained only critics; every training-side claim from
those runs is withdrawn, with the prior text preserved in the named
docs. What survives is scoped precisely: the Phase-3 eval-time finding
(veto collapse, 31/100 → 0/100 — the policy dies standing still) was
measured on a live policy and stands. Two further retractions from the
same audit, marked as such: the hazard-model KILL verdict was false —
benchmarked on a hot machine, retracted, `needs_quiet` added — and one
"read never infer" violation was caught by the fingerprint check. The
root defect class is named for the record: configs were verified,
mechanism-aliveness never was. The fixes are the preflight/sentinel/
fingerprint FORGE entry above. Claims-integrity sweep: the banked
1-1/1-2/1-3/1-4 rates are unaffected.

OPTIONS MECHANISM, RE-RUN AND FAIL (2026-08-23, prereg
docs/proposals/OPTIONS_PREREG_2026-08-22.md, receipts
runs/options/rerun2_eval_*.json, runs/options/verdict.json,
docs/research/OPTIONS_NEGATIVE_2026-08-23.md): the first real
adjudication after the void, both arms verified live. Gate: ≥ 0.372
pooled strict honest on 1-2. **Control 8/100, treatment 0/100 — FAIL**
(relative −1.0). The mechanism failed by overcommitment: the final
treatment chose duration k=4 in 93.6% of 4,000 real 1-2 states (92.4%
sampled mass) — the advantage-accumulation pathology v22 §4.1
predicted — with training trailing 0.40 against honest 0/100. The
no-rescue clause bars retuning; salvage candidates are recorded in the
doc, none scheduled (the v23 Castlevania options dependency inherits
this FAIL pending a new registered salvage). Side finding, measured
and now binding: continued PPO collapsed the consolidated 1-2 peak
31/100 → 8/100 in 200 iters (−74% relative, KL anchor active) — all
future A/Bs carry preserve-on-peak in both arms and adjudicate
peak-vs-peak. The banked 38/100 preserved checkpoint is untouched.

SHELF DISPOSITIONS, ENGINE-RUN (2026-08-23, receipts
runs/engine/logs/shelf_joint_*.log and shelf_1_4_endpoint_*.log — on
disk, uncommitted at time of writing; doc
docs/research/PROCESS_AUDIT_2026-08-23.md): two queued questions
answered autonomously by the engine. Joint-policy transfer: pooled
honest 100-ep **1-1 32/100** (vs specialist 43) and **1-2 1/100** (vs
banked 38) — the earlier 0.52 flicker does not replicate; naive
pooling stays falsified; CLOSED. 1-4 endpoint: **51/100 pooled —
exactly the banked rate**; the 0.633 probe is retracted as winner's
curse, and the corrected-ladder re-run closes the inert-ladder caveat
as "no measurable effect either way." The consolidation endpoint HELD
on 1-4 where continued PPO collapsed 1-2 (31 → 8) — the contrast is
itself a banked observation. Still queued: SWA over 1-2 peaks;
hazard→Go-Explore weighting.

RECURRENT-BOTTLENECK A/B (2026-08-23, prereg
docs/proposals/RECURRENT_BOTTLENECK_AB_2026-08-23.md, verdict
docs/research/RECURRENT_AB_VERDICT_2026-08-23.md, receipts
runs/gru_ab/verdict_seed{0..3}.json, runs/gru_ab/train_seed{0..3}.log,
checkpoints/mario_1_1_backward_gru_seed{0..3}/): DR v25's policy-class
prescription (sticky-0.25 makes the env a POMDP; a recurrent net
should beat the feedforward control) tested against the banked
backward-1-1 control (0.76 best-of-N honest,
checkpoints/_preserved/backward_1_1_seed3_iter140.pt), single-variable
treatment (TileRecurrentPolicyNetwork, 48,975 params, +1.7%).
**Treatment best-of-4 honest sticky 0.06** (seeds 0.00/0.06/0.01/0.01,
100 eps each) vs control 0.76 — **FAIL, mechanism untested**:
deterministic ≈ sticky ≈ 0 on every seed, a learning failure, not a
robustness failure, so v25's mechanism claim never reached test. FAIL,
not VOID: the policy class was verified armed and the hidden-reset
audit ran clean (no carry-across-restart path). Retraction, marked as
such: the registration's acceptance that BC-through-stateless-fallback
"cannot explain a between-arm difference in the PPO phase" was wrong —
it can explain where PPO starts — and is retracted in the verdict doc.
Salvage was ranked; only the hidden-reset diagnostic was run.

STICK-DETECTION PROBE AND THE V26 OVERRIDE (2026-08-23, corrected
2026-08-24; receipts runs/gru_ab/stick_probe.json,
runs/gru_ab/stick_probe_nostack.json,
runs/gru_ab/stick_probe_realpolicy.json,
docs/research/V26_ADJUDICATION_2026-08-23.md): supervised
stick-detection probe on 24k steps from the banked control
(divergent-stick base rate 0.034): held-out AUC, stateless MLP 0.77
single-frame / 0.83 four-frame stack, GRUCell 0.82 / 0.87 — **PASS by
v26's own gate**, overridden on strategy: feedforward policies already
carried AUC-0.83-grade stick access and still plateaued 0.21–0.51
honest, so detection was never the binding constraint; the expensive
recurrent-RL overhaul was declined. SUPERSEDED FIGURES, marked as
such: those AUCs predate the `38f2358` loader fix; the corrected
real-policy probe (divergent-stick base rate 0.0575 per the receipt)
reads **MLP 0.76 vs GRU 0.74** —
with real weights recurrence adds nothing and the GRU edge flips sign.
The correction strengthens the override's direction; the pre-fix
"+0.04/+0.05 GRU" figures (still uncorrected in the V26 doc and the
v25 memory note) must not be quoted without this supersession.

RECOVERY ASSAY, 1-1 AND 1-2 (2026-08-24, receipts
runs/recovery_assay/{manifest,verdict}.json,
runs/recovery_assay_1_2/verdict.json,
docs/research/RECOVERY_ASSAY_VERDICT_2026-08-24.md): the sticky wall
decomposed by adjudication. 60 honest episodes of the banked 1-1
control (the collection run itself reproduced 0.767), 1,592 post-stick
snapshots via the in-harness `--dump-stick-states` hook, last
divergent stick per non-clear episode handed to a 10-minute 8-worker
Go-Explore adjudicator — EXHIBITION machinery used as a measuring
instrument; no learned claim rides the solver's clears. INTEGRITY
RETRACTION, recorded, not silent: the first pass scored **0/14 twice**
and both of those verdicts are VOID — (a) a 3-minute solver budget
that a manual 10-minute probe disproved
(runs/recovery_assay/probe_ep15_10min/), and (b) a stdout-grep success
detector that could never fire; both fixed in
scripts/recovery_assay.py, final scoring taken from the filesystem
(solutions/ = ground truth). The stray first-pass debris at
runs/recovery_assay_bad/ is that void's artifact and is named here so
it is not a silent orphan. Result, 1-1: timeout sticks **5/5
recovered** (sanity), true death-sticks **3/9 (33%)**, sticks 1–2
steps pre-death **0/3** — the fatal window is real, the honest ceiling
is strictly < 1.0 for any policy class, and perfect recovery training
would move 1-1 from 0.767 to ~0.83–0.85. Same-day 1-2 addendum
(banked consol2 from stage_03; the collection run cleared 25/60 per
its manifest, alongside the verdict doc's 0.367 baseline reproduction;
1,337 snapshots; 16/35 death-sticks adjudicated): **3/16 recovered
(19%)**, with 11/16 sticks ≤ 4 steps pre-death → implied honest
ceiling ~0.53. The 1-2 BANKED verdict stands, now with a mechanical
explanation: at sticky-0.25 that wall is mostly physics, and the
banked ~0.38 sits near its ceiling. New routing rule, binding: run
this assay before spending training effort on any level's sticky rate.

RECOVERY DISTILLATION — THREE FAMILIES, ALL FAIL (2026-08-24, prereg
and appended verdicts docs/proposals/RECOVERY_DISTILL_1_1_2026-08-24.md,
receipts runs/recovery_distill/train_history.json,
runs/recovery_distill/ckpts/, runs/recovery_distill/variant_b_train.log,
runs/gru_ab/stick_probe_realpolicy.json): the attempt to train the
measured 33% recoverable slice into the banked 1-1 control (gate
≥ 0.80 honest). VOID, retracted: the first attempt trained a random
net — `build_tile_policy_from_checkpoint` silently returned an
uninitialized network for path inputs; fixed in commit `38f2358`.
RETRACTED on the same root cause, marked as such: the "0/60
unjittered argmax-tie receipt" from that day's standalone loop — every
standalone-loop anomaly of 2026-08-24 (the 0/60 collection, the t=54
deaths, the 0.0 distill epochs) had rolled uninitialized policies;
harness and solver receipts loaded correctly and are unaffected. With
the real control loaded — base method: **FAIL-by-drift at epoch 0**,
13 Adam steps at lr 1e-4 took honest greedy 0.767 → 0.033 (sampled
0.17; epoch-0 loss 3.35 ≫ ln 6). Variant A (KL-anchored cloning,
registered before running, two-rung LR ladder): **FAIL both rungs** —
lr 1e-4 drift-stopped at epoch 0; lr 1e-5 best 0.70 < baseline 0.767
< gate 0.80; cross-entropy on solver recovery actions is
net-destructive at every tested strength. Variant B (on-policy
recovery PPO from 27 mined post-stick states, KL-anchored, actor
verified unfrozen): **FAIL** — honest 0.33 at iter 10 → 0.0 by iter
30; recovery-pool clears 0.49 → 0.30; entrance rate 0.31 → 0.06.
META-FINDING: the consolidated 48k artifact is an **isolated optimum**
— every gradient that touched it made it worse; post-hoc improvement
on this artifact is closed, and 1-1's honest number remains the
untouched control's 0.767. Receipt caveat, stated plainly: the committed train_history.json
(`6d84cdf`) holds the base-method history (epoch-0 0.033, loss 3.35);
the working-tree copy was later overwritten by variant A's rung-2
history (0.70/0.60, uncommitted), variant A's rung-1 history lives
only in task logs, and variant B's train log and checkpoints were on
disk uncommitted at time of writing — named here to be banked, not
lost. Registered next, not run: v27 — recovery states in the
curriculum from the start of a fresh run, to separate consolidation
from parameter budget. The banked scoreboard is unchanged: 1-1 43%,
1-2 38%, 1-3 21%, 1-4 51%; the separately banked backward-1-1 control
stands at 0.767 with a measured ceiling of ~0.83–0.85.

ADDENDUM B1-1 (2026-08-27, learning-track audit
`docs/research/LEARNING_TRACK_AUDIT_2026-08-27.md`) — **the 1-1 number
STANDS on re-measurement; the RECIPE that produced it is misdescribed by
twelve of its own config lines.**

Re-measured under the canonical protocol on
`checkpoints/_preserved/backward_1_1_seed3_iter140.pt`: eval seed 0 reads
**0.76**, reproducing the banked figure. (Its second seed, never
previously run on this checkpoint, reads 0.60 for a pooled 0.68 — see
ADDENDUM V-4 item 2 for what that does and does not license.)

What is corrected is the recipe text. `configs/mario_1_1_backward.yaml`
carries a **"Phase-A recipe, verbatim"** header over twelve keys that the
trainer parses, `--strict-config` accepts, the run manifest records, and
`trainer_mode: vanilla_ppo` can never act on — because `Trainer.run()`
dispatches to `_run_vanilla_ppo` and returns before the GA loop, and every
one of those keys is consumed only inside `_run_one_generation`,
`_run_bc_replay`, `_snapshot_pre_ppo_elite` or `_reinforce_update`:

```
bc_replay_enabled  bc_replay_epochs  bc_replay_every_gens
bc_replay_max_buffer  bc_replay_train_window  episodes_per_genome
warmup_gens_ga_only  preserve_elite_diversity  freeze_pre_ppo_elite
symlog_rewards  enabled  async_pipeline
```

All eight `mario_1_1_v27_seed*.yaml` / `mario_1_1_v28_seed*.yaml` configs
inherit the same twelve. **Numeric impact: none** — each key is inert
identically in the baseline and in every comparison arm, so 1-1 0.76,
v27 0.530 and v28 0.670 remain like-for-like against the 0.767 bar.

Stated plainly, because it is stronger than "the knob was ignored":
**the banked 1-1 runs had NO clear-anchoring mechanism active at all.**
Those configs declare no `sil:` block either, so it is not that a
different anchor fired instead — none did. `bc_epochs: 30` is doubly
inert: it is read only inside `_behavior_clone_seed`, gated on
`bc_demo_path`, which no config in `configs/` sets and which
`scripts/train_game.py` — the launcher every banked run used — exposes no
flag for. Setting it to 0 or 999 would produce byte-identical runs.

The trainer already carries a hand-written "this knob is a no-op, warn and
disable" guard for `preserve_elite_diversity`/`freeze_pre_ppo_elite`. It
tests `trainer_mode == 'pure_ppo'` and therefore stays silent in the only
mode any banked run used. Rather than fix that guard by hand again, the
check is now DERIVED from the AST:
`config_schema.inert_reinforce_keys_under_vanilla_ppo()` walks `run()` to
the early return, closes over `self.foo(...)` calls, and reports every
`reinforce` key whose consumption sites all lie outside that set —
20 keys, with `symlog_rewards` (found by hand on 2026-08-26) reproduced as
the calibration case and `ppo_clip_eps`/`rnd_loss_coef` correctly NOT
flagged because `ppo_updater.py` reads them off the trainer handle. It
raises rather than returning an empty set when it cannot find the dispatch
it parses. `tests/test_inert_key_reachability.py` pins both directions.

V27 FRESH-RECOVERY RUN — LAUNCHED, IN PROGRESS, NOT A VERDICT
(2026-08-24/25, prereg `docs/proposals/V27_FRESH_RECOVERY_2026-08-24.md`,
configs `configs/mario_1_1_v27_seed{0,1,2,3}.yaml`, checkpoints under
`checkpoints/mario_1_1_v27_recovery_seed0/`). The registered follow-on
above is now running, not merely planned: a 785-rung interleaved
recovery ladder was minted (5/5 self-checks), pilots V1–V3 cleared, DR
review returned Decision (B) — launch blocked pending the ReDo
dormant-neuron-recycling amendment being folded into the
pre-registration first (see the ReDo FORGE entry above for that
amendment, and ADDENDUM 2 for the LayerNorm-recalibrated agreement
bound that PASSed before launch). Design: 4 seeds × 250 iterations,
60 envs, vanilla PPO on the SMB-tiles-pos encoder, gated against the
banked backward-1-1 control (0.767). As of this writing only seed0 has
started (`checkpoints/mario_1_1_v27_recovery_seed0/run.log`, iteration
26/250, `best_fitness` climbing 3633→4196 over the last five logged
iterations, `vanilla_ppo_max_world_level` 2, ReDo armed and reporting
zero dormant units recycled so far); seeds 1–3 have not yet started.
No honest-protocol number, no gate verdict, and no comparison to the
0.767 control exists yet for this run. It is named here only so the
launch is on the record as launched; the eventual result — pass, fail,
or void — gets its own entry when the run actually finishes.

V27 FRESH-RECOVERY VERDICT: FAIL — BEST-OF-4 0.530 (2026-08-25, prereg
`docs/proposals/V27_FRESH_RECOVERY_2026-08-24.md` VERDICT section,
commit `2ec0d58`, receipts `runs/v27_fresh_recovery/gate/*.json`, 16
files — 4 seeds × 2 checkpoint classes × 2 eval seeds × 50 episodes).
Full honest-protocol scoring (cold entrance, greedy, sticky 0.25,
jitter ±16, max-steps 1500), two checkpoints per seed
(peak entrance-trailing-rate via `winners/best.pt`, and the final
iter-240 checkpoint) per the registration's fixed selection rule: seed
0 pooled 0.040 (final 0.020), seed 1 pooled 0.290 (final 0.020), seed 2
pooled 0.530 (final 0.000), seed 3 pooled 0.170 (final 0.010).
**Best-of-4 = 0.530** against a PASS bar of ≥0.80 and a FAIL bar of
≤0.767 — not close on either bound; the best individual seed (0.53)
does not even clear the control's own 0.767. Per the registration's
own verdict language: from-the-start curriculum inclusion adds nothing
at 48k parameters — the parameter-budget hypothesis takes the floor.
This closes the curriculum-shape question the isolated-optimum finding
left open (RECOVERY DISTILLATION entry above): post-hoc gradient work
on the consolidated 48k artifact and from-scratch delivery of the
identical mined recovery states (this run) have now both FAILed at the
same parameter budget — **the sticky-wall research line is CLOSED on
curriculum shape.** v28 (`docs/proposals/V28_CAPACITY_2026-08-25.md`,
pre-registered before this verdict landed) is the standing next step,
not a contingency; it tests the capacity hypothesis directly
(`tile_hidden_dim` 64→96, 48,135→72,039 params, identical treatment
and gate — its own entry follows below).

SECONDARY FINDING, LEARNED ledger / architecture-training-dynamics
class (2026-08-25, same receipts as above) — peak instability
reproduces at full strength within a single from-scratch run, not only
post-hoc: every seed's final iter-240 checkpoint scored catastrophically
below its own peak checkpoint — seed 0: 0.02 vs 0.04, seed 1: 0.02 vs
0.29, seed 2: 0.00 vs 0.53, seed 3: 0.01 vs 0.17. This is the same
continued-PPO-collapses-a-peak pattern measured two days earlier on
post-hoc training (−74% over 200 iters, OPTIONS MECHANISM entry
above), but this is the first time it has been observed WITHIN a
single run that was never post-hoc fine-tuned — the degradation is
intrinsic to training, not an artifact of resuming an
already-consolidated checkpoint. Preserve-on-peak (`winners/best.pt`)
was load-bearing, not a convenience: without it this experiment's
reported number would have been ~0.01, not 0.53. Conclusion, stated at
the strength the data supports: peak instability looks like a property
of this architecture/recipe class broadly; preserve-on-peak stays
mandatory in every future arm of this line.

**Forward correction, 2026-09-08.** The referent of "this experiment"
in the sentence above is v27 FRESH-RECOVERY's four seeds, and "~0.01"
is the mean of their four final-checkpoint honest figures, not any one
seed's own. Commit order fixes that, and it is worth fixing because a
reader meeting this paragraph today also meets an eight-run version of
the same number twice in this file. Line numbers here are against the
CLAIMS.md blob `cbc97c18` this correction was written on. `git blame
-L 2709,2711 CLAIMS.md` puts the sentence in `0909e8fb`, 2026-08-25
14:42:32 -0700. The v27 final receipts
`runs/v27_fresh_recovery/gate/seed{0,1,2,3}_vanilla_ppo_iter_00240_es{0,1}.json`
had landed 39 minutes before it, in `2ec0d58e`, 14:03:06. The v28 gate
receipts did not exist until `ec520fe0`, 22:16:11 the same day, which
is also the commit that wrote the V28 CAPACITY VERDICT paragraph
further down this entry. No v28 number was in view when the sentence
was written, so "this experiment" can only be v27.

Recomputed at HEAD `97ca7b29` straight from those eight committed v27
receipts, pooled over both eval seeds: 0.02, 0.02, 0.00, 0.01, summing
to 0.05, mean 0.0125. The ambiguity has never printed a wrong figure,
because two other pools land on the same 0.0125 by arithmetic
coincidence. The four v28 finals are 0.00, 0.05, 0.00, 0.00 and sum to
0.05 as well, so the eight-run mean is 0.10 over 8, again 0.0125.
`docs/research/PEAK_INSTABILITY_FORENSICS_2026-08-25.md:62` (blob
`4d920033`) prints that eight-run form as "without it all 8 report
~0.01", and its own table at lines 44 to 51 carries the honest@final
column this recomputation reproduces. That document is not this
sentence's source: the line first landed in `f0cca969`, 2026-08-26
00:19:08 -0700, nine and a half hours after the sentence it appears to
feed.

One asymmetry survives the trace and is left on the record rather than
argued away. The 0.53 this sentence contrasts against is a
best-of-four over the peak checkpoints, while "~0.01" is a mean over
the final ones, so the two sides of "would have been X, not Y" are not
selected the same way. The like-for-like counterfactual, best-of-four
over those same four final checkpoints, is 0.02. The finding itself is
untouched under either reading: 0.02 against 0.53 carries
"load-bearing, not a convenience" exactly as well as 0.0125 does, and
nothing downstream of this paragraph moves.

SECONDARY FINDING, process/methodology class — binding, not a LEARNED,
EXHIBITION, or FORGE result (2026-08-25, same receipts as above) —
training telemetry massively overestimates the honest rate but still
ranks seeds correctly: `entrance_trailing_rate` (0.87/0.93/1.00/0.97
across seeds 0–3) predicted almost nothing about the absolute honest
rate (0.04/0.29/0.53/0.17) — a 2–25× overestimate — while still
correctly identifying seed 2 as best and seed 0 as worst. This is the
starkest confirmation yet, at the largest measured gap in this
project's history, of why the honest evaluation protocol (declared
above) must remain the sole scoring authority: training telemetry is
usable for within-run seed/checkpoint selection and unusable as a
proxy for any gate number, cold or otherwise.

ADDENDUM V-2 (2026-08-26, ledger audit) — **the binding process rule
STANDS and is strengthened. Both quantitative halves of this finding
are WEAKENED, and one clause of the v27 verdict above it is
withdrawn.** See ADDENDUM V-1 for the underlying defect.

1. **"A 2-25× overestimate" is inflated.** The comparison is not
   independent: the honest denominators were measured at checkpoints
   chosen by the very proxy under test, and those picks are
   systematically low by +0.08..+0.21. The gap is real and large; the
   multiplier is not a measured quantity.
2. **"Still ranks seeds correctly" is WITHDRAWN as stated.** On the two
   v27 seeds later re-scored, seed 1 moves 0.290 → 0.500 against seed
   2's uncorrected 0.530 — "seed 2 is best" is inside the noise.
   `CHECKPOINT_SELECTION_DEFECT_2026-08-26.md` makes the general point
   directly: *a metric that preserves rank across seeds need not
   preserve rank across checkpoints WITHIN a seed, and this is direct
   evidence it does not.* The sentence "usable for within-run
   seed/checkpoint selection" in the paragraph above is exactly the
   usage now falsified, and is withdrawn; the rest of the rule stands.
3. **The v27 verdict's "not close on either bound" is WITHDRAWN for the
   FAIL bound.** No corrected v27 ladder exists — F0 covered v28 only.
   The two v27 spot-checks both moved UP (seed 0 0.040 → 0.120, seed 1
   0.290 → 0.500). With the same systematic shortfall a corrected v27
   best-of-4 is unknown and could plausibly approach 0.7 against a
   0.767 FAIL bar. The **FAIL verdict most likely survives**; the
   margin claim does not. Downstream, "the sticky-wall research line is
   CLOSED on curriculum shape" is a strong closure resting on two FAILs
   whose per-seed numbers are now known to be systematically low, and
   should be re-stated as provisional until a registered v27 re-scoring
   grid exists.

ADDENDUM V-3 (2026-08-27, learning-track audit
`docs/research/LEARNING_TRACK_AUDIT_2026-08-27.md`, receipts
`runs/v27_readjudication_2026-08-27/`) — **item 3 above is now MEASURED
and its worry is REFUTED. The v27 FAIL margin clause is restored.**

A registration-literal re-selection was registered in full before any new
eval ran, using the selection statistic both registrations actually name —
the printed `[backward]` trailing entrance rate at at-entrance iterations,
ties → later. That statistic consumes ZERO evaluation data, so the
estimator carries no winner's curse against the honest gate.

* **v27 best-of-4 = 0.500** (per-seed 0.030 / 0.500 / 0.480 / 0.460, each
  n=100 pooled, per-episode) against a banked 0.530 and a FAIL bar of
  ≤0.767.
* **Adversarial one-sided flip test**, as registered where no full ladder
  exists: the highest pooled n=100 rate at ANY v27 checkpoint ever
  evaluated is 0.51 (seed 2 iter 110 — the winner's-curse regression the
  rule anticipated, visible in the data), one-sided 95% upper bound
  **0.592**. Nothing approaches 0.767.
* **v28 best-of-4 = 0.670**, identical to the banked headline, though 3 of
  4 per-seed numbers differ. Split-sample cross-fitting on the full
  192-receipt F0 ladder gives 0.670 or 0.720 depending on one unregistered
  tie-break.

Three independent selectors — `winners/best.pt`, the registration-literal
log peak, and split-sample cross-fitting — return one verdict: **FAIL,
both campaigns.** The "could plausibly approach 0.7" concern in item 3 is
retired, and *"not close on either bound"* is restored for v27 at 0.500
vs 0.767.

Two things move the other way. **v27's per-seed field was mostly selector
noise**: corrected it is 0.03 / 0.50 / 0.48 / 0.46, so three of four seeds
are a three-way tie and only seed 0 is genuinely bad — which finishes the
withdrawal of "telemetry ranks seeds correctly" rather than softening it.
And **"the measured winner's curse = 0.05" is WITHDRAWN as a carry-forward
constant**: it turns entirely on an unregistered tie-break (0.670 vs
0.720). `F0_CORRECTED_PEAK_LADDER_2026-08-26.md`'s headline ("under-select
on 3 of 4 seeds") also contradicts its own table three lines below (4 of 4
improved).

NEW MECHANISM, sharper than "the argmax over a saturated statistic is
near-arbitrary": the winner selector was **ceiling-LOCKED**, not merely
noisy. `save_winner` skipped on `prev_val >= metric_value` while
`entrance_trailing_rate` is successes/30 with maximum exactly 1.0 — so the
first iteration to record 1.0 made the gate mathematically unsatisfiable
and froze the winner for the rest of the run. v27 seed 2 and v28 seed 3
both froze at iter 90 of 250; across all 8 runs the last save lands at
iter 50–120 (median 65) with 3–6 saves per run. That is deterministic,
one-directional under-selection. Fixed 2026-08-27: ties now go to the
later `source_iter`, which is the rule both registrations declared and
neither implemented.

The rule itself — **training telemetry is unusable as a gate number**
— is untouched and, if anything, better supported: the proxy is now
known to fail in a second, independent way.

V28 CAPACITY VERDICT: FAIL — BEST-OF-4 0.670 (2026-08-25, prereg
`docs/proposals/V28_CAPACITY_2026-08-25.md` VERDICT section, configs
`configs/mario_1_1_v28_seed{0,1,2,3}.yaml`, launch commit `3fca666`,
receipts `runs/v28_capacity/gate/*.json`, 16 files — 4 seeds × 2
checkpoint classes × 2 eval seeds × 50 episodes). Full honest-protocol
scoring, identical to the v27 gate in every respect (cold entrance from
`runs/live_show/smb_4_4_micro/entrance_start.state`, greedy, sticky
0.25, jitter ±16, 50 eps × eval seeds {0,1} = 100 pooled episodes per
checkpoint, max-steps 1500, `--eval-rng` per-episode), two checkpoints
per seed (peak entrance-trailing-rate via `winners/best.pt`, and the
final iter-240 checkpoint) per the registration's fixed
artifact-selection rule: seed 0 pooled 0.450 (final 0.000), seed 1
pooled 0.230 (final 0.050), seed 2 pooled 0.370 (final 0.000), seed 3
pooled 0.670 (final 0.000). **Best-of-4 = 0.670** against a PASS bar of
≥0.80 and a FAIL bar of ≤0.767 — FAIL, and not adjacent to the
MARGINAL band at either end; no seed's better checkpoint reached the
banked control's own 0.767. Not VOID: V1 (machine diff shows only
`name`, `tile_hidden_dim: 96`, and the explicitly-written unchanged
`tile_trunk_dim: 32` differ from the v27 configs, all four seeds), V2
(`params=72039 (hidden=96, trunk/gru=32, features=712, actions=6)`
printed verbatim), V3/V4 (per-width forced-recycle sweep ran; `[redo]
ENABLED tau=0.025` in all four training logs, `[redo] disabled` in
none), V5 (`[backward] ENABLED: 785 states ... from
checkpoints/backward_states/1-1-v27`, all four), V6 (every seed walked
the ladder to tau=0 well before iter 150), and V7 (all 16 gate receipts
record the registered start-state and flags) were each re-verified
against the artifacts at adjudication time, not carried over from the
launch commit's assertion. Registered mechanism read #2 (assay re-run)
was correctly not triggered — the registration scopes it to "if PASS or
MARGINAL."

ADDENDUM V-4 (2026-08-27, learning-track audit
`docs/research/LEARNING_TRACK_AUDIT_2026-08-27.md`) — **the FAIL stands at
0.670 under a third, curse-free selector (ADDENDUM V-3). Three sentences
in the paragraph above are WITHDRAWN, and both campaigns must be restated
as SINGLE-variable arms.**

1. **"Identical to the v27 gate in every respect (… `--eval-rng`
   per-episode)" is FALSE.** All 16 v27 gate receipts record
   `eval_rng: shared-stream` / `eval_workers: 1`; all 16 v28 receipts
   record `per-episode` / 8. `V28_CAPACITY`'s seed-paired "Same protocol"
   table carries the same error. Measured, it is not a bias — 53/200 vs
   57/200 on matched weights — and the registered reading rule reads only
   training-log metrics, so the adjudication itself is uncontaminated. But
   the cross-cohort GATE-DELTA table (+0.410/−0.060/−0.160/+0.500) spans a
   harness change. `PEAK_INSTABILITY_FORENSICS_2026-08-25.md` §1.5 found
   this on 2026-08-25 and it never propagated here.
2. **"No seed's better checkpoint reached the banked control's own 0.767"
   is WITHDRAWN for v28.** The 0.767 bar had never been measured under the
   protocol it gates: it is 46/60 at eval seed 0 only, shared-stream, one
   worker. `V29_STABILITY` made the two-seed re-measurement an F0
   deliverable; F0 never ran it and V29 was withdrawn. Measured
   2026-08-27 on `backward_1_1_seed3_iter140.pt` under the canonical
   protocol: es0 **0.76** (reproducing the banked single-seed figure), es1
   **0.60**, pooled **0.68**. v28's 0.670 is statistically
   indistinguishable from a same-protocol control of 0.680. **The
   registered thresholds do NOT move** — that would be the goalpost move
   this ledger treats as a fabricated result — and the FAIL stands on the
   registered bar. What does not survive is the story told underneath it.
3. **V3/V4's "ReDo ENABLED in all four training logs" certified ARMING,
   not FIRING, and ReDo never fired in either campaign.** It logged
   `recycled 0 cum 0` on every one of ~2,000 per-iteration checks across
   all 8 v27+v28 runs. This upgrades from "never fired" to **"could not
   fire, knowably, before launch"**: the dormancy statistic normalizes
   post-activation magnitudes by the layer mean while `TilePolicyNetwork`
   LayerNorms immediately BEFORE the SiLU, holding the statistic near 1.
   The repo's own pre-launch sweep recycles zero units at every tau ≤ 0.20
   and first fires at tau = 0.25 — **ten times the registered 0.025** —
   and `isolate_tau0.35.log` was written 2 min 21 s before the 8-run
   budget started, then read as a fresh-net artifact. The pre-registered
   V7 armed-evidence gate evaluated every one of its conditions at
   tau = 0.5, twenty times the experimental value, and never required the
   REGISTERED operating point to be reachable: **that is the seventh
   vacuous gate on this ledger, same shape as the previous six.**

   Honest restatement: **v27 and v28 each tested ONE variable** (merged
   ladder / capacity), not two. The FAIL verdicts are untouched — neither
   depended on ReDo doing anything — but AMENDMENT 1's two-variable
   framing is withdrawn, as is v27's un-applied pre-registered FAIL caveat
   about a ~0-recycle run.

Newly shipped so this class is detectable rather than audited:
`scripts/check_mechanism_receipt.py` returns **VOID** (not FAIL) for any
armed mechanism whose own counter never moves for a whole run, and
distinguishes that from `UNAUDITABLE` — armed with no counter at all,
which is what `[hazard-mask] ARMED` runs are. Run on these receipts it
reports `redo INERT, peak 0 over 1000 observations` for v27 and
`backward FIRED` alongside it. `tests/test_mechanism_receipt.py` pins both
directions, including a positive control on the 1-2 campaign so a checker
that returned INERT unconditionally would fail.

The registered reading rule selects on the mechanism reads, not the
gate number. The falsifiable prediction, locked before any v28 compute
ran, requires that in ≥3 of 4 paired seeds BOTH read #1 (recovery-band
trailing rung-clear rate) AND read #3 (ladder-walk depth /
iters-to-entrance) move in the improving direction vs. that same seed's
v27 run. Both halves are computable — nothing in the conjunction was
lost to instrumentation — and both were recomputed from the raw
`[backward]` telemetry of all eight training logs independently of the
agents that first produced them, reproducing to the digit: seed 0
(#1 0.0286→0.0640, #3 29→25 iters), seed 1 (#1 0.0250→0.0606, #3 25→22),
seed 3 (#1 0.0271→0.0388, #3 24→23) all improve on both; seed 2 (#1
0.0222→0.0204, #3 24→29) regresses on both. **3 of 4 seeds satisfy the
conjunction**, selecting the reading rule's `FAIL/MARGINAL` ×
`improving, ≥3/4 seeds` row, whose registered verdict text is applied as
written: **capacity is a real, partial lever — 72k under-shot but the
direction supports "still capacity-constrained"; a further width step
(the pre-costed Candidate 2, `hidden_dim` 64→80 + `trunk_dim` 32→40) is
named as the natural v29 data point, "not a foregone conclusion."**
Stated plainly and at the strength the data supports: 50% more
parameters did not clear the bar and did not buy nothing either. Per
the registration's own capacity-only limitation, this FAIL is evidence
against capacity *under this exact recipe* at 72k — lr, rollout size,
and the 250-iter budget were held fixed to preserve the single-variable
claim, so a 1.50× weight space may simply be under-trained relative to
its capacity; it does not close the door on a wider net trained
differently.

Three caveats are recorded alongside that count rather than buried,
because the first would flip the selected row: (a) read #3's
entrance-rate-trajectory sub-metric — which the prediction does not
name — is ceiling-saturated in all 8 runs (peak 0.867–1.000, ±0.09 SE
off a 30-episode window) and reads flat in 3 of 4 pairs; requiring it
to move too drops the count from 3/4 to 1/4. The adjudication follows
the prediction's own wording (which names iters-to-entrance /
ladder-walk depth, 3/4 either way), and the lower-variance members of
that family agree with the named metric in every seed. (b) Reads #1 and
#3 are not independent votes — both are downstream of how readily the
policy clears rungs, so the conjunction is closer to one signal
measured twice than to two confirmations. (c) Seed 2's read #1 delta
(−0.0019 on N≈360–540 attempts) is inside the noise; "flat" is the
honest description, though flat is not improving so the count is 3/4
either way.

Seed-paired gate comparison (48k v27 → 72k v28, same protocol, same
selection rule, same ladder, same ReDo treatment, width the only
variable): seed 0 0.040→0.450 (+0.410), seed 1 0.290→0.230 (−0.060),
seed 2 0.530→0.370 (−0.160), seed 3 0.170→0.670 (+0.500); best-of-4
0.530→0.670 (+0.140). Both halves of that are stated because neither
is allowed to swallow the other: the headline moved a real +0.14 under
an identical 100-episode protocol, AND the per-seed deltas are MIXED —
two large gains, two moderate regressions. Best-of-4 takes the max over
seeds and is therefore structurally flattered by a 2-up/2-down field
that raises the max; it is the registered number (the same selection
freedom the banked 0.76 had) and it stands, but the honest description
of what 24k extra parameters bought is **higher across-seed variance
with the upside larger than the downside, not a uniform lift.** The two
seeds that gained at the gate are two of the three that improved on
both mechanism reads, and the seed that lost most at the gate is the
one that regressed on both — seed-level coherence between gate and
reads, which supports the dose-response story even under a failed gate.

ADDENDUM V-1 (2026-08-26, ledger audit) — **the FAIL headline survives,
but by a rescue this ledger never recorded, and the per-seed numbers
above are LOWER BOUNDS rather than capability.** Two documents landed
the same day as these entries and neither is cited anywhere in this
file. Both apply directly to the numbers above.

**Forward correction, 2026-09-08: "neither is cited anywhere in this
file" is false as written, and is narrowed to this entry.** Both
documents were already cited above this sentence in CLAIMS.md, with
quoted content rather than in passing:
`CHECKPOINT_SELECTION_DEFECT_2026-08-26.md` in ADDENDUM V-2
(2026-08-26), which quotes its rank-preservation point directly, and
`F0_CORRECTED_PEAK_LADDER_2026-08-26.md` in ADDENDUM V-3 (2026-08-27),
which quotes its headline against its own table. Line numbers below are
against the CLAIMS.md blob `0f8ae214` this correction was written on,
since later corrections shift them: the two citations sit at :2135 and
:2189, this sentence at :2363-2365. `git blame -L 2361,2365 CLAIMS.md`
and `git blame -L 2133,2136 CLAIMS.md` both return `5b9dab6f`
(2026-08-26), so this sentence and the first of those two citations
entered the file in the SAME commit and the "anywhere in this file"
half was already false for `CHECKPOINT_SELECTION_DEFECT` on the day it
was written; the second citation followed a day later in `5629181c`
(2026-08-27). What survives is the narrow claim, that neither document
was cited inside the V28 CAPACITY entry before the paragraphs below.
This corrects the citation premise only. The rescue this addendum
records, and every corrected per-seed number under it, are untouched.

*The selector is a demonstrated-defective instrument.*
`docs/research/CHECKPOINT_SELECTION_DEFECT_2026-08-26.md` shows that
`winners/best.pt`, selected by argmax over `entrance_trailing_rate`,
**under-selects in 4 of 4 runs tested — by 20-40 iterations and
+0.08..+0.21 at full honest protocol.** The cause is mechanical:
`entrance_trailing_rate` saturates at 0.867-1.000, where a 30-episode
window carries SE ≈ 0.09, so an argmax over ~25 draws is close to
arbitrary. Every per-seed number in this entry was scored at a
checkpoint that metric chose.

*The headline was independently re-derived and survives exactly.*
`docs/research/F0_CORRECTED_PEAK_LADDER_2026-08-26.md` re-scored **192
evaluations across every 10-iteration checkpoint of all four v28 runs**
and made the estimate selection-unbiased by split-sample — select on
one eval seed, score on the held-out other. It lands on **0.670**, the
recorded number, to the digit. **FAIL stands, and for a good reason.**
The defect and the rescue both belong in this ledger; until now the
headline rested on a proxy known to be broken with its defence
undocumented.

*The per-seed field is markedly tighter than recorded.* Corrected
ladder: **0.640 / 0.590 / 0.580 / 0.720** (max-over-24) and
**0.640 / 0.500 / 0.580 / 0.670** (split-sample, unbiased), against the
recorded 0.450 / 0.230 / 0.370 / 0.670. Under-selection hit 3 of 4
seeds by +0.19..+0.36 and hit the BEST seed (3) least. Consequences,
stated at the strength the correction supports:

- The phrase **"higher across-seed variance with the upside larger than
  the downside"** is WITHDRAWN as a property of 72k weights. Most of
  that variance is selector noise; the corrected field is tight.
- The **seed-paired delta table** (+0.410 / −0.060 / −0.160 / +0.500)
  and the **"seed-level coherence between gate and reads"** argument
  both ride on seed 2 being the gate loser at 0.370. Corrected, it is
  0.580. Both are WEAKENED; neither is re-derived here, because F0's
  own rule applies — *a re-scoring grid must be registered before
  re-scoring, or the correction inflates as badly as the original
  deflated.* A corrected seed-paired table requires a registered v27
  ladder that does not exist.
- **Mechanism reads #1 and #3 are UNAFFECTED.** Both were recomputed
  from raw `[backward]` telemetry and are independent of checkpoint
  selection. The dose-response finding stands as written.
- The direction is conservative everywhere it touches a banked
  artifact: a rate measured on a fixed sha256-pinned checkpoint can
  only be *understated* by a bad selector, never inflated.

SECONDARY FINDING, LEARNED ledger / architecture-training-dynamics
class (2026-08-25, same receipts as above) — peak instability
reproduces a THIRD time and more starkly than ever, and capacity does
not mitigate it: every v28 seed's final iter-240 checkpoint scored at
or near zero against a substantially non-zero peak — 0.450→0.000,
0.230→0.050, 0.370→0.000, 0.670→0.000. Three of four collapsed to
**exactly 0.000 over 100 pooled episodes** — an erasure, not a
degradation. Prior reproductions: post-hoc continued PPO (−74% over 200
iters) and v27's from-scratch 48k runs (0.04→0.02, 0.29→0.02,
0.53→0.00, 0.17→0.01). v28 is the starkest in absolute terms because
its peaks were the highest — the wider net fell further, not less far.
**Preserve-on-peak (`winners/best.pt`) is again the only reason this
experiment has a number at all**: scored on final checkpoints alone,
v28's best-of-4 would be **0.050**, not 0.670.
[ADDENDUM V-1b, 2026-08-26 ledger audit: this finding is **STRENGTHENED,
not weakened, by ADDENDUM V-1.** The iter-240 checkpoints carry no
selection at all, so the selector defect cannot reach them; and because
the true peaks are HIGHER than recorded, the measured collapse is
LARGER than stated, not smaller. One phrase to tighten: per
`CHECKPOINT_SELECTION_DEFECT_2026-08-26.md`, preserve-on-peak is
load-bearing and correct as a **FLOOR**, not as an optimum — it is why
there is a number, but it is not the best number available.]
Demonstrated now across
two parameter budgets, two delivery mechanisms, and three campaigns;
preserve-on-peak stays mandatory in every arm of this line and any
future registration scoring only a final checkpoint is mis-specified.

SECONDARY FINDING, mechanism-attribution class (2026-08-25, receipts
`runs/v28_capacity/mechanism_reads/read4_dormancy_recycle.{py,json}`,
parsed from all 8 real training logs) — ReDo was armed, correct, and
completely inert at BOTH widths. Across all 2,000 per-iteration checks
(8 runs × 250 iters, `check_every_iters=1`, zero skipped iterations,
zero `[redo] disabled` lines) the logged dormant-unit count was `0/64`
and `0/32` on every v27 iteration and `0/96` and `0/32` on every v28
iteration; cumulative recycles 0 for all eight runs; per-layer dormant
fraction max and mean 0.0 everywhere. The mechanism is not broken — the
forced-recycle sweeps fire correctly at both widths (v28: 0 recycles at
tau 0.15/0.20, 9 at 0.25, 6 then 13 at 0.30, finite `max_dlogit`
throughout) — the registered tau=0.025 simply sits far below anything
real 1-1 rollouts produce on a SiLU + pre-activation-LayerNorm net at
either width. Consequences stated at supportable strength: (i) v27's
FAIL text quotes the DR's claim that "ReDo mathematically guarantees
that all 48k parameters were active and non-dormant" — ReDo guaranteed
nothing of the kind, it never fired; what holds is the weaker statement
AMENDMENT 1's B2/B5 registered in advance for exactly this case, that
the dormancy confound never materialized and plasticity was
*measured-intact by the dormancy statistic*, not actively maintained.
The capacity verdict stands and the registration earns credit for
writing that caveat before the telemetry returned. (ii) ReDo cannot
explain any per-seed gate delta — it was equally inert in both arms.
(iii) The per-width isolated-event boundary (~6 units at tau 0.30 for
the 96-unit net vs. ~2 for v27's 64-unit net) is itself a real finding:
dormancy dynamics ARE width-sensitive, vindicating the decision to
re-measure rather than scale v27's "15" proportionally — even though
the soft-VOID trigger was never approached, no recycle event having
occurred.

[ADDENDUM R-1, 2026-08-27, `docs/research/REDO_ACTUALLY_FIRES_2026-08-27.md`
— **clause (i) above is STRENGTHENED and its remaining reassurance is
WITHDRAWN.** ReDo has now been executed for the first time and the
dormancy tail has been measured continuously (the gap the process
finding below names as (2) is closed). The registered fallback — that
plasticity was *measured-intact by the dormancy statistic* — survives
only in that literal form. It carried an implicit reassurance it cannot
support: the fc2 dormancy-score minimum settles at **0.079–0.127** once
training passes ~iter 5 and never approaches 0.025, so a zero at
tau=0.025 is equally consistent with a healthy trunk and a badly
degraded one. The statistic could not distinguish them. **Neither v27
nor v28 may be cited, in either direction, on the plasticity-loss
hypothesis** — now enforced by `scripts/redo_arm_gate.py`, which exits 2
with VOID on all eight banked logs. Both FAIL numerals stand;
`docs/proposals/V27_FRESH_RECOVERY_2026-08-24.md:526`'s "ReDo
mathematically guarantees that all 48k parameters were active" is void
as written.]

SECONDARY FINDING, process/instrumentation class — binding, not a
LEARNED, EXHIBITION, or FORGE result (2026-08-25, surfaced while
adjudicating the above) — four receipt/telemetry gaps, all fixable
before the next registration in this line. (1) The `[backward]`
telemetry line is NOT the number the winner selector reads:
`winners/best.json` for v27 seed 0 records
`entrance_trailing_rate=0.8667 @ iter 60` while that iteration's
printed line says `trailing 16/30=0.53`, because a second
`bwd_sched.record(...)` force-completion pass in `trainer.py` runs
after the line prints and before the winner-save block reads the
window. The log-derived peak is a LOWER BOUND on the selection metric;
both arms share the code path so seed-paired directions are unaffected,
but any future read treating the printed line as the selection metric
will be wrong. (2) No continuous dormancy-score trace exists — `redo.py`
logs only post-threshold counts, so "ReDo never fired" is established
but "how close did dormancy get to 0.025" is unanswerable from the
receipts, which is exactly the quantity that would say whether tau was
mis-calibrated slightly or by an order of magnitude. (3) The V1 receipt
named in the registration's receipts layout,
`runs/v28_capacity/config_diff.json`, was never written — V1 was
genuinely checked pre-launch (asserted in commit `3fca666`) and its
substance is re-verified above against configs git confirms unchanged
since, but a registered receipt path that is never written is a gap
even when the check itself was honest. (4) `warp_rate` has no field in
`eval_game.py`'s JSON output, though the PASS branch requires
`warp_rate 0.0`; it never bound here (gate FAILed; every clear shows
`max_gx` at the 3161 flagpole with `max_byte_seen: 0`), but a future
PASS in this family could not be scored against its own registered
condition as written.

**Forward correction, 2026-09-08: item (1) names an artifact this repo
can never carry, so here is the committed receipt that stands behind
it.** `winners/best.json` is not checkable at any commit:
`.gitignore:10-11` excludes `checkpoints/` and `checkpoints_*/`
wholesale, `git ls-files checkpoints/` returns zero files, and `git log
--all --diff-filter=A -- '*winners/best.json'` returns no commit that
ever added one. Both figures in the sentence are nevertheless readable
from a tracked artifact,
`runs/v28_capacity/mechanism_reads/read3_raw.json` (blob
`fdfc491d12bedc475bb68c17a86a0973fd9d78ce`): for seed 0 v27 it records
`authoritative_peak` 0.8666666666666667 at `authoritative_peak_iter`
60, and its `entrance_trailing_rate_series` entry for iter 60 carries
`trailing_succ` 16, `trailing_att` 30, `trailing_rate` 0.53. The first
of those two is a transcription, not an independent re-derivation:
`runs/v28_capacity/mechanism_reads/parse_read3.py:312-317` copies
`metric_value` and `source_iter` straight out of the sidecar. So the
0.8667 half rests on that committed transcription plus three tracked,
separately dated statements of the same figure (`MISTAKES.md:1411`,
`docs/research/LEARNING_TRACK_AUDIT_2026-08-27.md:472`,
`docs/proposals/V28_CAPACITY_2026-08-25.md:638`), never on the path the
sentence names. The 0.53 half is an independent read of committed
telemetry and needs no such qualifier. The item's conclusion does not
move: the log-derived peak is still a LOWER BOUND on the selection
metric, and the warning to any future read still holds.

**Forward correction, 2026-09-08: `MISTAKES.md:1411` has aged to
`MISTAKES.md:1429`, and it was right when written.** The paragraph above
landed in `2576fa6f` (2026-09-08 18:57:13 -0700), and at that commit, as
at `a63f1f0` and `b105f5d` before it, `git show <rev>:MISTAKES.md`
carries the sentence "`entrance_trailing_rate=0.8667`, because a
force-completion pass runs after the telemetry print and before the
winner block reads the window" at line 1411. `MISTAKES.md` is
newest-first, and three entries landed above that sentence afterwards:
`2370f97` (2026-09-08 19:47), `ac7761e` (2026-09-09 00:21) and
`2d1b29f` (2026-09-09 02:48), moving it to 1423 and then to 1429, where
it sits at HEAD `c77c477` (blob `d2a52dac`). At that blob, line 1411
reads "it could not have failed whatever tau the experiment actually
used", from the ReDo pre-registration entry, and `grep -c "0\.8667"
MISTAKES.md` returns 1, so the sentence has one home. The other two
citations in the same sentence hold at the lines named:
`docs/research/LEARNING_TRACK_AUDIT_2026-08-27.md:472` and
`docs/proposals/V28_CAPACITY_2026-08-25.md:638`. Nothing else in the
corrected paragraph moves: the count of tracked, separately dated
statements is still three, and the 0.8667 half still rests on a
committed transcription rather than on the path the item names. Any
`MISTAKES.md:<line>` pointer ages this way as that file grows at the
top; the sentence quoted here is the durable anchor.

## RYGAR R1 CAMPAIGN 2026-08-26 — EXHIBITION, verdict FAIL

Full write-up: `docs/research/RYGAR_CAMPAIGN_2026-08-26.md`. Tape and
its always-on guard: `docs/receipts/rygar/r1_tape_gx6242.json`,
`tests/test_rygar_r1_tape.py`.

**Ledger: EXHIBITION, without exception.** Every number below is
Go-Explore search output. No policy was trained for this game and no
honest-protocol evaluation (cold entrance, greedy, sticky p=0.25,
jitter ±16, 50 eps × 2 seeds = 100 pooled) was run. Nothing in this
campaign may be described with "the AI learned", "the AI plays", or
"the AI beat". Not one of the fourteen items overclaimed on this axis:
all fourteen returned `beat_prior_best: false` or had it corrected in
adjudication.

**Forward correction, 2026-09-08: the enumerated count is thirteen items,
not fourteen, and the over-count is inherited from the source write-up
rather than introduced here.**
`docs/research/RYGAR_CAMPAIGN_2026-08-26.md` (blob
`3a2c178f90582b196efa785c0c18fd68ea6d80e4`) heads its section 7 "The
fourteen items: what was tested and what came back" and then tabulates
exactly thirteen rows, reparsed from the committed file with a standalone
stdlib script: R1-01 through R1-08 and R1-10 through R1-14. R1-09 is
absent from the table, `git grep -c "R1-09" HEAD` exits 1 with no match
anywhere in the tree, and `git log --all -S"R1-09"` returns no commit in
any revision of the repo. The identifier was therefore never assigned and
never retired, so this is not attrition against a longer original list:
the section header and its summary line over-count their own table, and
CLAIMS.md transcribes that number faithfully. The substance of the
corrected sentence survives intact against the smaller denominator: not
one item on that table overclaimed on this axis, and every one of the
thirteen returned `beat_prior_best: false` or had it corrected in
adjudication. The EXHIBITION ledger, the R1 FAIL verdict, and every
measured figure below are untouched.

**Verdict: R1 FAIL** against a bar fixed before compute and not moved
afterwards. All four conditions were required.

| # | Condition | Bar | Measured | Verdict |
|---|---|---|---|---|
| 1 | DEPTH | ≥ 9,000 odometer x from power-on | 6,242 raw; **4,608 artifact-free** | **FAIL** |
| 2 | CLEAR PREDICATE | wired signal passing an anti-vacuity triple | none wired; R1-06 DECLINED | **FAIL** |
| 3 | REPRODUCIBILITY | 3/3 replay, ±16 px, alive at terminal | 6,242 / 6,242 / 6,242 | PASS |
| 4 | LIVENESS | no lives-0 run ≥ 3 observations | longest 2; histogram `{2: 55}` | PASS |

FAIL, not VOID: a real, live, deterministic tape was produced and
tested against every condition.

**The wall moved, and it moved before this campaign.** Verified
first-visit depth went **1,536 px → 4,608 px (3.0×)**, and 9.9× the
467 px scripted forward-hold probe. The lever was the ≥3-observation
death-blip debounce, not compute: real deaths pin the lives byte at 0
for 5,721–5,862 observations while transition blips are exactly 2 — a
~2,900× separation. Pre-debounce the search sat pinned at exactly
1,536 (the first door) for 45 minutes; post-debounce it reached 5,360
in six minutes. **This campaign itself did not move the frontier**: it
moved the raw instrument 5,893 → 6,242 and every pixel of that +349 is
ratchet. That is a plateau and is recorded as one.

**`solutions: 0` remains a compile-time constant for this profile** and
is evidence of nothing. `configs/rygar.yaml` ships `level_key: []` with
no `clear:` or `finale:`, so `is_clear` is `() > ()` — re-verified
False over 2,000 random RAM states, with every `solutions/` directory
empty. R1-06 DECLINED to arm a predicate it could not show would fail,
which is the correct call and the opposite of a vacuous gate.

**The campaign's real finding is an instrument defect** — the odometer
ratchet, recorded as ADDENDUM 3 on the odometer entry above.

**A fifth vacuous gate, found and struck.** R1-08 discriminated
loop-from-advance by asking whether `gx` ever *decreases* across a
revisit to the same room ordinal. Because the odometer re-anchors
instead of integrating at every transition, `gx` **cannot** decrease
across a revisit: the check returns REFUTED whether or not the loop
exists. Its own headline evidence — "room 219: 4672, 4736, 4791, 4855,
4910, 4974, 5029, 5089, 5148" — is the ratchet ladder read as
progress, and that conclusion propagated into R1-14's
`beat_prior_best`. Belongs in the anti-vacuity census. The working
non-vacuous replacement is in the receipts: cluster rendered frames at
fixed odometer milestones, with uninterrupted-segment milestones as the
control that proves the detector can say "different".

**The bar itself was denominated in a farmable quantity** — recorded so
it is not repeated, and NOT used to move a number retroactively. 27
door cycles bought 1,621 px (~60 px/cycle), so reaching 9,000 from
6,242 needs ~46 more cycles and no new ground. Any successor bar must
denominate depth in **first-visit territory**.

**Rooms reached: at least 3 visually distinct areas, counted by eye
from our own rendered frames.** ~~no instrument can count them~~ —
**that clause is WITHDRAWN 2026-08-26.** `odometer_scene` reads 0 cuts
across a tape that provably crosses 55 blackout transitions, because
`odo_fold_frame`'s blank branch returns before the scene-cut test — but
the pipeline carries a *second* counter, `odo_blank`, and edge-detected
into runs it reads **55/55 transitions and 3 areas** on the same tape,
agreeing with the eye. The correct scope of the original finding is
"`odometer_scene` cannot count them", not "no instrument can". Every
`rooms_reached: 1` reported during the campaign was still an inference
from an instrument that cannot fire.

**Negative results banked (the bulk of the campaign, all replay-
audited).** R1-01 budget sweep VOID (no arm reached its own cap, so the
variable never engaged). R1-03 cell resolution REFUTED on its
pre-registered metric — 10× the cells, `gx` flat in 19 of 24 runs.
R1-04 velocity-signed cells (the SMB 4-4 recipe) REFUTED on 2 seeds
*with mechanism*: the domination score is a pure function of `gx` for
this profile and never reads the spliced slot. R1-05 room-fingerprint
DECLINED with numbers. R1-10 `ODO_ALT`→`y` REFUTED by construction.
R1-11 self-refuted honestly: selection is not ignoring the frontier
(75.6% of selections land in the frontier band), it is blind to
remaining budget. R1-02 found the one real lever — hold-macros, +82%
px/step on a length-matched window — and it remains untested inside the
corridor that matters.

**R1-04's `--vsign-key` patch was NOT landed.** It is refuted by its
own A/B and it broke 72 tests in the shared checkout by reading
`self.vsign_key` on the progress-line path (a `SimpleNamespace` args
stub has no such attribute). The diff is preserved, tracked, at
`docs/receipts/rygar/vsign_key_REFUTED.patch` — not under gitignored
`runs/`, for the same reason the tape is not.

**Forward correction, 2026-09-08, the figure 72 has no receipt.** The
patch and its non-landing stand; the count does not. Every grep, hash
and line number in this correction is against the tree at commit
`97ca7b2`, the CLAIMS.md blob `cbc97c1`, and this file as it stood
before the correction was appended. `git grep -n "72 test"` over every
tracked file returns exactly one hit, the sentence above itself.
`git grep -n "vsign_key"` returns that sentence, the campaign index
line `docs/research/RYGAR_CAMPAIGN_2026-08-26.md:460` (which cites the
diff by path and carries no count), and the diff file. The sentence
entered the ledger in `3a36e60` (2026-08-26 21:50:44, the original R1
landing, identical to its off-ancestry twin `3b54f1b`), already reading
"broke 72 tests". That commit added seven files, none of them a test
log or a count file, and the diff itself was not yet tracked; it
arrives a minute later in `2466c88`. Thirty-nine revisions of this file
later, nothing behind the number has been added. Take 72 as a figure
the ledger has carried on its own word since the day it was written,
not as one this repo can produce.

**Forward correction, 2026-09-08, what the receipts do support.** The
diff is where the sentence says it is,
`docs/receipts/rygar/vsign_key_REFUTED.patch`, 104 lines, sha256
`7c0d37641d69dfe17371733e120ca768162a61610b0d75bd2b316bfa7ab8066c`.
Its second-to-last hunk adds `line["vsign_hist"] = dict(self._vsign_hist)`
under `if self.vsign_key:` inside the method that emits the progress
line, `Solver.progress_line` (`scripts/go_explore_solve.py:8944`; the
`"sps"` field the hunk sits beside is at :8980), so the site the
sentence names is the site the diff touches. The failure class is real
and receipted in this repo for a different attribute:
`docs/research/RYGAR_TRANSITIONS_2026-08-27.md:265-277` records a bare
`self.transit_deep_relax` producing 7 new `AttributeError` failures in
three named test files, because four test files carry duck-typed
`SimpleNamespace` Solver stand-ins, and it was fixed by reading the
attribute through `getattr(self, "transit_deep_relax", 0)`. The tree
still carries that hazard in code at
`scripts/go_explore_solve.py:8965-8974`, where a neighboring field is
read through `getattr` for "the duck-typed progress_line stand-ins in
the tests, which predate this attribute entirely". None of this yields
72: different attribute, different count, different R1 item. The
2026-08-26 shared checkout is not reconstructible from what is
committed, and no pytest run was made for this audit, so nothing here
recomputes the number.

**Forward correction, 2026-09-08, one term in the sentence above is
misplaced.** The object missing the attribute is a stand-in for the
solver, not for `args`. The diff sets `self.vsign_key =
bool(getattr(args, "vsign_key", False))` in `Solver.__init__`,
defaulted, so an args stub cannot raise there; the read that raises is
the bare `self.vsign_key` in `progress_line`, reached on a
`SimpleNamespace` that never ran `Solver.__init__`, the same shape as
the `transit_deep_relax` incident cited above. Read the parenthetical
as "a `SimpleNamespace` Solver stand-in has no such attribute". The
verdict is untouched: the patch is refuted by its own A/B, it was not
landed, and the diff stays tracked at the path the sentence gives.

**Why Rygar and not the other three**, re-measured at HEAD:

- **Rygar — PASS, SIGNAL SOUND — still advancing.** 116 distinct /
  range 0..467 over 138 live steps. The "138 live steps" is a property
  of the gate's scripted forward hold, not of the game: the solver's
  own lineages run 3,865–6,018 actions in one continuous life with zero
  terminal deaths. Cite 138 only as the probe's survival.
- **Contra — SIGNAL SOUND. The exclusion is WITHDRAWN** (corrected
  2026-08-26; defect fixed in `608c974`, see the ODO_BLANK section
  below). The original "SIGNAL UNUSABLE — only 20 distinct in 69 steps"
  rested on a broken inference: the gate computed its resolution
  finding on the window *after* D5 truncation, and **a 69-sample window
  cannot demonstrate a 32-distinct threshold**. That verdict measured
  how fast the scripted hold died, not the signal's resolution. At HEAD
  the fixed gate returns **INCONCLUSIVE** on the same hold (69 live
  steps, 20 distinct) and **PASS — SIGNAL SOUND** under `--probe
  random` (721 live steps, **346 distinct**, range 0..1063); composed
  across both probes Contra is **SIGNAL SOUND with zero faults**. The
  pair `{lo: 0x0065, hi: 0x0064}` is a sound 16-bit progress
  observable. Rygar's PASS is unaffected.
- **Kung Fu — SIGNAL UNUSABLE on both axes.** RAM byte `$0094`: 91
  distinct, 0..240, no paired high byte. Odometer: **1 distinct, range
  0..0 over 1,200 steps with OAM churn 628/1199** — the camera is
  provably static while the agent is provably moving. Fixed-screen
  fight class, same as Punch-Out; needs a fight-gate observable, not a
  scalar position repair.
- **Zelda — SIGNAL UNUSABLE and purity-blocked.** 25 distinct in 1,200
  steps, unpaired wrap, flat late; and its win chain came from a
  disassembly and is quarantined regardless of the gate.

**Kung Fu high-byte side quest — NEGATIVE, and a proof rather than a
failed search.** A paired high byte would have made Kung Fu a live
candidate; it does not exist. (i) The instrument was validated first:
on the Castlevania positive control it blind-nominated `$0041` at 14/16
wrap hits — exactly the pair shipped in `configs/castlevania.yaml`.
(ii) On Kung Fu it nominates `$006B` at 2/4; reproducing the hold, all
four "wraps" are 236→0 or 216→0 drops sitting on lives transitions —
**death-respawn resets, not wraps**. (iii) Zero wraps in live play at
three scales: 6 policies × 2 seeds (`hard_drops = 0` in all 12), 64
parallel stochastic episodes (0 crossings, max 164), and the project's
own 514,239-step receipt reaching `max_progress` 244 against
`random_baseline_max_progress` **244, identical** — search bought
nothing over random, the signature of a hard clamp. (iv) Handing
`assess()` a free *perfect* high byte still returns `passed=False`
("only 28 distinct values in 174 steps"), so **the high byte was never
the binding constraint** and `gate_flips = false` is a proof. (v) An
exhaustive 2048×2048 pair scan returns nothing real.

**Correction to the recorded reason for Kung Fu's failure.** The
"single byte wraps" premise is FALSE: `$0094` never wraps in live play.
It is a clamped screen-space coordinate that saturates at 236–244 and
resets to 0 only on death. The true instrument fault is **coarseness**
(28 distinct in a 174-step live window). Nobody should spend another
probe on the "cheap fix" of hunting its high byte.

**New defect — the gate is blind to auto-restarting ROMs.** Reported,
not fixed: changing a binding gate's truncation logic moves many
profiles' verdicts. Kung Fu's own gate run is post-death-tail
contaminated — 1,326 of 1,500 steps follow the first death — yet the
gate reports `dropped_tail_steps = 0`. **Reproduced at HEAD:** Contra
emits its `[D5]` truncation line; Kung Fu emits none and reports a full
"1200 steps". Root cause: `first_exhaustion_index` requires the
trailing quarter of the lives trace to be frozen at one value, but this
ROM **auto-restarts after GAME OVER** (3→2→1→0, then 0→3, then 3→0), so
that quarter holds `{0, 3}` and the detector returns `None`. The stasis
detector misses it independently because an auto-restarted attract game
is **busy, not frozen** (median churn 48 bytes/step). This is a **third
contamination class** beyond D5 (Arkanoid frozen-placeholder) and D1
(Ninja Gaiden blind lives byte), and it plausibly inflates the "28 of
45 profiles contaminated" count for any multi-life ROM that loops back
to attract. Cheap targeted fix: treat the FIRST death as the truncation
point whenever the lives byte later returns to a value ≥
`lives_at_start` — a restart can only be a new game, never continued
progress.

**Purity (Tier 3).** Every measurement above comes from hardware
surfaces — PPU scroll odometer, nametable VRAM, rendered frames, OAM,
render-line counts — plus each profile's own declared lives byte, on
its own start state. No disassembly, no RAM map, no walkthrough, no
recall of these titles.

---

## ODO_BLANK, THE COHORT, AND THE PROGRESS GATE 2026-08-26 — EXHIBITION

Full write-up: `docs/research/ODO_BLANK_AND_GATE_2026-08-26.md`. Rygar
refusal: `docs/receipts/rygar/clear_predicate_REFUTED.md`. Arming
policy: `scripts/scene_cut_arming.py`. Its two receipts:
`docs/receipts/clear_control/scene_cut_arming_2026-08-27.json` (the
configs as shipped) and `..._asfound_2026-08-27.json` (the 2026-08-26
arming as found — the evidence the disarm rests on).

**Ledger: EXHIBITION.** Every Rygar and Contra number in this section
is search output, scripted-hold probe output, or uniform-random rollout
output. No policy was trained for either game; no honest-protocol
evaluation was run for either. Nothing here may be described with "the
AI learned", "the AI plays", or "the AI beat".

**1. Rygar still has no clear predicate, and the blocker moved.** The
instrument objection is answered — `odo_blank`, edge-detected, reads
55/55 Rygar transitions and 3 areas on the banked R1 tape. The
predicate is still **REFUSED**, with numbers rather than a shrug: the
two predicates the instrument makes available fabricate **55** and
**28** wins on that same tape, where the honest count of new ground is
**2**. The decisive blocker is that **no Rygar clear has ever been
witnessed** — 71 of 71 `solutions/` directories empty, every one a
compile-time constant. A predicate with no witnessed positive can only
be shown *not* to fire, which is the exact shape of this week's four
vacuous gates. `configs/rygar.yaml` is unchanged (`level_key: []`, no
`clear`, no `finale`) and a test now guards that. **R1 condition 2
stays FAIL.** Step 1 of a real predicate is a witnessed positive,
blocked by the 4,608 px search wall — a *search* problem, not an
instrument problem.

**2. `odo_blank` is a transition counter for 20 of the 25 odometer-
cohort profiles.** Measured twice, independently, and **both counts are
20**: the 2026-08-26 survey at 3 × 4,000 steps per profile, and this
audit at 4 × 6,000. The membership differs by one swap and that is
reported rather than smoothed: dead in **both** are
`batman_the_video_game`, `double_dragon_ii`, `mega_man_3` and
`tetris_usa` (so 19 of 25 move it in both runs, 21 in at least one);
`ninja_gaiden` (0 → 3 runs) and `power_blade` (1 → 0) each moved in
exactly one and are marginal, not established either way. In
distinct-ROM terms, **19 of 24 games** (`metroid`/`metroid_roomfp`
share a ROM).

This matters because `clear_reachability` marks `coord` DEAD for the
whole cohort — verified for all 25 — which is what puts every one of
them at quorum UNREACHABLE. These games have never had a transition
signal that could fire.

Three usage constraints, all measured, none optional: **(a)**
edge-detect into runs — the raw counter reads 4,329 on the Rygar tape,
78× the true count of 55, because it counts blank *frames*; **(b)**
threshold on run LENGTH, calibrated per game from that game's own
rollouts — the raw counter takes the same branch for a death fade, a
boot fade and a door, so a bare "it moved" predicate fires on **every
death**. Measured over 18 rollouts, each confirmed to actually die:
death fade **14** blank frames (36/36), boot fade **9** (18/18), door
**78–79** (55/55), floor 40. That separation is **Rygar's**, not the
cohort's; **(c)** treat it as
**per-trajectory, not monotone** — `odo_blank` rides inside `OdoState`,
so a Go-Explore restore carries the saved value back in (measured 273 →
90). Under 12,036 restores the transition count held at 55 with zero
fabricated events; the error is always downward.

**3. The 2026-08-26 cohort arming (`27902e1`) is WITHDRAWN. All 23
profiles are disarmed.** That commit armed `scene_cut` off a survey
whose reproducer was never committed, and the arming was a judgement
rather than a measurement. Re-run as a measurement —
`scripts/scene_cut_arming.py`, 4 × 6,000 steps of each profile's own
mixed-random play, through that profile's own armed signal built from
the real YAML — **14 of the 23 armed gates fire on play that cleared
nothing**, worst `paperboy` 207, `ducktales_2` 113, `ghosts_n_goblins`
102, `gradius` 65. Every fire is a false positive and every one
survived the death veto.

**The general reason, which is the same one that refuses the Rygar
predicate.** The audit probe clears nothing, so its entire observed
`(d_scene, d_blank)` distribution is null. A gate at or below that null
fires on ordinary play — demonstrated above. A gate above it has no
evidence it can ever fire. An arm therefore needs a **witnessed
positive**: one blank run known to be a level transition, so a length
floor can be placed between it and the death population. Rygar has
exactly one (death fade 14 blank frames, door 78–79, floor 40) and is
served by its own instrument; **no other cohort profile has one**, which
the 2026-08-26 survey says itself in its own `scope_limit`. The clause
is in code (`C7_SEPARABILITY_WITNESSED`) with a register that can be
added to.

Disarming returns all 23 to quorum **UNREACHABLE / ceiling 0.75**, the
pre-`27902e1` state, verified profile by profile. The specific defects
review found are all real and are recorded per-profile in each config's
refusal: `kind: [fade]` armed on a blank channel measured at zero runs
(the evidence state `tetris_usa` was DECLINED for); a death veto over an
admitted `lives: 0` placeholder and over a byte this repo documents the
same day as a 0↔255 flicker artifact; gates at or below their own
measured null; and no roster-level test reading the real configs at all.

**A defect review did not find, measured here.** The death veto was not
guarding the blank channel in the first place on several profiles:
`SceneCutSignal`'s window is 240 observations while the veto's transient
is a handful, so a fade's blank movement sits in the rolling buffer long
after `dying` clears and lands in a non-vetoed window anyway. On
`megaman` the vetoed-out null is (0, 0) while the veto-independent null
is (2, 18) — its "residual 0" was a property of the veto, not the gate.

**Two receipts, deliberately.** With nothing armed, every residual
assertion iterates an empty set and passes for free — the exact vacuity
this campaign is about. So the evidence the disarm rests on is committed
too (`..._asfound_2026-08-27.json`), and a test fails rather than skips
if it goes missing.

**Scope correction to the `27902e1` claim.** "Eligibility only —
`is_clear()`/`solutions` byte-identical" is true of the **solver** and
false of the **offline harness**: `clear_detect.run_episode` builds the
shelf with no `mode` check, so all 23 moved UNREACHABLE → FIREABLE
there. That claim must be stated with its scope.

**4. Contra's exclusion is WITHDRAWN, and the correction is on the
record.** `progress_signal_gate.assess()` computed its resolution
finding on the post-truncation window; a 69-sample window cannot
demonstrate a 32-distinct threshold. Contra is **SIGNAL SOUND**
composed across both probes (721 live steps, 346 distinct, range
0..1063 under `--probe random`). Re-measured on the banked hold sweep,
**25 of 45** profiles have their assessed window truncated because the
probe ran off the end of live play, so this was never one game. (The
original finding put that count at 28; 25 is the number re-measured
here under the stated definition.)

**Contra's `gx 3072` wall is REAL as a position and BLIND as a
verdict**, and it is a *different code path* from the gate defect —
`go_explore_solve`'s archive-based `max_gx_in_max_area`, not `assess()`.
Evidence it is real: ~~the identical value appears in nine of ten
independently-run campaigns (2026-07-31 → 2026-08-11, materially
different strategies, millions of steps each, 280k–357k cells), 3,030
verbatim occurrences in `runs/`~~; `progress = hi<<8 | lo` verified
live, so `3072 = 12 × 256` exactly; and undirected play tops out near
1,063–1,075, so reaching it is earned. Evidence it is blind: `hi` at 12
with `lo` frozen at 0 is a **fixed-camera room**, and a scroll-derived
progress definition cannot see inside one. "Pinned at 3072" therefore
**cannot distinguish** "cannot get past the room" from "cannot see into
the room", and must never be quoted as a difficulty verdict on the
game.

> **AMENDED 2026-08-27 — the struck clause overstated the prior by
> about 2.5×, and the wall survives the deflation.** The count is
> exactly **2× double-counted** (3,030 = 1,508 `progress.jsonl` + 1,508
> tee'd `.log` twins + 14 JSON), the 1,508 lines are one-minute windows
> of a **running max** across processes rather than trials, **9 of 18
> runs are `--resume-archive` children of just 2 parents**, 8 of the 9
> fresh runs boot from the same single savestate, and **17 of 18 already
> read 3072 in their first 60-second window**. Restate as: **~8
> independent searches from 2 root states, all pinned at 3072 within 60
> seconds.** Still a real, reproduced wall — reproduced fresh at HEAD
> for the 2026-08-27 campaign — just far cheaper to have established
> than "20.7 h and 162 GB" implies. And the "blind" half is now
> **settled by measurement rather than inference**: the room is a
> screen-locked lethal arena, the agent is alive and in control inside
> it, and the camera does not move. See the CONTRA WALL section below.

**5. Contra is the recommended next campaign target over Rygar**, and
the reason is structural. Verified in code: Rygar's `_clear_mode` is
`None` and its quorum is **UNREACHABLE** (ceiling 0.75, `coord` DEAD),
so `solutions: 0` is a constant and evidence of nothing. Contra's
`_clear_mode` is `"confluence"` and its quorum is **FIREABLE** (ceiling
1.0 offline / **2.0 on the live hook the solver actually runs**,
`coord` ALIVE with transition evidence, because a 16-bit `{lo, hi}`
pair can express the backwards drop). Contra's `solutions: 0` is
therefore weak-but-real evidence rather than a constant. ~~Its gating
task is a **Finding-3-class audit of the confluence detector**~~ —
`configs/contra.yaml` documents it in-file as "UNTESTED — never
observed to fire on a genuine clear", so nine campaigns of
`solutions: 0` still cannot separate "never beaten" from "beaten and
not detected". That is a well-posed question. Rygar's is not yet
askable.

> **AMENDED 2026-08-27 — the gating task is REORDERED, and the audit
> was performed.** The audit ran (2026-08-27) and its answer is that
> **the detector cannot be audited until a clear exists**: with the
> measured `tally` null fire-rate of **1.00** (58/58 checks on
> death-terminated random play) fed to `clear_quorum`, the verdict
> flips **FIREABLE → UNREACHABLE**, ceiling 1 < required 2, `tally`
> **DEGENERATE**. The shipped 2-of-2 is a 1-of-1 `coord` vote wearing a
> corroborator's clothes, so **any Contra null from this hook is VOID,
> never a miss**. The gating task is therefore **reaching a stage
> boundary — a search problem, not a hook-tuning problem** — the same
> reordering that was the real result on Rygar. Until one clear exists,
> every "retune stride/window" instruction in `configs/contra.yaml` and
> `DETECTOR_REPAIR_2026-08-26.md` is unfalsifiable. See the CONTRA WALL
> section below.

**6. Progress gate: 7 of 45 verdicts changed, 0 of 45 `passed`
changed.** All seven `SIGNAL UNUSABLE → INCONCLUSIVE`, every one with a
live window under the 187-step floor: `batman_the_video_game` 9,
`blaster_master` 22, `bubble_bobble` 39, `ninja_gaiden_iii` 47,
`contra` 69, `contra_blank` 69, `megaman` 81. `MIN_ASSESSABLE_STEPS =
187` is **calibrated, not chosen** — the largest `steps_to_min_distinct`
over every roster profile whose signal does reach 32 distinct levels —
and documented as a lower bound. The floor gates only the failing
direction, so Rygar's 116-distinct-in-138-steps positive demonstration
still PASSES. Sensitivity shipped with the number (floor → changed):
32→2, 102→7, 187→7, 289→9, 600→12, 1200→13, with `passed` changed 0 at
every floor. Composed over both probes: 17 SOUND, 25 UNUSABLE, 1
INCONCLUSIVE, 2 INAPPLICABLE. Independently re-run at HEAD: all 45 rows
reproduce the banked receipt exactly, verdict and live-step count.

**Purity (Tier 3).** Every measurement above is a hardware surface —
PPU blank-fold counts, PPU scroll odometer, OAM, rendered frames,
render-line counts — plus each profile's own declared lives byte, on
its own start state. No disassembly, no RAM map, no walkthrough, no
recall of any title.

---

## CONTRA WALL 2026-08-27 — EXHIBITION, wall HELD, characterisation BANKED

Full write-up: `docs/research/CONTRA_WALL_2026-08-27.md`. **No tape is
preserved under `docs/receipts/` because no trajectory exceeded 3072** —
see "no tape" below.

**Ledger: EXHIBITION, without exception.** Every number in this section
is Go-Explore search output or instrument measurement. No policy was
trained for this game and no honest-protocol evaluation was run.
Nothing here may be described with "the AI learned", "the AI plays", or
"the AI beat". None of the eight attacks overclaimed on this axis: all
eight returned `beat_3072: false`.

**Emulator** `nes_core` sha256_16 `54366c20d32f71cc`. **ROM**
`roms/Contra (USA).nes` sha256 `26541a5550ee22deeb3d5484e4a96130219b58cff74d068fb1eb6567fa5e5519`.
**Start state** `roms/Contra (USA)_start.state.bin` sha256
`b99f9be8e0266f6dbe8ac71bc591b0deec08e66e7925707d265965a4aab922c3`.

**Forward correction, 2026-09-08, the emulator digest is build output
and nothing committed reproduces it.**
`src/training/run_manifest.py:92-97` computes `sha256_16` over the bytes
of the loaded extension module `nes_core.abi3.so`, so the value
identifies a binary this repo has never carried: `git ls-files` returns
no `.so` at any path, and no source-side pin, a hash of the `nes_core/`
crate or the commit it was built from, sits beside it to stand in for
one. Under a read-only, no-build check `54366c20d32f71cc` is therefore
not recomputable, and it stays UNCITED rather than wrong: `git grep
54366c20d32f71cc` at HEAD returns 17 matching lines across 12 tracked
files, four of them in this ledger and the rest under `docs/research/`
and `docs/receipts/`, including the committed receipt
`docs/receipts/rygar/r1_tape_gx6242.json`, with no variant anywhere. The
two hashes beside it are a different kind of claim and both reproduce.
Running `shasum -a 256` over the two files named above returns
`26541a5550ee22deeb3d5484e4a96130219b58cff74d068fb1eb6567fa5e5519` and
`b99f9be8e0266f6dbe8ac71bc591b0deec08e66e7925707d265965a4aab922c3`,
matching this paragraph's ROM and start-state lines exactly. Those two
files are excluded from the repo as well (`.gitignore:71`, `roms/*`),
but any holder of the same cartridge dump and start state can check
them, which is not true of a locally built shared object. What is owed
here is the source-side pin, recorded next to the binary digest.

### The verdict

**The wall HELD. Best verified gx 3072, against a prior of 3072.** Eight
attacks, each varying at least one of {cell definition, restart
distribution, action prior, maximised quantity}, ~1.3 M emulator steps
in mixed accounting units. All eight report `max_gx: 3072`,
`beat_3072: false`, alive at max, `tape_path: null`.

**No tape.** All 18 attack receipt JSONs — raw per-step traces included
— were scanned for any progress-keyed value above 3072: **all clean**.
Zero `BEAT3072_*` / `BREAKOUT_*` / `breakthrough` files exist on disk.
The extraordinary claim was never made, so no proportionate evidence is
owed and `docs/receipts/` correctly gains no Contra tape.

### What the wall physically is (the durable output)

Nine campaigns hit this number without anyone establishing what was
there. **`wall_class`: a screen-locked lethal arena behind an exact hard
camera stop.** Not a freeze, not a scripted input-dead window, not a
corpse, not a timer.

- **The camera stops exactly.** `$0064 = 12`, `$0065 = 0`, one value —
  in 300/300 sampled banked wall cells, all 14 held masks × 8 states,
  524,784 alive steps of a survival-only search, A8's 265,860 steps and
  A7's 285,672. The approach reads `$0064 = 11` with `$0065` sweeping
  178→255, so **3072 is ordinary carry from 3071**, not a wrap artifact.
- **The archive is an absorbing boundary.** Buckets 187–191 hold
  37/47/49/60/115 cells; bucket 192 holds **1,331** (8.2% of the
  archive), and nothing lies above it.

  **Forward correction, 2026-09-08, the record behind this histogram is
  prose, not data.** The counts come from
  `runs/play_one_well/contra/solve20/archive.pkl`, which no commit
  carries: `git check-ignore -v` resolves that path to `.gitignore:93`
  (`runs/`), and `git ls-files runs/play_one_well` returns zero rows. The
  only committed record of the six numbers is the write-up's own
  transcription at `docs/research/CONTRA_WALL_2026-08-27.md:69-79`, which
  prints the identical table (187: 37, 188: 47, 189: 49, 190: 60, 191:
  115, 192: 1331, against 16,298 cells) and names the same excluded pickle
  as its source, so this is one lineage restated rather than a second
  measurement. `CONTRA_LOCK2_2026-08-27.md:35,225,250,341` repeats 1,331
  from that same archive and adds nothing independent. Nothing under
  `docs/receipts/` holds the histogram: the only committed file whose name
  pairs this game with this wall,
  `docs/receipts/contra_wall_dossier_2026-07-31.md`, predates the campaign
  by 27 days and carries none of these numbers. What does check, from the
  numbers as printed: 1331/16298 is 8.1666 percent, which rounds to the
  8.2 percent above, and the five lower buckets sum to 308, so the
  terminal bucket holds more cells than all five beneath it together. That
  is arithmetic on the two counts, not evidence for either. Owed: a small
  JSON histogram under `docs/receipts/`.

- **The agent is ALIVE and IN CONTROL inside the lock.** 300/300 cells
  restore with `lives ≥ 1`. On an alive-only window the wall's input
  reach **equals or exceeds ordinary open-field play**: 93–317
  input-dependent RAM bytes / 4–95 OAM / 4–17 sprite slots, against an
  alive open-field positive control of 185 / 88 / 9 and a dead negative
  control of 8 / 0 / 0. **20–74 bytes per state are agent-LATCHED** —
  irreversible under some mask, never under NOOP (open-field 39, dead
  control 1).

  **Forward correction, 2026-09-08, committed prose only, and it is
  narrower there than here.** The per-state byte, OAM and sprite counts
  trace to `runs/contra_wall/A1` through `A8`, and `git ls-files
  runs/contra_wall` returns zero rows, so no commit carries the underlying
  measurement. The committed restatement is
  `docs/research/CONTRA_WALL_2026-08-27.md:88-100`, matching every figure
  in this bullet (300/300 restored alive, 93 to 317 RAM bytes, 4 to 95
  OAM, 4 to 17 sprite slots, controls 185 / 88 / 9 and 8 / 0 / 0, 20 to 74
  agent-latched bytes against open-field 39 and dead control 1) and adding
  one qualifier this sentence drops: that document scopes the input-reach
  range to 6 of 8 sampled wall states, not to all of them. Read with the
  qualifier, the differential stands as written. That document's own
  Receipts section is where the gap is plainest. Its line 582 lists the
  eight attacks' receipts as living under excluded `runs/`, and the one
  file it names as tracked in-repo,
  `runs/contra_wall/A4/probe_release_report.json`, is not tracked at HEAD
  and was never added in any commit (`git log --all --diff-filter=A` on
  that path returns nothing). Owed: the per-state measurement JSON,
  committed.

- **The two progress bytes are the exception: not input-dependent under
  any mask.**
- **Not a timer:** 486 consecutive alive steps (~32 s on one life) and
  524,784 cumulative alive steps moved nothing.

  **Forward correction, 2026-09-08.** Both step counts stand exactly as
  the counts in the bullet above stand.
  `docs/research/CONTRA_WALL_2026-08-27.md:106-108` carries 486
  consecutive alive steps, there stated as 1,944 frames, and 524,784
  cumulative alive steps, and `:202` repeats the cumulative figure. The
  search output behind both sits under excluded `runs/`, so the committed
  tree holds the assertion and not the measurement. Owed: a committed
  receipt.

- **Survival is the co-constraint.** Random play survives a median
  26–51 steps. A long safe window exists **only via a searched action
  sequence, never a fixed hold**. **2 of 8 hand-banked wall states are
  input-DEAD** (all 14 masks die at the identical step, 10 and 12) —
  already-committed fatal windows, reproduced independently by A6 at
  steps 9 and 11. Screen wall states for input-liveness before rooting.

  **Forward correction, 2026-09-08.** The median survival window and the
  two fatal-window step numbers are committed as prose and nowhere as
  data. `docs/research/CONTRA_WALL_2026-08-27.md:151-154` carries the 26
  to 51 step median, `:156-158` the 2 of 8 hand-banked states dying at the
  identical step under all 14 masks at steps 10 and 12, and `:160-161`
  A6's independent reproduction at steps 9 and 11. `git ls-files
  runs/contra_wall/A6` returns zero rows, so `A6_RECEIPT.json` and the two
  phase traces that document's Receipts list names are in no commit.
  Owed: a committed receipt.

**The caution that is the whole point: the dead negative control —
`lives == 0`, game-over animation — moves 766 RAM bytes, MORE than the
wall does.** Byte motion is not evidence of agency and must never be
reported as such. Every liveness claim above is a differential against
that control.

**Anti-vacuity, three reverts in code.** (1) Player-control check →
dead control drops to 2–8 / 0 / 0 / 1. (2) Camera check → alive
open-field control: `$0065` sweeps 0..255, the pair visits ~1,000
states. (3) Camera check under the *same* survival search, seeded 272 px
earlier (gx 2800): identical code and budget, it reports **238 distinct
camera states while alive**, sweeping (10,243) → (11,255) → (12,0) and
stopping there — independently re-deriving the stop point from the
other side. At the wall the same call returns a single state.

**Forward correction, 2026-09-08.** The 766-byte dead-control figure and
all three revert figures are committed only as the write-up's prose:
`docs/research/CONTRA_WALL_2026-08-27.md:128-132` for the 766 bytes,
`:138-140` for the player-control revert, `:141-142` for the `$0065` sweep
and the roughly 1,000 states, and `:143-147` for the 238 distinct camera
states and the (10,243) to (11,255) to (12,0) walk. The 238 recurs twice
further on in this ledger, in this section's 2026-08-27 amendment and
again in the CONTRA LOCK ROUTE A+B section, but both restate this same
seeded re-run rather than measuring it again, so that agreement is this
document with itself. The producing search output is under excluded
`runs/`. Owed: a committed receipt for the three revert arms.

### What was ruled out — the campaign's real contribution

From banked wall roots, at ~0.5–1 core-hour per arm:

- **No single held input** releases the camera (15 static masks across
  three attacks).
- **No rhythmic, mashed, lattice-swept, or iid-random pattern** (A3) —
  four action-prior families beyond the static masks.
- **No temporal action sequence found by latch-novelty search** (A8),
  including states with **73 of 74** candidate latched bytes flipped
  simultaneously while alive.
- **No single RAM byte behaves like a release counter** — nothing
  settles one-way under sustained fire against a matched fire-free
  control (A1), nothing accumulates one-way and NOOP-flat (A4), across
  all 2,046 non-progress bytes.
- **Destroying the tracked hardware does not release it** (A2, A6), and
  the "destroyed" reading is a transient multiplexing state, not a kill:
  HP refills within 1–2 steps once fire stops and 0/15 verified
  zero-hits sustain ≥20 zero steps under NOOP.
- **Enriching the cell key does not release it** — not the six
  autonomous zero-page cyclers (A5, which found 11,669 distinct
  augmented cells, **8.8× the un-augmented key**, so the axes are live),
  not entity-slot counters (A7), not raw boss HP (A2), not latch
  popcount (A8).

  **Forward correction, 2026-09-08.** A5's two numbers are committed only
  in the attack table at
  `docs/research/CONTRA_WALL_2026-08-27.md:178`, which carries the same A5
  label with 11,669 distinct augmented cells and the 8.8 multiple over the
  un-augmented key, against 23 roots and 168,768 steps. The file that
  table draws on, `runs/contra_wall/A5/SUMMARY.json`, is in no commit
  (`git ls-files runs/contra_wall/A5` returns zero rows). One naming
  point, so it is not read later as a contradiction:
  `CONTRA_LOCK2_2026-08-27.md:185` calls this same result Attack 6 under
  that document's own roster numbering, which is a different label for the
  same figures and not a different result. Owed: a committed receipt.

- **It cannot be waited out** — 524,784 cumulative alive steps.

**The limit of that claim, stated as plainly as the claim.** Five
attacks root from `solve20/archive.pkl`, three from the same session's
`head_wall_*.state`, one from both — and `solve20` is a single run from
the single shared savestate. **No attack ran a fresh from-power-on
search or reached the lock by another route.** What is established is
*"no escape from inside the lock, from banked roots of essentially one
lineage, under input-pattern / cell-key / kill-condition variation at
~0.5–1 core-hour each"*. That is **not** "the lock cannot be passed".
`attackable_by_search` is falsified for the **boundary-resident family**
only.

> **AMENDED 2026-08-27 — the one-lineage limitation is now LIFTED, and
> the wall survives.** Seven independent approaches (four fresh
> from-power-on searches with their own mints/priors/selection
> rules/seeds, two derived life variants, one independent falsifier)
> reach the identical wall: camera `{(12,0)}` across 238 input-live
> states × 14 masks, `px_max` 136, `beat_3072` false over 2,417,912
> worker-steps of fresh search. Approach demonstrably changes the
> arrival configuration (arm purity 0.920 vs chance 0.138, p = 0.0005)
> and the configuration is inert. See *CONTRA LOCK ROUTE A+B
> 2026-08-27* below.

### The clear hook cannot be validated yet, and the gating task is a stage boundary

**`detector_validatable: false`.** `clear_quorum(configs/contra.yaml)`
returns **FIREABLE, roster live, ceiling 2.0, required 2.0 — zero
slack**: ALIVE are `coord` (S_TRANSITION) and `tally` (S_CADENCE); DEAD
are `apu` (`clear.apu_weight = 0`) and all six shelf signals, wired but
unarmed because the profile declares no `solve.clear.signals` block.
`level_key(ram) == ()`, so `is_clear`'s opening test is `() > ()`,
**False always**.

**The critical amendment, measured not assumed.** `tally`'s null fire
rate is **1.00** — 58 of 58 detector checks across five random-play
episodes each terminated at the first `lives $0032` decrement, no
post-death tail (`coord` 0/58, `entity_wipe` 0/58). Fed back in,
`clear_quorum(..., null_rates={'tally': 1.0})` flips to **UNREACHABLE,
ceiling 1.0 < required 2.0, `tally` DEGENERATE** (1.00 ≥
`MAX_NULL_RATE` 0.05). **The shipped 2-of-2 is a 1-of-1 `coord` vote
wearing a corroborator's clothes**, and the hook's advertised safety
property — "only fires when BOTH agree, so an ordinary score tick or
scroll can't fake it" — is **vacuous for this profile**. **Any Contra
null from this hook is VOID, never a miss**: it must not enter a
hit-rate denominator and must never be cited as "searched and found
none".

**Forward correction, 2026-09-08, the measurement has one source and the
machinery it feeds has two.** The 58 of 58 count is committed only at
`docs/research/CONTRA_WALL_2026-08-27.md:413-416`, whose wording and
figures match this paragraph exactly. The second document carrying 58/58,
`docs/research/DR_NEVER_EXECUTED_2026-08-27.md:261-262`, names
`CONTRA_WALL_2026-08-27.md:415` as its own source inside the sentence that
states it, so the two are one lineage and not two. Nothing under
`docs/receipts/` holds the measurement: `git grep -l null_rate HEAD --
docs/receipts` returns three files, all under
`docs/receipts/clear_control/` and dated 2026-08-26, and in all three
every field of that name is `null`, unmeasured, with no mention of this
game anywhere in them. What is independently checkable, and checks, is the
machinery the number is fed to rather than the number itself.
`MAX_NULL_RATE = 0.05` is exact at `scripts/clear_reachability.py:403`;
the branch that turns a wired signal DEGENERATE at or above it, carrying
the reason string the write-up quotes, is at `:769-775`, with the
shelf-signal copy of the same test at `:747-754`; and the UNREACHABLE
return that reads the resulting ceiling against the bar, ending in the
VOID-not-a-miss sentence this paragraph restates, is at `:834-843`. That
confirms the flip follows from the measurement. It is not a receipt for
the five random-play runs that produced it. Owed: that measurement
receipt, committed.

**Correction to the recorded mechanism.**
`DETECTOR_REPAIR_2026-08-26.md` line 141 — "`tally` has no referent in
this game, so the 2-of-2 vote is unreachable at every stride and
window" — is **WRONG on its stated mechanism** and was itself an
unmeasured assertion about the title, the authored-semantics class
`MECHANISM_COVERAGE_MATRIX_2026-08-25.md` forbids in writing from the
day before. It reached the right ceiling (1) by the opposite mechanism:
`tally` does not fail to fire, it **fails to discriminate**.
`score_tally_windows` is address-free and finds any periodic
anti-correlated byte pair, so an animation counter serves; a
"timer→score conversion" was never its precondition.

**`coord` can fire, and has only ever fired falsely.** Positive control
(deliberately not death-terminated — a false-positive characterisation,
no progress claim): seeds 3/7/11, `coord` fires 12/80 checks in all
three, largest single-step drop 1061/1061/1079 against
`COORD_RESET_DROP_MIN = 300`. **Every observed joint fire is the
game-over/reset arc**, RAM-indistinguishable on these two signals from a
stage load; the lives-drop veto misses it because lives are flat at 0 by
then. That trigger is nevertheless unreachable through the live
pipeline: `Solver.start_lives` is fixed once at `seed()` (line 5561),
so `is_dead` latches permanently at the first life loss and `observe()`
returns "dead" before `is_clear`/`det.push` is reached.

**Witnessed Contra clears: ZERO, by four independent counts.** (a) 19
`solutions/` directories across 18 runs, all empty, 0 files, every tail
row `solutions: 0`; (b) no `sol_*` file matching contra anywhere in the
repo; (c) 772 rows of Contra PPO metrics — `vanilla_ppo_clears` max 0,
`success_rate` max 0, `max_screen` topping out at 10 of the wall's 12;
(d) `current_level $0030` and `boss_defeated $003B` read exactly 0
across 720 restored banked cells, 2,100 live scripted steps, four full
2-life game-over arcs and 13 screen-to-screen transitions — both
measured **non-vacuous**, neither ever witnessed to move.

> **THE GATING TASK IS REACHING A STAGE BOUNDARY, NOT TUNING A
> DETECTOR** — the same reordering that was the real result on Rygar.
> Produce ONE trajectory that survives past the fixed-camera section and
> crosses a stage transition. Until a clear exists the predicate can
> only ever be shown NOT to fire, and every "retune stride/window"
> instruction is unfalsifiable. Conditional sub-task once a clear is
> captured: derive `level_key` from `$0030` / `$003B`.

**`solutions: 0` for Contra is weak-but-real evidence** — the hook
*could* fire, unlike Rygar's UNREACHABLE-by-construction quorum — but
weak-but-real still **cannot separate "never beaten" from "beaten and
not detected"**, because the predicate has never returned a true
positive on any game.

### The wall is not an artifact of the cell definition — four ways

**No collapse** (1,331 distinct cells at the wall bucket in `solve20`,
6,190 in `r1_ortho`, 47,429 in `stage1_v4_localkk`). **Invariant to a 2×
key-resolution change** (`gx_bucket 8 / y_band 16` vs the defaults 16 /
32 — same 3072). **Invariant across four materially different key
compositions.** **Internal falsifier:** the one run whose key genuinely
did collapse — `stage1_baseline_collapsed_cells`, 13 cells over 1.3 M
records — walled at **2816, not 3072**. When the cell definition really
collapses in this codebase it produces a different and lower number.

**The missing axis was tested and is DEAD.** `player_x $0334` spans
25..136 with 99 distinct values across 400 banked wall cells; 40 roots ×
11 actions × 400 held steps, death-terminated, give `px_max = 136`
**exactly, every action, every root** (and 136 again without the
death-tail). In the scrolling region px caps at 128 — the scroll-lock
signature, self-validating the byte with no external map. The camera
stops **and the player stops**; there is no hidden forward gradient the
key was blind to.

### Defects found (secondary yield, all independent of the verdict)

1. **`max_gx_in_max_area` is a binary inside the lock, not a gradient.**
   `solve.area` is unset so `area()` returns literal 0, `max_area` pins
   at 0, and the metric degenerates to the global running max of
   `progress` — frozen at 3072 by construction. Stop grading this wall
   with a running max.
   **AMENDED 2026-08-27 — right defect, wrong mechanism.** Selection
   never reads `max_gx_in_max_area`; it is a *frontier tracker*. The
   count arm reads `best_score` and the deep-frontier arm (40% of picks
   at the default bias) reads only `key[-1]` and picks **uniformly**. At
   the wall `best_score = 3072 + (16 − hp)·2000` with `hp` itself a
   cell-key slot, so it carries zero information beyond the key and its
   one live axis is the transient typed-HP artifact. FIXED under
   `--lock-objective`; see *CONTRA LOCK ROUTE A+B 2026-08-27*.
2. **Five of eleven cell-key fields are structurally constant.** `area`,
   `sect`, `psig` (`room_id` is the constant `(0,)` with `level_key: []`
   and no `area`/`room_sig`, so `_transit` can never fire), `tb`, `kk`.
   That also kills the score's leading term — `score = sect*10000 + gx +
   score_bonus` — leaving gx plus the HP bonus as the only gradient.
   Anti-vacuity: 500 random RAM snapshots give contra 1 distinct
   `room_id`/`area`/`level_key`, against castlevania's 215 and kirby's
   220.
3. **A stage clear would be unrepresentable in the key and invisible in
   the headline.** `progress` hi is `$0064`, the profile's own
   `ram_mapping` calls it a within-stage screen counter that **resets
   each stage**, so an advance collapses gx toward 0, trips the loop-back
   rule, and archives at a low bucket indistinguishable from ordinary
   early-stage cells — while the running max simply does not move.
   **Fix before any post-wall run.**
4. **`score_bonus`'s kill incentive is erased mid-fight.** `_typed_hp`
   returns `sum(live) if live else self._bt_start`, so when no tracked
   type is currently multiplexed in, the bonus reads **exactly 0 —
   identical to "never engaged"**, which traces show happens routinely
   mid-fight. Fix: track a monotone kill count separately from the
   instantaneous HP sum.
5. **A lives-equality liveness gate is measurably insufficient here.**
   A7's first pass reported the camera apparently leaving the lock
   (`{(12,0), (0,0)}`); it built a tripwire, replayed the exact
   trajectory, and traced `(0,0)` to an archive-resumed cell whose
   `entry_lives` was already 0 — a game-over artifact invisible to
   `lives == entry_lives`, because the lives byte holds **flat** across
   the game-over screen. Every `(0,0)` sample had gx exactly 0, so
   `beat_3072` was never at risk, but the diversity metrics were
   contaminated. Pass 2 required `gx == 3072` at entry and every step,
   rejected 91 contaminated entries, and never saw `(0,0)` again. The
   contaminated pass was kept on disk. **Adopt the pattern repo-wide.**

### Corrections landed

- **WITHDRAWN — "NOOP/A/B/up+B/down/down+B all survive the full 400
  steps at the boundary" at `px == 136`.** It does not reproduce:
  **0 of 39** px==136 roots survive 400 NOOP steps (mean 31.7, median
  31, max 78), independently confirmed by A1 (0/183 reach even 120
  steps, forcing a mid-run control pivot NOOP → DOWN), A4 (0/173 survive
  300) and A7 (median 34). The long window lives at **px 55–63** —
  4 of 22 survive the full 400, mean 103.7, and A4's 6 usable roots all
  landed there independently. A real observation attached to the wrong
  sub-population; same class as the `px_max 249` figure below.
- **WITHDRAWN — `runs/play_one_well/contra/wave2_geometry.json`'s
  unattributed `upright_fire px_max: 249`.** Not reproducible with or
  without a post-death tail; its producing script is not in the repo.
- **WITHDRAWN — Contra's banked "162 distinct" odometer figure**, ~94%
  game-over animation.
- **Corrected in place:**
  `runs/contra_wall/A4/probe_release_report.json` carried two stale
  summary strings ("50 diverse banked wall roots"; anti-vacuity "at
  gx~2800") contradicting its own data block (`n_roots_usable: 6`,
  `prewall_gx: 1297`). The submitted narrative was accurate on both; the
  strings now match the data and the correction is recorded in the file.
- **Compute breach, self-reported by A2**: NW=8 pool lanes for ~8 min
  against a `--workers 3` instruction. Does not affect validity.
- **Do not trust cross-build trace replay for this game.** The
  2026-08-01 `traces.pkl` action traces do **not** replay on today's
  core — 16 of 16 wall traces max out at raw progress 1807–1815. Every
  state used in this campaign was minted fresh.

### Next

> **AMENDED 2026-08-27 — items (1) and the objective defect were both
> RUN, and both are CLOSED.** A fresh from-power-on search reaches the
> same wall from seven independent approaches, and a non-flat objective
> inside the lock makes selection genuinely discriminate among the wall
> states without moving the camera. See the *CONTRA LOCK ROUTE A+B
> 2026-08-27* section below; items (2)–(5) here are unchanged and item
> (2) is still outstanding.

Do not spend another probe on input-pattern variation at this boundary.
Ranked: (1) **reach the lock by another route** — a fresh from-power-on
search, since the single biggest weakness in the evidence is that every
attack rooted in one lineage from one savestate; (2) fix defects 3 and 4
above *before* any post-wall run, so a clear would be visible if one
happens; (3) adopt A7's liveness pattern repo-wide; (4) if revisited on
the release hypothesis, the untested residue is narrow and has no
candidate — a sequence-gated release outside A8's latch space, an
address outside the 2 KB CPU RAM window, or an enemy-type-specific
condition; (5) otherwise **re-shelve Contra with this receipt**. Saying
the wall is not attackable by the boundary-resident family is the
correct outcome, and it is recorded so nobody pays for it twice.

**Purity (Tier 3).** No disassembly, no RAM maps, no walkthroughs, no
recall of this title. Every byte's role — death-tail marker, animation
counter, projectile slot, vertical-state byte, input-active flag — was
inferred solely from its own measured time-series shape under our own
inputs, on this profile's own declared addresses and start state. The
screen description in the write-up is read off our own rendered frames.

---

## CONTRA LOCK ROUTE A+B 2026-08-27 — EXHIBITION, wall HELD, both open branches CLOSED

Full write-up: `docs/research/CONTRA_LOCK2_2026-08-27.md`. Predecessor:
`docs/research/CONTRA_WALL_2026-08-27.md` (commit `7d91d72`). **No tape
is preserved under `docs/receipts/` because no trajectory exceeded
3072.**

**Ledger: EXHIBITION, without exception.** Go-Explore search output and
instrument measurement only. No policy was trained for this game and no
honest-protocol evaluation was run. Nothing here may be described with
"the AI learned", "the AI plays", or "the AI beat".

**Emulator** `nes_core` sha256_16 `54366c20d32f71cc`. **ROM**
`roms/Contra (USA).nes` sha256 `26541a5550ee22deeb3d5484e4a96130219b58cff74d068fb1eb6567fa5e5519`.
**Start state** `roms/Contra (USA)_start.state.bin` sha256
`b99f9be8e0266f6dbe8ac71bc591b0deec08e66e7925707d265965a4aab922c3`.

### The verdict

**The wall HELD. Best verified gx 3072, against a prior of 3072.** Six
archives were scanned cell by cell — the ancestor plus all five this
campaign produced — and **none holds a cell above gx bucket 192**
(`runs/contra_lock2/_LANDING/land_verify.py`). `max_gx_in_max_area` reads
3072 on **all 87** progress lines the campaign emitted — counted from
`progress.jsonl` alone, because a naive grep returns 174: every run tees
each line to a `.log` twin, which is exactly the 2x double-count this
campaign's own predecessor had to deflate out of the prior "3,030
occurrences" figure. `progress_glitches: 0` everywhere, so the hampel
torn-read screen never dropped a sample and cannot be hiding an advance.

**Forward correction, 2026-09-08: the naive grep total is 173, not 174,
because one of the six runs has no `.log` twin.** Read on 2026-09-08 from
`runs/contra_lock2`, the same unversioned run tree this sentence counts,
`grep -rl max_gx_in_max_area runs/contra_lock2/` lists eleven files, not
the twelve a twin for every run would give: six `progress.jsonl` files
(14 + 22 + 28 + 12 + 10 + 1 = 87 occurrences) and five `.log` twins,
`B-O1/run1.log`, `B-O2/run.log`, `B-O3/run1.log`,
`B-O3/control_off/run1.log` and `B-O4/run1.log` (86 occurrences).
`B-O4/smoke` emitted a `progress.jsonl` and no twin, so its single line
is counted once rather than twice, and `grep -rIh max_gx_in_max_area
runs/contra_lock2/ | wc -l` over the whole tree returns 173. The 87 the
sentence rests on recomputes exactly, and the double-count it warns
about is real; only the doubled figure is off by one.

**Both branches the predecessor left explicitly open are now CLOSED.**

- **ROUTE A (approach) — CLOSED, by a third outcome its own decision rule
  did not anticipate.** Approach *does* determine the arrival
  configuration, reproducibly and strongly; the configuration is
  **inert**.
- **ROUTE B (the objective) — CLOSED as a diagnosis.** The named defect
  was real, is fixed, and **selection now demonstrably discriminates
  among the wall states**. The camera still did not move.

### Route A — the state changes, and it changes nothing

Six approaches (four fresh from-power-on searches with their own mints,
priors, selection rules and seeds; two derived life-count variants) plus
an independently designed 7th falsifier, against two prior-lineage
reference populations. **429 wall states collected.**

**The axis is live:** `$00AA` is constant within each arm and differs
between arms (16/19/16/0) at values present in **zero** of the 69
reference states all eight prior attacks used; steps-to-arrive bands do
not overlap (772–816 / 848–862 / 941–1050 / 1371–1520); latch capacity
ranges 122–255 across arms; 8 RAM bytes are within-arm constant and
across-arm different. NN arm purity **0.920** against chance 0.138,
permutation +133.6, **p = 0.0005**, with a sham half/half split of one arm
at **−3.2, p = 0.86** and an open-field-vs-wall positive control at
**+257.3**. Mints verified independent for the landing: six distinct RAM
images differing pairwise by **165–407 bytes**, distinct hashes, seeds,
burst lengths, priors and selection rules.

**And it buys nothing.** Camera `{(12,0)}` across all **238 input-live
states × 14 held masks**, every arm, no exception — while the same probe
gives 20–63 camera pairs on open-field controls. `px_max = 136` exactly
in all 8 populations. A matched pilot varying **only** the root
population gave the prior campaign's own single-lineage roots the
**largest** distinct-cell count of the four (LEGACY 20,436 vs C 19,988,
A 15,160, B 12,475) — fresh configurations open *less* search surface.
`beat_3072` false across **2,417,912 worker-steps** of fresh
from-power-on search and ~1.25 M alive steps at the lock. The 7th
approach reproduces it independently: fresh mint, UCB1-flavoured
selection, burst lengths {80,96,112}, **588,600 worker-steps, 573,950
alive steps, `max_gx_alive` exactly 3072 on every worker.**

**Route A's durable by-product: 45% of wall arrivals are input-DEAD**
(238/429 LIVE), five times the rate the prior 2-of-8 hand sample implied.
The screen is validated three ways on one code path — a dead control at
2 input-dependent bytes / 0 OAM, an open-field control at 6/8 LIVE
(median 442/120), and, strongest because the labels predate it, it flags
exactly `head_wall_0` and `head_wall_1`, the two the characterisation
found by hand, plus one the prior labelling did not separate. LIVE-vs-DEAD
separation is two orders of magnitude (475–588 bytes vs 2–5).
**Screen every root before use, and never gate liveness on
`lives == entry_lives` here** — it failed twice in this campaign alone.

**Anomaly resolved, not published as a result:** `B_coverage` roots read
px 137–144, above the supposedly universal 136, replicating across four
seeds and cold-restoring at progress 3072 with lives 2. **156 of 156 such
witnesses screen input-DEAD** (140 unresponsive, 16 fatal-window;
input-dependent RAM 0–4, OAM 0 — the dead control's own signature), with
median-alive counting down monotonically: one already-committed
commitment sampled a step further along each time. **Corrected statement:
`px_max = 136` holds for every input-LIVE state in every approach.**

### Route B — the defect was real, and the premise needed correcting

**CORRECTION to the predecessor's own framing.** Score at the wall is
**not flat**: it takes exactly **14 values, 3072 → 35072**. But
`best_score = 3072 + (16 − hp)·2000` where `hp` is itself a cell-key slot
— re-derived here and holding for **100% of wall cells in all six
archives** — so it carries **zero information beyond the key**, and the
one axis it expresses is the transient typed-HP multiplex artifact the
characterisation had already ruled out (and `best_score` ratchets, so a
cell that once caught a flicker keeps the elevated score forever).
Worse: **the deep-frontier arm, which does 40% of the picking at the
default `--deep-bias 0.4`, reads no score at all** and sampled the
2,079-cell top band **uniformly**. A score-only edit would therefore have
moved the count-arm weight by 3×10⁻⁵, been invisible to the deep arm, and
**tripped the abort clause while the actual defect went untested.** Route
B was implemented as two coupled edits under one flag: a merit comparator
in the domination test and a merit read in **both** arms.

**Why key enrichment had failed but objective change might not.** The key
controls RESOLUTION (how the budget is partitioned); the score controls
PREFERENCE (which partition gets it). Attack 6 raised resolution 8.8× and
proved the axes live, but under an indifferent preference more resolution
can only **dilute** — every new cell landed in the same uniform top band,
so the per-cell budget fell ~8.8× exactly where concentration was needed.
Key enrichment is structurally a spreading operator; the score is the only
mechanism here that can concentrate, and it had never been changed.

**Four objectives, all lexicographic `(gx, then merit)` with merit in
[0,1) so no merit can reorder two states of different gx:** LEX-YIELD
(B-O4, cell generativity as a burst root, free — it reads bookkeeping
`_assign()` already computed and threw away), LEX-SURVIVAL (B-O1,
squashed alive-in-lock steps), LEX-LATCH (B-O2, control-differenced latch
count against a **paired NOOP continuation on a private probe emulator**,
so a corpse cannot score), LEX-NOVELTY (B-O3, descriptor novelty held
**outside** the cell key so wall cardinality stays A/B-comparable with all
nine prior campaigns). All four: `max_gx` 3072 on every progress line.

### Selection DID discriminate — three independent ways

1. **Offline, on the real banked archive, shuffle-controlled.**
   20,000–30,000 real `select()` calls over the real 1,331 wall cells
   against two pre-registered thresholds (TV ≥ 0.20; top/bottom merit
   decile ≥ 3×). Measured TV 0.15–0.25, decile ratios **2.0×–8.4×**.
   The paired shuffle — same merit values, reassigned across the same
   keys, judged against the **fixed real-merit ordering** — collapses the
   decile ratio to **0.79–1.0×** every time. A TV-only check would have
   missed this: shuffling preserves the weight multiset, so `tv_shuffled`
   lands within a hair of `tv_real` (0.232 vs 0.245). **The decile ratio
   against a fixed ordering is the statistic that separates preference
   from re-weighted noise.**
2. **Distributionally, at the live operating point** (200k real `select()`
   calls, count arm, `--lock-weight 4.0`): inside the lock,
   corr(picks, merit) **0.688**, decile ratio 2.65×, lock share of picks
   0.097 → 0.181. **Outside** the lock, TV **0.0123** against a **0.0111**
   seed-to-seed noise floor — indistinguishable from noise.
3. **Receipt-level, the strongest, re-derived independently at landing**
   (`runs/contra_lock2/_LANDING/dom_check.py`). B-O1 and B-O2 resumed
   `solve20`, where the pre-change rule can only ratchet equal-score
   cells toward FEWER steps. Over the 16,298 cells each shares with the
   ancestor, their archives hold **1,176 and 1,118 equal-score
   replacements carrying MORE steps** — and **100% (1,176/1,176,
   1,118/1,118) sit at gx bucket 192, ZERO outside it.** The comparator
   provably ran live and provably touched nothing outside the lock. The
   statistic is **only defined for a resumed archive** — a fresh run
   shares keys by coincidence and was never domination-compared against
   the ancestor at all; the receipt says so in its own docstring so the
   number is not re-derived later and misread as a leak.

**The abort criterion did NOT fire.** The diagnosed defect was real and
is fixed.

**Inertness was mutated, not inspected** (six vacuous gates have shipped
here): forcing `in_lock_key` true fails 3 tests; dropping the `_in_lock`
check in **both** selection arms — the exact "not inert outside the lock"
defect — fails 4 including the leak probe; removing `observe()`'s mode
scoping fails 1; on B-O2's branch the same mutation fails 6. Forcing
`lock_armed` true fails only its own detector, **correctly**, because
off-safety rests on the `lock_mode == "off"` compare — disclosed by the
work that found it, not papered over. **One exactness caveat:** an armed
run at merit 0.0 is not byte-identical to off, because exact rejection
sampling needs a data-independent ceiling `Wmax = 1 + lock_weight`; what
is asserted and tested is that the **outcome distribution** stays uniform
(TV < 0.08). With the arm off, both arms are byte-identical to the
pre-change path over 400–500 picks including final RNG state.

### Is the lock a game gate or a search artifact?

**GAME GATE — strongly indicated, not proven.** A search artifact is a
failure of the searcher, and all three of its forms have now been tested
and failed: *cannot represent* (falsified four ways by the predecessor —
the one run whose key genuinely collapsed walled **lower**, at 2816),
*cannot reach* (falsified by Route A — seven approaches, provably
different configurations, same wall), and *cannot prefer* (falsified by
Route B — four merit axes, discrimination proved under control, camera
unmoved). **What it does NOT establish:** the runs were short
(~212 s / ~810 s / ~1,290 s genuinely armed), so "the right lever needing
an order of magnitude more armed compute" is unfunded rather than
excluded; four merits is not all merits; and "game gate" means *the
transition is not offered to this search under these conditions* — it is
**not** a claim about what the game contains, which would breach Tier-3
purity.

### Defects found and fixed in this landing

1. **`--lock-objective latch` was a dead choice that read as armed.** It
   parsed, printed `lock_mode: latch` with a non-zero `lock_cells`, and
   changed **not one draw** — 3,000 selections byte-identical to `off`.
   An operator would have read a null as "the objective did not help"
   when nothing ran. **The seventh vacuity, shipped inside the campaign
   whose brief holds the previous six.** Cause: B-O2's implementation is
   on unmerged branch `contra-lock-b-o2` while the shared flag family
   that landed on `main` carried only its *name*. Fixed: `latch` removed
   from the choices, plus `tests/test_lock_objective_roster.py`, a
   **behavioural** roster guard — every declared mode must change the
   pick stream AND leave a merit footprint `off` does not — whose
   non-vacuity direction is a test that runs both probes against a
   deliberately fabricated name and **requires them to come back inert**.
   Mutation-verified three ways, each run and restored: re-adding `latch`
   fails it with the exact diagnosis; a **half-wired** mode (present in
   `select()`, disabled in `observe()`) fails on the observation half
   alone — the case a selection-only probe would have passed; and
   reverting the lock guard itself fails 3 tests across the two sibling
   inertness files, independently reproducing the adjudicated result
   rather than citing it.
2. **`lock_armed_secs` was not armed seconds.** It was
   `round(now − _pin_time)` — time since the *frontier* moved, which
   accrues `--lock-pin-secs` before the objective steers anything. Two
   reports read it as armed time and overstated by **2.4–2.5×** (B-O3's
   "26.5 min armed" is ~21.5; B-O4's "512 s" is ~212). Fixed with a pure
   `lock_clocks()` returning both `lock_pinned_secs` and a true
   `lock_armed_secs`, cross-checked in test against `lock_armed()`, the
   predicate the arms actually gate on. Mutation-verified.

   **Forward correction, 2026-09-08.** The "2.4-2.5x" band above holds for
   the B-O4 example only. Both runs carry the same 300-second
   `--lock-pin-secs` offset, so the overstatement is `raw / (raw - 300)`,
   which shrinks toward 1 as the raw figure grows. B-O4 is
   `512 / 212 = 2.415`, inside the band. B-O3 is `1590 / 1290 = 1.233`,
   which is exactly the "26.5 min armed" against "~21.5" this sentence
   already names, and it is not inside the band. Receipts: the raw pre-fix
   `lock_armed_secs` values are on the last line of
   `runs/contra_lock2/B-O3/run1/progress.jsonl` (`"elapsed_s": 1629,
   "lock_armed_secs": 1590`) and of
   `runs/contra_lock2/B-O4/run1/progress.jsonl` (`"elapsed_s": 557,
   "lock_armed_secs": 512`). `runs/` is gitignored (`.gitignore:93`), so the
   corrected figures are carried in committed prose instead, in the run
   table at `docs/research/CONTRA_LOCK2_2026-08-27.md:201,204`, which gives
   B-O3 as 1,629 s with about 1,290 s armed and B-O4 as 557 s with about
   212 s armed. The same band is inherited verbatim at
   `docs/research/CONTRA_LOCK2_2026-08-27.md:417`, `MISTAKES.md:1555` and
   the `lock_clocks()` docstring at `scripts/go_explore_solve.py:3531`; this
   correction covers the ledger's copy. The defect, the fix and the
   mutation-verification in this item all stand.
3. **`--lock-weight`'s help text was wrong** — it claimed the deep arm
   ignores the value. That arm accepts with probability
   `(1 + W·merit)/(1 + W)`, so `W` sets its preference strength too.

### Corrections to the four attack reports

- **"Alive by construction because `observe()` resolves death first" is
  overstated.** Contra's `is_dead` is lives-only and that byte was
  measured holding flat through committed fatal windows. The alive claim
  rests on **tape replay and the differential screen**, not code
  ordering: **12 of 12** wall tapes (the three longest from each of the
  four runs, 1,254–1,507 actions) replay from the declared start state on
  a fresh 1-worker pool to gx **exactly 3072 with zero life losses**
  (`runs/contra_lock2/_LANDING/replay_check.py`), and a 14-mask × 32-step
  screen of 30 restored wall states gave 20/30 LIVE at 124–368
  input-dependent bytes against a same-lineage dead control at 2.
- **B-O3's "matched off control" is not matched** — the armed run also
  carried `--gate-opener enumerate --gate-pin-secs -1`. The gate never
  armed (`gate_armed: false` on all 28 lines, 0 injections), so the
  confound is small, but the pair must not be cited as matched.
- **The shipped `--lock-weight` default is 4.0**, not the 1.0 two reports
  state.
- **B-O2's resume failure was its own missing flag** — `solve20` *was*
  banked with `--kill-key` (`key_config.kk = 1`); the lineage guard fired
  correctly on the run's own omission.
- **B-O2's disclosed calibration caveat stands:** `--lock-latch-ceiling 96`
  saturates within 1–2 min of arming, so most of its window ran with less
  merit headroom than its offline test showed the mechanism has.
- **The design's trace-inflation risk materialised, mildly.** Under
  LEX-SURVIVAL the wall's max `best_steps` rose 1,297 → **1,507** (+16%),
  the ratchet inversion the design predicted. B-O2 1,326, B-O3 1,276,
  B-O4 1,314.

### REFUTED — the "everything is checkpoint continuation" side-finding

The 7th approach reported that *"every reached-gx-3072 claim in this whole
body of work is an archive/checkpoint-continuation result, not a single
unbroken life."* **Tested both halves; the generalisation does not hold.**
Its *own* concatenated tapes do die on replay (first life lost at step
73–116, gx capped 486–1266, its own receipt recording
`baseline_alive_at_wall: false`). The **solver's** do not: 24 of 24
adjudicated wall tapes, and 12 of 12 re-verified independently for this
landing, replay end to end from the declared start state to gx exactly
3072 with **zero life losses**. And it is not a property of the sample:
**all 7,954 wall traces across the four archives carry
`root_id: "entrance"`** — full single-session tapes, not chained
fragments. **The defect is in that
approach's own tape bookkeeping, not in the campaign's receipts.** Its
recommendation to screen roots before use is unaffected and stands.

### Unchanged from the predecessor

`solutions: 0` remains **VOID, never a miss**, on this profile —
`level_key: []` makes `is_clear` reduce to `() > ()`, and the shipped
2-of-2 clear vote is a 1-of-1 `coord` vote at a measured `tally` null fire
rate of 1.00 (58/58). It is recorded and never interpreted, and never
enters a denominator. The gating task is still **reaching a stage
boundary, not tuning a detector**.

### Next

1. **Do not fan out on approach** (Route A is closed) and **do not enrich
   the cell key** — it is a spreading operator and re-running it recreates
   attack 6's 8.8× dilution confound, which would make any future negative
   uninterpretable.
2. **The one funded-but-untried variable is armed compute, not another
   merit.** One long, pre-registered run of the objective with the best
   measured live merit dispersion (LEX-YIELD held 0.125–0.857 across 1,743
   wall cells for its whole armed window) at an order of magnitude more
   armed time and `--lock-band > 0`, with its abort stated in advance.
3. **Fix the metric before, not after** (still outstanding): wire
   `current_level $0030` / `boss_defeated $003B` into `solve:` and split a
   monotone kill count out of `score_bonus`.
4. **Reconcile or retire branch `contra-lock-b-o2`.** The roster test now
   prevents its *name* shipping without it.
5. **Otherwise, re-shelve Contra with this receipt.** Two named open
   branches closed for ~2 core-hours of search plus the landing.

**Purity (Tier 3).** No disassembly, no RAM maps, no walkthroughs, no
recall of this title. The lock predicate contains **no game constant**:
`in_lock_key` is `key[0] == max_sect and key[-5] == max_area and
key[-1] >= topgx − band` — every term a property of this run's own search
state, no address, no bucket number, no `3072` — so it means the same
thing on a different game, core build or session, and refuses to mean
anything on a run that has not reached a frontier. It self-disarms the
instant the frontier advances, because that is what resets `_pin_time`.

## RYGAR TRANSITION AXIS 2026-08-27 — EXHIBITION, wall HELD, mechanism LANDED

Full write-up: `docs/research/RYGAR_TRANSITIONS_2026-08-27.md`. Predecessors:
`docs/research/RYGAR_CAMPAIGN_2026-08-26.md`,
`docs/research/ODO_BLANK_AND_GATE_2026-08-26.md`,
`docs/receipts/rygar/clear_predicate_REFUTED.md`. **No tape is preserved
under `docs/receipts/` because no trajectory crossed a stage boundary.**

**Ledger: EXHIBITION, without exception.** Go-Explore search output and
instrument measurement only. No policy was trained for this game and no
honest-protocol evaluation was run. Nothing here may be described with
"the AI learned", "the AI plays", or "the AI beat".

**Emulator** `nes_core` sha256_16 `54366c20d32f71cc`. **ROM**
`roms/Rygar (USA).nes` sha256
`d87a7b3250eb8d6af3b725169a02dab492a10b92dcd03eb44ddce34e1124bbbf`.
**Start state** `roms/Rygar (USA)_start.state.bin` sha256
`9befb1cefd597130b1b3d80fbd77e9363cf8336b53da1542c2e6846b628f0971`.

**Forward correction, 2026-09-08, the emulator hash is not re-checkable from
this tree.** `sha256_16` is the first 16 hex characters of the sha256 of the
compiled `nes_core` extension module (`src/training/run_manifest.py:97`,
`scripts/go_explore_solve.py:200`), a build artifact rather than a committed
file. No `.so`, wheel or cached build from 2026-08-27 is archived anywhere in
the repo, so `54366c20d32f71cc` cannot be reproduced here without a pinned
rebuild at the build commit, which this audit did not run. Hashing the
extension currently present under `.venv` gives `83eae02ca5152764`; that
mismatch is expected and is not evidence against the figure, because `git log
f58b7ce..HEAD -- nes_core/` shows 15 further commits to `nes_core/` since the
build this campaign cites. What the receipts do support is that
`54366c20d32f71cc` is the identifier this campaign wrote at every site it
wrote one: `git grep -o 54366c20d32f71cc HEAD` returns 17 occurrences across
12 committed files under `CLAIMS.md`, `docs/research/` and `docs/receipts/`,
all internally consistent. The ROM and start-state hashes in the sentence
above were recomputed with `shasum -a 256` against the two files at the paths
given, and both match exactly.

### The verdict

**The wall HELD. Best verified 4,608 px, against a prior of 4,608 px.** No
stage boundary was crossed. The `($0014,$001C)` area key took **exactly
three values** — `(0,14)`, `(3,16)`, `(0,29)` — across every cell of every
archive this campaign produced, which are exactly the three the prior
room-graph corpus already held. **A fourth value was never observed** in
1,711,525 steps across seven runs and four root classes (~70 min, 2 workers
throughout, contended by a concurrent Contra workflow; 224–458 sps).

**The mechanism is the result.** Before this landing `room_id()` was the
**constant function `(0,)`** on this profile — re-verified at HEAD on three
disjoint RAM images — so `sect` was identically 0, and with it the leading
cell-key slot, the leading score term and the deep-arm filter. Every one of
the failed campaign's 14 hypotheses ranked candidates by `gx` alone. That is
now fixed: `solve.transit_source: blank_run` routes the transit test through
the calibrated blank-fold witness, and `sect` is a live variable.

### The axis is live, and correctly signed

- **It stratifies the archive.** Two independent cold runs put their
  `sect = 1` band at **exactly 1536–4608 px** — the first door and the
  artifact-free ceiling, reproduced to the pixel by an instrument never told
  either number. `best_score` reads 25,002 / 25,081 = `2 × 10000 + gx`.
- **It survives a real revert**, done in an isolated worktree at HEAD:
  8/8 ROM-free wiring tests fail with meaningful `AttributeError` /
  `SystemExit` / structural assertions; the score-site revert fails its 2
  structural tests. **Named limit:** at the default weight the reverted
  score literal computes an identical score, so the real-emulator score
  replay does **not** catch it — only the AST checks do.

  **Forward correction, 2026-09-08.** "8/8" is wrong. The write-up this
  section cites, `docs/research/RYGAR_TRANSITIONS_2026-08-27.md:142-143`,
  records `tests/test_transit_wiring.py` failing 15 of 15 with the ROM
  available and 14 of 15 without it, the single skip being the real-emulator
  replay; no "8/8" or "8 of 8" appears in that write-up or in either named
  predecessor. Recounted from the committed file rather than from that prose:
  `tests/test_transit_wiring.py` carries 14 `test_` functions, one of which,
  `test_a_pre_axis_archive_is_refused_and_says_how_many`, is parametrized
  `@pytest.mark.parametrize("arity", [7, 8])` and so is collected twice,
  giving 15 collected items, of which `class TestRealReplay` holds exactly
  one, leaving 14 collectible without the ROM. The file has not moved since
  it was written: `git log --oneline -- tests/test_transit_wiring.py` returns
  one commit, `c839e62`, dated 2026-08-27. Read this sentence as 14 of
  15 ROM-free, 15 of 15 with the ROM. The "2 structural tests" half of the
  sentence, and the named limit that follows it, are correct as written and
  match the same source lines.
- **Its absence is measured on the same steps.** On the banked R1 tape the
  blank-run witness banks **2** novel arrivals where the `room_id()`
  inequality it replaces banks **0**.
- **The value in `key[0]` is `novel`, never a raw count.** On that tape the
  three candidate numbers read **2 / 55 / 4,329**; only the first may enter
  a cell key. The score weight (10,000) is sized so one novel arrival
  outranks the verified frontier **plus** the entire measured ratchet.

### 4,608 is the number — decomposed, not asserted

All four deepest tapes were replayed on fresh pools with the solver's own
replay recipe and **reproduce their filed terminals exactly**, every one
**ALIVE** (longest debounced dead run **2** observations on all four — the
door-blip signature, never the `≥3` debounce, nowhere near a real death's
5,721+ pin). Cut at every area-key change, each tape is: **one** `+1,536` px
ridge traverse, **one** `+3,063..3,072` px corridor traverse (real ground
tops out at **4,608**), then an alternation of **zero-gain** visits to
`(0,29)` and **+55..+64 px** re-anchor blips in `(3,16)`, forever.
**`(0,29)` banked exactly zero pixels in 83 of 83 visits.** The ratchet
totals 4,964 px across the four tapes.

The smoking gun: `far_arrival1_obs2682.state` and `far_arrival2_obs2820.state`
stand **in the same room** and their odometers read **4,608** and **9,280**.
Above 4,608, raw x is not a position on this profile. **Cite 4,608. Never
6,242, never 7,029, never 9,344.**

### The wall

**Routing blindness is REFUTED.** The search now has a transition
dimension, uses it in key, score and selection, and it works — it re-derived
both known doors from cold, to the pixel, in under two minutes, twice. The
frontier still did not move. "The solver could not tell a door from walking"
is no longer available as an explanation.

**The room-graph work's pre-registered falsifier FIRED.** Its rule: a
bounded, death-terminated search from inside `(0,29)` scoring on anything
except odometer x that still finds no fourth area makes `(0,29)` a dead end.
R1/R2/X1 are the strict form — three independently written harnesses, three
non-x selection rules, **359,829 steps, zero fourth areas**, with 149
debounced deaths in R1 alone proving the death path live. D3/run2 is the
loose form (transition-led solver, `gx` still the tiebreak): 274,454 further
steps, also zero. **By its own rule, `(0,29)` is a dead end**; the next
target is a mid-corridor exit.

**Two things are NOT excluded and may not be dropped.** (1) The area key may
be too coarse: `$0014/$001C` take three values in 38,650 cells plus 1.7M
fresh steps, and X1's nametable-hash probe **saturated its 64-hash cap in
both areas within ~20 s**, so it neither confirms nor refutes the concern.
(2) Budget: 1.71M steps is small beside the 232,548 restarts already spent
inside `(0,29)`. Subject to those, the wall is what the campaign originally
classed it — **skill and survival on a route the search can now see**.

**The one live cost of the axis working:** `deep` is a hard `key[0] ==
max_sect` filter, so the instant a cold run reaches `sect = 2` the whole
deep pool becomes cells inside `(0,29)`, where `dx = 0` by construction.
Both cold runs spent ~90% of their budget pinned there.
`--transit-deep-relax` exists for exactly this and **was never exercised on
a clean cold run** — D1 ran at the default 0, and D2, the only run that
passed `--transit-deep-relax 2`, was a contaminated resume whose `max_sect`
never left 1.

### Defects found

- **The `seen` carry is not optional on resume — FIXED.** D2 resumed a
  pre-axis archive: **493 of 1,647 trace records are 7-tuples** with no
  occupied-area set, so restored lineages started empty and re-banked rooms
  they had already occupied — **9 cells at `sect ≥ 1` whose arriving area
  key is the START area**. Error direction is **fabrication**, and `psig`
  cannot backfill it (legacy Rygar records carry `psig == ()`), so
  `check_transit_resume` now refuses such a resume outright, no override.
  Anti-vacuity verified by revert; one test replays the real D2 archive and
  asserts `493 of 1647`.

  **Forward correction, 2026-09-08.** The source writes this as an exact
  equality, `sect = 1`, not `sect >= 1`
  (`docs/research/RYGAR_TRANSITIONS_2026-08-27.md:245-246`, which also gives
  the arriving area key as `(0,14)`). The two phrasings pick out the same 9
  cells on this dataset, because D2's `max_sect` never left 1 (same source at
  lines 249 and 370, and the paragraph closing the section above), so `sect`
  could take only 0 or 1 here. Nothing about the defect, its direction or its
  fix changes; `sect = 1` is the figure to quote.
- **A bare attribute broke seven pre-existing tests — FIXED.** The deep-arm
  filter's `self.transit_deep_relax` raised `AttributeError` against the
  duck-typed Solver stand-ins in **four** test files; only one had been
  updated. Moved to `getattr(..., 0)`, the form the score site already uses.
- **`_sel_lowl_band24` is dead code — RECORDED, not fixed.** `deep` is
  filtered to `key[0] == max_sect`, so `lowl` is `deep` identically and the
  70%-of-the-time branch in `select()` samples the same list as its
  else-branch. **Any claim that the solver "already prefers lower-transit
  cells" is false** and must not be relied on as a safety valve.

### The predicate question is still not answerable

**No predicate was minted and none should be.** `configs/rygar.yaml` still
carries `level_key: []` with no clear and no finale, and its guarding test
is green. Both naive candidates still fabricate wins on Rygar's own deepest
tape — "a transition happened" fires 55 times, a level_key on the
blind-discovered area byte fires 28 and latches TRUE on 83% of observations.
`solutions: 0` on this profile is a compile-time constant, **evidence of
nothing**, never a miss, never in a denominator. The gating task is
unchanged: **one trajectory that crosses a stage boundary.**

### Corrections

- The failed campaign's "no instrument in the pipeline can count rooms" is
  **scoped, not withdrawn** — one could, and the pipeline now does. Its
  frontier conclusion (4,608 px) **stands**, and now stands against a
  room-aware search too.
- **D2's filed `novel_transitions: 0` understates its own instrument** — its
  tape banks 2. The conclusion ("no corpus-novel fourth area") was right;
  the field was wrong.
- **X1's prose calls its 4,608 root reading "an independent reproduction of
  the ceiling".** It is not — the sibling root in the same room reads 9,280.
  X1's JSON records both honestly; the narrative inference does not hold.
- **R1, R2 and X1 banked no replayable tape.** Recorded as a receipt gap.
- `docs/research/ROOM_GRAPH_LEVERAGE_2026-08-27.md` never existed; four
  source files referenced it and now point at this campaign's write-up.

  **Forward correction, 2026-09-08: the four files are never itemized, and
  four is the count of files pointing at the write-up today, not a count git
  can confirm ever pointed at the name that never existed.** At HEAD
  `97ca7b2`, `grep -rl ROOM_GRAPH_LEVERAGE .` over the whole working tree,
  untracked files included, returns two paths: this ledger and
  `docs/research/RYGAR_TRANSITIONS_2026-08-27.md`, whose own line 392 repeats
  the same unitemized count. `git log --all -S"ROOM_GRAPH_LEVERAGE"` returns
  exactly one commit, `c839e62`, 2026-08-27T13:02:26-07:00, which is the
  commit that writes both this bullet and that line; `git show --stat c839e62`
  touches ten files and adds the string, so no file appears in it as a
  before-and-after pair losing a citation to the dead name, and
  `git grep -li room_graph_leverage c839e62^` returns nothing. The
  "referenced it" half is therefore not checkable by any path git holds. The
  count of four does have a candidate receipt. At both `c839e62` and HEAD,
  `git grep -l RYGAR_TRANSITIONS_2026-08-27` returns five paths, none of them
  the write-up itself, and four of the five are source files rather than this
  ledger:
  `configs/rygar.yaml:109`, `scripts/go_explore_solve.py:2432`, `:4166` and
  `:6618`, `tests/test_transit_score_wiring.py:10`, and
  `tests/test_transit_wiring.py:12` and `:226`. Read the four as those four
  files, which is what "all four now point here" resolves to today, and read
  "referenced it" as a statement about the working tree before the single
  commit, which git never recorded. No frontier figure and no room-axis
  verdict in this section depends on the count.

### Next

1. **Run the relax arm** — one cold run at `--transit-deep-relax 1..2`,
   pre-registered. The one knob the design specified and the campaign never
   got a clean run of; ~15 minutes.
2. **Adjudicate the area key** before spending more compute on the null —
   an unsaturating masked nametable hash beside the area key. Do not gate on
   it until calibrated.
3. **Move the target to a mid-corridor exit**, which needs a loadable
   mid-corridor savestate that does not exist yet.
4. **Bank a tape from every falsifier search**, including the nulls.
5. Otherwise **re-shelve Rygar with this receipt**. The expensive question —
   is the solver blind to rooms? — is closed.

**Purity (Tier 3).** Every observable is a hardware surface (2 KB CPU RAM as
an opaque array, the PPU scroll odometer, the PPU blank-fold counter) or a
byte this profile already declared by blind statistical search over its own
rollouts. No disassembly, no RAM map, no walkthrough, no recall of this
title. `solve.area_key` is a config field **distinct from** `solve.level_key`
so no code path can promote a search-derived byte into a clear predicate.

## DR NEVER-EXECUTED AUDIT 2026-08-27 — three standing verdicts re-scoped

Full write-up: `docs/research/DR_NEVER_EXECUTED_2026-08-27.md`. Ten Deep
Research rounds mined against the repo's code (not its prose), 51 prescriptions
extracted, 17 un-executed. **The corpus is mostly clean** — 34 of 51
prescriptions landed or were properly declined, and two rounds
(`audit5_v12r_online_paradigm`, `v26_gru_learning_failure`) came back with zero
gaps. `audit5` is the positive control: all four of its prescribed mechanisms
are certified FIRED by `scripts/check_mechanism_receipt.py`, at the DR's own
kill thresholds.

Four verdicts are affected. **No banked headline number is retracted here.**
Every correction below is one of scope, instrumentation, or framing.

### 1. OPTIONS MECHANISM FAIL — re-scoped, not retracted

The number stands: control 8/100 vs treatment 0/100 (`runs/options/verdict.json`,
`docs/research/OPTIONS_NEGATIVE_2026-08-23.md`). The treatment fired loudly and
the write-up is honestly scoped to what ran. **What does not stand is what the
registration says was running.** `docs/proposals/OPTIONS_PREREG_2026-08-22.md`
lists four adopted mechanics; three were absent from the production path:

- **Semi-MDP GAE.** `src/training/smdp_gae.py` implements the prescribed
  formulas and passes `tests/test_smdp_gae.py`. **Nothing else in the repo
  imports it.** `ppo_updater.py:153` calls `batched_gae` with an identical
  argument list whether `commitment_options` is on or off. Integration commit
  `b52b0b1` argues the substitution in its message; that reasoning never reached
  the registration, and it is conditioned on a dense value stream that does not
  exist in training (next bullet).
- **Dense critic auxiliary.** `ppo_updater.py:374` builds one permutation over
  `valid_indices` and drives the whole minibatch loop from it. Under
  `commitment_options`, `valid_buf[t,i] = not _commit_held_buf[t,i]`, so held
  rows never enter a value-loss gradient — while their rollout-time critic
  outputs are injected into every k≥2 advantage as bootstrap targets.
- **Eval-argmax overcommitment mitigation.** The registration's stand-in ("the
  KL-anchor already standing in the campaign machinery") is false by the code:
  `ppo_clip_eps` is a single global with no duration-conditional branch,
  `CommitmentPolicy.pair_actor` is one flat 18-way `nn.Linear` rather than a
  factorized `(a,k)` head, and no KL term on the duration marginal exists.

At λ<1 the two estimators are not equivalent — each held-state critic value
enters a decision's advantage with coefficient `γ(1−λ)(γλ)^(i−1)`, identically
zero in the semi-MDP form and non-zero only for k≥2. That biases exactly the
quantity the experiment adjudicated, in a run that failed **by duration
overcommitment** (k=4 in 93.6% of states).

**Corrected reading:** this was a test of *fixed-duration, open-loop,
unprotected* commitment options under a per-step advantage estimator and an
untrained held-state critic. It is not a test of temporal abstraction. The v23
Castlevania options dependency inherits a FAIL from an experiment that did not
run the prescribed mechanism. `docs/research/ZELDA_VISION_AGENT_AUDIT_2026-08-25.md:166`
names `smdp_gae.py` as part of what "FAILED its gate" — it credits an orphaned
module with a failure it was never present for, and should be corrected.

### 2. "REAL CAPABILITY WALL at gx ~2674–2872" — under-instrumented

`docs/research/B5_PREREG_2026-08-08.md:414` (RUN 3 FINAL VERDICT, 2026-08-10),
never retracted. Its designated discriminator was never computed.

`plans/v15_d1_backward_curricula_verdicts.md:381` is an explicit **ADOPT** of
four offline instruments, naming advantage variance `V_adv = E_s[Var_a(Â)]`
first. Three were built into `scripts/score_banked_iterates.py` (top-two margin,
dormant fraction, effective rank) and a fifth — parameter drift — was
substituted in, which is why the omission went unnoticed. **`V_adv` was never
implemented** (repo-wide grep: one unrelated local in `kernel_adversary.py:209`).

**Forward correction, 2026-09-08: the repo cites this external bullet at two
different line numbers, and the majority of its own citations read 382, not
381.** `plans/` is the private DR corpus outside this repo
(`git ls-files | grep '^plans/'` returns nothing; the convention is recorded
at `docs/research/VADV_B5_2026-08-27.md:35-37`), so `:381` cannot be checked
against the file it names. It can be checked against the repo's own record of
the same bullet, and that record splits three to two. Three read 382:
`docs/research/B5_PREREG_2026-08-08.md:469` (Addendum 5),
`docs/research/VADV_B5_2026-08-27.md:125`, and `MISTAKES.md:1123`. Two read
381: this sentence and `docs/research/DR_NEVER_EXECUTED_2026-08-27.md:212`.
Both readings were written the same day, 1h43m apart, by two commits.
`bef56b2`, 2026-08-27T18:35:21-07:00, is the only commit that ever wrote
`:381` for this path, and `e09a220`, 2026-08-27T20:18:15-07:00, is the only
one that ever wrote "line 382"; `git show --stat e09a220` shows that same
commit also edited `CLAIMS.md`, so 382 was written into three files by the
commit that touched this one, without reconciling the number it inherited.
The citation-drift note at the tail of Addendum 5 does not cover this: it is
scoped to line numbers inside `B5_PREREG_2026-08-08.md` itself and never
names `v15_d1_backward_curricula_verdicts.md`. Nothing readable in this repo
settles which line number is right, and nothing in this section turns on it.
All five citations assert the same substance, that `V_adv` was adopted in
that bullet and never built.

The 0/717 entrance-success count over 249 iterations is the symptom, and **both
competing hypotheses predict it.** The same verdicts file (line 13) names the
alternative: *"the advance gate is reachability-based while the reward is
progress-based, so a progress-flat bottleneck is a mis-specification, not a
capability wall."* `V_adv` was the adopted instrument for telling those apart.

**The verdict is not refuted** — the wall is scoped to rung-893 restarts, which
enter gx 2674 without momentum, and later entrance runs pass that x with
momentum. It is **under-instrumented by a check that costs hours and zero
compute.** Read it as provisional until `V_adv` is logged.

ADDENDUM VADV-1 (2026-08-27) — **`V_adv` is now logged. It returned VOID, so this
entry stays provisional, but for a sharper and more specific reason than "not yet
measured."** The instrument was implemented (`scripts/score_banked_iterates.py`,
`f8e3536`), pre-registered before any number was read
(`docs/proposals/VADV_PREREG_2026-08-27.md`) and run offline over banked
checkpoints — no emulator, no training. Report:
`docs/research/VADV_B5_2026-08-27.md`; annotation on the verdict itself:
`B5_PREREG_2026-08-08.md` Addendum 5. (That addendum shifts the file by six
lines: the `:414` cited in the heading above now resolves at `:420`. The shift is
recorded at the end of Addendum 5 rather than patched across the nine documents
that cite it, one of which is a frozen registration.)

The instrument is **ADMISSIBLE** — positive control LIVE where the agent
demonstrably learned (1-1 arc η² 0.667 vs its own null q97.5 0.189; 35 further
iterates across the B4 and v4 arcs all LIVE), negative control correctly VOID on
a provably dead critic, anti-vacuity revert-verified. It could have contradicted
what it was pointed at, and it did not return the same shape everywhere.

**Forward correction, 2026-09-08: 0.189 is not the figure in the report this
addendum names, which reads 0.1876 and rounds to 0.188.** That report is
`docs/research/VADV_B5_2026-08-27.md`, and its A1 row, at that file's own line
69, reads "permutation null median 0.1128 / q97.5 0.1876". The receipt behind
that row is `runs/vadv_b5/LEARN/one_one_iter150.json`, untracked because
`.gitignore:93` excludes `runs/`, sha256
`131dd6f2a24d5d13ddb4beeed3adb2c080f1e304d53ab47006c1c6880b5a1592`. Read with
the standard library alone, its
`iterates[0].vadv.regions.ONE_ONE.null.q975` is 0.18764049883270723 at
`n_perm` 1000, which rounds to 0.188. The eta-squared beside it does check
out: `observed.eta2` is 0.6668875582236998, which rounds to 0.667. 0.189 is
itself a real reading, from an earlier and genuinely different run of the same
gate. `docs/proposals/VADV_PREREG_2026-08-27.md:349` records A1 as "permutation
null median 0.114 / q97.5 0.189, bootstrap CI [0.528, 0.794]" under
`n_perm = 300`, `n_boot = 300` (that file's line 343), and its commit
`f8e3536`, 2026-08-27T19:13:41-07:00, precedes `e09a220`,
2026-08-27T20:18:15-07:00, which wrote both the 1000-permutation report and
this sentence. Read the 0.189 as the earlier 300-permutation registration
appendix rather than as the report named here. A1 PASS is untouched on either
figure, since 0.667 sits far above both, and no verdict in this addendum
moves.

**Neither registered signature fired.** `WALL` [2674, 2872) η² **0.133** (LIVE,
marginal — 8 % over its own null q97.5); `PC_B5` [2872, 3267) η² **0.307** (LIVE,
decisive); `R = 0.279`, inside the pre-declared indeterminate band (0.20, 0.50).
MIS-SPECIFICATION needed `WALL` COLLAPSED and `R ≤ 0.20` — the bootstrap CIs
overlap. CAPABILITY needed `R ≥ 0.50`. Independently, the reward-provably-flat
null NC-b did not collapse, which under the registration's own pre-written
disposition caps the reading at INDETERMINATE by itself. **The wall verdict is
neither re-opened nor corroborated**, and the rung-relative wavefront amendment
**stays deferred** — its gate is a written addendum *re-opening* B5, which this is
expressly not.

What can be said without moving a goalpost: the strong form of the
mis-specification story — *the critic cannot tell the actions apart at gx 2674* —
is **not** what the data shows (`WALL` is LIVE against its own null, and the
binding power gate passed at 1.0, so that is not a thin-data artifact). But the
action signal there is **27.9 % of** the excess in the band B5's own curriculum
advanced through, a real difference in the direction mis-specification predicts,
at a magnitude the registration declared insufficient to act on.

**Two limits make this un-adjudicable on this bank, and both are actionable.**
(a) The banks are go-explore expert-window states, not B5's own on-policy
rollouts, so a critic that never fit the wall states — *because the policy arrived
there 0/717 times* — reads depressed for reasons unrelated to the reward, and
"the policy never got there" is exactly what CAPABILITY asserts. (b) All 612
qualifying `WALL` rows decode to **gx = 2674 exactly**: the band is 198 px wide
but only its entry pixel qualifies, so **the instrument never observed the
traversal this verdict claims cannot be executed.** The experiment that could
adjudicate is a transition bank from B5's own rollouts at both rungs with coverage
reaching the band interior; it needs its own registration.

ADDENDUM VADV-2 (2026-08-28) — **that experiment was registered, run, and
VOIDED on a data-integrity defect. `V_adv` is NOT retired, and B5 does not
move.** Full write-up: `docs/research/TWO_REGISTERED_TESTS_2026-08-27.md`
Part I. Registration: `docs/proposals/VADV_ONPOLICY_PREREG_2026-08-27.md`
(commit `35f6d60`), written before any number was read.

The on-policy repair was built and the rollouts were collected — 26 iterates,
~1.6 M transitions, 0.86 h — but **a reused NumPy buffer meant every row
written to disk was `(s', a, s')`.** `state` is bit-identical to `next_state`
on **100 % of rows in all 26 banks**; the antecedent was never recorded.
Root cause proven, not inferred: `TileFeatureStacker._flatten_oldest_to_newest`
(`src/emulation/frame_utils.py:190-204`) returns its own reused `_out` buffer,
which `push()` mutates in place, so the collector's `lane.obs` and its `s_new`
were the same object and both copies captured the successor.

**The estimator therefore never ran.** With `s == s'`,
`Â = r + γV(s') − V(s)` collapses to `(γ−1)·V(s')` — a function of ONE state
carrying zero action information **by construction**. `WALL` raw reads
3.93 × 10⁻⁹ against `Var_batch[V] = 332.73`. Cross-check: `PC_SRC` episodes
clear the level, spanning `gx` 0 → 3266, yet `gx(s) == gx(s')` on 100 % of
22,845 PC rows — physically impossible for a real bank.

**THE NINTH VACUOUS GATE, on the primary verdict path.** `NC-b`
(`NEG_gx_frozen`) selects cells where no action moves `gx`; with `gx(s)` always
equal to `gx(s')` the frozen mask was universally true and **`NEG_gx_frozen`
came back bit-identical to `PC_B5` at 26 of 26 iterates** — every digit. A
negative control that is a byte-copy of the positive control is not a control.
Structurally, `NEG == PC_B5` ⟹ (`NEG` LIVE ⟺ `PC_B5` LIVE), both signatures
require `PC_B5` LIVE, and the driver caps to INDETERMINATE whenever `NEG` is
not COLLAPSED — so **no signature was declarable at any iterate before a single
checkpoint was loaded.** The reported `frac_mis = frac_cap = 0.00` is an
arithmetic identity of the pipeline. The run report read this backwards, citing
the one capped iterate as proof the control "did real, falsifiable work."

**Why A1-A8 all passed:** none inspects transition structure. A3's zeroed-critic
stub returns 0.0 regardless of successors; A5's `Var_batch[V]` is computed on
states, which are valid; A7 injects a synthetic effect four orders of magnitude
above the entire real signal and detects it, testing detection rather than data
validity; A8 compares widths. **The level-identity purity guard ran on the true
antecedents and passed with 0 violations — it guarded transitions that were
never the ones written to disk.** All four revert-verified anti-vacuity tests
pass distinct arrays into `append_transition_row`, so none exercised the
aliasing: the unit was correct and the integration was not.

**DISPOSITION. The §11 retirement rule DOES NOT FIRE.** It retires `V_adv` on
an INDETERMINATE arc or a VOID "for any reason other than a fixable operational
fault", and its rationale is two computations *"with live controls, real power
and a pre-committed null"* returning no signature. That rationale is false
here: the controls were **not** live, `V_adv` was **never measured**, and the
no-signature outcome was **guaranteed by a data-construction defect before
compute**. Retiring an instrument on a run where it never ran would spend the
retirement on a null a bug manufactured. This is a fixable collector fault,
which §11 excludes by name.

* **`V_adv` is NOT retired.** The question stays open and still owes one honest
  on-policy computation.
* **B5's verdict does not move.** `R = 0.542` at the iter-250 comparability
  point **is not a reading**, and **must not be tabled beside the predecessor's
  0.279.** This entry stays provisional and B5 stays flagged
  **under-instrumented**.
* **The rung-relative wavefront amendment stays DEFERRED and stays "pending"**
  — **not** "closed by this route", because the route did not run.

**WHAT SURVIVES, and it is banked.** `gx_trace` is read off `s_new` directly
and the aliasing does not corrupt it, so the **no-penetration measurement is
real**: across 26 iterates, **1,040 rung-893 episodes and ~1.04 M env-steps,
`gx` never exceeded 2674** (`min == max == 2674` at every iterate,
`pen_rate = 0.0`, zero exceptions). Per the registration's pre-declared §5.3
reading, `INTERIOR` is **VOID — never COLLAPSED**, is recorded as a **positive
measurement**, and is **evidence for neither hypothesis** (both predict it).
Its value is localisation: the failure sits **at the gx-2674 state itself**,
not along a 198-px traversal — strictly stronger and more specific than
entrance 0/717. That reading was written down before the data was seen, which
is why it can be banked instead of argued about. Also real: A1 reproduced the
predecessor's offline η² **0.6669 to ten significant figures**
(0.6668875582236998) on a file the collector never touched, so
`scripts/score_banked_iterates.py` is not implicated; and the diagnostic
rung-933 probe shows clears falling **8.3 % → 16.7 % → 0 %** across the arc
(at iter 250 all 24 episodes deposit in `WALL`, `max_gx` 2674) on a rung the
curriculum demonstrably advanced through — a regression signal with no
instrument currently pointed at it.

**FIXED AND SHIPPED WITH THE VERDICT:** both call sites now copy out of the
reused buffer, and `assert_bank_wellformed` runs on the arrays immediately
before `np.savez` with two **threshold-free** invariants — the chain property
(the successor at step `i` IS the antecedent at step `i+1`, exact, true whether
the scene moves or is frozen) and non-degeneracy (not *every* row may satisfy
`s == s'`; no fraction below 1.0 is asserted, because picking one would be a
threshold nobody checked against its acting range). Revert-verified: neutering
the guard fails 4 of 45 tests including the exact 2026-08-27 artifact.
**Re-run condition beyond the fix: `NC-b`'s acting range must be re-derived on
the repaired bank BEFORE scoring** — if `NEG_gx_frozen` is again a near-copy of
`PC_B5` on real transitions, NC-b is unusable on on-policy data and must be
re-specified in a written addendum rather than left to cap the verdict.

ADDENDUM VADV-3 (2026-08-28) — **the re-run happened, SOUND, and `V_adv` IS
RETIRED. B5 still does not move.** Registration: the parent prereg inherited
verbatim plus `docs/proposals/VADV_ONPOLICY_RERUN_ADDENDUM_2026-08-28.md`
(commit `2e7c663`, written before compute). Full write-up:
`docs/research/VADV_ONPOLICY_RERUN_2026-08-28.md`.

Every §1.9 re-run condition was met: banks chain-verified on the written
artifact (one guard false positive — the registered cross-population drop
leaves legitimate mid-episode gaps — fixed via a `row_step` column, commit
`5d0e016`, revert-verified 6/51, full grid recollected); **NC-b's acting range
re-derived critic-free BEFORE scoring: MEASURABLE 26/26, identical-to-PC 0/26**
(and on sound data it then behaved, COLLAPSED 25/26); A1 reproduced a third
time bit-identically (0.6668875582236998); 3,224/3,224 episode outcomes
bit-match the corrupt run's — the aliasing corrupted recording, never
behaviour.

The sound reading: **`WALL` LIVE 26/26** (eta2 0.043–0.109, 2–4× its null
q97.5, A7 power 1.0) — and **`PC_B5`, the positive control, COLLAPSED 26/26.**
The LIVE/COLLAPSED verdict tracks the critic's training exposure monotonically
(rung-893 window LIVE 26/26; entrance ~2 % mass LIVE 7/26; PC rungs, zero
mass for this arc, LIVE 0/26): **`V_adv` measures where the critic trained,
not where the reward is flat** — structurally confounded on the exact contrast
it was adopted to adjudicate. Under the strict registered A2 rule |A| = 0/26
(VOID — insufficient admissible coverage); under the computed signatures,
INDETERMINATE 26/26. Both branches meet §11's operative condition and neither
is an operational fault, so the retirement fires on a sound run:

* **`V_adv` is declared unable to adjudicate B5, and the question retires.**
  Three computations: offline VOID at R = 0.279; on-policy corrupt VOID;
  on-policy sound with the positive control collapsed by the exposure
  confound. That is an answer about the instrument.
* **B5's verdict does not move** — neither corroborated nor re-opened; this
  entry stays flagged **under-instrumented** (the once-rule does not close it).
* **The rung-relative wavefront amendment stays DEFERRED and its condition
  changes "pending" → "closed by this route."** Revival requires a different
  instrument with its own registration (named, unauthorised: a
  counterfactual-restart assay at the entry state; an on-policy
  reward-decomposition read).
* Banked and replicated from sound data: the no-penetration measurement
  (1,040 episodes, gx never past 2674 — 2,080 across both collections) and
  the rung-933 regression (clears 8.3 % → 16.7 % → 0 % across the arc), which
  still has no instrument pointed at it.

**Forward correction, 2026-09-08: the band is 1.5x to 4.5x, not 2x to
4x.** Recomputed over all 26 iterates in
`runs/vadv_onpolicy_rerun/arc_scored.json` (read from disk at HEAD
`97ca7b2`; the `runs/` receipts are not git-tracked), taking
`primary.regions.WALL.observed.eta2` divided by
`primary.regions.WALL.null.q975` for each iterate: the stated eta2 range
holds exactly (0.043362 to 0.109158), the A7 power is 1.0 on all 26, and
every iterate's `WALL` verdict is LIVE, so the 26/26 reading above is
untouched. The ratio is wider than stated. It runs 1.4995x to 4.5031x,
median 2.7026x, with two iterates below 2x (1.4995x and 1.8869x) and one
above 4x (4.5031x); the quoted 2x to 4x band covers 23 of the 26, not all
of them. Every iterate still sits above its own null bar, the lowest at
half again the bar.

ADDENDUM VADV-4 (2026-08-28, landing —
`docs/research/LANE_A_REPAIRED_AND_BOTTOMK_2026-08-28.md` §2) — **the
confound named in VADV-3 is also, and more simply, a power asymmetry: the
positive control was never powered to pass.** The verdict does not change
(§11 fires on both the strict A2 path and the computed-signature path, and
this touches neither), but what the retirement forecloses does.

Computed over `runs/vadv_onpolicy_rerun/arc_scored.json`: `WALL` carries a
median **41,346 rows in 197 action cells**; `PC_B5` carries **3,106 in 47** —
a **13.3×** asymmetry nothing in the registration controls. A permutation null
shrinks with n, so `WALL`'s LIVE bar sits at a median q97.5 of **0.026** and
`PC_B5`'s at **0.059** — more than twice as high — on effect sizes that
broadly overlap (η² medians 0.0689 vs 0.0420; within 0.02 of each other at 10
of 26 iterates). **`PC_B5`'s own η² would clear the LIVE bar at 24 of 26
iterates if it were scored against `WALL`'s null.** The asymmetry is
structural and visible in the rollout protocol: 40 `WALL_SRC` episodes per
iterate, every one truncated at a median 1,041 steps while pinned at gx 2674,
against 24 `PC_SRC` episodes terminating in a median 190 steps because they
travel and clear.

**Consequence, binding on any revival.** A successor that merely gave the
critic training exposure on the PC rungs would still score the positive
control against a null built from a seventh of the data. Any different
instrument must **equalize power between the regions it contrasts** — equal
rows, equal cells, or a null pooled across both — before it may claim a live
control. Neither named candidate (counterfactual-restart assay;
on-policy reward-decomposition) currently meets that precondition, and it is
registered nowhere. Scope: computed from region row counts, cell counts, η²
and null quantiles as the scorer recorded them; the permutation nulls and η²
were **not** recomputed from the raw `.npz`.

### 3. Contra clear-detector nulls — VOID, and the guard that should have caught it is inert

Already self-caught for Contra specifically at
`docs/research/CONTRA_WALL_2026-08-27.md:434` ("Any Contra null from this hook is
VOID, never a miss") — 19 empty `solutions/` directories across 18 solver runs
(`:459`), over 2,417,912 worker-steps (`CONTRA_ROUTE_A_2026-08-27.md:363`).
**The general case is still open.**

`v15_d3` prescribed replacing the `tally` window matcher with a change-point
detector on per-byte surprisal; never implemented (zero hits for
OCD/e-detector/changepoint/surprisal). The interim guard that *was* built —
`MAX_NULL_RATE = 0.05` plus `DEGENERATE` eligibility,
`scripts/clear_reachability.py:397,741` — reads measured rates from
`solve.null_rates`. **`grep -rln null_rates configs/` returns zero files across
all 10 confluence profiles.** `scripts/clear_detect.py:3008` states the condition
in writing: *"no profile carries a measured null today and a DEAD signal already
votes 0 by never firing."*

`tally`'s null fire rate is measured at **1.00** on four games (Contra 58/58;
Castlevania 22/22, 28/28, 43/43; Bubble Bobble 30/30). The gate is implemented,
wired, armed, emits an eligibility table into every receipt, and cannot act.
**Every confluence profile's `clear_quorum` arming receipt ("FIREABLE, ceiling
2.0, required 2.0, zero slack") is vacuous until a measured `null_rates` block is
written into the profiles.**

**Not affected:** banked CONFIRMED clears. ADDENDUM P-2 records the confluence
detector scoring 0 on the witnessed Bubble Bobble and Tetris-B clears, so no
CONFIRMED status runs through this path.

### 4. Shared substrate (trunk-plus-heads) — no verdict exists, but a PASS is on disk

v20's Rank-1 falsifier is class 3: built and wired on 2026-08-17 (`740cac6`),
**never run.** `runs/shared_substrate/manifest.json` reads `"status": "pending"`;
`checkpoints/shared_substrate_v1` does not exist; CLAIMS.md has no prior mention
of it. Honestly disclosed once, at `PROCESS_AUDIT_2026-08-23.md:122` — "the
trunk-plus-heads experiment remains distinct and unscheduled".

**Forward correction, 2026-09-08: the experiment has since run, and its
verdict is recorded later in this file.** The two sentences above and
this section's header describe the tree as it stood when the section was
written, and they are left standing as that record. Read from disk at
HEAD `97ca7b2` (the `runs/` and `checkpoints/` receipts are not
git-tracked), `runs/shared_substrate/manifest.json` reads `"status":
"evaluated"` and carries a verdict block: `"verdict": "FAILED"`, with
`{"baseline_sum": 153, "shared_sum": 42, "delta": -111,
"beats_baseline": false}` and `"collapsed_levels": ["1-1", "1-2", "1-3",
"1-4"]`. `checkpoints/shared_substrate_v1/` exists and holds five files
(`1-1.pt`, `1-2.pt`, `1-3.pt`, `1-4.pt`, `multihead.pt`). And
`runs/shared_substrate/eval_shared_substrate.jsonl` holds 5 rows, none of
them carrying a `/fake/dir/` fixture path, so the purge this section
calls for below has happened and the 860-row figure in the first bullet
is superseded with it. The verdict is written up in this file at the
SUBSTRATE 2026-08-29 entry, "trunk-plus-heads under offline BC: FAILED
main, PARTIAL control; the 104/12 decomposition is the deliverable",
whose `shared_sum` of 42 against the like-for-like 158 and whose four
collapsed levels match the manifest exactly. The section's prohibition
stands unchanged: no PASS may be claimed from this experiment, and the
receipt rows that asserted one were fixture output. What is stale is only
the "never run" reading, which the FAILED verdict closes out.

Two surfaces disagree with those disclosures:

- **`runs/shared_substrate/eval_shared_substrate.jsonl` holds 860 rows; 688 carry
  `/fake/dir/` fixture paths and 172 do not.** The 172 are repeated
  `{"verdict": "SUPERSEDES", "aggregate": {"baseline_sum": 153, "shared_sum": 200,
  "delta": 47, "beats_baseline": true}}` records written by the test suite through
  the module-level default at `scripts/eval_shared_substrate.py:121`, which points
  at the real receipt log. They accumulate on every `pytest` run — 11 rows on
  08-18, 48 on 08-26, 62 on 08-27. **The canonical receipt for an experiment that
  has never trained currently asserts a PASS.**
- **`docs/proposals/README.md` §10, committed 2026-08-25 — two days after both
  audits above — marks the round `COMPLETED/ACTIONED` and the ranking "shipped as
  commit `740cac6`."** A harness shipping is not a hypothesis being tested.

**No claim is made from this experiment and none may be.** The receipt rows are
fixture output and are to be purged; the README row is to be corrected. The
question it gates — is per-level specialization the right unit for the remaining
28 levels? — is open, and it is the top-ranked recommendation of five convergent
rounds.

### The ReDo case, restated as the calibration bar

v27/v28 ran `redo_tau: 0.025` against a mechanism whose own forced sweep first
recycles at τ = 0.25. **2,000 telemetry lines across 8 runs, every one `recycled
0 cum 0`.** `isolate_tau0.35.log` was written at 00:19:42 and `train_seed0.log`
opens at 00:22:02 — **140 seconds** — across **14.5 h** of wall-clock training.
Both FAIL verdicts (v27 0.530, v28 0.670) survive; the two-variable framing does
not. Already logged at `MISTAKES.md` 2026-08-27 `[inert-treatment]`.

**Forward correction, 2026-09-08: 00:22:03, and 141 seconds.** The first
line of `runs/v27_fresh_recovery/train_seed0.log` is timestamped 00:22:03,
not 00:22:02 (read from disk at HEAD `97ca7b2`; the `runs/` receipts are
not git-tracked). The last line of
`runs/v27_fresh_recovery/preflight/redo_forced/isolate_tau0.35.log` is
timestamped 00:19:42, as quoted. The gap between them is therefore 141
seconds, not 140. Both figures above are one second short; the reading
they carry, a forced sweep of two and a half minutes set against 14.5 h
of training, is unaffected.

Separately: B6's offline instrument sweep had already recorded *"dormancy 0.000
everywhere — plasticity clean, ReDo not indicated"* on 2026-08-11
(`B5_PREREG_2026-08-08.md:437`), from a different DR round that gated ReDo on
measuring dormancy first. **That gate was honored, returned a decline, and the
decline was not consulted two weeks later.**

## REDO ACTUALLY FIRES 2026-08-27 — verdict VOID, and VOID is not FAIL

Full write-up: `docs/research/REDO_ACTUALLY_FIRES_2026-08-27.md`.
Registration adjudicated: `docs/proposals/V30_REDO_ARMED_2026-08-27.md`.
Receipts: `runs/v30_premise_falsifier_2026-08-27/` (5 run logs, `analyze.py`,
`analysis.txt`, 4 configs), `runs/redo_fires/T0/` (commit `c6c6efe`).

**Forward correction, 2026-09-08: five configs, not four.** `git ls-files
'runs/v30_premise_falsifier_2026-08-27/*.yaml'` at HEAD `bc3cdbe` returns five
tracked files: `deadline_recheck.yaml`, `pilot_C64.yaml`, `pilot_T15.yaml`,
`pilot_T64.yaml`, `pilot_T96.yaml`. `git hash-object` on all five gives five
distinct blobs (`7a0e56b`, `f7e3108`, `2bf2d23`, `6a2ecca`, `238e3e2`), so the
four above is not five with a duplicate collapsed. The same
`git ls-files` also lists a `README.txt` this line does not count. Nothing else
in the receipts line moves: the five run logs, `analyze.py` and `analysis.txt`
are all tracked at HEAD, and the VOID reading is unchanged.

**THE HEADLINE. The Deep Research round of 2026-08-25 mandated ReDo (Sokar
et al. 2023) as the fix for a diagnosed plasticity loss, and in both
campaigns that were supposed to test it — v27 and v28 — the treatment ran an
ORDER OF MAGNITUDE below its own firing threshold and recycled zero neurons
across all eight runs. The plasticity-loss hypothesis has therefore been
UNTESTED, not refuted, since the day the prescription was written.** This is
the first time the intervention was actually executed.

**Correction, stated as a correction.**
`docs/proposals/V27_FRESH_RECOVERY_2026-08-24.md:526` registered the DR's
FAIL-branch inference verbatim: *"Because ReDo mathematically guarantees that
all 48k parameters were active and non-dormant … the 48k capacity represents a
hard, fundamental ceiling."* **It guaranteed nothing. ReDo did not run.** A
guarantee resting on an intervention that never fired is not a weak guarantee.
What survives is only the literal statement AMENDMENT 1's B2/B5 registered in
advance — plasticity was *measured-intact by the dormancy statistic* — and
ADDENDUM R-1 above withdraws the reassurance that statement was carrying,
because at tau=0.025 the statistic could not have read anything but zero.

**NOT RETRACTED. v27 FAIL (best-of-4 0.530, re-adjudicated 0.500) and v28 FAIL
(0.670) STAND AS MEASURED.** Every episode was run, every receipt is real,
both reproduce. What changes is the interpretation: each campaign registered
two variables and delivered one. v27 tested the merged 785-rung fresh-run
ladder. v28 tested parameter budget 48k→72k. **Neither tested plasticity, and
neither may be cited on that hypothesis in either direction.** The prohibition
is enforced in code, not prose: `scripts/redo_arm_gate.py` exits 2 with
`VERDICT: VOID (redo never fired)` on all eight banked campaign logs plus the
preflight — 9/9. The inertness that voids v27 as a ReDo test is also exactly
what makes it a valid ReDo-off control for any future armed arm.

**VERDICT: VOID.** The registered bar was **Θ ≥ 0.80 PASS / Θ ≤ 0.767 FAIL**,
Θ = best-of-4 over seeds of the **cross-fit split-sample honest clear rate**
(select on eval seed 0, score on eval seed 1 and the mirror; 100 scoring
episodes per seed; every episode used once as a scoring episode and never for
the selection that chose its own checkpoint). **Θ does not exist.** Two
independent grounds, either sufficient:

1. **No number to judge.** No campaign launched — 0 occurrences of
   `clear_rate`, 0 of `honest`, 0 eval-seed lines across all five arm logs; no
   v30 checkpoints; no ladder walked. **The bar did not move: 0.80 and 0.767
   stand untouched.** The estimator was never applied — *never executed*, not
   *executed wrongly* — so no maximum was read off any table and the registered
   0.05 winner's-curse budget is unspent.
2. **Every treatment arm is VOID on dose.** From iter 5 onward tau=0.25
   re-initializes a **median 20 of 32 trunk units (62.5%) every iteration**
   (59.4% at width 96; 37.5% at tau=0.15). That is the registration's own
   **"RISK I REFUSE"** regime, named at tau=0.50 as *"a per-iteration partial
   reset of two-thirds of the trunk"* and ruled the DR's INCOMPATIBLE "network
   reset" family. **The registered operating point lands in the registered
   forbidden regime.** The 2-iteration sweep that chose it could not see this:
   fc2 score min 0.2848 at iter 0 (5/32 below 0.25) → 0.109 by iter 5 (20/32
   below).

   **Forward correction, 2026-09-08: the 5 of 32 belongs to iter 1, not iter
   0.** `runs/v30_premise_falsifier_2026-08-27/pilot_tau0.25_h64.log` (blob
   `d15c51e`) line 89 reads iter 0 as `dormant fc1 0/64 fc2 0/32 recycled 0 cum
   0 ... tail ... fc2 0.2848/0.3080/0.3224`. The 0.2848 minimum is right, but
   it sits above the 0.25 threshold, so zero of 32 trunk units are below it at
   iter 0. Line 93 is where `fc2 5/32 recycled 5` first appears, at iter 1,
   with the tail minimum down at 0.2248. The iter-5 half of the sentence is
   exact: line 109 reads `fc2 20/32 recycled 20` with tail minimum 0.1088. The
   trend the sentence draws, and its conclusion that a two-iteration sweep
   could not see the regime it was choosing, are unchanged; only the iteration
   the 5 of 32 hangs on is wrong.

**THE PREMISE THAT HOLDS.** ReDo fires and changes the network substantially:
cum_recycled **353** over 20 iterations, 19/20 firing, first at iter 1,
bit-exact to the banked sweep at iter 1 (`fc2 5/32 … agree 0.8142 max_dlogit
0.288576`). The matched pair (tau 0.25 vs 0.025, identical RNG consumption) is
**bit-identical at iters 0–1** and permanently diverges after the first
recycle. Policy entropy holds **1.65–1.71** against a control decaying to
**1.3463** — a sustained ~0.31 nat gap, the signature the DR predicted. This
is not the "armed but inert" case.

**Forward correction, 2026-09-08: the measured entropy band is 1.6499 to
1.7808, wider than the 1.65 to 1.71 stated above.** All 20 `entropy=` values in
`runs/v30_premise_falsifier_2026-08-27/pilot_tau0.25_h64.log` (blob `d15c51e`)
were extracted and sorted with a stdlib script: minimum 1.6499 at iter 18,
maximum 1.7808 at iter 0. Four iterations sit above the stated 1.71 ceiling,
0 (1.7808), 1 (1.7513), 2 (1.7315) and 13 (1.7140). The stated band does hold
for the other 16 of 20. The comparison this paragraph actually leans on is
exact: at iter 19 the treatment reads 1.6604 against the control's 1.3463 in
`control_tau0.025_h64_VOIDED.log` (blob `978133f`), a gap of 0.3141. The
sustained-gap finding is unchanged; the band as written excludes the first
three iterations of its own run.

**THE EIGHTH VACUOUS GATE, FOUND LIVE INSIDE THE REGISTRATION THAT WAS WRITTEN
TO PREVENT THE PREVIOUS SEVEN.** Abort A4 voids below median greedy-argmax
agreement 0.60. Measured: **0.856** (h64), **0.901** (h96), **0.950**
(tau=0.15) — all passing comfortably while 38–62% of the trunk is reset per
iteration. The reason is architectural: `recycle()` zeroes the outgoing actor
and critic columns *by construction*, so output is preserved however much of
the network was destroyed. **A4 cannot fail on the failure mode it names.**
Closed by V6 in `scripts/redo_arm_gate.py` — median recycled fraction *of the
worst-hit layer* ≤ 0.25 — which VOIDs all three treatment arms. Revert-verified
failures executed, not asserted (`tests/test_redo_armed_gate.py`, 22 tests):
delete the `cum_recycled == 0` branch → 10/22 fail; delete V6 → 3/22 fail; pool
fc1+fc2 instead of worst-hit-layer → 5/22 fail. That last is the vacuity V6's
own first draft contained: pooling reported 20/96 = 21% (*passing*) for an
event that reset 20 of 32 trunk units = 62%, because fc1 never goes dormant and
a pooled denominator is permanent ballast.

**THE ARMED CHECK WORKS — verified by running the inert case, twice.**
`_REDO_ARM_DEADLINE_ITERS = 25` in `src/training/trainer.py`, hardcoded and
deliberately **not** a config key, placed after the whole hook so an
off-cadence iteration cannot buy past it. The full 60-env v27 recipe at v27's
own tau=0.025 raised `RuntimeError: [redo] VOID … This run is VOID, not FAIL.
Do not issue a verdict.` at iteration 26, the launcher aborted, and the log
carries **zero** verdict/eval/`clear_rate` lines. Reproduced on an 8-env
config. Cost of a mis-armed arm: **~10.6 minutes**, against the **7 h 10 m per
arm** v27 and v28 each burned inert. Standing rule registered: *every preflight
condition is evaluated at exactly the registered operating point; a preflight
that passes at any other tau voids the arm it certified* — the structural fix
for the V7 defect, whose pilot ran at tau 0.50, twenty times the operating
point.

**Forward correction, 2026-09-08: the constant is 40 at HEAD, not 25, and the
commit that raised it is cited two paragraphs below.**
`src/training/trainer.py:107` at HEAD `bc3cdbe` reads
`_REDO_ARM_DEADLINE_ITERS = 40`. Commit `989ad38`, 2026-08-27 21:53:42 -0700,
subject "redo: v31 surgical-dose machinery, dose ceiling, arming deadline, F3
gate", raised it from 25, with an inline comment citing
`V31_REDO_SURGICAL_2026-08-27.md` §4.3: 25 was calibrated for tau at 0.25 and
above, which fire by iter 1, and at the surgical operating point tau = 0.10 the
measured first crossing is iter 16, so 40 restores the same 24-iteration
margin. `tests/test_redo_armed_gate.py:269-294`
(`test_trainer_carries_the_hardcoded_arming_deadline`) asserts the new value
and carries the same reasoning in its own docstring, under this same
registration, so the correction sat one file away from the sentence above and
was never connected back to it. That sentence was true of the code at the
moment the armed check it describes ran, earlier the same day, and it is not
true of the tree a reader can check out. Everything else in it still holds at
HEAD: the bound is a module constant and not a config key
(`grep -c 'rl_cfg.get("redo_arm_deadline' src/training/trainer.py` returns 0),
and the raise sits outside the `if _rd is not None:` branch, so an off-cadence
iteration cannot buy past it.

**MECHANISM FINDINGS, banked at ~42 minutes of compute.** (1) **No dormancy
substrate in fc1 at all** — 0/64 and 0/96 dormant at every tau from 0.025 to
0.25 across all 86 measured iterations, score min never below 0.309. All ReDo
activity is confined to the 32-unit trunk, so "recycle dormant neurons in a
48k network" is in practice "periodically re-initialize part of a 32-unit
bottleneck"; width does not change it. (2) **ReDo's identity-preservation
guarantee does not hold under pre-activation LayerNorm** — the V7-era
`agree ≥ 0.98` is unachievable at any firing tau on this stack. (3) **"tau=0.25
is the smallest threshold that fires" is FALSE, and the DR's own range is
partly reachable.** tau=0.15 fires from iter 4 (cum 176, 16/20 events). The
untreated control's fc2 minimum falls below 0.15 on 22/26 iterations and below
0.10 on 10/26 — so **tau=0.10, the TOP of the DR's prescribed 0.025–0.1 range,
is reachable at a surgical dose (~1–3 units, 3–10% of trunk) from ~iter 16**,
while tau=0.025 is genuinely unreachable (0/26 iterations reach even 0.05; run
min 0.0794). The registered escalation ladder (0.25 → 0.30, ≥0.35 forbidden,
no lower rung) points away from the only viable region. (4) **No fixed tau is
a stable operating point** — the tail drifts monotonically (0.285 → 0.127 →
0.101 → 0.079, still falling at iter 24); the registration budgeted 250
iterations on a threshold measured over 2. (5) Directional, n=1, **not a
verdict**: at iter 19 the control had advanced 14 ladder rungs (tau=224) to the
treatment's 12 (tau=304), mean_return 692.2 vs 405.8. No hint of a large
positive lever, and it licenses no claim.

**WHAT n CANNOT CONCLUDE. n_effective = 0 scored seeds.** No ladder was walked
and no honest episode was run, so the reported treatment and control figures of
**0 mean NOT MEASURED**, not "measured a zero clear rate"; reading them as
performance numbers would be a fabrication. A VOID carries strictly less
inferential content than an underpowered FAIL, and **the DR's §6 fork is not
entered — a VOID takes neither branch.** Had the campaign run, n=4 would have
been powered only for a **≥ +0.25** shift; a +0.05–0.15 lever, the size the
recovery assay's own ceiling analysis says is even available, would have been
invisible; and with a ~25% per-seed collapse rate best-of-4 is a max statistic
whose null already reaches ~0.50, so any 0.50–0.65 result is indistinguishable
from seed noise.

**NEXT, all cheap, none of it the 12 h budget (< 2 h total).** Replace the
fixed tau with a **rank-based dose** (bottom-k of fc2, k ≈ 2–5), stable under
the observed drift where no fixed threshold is; port the V6 over-dose ceiling
into the **in-run** abort, since today only the post-hoc gate carries it;
re-sweep the dose over **40–60** iterations, never 2; and test **tau ≈ 0.10**
explicitly, which the registered ladder forbids reaching and which the data
says is where the prescription as written may actually live.

**STANDING PROHIBITION.** Nothing in v27, v28, or v30 may be cited as evidence
for or against the plasticity-loss hypothesis. The hypothesis stands exactly
where the DR left it on 2026-08-25: diagnosed, prescribed, and untested.

## V31 REDO AT THE SURGICAL DOSE 2026-08-28 — verdict VOID, stopped by its own preflight

Full write-up: `docs/research/TWO_REGISTERED_TESTS_2026-08-27.md` Part II.
Registration adjudicated: `docs/proposals/V31_REDO_SURGICAL_2026-08-27.md`
(commit `41a1e07`). Receipts: `runs/v31_redo_surgical_2026-08-27/`
(`phase_g/phase_g.log`, `phase_m/PHASE_M_RESULT.json`,
`phase_m_seed0_tau010.log`, `phase_m_seed0_tau075.log`), status markers
`runs/redo_surgical/status/`. Machinery: commits `989ad38`, `43deae3`.

**THE HEADLINE. v31 registered ReDo at tau = 0.10 — the TOP of the Deep
Research prescription's own 0.025-0.1 range, and the surgical dose v30's
telemetry said was reachable at ~1-3 units from ~iter 16. Both admissible
rungs failed the registered preflight, in OPPOSITE directions, with no window
between them. Zero treatment seeds were launched. Total compute: 33.5
minutes, against the ~7.05 h of seed training and ~3 h of eval ladder it
refused.**

**VERDICT: VOID.** The registered bar was **Θ ≥ 0.80 PASS / Θ ≤ 0.767 FAIL**,
Θ = best-of-4 over seeds of the cross-fit split-sample honest clear rate.
`armed = 0`, `scored = 0`, **Θ does not exist**; the registered disposition for
fewer than four armed seeds is **VOID-UNDERPOWERED**, with no Θ issued and
per-seed numbers banked individually — of which there are none. **The bar did
not move: 0.80 and 0.767 stand untouched and the 0.05 winner's-curse budget is
unspent.** Launching a seed now would violate the registration's own *"NO
TRAINING BEGINS BEFORE PHASE M RETURNS GO."*

**PHASE G — the in-run ceiling is live, not vacuous.** A live run at tau = 0.25
with the ceiling armed raised `VOID-OVERDOSE` at **iter 9**, in 3 m 46 s, as
required before the campaign could start. Per Phase G's own terms this
certifies a **check**, not the arm, and may not be cited about tau = 0.10 or
about the hypothesis.

**RUNG 1, tau = 0.10 — NO-GO on M2 (VOID-OVERDOSE).** First firing at **iter
16**, exactly as registered. Then the dose **climbed**: 1, 1, 1, 1, 5, 6, 6, 6,
8, 11, 12, 12, 12, 12 units. The in-run ceiling raised at **iter 29**
(trailing-10-check median 0.297 > 0.25). Equilibrium **12 of 32 = 37.5 %** —
*identical to v30's measured tau = 0.15 equilibrium*. **tau = 0.10 is not
surgical on this architecture.** Detected in 10 m 10 s, uncontended at
19.5-20.5 s/iter (faster than the registered 25.4 ± 2.5 s band).

**RUNG 2, tau = 0.075 — NO-GO on M5 (permanent lesion).** The registered
ladder permits exactly one de-escalation, and it was taken. tau = 0.075 ran all
60 iterations: it **fires** (from iter 29), it is **surgical** (max 2/32 =
6.25 %), it is **sustained** (31 firing iterations, cum 55) — and across the
entire run it recycled **two distinct fc2 indices**: `[16]` × 7 and `[5, 16]`
× 24. Unit 16 appears in **100 %** of firing events; top-index share 56.4 %.
Against M5's ≥ 4 distinct indices this is a categorical failure. What that
describes is a **permanent partial lesion of two trunk units**, re-initialised
every iteration and immediately re-dormant — self-sustaining, not a recycle.
**This is the pathology F3/M5 was written to catch and the first time that gate
has bitten on live data.**

**STOP, by the registration's own rule, not a judgement call.** §9: *"If Phase
M fails M5 (fixed index set) → STOP; a lesion is not a dose problem and no rung
fixes it"* and *"if the second Phase M also NO-GOes, the campaign STOPS."* Both
met. tau ≥ 0.15 and tau ≤ 0.05 are forbidden by this registration including as
escalations; tau = 0.125 is the M1/M4 branch, not the M2 branch, and taking it
after seeing these results would be a moving goalpost.

**A FABRICATED NO-GO WAS CAUGHT BEFORE IT WAS ADJUDICATED.** The first Phase M
"result" was an orchestration bug: the launcher redirected stdout to
`checkpoints/mario_1_1_v31_redo_seed0/run.log` without creating the directory
first, so the redirect failed, training never started, the adjudicator crashed
on a missing file, and the script wrote a **"Phase M NO-GO"** marker —
timestamped in the same second as the launch. Adjudicating a ladder rung off
that would have been a registered scientific verdict derived from a missing
directory. Fixing it surfaced a second defect on the same path: the trainer
attaches its own `FileHandler` to `<checkpoint_dir>/run.log` in **truncating**
mode, so a shell redirect to that path gives two writers at independent offsets
and corrupts the log Phase M is adjudicated from. Both real Phase M logs carry
exactly one `[redo] ENABLED` line — no restart contamination.

**WHAT THIS VOID LICENSES, exactly and no wider.**

1. The registered §9 stopping statement, now with a live two-rung receipt: **on
   a Linear → LayerNorm → SiLU 32-unit trunk there is no fixed dormancy
   threshold that is simultaneously firing, surgical, and distributed over the
   training budget; fixed-threshold ReDo is mis-specified for this
   architecture.**
2. **The registered `frac ≈ 2.5·tau` law is REFUTED** at its own point
   prediction — it predicted 7.6-8.0 of 32 units at tau = 0.10; measured 12/32
   and still climbing when the ceiling fired. (`PHASE_M_RESULT.json` prints
   `eq_law_corroborated: true`; that field averages across the climb in a run
   truncated by the abort and is not cited.)

   **Forward correction, 2026-09-08: `PHASE_M_RESULT.json` has no
   `eq_law_corroborated` field, and the script that computes the nearest thing
   was never run.** The file was read in full (sha256
   `353313f2c99894725c83b1a1d623f9bd07a9755657d296a460a725cf7a954175`): it
   holds twelve top-level keys and none is named `eq_law_corroborated`. The key
   covering this ground is `registered_law_frac_eq_2.5_tau`, whose value is the
   string "REFUTED, predicted 7.6-8.0/32 at tau=0.10, measured 12/32", which
   agrees with the sentence above rather than needing to be defused, and a
   static JSON file prints nothing in any case. The similarly-purposed field
   lives one layer out, in `scripts/adjudicate_phase_m.py:96`, under the
   different name `eq_law_prediction_0.20_0.30_corroborated`, and it is true
   when the median of the last ten firing-iteration dose fractions falls inside
   [0.20, 0.30]. Recomputed from the Rung 1 log directly, firing iterations 16
   through 29 carry `[1,1,1,1,5,6,6,6,8,11,12,12,12,12]` units of 32, whose
   tail-ten median is 0.296875, inside that band, so the substance of the
   parenthetical does hold, of that script. But `grep -rln
   "eq_law_prediction\|M5_healthy\|M1_fires" runs/ docs/` returns nothing: the
   adjudicator's output was never saved anywhere, so the artifact the
   parenthetical defuses does not exist on disk in any form. The REFUTED
   reading in this item is unaffected.
3. **V5/A4 argmax-agreement is confirmed structurally vacuous on live data** —
   median `agree` **0.97** at tau = 0.10 while 37.5 % of the trunk was reset
   every iteration. The registration's demotion of it to a reported diagnostic
   was correct, and this is the receipt. That is the eighth vacuous gate,
   closed and now witnessed.
4. **Exactly one successor:** the **rank-based bottom-k dose** (v30 §10.1),
   stable under the observed drift where no fixed threshold is — a NEW
   experiment with its own registration, not a rung of this one.

**NOT LICENSED — any of these in writing is a fabrication:** any statement
about Θ or the 0.767 bar; any claim that ReDo is or is not a lever of any size;
any claim that plasticity loss was or was not the barrier; Hypothesis B (48k is
a hard ceiling) confirmed or falsified; any claim about other plasticity
interventions (L2-init, CReLU, weight churn, layer-norm resets, periodic full
resets); and **any FAIL-class inference whatsoever** — a VOID takes no branch of
the fork and enters no aggregate.

**THE STANDING PROHIBITION IS EXTENDED, NOT LIFTED.** Nothing in v27, v28, v30
**or v31** may be cited as evidence for or against the plasticity-loss
hypothesis. **The v27/v28 plasticity confound is NOT discharged** — discharging
it required a FAIL at a firing, surgical, sustained dose, and no such run
exists. **The 2026-08-25 DR's ReDo prescription may NOT be closed as
EXECUTED-AND-NEGATIVE; it was never executed.** The hypothesis stands exactly
where the DR left it: diagnosed, prescribed, and untested — now with the
additional, separately-earned finding that the fixed-threshold *form* of the
prescribed intervention cannot be run surgically on this architecture at all.

## RUNG-933 CLEAR-RATE REGRESSION 2026-08-28 — CLAIMED, as a measurement, no ledger status

Receipt: `runs/vadv_onpolicy_rerun/probe_933.json` (and the `probe` field of
every fifth entry in `collect_summary.json`). Write-ups:
`docs/research/LANE_A_REPAIRED_AND_BOTTOMK_2026-08-28.md` §3,
`docs/research/VADV_ONPOLICY_RERUN_2026-08-28.md` §6. Registered as
diagnostic-only in `docs/proposals/VADV_ONPOLICY_PREREG_2026-08-27.md`,
carried forward unchanged by the rerun addendum (`2e7c663`).

**THE MEASUREMENT.** A diagnostic probe restarts 24 episodes from rung 933 —
a rung the 1-2 backward curriculum demonstrably advanced through — at five
sampled iterates of the same 260-iteration arc:

| iter | 10 | 70 | 130 | 190 | 250 |
|---|---|---|---|---|---|
| clear rate | 8.3 % | 12.5 % | 16.7 % | 16.7 % | **0 %** |
| deposits in `WALL` (of 24) | 22 | 21 | 20 | 20 | **24** |
| `max_gx` | 3266 | 3266 | 3266 | 3266 | **2674** |

It rises, plateaus, and then goes to zero; at iter 250 **every one of the 24
episodes deposits at the gx-2674 wall.** Measured once on the 2026-08-27
collection and again, bit-identically, on the repaired 2026-08-28 collection
(the collector is deterministic seed-for-seed; 3,224/3,224 episode outcomes
match across the two). **Twice measured, and unclaimed both times** — it is
claimed here so it stops being a footnote in two VOID write-ups.

**WHAT IT IS.** A behavioural measurement under the **collector's restart
protocol** — 24 episodes per sampled iterate, restarted at rung 933, greedy
policy, no sticky, no jitter, `max_steps` as the collector sets it. It is
**not** an honest-protocol result and carries **no ledger status**: not
LEARNED, not EXHIBITION, not a capability claim in either direction. The
denominators are 24, which is below the project's own ≥ 20-episode acceptance
floor only in the sense that it clears it barely; no Wilson interval is quoted
because none was registered, and 4/24 → 0/24 is a difference this n cannot
call significant on its own.

**WHAT IS NOT CLAIMED, any of it in writing being a fabrication:** that the
policy "got worse", that the curriculum caused it, that it is catastrophic
forgetting, that it is plasticity loss, that it generalises past rung 933,
past 1-2, or past this arc. Five points on one seed of one arc, on a rung the
arc's own cursor had long since left behind, with no control and no instrument
pointed at it. What is claimed is the reading itself and its reproducibility.

**STATUS: STANDING UNINSTRUMENTED LEAD.** No instrument is authorised here.
It is recorded as the most concrete unexplained behavioural signal the two
V_adv collections produced, and it survives the retirement of the instrument
that happened to be running when it was taken.

## V32 REDO BOTTOM-K 2026-08-28 — ladder resolved, campaign not run, verdict VOID-UNDERPOWERED

Full write-up: `docs/research/V32_PHASE_R_ADJUDICATION_2026-08-28.md`; landed
in `docs/research/LANE_A_REPAIRED_AND_BOTTOMK_2026-08-28.md` §§4-5.
Registration adjudicated: `docs/proposals/V32_REDO_BOTTOM_K_2026-08-28.md`
(commit `2619b16`), every numeral fixed before compute. Receipts:
`runs/v32_redo_bottom_k_2026-08-28/{smoke,phase_r,phase_r2}/`. Machinery:
commits `2619b16`, `166dd34`, `62dfef2`.

**THE HEADLINE. v31 forbade fixed-tau ReDo and licensed exactly one successor
— recycle the bottom-k units by dormancy RANK, which caps the dose by
construction. It was registered in full before compute, implemented flag-gated
and default-off, and both rungs of its registered ladder were run. Rung 1
(k = 2, C = 5) NO-GOes on turnover; rung 2 (k = 4, C = 10) GOes. Zero seeds
were launched. Total compute: 0.96 h against a 13.0 h ceiling.**

**VERDICT: VOID-UNDERPOWERED.** The registered bar was **Θ ≥ 0.80 PASS /
Θ ≤ 0.767 FAIL**, Θ = best-of-4 over seeds of the cross-fit split-sample
honest clear rate. `armed = 0`, `scored = 0`, **Θ does not exist**; §5's
disposition for fewer than four ARMED-and-scored seeds is VOID-UNDERPOWERED
with per-seed numbers banked individually, of which there are none. **The bars
did not move: 0.80 and 0.767 stand untouched, the 0.05 winner's-curse budget
is unspent, and Δ is NOT COMPUTED.**

**RUNG 1, (k = 2, C = 5) — NO-GO-R4 (`VOID-NO-TURNOVER`).** 60 iterations at
exactly the registered operating point. R1 REACHED, R2 ARTIFACT-MATCH and R3
DOSE all pass: 12 recycle events on 12 cadenced checks, `cum_recycled` 24 =
2 × 12, dose exactly 2/32 = 0.0625 on every check with `fc1` 0/64 throughout,
and an offline recomputation of bottom-k from the logged 32-value score
vectors reproduces the logged indices on **12 of 12** events. R4 TURNOVER
fails at `repeat_rate = 11/11 = 1.00`: `[21,26] [5,26]×3 [5,9]×8` — every
consecutive pair shares an index and the recycled set never turns over once.
**The dose cap worked exactly as designed and the lesion happened anyway.**

**THE RECOVERY MEASUREMENT — the finding, and it belongs to no other run.**
Every prior ReDo trace here ran at cadence 1 and never left a recycled unit
alone for a single iteration. At cadence 5: **a re-initialized trunk unit does
not climb out of the rank-bottom of the dormancy distribution within four free
PPO updates — it sinks further.** 20 of 22 recycled units (90.9 %) were
re-selected at the next cadenced check; median rank one check later is 1 of
32; the terminal pair falls 0.086/0.094 (iter 20) → 0.050/0.037 (iter 45)
while the layer median *rises* 0.140 → 0.155. Hand-checked at the final event:
`[5,9]` at 0.0380/0.0406 against third-lowest unit 30 at 0.0708 — a factor-of-
two gap, not a marginal tie broken by sort order.

**RUNG 2, (k = 4, C = 10) — GO.** The registered escalation, taken once,
holding cumulative dose exactly constant so only the recovery window moves
(4 → 9 free PPO updates). 120 iterations = the same twelve cadenced checks,
per a reading pre-committed before any rung-2 data existed. All four pass:
12/12 events, artifact match 12/12, dose exactly 0.125 with `fc1` 0/64,
`repeat_rate` **0.909**. Re-selection fell 90.9 % → 75.0 %, distinct indices
4 → 14, top-index share 45.8 % → 20.8 % — and **the confound runs against the
result**, since larger k makes re-selection more likely under any null
(6.25 % → 12.5 %).

**REPORTED WITH NO VERDICT ATTACHED, and R4 was NOT reinterpreted.** Rung 2's
single clean break — the one pair sharing no index, which is the entirety of
what carries R4 — falls at event 2 → 3; from event 6 the set locks to
`[8,23,26,30]` for seven consecutive events. **A longer recovery window delays
the lock-in; on this evidence it does not prevent it.** A campaign at
(k = 4, C = 10) should expect a fixed four-unit lesion over roughly its back
half. Picking any fraction below 1.00 for R4 after seeing this trace would be
a threshold nobody checked against its acting range — the family of error
behind nine vacuous gates — so the registered rule stands as written and the
GO stands.

**FLAGGED, NOT EXCUSED.** Throughput ran 18.9–19.1 s/iter against the
registered 25.4 ± 2.5 s band. Outside it; §5 says flag, not disqualify; it
bears on an arm-vs-control timing comparison and on no R1–R4 gate, none of
which is a timing statistic.

**Forward correction, 2026-09-08, the throughput band above is not the
observed range.** Re-extracting every `s/iter` value logged by the two runs
this section cites, 60 from
`runs/v32_redo_bottom_k_2026-08-28/phase_r/phase_r_stdout.log` and 120 from
`runs/v32_redo_bottom_k_2026-08-28/phase_r2/phase_r2_stdout.log`, gives
n = 180 spanning 18.74 to 21.91 s/iter, median 18.93, mean 19.10. 129 of the
180 iterations (71.7 %) sit outside the 18.9 to 19.1 s/iter band the sentence
above states; phase_r on its own spans 18.79 to 19.67 and sits past that upper
bound without phase_r2's help, and the slowest single iteration is iter 34 at
21.91 s/iter, logged at `phase_r2_stdout.log:207`. What the sentence describes
is the typical iteration time, and the median does fall inside it, but as
written it is an unqualified min-to-max range and does not reproduce as one.
Nothing else in this entry moves: the registered band is
`docs/proposals/V32_REDO_BOTTOM_K_2026-08-28.md:379`, "Training must log
**25.4 +/- 2.5 s/iter**", all 180 values fall below it on either reading, the
flag stands, it is still not disqualifying, and no R1 to R4 gate is a timing
statistic.

**WHAT THIS LICENSES, exactly and no wider.** Rung 1's VOID licenses three
things: the recovery measurement quoted above; that the bottom-k mechanism is
correctly implemented, reaches the trainer's production hot path, and recycles
units certified against the logged score vectors as the rank-bottom by two
independent implementations; and taking the §8 escalation, and nothing beyond
taking it. Rung 2's GO licenses exactly one thing: launching the 4-seed
campaign at (k = 4, C = 10).

**NOT LICENSED — any of these in writing is a fabrication:** any statement
about Θ, the 0.767 bar, or the fork; **any FAIL-class inference whatsoever** —
the §10.3 FAIL licence is not triggered and cannot be, since it explicitly
requires `repeat_rate < 1.00`, precisely what rung 1 failed; the un-confounding
of v27/v28; closing the 2026-08-25 DR ReDo prescription; any claim that ReDo
is or is not a lever of any size; any claim that plasticity loss was or was not
the barrier; Hypothesis B (48k is a hard ceiling) confirmed or falsified; any
claim about other plasticity interventions (L2-init, CReLU, weight churn,
layer-norm resets, periodic full resets), other widths, other levels, or other
games.

**THE STANDING PROHIBITION IS EXTENDED AGAIN, NOT LIFTED.** Nothing in v27,
v28, v30, v31 **or v32** may be cited as evidence for or against the
plasticity-loss hypothesis. **The v27/v28 plasticity confound is NOT
discharged.** **The 2026-08-25 DR's ReDo prescription may NOT be closed as
EXECUTED-AND-NEGATIVE; it still has not been executed.** The hypothesis stands
exactly where the DR left it: diagnosed, prescribed, and untested — now with
two separately-earned findings beside it, that the fixed-threshold form cannot
be run surgically on this architecture at all (v31), and that under a rank
rule the recycled set locks into a fixed lesion, later at C = 10 than at C = 5
but on this evidence in both (v32).

**ONE NUMERAL OWED IN WRITING BEFORE THE CAMPAIGN LAUNCHES.** B1's floor of
"≥ 48 recycle events of the 50 cadenced checks" was written for C = 5. At
C = 10 a 250-iteration seed has **25** cadenced checks, so the floor must be
restated as **≥ 24 of 25** — 25 events × k = 4 = 100 units = 3.125 trunk
turnovers, identical cumulative dose. That is arithmetic implied by the
registered rung, not a new choice, but it is a numeral and numerals go in
writing before compute, not into a receipt afterwards.

## V32 CAMPAIGN RUN 2026-08-28 — 1/4 ARMED, 3/4 VOID-NO-TURNOVER, no Theta

Full write-up: `docs/research/V32_REDO_BOTTOM_K_CAMPAIGN_2026-08-28.md`.
Addendum to the registration: `docs/proposals/V32_REDO_BOTTOM_K_2026-08-28.md`
§12 (`d6a2550`). Receipts: `checkpoints/mario_1_1_v32_redo_bottom_k_seed{0..3}/`
(all four, 250 iterations, 24 saved checkpoints each);
`docs/receipts/v32_redo_bottom_k/seed{0..3}_armgate.json`.

The campaign above launched and ran all four seeds. Two adjudication defects
were found and corrected before reading a verdict, neither touching B2/B3/B4:
the campaign runner called `redo_arm_gate.py` without `--bottom-k`, silently
routing into the threshold-based path that checks `tau` against a parameter
the registration itself documents as **not read** under bottom-k — corrected
to `--bottom-k --k 4 --cadence 10`. And B1's event floor, already flagged
above as owed in writing before launch: this document proposed **≥24 of 25**
(one event of slack); the addendum written from the actual raw counts derived
**23** (two events of slack, matching rung 1's own "-2" magnitude exactly, the
same reasoning rung 1 used at its own cadence). **Neither number changes any
verdict here** — all four seeds registered exactly 25/25 events, above both.
The discrepancy between 23 and 24 is noted rather than silently resolved; §12
of the registration is the operative correction going forward.

**Result, B1–B4 exactly as registered, B4's `repeat_rate == 1.00` criterion
applied with no reinterpretation:**

| seed | events/dose (B1) | artifact (B2) | dose (B3) | turnover (B4) | verdict |
|---|---|---|---|---|---|
| 0 | 25/100, exact | 100% | 0.125 every check | 0.958 | **ARMED** |
| 1 | 25/100, exact | 100% | 0.125 every check | 1.000 | VOID-NO-TURNOVER |
| 2 | 25/100, exact | 100% | 0.125 every check | 1.000 | VOID-NO-TURNOVER |
| 3 | 25/100, exact | 100% | 0.125 every check | 1.000 | VOID-NO-TURNOVER |

**This is not a surprise the design failed to anticipate.** §6.3 of the
registration, written before compute: *"The guard fires on every real ReDo
trace this repository has ever produced... it is a gate that 100% of prior
evidence fails."* Both banked v31 Phase M logs already VOIDed on this same
criterion. Three of four seeds joining that base rate is consistent with what
was registered with eyes open, not a new failure of the design.

**NO THETA COMPUTED, AND NONE SHOULD BE INFERRED.** `Theta = best-of-4` has
one surviving seed. The registration specifies no reading for n=1 — its
ladder (§8) governs Phase-R pilot outcomes, not post-campaign per-seed B4
attrition at this granularity. Scoring seed 0 alone and calling the result
`Theta` would satisfy the letter of "run the honest eval" while violating the
purpose the cross-fit best-of-4 design exists for. **No honest-eval compute
has been spent on any of the four seeds' checkpoints.** Two next steps are
named in the write-up (score seed 0 explicitly as an n=1 exploratory reading
under a pre-registered statement of what it can support; or retire
rank-based ReDo for this stack, generalizing v31's own stopping statement) —
**neither is executed by this entry**, and the choice is not made here.

**THE STANDING PROHIBITION IS EXTENDED AGAIN, UNCHANGED IN KIND.** Nothing in
v27, v28, v30, v31, or v32 may be cited as evidence for or against the
plasticity-loss hypothesis. The hypothesis stands exactly where the DR left
it on 2026-08-25: diagnosed, prescribed, and — after five registered
campaigns — still untested to a PASS/FAIL bar. What v32 adds beside that: the
rank-rule's own turnover pathology, previously observed only in a two-rung
pilot, reproduces in 3 of 4 seeds at full length, at the only rung the
registered ladder permits reaching.

---

## V32 MECHANISM RECEIPT 2026-08-28 — the operator, not the architecture; and one v30 premise REFUTED

**Status: MECHANISM FINDING, banked under the licence that exists.** No
verdict changes class. v32 remains **VOID-UNDERPOWERED**, no Θ was computed
and none is inferred, and the standing prohibition on citing v27/v28/v30/
v31/v32 as evidence for or against the plasticity-loss hypothesis is
**unchanged**. Zero training compute; every number below is offline
aggregation over already-banked checkpoints and receipts. Decision document:
`docs/proposals/DIRECTION_2026-08-28.md`.

**The licence.** §7 of the v32 registration requires the recovery curve as
a mechanism receipt *"in every branch, including STOP"*, and §10.4 licenses
*"the mechanism finding attached to its specific void reason."* The
campaign never computed one — `phase_r/` and `phase_r2/` each hold a
`recovery_curve.json`; `seeds/` held none. It does now, at 8× the size of
both pilots combined:
`docs/receipts/v32_redo_bottom_k/campaign_recovery_curve.json` (working copy at `runs/v32_redo_bottom_k_2026-08-28/seeds/recovery_curve.json`; `runs/` is gitignored).

**This entry does NOT claim retirement of ReDo under §10.3 item 4 or §8.**
Both antecedents are false: §10.3 item 4 conditions retirement on a FAIL
(Θ ≤ 0.767) that does not exist, and §8 fires only *"if the second Phase R
also NO-GOes"* — the second Phase R GOed. What is retired below is the
**cadence-and-threshold search**, which is what was actually measured.

### 1. The dormancy score is a rank-readout of the LayerNorm gain — NEW

Spearman(`norm2.weight`, fc2 dormancy score) across the four v32 seeds:
**+0.932 / +0.943 / +0.905 / +0.773** (p ≤ 2.1 × 10⁻⁷). Trained per-unit
gains span **0.477 – 11.454** against layer means of 3.74 – 4.25.

`recycle()` in `src/training/redo.py` sets `norm2.weight[fc2_idx] = 1.0`
and `actor.weight[:, fc2_idx] = critic.weight[:, fc2_idx] = 0.0`, and zeroes
the Adam moments on the same slices. With both head columns at zero the unit
receives no gradient, so the gain stays pinned at 1.0 until those columns
regrow from zero. **The operator deposits its own recycled unit at the
bottom of the statistic that selects it.** Across all four seeds, all
sixteen units recycled at the final check read gain **exactly 1.000** and
mean |actor column| **exactly 0.000**.

Gain and outgoing-column magnitude by number of free cadence windows
(seed 2, iter 240): 0 windows → gain 1.000 / cols 0.000; 1 → 1.10–1.36;
2 → 1.78; 20–23 → 0.73–5.80; never recycled → gain mean ≈ 4.9 with mean
|critic column| **3.35 – 7.14**. The critic column is the slowest quantity
in the network to regrow and it is the one the operator zeroes.
Receipt: `docs/receipts/v32_redo_bottom_k/gain_vs_dormancy_score.json`.

**Forward correction, 2026-09-08, the never-recycled gain mean is 5.04, not
4.9.** Recomputed from the receipt this sentence already cites,
`docs/receipts/v32_redo_bottom_k/gain_vs_dormancy_score.json` (blob
`40d2bbe` at HEAD `bc3cdbe`): of the 32 rows in `free_window_profile_seed2`,
the 20 carrying `free_windows` null are seed 2's never-recycled units, and
their `gain` values sum to 100.8849 for a mean of 5.044245, which rounds to
5.0. Their median is 4.0348, so 4.9 is not a mislabelled median either.
Every other figure in the sentence stands as written: those same 20 rows
give `mean_abs_critic_col` from 3.346 to 7.1358, the 3.35 to 7.14 printed
above. Nothing in this section's argument moves, since the operator's
deposit at the bottom of the statistic rests on the recycled units reading
gain 1.000, not on this bucket's mean.

### 2. Recovery is a threshold in cadence, not an impossibility — NEW

At the campaign operating point (k = 4, C = 10; 4 seeds × 24 events × 4
units = **384 unit-observations**): **91.41 %** of recycled units are still
rank-bottom-4 one check later, median next-check rank **2 of 32**, mean
2.12, only **4.69 %** reach rank ≥ 8 and **1.30 %** the upper half.
Per seed 86.5 / 91.7 / 90.6 / 96.9 %.

Following each unit forward only while it is *not* re-recycled: **+2 checks
(19 free PPO updates) n = 28, median rank 12.0, 7.1 % still bottom-4**; and
from +3 through +23 checks the median climbs 11 → 18 with 0–8 % ever
falling back. A unit that survives one extra window does not return.

### 3. v30's LayerNorm premise — REFUTED IN ITS STATED REASON; the VOID STANDS

`V30_REDO_ARMED_2026-08-27.md:48-50` banked: *"Pre-activation LayerNorm
re-normalizes to zero-mean / unit-variance across units, every forward
pass, so no unit's activation magnitude can decay away relative to its
layer."* The learned per-unit affine gain reintroduces exactly that decay —
a 24× spread — and it is the dominant term in the score. **v30's VOID
stands**: the DR's prescribed 0.025–0.1 τ range was genuinely unreachable,
and the 2,000 zero-recycle checks are still the proof. The *reason* banked
with it is wrong and is corrected here.

### 4. v32 §8's stopping text — one clause CONFIRMED, two REFUTED

* *"does not climb out of the rank-bottom … within 9 free PPO updates"* —
  **CONFIRMED** (91.4 % at +1 check, n = 384).
* *"The recycled set cannot turn over"* — **REFUTED** (median rank 12 at
  +2 checks, stable thereafter).
* *"on this architecture"* — **REFUTED**; the measurement attributes the
  failure to the operator, which all five registrations held fixed.

### 5. What is retired

**RETIRED: the cadence-and-threshold search.** Every fixed threshold (v31:
τ = 0.10 equilibrates at 12/32 and trips the dose ceiling; τ = 0.075 is a
permanent two-unit lesion) and the rank rule at cadence 10. What v27→v32
searched was the *delivery schedule* — τ → fixed τ → surgical τ → rank-based
bottom-k — around an operator no registered rung addresses.

**NOT retired: the plasticity-loss hypothesis, and ReDo as such.** The
untested variable is the operator: do not reset `norm2.weight` to 1.0
(reset to the layer median gain), or do not zero the head columns. Testing
it is **not scheduled** and is not licensed by this entry.

### 6. F3' (the turnover gate) is a vacuous gate — logged

§6.2 defines the degenerate case as *"the recycled set never changes."*
F3'-as-coded requires a fully **disjoint** consecutive pair, which at
k = 4 of 32 demands all four units swap in one step. Verified: seed 0's ARM
rests on **exactly one disjoint pair out of 24** (iters 10→20), after which
it holds `fc2 = [8,23,26,30]` for **19 consecutive events**; seeds 1/2/3
read 0/24. The gate separates **4.2 % of pairs from 0.0 %**. Ranked by real
per-slot churn the order is seed 0 (0.135) > seed 2 (0.094) > seed 1
(0.083) > seed 3 (0.031): it admitted the top of a severity gradient by one
Bernoulli event and voided seed 2, the only seed showing late escape
(events 22–24, iters 220–240). Logged in `MISTAKES.md`.

### 7. Phase R's GO was a small-sample false positive — logged

Phase R2 ran at **exactly** the campaign's operating point
(`mode=bottom_k k=4 every_iters=10`, verified in `phase_r2_stdout.log`) and
read **75.0 % re-selection on n = 44**. The campaign at identical settings
reads **91.41 % on n = 384**. Fisher two-sided **p = 0.0024**. The preflight
that licensed 5.3 h of compute was wrong at its own operating point, and the
campaign refuted it. Logged in `MISTAKES.md`.

### 8. Capacity — NO STATUS CHANGE, and the +0.14 is unmeasured on one arm

v28 remains **FAIL** (best-of-4 0.670 against FAIL ≤ 0.767 / PASS ≥ 0.80).
Nothing here moves it. Two facts are added to the record because a later
document must not cite the +0.14 without them:

* `runs/v29_stability/f0_ladder/ladder.csv` is 97 lines — 4 runs × 24
  iters, **all v28**. **No v27 corrected ladder exists.** Both v27 points
  ever spot-corrected moved **up** (+0.08, +0.21) and **v27 seed 2, the
  0.530 that is the best-of-4 anchor, has never been re-scored.** The sign
  of the v27→v28 delta is unmeasured.

  **Forward correction, 2026-09-08, superseded twelve lines below and left
  standing.** v27 seed 2 was re-scored the same day, and the sign of the v27
  to v28 delta was measured. `git blame` puts this bullet in commit
  `507f908`, 2026-08-28T13:06:43-07:00; the V27 CORRECTED LADDER entry that
  follows this one, commit `635ffd9`, 2026-08-28T18:27:41-07:00, records
  seed 2's recorded 0.530 correcting to 0.460 and displaced, and a corrected
  delta of +0.170, positive. Its write-up records the same correction, that
  the old best-of-4 anchor of 0.530 at seed 2 corrects to 0.460 and is
  displaced by seed 1:
  `docs/research/V27_CORRECTED_LADDER_2026-08-28.md:33-34`. The
  sentence above is the record of what the ledger held for the five hours
  and twenty-one minutes between those two commits; the entry below is the
  current reading.
* The seed-level coherence argument in the v28 verdict does not survive the
  F0 correction: recorded per-seed [0.45, 0.23, 0.37, 0.67] gives
  χ²(3) = 41.45, p = 5.2 × 10⁻⁹; split-sample-corrected
  [0.64, 0.50, 0.58, 0.67] gives χ²(3) = **7.02, p = 0.071** —
  indistinguishable from four seeds at one value. The anchor seed (seed 2)
  corrects to 0.58 against 0.64 and 0.50.

**The 0.767 bar does not move.** It is quoted from here on with its
provenance attached: it is 46/60 at eval seed 0, shared-stream, one worker,
never measured under the two-seed per-episode protocol it gates.

## V27 CORRECTED LADDER 2026-08-28 — the capacity delta measured two-sided: +0.170, campaign registrable

Full write-up: `docs/research/V27_CORRECTED_LADDER_2026-08-28.md`. Receipts:
`runs/v27_corrected_ladder/` (192/192 ok, 0 bad, 5,257 s, protocol
byte-identical to the receipted v28 F0 job).

**v27 split-sample best-of-4 = 0.500** (seed 1; the recorded 0.530 anchor,
seed 2, corrects to 0.460 and is displaced — the recorded per-seed ranking was
itself a selector artifact). Against v28's banked same-estimator 0.670:
**corrected delta +0.170**, larger than the uncorrected +0.14. Both
spot-corrections cited in the direction review reproduce exactly (0.290→0.500;
0.120 vs 0.110).

**Forward correction, 2026-09-08, one spot-correction is exact and the other
is not.** The write-up this entry cites distinguishes the two, and this
summary does not:
`docs/research/V27_CORRECTED_LADDER_2026-08-28.md:31-33` reads "seed 1's
0.290 → 0.500 spot-correction matches this ladder's 0.500 exactly; seed 0's
0.120 spot matches 0.110 within one episode." The sentence above applies
"exactly" to both pairs. It prints both raw figures, so the 0.010 gap on
seed 0 stands beside the word, and no number moves: the accurate summary is
that one pair reproduces exactly and one reproduces to within one-episode
resolution. Neither the +0.170 delta nor the fork below depends on which
qualifier is used.

**The §4.2 fork, read as registered:** 0.500 ≤ 0.570 → a capacity campaign is
REGISTRABLE, subject to all seven §4.3 preregistration items and all three §5
process repairs before any training arm launches. The delta earns the
registration, not the conclusion — n=4 best-of-4 with mixed per-seed deltas
underneath; §4.3 item 4's power statement (Δ ≈ 0.165 detectable at 80% at the
registered n) governs what the campaign itself could show, and the measured
delta sits almost exactly at that detection threshold.

**Forward correction, 2026-09-08, 0.165 is not the threshold at the
registered n; the registration's own item 4 computed 0.25 and read the
measured delta as short of it.** The Δ ≈ 0.165 figure traces to
`docs/proposals/DIRECTION_2026-08-28.md:497`, where item 4 of the seven-item
template states it "At n₁ = 100 / n₂ = 60", the Monte-Carlo power reading of
the honest gate at that document's lines 224 to 232, where n is a count of
evaluation episodes and not of seeds. The capacity design that was in fact registered landed 30
minutes after this entry, commit `af054bf`, 2026-08-28T18:58:11-07:00,
against this entry's `635ffd9` at 18:27:41, and filled item 4 in for itself:
`docs/proposals/V33_CAPACITY_2026-08-28.md:59-63` computes "At n = 4 seeds,
best-of-4 against v28's 0.670, the design detects Δ ≥ ≈ +0.25 at 80% power;
the measured dose step was +0.170", and reads that as a design that cannot
reliably see the predicted effect rather than one sitting at its detection
threshold. The figure governing what the registered campaign could show is
therefore Δ ≥ ≈ 0.25, and the measured +0.170 falls short of it. The §4.2
fork above is unaffected: 0.500 ≤ 0.570 still makes a campaign REGISTRABLE,
and the registration did state its own shortfall, which is what item 4
requires.

## V33 CAPACITY 2026-08-29 — MARGINAL at Θ = 0.780; the three-point dose curve is the deliverable

Full write-up: `docs/research/V33_CAPACITY_VERDICT_2026-08-29.md`.
Registration: `docs/proposals/V33_CAPACITY_2026-08-28.md` (seven §4.3 items,
both preflights receipted before launch). Receipts: `docs/receipts/v33_capacity/`.

**Θ₃₃ = 0.780 (best-of-4, split-sample standing estimator), Θ_adj = 0.730.**
Bar readout per the registration: **MARGINAL (0.767, 0.80) — reported as
MARGINAL, licenses nothing.** Θ_adj sits below even the FAIL bound, so within
the measured winner's curse this result is indistinguishable from sub-bar.
Registered secondary: dose-response **improving** (+0.110 over v28).

**The deliverable: the first same-estimator dose-response curve in this
line — 48,135 → 0.500, 72,039 → 0.670, 95,943 → 0.780. Monotone,
decelerating (+0.170 → +0.110).** Capacity is a real, measured lever on this
recipe across a 2× parameter range. Per-seed dispersion stays large
({0.78, 0.47, 0.41, 0.56}); best-of-4 is a max statistic and seed 0 carries
the headline, exactly as the registration's power statement pre-stated.

No follow-on capacity campaign is licensed without a registered design
change (more seeds or a bar renegotiation) — the registration's own item
4(b)/item 3, applied. Attempt-1 VOID (inert-armed ReDo refused at iter 40
by the arming deadline — the guard's first live save) and the accidental
concurrent eval chain (verified harmless, 192/192 clean) are receipted in
the write-up and MISTAKES.md.

## SUBSTRATE 2026-08-29 — trunk-plus-heads under offline BC: FAILED main, PARTIAL control; the 104/12 decomposition is the deliverable

Full write-up: `docs/research/SUBSTRATE_VERDICT_2026-08-29.md`.
Registration: `docs/proposals/SUBSTRATE_RUN_ADDENDUM_2026-08-29.md` (main
§1–§5 pre-compute; control Addendum 2 post-main-verdict, pre-control-
compute). Receipts: `docs/receipts/substrate/`. Every number dual-derived
from raw per-seed JSONs by two sessions, verifier blind, exact agreement
both rounds.

**Main run FAILED** (shared-trunk multi-head, offline BC on banked strict-
success pairs): 42 strict clears vs the like-for-like 158 (Addendum-1
threshold, re-derived from named receipts at verdict time), all four
levels collapsed, 1-2 and 1-3 at zero. **Licenses no interference claim**
— the design compared offline BC against online-RL specialists, two
variables at once (MISTAKES `[confound]`, new category, caught by the
blind verifier at verdict time).

**Control PARTIAL** (four separate nets, identical trainer/defaults/eval,
per-level exposure identical at 37,834 leading pairs): S_sep = 54.
**The decomposition: of the 116-clear gap, the training method costs 104
(158 → 54); sharing costs a net 12 (54 → 42).** Sharing is real,
level-specific, and bidirectional — +20 transfer INTO 1-1, −14/−18
interference on 1-3/1-4; 1-2 is 0 in both arms and discriminates nothing
(offline BC cannot clear it at this exposure at all — a colder-start
replication of the banked imitation-elimination result). Neither
"interference confirmed" nor "interference refuted" is banked.

The interference question at strength needs both arms RL-trained —
expensive, operator's call, not registered. Cost of everything above:
~26 minutes of machine time.

## BUBBLE BOBBLE MESEN CROSS-CHECK 2026-09-01: HELD

The banked `chain_overnight` rounds 1-3 tape (1,268 actions, 5,072 gameplay
frames, plus the 1,816-frame cold-boot prefix that reproduces
`Bubble Bobble (USA)_start.state.bin` byte-exact) replayed on Mesen 2 from
power-on clears rounds 1, 2 and 3 within one frame of nes_core's
3112 / 5186 / 6961, lives 3 throughout: exactly on those frames under the
same-emulated-frame-count alignment (Mesen row i+1) and one frame earlier
under the same-tape-byte alignment (Mesen row i+2), the two alignments the
receipt's stats script reports side by side. Lives agree on 6,964/6,964 frames
under the second alignment and 6,963/6,964 under the first, and RAM differs by
median 24 bytes per frame under a one-frame tolerance that spans both. A
same-day report (`mesen-parity-second-game.md`) recorded NOT HELD with Mesen at
GAME OVER by frame 4,032; that run fed the tape at input phase 0 and omitted
the 4-frame materialize step of `tape_replay.py:249`, and is withdrawn. Its §3
claim that `frame_skip=4` native stepping is not equivalent to 4x
`frame_skip=1` is also withdrawn: they are byte-exact on all 1,287 rows once
the materialize step is included.

Receipts: `docs/receipts/parity/bubble_bobble_mesen_2026-09-01/` (30 files
under manifest `SHA256SUMS.ruling`, plus the ruling itself as `RULING.md`).
The per-frame table is `corrected_pair_stats.log` and
`corrected_pair_stats_part2.log`; the nes_core-side clear frames and the
byte-exact fs=1-vs-lineage check are `nescore_fs1_corrected.log`.

This is the second input-driven Mesen receipt and the first on a bank-switched
mapper. It does not license a byte-identical claim, and it says nothing about
pixels: every comparison here is CPU RAM.

## SMB FULL-LENGTH MESEN CROSS-CHECK 2026-09-03: NOT HELD, and where it breaks

The banked flagship tape (`full_tape.npy`, sha256
`38ae326e65104381794726acc6edb5939c9e92169f3db3435dddda3496a75464`, 124,808
frames, the cold-boot-to-princess Super Mario Bros run) has now been replayed
on Mesen 2 in full. Until today the longest Mesen replay of it was 12,000
frames, 9.6% of the tape, and that prefix HELD (receipt
`docs/receipts/parity/smb_mesen_2026-09-01/MANIFEST.md`, quoted in the README's
FIDELITY paragraph and in `docs/proposals/parity_coverage_map.md`). The full
length does not.

nes_core and Mesen agree on world, level, opermode and lives at **15 of 32
level boundaries**: every boundary from 1-1 through 4-3, 54,536 frames of
agreement, 8 to 10 differing RAM bytes at those boundary rows. They then fork
inside 4-4 and never rejoin. First sustained lives disagreement frame 58,166
(nes_core 2, Mesen 1); first sustained opermode disagreement frame 59,302
(nes_core playing, Mesen game over); first sustained world/level disagreement
frame 59,673 (Mesen back at the title screen). At the end of the tape nes_core
reaches the ending and Mesen is at the title screen. Mario dies on Mesen inside
4-4 on a frame he survives on nes_core.

**Forward correction, 2026-09-08, the fifteen agreeing boundaries are byte
exact.** "8 to 10 differing RAM bytes at those boundary rows" above is an
artifact of the row alignment the 2026-09-03 run picked, not a property of the
two cores. That run's sort key ranked alignments on median differing bytes
before byte-exact rows, so it took offset 0 (2 byte-exact rows, median 476.0)
over offset +1 (27,714 byte-exact rows, median 468.0). At offset +1 all fifteen
agreeing level boundaries, 1-1 through 4-3, are byte for byte identical. The 8
to 10 bytes seen at offset 0 are `$0009` and `$077F` off by one plus SMB's
7-byte LFSR at `$07A7` to `$07AD` shifted one step, which is a one-frame offset
visible in the data. The divergent region is unchanged, the tape still does not
hold past 4-3, and `parity_held` is still `false`. Receipt:
`docs/receipts/mesen/fork_54536_2026-09-08.md`.

**Forward correction, 2026-09-08, the opermode gloss is inferred.** The frame
numbers and the raw codes above are exact against
`docs/receipts/parity/smb_full_2026-09-03/parity_receipt.json`'s
`gameplay_divergence` (opermode nes_core 1, Mesen 3, sustained from frame
59,302). The English reading is not receipted at the same strength. README.md
documents `$0770` as play = 1 and victory = 2, verified empirically, and no
file in this repo assigns a meaning to opermode 3. Read "Mesen game over" as
inferred from the value, not as a decoding with a receipt behind it.

**The scope of the standing claim is therefore narrowed: parity verified
through 4-3, divergent from 4-4, cause not yet attributed to either emulator.**
The README's FIDELITY paragraph carries the same qualifier.

**Forward correction, 2026-09-08, the last clause of the scope line above is
superseded.** Parity verified through 4-3 and divergent from 4-4 both stand.
"Cause not yet attributed to either emulator" does not: the cause is
attributed, and it is ours. The correction below carries the mechanism and the
receipt.

The cause is deliberately not attributed. The tape is open loop: 31,202 masks
found by search against nes_core's own timing, replayed with nothing anchoring
them, and the repo already names that brittleness for Castlevania
(`scripts/tracing/nes_core_cv_ram_dump.py`). A replay drift on either side and
a core fidelity gap produce the same signature here, and nothing in this
receipt separates them. What is new is where it bites for SMB: 16 minutes in,
not at a transition, on a death.

**Forward correction, 2026-09-08, the fork is attributed, and it is ours.** The
divergence past 4-3 is a replay drift in where nes_core ends a frame, not a
fidelity gap in either core's CPU or PPU. `NESEnvironment::advance_one_frame`
(`nes_core/src/python.rs:1031`) runs a fixed 29,781 CPU cycles per env step
while an NTSC frame is 29,780.5, so both the per-frame RAM snapshot and the
button-mask write creep forward through the PPU frame at 1.5 dots per frame. At
frame 55,099 the snapshot creeps across the middle of a `JSR`, which is
cosmetic; at frame ~57,080 the input write creeps across SMB's controller
strobe, which is not, and from there the open-loop tape is read one game frame
late and cannot survive. The paragraph above is right that the 2026-09-03
receipt did not separate a replay drift from a core fidelity gap; a later
measurement did. Two independent refuters, one reproducing the measurement from
raw tooling and one checking every hardware claim, both returned
`refuted: false`. Receipt: `docs/receipts/mesen/fork_54536_2026-09-08.md`. A
fix is prepared and queued, not landed
(`docs/receipts/mesen/fork_54536_2026-09-08.diff.txt`);
`--hw-flags frame_anchor` on its own does not rescue this tape, because its
31,202 masks were searched against the fixed-cycle frame and are bound to it.

**Forward correction, 2026-09-09: the frame length is a named property of every record now.** The env's default step is 29,781 CPU cycles per frame against the hardware's 29,780.5, so every provenance record now carries a `frame_mode` of `fixed_29781` or `hw_anchor` (absence in an older receipt means `fixed_29781`), the parity gate refuses a receipt whose mode differs from its tape's lineage, and every committed tape and baseline was searched under the fixed count and stays valid under it (`3f5d893`, `src/utils/frame_mode.py`, `src/utils/parity_gate.py`).

This is not the withdrawn 2026-09-01 Bubble Bobble NOT HELD, which was wrong
because the tape went to Mesen at the wrong input phase and without the
materialize block. Four things in the receipt rule that class out: the input
phase was swept over 4 phases x 5 row offsets rather than assumed (phase 1
offset 0 wins by nearly 3x on median differing bytes, and the sweep is
deterministic across three runs); a wrong phase breaks at frame 1, whereas
these two sides agree on every gameplay byte at 15 consecutive boundaries
first; re-scoring row offsets -2 to +2 over all 124,809 rows finds no offset
that rescues it; and the tape reproduces its own lineage byte-exact at
`frame_skip=1` against the native `frame_skip=4` replay at all 32 boundaries
before any Mesen time is spent.

**Forward correction, 2026-09-08, "deterministic across three runs" has no
receipt.** The committed evidence for this sweep is one pass.
`parity_receipt.json`'s `phase_sweep` holds 20 rows, 4 phases by 5 row offsets,
under a single `produced_at_utc` of 2026-09-04T01:43:21Z, and
`mesen_parity_run.log` carries those same 20 sweep lines once, in order, with
no repetition. The receipt's own `MANIFEST.md` describes this rule-out as four
Mesen runs at phases 0, 1, 2 and 3, one per phase, never the same phase
repeated for a determinism check, and nothing else in the repo states three
runs of it. Read the sweep as measured once over four phases and five row
offsets. The phase 1 offset 0 result and the other three rule-outs in this
paragraph are unaffected.

Receipt: `docs/receipts/parity/smb_full_2026-09-03/` (`parity_receipt.json`
with `parity_held: false`, `MANIFEST.md`, `SHA256SUMS`, the instantiated Lua
and both run logs). Tooling: `scripts/mesen_parity.py`, one command, which
records `input_phase_source` as swept or pinned so a reader can tell a
measurement from a declaration.

Consequence for banking: `src/utils/parity_gate.py` now refuses to bank any
tape without a full-length receipt whose `parity_held` is true, and under that
gate the flagship tape does not qualify today. `scripts/assemble_full_run.py`
would refuse to write `receipts.json` for it and would leave
`PARITY_REQUIRED.json` instead. That is the gate working, not a regression in
the solve: the 124,808-frame run itself is unchanged and still receipted at
`docs/receipts/full_run/`.

## ADDENDUM 2026-12-18 -- PURITY COUNTS AND FIDELITY CHANGES AFTER THE 2026-12-17/18 AUDIT WAVE: the engine-purity numbers moved, and fidelity behavior changes landed with no oracle receipt

Filed as a dated addendum per this ledger's rule; nothing above is edited
in place. Correction 1 attaches to the ENGINE PURITY 2026-08-27 entry
(its Counts paragraph at lines 1344-1349 at filing time). Items 2
and 3 cover emulator behavior the ledger had no entry for; it was
checked before filing and carries no VRC, IRQ or APU-fidelity entry to
amend.

1. **Purity counts (ENGINE PURITY 2026-08-27).** Original: "21 sweep
   findings ruled SEMANTIC-and-UNWITNESSED, covering **27 individual
   constants across 11 games -- all 27 now annotated**" and "**Reward
   arithmetic changed: 0.** 12 Python sites corrected. 24 enforced
   quarantined-address sites now disclosed." (lines 1345-1349). The 21,
   the 27, the 12 Python sites and "reward arithmetic changed: 0" still
   stand. What changed: the 2026-12-17 audit found seven Zelda
   live-shaping addresses that had been live in `rewards.rs` all along
   but sat in NO quarantine block and carried NO provenance tag, so the
   scan never counted them; the audit tagged them in place and appended
   them to the configs' quarantine lists (the Z1 fix), which is the
   moment they became enforced sites. Current verified counts, counted
   from the tree at filing: **34 annotated constants** -- the original 27
   plus the seven new addresses `$0627/$0656/$0657/$0659/$0664/$0667/
   $0668` (the second block declares ten consts, of which `RAM_SWORD`
   aliases `RAM_INVENTORY_START` at $0657 and `RAM_BOMBS`/`RAM_KEYS`
   restate already-annotated addresses) -- and **31 enforced disclosed
   sites** (cap raised 24 -> 31, same justification shape as 17 -> 24:
   the enforcement surface grew, no new breach landed). Evidence:
   `nes_core/src/rewards.rs:607-656` (second Zelda block,
   `PURITY: UNWITNESSED-EXTERNAL (2026-12-17 audit)`, consts at
   :647-656), `configs/zelda.yaml:89-95` (the seven `q_` entries),
   `docs/purity/engine_quarantine_disclosures.yaml:67-76`
   (`max_enforced_sites: 31`) and its 31 rows = 21 LIVE_UNRETRACTED +
   5 MEASUREMENT_INSTRUMENT + 5 FIDELITY_TRACE. The new block's own
   comment names the largest open exposure and it is repeated here so
   it stops living only in a source file: map_compass pays 200 per new
   bit on $0667/$0668 and magic_key 500 on $0664 against zero in-repo
   measurement, and the zero-or-verify operator decision is recorded
   nowhere yet.

2. **VRC IRQ: not changed.** The audit rewrote the `vrc24.rs` and
   `vrc6.rs` IRQ counters to count down and divide cycle mode by three,
   and an earlier draft of this item registered that as a fix. The code
   that landed does not carry the rewrite. The hardware counter counts up, trips
   past 0xFF and reloads from the latch, and cycle mode clocks it every
   CPU cycle, which is what the code did before the audit and does now.
   The two counter files differ from before the audit only in tests that
   pin this: `irq_counter_counts_up_and_trips_past_ff` and
   `irq_cycle_mode_clocks_every_cpu_cycle`. Still true: no VRC ROM is in
   any oracle tape, so the model has no oracle receipt either way.

3. **APU sweep overflow-mute added (new; no prior ledger entry).** A
   pulse channel is now silent while its sweep target period is above
   0x7FF, whether or not the sweep is enabled. The period register keeps
   its last value. The mute is computed from the registers each time and
   is not stored, so savestates are unaffected and a restore loses
   nothing. Test: `sweep_target_overflow_mutes_while_it_holds` in
   `nes_core/src/apu.rs`. It changes audio only and carries **no oracle
   receipt**; status **oracle-validated-pending**.

4. **A cited oracle is absent from the repo (found by the 2026-12-18
   docs audit).** The *CONTRA LOCK ROUTE A+B 2026-08-27* entry cites
   `runs/contra_lock2/_LANDING/replay_check.py` as the tool that
   independently re-verified 12 of 12 wall tapes with zero life losses
   (CLAIMS.md:3424; `docs/research/CONTRA_LOCK2_2026-08-27.md`
   §9/§10/Receipts), and the file is present in neither the working
   tree nor git history -- it lived under gitignored `runs/` and was
   never copied in, so that receipt is currently unauditable. A
   reconstruction now exists at `scripts/replay_check.py`, rebuilt from
   the citations and from `scripts/replay_sweep.py`'s conventions, and
   carrying a PROVENANCE banner that states it has not produced the
   banked receipt. **The original 12/12 receipt remains unverified
   until that reconstruction is re-run against the tape set**; the
   tracked research document's numbers are untouched and still rest on
   the missing artifact.

No banked claim above is retracted by any of the four. Correction 1
widens a disclosure the entry already framed as the gap and moves two of
its own numbers; item 2 records a change that was withdrawn and item 3
one the ledger had never numbered; correction 4 registers a cited exhibit
the repo never contained -- which is why they are registered here
rather than patched onto an entry that does not exist.

5. **Wave 10 (2026-12-18, later the same day): three expansion-audio
   chips, two PPU fidelity behaviors, the MMC1 CHR-RAM bit, and an
   adjudication that caught two defects before they shipped.** Filed
   here because each changes CPU- or audio-observable behavior the
   ledger has no entry for, and because item 4's reconstruction is
   wave-10 work. Written without compiling; built, run and repaired
   before landing on 2026-12-19 (see the MISTAKES.md entry of that date).

   - **N163 (mapper 19), Sunsoft-5B (mapper 69), VRC7 (mapper 85)
     audio implemented** per `docs/design/expansion_audio_2026-12-18.md`.
     Output-only paths; every calibration constant is marked CALIBRATE
     and the VRC7 patch ROM is an explicitly-marked structural
     placeholder until the published table is lifted. Adjudication
     caught that the 5B mixer used an equality gate instead of the
     datasheet AND-with-disabled-tied-high rule (audibly identical for
     solo square waves, wrong under tone+noise mix) -- replaced, with a
     discriminating test. Adjudication also caught that two chips'
     first "legacy savestate decodes" tests used serde_json, which is
     self-describing and proves nothing about the positional bincode
     envelope; replaced with full-envelope round-trips. Those round
     trips still passed while no older savestate of mapper 4 would load
     (19, 69 and 85 had the same defect), because they only read blobs
     the new code had written. The new fields now travel in their own envelope component
     (`mapper::StateExt`), so older blobs decode as before: 205 banked
     states load to the same RAM as on the previous core.
     The VRC7 work also settles the `$9010`/`$9030` aliasing audit
     finding M12 for the audio arm (banking arms byte-identical).
   - **PPU**: OAMADDR is now zeroed during dots 257-320 of rendered
     lines (mirrored in the per-dot, fast-path, and closed-form
     execution paths), and sprite evaluation after the 8th sprite
     follows the documented m-freeze/63→0-wrap quirk. MMC5's scanline
     counter is clocked once per rendered scanline by a new PPU-side
     `on_rendered_scanline` emit at dot 320; the PPUCTRL-heuristic
     forwarder is deleted. All three carry Mesen-pending notes.
   - **Cartridge gains `chr_is_ram`** (set at load by the zero-CHR
     convention, deliberately not serialized -- re-derived provenance),
     closing the exactly-8KB CHR-ROM-vs-RAM hole in the MMC1
     pattern-table write gate. An incidental find during the same edit:
     `chr_is_writable` had been placed as a non-trait method inside
     `impl Mapper for Mapper1` -- the tree did not compile before this
     was moved into the inherent impl.
   - **The correction-4 reconstruction was itself wave-10 work**,
     adjudicated (parses clean; unexercised -- the tape artifacts are
     gitignored and absent locally). The zelda override configs now
     carry `reward_id: zelda` (verified inert post-merge); iq_distill's
     train-set headline is now labeled honestly; five further test
     files pin mesen_parity's boundary-row formula, the composite
     pad-arm adapter, RSSM `first_prev_action`, metrics_sink episode
     containment, and run_manifest tmp uniqueness.

   Nothing above is retracted by this item; the campaign's receipt
   surface is `PR_DESCRIPTION.md` and the handoff runbook is
   `HANDOFF_2026-12-18.md`, both in-tree.
