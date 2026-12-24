# Neural Entertainment System

A macOS / Apple-Silicon NES emulator built to be pointed at a game and left to
beat it. A purpose-built Rust core (`nes_core`, Mesen-checked fidelity,
microsecond save-states, 37 mappers, 790 of 796 library ROMs booting into a
live screen) is driven from Python by two systems that share it: a generic
Go-Explore **solver** that searches its way through a game live on stream, and
a PPO **trainer** whose policies are graded by the strictest published
evaluation protocol. The solver has beaten Super Mario Bros end to end (cold
boot to the princess, every input receipted) and the trainer's honest number
on
World 1-1 is 0.65. Those two sentences describe different achievements, they
are filed in different ledgers, and every result below carries the label of
the ledger it belongs to.

**Live Zelda navigation.** In the [M4 Max ablation study](docs/receipts/zelda_live/README.md),
a pixel-based CNN with a hand-selected color mask cleared two consecutive
overworld exits in 61 of 72 trials. A follow-up that inferred the mask
from training images cleared 53. After 20 frames of forced sideways input,
they finished 50 and 45 times respectively. This short navigation test
starts from an equipped save. All 1,200 controller replays were verified.

**Zelda exploration experiment.** The [continuous adventure pilot](docs/receipts/zelda_adventure/README.md)
lets the solver revisit earlier areas and try unexplored exits. A 639-input
route replays from a sword-equipped overworld save with matching RAM,
nametables and video frame. This is an exploration result. A full run from
power-on and an ending check remain open. With the local ROM and save,
run `.venv/bin/python scripts/verify_adventure.py`.

**What travels with this repo, and what does not.** The Super Mario Bros.
clear ships as a committed artifact (tape, per-level receipts, and sha256, in
`docs/receipts/full_run/`), and so does the library count
(`docs/receipts/rom_census/full_census_2026-09-08.md`). Two of the claims
above do not. "Microsecond save-states" was benched into
`runs/emulator_bench_2026-07-20.json`, and 0.65 is read from
`checkpoints/mario_1_1_tile_gate_v2_consolidate/eval.jsonl`; `runs/` and
`checkpoints/` are gitignored, so neither file has ever been committed and
neither ships here. The first now has a committed re-run:
`docs/receipts/readme_uncited_2026-09-09/bench_save_restore_2026-09-09.json`,
taken at `6cfbac4`, medians 1.791 us save and 1.125 us restore, which confirms
the microsecond range. Its percentiles move with machine load, so it confirms
the range rather than the figures quoted under *Performance*. The checkpoint
behind 0.65 is not published at all, and retraining does not reliably land on
a given clear rate, as the B4 rows under *Where it stands today* show. Both
numbers are stated on the record below, not on a receipt you can re-run.

Hereafter, **NES** refers to this project (Neural Entertainment System); the
original 1985 console is referred to by its full name to disambiguate.

## Where it stands today

### Apple Silicon research and branch audit

The [Zelda pixel pilot](docs/receipts/zelda_pixel_pilot/README.md) compares
a single image with four successive frames on the M4 Max. On a separate
route the networks matched 16.73% and 14.84% of demonstrated actions,
respectively. The experiment measures imitation on two exploratory routes.
Game completion and generalization to new starts remain open.
The same report covers emulator scaling, MLX versus MPS, and five local
vision-model decisions through llama.cpp.

At `faa4d47`, the release build and 639-input replay passed. The focused
room, solver, Zelda and replay suites passed 791 tests with three skips.
Rerunning the packaged pilot reproduced all six accuracy results.

GitHub advertised only `main` during the audit. The original local refs
retain their pre-rewrite history. Each original tip has the same Git tree
as its corresponding mstits commit in the integration history. The
different commit IDs explain why Git can still list the old refs under
`git branch --no-merged`. Keep new work based on the integrated history.

| Local branch | Original tip | Equivalent tip | Merge into main |
| --- | --- | --- | --- |
| `contra-lock-b-o2` | `ec21587` | `7ba77e0` | `778424c` |
| `league-integration` | `663b636` | `7989d6a` | `eb69a15` |
| `park/archive-tier-2026-09-03` | `4eae05d` | `42876eb` | `ac14241` |
| `wip/onboarding-gate-2026-08-26` | `f8a0a0b` | `f830a98` | `1051117` |
| `ws2-t1-arming` | `f9d3b5d` | `cfc8ed3` | `eb69a15` |
| `ws3-show-stream` | `c66a352` | `c6e6cd3` | `eb69a15` |

To check a pair where both histories are available, run
`git diff --exit-code ec21587 7ba77e0` and
`git merge-base --is-ancestor 7ba77e0 main`. Both should exit zero.

### Integration status, 2026-12-23

The macOS release build passes. The six local branches are integrated.
The onboarding checks were already present on main. The league work adds
a resumable show scheduler, overlay validation, telemetry, a watchdog,
and detector corpus tools. The two-segment scheduler self-check passes.
Live deployments still need to supply their component commands.

Go-Explore now compresses older states in memory by default. Disk spill
is optional. The new `latch` objective compares persistent changes against
a no-input replay and affects both selection paths. Lock objectives stay
off by default. See [solver storage and diagnostics](docs/solver_storage_and_diagnostics.md)
for flags, test inputs, and the scheduler self-check.

| Check | Verified result |
| --- | --- |
| Clean Python checkout at `e43f94b` | 7,284 passed, 361 skipped, zero failures |
| Rust library after the mapper fix at `ac78e81` | 756 passed, one ignored |
| Python-enabled Rust suite | 827 passed, one ignored |
| CPU validation | All 8,991 trace instructions matched |
| Emulator parity | 146 passed, three skipped, one expected failure, one deselected |
| Focused integration tests after rebuilding | 368 passed, seven skipped |
| Library boot check | 790 of 796 showed motion, including every tested mapper 7 image |

These suites overlap. The clean run excludes machine-local inputs.
With local data, five timing and replay failures passed on rerun. The
historical 1-2 checkpoint was unavailable, so the original weights remain
unverified. A local, untracked profile also triggered the reward baseline
check. That check passed with the committed profiles alone. The
[compatibility section](#compatibility) explains the separate single-frame
check that still flags dim screens. See the
[mapper 7 results](docs/receipts/rom_census/axrom_recheck_2026-12-23.md)
for the eight restored boots.

### Research results

Three headline results. The first two carry ledger labels. `CLAIMS.md` is
authoritative for what each label means and what may be said about it, and
*The claims ledger* below is the short version. The third is the fidelity
floor the other two stand on. Where the project is going next is in
`docs/proposals/TOTALITY_BASIS_2026-08-08.md` (what "any game" would actually
take), `docs/proposals/STRATEGY_2026-08-14.md` (supersedes the day-30 framing),
and `docs/proposals/DIRECTION_2026-08-28.md` (the current direction, with
failable gates).

### 1. [EXHIBITION] The search system beat Super Mario Bros: the whole game

From an actual cold boot (reset, title screen, START press) through all 32
levels to the "THANK YOU MARIO — YOUR QUEST IS OVER" ending, as one verified
controller tape with per-level receipts and a deterministic sha256
([release with video, tape, and receipts](https://github.com/mstits/neural-entertainment-system/releases/tag/smb-complete-v1)).

![The finale: Bowser's bridge, the axe, the princess](docs/media/run_finale_princess.gif)

*The final minutes of the verified run (EXHIBITION, search output, not a
learned policy): 8-4's pipe maze, Bowser's bridge, the axe, the rescue.*

A Go-Explore solver (deterministic Rust emulator, microsecond save-states,
first-return-then-explore over a cell archive) beat **all 32 levels**, and
the whole run is one verified artifact: a single controller tape from an
actual cold boot through every level to the ending. **31,202 inputs, ~35
minutes of gameplay, zero state loads, every level boundary receipted, and a
deterministic sha256 across replays** (`docs/receipts/full_run/receipts.json`
records all of it; `state_loads: 0`, `cold_boot: true`). Re-verified
2026-09-01 on the current build: the tape replays to the ending with all 32
level boundaries matching the receipt
(`docs/receipts/full_run/replay_2026-09-01.json`). Scope note, so the two
receipts are never merged into one claim: that re-verification is the tape
replaying on **this repo's own core**; the independent Mesen cross-check
holds only **through 4-3 and diverges from 4-4, cause unattributed**
(`docs/receipts/parity/smb_full_2026-09-03/`, `parity_held: false` -- details
under FIDELITY below). The 31 KB tape, per-level
receipts, and ending frame live in `docs/receipts/full_run/`; the three-round
research trail that cracked the looping mazes and the final pipe-maze is in
`docs/research/`.

**It was finished live.** The last stretch (5-3 through the 8-4 finale)
fell in the streaming show (`make show`) on the night of **2026-07-28/29**,
with 8-4 itself taking 56 minutes and 1.19M archive cells in that sitting
under the coverage recipes
(`runs/live_show/smb_4_4_micro/lvl_8-4/progress.jsonl`). Every
banked level solution was then replayed and re-verified to advance the
world/level pair (`runs/live_show/smb_4_4_micro/chain_verify.json`).

This is the machine *solving* the game, in the tradition of the ALE "Brute"
and the TAS community: real, rigorous, always labeled as search, and never
presented as learning.

**One game beaten so far.** Bubble Bobble is the second campaign in flight
and stands at **round 98** solved and banked contiguously, with round 99
split and 99-0 solved, 99-1 (the boss room) open
(`docs/receipts/bubble_bobble_chain_census_2026-09-02.md`, from
`runs/bubble_bobble/chain_day2f/chain.jsonl` and
`runs/bubble_bobble/chain_day2g/chain.jsonl`); Castlevania is at **blocks
0-2 of ~18** (`docs/proposals/TOTALITY_BASIS_2026-08-08.md`, wall row 3;
nothing has banked past block 2 under `CLAIMS.md`'s
`FORGE-GRANT-cv_hall-2026-09-01`, whose addenda through 2026-09-07 read
`banked` empty, one granted block of five spent, and the campaign verdict
STALLED). Those are the honest counts, not forecasts.

### 2. [LEARNED] World 1-1, cleared at 0.65 under the honest protocol

The learned ledger's headline is one level, and it is measured under the
research-standard bar: cold power-on for 1-1 (whose entrance state is
power-on equivalent), a declared entrance state for every other level, zero
mid-episode state loads, greedy action selection, 25% sticky actions, 0–16
frame start jitter, single-life scoring, two seeds, greedy *and* sampled
both reported (Machado et al. 2018;
`CLAIMS.md` fixes the episode-count floor at 50 per seed, and every run
declares the count it used).

The campaign's receipt table is reproduced here **in full**, failures
included; these are the same five runs that head
`docs/research/B5_PREREG_2026-08-08.md` (where B4 v2 was still in flight at
the time of writing and its verdict has since landed).

| Run | What it measures | Episodes | Result |
|---|---|---|---|
| B1 | 1-1 tile policy, cold greedy, two seeds | 50 + 50 | **0.65 pooled** (0.56 / 0.74 per seed) |
| B2 | the same checkpoint, sampled | 30, one seed | 0.667 (declared below the 50/seed floor) |
| B3 | 1-2 probe control (the published negative) | 30 | 0/30 |
| B4 v1 | 1-1 reverse curriculum, first attempt | 50 greedy, 30 sampled, ×2 seeds | **failed the cold gate: 0.02 greedy on both seeds** (0.50 / 0.633 sampled) |
| B4 v2 | the same, winner re-keyed to at-entrance success | 50 greedy, 30 sampled, ×2 seeds | **failed identically: 0.02 / 0.02 greedy** (0.50 / 0.633 sampled) |

B1 is the project's first and so far only true learned clear at this bar,
and it is a **from-scratch PPO** policy on tile observations, not a replay.
Its receipts are the two `action_select: greedy` records dated 2026-08-08
in `checkpoints/mario_1_1_tile_gate_v2_consolidate/eval.jsonl`, 50
episodes each, 28/50 and 37/50 clears, pooling to 65/100. An earlier pair
on a byte-identical copy of the same checkpoint (same sha256, different
filename, 2026-07-21, 30 episodes per seed, 0.667 /
0.633) pools to the same 0.65, which is where the "63–67% per seed" band
in older write-ups comes from; at the floor-meeting 50 episodes the
per-seed spread is wider, 56–74%, and that is the honest band. B4's two
rows were evaluated the same way, but they are **carried forward from
prose, not from a banked receipt**: no row in
`checkpoints/mario_1_1_backward/eval.jsonl` names the iter-80 checkpoint
or carries a 0.02 clear rate today, because that directory was reused by a
later training run (`run_manifest.json`, `created_at` 2026-08-14, seed 3,
commit `14889d3`) six days after `docs/research/B5_PREREG_2026-08-08.md`
recorded the figures. The prereg's own text is the only surviving source
for the two B4 rows, and it is quoted, not re-derived.

The gap that used to sit in the receipts themselves is closed.
`eval.jsonl` records the checkpoint, episode count, clear rate, action
selection, worker count and RNG mode, and the protocol too: the requested
`sticky_prob`, `start_jitter` and `eval_seed` (2026-08-11, `567a3c0`), and
the measured `sticky_applied`, `sticky_eligible`, `sticky_measured`,
`jitter_hist`, `max_steps`, `profile`, `rom`, `rom_sha256` and
`n_episodes_delivered` (2026-08-27, `5629181`). Two of those nine are
per-episode fields on `_Lane` (`sticky_applied`, `sticky_eligible`, beside
`jitter`, at `scripts/eval_game.py:331` and `:373-375`); the other seven
are written into the run's summary row, at `scripts/eval_game.py:1239`
(`n_episodes_delivered`), `:1277` (`sticky_measured`), `:1280`
(`jitter_hist`) and `:1288-1291` (`max_steps`, `profile`, `rom`,
`rom_sha256`). Rows banked before those dates still take
their noise settings from the run invocation and the write-ups in
`docs/research/`, and are readable only next to those.

Two more entries, both carefully qualified:

- **World 1-2 is a documented negative that a preserved checkpoint later
  beat**, and both halves are measured. A
  pre-registered, externally-reviewed campaign (three concurring seeds)
  showed the CGSA-PPO recipe failing its own pre-registered signposts on
  three seeds (the policy-class generalization was later withdrawn;
  `CLAIMS.md` ADDENDUM N-1, 2026-08-27): local robustness verified at
  1,900+ zones by sequential statistical tests does not compose into
  traversal, and the level's central gauntlet has a measured local noise
  ceiling far below the protocol's 25%. The negative is the *recipe's*
  record, not the level's ceiling: the ledger's live 1-2 number is the
  consolidation checkpoint's **31/100 under the canonical protocol**
  (`CLAIMS.md` ADDENDUM C2-1; details in the SMB bullet below), measured
  from the entrance state. On the literature: **we are aware of no published per-level 1-2 clear rate
  under Machado sticky-0.25, in either direction**. Full record:
  `docs/research/RESULTS_1_2_HONEST_PROTOCOL_2026-07-24.md`.
- **The composite World-1 playthrough** remains reproducible: per-level
  learned nets behind a router, playing 1-1 through the 1-4 castle live
  from power-on. It is a *composite of specialists*, labeled as such,
  not one agent that understands the game, and its clear is a
  deterministic reproduction, not an honest-protocol number:

  ![A learned composite playing World 1](docs/media/world1_learned.gif)

```bash
python scripts/record_learned_playthrough.py \
  --manifest configs/composite_learned.yaml \
  --out runs/demo/world1 --stop-after-worlds 1
# -> World 1 cleared, no warps, end_reason: seq_clear
```

**The gap:** no single learned policy yet plays whole worlds under
honest noise. The current bet was a
**reverse (backward) start-state curriculum** (the solver's own tape
supplies start states only, never action labels), pre-registered in
`docs/research/B5_PREREG_2026-08-08.md` with its gates, kill criteria, and
honest-reporting clause written down *before* the first episode ran.

**The prior on that bet was bad, and it is the B4 rows above.** The
mechanism was run twice on 1-1 (the control level this same stack
already learned to 0.65) and cold-scored **0.02 greedy both times**,
before and after the winner-selection fix; a consolidation pass on top of
it scored 0/25 greedy on two checkpoints. The diagnosis on record was a
sharpening failure rather than an exploration one (the same nets sample
0.50-0.633, reaching within pixels of the pole). Procedurally the prereg
gated the 1-2 attempt on the 1-1 control passing ≥ 0.63 pooled greedy
cold, and the control did not pass; the attempt ran anyway on the
deviation route and has since returned its verdicts -- RUN 3 filed
2026-08-10 ("REAL CAPABILITY WALL", `B5_PREREG` Addendum 3), found
under-instrumented by its own adopted discriminator, and that
discriminator (`V_adv`) was finally implemented, pre-registered, and run
on 2026-08-27: it returned VOID, so the wall verdict is **neither
re-opened nor corroborated** and reads INDETERMINATE, with the wavefront
amendment staying deferred (CLAIMS.md ADDENDUM VADV-1). Note also what
1-2 is *not* anymore: the "stronger policy class, not more training
tricks" reading was withdrawn as scoped, and the live 1-2 number is the
C2-1 one below, not the old 2/100 negative.

### 3. [FIDELITY] Mesen-checked receipts under both of them

Neither ledger means anything on an emulator that drifts. The core is gated by
**nestest byte-exact** (8,991 instructions, registers *and* cycle count,
against the Nintendulator golden trace), a **34-tape Mesen-oracle lockstep** (33 tapes gated with measured ceilings; the Karate Kid tape is captured but has no baseline yet and skips by name),
**150 selected parity tests** (`make parity`; see the count receipt under
*What actually works today*), and a differential fuzz of
the AArch64 ASM CPU against the pure-Rust interpreter across 2.8B instructions
with zero divergence. 790 of 796 library ROMs boot into a live screen
(2026-09-08 census: five static screens, one truncated dump; receipt
`docs/receipts/rom_census/full_census_2026-09-08.md`).
Cross-checked against Mesen 2 under real input on two banked tapes
(2026-09-01): 12,000 frames of the Super Mario Bros run and 6,964 frames of the
Bubble Bobble rounds 1-3 chain. On both, nes_core and Mesen agree on lives and
on every level or round transition frame to within one frame; scratch bytes
differ by a median of 17 (SMB) and 24 (Bubble Bobble) per frame under a
one-frame tolerance.

**Scope of the SMB cross-check, corrected 2026-09-03.** The whole 124,808-frame
flagship tape has now been replayed on Mesen 2, and it does not hold end to end.
The two emulators agree on world, level, mode and lives at 15 of 32 level
boundaries: every boundary from 1-1 through 4-3, 54,536 frames of agreement.
They diverge inside 4-4, first on lives at frame 58,166, and never rejoin. The
cause is not yet attributed to either emulator: the tape is open loop, so a
replay drift and a core fidelity gap both produce this signature and nothing in
the receipt separates them. So the honest claim is **parity verified through
4-3, divergent from 4-4, cause unattributed**, not parity over the whole run.
Receipt, including the phase sweep, the offset scan and the per-boundary RAM
hashes from both sides: `docs/receipts/parity/smb_full_2026-09-03/`
(`parity_receipt.json`, `parity_held: false`). The earlier 12,000-frame result
above is unchanged and still stands on its own receipt; it covers 9.6% of the
tape, which is why it did not see this.

**Forward correction, 2026-09-08: the fork is attributed, and it is ours.** The
divergence past 4-3 is a replay drift in nes_core's handling of the frame
boundary, not a fidelity gap in either core's CPU or PPU.
`NESEnvironment::advance_one_frame` (`nes_core/src/python.rs:1031`) runs a fixed
29,781 CPU cycles per env step while an NTSC frame is 29,780.5, so both the
per-frame RAM snapshot and the button-mask write creep forward through the PPU
frame at 1.5 dots per frame. The first divergent byte lands at frame 55,099
(cosmetic, a stack push caught mid-instruction); at frame ~57,080 the input
write crosses SMB's controller strobe and the open-loop tape is read one game
frame late, which is what kills it. Measured on both emulators on this machine
and checked by two independent refuters. The correction also runs the other way:
at the right row alignment (offset +1, 27,714 byte-exact rows against the 2 the
2026-09-03 run selected) parity through 4-3 is **byte exact** at all fifteen
agreeing boundaries, not "8 to 10 differing RAM bytes". The divergent region is
unchanged, the tape still does not hold past 4-3, and `parity_held` is still
`false`. Receipt: `docs/receipts/mesen/fork_54536_2026-09-08.md`. The fix
landed the same day in `ac3a96f` (`nes_core/src/pool.rs`,
`nes_core/src/python.rs`), the prepared diff
(`docs/receipts/mesen/fork_54536_2026-09-08.diff.txt`) applied verbatim apart
from comment punctuation: with `hw_frame_anchor` on, an anchored step now
spends 29,780 or 29,781 CPU cycles and ends on the frame boundary, mean
29,780.5 over 300 anchored steps on `roms/.test_roms/nestest.nes`. That flag
stays **off by default**, because the flagship tape's 31,202 button masks were
searched against the fixed-cycle frame and are bound to it, so the divergence
described above is unchanged on the default path and on that tape.

**Forward correction, 2026-09-08, the ledger has not absorbed this yet.**
The receipt above states that it supersedes `CLAIMS.md`'s "cause not yet
attributed" line, and it has
not. That line still reads "cause not yet attributed to either emulator"
word for word, and `CLAIMS.md` carries no entry naming `fork_54536`,
2026-09-08, `advance_one_frame` or the 29,781-cycle step. So until a dated
addendum lands under `CLAIMS.md`'s *SMB FULL-LENGTH MESEN CROSS-CHECK
2026-09-03* section, the paragraph above is ahead of the file this README's
own preamble calls authoritative, and that section is to be read against
this correction rather than instead of it. The addendum is owed; nothing in
the attribution above waits on it.

**Forward correction, 2026-09-08, 19:05: the ledger has absorbed it.** The dated addendum landed under CLAIMS.md's *SMB FULL-LENGTH MESEN CROSS-CHECK 2026-09-03* section in commit `2576fa6`, beneath the sentence it corrects; the receipt, this README and the ledger now say the same thing, and the paragraph above is kept as the record that they briefly did not.

**Forward correction, 2026-09-09: the frame length is a named property of every record now.** The env's default step is 29,781 CPU cycles per frame against the hardware's 29,780.5, so every provenance record now carries a `frame_mode` of `fixed_29781` or `hw_anchor` (absence in an older receipt means `fixed_29781`), the parity gate refuses a receipt whose mode differs from its tape's lineage, and every committed tape and baseline was searched under the fixed count and stays valid under it (`3f5d893`, `src/utils/frame_mode.py`, `src/utils/parity_gate.py`).

The core is never claimed byte-identical to Mesen. The honest gap (the full
public blargg gauntlet is not yet run end-to-end as a gate) is stated in
*Accuracy status* below.

The emulator and the honest-evaluation harness are the mature layers; a
single generalist agent does not exist yet.

## The claims ledger

The difference between a policy that learned to play and a trajectory that
was searched for is invisible in a highlight clip. So every artifact and
every number in this repo is filed under exactly one ledger, and the wording
allowed for each is fixed. **`CLAIMS.md` is authoritative**: it carries the
full policy, the knowledge-injection tiers, the quarantine list, and the
documented negatives. This is the summary:

| Ledger | What it covers | What may be said |
|---|---|---|
| **EXHIBITION** | *Play.* Search output: Go-Explore and beam solutions, BC "pilot" clones of a single trajectory, routed replay chains. The completed SMB run is here, receipted at `docs/receipts/full_run/` (see *The complete run*, below). | "The *search system* solved it." Never "the AI learned it." |
| **LEARNED** | *Play.* A policy trained by RL and evaluated under the honest protocol: cold power-on for 1-1 (whose entrance state is power-on equivalent), a declared entrance state for every other level, zero mid-episode state loads, single-life denominators, sticky-actions 0.25 + start-jitter 16, at least 50 episodes on each of two seeds, greedy action selection. The banked receipts are all greedy: the registered sampled arm was never run, and the banked harness records no action receipts (`CLAIMS.md` ADDENDUM HP-1). | "The agent learned/plays/beat." Only here. |
| **FORGE** | *Machinery, not play.* The system diagnosed its own wall from its own self-measured telemetry and forged a new mechanism: agent-authored, shipped default-off and byte-identical, carrying a stated validation gate and an honest record of whether that gate has been met. | Approved verbs: **diagnosed, forged, built, extended itself**. *learn / learned / learns / learning / self-taught* are **banned** for FORGE-class results, whatever the arm goes on to do. |

FORGE deliberately claims less than it looks like it does: it carries no
clear rate, no episode count and no protocol number. If a forged arm later
clears a level, that clear is an EXHIBITION result logged on its own terms;
the two are never merged into one sentence.

Three more rules keep the ledgers from leaking into each other:

- **A deterministic number is never shown without its sticky number beside
  it**, and every quoted rate names its harness (training telemetry vs. cold
  greedy vs. the sticky pair). Chain rates are reported as measured, with
  the compounding math shown (twelve levels at 0.95 each ≈ 0.54 chained).
- **Negative results carry the same evidentiary standard as positives** and
  are quotable with their data. `docs/research/RESULTS_1_2_HONEST_PROTOCOL_2026-07-24.md`
  is the model: a pre-registered, externally-reviewed falsification.
- **Provenance is enforced by a make target, not by good intentions.**
  `configs/demo_allowlist.txt` is the checked-in list of demo banks cleared
  for Learned-ledger training; the trainer refuses anything else;
  `make provenance-check` verifies the allowlist, the Tier-3 quarantine in
  `checkpoints/QUARANTINE_tier3/`, and that no profile references a
  quarantined artifact. Run it before any Learned-ledger run and before
  publishing any number.

## The complete run

![Cold boot to 1-1: reset, title screen, START press](docs/media/run_boot_to_1-1.gif)
![The 4-4 looping maze](docs/media/run_4-4_maze.gif)
![The finale: Bowser's bridge, the axe, the princess](docs/media/run_finale_princess.gif)

*Three moments from the single verified tape (EXHIBITION, search output,
not a learned policy): the cold boot through the title screen into 1-1; the
4-4 looping maze that defeated coordinate-keyed search until the cell key
included direction; and the ending.*

What the repo ships is the tape and its receipt, not the video:
`docs/receipts/full_run/` (`full_tape.npy`, `receipts.json`, `VERIFY.md`),
34:40 of play (`duration_s: 2080.133333333333` over 124,808 frames in
`receipts.json`), re-checked by `make verify-full-run`. The rendered video is
**not committed**: `runs/` is gitignored wholesale (`.gitignore:93`, "never
committed"), so `runs/full_run/smb_complete_run.mp4` names a local render, not
a path a clone has. Download it from the
[smb-complete-v1 release](https://github.com/mstits/neural-entertainment-system/releases/tag/smb-complete-v1),
the same link given in section 1 above. Re-rendering it with `python
scripts/assemble_full_run.py --video out.mp4` is a maintainer operation, not a
clone-and-run one: `level_dirs()` hardcodes the per-level solution chains
`runs/ge_chain_final_a` and `runs/ge_chain_final_b` with no flag to redirect
them, `main()` asserts all 32 levels are present, and both chains are untracked
under that same `runs/` rule.

## How it gets unstuck: the three tiers

Beating one game is a result; beating *any* game is an architecture. The
operational form of that architecture is a diagnosis-dispatch loop, and what
makes it general is that it classifies the wall, not the game. Game-level
classification is a lookup table that ends at 790 rows (2026-09-08 census,
`docs/receipts/rom_census/full_census_2026-09-08.md`; corrected from the 793
that receipt supersedes). Wall-level
classification generalizes to games nobody profiled.

Every signal below is **self-measured**: read off the solver's own
telemetry (frontier position, cell-key churn, y-band occupancy, tip
mortality), never from a disassembly, a level map, or a walkthrough. That
boundary is what `CLAIMS.md` Tier 3 bans, and it is why these arms are
allowed to exist at all.

| Telemetry signal | Wall class | Mechanism armed | Where |
|---|---|---|---|
| Deep frontier pinned for N seconds | momentum wall | heuristic inversion: flip action-sampling toward left/down inside a self-measured saturation window | `--inversion-pin-secs` (default 180; `-1` disables) |
| Cell-key churn / self-similar states | coverage wall | coverage recipes: count-based selection, finer cell keys | `--sel-mode count`, `--gx-bucket`, `--y-band` |
| gx pinned while y-bands starve | orthogonal wall | treat a vertical direction as the progress axis | `--ortho up\|down` (default off) |
| Deep tips keep dying at a fixed +N | doomed-tip drain | barren filter: evict cells that never produce novelty | `--frontier-throttle` (default 0 = off) |
| Room byte changes with no progress gradient | discrete transition | sustained-hold macros, auto-derived from the action space | profile `solve.hold_macros`; `derive_transition_macros` |

(Not exhaustive: the door-selection, kill-key and time-bin arms
(`--door-weight`, `--kill-key`, `--time-bins`) exist for combat and
room-graph walls, and compose with the above.)

Every arm ships **default-off or default-identical**: a run that omits the
flags samples bit-for-bit the way the receipted 32-level campaign did, which
is what keeps the banked receipts reproducible. Today exactly one arm
(heuristic inversion) arms itself from telemetry; the rest are still flags a
human sets per run. Closing that gap (self-arming, and narrating the
arming live) is the named next step in
`docs/proposals/TOTALITY_BASIS_2026-08-08.md`.

```mermaid
flowchart TB
    Run["Solver run<br/>frontier + archive telemetry"] --> Stuck{"frontier<br/>pinned?"}
    Stuck -->|no| Run

    subgraph T0["T0 — REFLEX (in-engine, milliseconds)"]
        Classify{"telemetry matches a<br/>known wall class?"}
        Arm["arm the mechanism<br/>inversion · coverage · ortho ·<br/>barren filter · hold-macros"]
        Classify -->|yes| Arm
    end

    Stuck -->|yes| Classify
    Arm --> Resume["resume search"]
    Resume --> Run

    subgraph T1["T1 — DIAGNOSIS (agentic, minutes)"]
        Bundle["stuck run emits a<br/>diagnosis bundle:<br/>telemetry + receipts"]
        Agent["agent classifies the wall,<br/>tunes / combines existing arms,<br/>relaunches"]
        Bundle --> Agent
    end

    Arm -.->|"arm fired, frontier still pinned"| Bundle
    Classify -->|"no known class"| Bundle
    Agent -->|"known class after all"| Resume

    subgraph T2["T2 — FORGE (agentic research, hours)"]
        Recon["recon → design → implement<br/>→ adversarial review<br/>→ gated validation"]
        NewArm["a NEW mechanism,<br/>default-off + its own gate"]
        Recon --> NewArm
    end

    Agent -->|"genuinely novel wall"| Recon
    NewArm -->|"joins the permanent library"| Classify

    classDef reflex fill:#dff1e1,stroke:#2f7a45,color:#123
    classDef diag fill:#e4ecfb,stroke:#3560a8,color:#123
    classDef forge fill:#fbeadd,stroke:#a85c2f,color:#123
    class Classify,Arm reflex
    class Bundle,Agent diag
    class Recon,NewArm forge
```

**Where each tier actually is today.** T0 runs inside the solver loop and is
shipped. T1 is what the operator plus a workflow does by hand: the
productized version (stall watchdog → auto diagnosis bundle → agent
invocation) is scheduled, not shipped. T2 has run end-to-end once: the
`--ortho` arm was diagnosed from a stalled Castlevania run's own selection
telemetry (the deep arm's probability of ever picking a climb cell was
provably 0; 34 of 95 columns had never been explored above y-band 15 across
10.6M steps), then designed, implemented, adversarially reviewed and gated
by agents, with the cell key deliberately left alone so banked archives
stay resumable.

**And it has not cracked the wall.** The pre-registered A/B ran on 2026-08-10
(seed 303, 90 min per arm, both resuming the 92,785-cell stairkey archive) and
returned a split verdict: **validated as a selection-pressure mechanism** —
37,345 selections, 2,514 new cells above the old y-band-9 frontier against the
control's 1,471 (1.7x), at a 31% cost in total new cells — and **not validated
as a wall-cracking mechanism**: both arms pinned at gx 767 with 0 solutions, and
the pre-registered partial gate (ortho_cols_improved >= 8) failed in both at 3.
The hall is still unsolved. `CLAIMS.md` files that arm as
**FORGE-PENDING-VALIDATION** and permits citing it only as *agent-forged;
validated as a selection-pressure mechanism; not validated as a wall-cracking
mechanism* — with no clear of any kind attributed to it. The validation run is
pre-registered in `docs/proposals/STRATEGY_2026-08-08.md` (superseded as the
plan of record by
`STRATEGY_2026-08-14.md`; current direction in `DIRECTION_2026-08-28.md`) with
its stopping rule declared in advance. That is what the FORGE ledger is for: it
lets the interesting claim be made without letting it borrow credit it has not
earned.

Two invariants keep every tier honest: agents consume only self-measured
telemetry, never game internals; and no arm joins T0 without default-off
byte-identity plus its own validation gate.

## How the machine beat the game: methods and math

Everything below is documented with its ledger label. **EXHIBITION** =
the search system (this is what completed the game). **LEARNED** = policies
trained by RL and judged by the honest protocol (1-1 clear; 1-2 documented
negative). The split follows `CLAIMS.md` and the ALE evaluation literature
[1].

### Go-Explore over a deterministic emulator (EXHIBITION)

The solver is first-return-then-explore [2]: an archive of *cells* maps a
discretized state to the best emulator save-state that reached it, search
repeatedly restores a frontier cell (microsecond restore in the Rust core)
and explores onward with right-biased random bursts. A cell is replaced only
under **domination**: a strictly better score, or an equal score in fewer
steps:

$$\text{replace}(c) \iff s > s_c \;\lor\; (s = s_c \wedge t < t_c)$$

Selection favors rarely-chosen frontier cells; a *deep-frontier arm* biases
draws toward the highest progress coordinate. Standard levels fall in
minutes. The interesting failures, and the mechanisms they forced, were:

- **Looping mazes (4-4, 7-4).** Castle mazes silently warp wrong routes
  backward, so coordinate cells alias first-pass and looped states and the
  frontier saturates (measured: 4-4 pinned at gx 2064, 5,970 cells
  saturated, zero solutions; `docs/research/MAZE_DOSSIER_2026-07-24.md`).
  Two generic mechanisms crack this class. *Direction-aware
  cells* append $\mathrm{sgn}(v_x)$ to the cell key so a backtracking
  maneuver re-traversing visited coordinates is a distinct, explorable cell
  rather than a pruned loop. *Saturation-gated heuristic inversion* flips
  the action-sampling bias toward left/down (the maneuvers a forward
  heuristic structurally prunes) but only inside a self-measured window
  $[g_\text{floor},\, g_\text{pin}+60]$ where $g_\text{pin}$ is the live
  frontier pin and $g_\text{floor}$ is the observed warp destination, and
  only after the frontier has been pinned for 180 s. (Always-on inversion
  measurably sabotages standard levels; the gate was added after it stalled
  an athletic level.) 4-4 fell in 45 minutes, 7-4 in 59, with no per-level
  configuration.
- **The pipe-maze finale (8-4).** Route progress goes through pipes that
  must be *entered*: stand on the pipe, hold Down. A measured
  enterability sweep (settle, hold Down 24 steps, at every reachable 16-px
  bucket) fired transitions at 83 of 320 positions, a behavior stochastic
  play essentially never produces. The solver therefore interleaves a
  scripted settle-and-hold-Down macro at a small per-step probability,
  recorded verbatim in the trace so replays stay exact. Within 45 minutes
  the frontier jumped from the campaign ceiling of gx 2562 to gx 4992,
  which was the ending (`git show be3db3a`).
- **The invisible ending.** SMB's victory screen advances no world/level
  byte (there is no next level) and locks input. The winning run sat in
  the archive classified as a stall until the frontier state was
  *rendered* and showed the princess. Finales are now detected by the
  operating-mode byte (`$0770`: play = 1, victory = 2, verified
  empirically). Lesson, earned twice: never declare a stall without
  rendering the frame.

### Empirical state discovery: no disassembly, ever (EXHIBITION tooling)

The project bans game internals (disassembly, maps, walkthroughs). When
search needed to understand hidden state, it *measured* it, in the system-
identification tradition [8, 9, 10]:

- **Predicate verification.** Any RAM byte used by search must first pass a
  change-rate measurement (e.g., the community-documented "area pointer"
  `$0750` churns ~6/1000 steps with the scroll engine, an invalidated
  interpretation; the area-type byte `$074E` changes 0.67/1000, only at
  screen transitions, verified and used).
- **Sparse causal probes.** To find state that *decides* an outcome,
  collect same-channel snapshot/label pairs, one-hot the 2048-byte RAM and
  fit an $L_1$-regularized logistic regression [11]:

$$\min_{w,b}\; \frac{1}{N}\sum_{j=1}^{N} \ln\!\left(1+e^{-Y_j (w^\top \Phi(R_j)+b)}\right) + \lambda \lVert w \rVert_1$$

  Surviving coefficients are only *candidates*: each must pass a **causal
  mutation test**: overwrite that single byte in a failing state with the
  passing value and observe the outcome flip. The mutation filter earns its
  keep: in one probe it rejected 100%-holdout-accuracy candidates that were
  collection-channel artifacts, and in another it exposed a "route byte"
  that was actually momentum.
- **Fate probes.** Where no event marker exists, a checkpoint sweep
  collects states at fixed coordinates and rolls each forward under fixed
  scripted continuations; divergence in *fate* localizes where deciding
  state lives before any byte is named.

### The honest evaluation protocol and the learned ledger (LEARNED)

Learned policies are judged by the protocol of Machado et al. [1]: cold
power-on for 1-1 (whose entrance state is power-on equivalent), a declared
entrance state for every other level, zero mid-episode state loads, greedy
action selection, 25% sticky actions, 0–16 frame start jitter, single-life
scoring, two seeds, and the banked receipts all greedy -- the registered
sampled arm was never run and the banked harness records no action receipts
(`CLAIMS.md` HP-1, 2026-08-27; `CLAIMS.md` sets
the episode floor; every run declares the count it used). Under this bar,
**1-1 is learned at 0.65
pooled** (0.56 / 0.74 per seed, 50 episodes each: the two
`action_select: greedy` rows dated 2026-08-08 in
`checkpoints/mario_1_1_tile_gate_v2_consolidate/eval.jsonl`) by
from-scratch PPO [12, 13] on tile observations. **1-2 was first banked as a
documented negative, and a preserved checkpoint has since superseded that
headline**: the pre-registered three-seed campaign showed the CGSA-PPO
recipe failing its own signposts (the policy-class claim was later
withdrawn; see `CLAIMS.md` ADDENDUM N-1), and ADDENDUM C2-1 then
replaced the 2/100 figure with one preserved checkpoint that clears 1-2
at **31/100 canonical** (38/100 shared-stream), measured from the 1-2
entrance, not power-on. The machinery is documented here:

- **Non-farmable potential shaping.** Reward shaping is potential-based
  [4], with the potential positive-shifted from a search-derived distance
  map: $\Phi(s) = \Phi_\max\,(1 - D(s)/D_\text{start}) \in [0,
  \Phi_\max]$, live transitions shaped by $F = \gamma\Phi(s') -
  \Phi(s)$, and **every non-completing terminal charged $-\Phi_\text{peak}$**
  (the episode maximum). The telescoping sum over any non-completing
  episode is then $\le 0$: dying, idling, retreating, or hiding in a
  zero-potential region cannot bank shaping; only finishing pays. Each
  clause exists because a trained policy found the exploit it closes
  (documented in `docs/research/DOSSIER_V3_2026-07-23.md`).
- **Per-cell stochasticity curriculum with sequential verification.** Each
  archived cell carries its own sticky probability, annealed toward the
  evaluation level on local mastery ($\hat{p} \ge 0.75$ over a window
  $\Rightarrow p \mathrel{+}= 0.05$), with restarts prioritized by
  $W(c) = (1-\hat{p}_c)^2 + 0.1$. A cell is accepted as robust only by
  Wald's SPRT [5] testing $H_0\!: p \le 0.15$ vs $H_1\!: p \ge 0.60$:

$$\Lambda_m = \sum_i \left[ x_i \ln\tfrac{0.60}{0.15} + (1-x_i)\ln\tfrac{0.40}{0.85} \right],\quad \text{accept at } \Lambda \ge \ln\tfrac{1-\beta}{\alpha} \approx 4.55$$

  Small-sample acceptance gates were measured to pass "welds" whose true
  success was below 1/400; fixed-count claims use the Wilson interval [6]
  instead. The campaign's decisive result: SPRT-verified *local*
  robustness at 1,900+ cells did **not** compose into level traversal
  (three seeds concurring), and we are aware of no published per-level 1-2 clear rate under Machado sticky-0.25, in either direction. The full record and robustness profile:
  `docs/research/RESULTS_1_2_HONEST_PROTOCOL_2026-07-24.md`.

### Verification and receipts

The completed run is reproducible from first principles: a cold boot
(reset, 60-step title wait, START), then 31,202 controller inputs with zero
save-state loads. The assembler verifies every world/level boundary in
sequence and the finale by operating mode, and emits per-level receipts
plus the tape's sha256, byte-identical across independent replays on the
deterministic core. Artifacts: `docs/receipts/full_run/`.

**Forward correction, 2026-09-08: four numbers in this section had no
receipt and have been corrected or withdrawn.** A release audit checked
every figure above against the artifacts in the tree. The 4-4 bullet read
"1.5M records"; no measurement anywhere states it, and the one receipt for
that pin, `docs/research/MAZE_DOSSIER_2026-07-24.md`, measures 5,970
saturated cells for the variant that pinned at gx 2064, so that figure and
that unit are what the bullet now carries. The source comment at
`scripts/go_explore_solve.py:5536` still owes the same correction. The 8-4
macro read "2% of steps"; the nearest candidate is the generic
`hold_macros` default of `p=0.02` (`scripts/go_explore_solve.py:4290`),
which landed eighteen hours after the solve in `45281fd`, whose own
message records that the 8-4 pipe-entry macro never made mainline, so the
rate is stated qualitatively until the run log for it turns up. The 8-4
frontier read "three-day pin"; the solve commit `be3db3a` records that pin
only as the campaign ceiling of gx 2562, and the campaign's own commits
span under fourteen hours. The invisible ending read "90 minutes
classified as a stall"; nothing states that duration for this run, and the
only receipted stall of about ninety minutes in the history is the
unrelated Bubble Bobble dead-screen incident of 2026-08-06 (`16bff8e`).
The stall is not in doubt, only its length. Separately, the 1-2 negative
cited `runs/smodice_1_2/`, which records the 2026-08-14 offline-imitation
closure rather than the policy-class withdrawal; the withdrawal is
`CLAIMS.md` ADDENDUM N-1 and the citation now points there. That same
miscitation still stands at two other sites in this file and moves with
them. The mechanisms and the results are unchanged; these four numbers and
one citation are.

### References

1. M. C. Machado et al., "Revisiting the Arcade Learning Environment,"
   *JAIR* 61, 2018: the sticky-actions evaluation protocol.
2. A. Ecoffet et al., "First return, then explore," *Nature* 590, 2021
   (and arXiv:1901.10995): Go-Explore.
3. T. Salimans & R. Chen, "Learning Montezuma's Revenge from a Single
   Demonstration," 2018: backward-curriculum restarts.
4. A. Y. Ng, D. Harada, S. Russell, "Policy invariance under reward
   transformations," *ICML* 1999: potential-based reward shaping.
5. A. Wald, "Sequential Tests of Statistical Hypotheses," *Ann. Math.
   Stat.* 16, 1945: the SPRT.
6. E. B. Wilson, "Probable Inference…," *JASA* 22, 1927: the Wilson score
   interval.
7. T. Hester et al., "Deep Q-learning from Demonstrations," *AAAI* 2018:
   the large-margin demonstration loss used in the 1-2 campaign.
8. A. Anand et al., "Unsupervised State Representation Learning in Atari,"
   *NeurIPS* 2019 (Atari-ARI): probing RAM-state semantics.
9. A. K. McCallum, "Reinforcement Learning with Selective Perception and
   Hidden State," PhD thesis, 1995 (U-Tree): sufficient statistics for
   POMDPs.
10. M. Littman, R. Sutton, S. Singh, "Predictive Representations of
    State," *NeurIPS* 2001: PSRs.
11. R. Tibshirani, "Regression Shrinkage and Selection via the Lasso,"
    *JRSS-B* 58, 1996.
12. J. Schulman et al., "Proximal Policy Optimization Algorithms," 2017;
    and "High-Dimensional Continuous Control Using GAE," 2015.
13. Community SMB-PPO baselines by uvipen, yumouwei, and Kautenja
    (gym-super-mario-bros / nes-py), whose published hyperparameters and
    RAM telemetry conventions (position, world/level bytes) this project
    follows.
14. M. Jiang, E. Grefenstette, T. Rocktäschel, "Prioritized Level
    Replay," *ICML* 2021: level-granular restart prioritization.
15. S. Kakade & J. Langford, "Approximately Optimal Approximate
    Reinforcement Learning," *ICML* 2002: restart-distribution policy
    improvement.
16. The TASVideos community: the tool-assisted-superplay tradition that
    the Exhibition ledger's completed run consciously parallels (and is
    labeled alongside, per `CLAIMS.md`).

## What this is

- A Rust NES core: 6502 CPU, PPU, APU, and 37 mappers. The **pure-Rust
  interpreter is the correctness reference** and what gates fidelity:
  **nestest** validates 8,991 CPU instructions byte-for-byte, registers *and*
  cycle count (CYC), against the Nintendulator golden trace, and a **33-ROM
  Mesen-oracle lockstep** plus the rest of the **150-test parity gate**
  (`make parity`, which collects every `parity`-marked test in
  `tests/parity/`) diff `nes_core` against Mesen / nes-py frame-by-frame,
  including 17 recorded tapes checked for both golden-diff and determinism.
  A hand-written
  **AArch64-assembly 6502 core** (`nes_core/src/cpu_asm.s`) rides on top as an
  Apple-Silicon *performance* path, enabled in the maturin/Makefile build,
  differential-fuzzed against the interpreter for 2.8B instructions with zero
  divergence (`nes_core/SECURITY.md`), and falling back to the interpreter for any unported opcode. (The
  full public blargg CPU/PPU/APU test-ROM gauntlet is **not yet run** end-to-end;
  see *Accuracy status* below.)
- Broad compatibility: as of the 2026-09-08 census, **790 of 796 ROMs
  (99.2%)** boot into a live screen, at least one framebuffer change over
  3000 frames under a scripted Start/A-burst-plus-random-input schedule,
  which measures "not frozen at boot," not playability; five boot to a
  static screen (Addams Family - Pugsley's Scavenger Hunt, Death Race, King
  Neptune's Adventure, Mach Rider, Mario Bros) and the one load failure is a
  truncated dump (`Yoshi (USA).nes`). Receipt:
  `docs/receipts/rom_census/full_census_2026-09-08.md`.
  Unsupported mappers and malformed headers fail cleanly at load time with a
  `RuntimeError` instead of crashing the trainer.
- A reinforcement-learning trainer that runs many NES instances in parallel
  through a zero-IPC rayon worker pool, learns a policy with PPO, and lets you
  watch it live in a PyQt6 GUI or reproduce a result headless from the command
  line.
- A generic **Go-Explore solver** (`scripts/go_explore_solve.py`) that shares
  the same pool and save-states, plus the **live show**
  (`make show` / `make launcher`) that runs it in a window with a hero cam,
  a worker swarm grid, and the emulator's real APU audio. The search itself
  is the spectacle.
- An **honest-evaluation harness** (`scripts/eval_game.py`,
  `scripts/segment_probe.py`) with the protocol knobs as first-class flags:
  `--sticky-prob`, `--start-jitter`, `--action-select {greedy,sampled}`,
  `--eval-seed`, `--eval-rng`, `--eval-workers`.

Everything the trainer touches per step (emulation, reward, frame preprocess,
depth tracking) lives on the Rust side behind a single PyO3 call. The Python
side owns PyTorch (MPS) inference and the GUI.

## Screenshots

![Main window](docs/images/main_window.png)
*Main control window: ROM selector, training start/stop, curriculum stage,
behavior-cloning warm-start picker.*

![16-instance training grid](docs/images/emulator_grid_16_instances.png)
*Live frame grid for all worker NES instances during training. Each tile is a
separate reinforcement-learning environment running in parallel through the
rayon worker pool.*

![Metrics window](docs/images/metrics_window.png)
*Per-iteration metrics: best/average fitness, curriculum stage success rate,
and the reward-signal breakdown (avg per-genome contribution per generation,
one curve per reward signal). The window builds exactly these three panels:
`src/gui/metrics_window.py:63,75,84`.*

## Requirements

- macOS on Apple Silicon (M1/M2/M3/M4) is the only build-verified target.
  Portable fallback code paths exist for macOS x86_64 and Linux: per-target
  sections in `nes_core/.cargo/config.toml`, and real
  `cfg(not(target_arch = "aarch64"))` branches in `nes_core/src/pool.rs`,
  `preprocess.rs`, `ppu_neon.rs` and `python.rs`. No build receipt for any
  non-Apple-Silicon target exists in this repo, and
  `nes_core/.cargo/config.toml` records the reason: "this repo is built and
  run on ONE machine".
- **Python 3.11** (`brew install python@3.11`).
- Rust toolchain (`rustup`) and the Xcode Command Line Tools; the installer
  checks for both and tells you how to get them.
- Your own legally-owned NES ROMs for every game you train or solve.
  **No commercial game ROM is distributed with this project.** Two
  non-commercial CPU diagnostic artifacts do ship, tracked so the CPU gate
  runs on a fresh clone: `roms/.test_roms/nestest.nes` and its Nintendulator
  golden trace (`roms/.test_roms/PROVENANCE.md`, *Acknowledgements*).

**Forward correction, 2026-09-08: one ROM does ship with the repo, and it is
not a game.** The line above used to read "Your own legally-owned NES ROMs.
**None are distributed with this project.**" It was written 2026-07-06
(`78c49963`) and had been stale since 2026-09-02, when `a931b1b` vendored
`roms/.test_roms/nestest.nes` (24,592 bytes, SHA-256
`f67d55fd6b3cf0bad1cc85f1df0d739c65b53e79cecb7fea8f77ec0eadab0004`, matching
`roms/.test_roms/PROVENANCE.md`) so the CPU gate runs on a fresh clone.
`nestest.nes` is kevtris's non-commercial CPU diagnostic ROM and carries no
commercial game code. What the line still gets right: no commercial game ROM
is distributed here, and you supply your own. The same commit wrote the
accurate version into *Acknowledgements* the same day ("These are the only
third-party ROM artifacts distributed with the project") and never carried it
back to this section.

## Install

```bash
git clone <your-fork-url>
cd neural-entertainment-system

# Creates .venv, installs Python deps, builds the Rust nes_core wheel via
# maturin, and (if ROMs are present) applies PGO for ~81% more throughput.
bash scripts/install_macos.sh

source .venv/bin/activate
```

The installer verifies the PyTorch **MPS** backend and the `nes_core` import
before finishing. To exercise the Python stack without supplying any ROM, run
the test suite:

```bash
make test
```

If you only want to (re)build the Rust core:

```bash
make build            # release build, features "python,asm_cpu"
make build-pgo        # + 3-stage instrument -> profile -> rebuild (~3 min)
```

Build features worth knowing:
- `python`: PyO3 module + cpal audio (set by maturin).
- `asm_cpu`: AArch64-assembly 6502 core, an Apple-Silicon *performance* path
  (on in the maturin/Makefile build; the pure-Rust interpreter remains the
  fidelity reference and is what `cargo test` exercises).
- `simd`: NEON palette and audio paths.
- `metal`: experimental Metal compute shim (off by default; see docs).

### Quickstart: the make targets

The whole dev loop is local. `make help` prints this list from the Makefile
itself; these are the ones worth knowing:

| Target | What it does |
|---|---|
| `make setup-check` | Verify venv + `nes_core` + torch MPS, and list which per-game ROMs are present under their exact expected filenames. **Run this first.** |
| `make setup-game GAME=mario` | Validate/hash a game's ROM and capture its start state in one step. |
| `make train GAME=mario` | Headless training with the game's default profile; checkpoints to `checkpoints/<game_slug>/`. |
| `make eval GAME=mario` | Load the retained winner, run eval episodes, report clear rate + furthest stage. |
| `make demo GAME=mario` | Play the best checkpoint and record a GIF. |
| `make gui` | Desktop GUI: pick a ROM and profile, watch training live. |
| `make show` | **Beat the Game (Live):** the live-solve window. A bare `make show` launches the default profile `configs/smb_4_4_micro.yaml` (Makefile, `PROFILE ?=`), which is a single-level diagnostic: World 1-2 only, started from that profile's saved `start_state_path`, not SMB from power-on through 8-4. `make show GAME=contra` or `make show PROFILE=configs/castlevania.yaml` for others. |
| `make launcher` (`make control-panel`) | The show control panel: browse every game and its banked wins, edit every knob, save/load profiles, launch in Live Solve or Replay mode. |
| `make scoreboard` | Mission control: progress across every game trained. |
| `make test` / `make test-fast` | Full pytest suite / the same minus slow tests. |
| `make selftest` | GUI widget construction, headless (offscreen Qt). |
| `make selftest-learning` | Real-loop guard: `vanilla_ppo` actually learns SMB (~25 s). |
| `make parity` | The `nes_core`-vs-nes-py/Mesen differential gate (under 2 min). |
| `make pool-test` | The Rust pool/spectator/frame-anchor tests behind `--features python`, which plain `cargo test --lib` cannot link. |
| `make provenance-check` | Claims gate: demo allowlist, Tier-3 quarantine, and no profile referencing a quarantined artifact. |
| `make build` / `make build-pgo` / `make build-pgo-apply` | Release build / full 3-stage PGO (~3 min) / reapply the cached profile (~15 s). |
| `make bench` `bench-hot` `bench-scaling` `bench-phases` `bench-all` | Micro-benches, hot-path breakdown, worker-count sweep, CPU-vs-PPU split. Thermal-sensitive: run on a cool machine. |

### Solver storage and diagnostics

Go-Explore keeps the most recent 4,096 newly stored states in memory as
raw bytes and compresses older states in memory. Disk spill is opt-in.
See [Solver storage and diagnostics](docs/solver_storage_and_diagnostics.md)
for archive settings, lock objectives, and a two-segment show self-check.

## Train a game

The end-to-end loop is: **supply a ROM → capture a start state → train → eval →
watch.** Everything below uses commands that exist in the `Makefile` and
`scripts/`. Run `make setup-check` first: it verifies your environment (venv,
`nes_core`, torch MPS) and lists exactly which per-game ROMs are present or
missing under their expected filenames. Once a ROM is in place,
`make setup-game GAME=<name>` validates it by MD5 and captures its start state
in one step (combining steps 1–2 below).

### 1. Supply the ROM

Drop your legally-owned ROM into `roms/` under the canonical filename the
launcher expects (`roms/` is gitignored; nothing you put there is ever
committed or shipped):

| game | `--game` | expected ROM path |
|------|----------|-------------------|
| Super Mario Bros. | `mario` | `roms/Super Mario Bros. (World).nes` |
| Contra | `contra` | `roms/Contra (USA).nes` |
| Mega Man 2 | `megaman` | `roms/Mega Man 2 (USA).nes` |
| Castlevania | `castlevania` | `roms/Castlevania (USA).nes` |
| The Legend of Zelda | `zelda` | `roms/Legend of Zelda, The (USA) (Rev A).nes` |
| Metroid | `metroid` | `roms/Metroid (USA).nes` |

(Point at any file with `--rom /path/to/rom.nes` if your filename differs.)

### 2. Capture a start state

Without a start state, the emulator cold-boots to the **title screen**, where
the attract-mode demo auto-plays and ignores controller input; training there
gives zero learning signal. This one-time step boots the ROM, mashes through the
menus, and snapshots the moment the player becomes controllable, writing
`roms/<rom_stem>_start.state.bin` (the sidecar the launcher and profiles use):

```bash
python scripts/capture_start_state.py --game mario
```

### 3. Train

```bash
make train GAME=mario
```

This runs `scripts/train_game.py` headless with the game's default profile:
for Mario that is `configs/mario_vanilla_ppo.yaml`, the **vanilla PPO** recipe
(single shared policy, N parallel environments as rollout collectors, batched
GAE, K-epoch PPO update). It auto-resumes from the latest checkpoint by default;
pass `--no-resume` through the script for a fresh run.

Per-game checkpoints land in `checkpoints/<game_slug>/` (for Mario,
`checkpoints/super_mario_bros/`) as `vanilla_ppo_iter_NNNNN.pt`, written every 10
iterations. What you will see on stdout (the two `[launcher]` lines are
`scripts/train_game.py:728,758`; the two per-iteration lines are the `log.info`
calls at `src/training/trainer.py:8415,8425`, with illustrative numbers):

```
[launcher] profile=mario_vanilla_ppo.yaml game=Super Mario Bros. num_envs=60 iters=10000 resume=True
[launcher] checkpoint_dir = checkpoints/super_mario_bros
[vanilla_ppo] iter 12: completed_eps=6  mean_return=41.2  mean_len=210.0  in_progress=54  ip_return=12.0  ip_len=80.0  clears=0  loss=0.0310  policy=-0.0040  value=0.0480  entropy=1.7100
[vanilla_ppo] iter 12: max-W-L: 1-1=41  |  end-W-L: 1-1=41  |  curriculum stage=0 (anchor area=0, 0/60 envs past stage this iter)
...
```

The curriculum line is the one to watch on Mario: as the pool learns to clear a
level it snapshots the worker state at the new stage boundary and warm-starts
all envs from it, so `curriculum stage` climbs 0 → 1 → 2 as it advances through
1-1 → 1-2 → 1-3 in training. (These are training-time clears; the honest
cold-start sticky eval is a separate, lower number; see *What actually works
today*.) Stages persist to `checkpoints/super_mario_bros/smb_curriculum/` so
restarts resume mid-curriculum.

Want to watch it train live instead of headless? Launch the GUI, pick the ROM,
and hit start:

```bash
python -m src.gui.main
```

### 4. Reproduce a win (eval)

```bash
make eval GAME=mario
```

Loads the best **retained winner** (`checkpoints/<game_slug>/winners/best.pt`,
the highest-clear-rate policy the run ever produced, kept even if training later
self-collapses), falling back to the best-eval-scoring checkpoint and then the
latest. It runs greedy (argmax) episodes and prints a JSON summary: clear rate,
furthest stage reached (`mean_max_byte`), mean return and length, appending a
row to `checkpoints/<game_slug>/eval.jsonl`. By default it boots from the
profile start state and measures the first stage; to score a later curriculum
stage, run the script directly:

```bash
python scripts/eval_game.py --game mario --stage 2 --episodes 30
```

For a bird's-eye view across every game you've trained:

```bash
make scoreboard
```

### 5. Watch it win

```bash
make demo GAME=mario
```

Plays back the retained winner as a short GIF under `demos/`, written as
`demos/<game>_iter<N>.gif` (the `--out` default in `scripts/demo_game.py:197`;
pass `--out DIR` to send it elsewhere), so the flagship "watch it win" moment
shows a real clear, not whatever the latest (possibly self-collapsed) checkpoint
happens to be. `--latest` forces the freshest checkpoint and `--iter N` pins an
exact one.

For a bit-for-bit reproducible run, pass `--seed` to the launcher
(`python scripts/train_game.py --game mario --seed 0`); the seed and the ROM's
whole-file MD5 are recorded in `checkpoints/<game_slug>/run_manifest.json`.

## What actually works today

Honest, evidence-based status, split by the ledgers defined in `CLAIMS.md`
and summarised under *The claims ledger* above. This repo ships the
**emulator, the solver, the trainer, and the harnesses**; it does not ship
pre-trained checkpoints (they are gitignored; you train them with the flow
above).

- **Super Mario Bros.: LEARNED, honest cold-start numbers.** Under the
  only headline protocol (cold power-on for 1-1, whose entrance state is
  power-on equivalent; a declared entrance state for every other level;
  zero mid-episode state loads; sticky-actions 0.25 + start-jitter,
  single-life, greedy), **1-1 is
  genuinely learned: 0.65 pooled clear rate** (0.56 / 0.74 per seed at 50
  episodes each; 0.667 sampled at 30, declared below the floor) by
  from-scratch PPO on tile observations, the project's first true clear at
  the research-standard bar, and the only one. The reverse-curriculum attempt
  to extend it scored **0.02 greedy on 1-1 twice** at its first two attempts
  (see the receipt table above), and a later run in the same backward lineage
  did better without passing: **0.36 pooled greedy cold** (0.30 / 0.42 on
  fresh seeds 0/1), still short of the 0.63 pooled-greedy gate, and the
  result the lane was closed on (`docs/research/B5_PREREG_2026-08-08.md`,
  "B6 FINAL VERDICT", 2026-08-11). **1-2 is a measured negative**: a
  pre-registered three-seed campaign showed the CGSA-PPO recipe failing its own
  pre-registered signposts there. That result has since been superseded as the
  ledger's live 1-2 number (`CLAIMS.md` ADDENDUM C2-1, 2026-08-27): the
  consolidation-round-2 checkpoint clears 1-2 at **31/100 under the canonical
  protocol** (`--eval-rng per-episode`, 50 eps x seeds {7,101}; 38/100 is the
  shared-stream measurement of the same checkpoint), reproduced bit-exactly
  eleven days after banking. It is measured **from the 1-2 entrance state, not
  from power-on**, which is why 1-1 at 0.65 remains the only power-on-equivalent
  learned clear. (SPRT-verified local robustness at 1,900+
  zones does not compose into traversal; the policy-class claim was withdrawn:
  `CLAIMS.md` ADDENDUM N-1), and we are aware of no published per-level 1-2
  clear rate under Machado sticky-0.25, in either direction under this
  protocol. The full falsification record and the measured robustness
  profile across noise levels live in
  `docs/research/RESULTS_1_2_HONEST_PROTOCOL_2026-07-24.md`. Negative results
  carry the same evidentiary standard as positives here.
- **Super Mario Bros., EXHIBITION (search, not learning): THE COMPLETE
  GAME.** The Go-Explore solver beat all 32 levels, and the full run is a
  single verified artifact: **one controller tape from an actual cold boot
  (reset, title screen, START) through every level to the "THANK YOU
  MARIO" ending: 31,202 inputs, ~35 minutes of gameplay, zero state loads,
  every level boundary receipted, deterministic sha256 across replays**
  (`docs/receipts/full_run/`: the 31 KB tape, per-level receipts, ending
  frame; assembler: `scripts/assemble_full_run.py`). Both silently-looping
  mazes fell to direction-aware cells plus saturation-triggered exploration
  inversion; the final pipe-maze fell to a measured pipe-entry macro; the
  ending itself had to be *discovered* (the victory screen is invisible to
  next-level detectors, the campaign's last lesson). The research trail
  (three consultation rounds, every falsified hypothesis) lives in
  `docs/research/`. All of this is the *search system* solving the game:
  always labeled, never presented as learning.
- **Other games: EXHIBITION, in flight, counted honestly.** The same
  unmodified solver drives every campaign; only the profile changes.
  **Bubble Bobble** is chained and banked through **round 98**
  contiguously, with round 99 split and 99-0 solved, 99-1 (the boss room)
  open (`docs/receipts/bubble_bobble_chain_census_2026-09-02.md`, from
  `runs/bubble_bobble/chain_day2f/chain.jsonl` and
  `runs/bubble_bobble/chain_day2g/chain.jsonl`). **Castlevania** stands at
  **blocks 0-2**, banked as a power-on chain that walks 0 -> 1 -> 2
  (`docs/research/CLEAR_GAP_CLOSURE_2026-08-26.md`); the block-3 hall is a
  genuine open wall, not a formality, and the honest statement is that block
  count on its own. The "of ~18" denominator this line used to carry is
  dropped: no total block count for the game is derived anywhere in this
  repo, so it was an assertion, not a measurement.
  **Contra** has ten campaigns with empty `solutions/` directories
  (`runs/breadth_contra/`); its stage-1 base wall is characterized in
  `docs/receipts/contra_wall_dossier_2026-07-31.md` and it is a research
  lane, not a pending win. **Lost Levels** cleared World 1 and 2-1 cold with
  zero new solver code.
- **16 games have hand-authored reward functions with real win predicates**:
  Mario, Contra, Castlevania, Mega Man, Metroid, Zelda, Tetris, Bubble Bobble,
  Punch-Out, Kung Fu, Gradius, Excitebike, Ghosts'n Goblins, DuckTales, Kid
  Icarus, Double Dragon. Every reward's RAM addresses are validated against the
  live emulator (drive the game, diff RAM) -- with two ledger-BLOCKED
  exceptions named at the end of this bullet; `episode_success()` is a genuine
  win (stage/match/floor/round clear or game beaten), never a "positive
  cumulative reward" proxy. **Win RAM verified live** (reached the event on
  the emulator) for SMB. **Punch-Out and Kung Fu are not**: both carry
  `WinWitness::Unwitnessed` in `WIN_WITNESS_LEDGER`
  (`nes_core/src/rewards.rs`, established by
  `docs/research/UNWITNESSED_SEMANTICS_2026-08-27.md`), and both have been
  falsified in live play rather than merely left unreached. Punch-Out's win
  latch ($0001) holds at 0 while a pure-NOOP continuation from the archived
  knockdown state refills opponent HP from 0 back to 96; Kung Fu's floor byte
  ($0058) reads 0 in 32 of 32 banked cells across about 719,500 steps. Other
  games do carry witnessed clears of their own (Bubble Bobble's round clear,
  Excitebike's finish); the ledger, not this paragraph, is the roster. The
  rest key on reachable RAM with the final-boss values cross-sourced (labeled
  in-code) until an agent or a near-boss save-state reaches those endgames.
  **These make the games trainable and measurable. SMB 1-1 is the first
  LEARNED cold-start clear under the
  honest protocol; no other game has one yet: winning them for real is a
  matter of training compute plus the sticky-robustness research, not
  missing code.** One status this paragraph must carry and used to omit:
  `ZeldaReward` and `MetroidReward` are **ledger-BLOCKED** (CLAIMS.md,
  2026-08-25) -- both declare compiled-in RAM constants sourced from an
  external disassembly rather than this project's own discovery tools, so
  neither may produce a LEARNED-ledger claim until the addresses are
  re-derived here or the Tier-2 freeze is deliberately extended to name
  them. They remain trainable for EXHIBITION scaffolding.
- **DreamerV3 world-model trainer, scaffolded and trains end-to-end**, but has
  not been converged to outperform PPO on these games; it is a research path,
  not a shipping result.

The emulator itself is the mature layer: byte-exact CPU (nestest, registers +
CYC), the **150-test parity gate** green (`make parity`; see the count receipt
below), a 34-tape Mesen-oracle lockstep
(33 tapes gated with measured ceilings; the Karate Kid tape is captured but has no baseline yet and skips by name), 790 of
796 library ROMs (99.2%) booting into a live screen, and a differential fuzz of
the ASM core against the pure-Rust reference with zero divergence over 2.8B
instructions. Recent
fidelity fixes (MMC5/MMC1-SUROM/MMC3 banking, PPU forced-blank backdrop +
color-emphasis, OAM-DMA bus routing) were validated against Mesen as the
ground-truth oracle, and the whole change set was put through an adversarial
regression review.

**Accuracy status (the honest gap).** What *passes today*: nestest byte-exact
including cycle count (CYC), the 34-tape Mesen-oracle lockstep (33 gated with measured ceilings; the Karate Kid tape is captured but not yet baselined and skips naming that)
(`tests/parity/test_mesen_lockstep.py`), and the 150-test parity gate (`make
parity`). What is **not** yet done: the full public **blargg CPU/PPU/APU
test-ROM gauntlet** has not been run end-to-end as a gate. Individual blargg
ROMs have been read during fidelity work, but "passes the blargg suite" is not
a claim this project has earned suite-wide; running that gauntlet is open work,
not a shipped result.

**Parity coverage, 2026-12-23.** The command below selects 150 of 151 cases.
The current run passed 146, skipped three, and recorded one expected failure.
One case fell outside the parity marker. The [September collection log](docs/receipts/readme_uncited_2026-09-09/parity_collect.raw.txt)
shows the previous 149-case selection. The additional case covers the
Karate Kid tape and skips until it has a baseline.

```sh
.venv/bin/python -m pytest tests/parity/ -q -m parity --collect-only
```

### Game readiness

| Game | Reward + win predicate | Start state | Win RAM |
|---|---|---|---|
| Super Mario Bros. | ✅ flagpole + castle (world-byte) | ✅ | **verified-live** |
| Punch-Out!! | ✅ match-id KO/TKO latch | ✅ | unwitnessed (win latch falsified live) |
| Kung Fu | ✅ floor-clear + Sylvia | ✅ | unwitnessed (measured null, 32/32 cells) |
| Contra | ✅ per-stage clear ($0030/$003B) | ✅ | cross-sourced |
| Castlevania | ✅ Dracula (final block) | ✅ | cross-sourced |
| Metroid | ✅ Mother Brain + escape | ✅ | reachable RAM |
| Zelda | ✅ Ganon / ending song | ✅ | reachable RAM |
| Mega Man (2) | ✅ shaping (no all-Masters flag) | ✅ | n/a (no game-win flag) |
| Bubble Bobble | ✅ round-clear | ✅ | round-clear observed live (solver chained to round 98; 99-0 solved, 99-1 open) |
| Tetris | ✅ line-goal | ⚠ capture | **verified-live** (line goal, rendered SUCCESS frame) |
| Excitebike | ✅ track-section finish | ✅ | **verified-live** (power-on tape, FINISH frame) |
| Ghosts'n Goblins / DuckTales / Kid Icarus | ✅ stage/level clear | ✅ | unwitnessed (cross-sourced addrs, measured null) |
| Gradius | ⚠ stage clear, disarmed in code | ✅ | none yet: no byte is trustworthy as the stage index |
| Double Dragon | ✅ mission-clear | ✅ | cross-sourced |

The **Win RAM** column defers to `WIN_WITNESS_LEDGER` in
`nes_core/src/rewards.rs`. That ledger is the source of truth for what has
been witnessed here, not this table. Its four `Witnessed` rows are SMB,
Excitebike, Bubble Bobble and Tetris, and those are exactly the four rows
marked **verified-live** above. The remaining labels in this column
(`cross-sourced`, `reachable RAM`, `n/a`) describe where the addresses came
from and predate the ledger's vocabulary; read the ledger's own status, not
this wording, for whether a win has been witnessed.

## Architecture

One Rust core, one PyO3 boundary, five things built on top of it: the
solver, the trainer, the eval harness, the live show, and the desktop GUI.
Everything below the boundary runs per step in Rust (emulation, reward,
frame preprocess, depth tracking) behind a single call.

```mermaid
flowchart TB
    subgraph Consumers["Python consumers"]
        Solver["Go-Explore solver<br/>scripts/go_explore_solve.py<br/>cell archive · save-state restore<br/>· wall-class arms"]
        Trainer["Trainer (src/training)<br/>vanilla_ppo (default)<br/>+ save-state / backward curriculum<br/>· GA + dreamer legacy"]
        Eval["Honest eval<br/>scripts/eval_game.py<br/>sticky · jitter · greedy+sampled<br/>· segment_probe"]
        Show["Live show<br/>scripts/live_solve_show.py<br/>hero cam · swarm grid · chorus audio<br/>(make show / make launcher)"]
        GUI["PyQt6 GUI (src/gui)<br/>grid · dashboard · mixer · replay"]
        EncSel{"encoder?"}
        CNN["PolicyNetwork<br/>Nature-DQN / IMPALA<br/>1.7M+ params, 4x84x84"]
        Tile["TilePolicyNetwork<br/>~14k params, tile grid + scalars"]
    end

    subgraph Boundary["Boundary"]
        PyO3["PyO3 / maturin wheel<br/>pool.step_all · save_state / load_state"]
    end

    subgraph Core["nes_core (Rust)"]
        Pool["Pool<br/>rayon par_iter, N workers, zero IPC"]
        subgraph Worker["NESEnvironment (per worker)"]
            CPU["6502 CPU<br/>interpreter + asm_cpu (AArch64 ASM)"]
            PPU["PPU<br/>per-pixel + ppu_neon batched"]
            APU["APU<br/>5-channel"]
            Mappers["Mappers (37)<br/>NROM, MMC1, MMC3, MMC5, VRC..."]
        end
        State["Save-state<br/>21,164-byte versioned blob"]
        Rewards["Reward functions (16 games)<br/>dense progress + real win predicate<br/>RAM validated live"]
        FrameSink["Frame sink<br/>NEON XRGB->gray->84x84->f16"]
        AudioSink["Audio sink<br/>cpal stereo + pan matrix"]
    end

    Solver --> PyO3
    Trainer --> PyO3
    Eval --> PyO3
    Show --> PyO3
    GUI --> Trainer
    Trainer --> EncSel
    EncSel -->|nature_dqn / impala| CNN
    EncSel -->|smb_tiles| Tile
    PyO3 --> Pool
    Pool --> Worker
    Pool --> State
    Worker --> Rewards
    CPU --> PPU
    CPU --> APU
    CPU --> Mappers
    Worker --> FrameSink
    Worker --> AudioSink
    State -->|"archive cells / tape roots"| Solver
    FrameSink -->|numpy| Trainer
    FrameSink -->|frames| Show
    Rewards -->|reward + breakdown| Trainer
    Rewards -->|RAM| Tile
    AudioSink -->|Core Audio| Show
    AudioSink -->|Core Audio| GUI
    Trainer -->|metrics.jsonl| GUI
    Solver -->|"tapes + receipts"| Eval
```

**Forward correction, 2026-09-08: the save-state timings leave the diagram,
the byte count stays.** The 21,164-byte blob size is corroborated by a
tracked file, `docs/proposals/archive_engine_v2_2026-08-01.md`, which
measures a uniform 21,164 B stride across three separate archives. The
`~1.8us save / ~1.0us restore` medians the box used to carry are not
checkable from a clean clone. Their only citation, the one under
Performance below, is `runs/emulator_bench_2026-07-20.json`: all of `runs/`
is gitignored (`.gitignore:93`), that file has never been in git history on
any branch (`git log --all -- runs/emulator_bench_2026-07-20.json` returns
nothing), and its own `git_commit` stamp `14b5739` is not an ancestor of
HEAD (`git merge-base --is-ancestor 14b5739 HEAD` is false). `MISTAKES.md`
line 138 withdrew a different figure read off this same file for this same
reason on 2026-09-03. The medians may well be right; until the receipt is
committed under a tracked path, or the measurement is repeated on a commit
in `main`'s ancestry and that run is cited, the diagram does not state them.

**Follow-up, 2026-09-09: the measurement was repeated and the run is cited.** A
single-run receipt now sits under
`docs/receipts/readme_uncited_2026-09-09/`, taken at `6cfbac4`, and it puts
the medians at 1.791 us save and 1.125 us restore. The diagram still does not
carry them: a median that moves with machine load is not diagram material, and
the paragraph under *Performance* is where the numbers and their spread belong.

**Trainer modes.** `vanilla_ppo` is the default and the recommended recipe: one
shared policy, N parallel envs as rollout collectors, batched GAE, K-epoch PPO.
The older **GA-based modes** (`ga_ppo`, `pure_ppo`, PPO on top of a genetic
algorithm with a population of policies) are **legacy**: a two-day
investigation found that folding data from many distinct policies into one PPO
gradient violates PPO's stable-policy assumption and never produced a committed
clear. They remain selectable via `reinforce.trainer_mode` for comparison.

### Training loop (vanilla_ppo)

One shared policy; N parallel NES envs are rollout collectors. Two optional,
mutually-exclusive exploration aids sit on top: the **SMB save-state
curriculum** (warm-start the pool at progressively later captured states) and
**Go-Explore** (archive the furthest-reached cells as save-states, return to the
frontier, then explore onward, the lever that cracked the SMB 1-4 Bowser fight).

```mermaid
flowchart LR
    Reset["reset_all()<br/>(+ curriculum / Go-Explore<br/>warm-start)"] --> Rollout
    subgraph Rollout["Rollout (rollout_steps × N envs, no_grad)"]
        Step["pool.step_all(actions)"] --> Obs["obs + RAM + done"]
        Obs --> Reward["reward_fn.compute(ram)<br/>shaping + episode_success"]
        Reward --> Buf["obs / action / reward /<br/>value / done buffers"]
        Buf --> Step
    end
    Rollout --> Stop{"stopped<br/>mid-rollout?"}
    Stop -->|yes| Reset
    Stop -->|no| RND["RND intrinsic<br/>fold novelty into reward"]
    RND --> GAE["batched GAE-λ<br/>(per-env done-masked)"]
    GAE --> PPO["PPO K-epoch update<br/>clip + Huber value + entropy"]
    PPO --> Record["Go-Explore RECORD<br/>(save new/improved cells)"]
    Record --> Metrics["metrics.jsonl<br/>+ anti-collapse guard"]
    Metrics --> Ckpt{"checkpoint<br/>cadence?"}
    Ckpt -->|yes| Winner["retain winner<br/>(best clear_rate → winners/)"]
    Ckpt -->|no| Reset
    Winner --> Reset
```

### The learning pipeline: solver tapes to an honest number

The solver is the trainer's exploration front-end. A banked solution tape is
replayed deterministically and snapshotted every N frames into a **state
ladder**; a reverse curriculum (Salimans & Chen, arXiv:1812.03381) starts
training a few frames from the goal and walks the restart cursor `tau`
**backward** along that ladder as each rung is earned, until it is starting
from the true entrance. Only then is the policy graded, cold, from power-on.

**This pipeline has not yet produced a passing number.** It is described
here because it is what is wired and running, not because it works: its
only two verdicts to date are B4 v1 and B4 v2 above, both 0.02 greedy cold
on 1-1. The honest gate is the only part that has done its job: it rejected
both.

The load-bearing constraint: **the tape supplies start states only, no
action labels leave `scripts/mint_backward_states.py`.** Nothing here feeds
imitation, because naive BC on these same tapes was eliminated with data in
Dossier v3 (clone accuracy 1.0 collapsing to 0.00 honest success). This is
the Nature Go-Explore recipe, disclosed as a Tier-1 injection in `CLAIMS.md`.

```mermaid
flowchart LR
    Tape["Solver tape<br/>runs/live_show/.../solutions<br/>(EXHIBITION artifact)"]
    Mint["mint_backward_states.py<br/>deterministic replay,<br/>snapshot every N frames"]
    Ladder["State ladder<br/>checkpoints/backward_states/&lt;level&gt;/<br/>index.json: step · frame · gx · area"]
    Tau["Backward curriculum<br/>tau cursor walks BACKWARD<br/>once trailing success clears<br/>the rung threshold"]
    PPO["vanilla_ppo<br/>reward only, no labels<br/>+ entropy guard"]
    Winner["Retained winner<br/>keyed on at-entrance<br/>trailing success"]
    Gate{"Honest gate<br/>cold power-on · sticky 0.25<br/>· jitter 16 · 50+ eps · 2 seeds<br/>· greedy AND sampled"}
    Ledger["LEARNED ledger<br/>number published with<br/>its harness named"]
    Neg["Documented negative<br/>published to the same<br/>evidentiary standard"]

    Tape -->|"start states only"| Mint
    Mint --> Ladder
    Ladder --> Tau
    Tau --> PPO
    PPO -->|"rung cleared"| Tau
    PPO --> Winner
    Winner --> Gate
    Gate -->|pass| Ledger
    Gate -->|fail| Neg
    Neg -.->|"pre-registered next bet"| Tau
```

Every gate on that last edge is written down before the run, not after:
`docs/research/B5_PREREG_2026-08-08.md` is the live example: thresholds,
kill criteria, the greedy-and-sampled reporting clause, and an explicit
statement that a run stopped by a kill criterion *is* a reported result.

### Reward and win-predicate flow

Every game's reward reads the worker's RAM snapshot and emits (a) dense shaping
that must be dominated by (b) a **real `episode_success()` win predicate** on
validated RAM, never a "positive cumulative reward" proxy. `episode_success`
feeds curriculum promotion, winner retention, and the eval/demo "did it win?"
verdict, so a wrong predicate silently corrupts all three (the bug class this
project hunts).

Which reward a profile gets is decided by its declared `reward_id`, matched
exactly after normalisation, never by its display name:
`build_reward(reward_id: &str, weights: &HashMap<String, f64>)`
(`nes_core/src/rewards.rs:5247`) is never handed the name, so selecting on it
is impossible rather than discouraged. The older substring dispatch went out
in `2a15dfb` (2026-08-26), after it handed Zelda's quarantined win predicate
to any profile whose title contained "Zelda" while withholding Mario's
reward from `configs/smb_4_4_micro.yaml`, whose title contains no "mario".
The committed test `build_reward_dispatches_on_the_declared_id_only`
(`nes_core/src/rewards.rs:6348`) asserts both of those display names now
select nothing.

```mermaid
flowchart TB
    RAM["2 KB RAM snapshot<br/>(per step)"] --> Build{"build_reward<br/>reward_id (exact match)"}
    Build -->|"16 games"| Bespoke["Bespoke reward<br/>(Mario, Contra, Zelda,<br/>Punch-Out, Kung Fu, …)"]
    Build -->|"else"| Generic["GenericReward<br/>(motion/survival/score-hunt)"]
    Bespoke --> Shape["Dense shaping<br/>forward progress · items ·<br/>health/death · milestones"]
    Bespoke --> Win["episode_success()<br/>REAL win: stage/boss/round clear"]
    Generic --> Shape
    Generic --> NoWin["episode_success() = false<br/>(no game-specific win)"]
    Win --> Verify{"RAM verified?"}
    Verify -->|"reached the event live"| VL["verified-live<br/>(SMB, Excitebike, Bubble Bobble round,<br/>Tetris line goal)"]
    Verify -->|"boss unreachable"| XS["cross-sourced<br/>(disasm + Data Crystal, labeled)"]
    Verify -->|"falsified or never reached"| UW["unwitnessed<br/>(Punch-Out, Kung Fu, and the rest;<br/>WIN_WITNESS_LEDGER is the roster)"]
    Shape --> Trainer["Trainer"]
    Win --> Curriculum["curriculum promotion"]
    Win --> WinnerRet["winner retention"]
    Win --> Eval["eval / demo verdict"]
```

## Performance

Measured on an M4 Max MacBook Pro against nes-py (LaiNES C++) on Contra. Your
numbers will vary with chip, macOS version, and background load.

- `fs=1` single-env, full render: **0.72–0.75×** nes-py. LaiNES still wins this
  workload; the per-pixel bandwidth gap is the last open lever.
- `fs=4` single-env: **1.23–1.25×** nes-py. Beats parity.
- `fs=4` 12-parallel (training workload): **0.56×** nes-py (mean of 7 reps,
  2000 steps/worker; nes-py 14,779 fps, nes_core 8,255 fps).
- `fs=16` 12-parallel (aggressive RL cadence): **0.63×** nes-py (mean of 7
  reps, 2000 steps/worker; nes-py 14,392 fps, nes_core 9,027 fps).

The two 12-parallel figures were higher, and read the other direction, before
2026-09-08. The old harness opened nes-py's timer at `Process.start()`, before 12
process spawns, 12 `nes_py` imports and 12 ROM loads, work with no equivalent in
nes_core's Pool timer (which opens after construction, reset and a warm-up). A
ready/start barrier now opens nes-py's timer only once all 12 workers have reset
and signalled ready, matching nes_core's post-warm-up start. Under that corrected
harness, nes_core's 12-worker Pool measures slower than 12 nes-py subprocesses at
both frame_skip settings, not faster. See `docs/receipts/bench/nes_py_2026-09-08.md`
for the 56 raw reps (7 per condition, 4 conditions, asymmetric vs. barrier) and the
superseded historical figures in `CHANGELOG.md:704-705`.

Parallel throughput is the workload the trainer actually runs, and today nes_core
loses there; the single-env numbers above are its real edge over nes-py. Reproduce
with `.venv/bin/python scripts/bench_vs_nes_py.py`. Read those two single-env
figures as unbanked: the script's single-env path prints to stdout and writes no
JSON, so nothing under `docs/receipts/bench/` carries reps for them, and
`docs/receipts/bench/nes_py_2026-09-08.md` states that the 2026-09-08
re-measurement left them untouched. Only the two 12-parallel figures above stand
on committed reps.

**Save/restore latency** (full 21,164-byte `nes::State` blob; benched in
`runs/emulator_bench_2026-07-20.json` via `scripts/bench_save_restore.py`):
**median save ~1.8 µs / restore ~1.0 µs, p99 save ~4.7 µs / restore ~1.3 µs** at
one worker, and it holds at 16-worker scale (**p99 save ~4.7 µs, restore
~2.1 µs**), so "microsecond save/restore at scale" is now measured, not
asserted. Honest caveat: that run was under a concurrent ~11-core training load,
and the *mean* is inflated by rare OS-preemption outliers (a few multi-ms tail
events), so the median/p99 above, not the mean, describe the common case.
**Forward correction, 2026-09-09: the bench was re-run and banked, and the
medians hold while the p99s do not.** `runs/emulator_bench_2026-07-20.json` is a
local run artifact, matched by the `runs/` ignore rule and never committed on any
branch, so a clean checkout could not recheck the six numbers above. One run of
`scripts/bench_save_restore.py` at commit `6cfbac4`, output committed at
`docs/receipts/readme_uncited_2026-09-09/bench_save_restore_2026-09-09.json`
(transcript `.../bench_save_restore.out.txt`), now stands beside them:

| Figure above | Re-run, 2026-09-09 |
|---|---|
| median save ~1.8 us | 1.791 us |
| median restore ~1.0 us | 1.125 us |
| p99 save ~4.7 us, 1 worker | 4.166 us |
| p99 restore ~1.3 us, 1 worker | 3.000 us |
| p99 save ~4.7 us, 16 workers | 1.667 us |
| p99 restore ~2.1 us, 16 workers | 1.333 us |

n=20000 per op per phase, blob 21,164 bytes, correctness gate passed (save,
step, restore, RAM matches the pre-mutation baseline), load average 1.3 at start
against the ~11-core load the 2026-07-20 run carried. The medians reproduce. Of
the four p99s, one lands close (save at one worker, 4.166 against ~4.7) and three
do not: restore at one worker is 2.3x the figure above, save at 16 workers is
0.35x it, restore at 16 workers 0.63x. Read the six figures above as one loaded
run's numbers and the committed
receipt as the range: **microsecond save and restore, single-worker and at
16-worker scale, is measured.** The individual decimals above are not
reproducible and are kept only as the record of that run.

## Compatibility

The [December mapper 7 recheck](docs/receipts/rom_census/axrom_recheck_2026-12-23.md)
restored motion in eight titles. The emulator now applies bus conflicts
when the cartridge specifies submapper 2. It uses direct writes for
submapper 1 and for legacy images with no board variant specified.
All 32 mapper 7 images showed a screen change over 3,000 frames.

The separate `test_frame_render_all_roms.py` check samples one frame after
30 steps and requires more than 5% nonzero pixels. The initial run flagged
114 dim or blank frames and one unreadable image. Rechecking the changed
mapper reduced the count of dim or blank frames by one. This stricter
single-frame check remains red. The motion census measures whether the
framebuffer changes during startup. Neither check establishes playability.

- **37 mappers** implemented, covering **99.2%** of the 796-ROM library
  (live-screen boot, 2026-09-08 census: 790 of 796 = 99.246%, rounded to one
  decimal place; receipt
  `docs/receipts/rom_census/full_census_2026-09-08.md`).
- Discrete logic: NROM (0), UxROM (2), CNROM (3), AxROM (7), Colordreams (11,
  66), CPROM (13), BNROM / NINA-001 (34), NTDEC 2722 / SMB2j (40), Caltron
  6-in-1 (41), NINA-06 / HES (113), Action 52 (228), Camerica Quattro (232),
  Maxi 15 (234), Camerica BF9093 (71), Nina-03 / NAMCOT-00301 (79).
- MMC family: MMC1 / SxROM (1), MMC3 / TxROM (4), MMC5 / ExROM (5), PxROM / MMC2
  (9), MMC4 / FxROM (10), TxSROM (118), TQROM (119), NWC 1990 (105), NES-ZZ
  multicart (37), NES-QJ multicart (47).
- Konami VRC: VRC2a (22), VRC2b (23), VRC4 (21, 25), VRC6 (24, 26), VRC7 (85).
- Namco + Sunsoft + Tengen: N163 (19), Sunsoft-4 (68), FME-7 (69), Tengen
  RAMBO-1 (64).
- Unsupported mappers and malformed headers raise a clean `RuntimeError` at load
  time. Check programmatically with `nes_core.supported_mappers()`.

## Features

**Emulator core**
- Full Rust NES core: 6502 CPU, PPU, APU, 37 mappers, versioned save state
  (`NCST\x01` magic).
- AArch64 assembly 6502 core behind `asm_cpu`; falls back to the pure-Rust
  core for unported opcodes. Hit rate 99.97% on one ROM (Mario Bros, 305
  fallbacks in 1,000,000 `Nes::step` calls), recorded 2026-04-20 in the
  archived `docs/proposals/archive/unified_rust_plan_v2.md`. That figure is
  historical, not a current measurement: the ASM dispatch path changed in
  `77edddb` (2026-07-06), `a11d8cb` (2026-07-11) and `e9f3164` (2026-08-14,
  DMC DMA stall accounting), and nothing has re-measured it since. The hit
  counter is off in a default build. **Forward correction, 2026-09-09: that
  re-derive command was run, and it cannot re-derive this figure.** `cargo run
  --release --features asm_cpu,asm_hit_counter --example asm_cpu_demo` at commit
  `6cfbac4` reports `ASM fast-path hits: 1000000 (100.00%)`, `Rust fallback
  hits: 0 (0.00%)` over 1,000,000 `Nes::step` calls, because the ROM it builds
  is a synthetic NROM arith-loop written entirely from ported opcodes
  (`nes_core/examples/asm_cpu_demo.rs`). It measures that the dispatch path is
  live, not what a real ROM's fallback rate is. The one example that does take a
  real ROM, `asm_vs_rust_bench`, defaults to the same Mario Bros. ROM and prints
  `ASM instructions executed: 270527` over 600 frames with no fallback count and
  no instruction denominator, so no committed command yields a rate. Receipts:
  `docs/receipts/readme_uncited_2026-09-09/asm_hit_rate.raw.txt` and
  `docs/receipts/readme_uncited_2026-09-09/asm_real_rom.raw.txt`. Closing
  99.97% needs a counter that reports hits and fallbacks together on a real ROM,
  which is a code change, not a run.
- Batched PPU via NEON SIMD with mid-scanline fallback for state changes the
  batched path cannot capture.
- Rayon-based in-process worker pool. No IPC, no shared memory, no pickling.
- PGO build pipeline (`scripts/pgo_build.sh`) with 3-stage instrument → profile
  → rebuild.
- macOS-native audio via cpal. 5-channel pan matrix, per-channel resampler
  (43653 Hz → 44100 Hz).

**Training stack**
- **Vanilla PPO (default).** Single shared policy, N parallel envs, batched
  GAE, K-epoch update, the literature recipe that empirically clears SMB 1-1.
- **Save-state curriculum** (SMB): auto-snapshots the pool when it reaches a new
  level and warm-starts every env from it, advancing stage by stage.
- **Two policy architectures** dispatched by `reinforce.encoder`:
  - **Nature-DQN CNN** or **IMPALA ResNet** on stacked pixels. Universal: works
    on any ROM with no per-game code. ~1.7M to 2.1M params: 1,689,769
    (Nature-DQN) and 2,086,361 (IMPALA), counted from the layer widths in
    `src/models/policy_network.py` at a 4-frame stack, 84×84 input and 8
    actions. Corrected 2026-09-08 from a claimed 3.4M upper bound that no
    committed revision of that file has ever produced: IMPALA's
    `CHANNELS = (16, 32, 32)` has never widened.
  - **Tile-based MLP** (SMB): reads RAM directly into a 13×13 semantic tile
    grid + scalars. ~14k params. Shrinks the search space ~120× so PPO
    gradients can actually steer the policy.
- **Dense reward shaping** for SMB: RAM-readable progress checkpoints fire
  bonuses at each major obstacle, giving PPO intermediate signal instead of one
  sparse flag reward.
- **Auxiliary losses & exploration helpers**: RND intrinsic motivation, DrQ
  random-shift augmentation (pixel mode), symlog reward transform, optional
  elite-diversity preservation.
- **DreamerV3 world-model trainer** as an alternative (`training_mode: dreamer`),
  categorical 32×32 latent RSSM, decoder reconstruction, λ-returns on imagined
  rollouts, Polyak-EMA target critic, atomic checkpointing with auto-resume.
- **Legacy GA modes** (`ga_ppo`, `pure_ppo`, PPO on a genetic algorithm with
  behavior-cloning warm start); kept for comparison, not the recommended path.
- **PyTorch MPS** policy training. **Core ML export** for elite genomes; ANE
  inference in replay (~8× faster than MPS at batch 1).

**Observability**
- **TrainingDashboardWindow**, single-pane observer view: best/avg fitness,
  reward signal stack, PPO learning telemetry, world-model losses, depth +
  curriculum success, replay-buffer fill, depth records, highlight clips, and a
  live world-model reconstruction strip (original vs. decoded frames).
- **Live frame grid** for all N workers, **reward-tuning sliders**, an **audio
  mixer** with per-worker solo, **replay and play windows**, and an
  **auto-clip highlight recorder** that flushes the last 4 seconds of any worker
  that triggers a banner event to `highlights/*.mp4`.

## Testing and validation

Correctness here is a gate, not a vibe. Everything runs locally; nothing
depends on a hosted runner.

```bash
make test        # 6,785 pytest tests (tests/, 120s timeout), no ROM needed
make test-fast   # 6,742: the same minus 43 slow-marked tests, the inner loop
make selftest    # GUI widget construction, headless (offscreen Qt)
make parity      # 150 selected parity cases, including data-dependent skips
make pool-test   # Rust pool/spectator tests behind --features python

# Rust CPU gate: nestest, 8,991 instructions byte-exact. Not
# --all-features, which turns on the PyO3 `python` feature: that builds
# the lib test binary against pyo3's `extension-module`
# (`nes_core/Cargo.toml`), which leaves libpython unlinked, so the binary
# will not launch on its own and this gate never runs.
cd nes_core && cargo test --features asm_cpu --test nestest_validation

# Library-wide sweeps (~3 min each; require ROMs in roms/)
python scripts/playability_sweep.py    # boots but doesn't progress
python scripts/parity_sweep.py         # RAM divergence vs nes-py
```

**Forward correction, 2026-09-09: the `--all-features` failure is measured now,
not asserted.** Running it once at commit `6cfbac4` reproduces the abort exactly:

    $ cd nes_core && cargo test --all-features
         Running unittests src/lib.rs (target/debug/deps/nes_core-42bc540bce1c139d)
    dyld[37250]: symbol not found in flat namespace '_PyExc_BaseException'
    error: test failed, to rerun pass `--lib`
    ... (signal: 6, SIGABRT: process abort signal)
    exit=101

Full transcript: `docs/receipts/readme_uncited_2026-09-09/cargo_all_features.raw.txt`.
The lib test binary builds and then dies in dyld on the first unresolved
libpython symbol, at rc=101, which is why the note above says this is not the
CPU gate. `CONTRIBUTING.md` carries the same note and the same citation.

What the numbers are, as of this writing:

| Gate | Size | What it catches |
|---|---|---|
| `make test` | 6,785 pytest tests, 6,742 in the fast lane (`pytest --collect-only`, 2026-09-09, receipt `docs/receipts/readme_uncited_2026-09-09/full_collect.raw.txt` and `.../fast_collect.raw.txt`) | Trainer, solver, eval-harness, reward, GUI-adjacent logic |
| `make parity` | 150 tests: 17 recorded tapes × 2 checks (golden diff + determinism), a **34-tape Mesen-oracle lockstep** (33 tapes gated with measured ceilings; the Karate Kid tape is captured but has no baseline yet and skips by name), an 18-case byte-exact ROM fleet, plus the harness's own units | Palette, scroll, sprite, timing and mapper regressions against a ground-truth oracle |
| nestest | **8,991 instructions byte-exact**: PC, opcode, A/X/Y/P/SP **and CYC** vs the Nintendulator golden trace | The CPU spec itself; every official and undocumented opcode |
| Rust crate | 778 in-crate `#[test]` functions (`--features asm_cpu`; 670 with default features) + 82 integration tests | Mappers, PPU/APU state machines, save-state round-trips, pool behavior |
| ASM differential fuzz | 2.8B randomized instructions (`nes_core/SECURITY.md`), **0 divergences** in A/X/Y/SP/P/PC or the 2 KB RAM FNV-1a hash | The AArch64 performance path drifting from the pure-Rust reference |
| `make provenance-check` | allowlist + quarantine + profile scan | Tier-3-contaminated artifacts leaking into a Learned-ledger run |

Five validation layers, each catching a different class of bug, see
`docs/ARCHITECTURE.md#validation-harnesses` for the pyramid. In short:
**nestest** is the CPU spec gate; the **byte-exact ROM fleet** is the strictest
end-to-end test; the **playability sweep** catches games that boot but don't
progress (the layer that surfaced both the Bill & Ted's and Zelda boot bugs).

Beyond the code gates, the *result* gates: the honest protocol
(`scripts/eval_game.py` with `--sticky-prob 0.25 --start-jitter 16
--action-select {greedy,sampled}`, two seeds, the episode floor set by
`CLAIMS.md`) is what decides whether a number may be called LEARNED, and
pre-registration
(`docs/research/B5_PREREG_2026-08-08.md`) is what decides whether it may be
called a result at all. See `nes_core/SECURITY.md` for the latest fuzz soak
numbers.

## Limitations and roadmap

What this release **does** ship:

- A fast Rust NES emulator with 37 mappers (790/796 ROMs boot to a live
  screen), byte-exact CPU validation via nestest (8,991 instructions,
  registers + cycle count) and a 34-tape Mesen-oracle lockstep (33 gated with measured ceilings; the Karate Kid tape is captured but not yet baselined and skips naming that), plus an
  AArch64 ASM 6502 core (differential-fuzzed against the pure-Rust
  interpreter for 2.8B instructions, zero divergence).
- The training stack: rayon worker pool, vanilla-PPO trainer (default) with
  save-state and backward curricula, tile and pixel-CNN encoders, RND
  exploration, a DreamerV3 scaffold, and Core ML export.
- The generic Go-Explore solver, its wall-class arms, the state-ladder minting
  pipeline, and the live show + control panel.
- Validation gated by `make parity` (150 tests) and the nestest CPU harness;
  claims gated by `make provenance-check` and the honest-eval harness.

What this release **does not** ship:

- **Pre-trained checkpoints.** Checkpoints are gitignored; train them yourself
  with the flow above. On SMB, the honest learned result to date is **1-1 at
  0.65 pooled** (0.56 / 0.74 per seed) under the full sticky protocol (1-2 is
  31/100 at-entrance under the canonical protocol, superseding the
  pre-registered three-seed negative; 1-2 has never been evaluated from true
  power-on, and only 1-1's entrance state is power-on equivalent, which is why
  1-1 at 0.65 remains the only power-on-equivalent learned clear: `CLAIMS.md`
  ADDENDUM C2-1 and ADDENDUM HP-1, both 2026-08-27); the 32-level traversal
  that exists is EXHIBITION (search output), not a learned policy,
  see *What actually works today*.
- **A clearing Contra policy.** Contra learns under the pixel-CNN + RND recipe
  but does not yet clear stage 1: across `checkpoints/contra*`, 772 rows of PPO
  metrics read `vanilla_ppo_clears` max 0, with `max_screen` topping out at 10
  of 12 (`docs/research/CONTRA_WALL_2026-08-27.md` §7). No lever is diagnosed
  yet; the camera-lock wall that document characterises is on the EXHIBITION
  search arm, not this learned one.
- **Tile encoders for games other than SMB.** The framework
  (`src/emulation/tile_observations/`) is generic; each new game needs a per-game
  RAM decoder (~1 day of NESdev-wiki reading). The other games train on the
  universal pixel-CNN path meanwhile.
- **A converged DreamerV3 policy.** The world-model scaffold trains end-to-end
  but has not been converged to beat PPO on these games: open research.
- **All 796 library ROMs booting.** One load failure (`Yoshi (USA).nes`) is a
  truncated dump, not an emulator bug; five ROMs (Addams Family - Pugsley's
  Scavenger Hunt and King Neptune's Adventure, mapper 1; Mach Rider and
  Mario Bros, mapper 0; Death Race, mapper 11) load but freeze on a static
  screen and are open emulator issues.
- **A completed public accuracy gauntlet.** nestest (registers + CYC), the
  34-tape Mesen-oracle lockstep (33 gated with measured ceilings; the Karate Kid tape is captured but not yet baselined and skips naming that), and the 150-test parity gate pass; the full
  public **blargg CPU/PPU/APU test-ROM suite** has not yet been run end-to-end
  as a gate (see *Accuracy status*).
- **A second game beaten.** SMB is the one completed game. Bubble Bobble is
  chained to round 98 with the round-99 boss open, and Castlevania to
  blocks 0-2 of ~18, both in flight, both EXHIBITION, neither finished.
- **Unattended "point it at any game" operation.** Generic clear detection is
  not yet trustworthy enough to leave running (the confluence detector's
  combat-blip and room-transition failure modes are open), so campaigns are
  attended. That fix is the stated prerequisite for the League in
  `docs/proposals/TOTALITY_BASIS_2026-08-08.md`.
- **USB-DAC audio sign-off.** Done on built-in MacBook speakers and headphones;
  run `scripts/audio_signoff.py` for the 60-second harness on your own devices.
- **Metal-accelerated PPU rendering.** A v1 palette-expand kernel exists
  (`nes_core/src/metal_render.rs`) but Metal dispatch overhead dwarfs the
  per-frame compute at this workload size. A batched-across-workers v2 is open
  research.

Near-term roadmap: the current plan of record is
`docs/proposals/STRATEGY_2026-08-14.md` (superseding
`STRATEGY_2026-08-08.md`), with current direction in
`docs/proposals/DIRECTION_2026-08-28.md`; gates are written to be failable
and falsifiers name their instruments. The headline items:

- **Breadth, measured against a basis, not a wish list.**
  `docs/proposals/TOTALITY_BASIS_2026-08-08.md` argues that games are bundles
  of *mechanism classes* and that totality means covering the classes, not
  collecting titles. It names ten classes, an 8-game basis that spans them
  (SMB1, Castlevania, Contra, Mega Man, Punch-Out, Tetris-B, Metroid, Zelda),
  and scores progress as **2 of 8 certified** today: linear momentum
  platforming and coverage/maze, both by receipted show-mode clears.
- **Finish the second and third campaigns:** Bubble Bobble from the round-99
  boss (99-1), and the Castlevania hall (the class-4 orthogonal-progress
  wall) under one pre-registered arm with its prior and stopping rule stated
  up front.
- **Make unsticking self-arming.** Today one arm fires from telemetry and the
  rest are human-set flags; the T1 productization (stall watchdog → diagnosis
  bundle → agent) is the differentiating piece and is scheduled, not shipped.
- **Trustworthy generic clear detection**, which is what stands between the
  current attended campaigns and unattended breadth.
- **The learned-ledger frontier: SMB 1-2 under the honest protocol.** The
  documented negative bounds today's policy class; the current bet (the
  reverse start-state curriculum) is pre-registered in
  `docs/research/B5_PREREG_2026-08-08.md` with its kill criteria fixed in
  advance. **Its standing prior is two attempts and two failures**: 0.02
  greedy cold on the 1-1 control both times, against the 0.65 the same
  stack reaches without it, and the 1-2 attempt therefore proceeds only
  under a written prereg deviation, not on a gate it passed.
  **One generalist policy** across levels with a generic reward
  remains the unsolved version of this benchmark and where the real learning
  contribution would live.
- Close the `fs=1` single-env perf gap with LaiNES (currently ~0.7×).

This is **pre-release** software. Expect the README and docs to be revised as
each batch lands.

## Directory layout

```
.
├── nes_core/          Rust NES core crate (maturin wheel)
│   ├── src/             CPU, PPU, APU, mappers, pool, pyo3 bindings
│   ├── benches/         cargo-bench harnesses
│   ├── examples/        asm_diff_fuzz, etc.
│   ├── tests/           Rust integration tests
│   └── SECURITY.md      unsafe audit + FFI boundary notes
├── src/               Python trainer + GUI
│   ├── emulation/       rust_pool_adapter, frame_utils
│   │   └── tile_observations/   per-game RAM-tile decoders (smb.py)
│   ├── training/        Trainer, go_explore, backward_curriculum, curriculum,
│   │                    plr, ppo/gae, BC, narrator, depth, replay_buffer,
│   │                    DreamerTrainer + GA (legacy)
│   ├── gui/             PyQt6 windows (main, grid, training_dashboard,
│   │                    replay, mixer, ...)
│   ├── models/          PolicyNetwork (CNN), TilePolicyNetwork (MLP),
│   │                    WorldModel (Dreamer), DreamerActor/Critic, RND,
│   │                    Core ML export
│   ├── audio/           Thin façade over nes_core.AudioMixer
│   ├── utils/           Reward factory (dispatches to nes_core)
│   ├── diagnostics/     Opt-in worker instrumentation (worker_debug.py)
│   └── forge/           Wall-stall detection, diagnosis, mechanism proposal
│                        and gating (docs/proposals/FORGE_SPEC_2026-09-01.md)
├── configs/           Per-game profiles. mario_vanilla_ppo.yaml is the
│                      launcher default for Mario; mario_tiles.yaml and
│                      mario.yaml are alternate profiles.
├── docs/              Architecture, research record (docs/research/),
│                      strategy + design memos (docs/proposals/),
│                      per-feature design docs (docs/design/),
│                      run receipts (docs/receipts/), media
├── scripts/           install, capture_start_state, train_game, eval_game,
│                      go_explore_solve, mint_backward_states, segment_probe,
│                      live_solve_show, show_launcher, provenance_check,
│                      scoreboard, pgo_build, benches
├── tests/             pytest suites (tests/parity/ is the differential gate)
├── runs/              Campaign output: archives, tapes, entrances, receipts
├── reports/           Compatibility scan output
├── CLAIMS.md          The claims policy — authoritative for every number
└── roms/              User-supplied .nes files (gitignored)
```

**Forward correction, 2026-09-08: the `src/` tree above now lists all eight
of its subdirectories.** Until today it listed six. `src/forge/` (nine modules
plus `__init__.py`, eleven `tests/test_forge_*.py` suites, spec in
`docs/proposals/FORGE_SPEC_2026-09-01.md`) landed 2026-09-01 in `0a1b2f5`,
after this section's previous edit on 2026-08-08 in `2f480db`, so it was never
added here. `src/diagnostics/` has been tracked since the initial commit
`55e5333` on 2026-04-27 and had never appeared in this README at all. Only
those two rows changed; the rest of the listing is as it was. Re-derive the
set with `git ls-files src | sed -E 's#^src/([^/]*).*#\1#' | sort -u`, which
returns `__init__.py` plus exactly the eight directories above.

## License

MIT: see `LICENSE`. The Rust crate is dual-licensed under MIT or Apache-2.0
(`nes_core/LICENSE-MIT`, `nes_core/LICENSE-APACHE`) because upstream mapper code
was forked under that scheme.

You must supply your own NES ROMs, and use only ROMs you legally own. No
commercial game ROM is distributed with this project; the only ROM artifacts
that ship are the non-commercial CPU diagnostics under `roms/.test_roms/`,
named in *Acknowledgements* with their redistribution basis in
`roms/.test_roms/PROVENANCE.md`.

## Acknowledgements

This project builds on the work of several open-source NES emulators. None of
their code ships in this repo, but the lineage is real and worth naming.

- [**RustedNES**](https://github.com/PhilipK/RustedNES) (MIT/Apache-2.0): the
  starting point for the pure-Rust core. Several mappers (MMC3, MMC5, MMC2) and
  the VRC6 audio channel were forked and then heavily reworked: cycle timing
  tightened to match Mesen, save-state versioning added, and the per-pixel PPU
  rewritten so the AArch64 ASM CPU and NEON batched PPU could share a hot path.
  The dual MIT-or-Apache-2.0 licensing on `nes_core/` is carried over from this
  lineage.
- [**LaiNES**](https://github.com/AndreaOrru/LaiNES) (GPL-3.0): the C++
  emulator that backs `nes-py`. Used strictly as a structural and behavioral
  reference: when our CPU diverged from the canonical 6502 trace, LaiNES was
  read alongside the NESdev wiki to figure out which side was wrong. The
  cycle-locked `advance_one_frame` loop and the abs-mode MMIO early-commit
  semantics were both informed by reading LaiNES. No LaiNES code is present in
  this repo.
- [**nes-py**](https://github.com/Kautenja/nes-py) (MIT): the Python wheel
  wrapping LaiNES. Used as the throughput bake-off baseline for every perf
  commit (`scripts/bench_vs_nes_py.py`) and as the diff oracle for the parity
  tapes.
  Legacy bake-off deps live in `requirements-legacy-bakeoff.txt`; nes-py is not
  on the runtime path.
- [**Mesen**](https://www.mesen.ca/) (GPL-3.0): used as the ground-truth oracle
  for fidelity work. The Lua test-runner mode (`Mesen --testRunner`) drives a
  34-tape diff harness (`tests/parity/test_mesen_lockstep.py`,
  `scripts/tracing/mesen_*.lua`) that catches CPU/RAM/PPU divergence. Several
  real bugs (PPU $2002 reset value, MMC1 RMW consecutive-write filter, NES 2.0
  PRG-RAM nibble parsing) were found by diffing against Mesen traces. No Mesen
  code is present in this repo.
- [**NESdev Wiki**](https://www.nesdev.org/wiki/): indispensable reference for
  every mapper, PPU state-machine quirk, and APU oddity in this codebase.
- **blargg's NES test ROMs**: the standard public CPU/PPU/APU accuracy
  gauntlet. Individual ROMs were read during fidelity work; the full suite is
  not yet run end-to-end as a gate (see *Accuracy status*). nestest and the
  Mesen-oracle lockstep are the current CPU gates.
- **kevtris's nestest** + the **Nintendulator golden trace**: drive the
  byte-exact CPU validation harness (8,991 instructions, every official +
  undocumented opcode). These are the only third-party ROM artifacts
  distributed with the project, and they are tracked so the gate runs on a
  fresh clone. Neither carries an explicit licence; the redistribution basis
  is stated in full at `roms/.test_roms/PROVENANCE.md`.
