# Super Mario Bros. search and evaluation

This technical record preserves the methods, equations, negative results
and bibliography from the [earlier project overview](https://github.com/mstits/neural-entertainment-system/blob/f359b43/README.md).
Paths in code spans are relative to the repository root. Use the
[claims ledger](../../CLAIMS.md) for later corrections and the
[runbook](../README.md) for current commands. The cold-boot search
tape and the PPO evaluations have different starting conditions.

## 1. [EXHIBITION] The search system beat Super Mario Bros: the whole game

From an actual cold boot (reset, title screen, START press) through all 32
levels to the "THANK YOU MARIO - YOUR QUEST IS OVER" ending, as one verified
controller tape with per-level receipts and a deterministic sha256
([release with video, tape, and receipts](https://github.com/mstits/neural-entertainment-system/releases/tag/smb-complete-v1)).

![The finale: Bowser's bridge, the axe, the princess](../media/run_finale_princess.gif)

*The final minutes of the verified run (EXHIBITION, search output, not a
learned policy): 8-4's pipe maze, Bowser's bridge, the axe, the rescue.*

A Go-Explore solver (deterministic Rust emulator, microsecond save-states,
first-return-then-explore over a cell archive) beat **all 32 levels**, and
the whole run is one verified artifact: a single controller tape from an
actual cold boot through every level to the ending. **31,202 inputs, ~35
minutes of gameplay, zero state loads, every level boundary receipted, and a
deterministic sha256 across replays** (`docs/receipts/full_run/receipts.json`
records all of it; `state_loads: 0`, `cold_boot: true`). Re-verified
2026-09-01 on the build recorded in the receipt: the tape replays to the ending with all 32
level boundaries matching the receipt
(`docs/receipts/full_run/replay_2026-09-01.json`). Scope note, so the two
receipts are never merged into one claim: that re-verification is the tape
replaying on **this repo's own core**; the independent Mesen cross-check
holds only **through 4-3 and diverges from 4-4 due to fixed-cycle replay drift**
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

## 2. [LEARNED] World 1-1, cleared at 0.65 under the honest protocol

The learned ledger's headline is one level, and it is measured under the
research-standard bar: cold power-on for 1-1 (whose entrance state is
power-on equivalent), a declared entrance state for every other level, zero
mid-episode state loads, greedy action selection, 25% sticky actions, 0-16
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
0.633) pools to the same 0.65, which is where the "63-67% per seed" band
in older write-ups comes from; at the floor-meeting 50 episodes the
per-seed spread is wider, 56-74%, and that is the honest band. B4's two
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

  ![A learned composite playing World 1](../media/world1_learned.gif)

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

## 3. [FIDELITY] Mesen-checked receipts under both of them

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
2026-09-03* section, the paragraph above is ahead of the file the original README's
own preamble calls authoritative, and that section is to be read against
this correction rather than instead of it. The addendum is owed; nothing in
the attribution above waits on it.

**Forward correction, 2026-09-08, 19:05: the ledger has absorbed it.** The dated addendum landed under CLAIMS.md's *SMB FULL-LENGTH MESEN CROSS-CHECK 2026-09-03* section in commit `2576fa6`, beneath the sentence it corrects; the receipt, the original README and the ledger now say the same thing, and the paragraph above is kept as the record that they briefly did not.

**Forward correction, 2026-09-09: the frame length is a named property of every record now.** The env's default step is 29,781 CPU cycles per frame against the hardware's 29,780.5, so every provenance record now carries a `frame_mode` of `fixed_29781` or `hw_anchor` (absence in an older receipt means `fixed_29781`), the parity gate refuses a receipt whose mode differs from its tape's lineage, and every committed tape and baseline was searched under the fixed count and stays valid under it (`3f5d893`, `src/utils/frame_mode.py`, `src/utils/parity_gate.py`).

The core is never claimed byte-identical to Mesen. The honest gap (the full
public blargg gauntlet is not yet run end-to-end as a gate) is stated in
[the validation guide](../ARCHITECTURE.md#validation-harnesses).

The emulator and the honest-evaluation harness are the mature layers; a
single generalist agent does not exist yet.

## How the machine beat the game: methods and math

Everything below is documented with its ledger label. **EXHIBITION** =
the search system (this is what completed the game). **LEARNED** = policies
trained by RL and judged by the honest protocol (1-1 clear and 1-2 entrance evaluation). The split follows `CLAIMS.md` and the ALE evaluation literature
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
action selection, 25% sticky actions, 0-16 frame start jitter, single-life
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

## Performance

Measured on an M4 Max MacBook Pro against nes-py (LaiNES C++) on Contra. Your
numbers will vary with chip, macOS version, and background load.

- `fs=1` single-env, full render: **0.72-0.75×** nes-py. LaiNES still wins this
  workload; the per-pixel bandwidth gap is the last open lever.
- `fs=4` single-env: **1.23-1.25×** nes-py. Beats parity.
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
