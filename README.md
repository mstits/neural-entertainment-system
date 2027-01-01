# Neural Entertainment System

An NES emulator and game-playing research project for Apple Silicon.
The Rust core runs the console. Python controls search, training, evaluation
and the desktop app. Two questions drive the experiments. Can search find
a sequence of buttons that finishes a game? Can a policy look at a new
screen and choose the next button for itself?

[Get started](#quickstart) · [Run experiments](docs/README.md) ·
[Architecture](docs/ARCHITECTURE.md) · [Evidence](docs/receipts/README.md) · [Claims policy](CLAIMS.md) ·
[Changes](CHANGELOG.md) · [Contribute](CONTRIBUTING.md)

## Where it stands today

| Task | Recorded outcome | What was measured |
| --- | --- | --- |
| [Super Mario Bros. full game](docs/receipts/full_run/VERIFY.md) | All 32 levels in 31,202 inputs | **EXHIBITION**. Search produced a controller tape that replays from power-on without loading saves. |
| [Mario reinforcement learning](docs/research/mario_methods.md) | World 1-1 cleared in 65/100 episodes. World 1-2 cleared in 31/100. | **LEARNED**. Separate tile-policy evaluations. The first entrance is power-on equivalent. The second starts at 1-2. |
| [Zelda navigation](docs/receipts/zelda_live/README.md) | 61/72 two-exit finishes, 50/72 with a push | **EXHIBITION**. A small network imitated a scripted teacher and chose directions from live pixels. |
| [Zelda exploration](docs/receipts/zelda_adventure/README.md) | 639 inputs verified from one equipped save | **EXHIBITION**. The solver used restores during search. Continuous replay matched RAM, nametables and RGB. |
| [Bubble Bobble](docs/receipts/bubble_bobble_chain_census_2026-09-02.md) | Contiguous through round 98. In round 99, 99-0 is solved and 99-1 remains open. | **EXHIBITION**. Chained search progress. |
| [Emulator compatibility](#compatibility) | 790 of 796 library images showed motion | A boot test. The other six comprise five static screens and one truncated image. |

The only recorded end-to-end game completion here is the Mario search run.
Zelda remains an open, continuous adventure. The current navigation benchmark
starts with a sword, uses a D-pad and ends at a nearby overworld destination.
It does not exercise inventory management, dungeon completion or an ending.

## Quickstart

The verified development platform is macOS on Apple Silicon with Python
3.11, Rust via rustup and Xcode Command Line Tools. The installer creates
`.venv` and builds the local PyO3 extension. It can also run profile-guided
optimization when ROMs are available.

```sh
git clone https://github.com/mstits/neural-entertainment-system.git
cd neural-entertainment-system
bash scripts/install_macos.sh
source .venv/bin/activate
make setup-check
```

Supply your own game ROMs in `roms/`. The setup check lists expected files.
For a first check without commercial games, use the included
[CPU diagnostic](roms/.test_roms/PROVENANCE.md).

```sh
(cd nes_core && cargo test --features asm_cpu --test nestest_validation)
```

| To do this | Run from the repository root |
| --- | --- |
| Rebuild after Rust changes | `make build` |
| Open the training interface | `make gui` |
| Pick a show profile or replay | `make launcher` |
| Train and evaluate a Mario policy | `make setup-game GAME=mario`, then `make train GAME=mario` and `make eval GAME=mario` |
| Replay the full Mario tape | `.venv/bin/python scripts/verify_full_run.py --out runs/checks/mario.json` |
| Reproduce the Zelda comparison | [Run the four conditions](docs/README.md#zelda-navigation) |
| Inspect tests and benchmarks | `make help` and [validation guide](docs/README.md#validation) |

A bare `make show` uses `configs/smb_4_4_micro.yaml`, a saved World 1-2
diagnostic. Use the full tape verifier above to check the cold-boot run.

## Architecture

Choose the experiment by the evidence it should produce. All three paths
use the same emulator, with different access to game state.

```mermaid
flowchart TD
    Core["Rust NES core and PyO3"] --> Pool["Pool of parallel workers"]
    Core --> Env["Individual NES environments"]
    Pool --> Search["Go-Explore search"]
    Pool --> PPO["PPO training"]
    Env --> Imitation["Zelda pixel controller"]
    Search --> Tape["Replay a controller tape"]
    PPO --> Eval["Evaluate a checkpoint"]
    Imitation --> Route["Score two exits in order"]
```

- **Search** restores archived states to try new actions. The resulting
  input tape can be verified without reproducing the search.
- **Reinforcement learning** updates a shared policy from parallel rollouts.
  Profiles choose an image encoder or a game-specific representation such
  as Mario tiles decoded from RAM. The default trainer is vanilla PPO.
- **Zelda imitation** uses separate Python code. It trains on successful
  demonstrations, then feeds the network the consequences of its own
  actions. The referee observes the screen separately.

See the [component guide](docs/ARCHITECTURE.md) for data flow, mapper
support, CPU execution, training alternatives and validation.

## Zelda from pixels

The [offline pilot](docs/receipts/zelda_pixel_pilot/README.md) found that
repeating the previous demonstrated action matched 74.84% of inputs but
missed all 200 changes. The next experiment scored actual navigation.

```mermaid
flowchart TD
    Start["Equipped overworld save"] --> Offset["Move to a held-out start"]
    Offset --> Screen["Crop the HUD and resize the playfield"]
    Screen --> Net["CNN chooses a direction"]
    Net --> Play["Hold for four frames"]
    Play --> Screen
    Play --> Check["Separate visual referee"]
    Check --> North["Confirm northern screen"]
    North --> East["Confirm eastern screen"]
```

The training run used 32 successful demonstrations and 3,570 decisions.
Every network played from the same 24 starts for each of three training
seeds. The push test forced 20 frames of sideways movement. The controller
received no coordinates, RAM, goal signal or intermediate restores.

| Visual input | Finished | Finished after push |
| --- | ---: | ---: |
| RGB plus hand-selected color mask | 61/72 | 50/72 |
| RGB plus automatically inferred colors, exploratory follow-up | 53/72 | 45/72 |
| RGB plus background subtraction | 14/72 | 9/72 |
| RGB with recurrent memory | 3/72 | 4/72 |
| RGB | 2/72 | 2/72 |
| Four grayscale frames | 1/72 | 0/72 |
| One grayscale frame | 0/72 | 0/72 |

The automatic mask inferred three colors from training images. The
teacher still used a hand-selected cue. All 1,200 episodes, including
fixed and random controls, were checked by replay. The network weights
stay local. The [study](docs/receipts/zelda_live/README.md) includes the
controller inputs, seed breakdown, scoring rule and replication commands.

**Next test.** Freeze the controller and color extraction, then measure
performance on a new map. Longer-term work includes verifying a pickup
after a return trip, adding combat and menu actions, and validating an
ending from power-on. The local [Gemma timing probe](docs/receipts/zelda_pixel_pilot/README.md#hardware-probes)
was separate from the seven networks.

## The complete run

![Mario search replay at the end of World 8-4](docs/media/run_finale_princess.gif)

The [tape](docs/receipts/full_run/full_tape.npy) and [level boundaries](docs/receipts/full_run/receipts.json)
cover 124,808 emulated frames. The verifier checks the recorded transitions
and final operating mode on this core's fixed-cycle path. The
[independent Mesen comparison](docs/receipts/mesen/fork_54536_2026-09-08.md)
matched through World 4-3 and diverged in 4-4 due to frame timing drift.
The tape depends on its original timing. The [release](https://github.com/mstits/neural-entertainment-system/releases/tag/smb-complete-v1)
includes the video. The [methods record](docs/research/mario_methods.md)
preserves the campaign history, benchmark corrections and references.

## The claims ledger

[CLAIMS.md](CLAIMS.md) governs public results. Search, scripted routes
and imitation demonstrations belong to **EXHIBITION**. **LEARNED** requires
a qualifying reinforcement-learning evaluation. **FORGE** tracks the
validation of search mechanisms separately. A new mechanism can change
exploration without producing a clear.

The earlier three-seed 1-2 campaign missed its targets. The later 31/100
result used a preserved checkpoint at the 1-2 entrance. No power-on 1-2
evaluation is recorded.

The reported Mario 1-1 greedy result pooled 0.56 and 0.74 over 50 episodes
per seed. Evaluation used a single life, 25% sticky actions, 0 to 16 frames
of initial jitter and no mid-episode restores. The sampled check used only
30 episodes. The original policy checkpoints are unavailable in a fresh
clone. See [the evaluation record](docs/research/mario_methods.md)
for the 1-2 entrance protocol and the experiments that failed.

## Game readiness

The [Rust witness ledger](nes_core/src/rewards.rs) distinguishes a reward
implementation from evidence of a clear. The exact profile `reward_id`
selects a reward. Missing IDs use `generic`. Unknown IDs raise an error.

| Predicate status | Reward IDs |
| --- | --- |
| Witnessed event | `mario`, `excitebike`, `bubble_bobble`, `tetris` |
| Unwitnessed event | `zelda`, `castlevania`, `metroid`, `punch_out`, `kung_fu`, `ducktales`, `kid_icarus`, `double_dragon`, `ghosts` |
| Disarmed | `generic`, `mega_man`, `contra`, `gradius` |

A witnessed event may be a single round or a line goal. The Zelda
adventure profile selects `generic` and disables automatic clears.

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

- **38 mappers** implemented, covering **99.2%** of the 796-ROM library
  by framebuffer motion (790 of 796). The December recheck retained the
  other 764 entries from the [September census](docs/receipts/rom_census/full_census_2026-09-08.md).
- Discrete logic: NROM (0), UxROM (2), CNROM (3), AxROM (7), Colordreams (11,
  66), CPROM (13), BNROM / NINA-001 (34), NTDEC 2722 / SMB2j (40), Caltron
  6-in-1 (41), NINA-06 / HES (113), AGCI 50282 (144), Action 52 (228),
  Camerica Quattro (232),
  Maxi 15 (234), Camerica BF9093 (71), Nina-03 / NAMCOT-00301 (79).
- MMC family: MMC1 / SxROM (1), MMC3 / TxROM (4), MMC5 / ExROM (5), PxROM / MMC2
  (9), MMC4 / FxROM (10), TxSROM (118), TQROM (119), NWC 1990 (105), NES-ZZ
  multicart (37), NES-QJ multicart (47).
- Konami VRC: VRC2a (22), VRC2b (23), VRC4 (21, 25), VRC6 (24, 26), VRC7 (85).
- Namco + Sunsoft + Tengen: N163 (19), Sunsoft-4 (68), FME-7 (69), Tengen
  RAMBO-1 (64).
- Unsupported mappers and malformed headers raise a clean `RuntimeError` at load
  time. Check programmatically with `nes_core.supported_mappers()`.

## Testing and validation

**Open verification issues.** The local provenance check fails on missing
demonstration and quarantine files and older FORGE entries. See the
[validation record](docs/integration.md#documentation-verification)
before relying on a training claim. Replay checks are separate.

The [integration record](docs/integration.md) identifies all six merged
branch snapshots and the revisions behind historical test counts.
The [validation guide](docs/README.md#validation) separates CPU checks,
emulator parity, replay verification and policy evaluation. Performance
depends on the workload. See the [M4 Max probes](docs/receipts/zelda_pixel_pilot/README.md#hardware-probes)
for the difference between raw emulator throughput and training.

## Screenshots

[Main window](docs/images/main_window.png) · [Parallel workers](docs/images/emulator_grid_16_instances.png) · [Metrics](docs/images/metrics_window.png)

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

This project builds on the work of several open-source NES emulators. See
the individual licenses and provenance notes below.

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
  not yet run end-to-end as a gate. nestest and the
  Mesen-oracle lockstep are the current CPU gates.
- **kevtris's nestest** + the **Nintendulator golden trace**: drive the
  byte-exact CPU validation harness (8,991 instructions, every official +
  undocumented opcode). These are the only third-party ROM artifacts
  distributed with the project, and they are tracked so the gate runs on a
  fresh clone. Neither carries an explicit licence; the redistribution basis
  is stated in full at `roms/.test_roms/PROVENANCE.md`.
