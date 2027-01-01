# Architecture

[Project status](../README.md) · [Runbook](README.md) · [Search](#search-and-replay) · [Zelda](#zelda-pixel-control) · [Training](#training-side) · [Validation](#validation-harnesses)

## Overview

The same emulator supports three different feedback loops. A search worker
can restore an archived snapshot. A PPO worker collects experience for a
shared policy. A Zelda navigation trial runs one continuous trajectory
after setup. Each loop has its own evaluation contract.

```mermaid
flowchart TD
    Python["Python entry points"] --> Batch["Search and RL"]
    Python --> Single["Pixel study and tape replay"]
    Batch --> Pool["nes_core.Pool"]
    Single --> Env["nes_core.NESEnvironment"]
    Pool --> Core["Rust console instances"]
    Env --> Core
    Core --> Video["PPU frames"]
    Core --> Sound["APU and expansion audio"]
    Core --> Saves["Versioned snapshots"]
```

## Language boundary

Rust executes the console, manages the Rayon pool, provides optional
frame preprocessing and implements reward functions. Python selects
actions, manages search and training, invokes reward computation, records
evidence and drives PyQt6. The compiled interface is in
[python.rs](../nes_core/src/python.rs) and [pool.rs](../nes_core/src/pool.rs).

| Caller | Interface | Data available |
| --- | --- | --- |
| Search | Pool, save and load operations | Controller masks, emulator observations, profile-specific features and archived states |
| PPO | [RustPool adapter](../src/emulation/rust_pool_adapter.py) | Step results, image or tile stack, reward and termination signals |
| Zelda live | Individual environments run from a thread pool | The model receives playfield pixels. The referee observes frames separately. |
| Replay | Individual environment or verifier-specific harness | Recorded inputs, declared initial conditions, event checks or endpoint hashes |

## Search and replay

[Go-Explore](../scripts/go_explore_solve.py) maintains controller histories
and an archive of discretized cells. It can branch from a previous state.
A single winning tape contains one path through that search.

```mermaid
flowchart TD
    Root["Declared start"] --> Archive["Cells and input histories"]
    Archive --> Choose["Choose a cell or room boundary"]
    Choose --> Restore["Restore on a worker"]
    Restore --> Burst["Explore a controller burst"]
    Burst --> Observe["Measure progress and transitions"]
    Observe -->|new or improved cell| Archive
    Observe -->|candidate route| Replay["Replay from the declared start"]
    Replay --> Proof["Check the recorded events"]
```

The ordinary deep selector favors forward progress. With `--room-exits`,
deep draws target least-attempted room sides with no confirmed outgoing
edge in that direction. Fingerprints, two room ordinal bytes and positive
room and deep biases are required. A side can be a wall. Attempts are
process-local. The [Zelda profile](../configs/zelda_adventure.yaml)
allows return trips and has no validated ending predicate. Fingerprints
across branches are coverage observations, not a count of rooms on a
single route. See [archive and telemetry options](solver_storage_and_diagnostics.md).

## Zelda pixel control

The [navigation experiment](../scripts/zelda_live_ablation.py) trains
independently of PPO and Go-Explore. A visual teacher steers from 36
offsets. Successful demonstrations supply direction labels. The CNN
takes 64 by 44 playfield inputs, with three convolutions, a 96-unit
hidden layer and four action logits. One variant adds a 96-unit GRU.

```mermaid
flowchart TD
    Starts["Training starts"] --> Teacher["Scripted pixel teacher"]
    Teacher --> Data["Successful frame and direction pairs"]
    Data --> Train["Supervised fitting on MPS"]
    Train --> Model["Frozen policy on CPU"]
    Held["Held-out starts"] --> Frame["Live playfield"]
    Frame --> Model
    Model --> Action["Greedy D-pad selection"]
    Action --> Override{"Push active?"}
    Override -->|yes| Forced["Force left or right"]
    Forced --> Step["Advance four frames"]
    Override -->|no| Step
    Step --> Frame
    Step --> Judge["Read-only milestone referee"]
    Step --> Log["Record applied controller masks"]
```

A trial begins from the same equipped overworld save with a different
setup sequence. The policy sees neither the offsets nor the referee.
The push replaces decisions 9 through 13. The visual referee confirms
the northern screen and then the eastern screen on three successive
observations each. The [replay checker](../scripts/verify_zelda_live.py)
recomputes milestone indices from actual inputs and compares RGB error.
A replay proves the trajectory, while the [study protocol](receipts/zelda_live/README.md)
documents how the inputs were generated.

The selected mask looks for a red-channel value of 184. The follow-up
keeps colors present in every training start but absent from all fixed
pixels. Both add a channel to RGB. Background subtraction uses an average
of demonstration starts. The other variants use RGB, one grayscale image
or four grayscale images. None of the network inputs contain RAM.

## Emulator core — module layout

`nes_core/src/` is a single crate with the following module responsibilities.

### CPU
- `cpu.rs` — pure-Rust 6502 interpreter. Per-cycle dispatch via
  `Instruction.cycles: &[CycleFn]`. Validated byte-exact (registers + CYC) by
  nestest and the Mesen-oracle lockstep; the full public blargg CPU suite is
  not yet run end-to-end as a gate (see [validation](#validation-harnesses)). Runs on
  every target; the authoritative reference for the ASM path.
- `cpu_asm.rs` + `cpu_asm.s` — AArch64 assembly core gated on
  `#[cfg(all(target_arch = "aarch64", feature = "asm_cpu"))]`. 151 official
  opcodes + ~30 stable illegals (LAX, SAX, DCP, ISC, SLO, RLA, SRE, RRA +
  NOP variants). Unknown opcodes fall back cleanly to the Rust core.

### PPU
- `ppu.rs` — PPU state machine and per-pixel renderer. Supports a
  `skip_render` fast path used on non-display frames (e.g. 15 of 16 when
  `frame_skip=16`).
- `ppu_neon.rs` implements batched rendering. The PPU supports `Off` (default),
  `Verify` and `Replace` modes. See [the implementation](../nes_core/src/ppu.rs)
  for invalidation and fallback conditions.

- `metal_render.rs` — Metal compute shim behind the `metal` feature.
  Measured 10x slower than CPU for per-frame palette expansion because of
  kernel-launch overhead; kept as a stub for future batched use.
- `oam_dma.rs` — OAM DMA state machine.

### APU and audio
- `apu.rs` — 5 channels (2 pulse, triangle, noise, DMC). NTSC ~43653 Hz
  native rate. Exposes `generate_sample_channels -> [f32; 5]` so the audio
  layer can pan channels independently.
- `audio.rs` — cpal Core Audio stream, 5-channel stereo pan matrix,
  per-channel linear resampler (43653 → 44100 Hz), worker-to-callback
  ring buffers. Solo/mute/master volume state owned here.

### Memory, bus, input
- `memory.rs` — 2 KB CPU RAM, open-bus logic, PPU register mirroring.
- `system_bus.rs` — the CPU's view of the world. Routes reads and writes
  to RAM, mappers, PPU registers, APU registers, and the controller port.
- `input.rs` — controller state (8-bit shift register per port).

### Cartridges and mappers
- `cartridge.rs` — iNES 1.0 + NES 2.0 parser, lenient on reserved bytes,
  MD5 hash of the payload for profile dirty-detect. NES 2.0 byte 10 is
  parsed as two nibbles (low = volatile PRG-RAM shift, high = battery
  PRG-RAM shift); the parser sums both regions. Reading only the low
  nibble used to silently drop battery-only carts' SRAM (Zelda
  `flags10=0x70`), which crashed the game on boot via open-bus reads.
- `mapper.rs` — `MapperEnum` dispatch via `enum_dispatch`. Trait
  includes a `set_cpu_cycle(u64)` hook (default no-op) called from
  `Nes::tick` once per CPU cycle. Mappers that need cycle-precise
  quirks (currently MMC1's RMW consecutive-write filter) read it.
- `mapper/` contains per-mapper state and bank
  switching. MMC5 audio split into `mmc5_audio.rs`. VRC2/VRC4 share
  `vrc24.rs`; VRC6 + VRC6 audio split into `vrc6.rs` + `vrc6_audio.rs`.
  MMC1 (`mapper1.rs`) implements the consecutive-write filter:
  `INC $FFFF` and other RMW opcodes do dummy-write + real-write on
  back-to-back CPU cycles; real MMC1 hardware ignores the second
  write, and the core follows that rule. Expansion audio modules include
  MMC5, VRC6, Namco 163, Sunsoft 5B and VRC7. See [audio](#audio).

### Pool, FFI, preprocess
- `pool.rs` dispatches worker steps in parallel. Optional panic isolation
  marks the affected worker dead and drains thread-local assembly state.
- `python.rs` exposes the individual emulator and registers the bindings.
- `preprocess.rs` provides an 84 by 84 grayscale path. The pool can
  return bytes, packed half precision or a sentinel for skipped processing.

- `sink.rs` + `sink/` — frame + audio sink abstractions so the GUI can hand
  in a callback and receive frames without copying through Python.

### The rest of the crate (not covered above)
- `nes.rs` -- the top-level machine: owns CPU, PPU, APU, bus, mapper and
  DMA, runs the cycle-locked `advance_one_frame` loop, and assembles the
  state that `serialize/` envelopes.
- `serialize/mod.rs` -- the versioned savestate envelope (`SAVE` magic +
  u32 version around bincode payloads; see *Memory and safety* below).
- `smb_tile_extract.rs` -- native Rust port of the SMB tile-feature
  extractor (companion to `src/emulation/tile_observations/smb.py`),
  exposed via PyO3 as `extract_smb_tiles` / `extract_smb_tiles_v2`; moved
  out of the per-step Python hot path.
- `game_genie.rs` -- Game Genie cheat-code parsing (`address:data:compare`)
  applied at the bus read layer.

### Training-side helpers (still in Rust)
- [rewards.rs](../nes_core/src/rewards.rs) defines the reward registry
  and `WIN_WITNESS_LEDGER`. The registry includes 16 game IDs plus
  `generic`. The witness status is a separate property.

- `narrator.rs` — RAM-delta event detection (first dungeon entry,
  triforce pickup, depth record, etc.).
- `depth_tracker.rs` — per-genome deepest-RAM-key record for
  curriculum auto-promotion.

## Data flow for a pool step

```mermaid
sequenceDiagram
    participant T as Trainer
    participant A as Adapter
    participant P as Rust pool
    participant W as Workers
    T->>A: Controller masks
    A->>P: step_all
    P->>W: Release GIL and dispatch
    W-->>P: Render and collect state
    P-->>A: One tuple per worker
    A-->>T: StepResult objects
    T->>T: Compute rewards and append rollout
```

The native pool accepts a one-dimensional uint8 array or a sequence of
integer masks. The [result builder](../nes_core/src/pool.rs) returns
`(rgb, preprocessed, ram, done)` per worker. With RGB disabled the frame
is a 1 by 1 placeholder. Skipped preprocessing produces an empty array.
The half-precision path packs pairs of bytes. The adapter handles these
formats. Reward computation is a separate operation. The individual
environment instead returns `(frame, done)` from `step(mask)`.

## Hot path — `Nes::step`

```mermaid
flowchart TD
    Input["Controller input"] --> CPU["CPU tick"]
    CPU --> Bus["Memory bus"]
    Bus --> RAM["RAM and device registers"]
    Bus --> Mapper["Cartridge and mapper"]
    CPU --> PPU["PPU ticks"]
    PPU --> Video["Frame buffer"]
    CPU --> APU["APU tick"]
    Mapper --> Expansion["Expansion samples"]
    Expansion --> Mix["Audio output"]
    APU --> Mix
```

The full Mario tape depends on fixed-length frames of 29,781 CPU cycles.
The optional hardware frame anchor instead alternates frame lengths to
track the PPU boundary. Preserve `frame_mode` across search, replay and
verification. See [the measured drift](receipts/mesen/fork_54536_2026-09-08.md).

The `set_cpu_cycle` hook runs once per CPU cycle and is used by
mappers that need to detect back-to-back register writes (currently
only MMC1, for the RMW dummy-write filter).

## Mapper tree

```mermaid
graph TD
    Root[38 supported mapper IDs] --> Basic[Discrete logic]
    Root --> Families[Controller families]
    Basic --> D1[Standard boards<br/>0 / 2 / 3 / 7 / 11 / 13 / 34 / 66 / 71 / 79]
    Basic --> D2[Special boards<br/>40 / 41 / 113 / 144 / 228 / 232 / 234]
    Families --> MMC[MMC and variants<br/>1 / 4 / 5 / 9 / 10 / 37 / 47 / 105 / 118 / 119]
    Families --> VRC[Konami VRC<br/>21 / 22 / 23 / 24 / 25 / 26 / 85]
    Families --> Other[Namco Sunsoft Tengen<br/>19 / 64 / 68 / 69]
```

The groups organize IDs for lookup. A shared family can have different
board behavior. For instance, AxROM bus conflicts depend on the
[submapper](receipts/rom_census/axrom_recheck_2026-12-23.md).

Current compatibility receipts in `docs/receipts/rom_census/`. Programmatic access:
`nes_core.supported_mappers()` from Python.

## Build pipeline

The project builds an abi3 Python extension with maturin. Run `make build`
from the repository root after editing Rust. Use `make build-pgo` to
collect and apply a profile or `make build-pgo-apply` to reuse one.
See [the install guide](../README.md#quickstart).

Feature flags:
- `python` — PyO3 module + cpal audio. Set by maturin.
- `asm_cpu` — AArch64 ASM 6502 core. Only effective on aarch64.
- `simd` — NEON/SSE palette and audio paths.
- `metal` — Metal compute PPU shim (off by default).
- `pgo` — build marker for the PGO wrapper script.
- `ppu_neon_stats` — per-frame counters for the batched PPU renderer.

Release profile settings in `nes_core/Cargo.toml`:
- `opt-level = 3`
- `lto = "fat"`
- `codegen-units = 1`
- `panic = "unwind"` — load-bearing. Under `panic = "abort"`, any
  `panic!()` in a worker takes down the Python process via `SIGABRT`.
  Unwind lets `catch_unwind` in `pool.rs` isolate the bad worker.
- `strip = "none"`, `overflow-checks = false`.

Benchmark the same workload before and after changing compiler settings.
The [PGO measurements](proposals/pgo_results.md) describe an earlier build.

## Memory and safety

See the [unsafe inventory](../nes_core/SECURITY.md) and run
`make unsafe-inventory-check` after changing native code. The worker pool
releases the GIL during native stepping. Panic isolation is configurable.
Release builds retain unwinding so failures can be caught.

Snapshots carry an outer `NCST` prefix and version byte 1. Inside, the
[serializer](../nes_core/src/serialize/mod.rs) writes envelope version 6 by default,
including audio filter state and mapper extensions. With the odometer off,
the legacy writer can still produce an untagged body. The reader supports earlier layouts. A
legacy controller tape can also have a `.state.bin` filename. Loader
behavior varies by entry point. Do not infer the format or a constant
byte length from the filename. Preserve the ROM digest, frame cadence,
initial state and controller stream when comparing replays.

## Training side

The GUI chooses the top-level trainer in [main.py](../src/gui/main.py).
The regular [Trainer](../src/training/trainer.py) then reads
`reinforce.trainer_mode` and `reinforce.encoder`. The GUI's fallback
string `ga_ppo` at the top level routes to Trainer. It does not enable
the inner legacy mode.

```mermaid
flowchart TD
    GUI["GUI profile or override"] --> Top{"training_mode"}
    Top -->|dreamer| Dreamer["Experimental DreamerTrainer"]
    Top -->|otherwise| Trainer["Trainer"]
    CLI["train_game.py"] --> Trainer
    Trainer --> Mode{"reinforce.trainer_mode"}
    Mode -->|vanilla_ppo or omitted| PPO["Shared policy"]
    Mode -->|ga_ppo or pure_ppo| Legacy["Legacy population loop"]
    Trainer --> Encoder{"reinforce.encoder"}
    Encoder -->|nature_dqn or impala| Image["Pixel CNN"]
    Encoder -->|smb_tiles| Tile["Mario tile MLP"]
```

The [Mario default](../configs/mario_vanilla_ppo.yaml) is the training
launcher recipe. See [Dreamer](world_model_rl.md) for its separate
world-model loop. The population loop below is a legacy option.

### Knowledge inheritance — one PPO+GA generation

```mermaid
flowchart TD
    Evaluate["Score the population"] --> Snapshot["Save pre-update elite"]
    Evaluate --> Update["Update selected policies"]
    Update --> Carry["Retain elites"]
    Snapshot --> Carry
    Carry --> Breed["Select parents and mutate offspring"]
    Breed --> Evaluate
```

The two key channels by which knowledge flows generation-to-generation:
1. **GA elitism** — top-K genomes carry forward unchanged (post-PPO version).
2. **PPO gradient** — best.state_dict gets a gradient step using the best
   episode trajectory; new weights propagate to other elite slots iff
   `preserve_elite_diversity=False`.

The pre-PPO snapshot is the safety net: if PPO regresses `best`, the
snapshot's fitness on next-gen re-evaluation should rank it back into
the elite cut, restoring the pre-update policy. If PPO improved `best`,
the snapshot drops out naturally on the next sort.

### Policy networks
- **`src/models/policy_network.py`** — Nature-DQN CNN
  (Conv(32,8×8,/4) → Conv(64,4×4,/2) → Conv(64,3×3,/1) → FC(512) → actor + critic).
  ~1.7M params at 8 actions. Used by every profile that doesn't opt into a
  smaller encoder. Optional `encoder=impala` swaps the conv stack for a
  3-stage IMPALA ResNet (about 2.1M parameters at eight actions).
  Orthogonal init with PPO-standard gains, optional `LayerNorm` on the trunk.
- **`src/models/tile_policy.py`** — small actor-critic MLP
  (Linear(175,64) → LayerNorm → SiLU → Linear(64,32) → LayerNorm → SiLU →
  actor + critic). Pre-activation norm bounds the linear output before
  the nonlinearity to prevent variance blowup in a 14k-param net.
  ~14k params. Used in tile mode (currently SMB only). Same `forward_ac()`
  surface as `PolicyNetwork` so the trainer dispatches transparently.
  Init gains span 100×: trunk = √2 (orthogonal, ReLU/SiLU-tuned), actor
  head = 0.01 (near-uniform initial policy), critic head = 1.0. This
  gain heterogeneity is the reason `adaptive_mutation_scale` (see GA
  section) matters: a fixed mutation noise hits the actor 60×+ harder
  than the trunk relative to weight magnitude.
- **`src/models/world_model.py`** — DreamerV3 stack: encoder, RSSM
  (deterministic GRU + categorical 32×32 stochastic latent), decoder, reward
  head, continue head. ~9M params total. KL with per-sample free-nats
  regularization.
- **`src/models/dreamer_ac.py`** — Dreamer actor (straight-through categorical
  sampler) + critic with Polyak EMA target net. Operates on world-model
  latents, not raw obs.
- **`src/models/rnd.py`** — Random Network Distillation predictor + frozen
  target. Optional intrinsic-motivation bonus for sparse-reward games.

### Tile observations (`src/emulation/tile_observations/`)
RAM-decoded semantic observations as an alternative to raw pixels. Generic
`TileObservation` Protocol; per-game implementations decode that game's RAM
layout into a fixed-size feature vector. Currently:
- **`smb.py`** — SMB-specific 13×13 tile grid centered on Mario plus 6
  scalars (velocity, on-ground flag, powerup, lives, sub-tile X). Reads
  `$0500-$069F` (level metatiles) and the 5 enemy slots. 175 features total.

A new extractor needs a registered encoder path, shape checks and measured
feature provenance. Confirm the training and evaluation pipelines agree
on frame stacking and reset behavior.

### PPO and advantage estimation

The shared PPO path uses a policy and value head. The
[loss helpers](../src/training/ppo.py) and [updater](../src/training/ppo_updater.py)
operate on rollout data. Compute advantages within each episode, respecting
termination masks. The legacy population path applies policy updates to
selected genomes. Its fitness and ancestry statistics are separate from
the shared policy's evaluation.

### Dreamer trainer

The GUI can dispatch to [DreamerTrainer](../src/training/dreamer.py).
It collects real transitions, fits a recurrent world model and optimizes
an actor and critic on imagined rollouts. See the [configuration and
update loop](world_model_rl.md).

### Genetic algorithm (`src/training/genetic_algorithm.py`)
Tournament selection, uniform crossover, Gaussian mutation on PyTorch
`state_dict`s. Runs once per generation boundary. Genome names
(`genome_names.py`) persist across mutation and crossover so stream
viewers can follow specific lineages. Stale-best restart fires when the
all-time best hasn't improved in `stale_gens_before_restart` gens (set to
0 to disable, useful when the elite needs uninterrupted PPO time).

**Adaptive mutation scaling** (`adaptive_mutation_scale: true` in
`ga_params`) scales noise by each tensor's running std so a layer
initialised with gain 0.01 (actor logits) and one with gain √2 (trunk)
both receive mutation pressure proportional to their natural weight
magnitude. With fixed-noise mutation, a single `mutation_std` either
scrambles the small-gain head or under-perturbs the trunk; the policy
network's PPO-paper init gains span ~100×, making one knob unable to
fit both. Adaptive mode interprets `mutation_std` as a *fraction of
each tensor's own std*, layer-uniform.

**Crossover with cloned parents.** When `preserve_elite_diversity=False`
(trainer-side) clones `best.state_dict` into multiple population slots,
tournament selection can pick the same elite twice. Per-element coin
flips on identical tensors yield no variation, collapsing crossover to
"child = parent_a unchanged" and leaving mutation as the only diversity
source. `_tournament_select(exclude=parent_a)` deduplicates the second
pick to prevent this.

```mermaid
flowchart TD
    Scores["Fitness ranking"] --> Elite["Carry elites"]
    Scores --> Selection["Tournament selection"]
    Selection --> Crossover["Combine parent tensors"]
    Crossover --> Mutation["Fixed or adaptive noise"]
    Elite --> Population["New population"]
    Mutation --> Population
```

### Curriculum (`src/training/curriculum.py`)
The general curriculum manager uses profile stages and success history.
A training stage can change the start distribution. Zelda navigation
uses a single overworld save with offsets and ordered milestones. It
does not automatically advance from one dungeon to the next.

### Behavior cloning (`src/training/behavior_cloning.py`)

The shared cloning pipeline replays controller traces and maps button
masks to profile actions. Check input provenance before using any
demonstration in a learning experiment. The Zelda study has a separate
teacher and dataset builder in `scripts/zelda_live_ablation.py`.

State-action alignment in `build_dataset` matches the runtime decision-
point convention: each emitted pair is `(state_BEFORE_chunk,
action_DURING_chunk)`. The state recorded is the network's input AT
the decision boundary (start of the next frame_skip window), paired
with the action the demo's player chose for that window. This requires
`FrameStacker.get()` / `TileFeatureStacker.get()` to sample the
chunk-start state without mutating the ring buffer.

### Vanilla PPO mode — single policy, N rollout envs
The default trainer shares one policy across rollout environments. The
profile controls worker count, iteration length and update settings.
Initial observations can come from a profile save, a curriculum state
or a reset. Evaluation records the actual starting conditions.

```mermaid
flowchart TD
    Start["Initialize observation stacks"] --> Act["Policy and value forward pass"]
    Act --> Step["Step pool and score transitions"]
    Step --> Buffer["Collect observations, rewards and log probabilities"]
    Buffer -->|more rollout steps| Act
    Buffer -->|rollout complete| GAE["Bootstrap and compute advantages"]
    GAE --> Update["Clipped PPO minibatch updates"]
    Update --> Save["Log metrics and checkpoint"]
    Save --> Start
```

Checkpoints allow training to resume. A retained winner and a latest
training checkpoint can refer to different iterations. Report which one
was evaluated. The SMB curriculum below is optional.

#### Save-state curriculum — whole-pool level progression

```mermaid
flowchart TD
    Start["Current Mario entrance"] --> Rollout["Collect rollout"]
    Rollout --> Gate{"First eligible area transition?"}
    Gate -->|no| Rollout
    Gate -->|yes| Capture["Capture worker snapshot"]
    Capture --> Save["Save stage and anchor metadata"]
    Save --> Next["Use the new entrance for subsequent rollouts"]
```

Why each gate matters:
- `byte > cur_anchor + 1` (not just `> cur_anchor`): SMB's `$0760` is
  internal area index; the value transiently bumps to a CUTSCENE byte
  (typically anchor+1) when Mario touches the flag, BEFORE the new
  level's gameplay-area byte takes hold. Capturing at the cutscene
  byte saved a mid-cutscene state where Mario's controls are inert,
  loading 30 envs from it ends in game-over rather than level entry.
- `smb_pending_capture is None` (first-detection-only): without this,
  the variable overwrites every step Mario is past the anchor, and
  the iter-end value is Mario at the LAST mid-level position (e.g.,
  about to die) instead of FIRST level-entry spawn (x=0).
- Anchor stored in sidecar JSON (`stage_NN.meta.json`): on restart,
  in-memory anchors must be reconstructed exactly or the capture
  gate degrades (sentinel `-1` made `byte > -1 + 1 = byte > 0` true
  for any non-cold-boot byte, including the cutscene transition,
  which is how stage 1→2 incorrectly promoted to anchor=1 in early
  testing).

The corresponding Rust dep: `pool.load_worker_state` MUST reset
`w.frame_cycle_target = None` after `apply_state`, else the cached
cycle target from before load is below the loaded state's `nes.cycles`
and `advance_one_frame`'s while loops skip: NES never ticks, PPU
never re-renders the loaded state, screen freezes. Fixed in
`nes_core/src/pool.rs` 2026-05-14.

### Legacy population training with a behavior cloning anchor
The trainer maintains an in-memory `_bc_replay_buffer` of successful
trajectories captured during evaluation. When a clear lands, the
trajectory (obs, actions, rewards, fitness, `genome_id`) goes into the
buffer (FIFO, capped at `bc_replay_max_buffer`). BC replay then trains
a fresh network on the buffer's most recent `bc_replay_train_window`
entries (default 3; canonical SMB uses 1 for single-trajectory
coherence) and injects the trained network into the weakest population
slot at the captured fitness, high enough that GA elitism picks it
up as the next elite, or in pure-PPO mode that `evolve()` broadcasts
it to every slot.

Trigger logic fires BC replay on either condition:
1. **Immediate** — `_last_bc_buffer_size` is tracked across generations;
   if the buffer grew this gen (new clear captured), BC fires at the
   end of the same generation rather than waiting for the modulo
   schedule. Closes the "PPO drifts away from the clear before the
   anchor lands" window.
2. **Modulo** — every `bc_replay_every_gens` generations (default 20)
   the latest buffered trajectory is re-anchored, refreshing the
   inject against any policy drift since the last fire.

After injection, the persistent Adam optimizer is cleared
(`self._ppo_optimizer = None`). The next PPO update rebuilds Adam from
zero moments, so the optimizer's stale `m`/`v` state from the pre-BC
policy's gradients can't pull the freshly-injected BC weights back
toward the failing policy. This matters most in pure-PPO mode where
`evolve()` broadcasts the BC-injected slot to every slot. Without
the optimizer reset, the very next PPO update on the new universal
elite would apply pre-BC momentum to post-BC parameters.

### Reward functions (`src/utils/reward_functions/__init__.py`)
The [factory](../src/utils/reward_functions/__init__.py) selects by
`reward_id`. Shaping guides optimization. A success predicate can affect
promotion and checkpoint selection. Check the witness ledger before
publishing a result. A gameplay event and a full-game ending are different
targets.

```mermaid
flowchart TD
    ID["Declared reward_id"] --> Lookup{"Registry lookup"}
    Lookup -->|missing or generic| Generic["Generic shaping, no win"]
    Lookup -->|unknown| Error["Configuration error"]
    Lookup -->|registered game| Reward["Game reward"]
    Reward --> Shape["Shaping signals"]
    Reward --> Predicate["Episode success predicate"]
    Predicate --> Audit["Check witness status and evidence"]
    Shape --> Train["Trainer"]
    Generic --> Train
```

Mario reward signals depend on the profile.

| Signal | Mechanism | Default | Purpose |
|---|---|---|---|
| `forward` | Δmax_x_visited × forward_weight | always on | Backtrack-free progress reward |
| `checkpoint` | Per-x-position lookup; once per episode each | per-profile | Dense gradient at known obstacles |
| `air` | Per-step bonus when airborne AND vel_x>0 | per-profile | Direct gradient on jump-while-running |
| `jump_clear` | Fires once per airborne→ground transition with ≥`min_dx` X-units forward in air | per-profile | Positive reward for productive jumps (pits, Goombas) |
| `survival` | Fires +bonus every `block_steps` compute() calls | per-profile | Steady drip for "stay alive long enough to attempt the maneuver" |
| `score` | Δgame_score × score_weight | always on | Tied to in-game score progression |
| `completion` | One-shot on flag-touch | always on | Sparse but huge reward for level clear |
| `death` | One-shot on player-state DYING/DEAD | always on | Optional negative — set to 0 for carrot-only |
| `pit_fall_extra` | Adds to `death` when Mario was airborne with Y>200 | per-profile | Death-cause differentiation |
| `time_penalty` | Constant per-step | per-profile | Implicit timeout pressure |

Mario's `LEVEL_1_1` checkpoints are calibrated to bridge known plateau
zones, e.g. the 1640→2100 dead zone (added 1800/+175, 1980/+300) and
the staircase→flag zone (boosted 2900 from 1000→2000, added 3000/+1500).
Each addition was driven by a specific observed plateau in training.

Enable per-profile via `reward_weights.checkpoint_scale: 1.0`; set to 0
to disable dense checkpoints.

### Training dashboard

The [dashboard](../src/gui/training_dashboard.py) displays training
metrics. The active trainer determines which values exist. A Dreamer loss
or reconstruction is not expected during a PPO run. CLI experiments under
`runs/zelda_live/` have their own JSON records.

## Audio

The APU produces pulse, triangle, noise and DMC channel samples. Mapper
extensions include MMC5, VRC6, N163, Sunsoft 5B and VRC7. The
[audio mixer](../nes_core/src/audio.rs) drains per-instance buffers,
resamples and mixes stereo output via cpal. See [the audio guide](../audio/README.md)
for the GUI controls and implementation references.

## GUI

[main.py](../src/gui/main.py) builds the desktop app. The
[main window](../src/gui/main_window.py) selects the game, profile,
trainer and start state. The trainer owns its worker pool. The grid and
dashboard consume display frames and metrics. The interactive
[play window](../src/gui/play_window.py) uses an individual environment
and can record snapshots. The [replay window](../src/gui/replay_window.py)
loads policy checkpoints.

The [live show](../scripts/live_solve_show.py) and
[show launcher](../scripts/show_launcher.py) are separate from the
training GUI. Use the replay verifier appropriate to the evidence being
checked. Opening a viewer does not validate a policy.

## Validation harnesses

Each gate answers a different question. Run the relevant commands in
[the validation guide](README.md#validation).

```mermaid
flowchart TD
    Change["What changed?"] --> CPU["CPU or mapper"]
    Change --> Search["Search or imitation"]
    Change --> Policy["RL training"]
    CPU --> Trace["Instruction trace and parity"]
    CPU --> Census["Library motion check"]
    Search --> Inputs["Controller replay and milestone checks"]
    Policy --> Protocol["Provenance and evaluation protocol"]
```

The CPU gate compares 8,991 instructions. Mesen and nes-py checks cover
specific games and inputs. The [motion census](receipts/rom_census/axrom_recheck_2026-12-23.md)
checks boot behavior. A passing boot cannot establish correctness of
a later dungeon, a win detector or a learning claim.

## Cross-references

- [Core build and API](../nes_core/README.md) and [known issues](../nes_core/KNOWN_ISSUES.md)
- [Search diagnostics](solver_storage_and_diagnostics.md) and [show rotation](solver_storage_and_diagnostics.md#show-rotation)
- [Review process](REVIEW_PROCESS_2026-12-18.md) and [integration history](integration.md)
- [Claims policy](../CLAIMS.md) and [historical Mario methods](research/mario_methods.md)
