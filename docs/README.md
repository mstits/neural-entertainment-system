# Operator and research guide

[Overview](../README.md) · [Components and diagrams](ARCHITECTURE.md) ·
[Claims](../CLAIMS.md) · [Release notes](../CHANGELOG.md)

Run commands from the root of the checkout after [installation](../README.md#quickstart).
A controller tape supplies buttons. A save supplies an initial machine
state. A checkpoint supplies weights for a policy that picks new buttons.
These inputs serve different purposes.

## Choose a workflow

| Question | Starting point | Evidence |
| --- | --- | --- |
| Can the emulator execute the CPU trace? | [Core guide](../nes_core/README.md) | Registers and cycle counts |
| Can I reproduce a full game? | [Mario replay](#mario-replay) | Cold boot, level transitions and ending |
| Can I explore alternative routes? | [Solver guide](solver_storage_and_diagnostics.md) | Archive, telemetry and controller history |
| How well does a policy imitate decisions? | [Offline Zelda pilot](receipts/zelda_pixel_pilot/README.md) | Accuracy on a separate trajectory |
| Can a network navigate after a mistake? | [Zelda navigation](#zelda-navigation) | Completion under standard and disturbed play |
| How do I train a shared policy? | [Training](#training-and-evaluation) | Checkpoints, metrics and evaluations |
| Where are the integration and test records? | [Integration history](integration.md) | Revisions, branch mapping and scope of checks |

## Mario replay

Place the matching game at `roms/Super Mario Bros. (World).nes`. No
training checkpoint or starting save is needed. Run the verifier with an
explicit output location to keep fresh evidence separate from the original.

```sh
.venv/bin/python scripts/verify_full_run.py --out runs/checks/mario.json
```

Inspect the command's exit status, level checks, final `opermode` (2)
and `state_loads` (0). Compare the tape hash with
[receipts.json](receipts/full_run/receipts.json). The digest covers
[raw action bytes](receipts/full_run/VERIFY.md), excluding the NumPy header.
A different ROM revision or emulator timing mode can change a replay.
The full run uses `fixed_29781`. The [Mesen comparison](receipts/mesen/fork_54536_2026-09-08.md)
found divergence in World 4-4, where the timing drift changes when a
button is read. Keep the original frame mode for this tape.
The [technical report](research/mario_methods.md) explains how the solver
assembled the run and why it differs from policy evaluation.

## Zelda navigation

The same two local files are required for the search replay, offline
pilot and navigation study. They are absent from a fresh checkout.

| Input | Repository-relative path |
| --- | --- |
| Game | `roms/Legend of Zelda, The (USA) (Rev A).nes` |
| Sword-equipped overworld snapshot | `roms/zelda_start.state.bin` |

The [profile](../configs/zelda_adventure.yaml) supplies paths. The
[route receipt](receipts/zelda_adventure/route.json) pins SHA-256 digests
for both inputs and the tape. Capturing a new snapshot or renaming a
different revision will not reproduce the recorded start. If the exact
save is unavailable, the tables and input logs can still be inspected.

### Verify existing evidence

```sh
.venv/bin/python scripts/verify_adventure.py
for d in docs/receipts/zelda_live docs/receipts/zelda_live/auto; do
  .venv/bin/python -m scripts.verify_zelda_live "$d/results.json"
  .venv/bin/python -m scripts.verify_zelda_live "$d/perturbed.json"
done
```

The first check verifies the 639-input search trajectory. The next four
checks replay 528, 528, 72 and 72 navigation episodes respectively. The
verifier checks ordered milestones through success or timeout, including
the forced controller masks in `perturbed.json`. It needs the game and
save but no trained model. Keep the expected filenames intact.

### Train and retest

The [offline pilot](receipts/zelda_pixel_pilot/README.md) compares
demonstrated actions. Run it with `.venv/bin/python -m scripts.zelda_pixel_pilot`.
For closed-loop play, the separate [live runner](../scripts/zelda_live_ablation.py)
fits on PyTorch MPS and evaluates on CPU. Use a fresh directory, as outputs
with the same name are overwritten.

```sh
d="runs/zelda_live/$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m scripts.zelda_live_ablation --out "$d"
.venv/bin/python -m scripts.zelda_live_ablation --out "$d" --perturb
.venv/bin/python -m scripts.zelda_live_ablation --out "$d" --auto-colors
.venv/bin/python -m scripts.zelda_live_ablation --out "$d" --auto-colors --perturb
```

| Option | Output and dependency |
| --- | --- |
| Default | Fits six variants for seeds 0, 1 and 2. Writes model files and `results.json` alongside the two controls. |
| `--perturb` | Reuses completed results and weights in the same directory. Writes `perturbed.json`. |
| `--auto-colors` | Fits the separate follow-up under `auto/`. Combine with `--perturb` to retest those weights. |
| `--smoke` | Runs a development seed on separate offsets in `smoke/`. It cannot substitute for a completed test campaign. |

For each episode, `start` records the two setup offsets. `inputs` contains
the applied controller bytes in hex. `north` and `east` are one-based
decision indices, with null for a missed milestone. A full route requires
both. The fixed control has one seed. Compare denominators before
comparing counts. The [full report](receipts/zelda_live/README.md)
lists results for every seed and explains the hand-selected teacher cue.

The [Go-Explore run](receipts/zelda_adventure/README.md#repeat-the-search)
is independent. It uses measured coordinates, screen fingerprints and
state restores. Its archive is not a training prerequisite for live play.
The older dungeon-only profiles are preserved for historical experiments.

## Training and evaluation

```sh
make setup-check
make setup-game GAME=mario
make train GAME=mario
make eval GAME=mario
make scoreboard
```

1. Check the detected environment, extension and filenames. The
   [launcher](../scripts/train_game.py) defines aliases and default ROMs.
   `--rom` overrides the path. The setup target validates the selected
   game and captures a start state.
2. Mario uses [mario_vanilla_ppo.yaml](../configs/mario_vanilla_ppo.yaml).
   Training normally resumes. The launcher derives the checkpoint path
   from the game name. Preserve existing outputs before a fresh run.
   `--no-resume` ignores prior weights but still uses that directory.
   See `.venv/bin/python scripts/train_game.py --help` for `--seed`,
   `--iters` and `--num-envs`.
3. Record the resolved profile, ROM, starting state, revision, weights
   and seeds. Keep `metrics.jsonl` for training curves and `eval.jsonl`
   for evaluation results. A latest checkpoint may differ from the best
   retained winner.
4. `make eval` is a quick evaluation. For a public result follow
   [CLAIMS.md](../CLAIMS.md), including start conditions, action selection,
   sticky probability, jitter, lives, seeds and episode counts. Run
   `make provenance-check` before a qualifying campaign.

For an overview of the legacy population trainer, optional curriculum
and experimental [Dreamer](world_model_rl.md), see
[training dispatch](ARCHITECTURE.md#training-side). The older
[World 1 training log](smb_world1_training.md) captures development runs.

## Interfaces and diagnostics

- `make gui` opens the PyQt6 training interface. Use the game profile and
  ROM picker there. See the [GUI checklist](../tests/GUI_CHECKLIST.md)
  and [audio path](../audio/README.md).
- `make launcher` opens the live show and replay control panel.
  `make show GAME=contra` selects a game. `make show PROFILE=configs/castlevania.yaml`
  selects an explicit profile. The bare target uses a Mario 1-2 diagnostic.
- `make demo GAME=mario` records a checkpoint demonstration. A recording
  alone does not establish a measured success rate.
- For the show scheduler, lock objectives, archive tiers, stall diagnosis
  and optional spill storage use the [solver guide](solver_storage_and_diagnostics.md).
  The standalone scheduler self-check requires no live stream.

## Validation

| Scope | Command |
| --- | --- |
| Build and extension freshness | `make build`, then `make extension-fresh-check` |
| Rust CPU trace with included diagnostic | `(cd nes_core && cargo test --features asm_cpu --test nestest_validation)` |
| Python-enabled Rust worker tests | `make pool-test` |
| Documentation claims and tape integrity | `.venv/bin/python -m pytest -q tests/test_readme*.py tests/test_full_run_receipt_integrity.py` |
| Zelda tests | `.venv/bin/python -m pytest -q tests/test_zelda*.py tests/test_verify_adventure.py` |
| Full local gates | `make test`, then `make parity` |
| GUI construction | `make selftest` |
| Profile and reward evidence | `make purity-check` and `make provenance-check` |
| Throughput | `make bench-hot`, `make bench-scaling` and `make bench-phases` |

The [current provenance findings](integration.md#documentation-verification)
include missing local artifacts and FORGE entries that fail automated
checks. Do not remove allowlist entries or invent receipts to silence
the gate. Restore the original evidence or investigate its history.

Tests that need proprietary ROMs, external reference tools, archived
checkpoints or local runs can skip or report missing fixtures. Use
`pytest -rs` to read skip reasons. Keep the test revision and local data
scope with any counts. A blank single frame and a moving startup sequence
are compatible observations. See [known issues](../nes_core/KNOWN_ISSUES.md).

## Reading the repository

- [Architecture](ARCHITECTURE.md) describes current code. [CHANGELOG](../CHANGELOG.md)
  records changes. [CLAIMS](../CLAIMS.md) governs evidence.
- [Receipts](receipts/README.md) contain inputs, measurements and verification
  records. [Research](research/) contains experiment designs and analysis.
  Dated conclusions apply to those revisions.
- [Proposals](proposals/) and [design notes](design/) describe plans.
  A proposal, preregistration or old session recap alone does not establish
  implementation. The [December review](REVIEW_PROCESS_2026-12-18.md)
  and [integration record](integration.md) cover earlier code changes.
