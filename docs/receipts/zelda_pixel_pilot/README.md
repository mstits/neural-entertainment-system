# Zelda on M4 Max

This local pilot uses the existing 16-core CPU, 40-core GPU and 128 GiB unified memory. No external inference service or weight download was used. The repository includes controller inputs and measurements. Provide the game and save locally.

## What ran

From the repository root on an MPS-enabled Mac with the project environment installed, run the following commands. The original run used PyTorch 2.11.0.

```sh
make build
.venv/bin/python scripts/verify_adventure.py
.venv/bin/python -m scripts.zelda_pixel_pilot
```

The [pilot](../../../scripts/zelda_pixel_pilot.py) checks input digests before training and prints the measurements. It uses the local ROM and equipped overworld save specified in [the profile](../../../configs/zelda_adventure.yaml), the [verified adventure tape](../zelda_adventure/route.json) and [control.bin](control.bin). The latter contains the initial neutral step plus the longest trace among cells with the highest transition count from the control archive. Replay matched endpoint RAM and nametables. Both routes start at the same save and can share scenes. Each sample predicts the next action after observing a frame. The first neutral input is excluded from labels.

The existing Nature DQN PolicyNetwork trained with Adam at 0.0003 for 16 epochs on 638 examples per run, batch size 64, three seeds. Repeating the latest grayscale 84x84 frame in all four channels holds parameter count fixed. The alternative stacks four consecutive observations. No RAM, previous button, goal or reward is given to the models. The 795 control decisions are scored offline. See [results.txt](results.txt) for seed-level percentages, durations and median single-observation latency on preloaded tensors.

| Input | Exact match | On 200 button changes |
| --- | ---: | ---: |
| Static | 16.73% | 10.17% |
| Motion | 14.84% | 8.67% |
| Previous demonstrated action | 74.84% | 0% |

The repeat baseline has privileged history. Down is the most common training action (109/638), but appears only 10 times in the control. These exploratory traces lack a common goal. Many choices are plausible. Neither the action match nor the small gap establishes play quality.

## Hardware probes

Raw nes_core.Pool.step_all over the first 160 adventure inputs from the save, four frames per action, three repetitions. Aggregate actions/s for 1, 4, 8, 12 and 16 workers had medians 214, 844, 1398, 1651 and 1700. This excludes training and search. The earlier four-worker exit search achieved 800 actions/s. The separate synthetic six-action scripts/bench_mlx_vs_mps.py batch-16 forward test took 0.764 ms on MLX and 1.109 ms on PyTorch MPS. This does not measure training speed.

The local llama.cpp runtime 2.38.0 bundled with LM Studio served Gemma 4 31B IT Q4_K_M with BF16 vision projector on loopback. Five sequential PNG requests at temperature zero asked for one direction toward the cave. Each answer controlled five four-frame steps. UP, UP, LEFT, UP, UP took 2.162, 1.375, 1.414, 1.417 and 1.457 seconds. This established input and control compatibility only. The server was stopped. These manual hardware probes are separate from the policy reproduction command. The 16-worker median corresponds to about 588 million raw frames per day at four frames per action if sustained. Long-run throughput with training is unmeasured.

## Proposed controlled trial

Train a visual policy to enter a cave, leave and return to a specified landmark. Hold out start offsets and input delays by episode. Compare a fixed target CNN with a recurrent variant, then remove the target cue on a multi-target task. Compare demonstration pretraining plus PPO against PPO alone under equal online budgets, reporting demonstration cost separately. Evaluate without restoration during episodes. Count ordered milestones, success, recovery after perturbation, frames and wall time by seed. Use independent visual checks. Gate longer runs on success across unseen starts. Keep any model-assisted or search-assisted evaluation separate.

[Go-Explore](https://www.nature.com/articles/s41586-020-03157-9) motivates collecting routes. [Dreamer](https://www.nature.com/articles/s41586-025-08744-2) motivates a later learned dynamics comparison. [VideoGameBench](https://arxiv.org/abs/2505.18134) motivates measuring paused and real-time play separately.
