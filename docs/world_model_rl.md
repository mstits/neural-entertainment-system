# Experimental world-model training

The project includes a Dreamer-style trainer. Select DreamerV3 in the
training GUI or set top-level `training_mode: dreamer` for the GUI
dispatcher. The ordinary PPO trainer uses a separate
`reinforce.trainer_mode` setting. See [trainer routing](ARCHITECTURE.md#training-side).

The [Zelda live study](receipts/zelda_live/README.md) tested imitation
policies. Its recurrent controller uses a GRU, but neither trains a model
of the world nor plans in an imagined environment. No Dreamer game clear
or hardware speedup is established here. The [original proposal](https://github.com/mstits/neural-entertainment-system/blob/f359b43/docs/world_model_rl.md)
records the goals and earlier estimates.

## What happens during training

```mermaid
flowchart TD
    Policy["Actor selects buttons"] --> NES["Real emulator workers"]
    NES --> Buffer["Sequential replay"]
    Buffer --> Model["Train observation and dynamics model"]
    Model --> State["Estimate latent states from replay"]
    State --> Future["Imagine short action sequences"]
    Future --> Update["Update actor and critic"]
    Update --> Policy
```

1. [DreamerTrainer](../src/training/dreamer.py) collects frames, actions,
   rewards and episode boundaries from the Rust pool. It tracks recurrent
   state per worker. Replay stores real trajectories.
2. The [world model](../src/models/world_model.py) encodes observations.
   Its recurrent state-space model combines deterministic memory and
   stochastic state. The decoder reconstructs observations. Additional
   heads predict transformed reward and continuation.
3. A fresh replay batch supplies starting states for imagined rollouts.
   The [actor and critic](../src/models/dreamer_ac.py) use latent states.
   Training estimates returns over a finite horizon and updates the
   target critic. The next collection step still uses the real emulator.

## Configuration and artifacts

The GUI supplies worker count. The profile's `dreamer` mapping overrides
defaults in `DreamerTrainer.__init__`. These are implementation defaults,
not benchmark recommendations.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `replay_capacity` | 200000 | Replay capacity |
| `warmup_steps` | 5000 | Collection period before updates |
| `train_every_steps` | 16 | Update interval |
| `batch_size` | 16 | Sequences sampled per batch |
| `seq_len` | 64 | Real steps per training sequence |
| `imag_horizon` | 15 | Simulated steps per imagined rollout |

Look under the checkpoint directory for `dreamer/` and `metrics.jsonl`.
Use reconstruction and loss curves to diagnose training. A visually
accurate reconstruction cannot establish control performance. Evaluate
the actor in the emulator on held-out conditions and report reset rules,
real experience, seeds and elapsed time separately.

```sh
.venv/bin/python -m pytest -q tests/test_dreamer_ac.py tests/test_dreamer_trainer.py
```
