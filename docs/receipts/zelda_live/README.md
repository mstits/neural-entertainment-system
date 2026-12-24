# Zelda live navigation on M4 Max

A compact CNN with a hand-selected color mask finished a two-exit overworld
route in 61 of 72 trials. A follow-up that inferred a mask from the starts
finished 53. For an agent without a specified player color, the automatic
mask is the most promising candidate to retest on a fresh map.

This is an **exhibition** of closed-loop imitation on a short route.
The previous [pixel pilot](../zelda_pixel_pilot/README.md) measured action
agreement. Here each network plays its own trajectory in the emulator.
No run demonstrates a game clear, inventory reasoning or a cold start.

## Results

North is the first transition. Finish requires north followed by east in
one session, within 125 decisions (500 frames). Each network ran on the same
24 starts with three training seeds. Triples show finish counts out of 24
for seeds 0, 1 and 2. The deterministic fixed plan was evaluated once.
The pushed test reused the same weights and offsets.

| Input and controller | Trials per condition | North | Finish | By seed | Pushed north | Pushed finish | By seed |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| CNN with selected color | 72 | 71 | 61 | 23, 14, 24 | 67 | 50 | 17, 13, 20 |
| CNN with inferred colors, follow-up | 72 | 72 | 53 | 16, 14, 23 | 72 | 45 | 15, 10, 20 |
| CNN with background subtraction | 72 | 34 | 14 | 1, 13, 0 | 30 | 9 | 2, 7, 0 |
| RGB CNN with GRU memory | 72 | 9 | 3 | 0, 0, 3 | 12 | 4 | 0, 0, 4 |
| RGB CNN | 72 | 4 | 2 | 2, 0, 0 | 7 | 2 | 2, 0, 0 |
| Four grayscale frames | 72 | 4 | 1 | 0, 0, 1 | 10 | 0 | 0, 0, 0 |
| One grayscale frame | 72 | 6 | 0 | 0, 0, 0 | 15 | 0 | 0, 0, 0 |
| Random direction held for six decisions | 72 | 3 | 0 | 0, 0, 0 | 4 | 0 | 0, 0, 0 |
| Fixed right, up, right sequence | 24 | 2 | 1 | 1 | 4 | 0 | 0 |

The largest gain came from making the player's location visible after
downsampling. This interpretation is specific to these networks and
starts. The two best variants were separated by fewer successes than the
variation across seeds. The 72 observations reuse 24 starts and are
correlated. The follow-up was designed after viewing early results.
The same map and enemies appear during training and testing. A new map
and different sprite colors would be a stronger generalization test.

## Protocol

- The [runner](../../../scripts/zelda_live_ablation.py) checks the ROM
  and equipped overworld save against the [adventure receipt](../zelda_adventure/route.json).
  Setup presses neutral, moves horizontally, then vertically. Each signed
  offset is measured in four-frame steps. Negative means left or up.
  All 24 scored starting RGB frames differ from each other and from every
  training and development starting frame. Different starts can converge.
- A scripted teacher reads pixels, centers the player under the exit,
  heads north and turns east in the next screen. It uses a color heuristic
  and route knowledge. It collected 3,570 decisions from 32 successful
  demonstrations in 36 attempts. The teacher stops at the first target
  match. Scoring requires three consecutive matches. All networks share
  the same demonstrations. The teacher supplies no decisions during play.
- The policy sees the 256 by 176 playfield below the HUD downsampled to
  64 by 44. It chooses one cardinal direction every four emulator frames.
  No RAM, map IDs, action tape, setup offsets, milestone signals, emulator
  rewards, state restoration during play or language model enter the policy.
  The push overrides actions 9 through 13 with left or right according to
  start index parity. The agent still receives each new image.
- The CNN has three convolutions and a 96-unit hidden layer. The GRU adds
  96 recurrent units. Background subtraction adds absolute differences
  from the average demonstration start. The selected mask pools pixels
  with red channel 184 before resizing. The automatic variant uses RGB
  colors present at every training start but absent from all fixed pixels.
  This yielded three colors. Its input extraction requires no chosen
  player color. The demonstration teacher still uses the original heuristic.
- Training uses PyTorch MPS, Adam at 0.001, 28 epochs, batches of up to six
  complete trajectories, inverse square root action-frequency weights
  and masked padding. Greedy play uses CPU inference on the same M4 Max.
  The held-out runs measure achievement, not latency.
- The referee compares landscape masks below the HUD (green channel 168)
  with reference screens. Fewer than 300 pixels may disagree for each of
  three consecutive observations per milestone. The verifier replays
  controller inputs until completion or timeout, checking the decision
  indices and all RGB channels against the references at each milestone.
  Across 1,200 episodes, the largest milestone mean absolute error was
  1.483 on a 0-255 scale. These replays check outcomes, not how inputs
  were generated.

## Reproduce

Use the project virtual environment, local game and save from
[the profile](../../../configs/zelda_adventure.yaml). Run from the repository
root. Use a fresh output directory for each training campaign. Training
writes weights and controller logs locally. The two perturbation commands
load the corresponding weights without retraining.

```sh
make build
d=runs/zelda_live/reproduction
.venv/bin/python -m scripts.zelda_live_ablation --out "$d"
.venv/bin/python -m scripts.zelda_live_ablation --out "$d" --perturb
.venv/bin/python -m scripts.zelda_live_ablation --out "$d" --auto-colors
.venv/bin/python -m scripts.zelda_live_ablation --out "$d" --auto-colors --perturb
```

The [main](results.json), [pushed](perturbed.json), [automatic](auto/results.json)
and [automatic pushed](auto/perturbed.json) files contain starts, milestone
indices and controller bytes encoded as hex. The following checks need
no trained weights. The local ROM and save remain necessary.

```sh
for d in docs/receipts/zelda_live docs/receipts/zelda_live/auto; do
  .venv/bin/python -m scripts.verify_zelda_live "$d/results.json"
  .venv/bin/python -m scripts.verify_zelda_live "$d/perturbed.json"
done
```
