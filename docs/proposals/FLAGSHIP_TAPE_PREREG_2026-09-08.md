# Pre-registration: flagship-tape-to-policy work

Repo: `/Users/stits/Documents/macos-emulation-and-training`, HEAD
`3a2d6864af43f9a369b4c304a7964993c067ccd3`, 2026-09-08. This is a
paper pre-registration only: no training run, no solver launch, no
checkpoint written. It exists because the project's own rule is that a
pre-registration is written before a campaign is spent, not after, and
because this exact shape of experiment has already been run here three
times and lost three times.

The question it answers: the 32-level, 31,202-step flagship tape at
`docs/receipts/full_run/full_tape.npy` (`receipts.json`: cold-boot run,
0 state loads) is sitting on disk as a complete, verified clear of the
whole game. Before spending any compute turning it into a LEARNED-ledger
policy, this document asks one thing: what would be different about
this attempt from the three attempts already banked as negatives.

## What is different from the three banked negatives

Nothing in mechanism: this is cross-entropy imitation of a single scripted-expert trajectory, the same shape that already scored zero once cloned to perfect accuracy on one segment, the same loss that stayed net-destructive on solver-mined recovery actions at every tested strength, and the same approach that a data set roughly forty times larger on one level still could not lift off zero clears, so the only thing that actually changes here is the action alphabet, eleven-way instead of six-way, which is a lineage cost and not a new mechanism.

## The three banked negatives this checks against

- **Perfect single-trajectory clone, 0.00 honest.**
  `docs/research/DOSSIER_V3_2026-07-23.md:186-190`, section 4.3: BC
  reached train accuracy 1.000 (loss 4e-4) cloning demos collected
  from one working rung, and scored 0.00 under sticky-0.25 acceptance
  from that same start state. This is the flagship-tape proposal in
  miniature, at a horizon of a few hundred steps instead of 31,202: one
  verified trajectory, cloned to perfect action accuracy, evaluated
  honestly.
- **Large offline dataset, fit cured, clears still zero.**
  `CLAIMS.md:1629-1645`: a terminal-grounded 40,785-transition dataset
  on a single level (`runs/smodice_1_2/transitions.npz`), a seven-arm
  ablation that raised argmax action accuracy 0.308 to 0.669 past the
  pre-registered 0.60 gate, then a 50-episode honest eval of the winner
  (`checkpoints/smodice_1_2/abl_A7`): 0.0 clears, median death at
  x=646 of 3,266. This is the scale comparison for the tape: 40,785
  transitions spent on one level is more data than the whole tape
  spends across all 32, and it still returned zero.
- **Recovery distillation, net-destructive at every strength, isolated
  optimum.** `CLAIMS.md:1950-1979`: three families of cross-entropy
  training on solver-produced recovery actions against the banked 1-1
  control (gate >= 0.80 honest). Base method FAIL-by-drift at epoch 0
  (0.767 to 0.033). Variant A (KL-anchored cloning, two-rung LR
  ladder) FAIL both rungs, best 0.70 < baseline 0.767. Variant B
  (on-policy recovery PPO from mined post-stick states) FAIL, honest
  0.33 at iter 10 to 0.0 by iter 30. Meta-finding, verbatim: "the
  consolidated 48k artifact is an isolated optimum, every gradient
  that touched it made it worse." This is the mechanism match for the
  tape: cross-entropy on solver/search-produced action labels, tested
  here on the exact checkpoint any 6-way flagship-tape attempt would
  have started from, and it made that checkpoint worse every time it
  was tried.

## Action space

The tape's actions are raw NES controller bitmasks, not indices
(confirmed at `scripts/verify_full_run.py:88-90`, no action table).
Every SMB LEARNED profile declares a 6-way space (`[], [right],
[right,A], [right,B], [right,A,B], [A]`); the tape uses 11 distinct
masks including `left`, `left+A`, `down`, `down+right`, `down+left`,
matching the 11-way space declared at `configs/smb_4_4_micro.yaml:40-55`
("SMB 4-4 micro (full controller)"). 27.49% of the tape's 31,202 steps
have no label in the 6-way space; 99.99% are covered by the 11-way
space (the 3 uncovered steps are the title-screen START presses).

The 11-way space is Tier 0 sanctioned. `CLAIMS.md:92-97` defines
Tier 0 -- clean to include, verbatim, "the full controller including
DOWN." Nothing about widening to 11-way requires a disclosure
qualifier on the resulting claim, if a LEARNED policy were ever
trained in it.

**This starts a fresh LEARNED lineage.** Verified directly against the
banked 0.68-pooled checkpoint:

```
$ .venv/bin/python -c "import torch; d=torch.load('checkpoints/_preserved/backward_1_1_seed3_iter140.pt', map_location='cpu', weights_only=False); print(tuple(d['net_state_dict']['actor.weight'].shape))"
(6, 32)
```

An 11-way actor head is not weight-compatible with `actor.weight
(6, 32)`. Only the `fc1`/`fc2` trunk would carry over (via
`strict=False`, as `bc_clone_demo.py:80` already does); the actor head
and every downstream number in the B1 through B4 lineage would start
from zero.

## Ledger placement

A BC clone of the flagship tape, however it scores, is EXHIBITION by
project policy: `CLAIMS.md:16-22` names "BC clones of single
trajectories (pilots)" as EXHIBITION by definition, not a function of
the score. It cannot move the LEARNED ledger regardless of outcome.

The only LEARNED-eligible form is Tier 1: demo-anchor or self-imitation
losses on these demos, folded into an on-policy PPO run and evaluated
under the honest protocol, with the disclosure sentence CLAIMS.md
requires for that tier. A standalone BC clone is not that; it is the
EXHIBITION artifact the project already has a ledger slot for.

## Pass bar (declared, not pursued)

If a Tier 1 attempt were ever run, the bar it would need to clear is
beating the current 1-1 LEARNED headline: 0.68 pooled across two seeds
(`CLAIMS.md:1989-1997`, ADDENDUM B1-1: seed 0 reads 0.76, the
previously-unrun second seed reads 0.60, pooled 0.68 on
`checkpoints/_preserved/backward_1_1_seed3_iter140.pt`). This bar is
recorded here for the next attempt to inherit. It is not this
document's pass bar, because this document does not authorize an
attempt.

## Data budget

31,202 steps across 32 levels is roughly 975 action-labeled pairs per
level. `CLAIMS.md:1629-1645`'s already-closed negative spent 40,785
transitions, about 42 times that per-level count, on a single level,
and returned 0.0 clears after its fit was cured to 0.669 argmax
accuracy. The flagship tape does not out-scale the dataset that already
failed; it is thinner per level by more than an order of magnitude.

## STOP

This is a STOP record. The honest answer to "what is different" reduces
to a lineage cost (a new action alphabet) rather than a new mechanism,
and the one candidate mechanism difference this project has actually
named as untested -- DAgger relabelling against the project's own
scripted expert (`scripts/go_explore_solve.py --root-state`), rather
than static cloning of a fixed tape -- is not what a flagship-tape BC
clone would run. No campaign is authorized by this document. No GPU
time, no solver time, and no new checkpoint follow from this
pre-registration.

What would change this verdict: a pre-registration that proposes
DAgger relabelling (roll out the learner, query
`go_explore_solve.py --root-state` for the correct action at the
states the learner actually visits, aggregate, retrain) rather than
static cloning of the tape as recorded. That is a genuinely different
experiment from all three banked negatives above, none of which
requeried an expert against the learner's own rollouts. It is not
proposed here and would need its own pre-registration, including its
own pass bar and its own data budget, before any compute is spent.
