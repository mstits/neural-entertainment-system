# Action-alphabet gap in the flagship tape

Banks a count that was recorded nowhere: how much of the flagship
cold-boot tape (`docs/receipts/full_run/full_tape.npy`) falls outside
the action spaces declared in the campaign configs.

## What was measured

`full_tape.npy` holds 31,202 uint8 action bytes, one per step
(`receipts.json`'s `steps` field; `tape_sha256`
`38ae326e65104381794726acc6edb5939c9e92169f3db3435dddda3496a75464`,
verified per `docs/receipts/full_run/VERIFY.md`'s raw-bytes recipe:
`hashlib.sha256(np.load(...).tobytes()).hexdigest()`, not a hash of
the `.npy` file itself). The tape carries 12 distinct action-byte
values: `0, 1, 8, 32, 64, 65, 96, 128, 129, 130, 131, 160`.

Two action spaces are compared against those bytes:

- **6-way**, `configs/mario_1_1_v27_seed3.yaml:98-109`: the space the
  flagship campaign trained and replayed under. Its six entries
  (`[]`, `[right]`, `[right, A]`, `[right, B]`, `[right, A, B]`,
  `[A]`) resolve to masks `{0, 1, 128, 129, 130, 131}`.
- **11-way**, `configs/smb_4_4_micro.yaml:40-55`: a wider space used
  elsewhere in the repo. Its eleven entries add `left`, `left+A`,
  `down`, `down+right`, `down+left` to the 6-way set, resolving to
  `{0, 1, 32, 64, 65, 96, 128, 129, 130, 131, 160}`.

Both mask sets are derived from the YAMLs' `action_space` lists
through `src.training.profile_utils.action_space_to_bitmasks`, the
same button-name-to-bit table (`A=1, B=2, select=4, start=8, up=16,
down=32, left=64, right=128`) the trainer and replayer use to decode
the tape. Neither set is copied in as a literal, so a wrong encoding
in either config would show up as a different printed set rather than
silently reproducing this receipt's numbers.

## Result

```
outside 6-way: 8577 outside 11-way: 3
```

- **8,577 of 31,202 steps (27.49 percent)** carry an action byte
  outside the 6-way space the flagship campaign actually trained and
  replayed under.
- **3 steps (61 to 63) carry mask 8 (START)** and fall outside even
  the wider 11-way space: the only mask in the tape that neither
  config's action list can express. `start` is not a button either
  action space's entries reference; those 3 steps sit inside the
  cold-boot menu-navigation prefix, before level 1-1 begins.

## Per-level breakdown

Cut at `receipts.json`'s `levels[].end_step` boundaries (32 levels,
covering all 31,202 steps with no gap or overlap). Percentage is the
share of that level's steps outside the 6-way space.

| level | steps | outside 6-way | pct |
|---|---|---|---|
| lvl_00_1-1 | 871 | 199 | 22.8% |
| lvl_01_1-2 | 1214 | 348 | 28.7% |
| lvl_02_1-3 | 651 | 181 | 27.8% |
| lvl_03_1-4 | 740 | 182 | 24.6% |
| lvl_04_2-1 | 972 | 225 | 23.1% |
| lvl_05_2-2 | 1282 | 351 | 27.4% |
| lvl_06_2-3 | 787 | 212 | 26.9% |
| lvl_07_2-4 | 777 | 216 | 27.8% |
| lvl_08_3-1 | 946 | 258 | 27.3% |
| lvl_09_3-2 | 803 | 251 | 31.3% |
| lvl_10_3-3 | 657 | 165 | 25.1% |
| lvl_11_3-4 | 719 | 177 | 24.6% |
| lvl_12_4-1 | 1046 | 293 | 28.0% |
| lvl_13_4-2 | 1560 | 451 | 28.9% |
| lvl_14_4-3 | 609 | 164 | 26.9% |
| lvl_00_4-4 | 1475 | 474 | 32.1% |
| lvl_01_5-1 | 804 | 206 | 25.6% |
| lvl_02_5-2 | 924 | 232 | 25.1% |
| lvl_03_5-3 | 636 | 198 | 31.1% |
| lvl_04_5-4 | 603 | 169 | 28.0% |
| lvl_05_6-1 | 788 | 209 | 26.5% |
| lvl_06_6-2 | 1612 | 568 | 35.2% |
| lvl_07_6-3 | 778 | 246 | 31.6% |
| lvl_08_6-4 | 598 | 132 | 22.1% |
| lvl_09_7-1 | 904 | 233 | 25.8% |
| lvl_10_7-2 | 1255 | 333 | 26.5% |
| lvl_11_7-3 | 772 | 188 | 24.4% |
| lvl_12_7-4 | 1302 | 407 | 31.3% |
| lvl_13_8-1 | 1484 | 481 | 32.4% |
| lvl_14_8-2 | 1000 | 279 | 27.9% |
| lvl_15_8-3 | 861 | 196 | 22.8% |
| lvl_16_8-4_retry | 1772 | 353 | 19.9% |

Low end: **19.9 percent on `lvl_16_8-4_retry`**. High end: **35.2
percent on `lvl_06_6-2`**. Level 1-1 (`lvl_00_1-1`) sits at **22.8
percent**.

## Reproducing this

```
.venv/bin/python docs/receipts/full_run/action_alphabet.py.txt
```

prints the same `outside 6-way: 8577 outside 11-way: 3` line, the
per-level table above, and the `tape_sha256` this receipt cites.

Independent re-derivation, without importing the repo's own encoding
table (builds the same two sets by the button values named above,
checked against `src.training.profile_utils.BUTTON_NAME_TO_BIT`):

```python
import numpy as np
arr = np.load("docs/receipts/full_run/full_tape.npy")
six = {0, 128, 129, 130, 131, 1}
eleven = six | {64, 65, 32, 160, 96}
outside_6 = sum(1 for v in arr.tolist() if v not in six)
outside_11 = sum(1 for v in arr.tolist() if v not in eleven)
# outside_6 == 8577, outside_11 == 3
```

## Scope

This is a count, not a judgment. It does not evaluate whether the
6-way space was the right choice, does not touch any config or
campaign, and does not authorize replaying or retraining on the wider
alphabet. That decision, if it is ever made, goes through BL-30's
pre-registration.
