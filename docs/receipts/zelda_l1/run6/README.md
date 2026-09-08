# Zelda Level 1, registered run 6: the router as a designed experiment

**F10 did not fire. F11 did not fire. Nothing about the router is settled, and
the registration said in advance that this would be the likely outcome.** The
primary difference between the router-on and router-off arms is **+1.33
screens** with a 95 percent confidence interval of **[-3.57, +6.23]**. F10
fires only when the interval's upper bound is strictly below +1.0. It is
+6.23.

The registration's own words for this outcome, written before any run 6
compute:

> **Both are registered before any run 6 compute. Neither not firing confirms
> the router.** F10 not firing says the interval did not exclude a one-screen
> effect, which at n = 3 is nearly always true. That is the design's limit,
> not evidence.

**The primary was not degenerate**, so the registered handling of a degenerate
primary does not apply and F10 was read. All six cells did not read the same
value, and both arms carry non-zero variance.

**The one number that matters for a run 7: the design was sized on a prior sd
of 0.500 and the measured within-condition sd is 1.780.** The registered
minimum detectable effect was **1.13 screens**. At the sd this run actually
measured, the same design resolves **4.03 screens**. Run 6 resolved
substantially less than it was sized to resolve, and the sd it measured is the
first this target has ever produced within a fixed condition.

Adjudicated by `adjudicate.py.txt` into `adjudication.json`. Every number below
is re-derived from the six cells' own committed artifacts. The per-cell
`R6-N_report.json` files were read only afterwards, as an independent
cross-check, and all six agree. 59 assertions ran, 0 failed.

```
$ .venv/bin/python docs/receipts/zelda_l1/run6/adjudicate.py.txt \
    docs/receipts/zelda_l1/run6 docs/receipts/zelda_l1 \
    docs/receipts/zelda_l1/run6/adjudication.json
  "status": "OK", "assertions_run": 59, "assertions_failed": 0
```

---

## The primary, all six cells

**F1b: distinct at-rest lit `LEVEL-1` screens at 60 minutes, by the run 4 frame
test.** For a 60-minute cell the end-of-run index is the 60-minute index, so no
`room_index_min60.json` snapshot exists and no ordinal's bbox can grow after the
mark.

| cell | position | arm | `--room-bias` | seed | **F1b** | lit `LEVEL-1` ordinals | depth | cells | `one_way_door_kills` |
|---|---|---|---|---|---|---|---|---|---|
| R6-1 | 1 | off | 0.0 | 1234 | **2** | 7 | 4 | 28,614 | 9 |
| R6-2 | 2 | on | 0.25 | 1234 | **7** | 32 | 11 | 34,259 | 35 |
| R6-3 | 3 | off | 0.0 | 5678 | **3** | 9 | 5 | 25,543 | 10 |
| R6-4 | 4 | on | 0.25 | 5678 | **3** | 10 | 6 | 24,053 | 24 |
| R6-5 | 5 | off | 0.0 | 9012 | **4** | 13 | 5 | 26,874 | 11 |
| R6-6 | 6 | on | 0.25 | 9012 | **3** | 8 | 3 | 27,861 | 16 |

| arm | cells | values | mean | sd |
|---|---|---|---|---|
| router off | R6-1, R6-3, R6-5 | 2, 3, 4 | **3.000000** | **1.000000** |
| router on | R6-2, R6-4, R6-6 | 7, 3, 3 | **4.333333** | **2.309401** |

Every cell ran its full clock. All six read `elapsed_s` 3601 with 60 progress
rows, and the largest step count in the run is 5,683,544 against the registered
ceiling of 6,000,000. **No cell ended on the step ceiling, so no cell is void
for the comparison on that rule.**

### The arm difference is one seed

| seed | off | on | paired difference |
|---|---|---|---|
| 1234 | 2 | 7 | **+5** |
| 5678 | 3 | 3 | **0** |
| 9012 | 4 | 3 | **-1** |

The whole arm contrast sits in one pair. Two of the three seeds show no effect
or a negative one. This is the reading the registration built F11 to catch, and
F11 does not catch it, because the router-on arm's worst cell (3) never drops
below the router-off arm's floor (2).

**R6-2 is an excursion in every dimension at once**, not just the primary: 44
rooms against 12 to 19 elsewhere, 32 lit `LEVEL-1` ordinals against 7 to 13,
directed depth 11 against 3 to 6, and 34,259 cells against 24,053 to 28,614. It
is one cell, r = 1 in its condition, and the design cannot say whether that is
the router or the seed.

---

## The analysis, exactly as pre-declared

**1. Primary test, Welch's two-sample t, two-sided, alpha 0.05.**

```
diff = mean_on - mean_off = 4.333333 - 3.000000 = +1.333333
SE   = sqrt(2.309401^2/3 + 1.000000^2/3) = 1.452966
t    = 1.333333 / 1.452966 = 0.917663
dof  = 2.724528     (Welch-Satterthwaite)
p    = 0.432616     (two-sided)
```

**2. Interval.** `t_{0.975, 2.724528} = 3.372455`, half-width `4.900063`.

```
95 percent CI on mean_on - mean_off = [-3.566729, +6.233396]
```

The t quantile and the tail probability are computed in `adjudicate.py.txt` from
a written-out continued fraction for the incomplete beta, then cross-checked
against scipy. Both agree to nine decimal places on `t`, on the dof and on the
quantile.

**3. Secondary, paired, dof 2.** Registered as a secondary and it cannot promote
itself to primary after the numbers are seen.

```
d = [+5, 0, -1]   mean_d = +1.333333   sd_d = 3.214550
SE = 1.855921     t = 0.718421   p = 0.547089
95 percent CI = [-6.652052, +9.318719]
```

**4. The secondary outcomes are reported, not tested.** No test is registered on
depth, cells or kills, so no p-value from them is cited here.

### The minimum effect

The registration computed **1.133479 screens** at a prior sd of 0.500000, with
`t_{0.975,4} = 2.776445` and `SE = 0.500000 x sqrt(2/3) = 0.408248`. That figure
recomputes exactly. It is the design's number and it is not the interval above,
which is computed from run 6's own six values.

Beside it, the figure the same arithmetic gives at the sd run 6 actually
measured:

```
pooled sd from run 6      = 1.779513
MDE at that sd            = 2.776445 x 1.779513 x 0.816497 = 4.034081 screens
```

---

## Limitation 1's load test: NOT CONTAMINATED

Registered wording:

> If the two arms' mean 1-minute load averages differ by more than 2.0, or if
> any cell records an excursion like run 5's minute-100 spike to 39.80, the
> comparison is reported as **contaminated** and the affected cell is re-run.

| cell | arm | samples | mean 1-min load | min | max |
|---|---|---|---|---|---|
| R6-1 | off | 16 | 8.0569 | 2.39 | **13.43** |
| R6-2 | on | 16 | 7.2494 | 2.60 | 10.43 |
| R6-3 | off | 16 | 8.4563 | 6.52 | 10.59 |
| R6-4 | on | 16 | 8.5006 | 6.52 | 10.99 |
| R6-5 | off | 16 | 8.8000 | 6.32 | 11.52 |
| R6-6 | on | 16 | 8.2038 | 5.16 | 10.36 |

| arm | mean of cell means, all timeline lines | mean of cell means, launch to exit |
|---|---|---|
| router off | 8.4377 | 8.8631 |
| router on | 7.9846 | 8.3050 |
| **gap** | **0.4531** | **0.5581** |

Both gaps are well under the 2.0 limit. The highest single 1-minute reading
anywhere in the six hours is **13.43**, against the 39.80 excursion threshold.
**No cell is re-run.** The per-cell means reproduce each cell's own committed
`loadavg_1min` block to within 5e-4.

### What ran on the box during R6-1, reported beside the primary

`cell1/box_activity_2026-09-08.txt`, sha256
`9ee70d7750730d799d46bc2ea6f2621c872ef8d9d89eed5a0de6fefb00bcf684`, records
four things sharing the 16-core box with cell R6-1 and none of them part of run
6:

```
10:03 to 10:23  two mechanical gate-check agents running pytest in scratch clones
10:10 to 10:20  cargo build and the full nes_core test suite, twice, in a scratch clone
10:28 to 10:46  four preparation agents running targeted pytest in scratch clones
10:31 to 10:47  a landing agent running targeted pytest on a scratch clone
```

Its measured cost: R6-1 ran **5,424,904** steps in its hour against run 5's
first hour of **5,487,728** on the same profile and clock, a deficit of
**62,824 steps, 1.14 percent**. The 1-minute peaks are 12.37 and 13.43 against
8.0 to 8.9 with the solver alone.

**This matters more than the load test's verdict suggests, and it is stated
rather than buried.** R6-1 is the router-off cell of the seed-1234 pair, it read
the lowest primary in the run (2), it is the only cell to fire F6, and its pair
supplies the entire +5 that carries the arm contrast. The load test does not
flag it and a 1.14 percent step deficit is not plausibly worth five screens, so
this is not an explanation of the pair. It is a fact about the one cell the
result leans on, and a reader is entitled to it.

---

## The falsifiers, by their registered wording

| | verdict |
|---|---|
| **F1**, the room graph stops growing | **FIRED in all six cells** |
| **F2**, identity fragments | not fired in any cell |
| **F3**, identity collapses | not fired in any cell |
| **F4**, the graph is a line | not fired in any cell |
| **F5**, a candidate fails its checklist | not fired in any cell |
| **F6**, the door rule costs dungeon rooms | **FIRED in R6-1 only** |
| **F6b** | does not apply, the death arm is off in every cell |
| **F7** | retired per section 12, no successor registered |
| **F8**, **F9** | do not apply, both read the death arm at 120 minutes |
| **F1b** | stands, and is run 6's primary |
| **F10**, the router is refuted for this target | **NOT FIRED** |
| **F11**, the router is not credited | **NOT FIRED** |

**F1 fired in all six cells**, which the registration predicted and pre-ruled
harmless:

> Run 5 sat flat at 8 rooms for 45 consecutive samples, so **F1 is expected to
> fire in most or all cells**, and this is registered now: **F1 firing does not
> void a cell for the router comparison.**

Longest flat run of unchanged `rooms` while `steps` rises, per cell, against the
threshold of 15 consecutive 60 s samples:

| cell | R6-1 | R6-2 | R6-3 | R6-4 | R6-5 | R6-6 |
|---|---|---|---|---|---|---|
| longest flat run | 37 | 19 | 29 | 31 | 23 | **48** |

Read from the progress rows, not from the progress line's `rooms_flat_windows`
field. That field is a running streak counter that resets, so its final value is
the trailing streak and not the longest: R6-5's final `rooms_flat_windows` is 0
while its longest flat run is 23.

**F6 fired in R6-1 and only R6-1.** R6-1 read **7** distinct lit `LEVEL-1` room
ordinals at the 60-minute mark against run 2's 8. The registration's own wording
governs the reading:

> Runs 3, 4 and 5 read 8, 9 and 8 under this method, so the margin is one
> ordinal and F6 can fire on noise; a single cell firing it is reported as one
> cell firing it, **not as the rule refuted**.

One cell fired it. The one-way door rule is not refuted here. The other five
cells read 32, 9, 10, 13 and 8.

**F10, in full.** The 95 percent interval is `[-3.566729, +6.233396]`. Its upper
bound is +6.23, not strictly below +1.0, so the interval does not exclude a
positive effect of at least one screen. **The router is not refuted for this
target.** That is not a finding in the router's favour; it is the design's
resolution limit, which the registration computed and published before the run.

**F11, in full.** `min(on) = 3` and `min(off) = 2`. The router's worst cell is
not below the router-off floor, so **the router is not denied credit by F11**.
F11 is a floor test, not a refutation, and it is the one reading that could have
overridden a favourable F10 outcome. There was no favourable F10 outcome to
override.

---

## S-8's observables

**The near-side share proxy, `route_macros_injected / router_picks`, per
router-on cell:**

| cell | `router_picks` | `route_macros_injected` | ratio | band |
|---|---|---|---|---|
| R6-2 | 21,750 | 25,340 | **1.1651** | `>= 0.5` |
| R6-4 | 21,639 | 25,132 | **1.1614** | `>= 0.5` |
| R6-6 | 22,088 | 25,591 | **1.1586** | `>= 0.5` |

All three land in the `>= 0.5` band, and the registered reading of that band is:

> the near test is not the binding constraint. S-8's near claim holds at this
> profile's `near: 24`, the p = 0.40 boundary bias is the no-op the refuters
> described, and any router effect measured here is attributable to the
> room-first pick and not to the route-follow macro.

BL-10's scratch bias025 arm read 1.088 on the same proxy. The three run 6 cells
read 1.16 within one percent of each other.

The three router-off cells read `router_picks` 0 and `route_macros_injected` 0,
as registered.

**Direction scarcity.** `edges_pan` per cell: R6-1 **2**, R6-2 **6**, R6-3
**0**, R6-4 **0**, R6-5 **1**, R6-6 **0**. Two of the three router-on cells
recorded **zero** pan edges in a full hour, so in R6-4 and R6-6 the router
routed on a direction signal that did not exist, and whatever those two cells
contribute to the primary is a measurement of the room-first pick alone. R6-2,
the one cell carrying the arm contrast, recorded 6 pan edges out of 64 total.
In every cell of run 6, as in every registered run before it, **every
null-direction edge is a fade edge and every pan edge carries a direction.**

---

## Two departures from the registration's letter, both stated

**1. Six cells, six repo commits, one solver build.** The registration says
"Run 6 runs all six cells on one commit." Each cell's `seed.txt` records a
different `repo_commit`:

```
R6-1 74c4dd66f1423da604ac882a370795f0969152f8
R6-2 b83e06b13b654eb69ba41f7869a5bd11efaced22
R6-3 81ec0d80329cd75a9a7a9d1c78feb3afec6dfb5e
R6-4 a61039c6f6957ab338224f6ea97add734ac423ad
R6-5 52a4e23798aa4d819610f9888ed8d611309a9c55
R6-6 a63f1f0c69970ade4ca407a4716fb7ee33279866
```

What that sentence was written to guarantee is the thing BL-10 got wrong: two
arms on different solver bytes. That is checked here rather than assumed, by
hashing the blobs at each of those six commits:

```
$ git rev-parse "<commit>:scripts/go_explore_solve.py" | xargs git cat-file blob | shasum -a 256
dbbe4a2c6829f5dd50b7282eca6e75a47ea86854ed3883a548e54a94a7742a10   # all six
$ git rev-parse "<commit>:configs/zelda_l1_roomgraph_run3.yaml" | xargs git cat-file blob | shasum -a 256
abe94813efac98dc24940e864f36cc4f43e6a4f204cb5422c91de6aeb57828e8   # all six
```

Both digests are the values the registration pins. **The solver bytes and the
profile bytes are identical across all six cells**, and every cell's own
`seed.txt` records the same two digests independently. The build is held
constant; only the surrounding repo moved, under other work landing during the
six hours.

**2. R6-1 shared the box.** Covered above and recorded in the cell's own
`box_activity_2026-09-08.txt`. The registered load test does not flag it.

---

## What run 6 establishes, and what it does not

It does not settle the router. The registration said so before the run:

> The honest statement of what it buys: it turns "one run against one run" into
> "three against three with the seed factor filled in", it produces the first
> `s` this target has ever measured **within** a fixed condition, and that `s`
> is what sizes run 7 if there is one. **It does not settle the router.**

The `s` it produced is 1.780 pooled, 2.309 in the router-on arm and 1.000 in the
router-off arm. Sizing a run 7 by Jain's rule at the measured sd rather than the
0.500 prior costs roughly thirteen times the runs the registration's own table
projected for the same delta. That is the finding a run 7 has to start from.

**No claim moves.** Section 13's ledger line is EXHIBITION and it registers that
no claim moves. F10 did not fire, so its registered consequence, leaving
`--room-bias` at its default 0.0 rather than carrying it into a later run, is
not triggered by a refutation. F11 did not fire. F6 fired in one cell and the
registration forbids reading that as the door rule refuted. **No sentence in the
repo `README.md` or `CLAIMS.md` moves on these verdicts, and none is proposed.**

Also unchanged and re-confirmed per cell, all six: `sel_deep` 0 on every row, so
the S-1 sentinel defect ran live in every cell and the deep-selection arm drew
from an empty pool throughout, constant across arms exactly as registered.
`max_area` 255 in every cell, the low byte of the `ROOM_UNKNOWN` sentinel.
`solutions` 0 in every cell, a compile-time 0 under this profile that must never
be cited as searched and found none. `room_cap_hits` 0 and
`room_edges_dropped` 0 in every cell. `death_kills` and `death_kill_roots` are
absent from every progress row of every cell, not zero, because the death arm is
off by absence.

---

## The baselines, asserted before any run 6 number was reported

`adjudicate.py.txt` re-derives runs 2 to 5 from their own committed receipts and
aborts before printing a single run 6 number if any of them misses the
registration's table. All twelve rows matched.

| run | n60 | lit `LEVEL-1` at 60 min | F1b at 60 min | depth at 60 min | fade / null and pan / non-null |
|---|---|---|---|---|---|
| run 2 | 30 | 8 | 2 | 4 (ordinal 25) | 26 / 10 |
| run 3 | 12 | 8 | 3 | 5 (ordinal 10) | 24 / 3 |
| run 4 | 13 | 9 | 3 | 6 (ordinal 10) | 38 / 5 |
| run 5 | 10 | 8 | 3 | 5 (ordinal 9) | 22 / 3 |

Run 4's and run 5's values also match their own committed
`run4_report.json` and `run5_report.json`, which is the independent check on the
re-derivation that the registration itself names. The three committed helper
scripts reproduce the registration's quoted output verbatim:

```
$ .venv/bin/python docs/receipts/zelda_l1/run6/f1b_60_own.py.txt
$ .venv/bin/python docs/receipts/zelda_l1/run6/deep60.py.txt
$ .venv/bin/python docs/receipts/zelda_l1/run6/dirxtab.py.txt
```

---

## How the primary was re-derived, independently of the cells' own reports

1. Every cell's `SHA256SUMS` verifies, and the listed set equals the present set:
   21 files in cell1, 20 in each of the others.
2. Each cell's `room_index.json` hashes to the value its own
   `rooms_frame_test.json` and its own `R6-N_report.json` record.
3. **The committed frame test was re-run from the ROM** against each cell's
   committed `room_index.json`, into a temp directory, and reproduced the
   committed `rooms_frame_test.json` exactly on `dungeon_ordinals`,
   `non_dungeon_ordinals`, `game_over_ordinals`, `overworld_ordinals`, the four
   count fields and both histograms, in all six cells. The frame test script is
   byte-identical across all six cells and to run 4's and run 5's copies, sha256
   `22a14d86a2eeafc359c1b10a4e0dbfb1c57b0161bb773d650e65cae131594b75`.
4. F1b was then computed from `room_index.json`'s `meta` bboxes over that
   re-derived lit ordinal set, by the same grouping `f1b_60_own.py.txt` applies
   to the baselines.
5. Only then were the six `R6-N_report.json` files opened. **All six agree** on
   the primary, on the lit ordinal count and on the depth secondary.
