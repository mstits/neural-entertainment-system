# Zelda Level 1, registered run 7: the status-overlay cell axis as a designed experiment

**F12 did not fire. F13 did not fire. F14 did not fire.** The mechanism the
whole registration rests on did fire: every deleted-arm cell's archive is far
below the kept-arm floor, 5,465, 7,640 and 8,047 cells against a floor of
24,173. The primary difference between the deleted and kept arms is **-1.33
screens** with a 95 percent confidence interval of **[-7.07, +4.40]**, and the
registered minimum detectable effect is **5.235315 screens**, so **the primary
says nothing about the axis and the registration said before the run that it
could not.**

The registration's own words for this outcome, written before any run 7
compute:

> **Neither F12 nor F13 not firing confirms the deletion.** F12 not firing says
> the interval did not exclude a one-screen effect, which at n = 3 on this
> spread is nearly always true.

and, on what the run was worth the box for:

> What it buys: the first within-condition sd on the `--room-bias 0.25` base
> with the axis deleted, the mechanism reading at a size where a 5x collapse
> cannot hide, and the primary at a size where only an effect above 5.24
> screens shows. What it does not buy is a verdict on the axis from the
> primary, and the registration says so before the run rather than after it.

**The primary was not degenerate in the sense that stops F12 being read**, but
it is degenerate in one arm: the deleted arm's three cells all read 3, so its
sd is exactly 0 and the registered handling of "exactly one arm sd 0" applies.
Welch's t is defined and used, and **the zero-variance arm is the deleted arm.**

Adjudicated by the committed `run7_report.py.txt`, copied to scratch and run
unchanged, into `adjudication.json`. It refused to start until it had parsed the
registration's addendum line fixing `--room-bias` at 0.25, re-derived runs 2 to
5 from their own committed receipts and read run 6's six cells, and asserted all
ten rows against section 14's table. 0 assertions failed.

```
$ python3 run7_report.py adjudicate docs/receipts/zelda_l1/run7 adjudication.json
addendum: {"room_bias": "0.25", "minimum_detectable_effect": 5.235315,
 "registration": "docs/receipts/zelda_l1/run7/PREREG_2026-09-09.md",
 "registration_sha256": "7b6a939e739662b9d96f42e828b3acb0fb67feb6230553fabe26b8da1bf6ea3a"}
kept    [7, 3, 3] mean 4.333333 sd 2.309401
deleted [3, 3, 3] mean 3.0 sd 0.0
difference deleted - kept = -1.333333
welch t=-1.000000 dof=2.000000 p=0.422650
ci95 = [-7.070204, 4.403537]  registered MDE = 5.235315
paired [-4, 0, 0] mean -1.333333
cells kept    [33669, 24173, 27905]
cells deleted [5465, 7640, 8047]
F12 NOT FIRED
F13 NOT FIRED
F14 NOT FIRED
status OK failed assertions 0
```

The script as run is `adjudicate.sh.txt`, and the copy it made of the committed
analysis script hashes to the committed file's own digest,
`09dbd32662cfbb6c5e462579a840ee75e9e93d994c82c323892c3aa282098b32`, printed by
the driver before anything else ran (`adjudicate.stdout.txt`, first block).

---

## The primary, all six cells

**F1b: distinct at-rest lit `LEVEL-1` screens at 60 minutes, by the run 4 frame
test.** For a 60-minute cell the end-of-run index is the 60-minute index, so no
`room_index_min60.json` snapshot exists and no ordinal's bbox can grow after the
mark.

| cell | position | arm | profile | seed | **F1b** | lit `LEVEL-1` ordinals | depth | `cells` | `one_way_door_kills` |
|---|---|---|---|---|---|---|---|---|---|
| R7-1 | 1 | `sig_kept` | run3 | 1234 | **7** | 32 | 11 | 33,669 | 35 |
| R7-2 | 2 | `sig_deleted` | run7 | 1234 | **3** | 9 | 6 | 5,465 | 54 |
| R7-3 | 3 | `sig_kept` | run3 | 5678 | **3** | 10 | 6 | 24,173 | 24 |
| R7-4 | 4 | `sig_deleted` | run7 | 5678 | **3** | 9 | 3 | 7,640 | 60 |
| R7-5 | 5 | `sig_kept` | run3 | 9012 | **3** | 8 | 3 | 27,905 | 16 |
| R7-6 | 6 | `sig_deleted` | run7 | 9012 | **3** | 8 | 3 | 8,047 | 79 |

| arm | cells | values | mean | sd |
|---|---|---|---|---|
| `sig_kept` | R7-1, R7-3, R7-5 | 7, 3, 3 | **4.333333** | **2.309401** |
| `sig_deleted` | R7-2, R7-4, R7-6 | 3, 3, 3 | **3.000000** | **0.000000** |

`--room-bias 0.25` on all six cells, 8 workers, `--max-steps 6000000`, no
archive resume. Every cell ran its full clock: 60 progress rows each, `elapsed_s`
3601 on the three kept-arm cells and 3600 on the three deleted-arm cells, and the
largest step count in the run is **5,709,528** (R7-5) against the registered
ceiling of 6,000,000. **No cell ended on the step ceiling, so no cell is void for
the comparison on that rule.**

One solver digest across all six cells,
`2fa736206da005971952551b829b6c7b3863d2097895d252d0f416cef68acbc5`, asserted by
the adjudication rather than assumed, which is limitation 14's requirement. One
profile digest per arm, `abe94813...57828e8` on the three kept cells and
`4ad2b96c...41c137d3` on the three deleted cells, each read back from that cell's
own `seed.txt`.

### The arm difference is one cell

| seed | `sig_kept` | `sig_deleted` | paired difference |
|---|---|---|---|
| 1234 | 7 | 3 | **-4** |
| 5678 | 3 | 3 | **0** |
| 9012 | 3 | 3 | **0** |

The whole arm contrast sits in one pair, and every other cell in the run reads
3. **R7-1 is an excursion in every dimension at once**, exactly as R6-2 was in
run 6: 44 rooms against 14 in all five other cells, 32 lit `LEVEL-1` ordinals
against 8 to 10, directed depth 11 against 3 to 6, 6 pan edges against 0
everywhere else, and 33,669 cells. It is one cell, r = 1 in its condition, and
the design cannot say whether that is the axis or the seed.

---

## The mechanism, which is what run 7 was for

**F14 is a floor test on `cells` at 60 minutes, and NOT FIRED here is the good
outcome: it means every deleted-arm cell fell below the kept-arm floor.**

| | kept arm | deleted arm |
|---|---|---|
| `cells` at 60 min | 33,669 / 24,173 / 27,905 | 5,465 / 7,640 / 8,047 |
| kept-arm floor | **24,173** | |
| below the floor | | all three |

Paired by seed, the live collapse the deletion bought:

| seed | kept `cells` | deleted `cells` | live ratio | that kept cell's own re-key factor |
|---|---|---|---|---|
| 1234 | 33,669 | 5,465 | **6.1608x** | 3.1796x |
| 5678 | 24,173 | 7,640 | **3.1640x** | 4.1620x |
| 9012 | 27,905 | 8,047 | **3.4678x** | 3.5693x |

The right-hand column is the registered secondary, `distinct keys / distinct
keys with sig zeroed`, computed from that cell's own `traces.pkl`. On the
deleted arm it reads exactly 1.00 with exactly one `sig` value, by construction,
and the script asserts it before reporting anything:

| cell | arm | distinct keys | with `sig` zeroed | factor | distinct `sig` values | `traces.pkl` sha256 |
|---|---|---|---|---|---|---|
| R7-1 | kept | 33,669 | 10,589 | **3.1796** | 16 | `f6143d5861c7f7999a46befe146499a7bbd53cacff9c7778f57b5b3d93959680` |
| R7-2 | deleted | 5,465 | 5,465 | **1.0000** | 1 | `04a702c4c168471a634ebb90d4a3ec5a2a0424f59c25b86bf3a6340e71c0865d` |
| R7-3 | kept | 24,173 | 5,808 | **4.1620** | 16 | `400c338cd2be200296b6c45b60517a96b4743af536b14b738d4c914995f9cb88` |
| R7-4 | deleted | 7,640 | 7,640 | **1.0000** | 1 | `0bc7759e6593257ac969135e5a1d7f2164c705dd081b7b12037b067121bd7ea2` |
| R7-5 | kept | 27,905 | 7,818 | **3.5693** | 16 | `48b9bd427f95d5b4eaec22318e2700930b05c108d3cc64c45131791723b42975` |
| R7-6 | deleted | 8,047 | 8,047 | **1.0000** | 1 | `c0404a7a611e30b355ffb3e4347836db34bbd5eb04bb5b1fe9e6bfde1196679a` |

**The registered expectation for this factor was "near 5" and it is not met.**
The registration wrote "Expected near 5", from the 5.01x measured on R6-1's
archive and the 5.93x measured on run 5's. Run 7's three kept-arm cells read
3.18, 4.16 and 3.57. The factor is a reported secondary and not a falsifier, so
nothing turns on the miss, but the number the registration expected and the
number it got are both stated here rather than only the second.

**The in-artifact proof the change was live**, asserted per cell before any
number was reported: `archive.stats.json`'s `key_config` reads `sig_arity` 4 and
`sig_sha` `262c5006` on R7-1, R7-3 and R7-5, and `sig_arity` 0 with `sig_sha`
`""` on R7-2, R7-4 and R7-6. `room_fp` reads `f2783324` on all six, and each
cell's `room_index.json` `config_sha` reads `f2783324`, so **the room identity
is the same on both arms and the ordinals mean what runs 1 to 6's meant.**

---

## The analysis, exactly as pre-declared

**1. Primary test, Welch's two-sample t, two-sided, alpha 0.05.**

```
diff = mean_deleted - mean_kept = 3.000000 - 4.333333 = -1.333333
SE   = sqrt(0.000000^2/3 + 2.309401^2/3) = 1.333333
t    = -1.333333 / 1.333333 = -1.000000
dof  = 2.000000     (Welch-Satterthwaite, driven to 2 by the zero-variance arm)
p    = 0.422650     (two-sided)
```

**2. Interval.** `t_{0.975, 2} = 4.302653`, half-width `4.302653 x 1.333333 =
5.736870`.

```
95 percent CI on mean_deleted - mean_kept = [-7.070204, +4.403537]
```

**3. Secondary, paired, one-sample t on the three per-seed differences.** It
cannot promote itself and does not.

```
d = [-4, 0, 0]   mean -1.333333   sd 2.309401   se 1.333333
t = -1.000000    dof 2            p = 0.422650
95 percent CI = [-7.070204, +4.403537]
```

The paired interval equals the Welch interval to every printed digit here, and
that is arithmetic rather than coincidence: the deleted arm has zero variance,
so the paired differences carry the whole kept-arm spread.

**4. The mechanism reading is tested on a floor, not a mean.** F14 above. No
p-value is computed for it.

**5. Everything else is reported, not tested.**

### The minimum effect, registered and realised

**Registered: 5.235315 screens.** That number was computed at finalisation from
run 6's three router-on cells (7, 3, 3), sd 2.309401, assuming equal variances
and Welch dof `2(n-1) = 4`, `t_{0.975,4} = 2.776445`, `SE = 2.309401 x
sqrt(2/3) = 1.885618`.

**Realised: 5.736870 screens**, the half-width of the interval this run actually
produced. It is **wider** than the registered figure even though the realised SE
(1.333333) is smaller than the registered one (1.885618), because the deleted
arm's zero variance drops Welch's dof from 4 to 2 and the t quantile rises from
2.776445 to 4.302653. Run 7, like run 6, resolved less than it was sized to
resolve. Limitation 2 governs the reading, in its registered words:

> **n = 3 per arm resolves 5.235315 screens on the router-on spread run 7
> inherits.** Nothing will be reported as "the axis helps" or "the axis does
> nothing" below that width.

The observed difference is 1.333333 screens in magnitude, well inside both the
registered and the realised width, so **nothing is reported either way.**

---

## Limitation 1's load test: NOT CONTAMINATED

Computed across the six committed `loadavg_timeline.txt` files by
`load_test_limitation_1.py.txt`, which uses run 6's reader, run 6's arithmetic
and run 6's two constants unchanged, with run 7's arms substituted. Each cell's
own `R7-N_report.json` `loadavg_1min` block was cross-checked against the same
file and all six agree.

| cell | arm | samples | mean 1-min | min | max | mean launch to exit |
|---|---|---|---|---|---|---|
| R7-1 | kept | 16 | 6.7250 | 1.46 | 9.13 | 7.1729 |
| R7-2 | deleted | 16 | 7.6450 | 6.06 | 8.91 | 7.8371 |
| R7-3 | kept | 16 | 7.5081 | 6.06 | 8.69 | 7.7050 |
| R7-4 | deleted | 16 | 7.5806 | 6.20 | 8.90 | 7.7114 |
| R7-5 | kept | 16 | 7.3725 | 5.29 | 9.54 | 7.5386 |
| R7-6 | deleted | 16 | 9.5056 | 6.55 | **16.45** | 9.8736 |

| arm | mean of cell means | launch to exit |
|---|---|---|
| `sig_kept` | 7.2019 | 7.4722 |
| `sig_deleted` | 8.2437 | 8.4740 |

The registered wording, and the reading against it:

> If the two arms' mean 1-minute load averages differ by more than 2.0, or if
> any cell records an excursion like run 5's minute-100 spike to 39.80, the
> comparison is reported as contaminated and the affected cell is re-run.

* **Arm mean gap: 1.0418** on all lines and **1.0018** launch to exit, both
  under the 2.0 limit. Run 6's own gap was 0.4531, so run 7's arms are further
  apart on load than run 6's were, and still inside the registered limit by
  roughly a factor of two.
* **No excursion.** The highest single 1-minute reading in the whole run is
  **16.45**, in R7-6, against the 39.80 threshold. That is higher than run 6's
  worst reading of 13.43 and it is stated rather than rounded away.
* **Verdict: NOT CONTAMINATED. No cell is re-run.**

The gap runs the same direction as the arm difference would need to run to
explain it away, since the deleted arm carried the higher load and read the
lower primary, but the gap is 1.04 against a limit of 2.0 and the registered
rule is the rule. It is noted, not used.

---

## The falsifiers, by their registered wording

| | verdict |
|---|---|
| **F1**, the room graph stops growing | **FIRED in all six cells** |
| **F2**, identity fragments | NOT FIRED in any cell |
| **F3**, identity collapses | NOT FIRED in any cell |
| **F4**, the graph is a line | NOT FIRED in any cell |
| **F5**, a candidate fails its checklist | NOT FIRED in any cell |
| **F6**, the door rule costs dungeon rooms | NOT FIRED in any cell |
| **F6b** | does not apply, the death arm is off in every cell |
| **F7** | retired per section 12, no successor registered |
| **F8**, **F9** | do not apply, both read the death arm at 120 minutes |
| **F1b** | stands, and is run 7's primary |
| **F10**, **F11** | **not read on run 7**, their verdict is inherited as `--room-bias 0.25` |
| **F12**, the deletion is refuted for this target | **NOT FIRED** |
| **F13**, the deletion is not credited | **NOT FIRED** |
| **F14**, the mechanism did not fire | **NOT FIRED** |

F1 to F6 are read per cell by `falsifiers_f1_to_f6.py.txt`, on run 6's reader
and run 6's constants. F12, F13 and F14 are read by the committed
`run7_report.py.txt`.

**F1 fired in all six cells**, which section 13 pre-ruled harmless and section
14 carries. Longest flat run of unchanged `rooms` while `steps` rises, per cell,
against the threshold of 15 consecutive 60 s samples:

| cell | R7-1 | R7-2 | R7-3 | R7-4 | R7-5 | R7-6 |
|---|---|---|---|---|---|---|
| longest flat run | 19 | 25 | 31 | 26 | 48 | **59** |

Read from the progress rows, not from the progress line's `rooms_flat_windows`
field, which is a running streak counter that resets and whose final value is
the trailing streak rather than the longest.

**F6 fired in no cell**, which is a change from run 6 where R6-1 fired it. Lit
`LEVEL-1` ordinals at the 60-minute mark: 32, 9, 10, 9, 8, 8, against run 2's 8.
The two cells at the margin, R7-5 and R7-6, read exactly 8 and the test is
strictly-fewer, so neither fires. **The one-way door rule is not refuted by any
cell of run 7.**

**F10 and F11, in the registration's words:**

> **F10 and F11 are not read on run 7.** They are the router's falsifiers, run 6
> read them, and run 7 inherits their verdict as `--room-bias 0.25`. Nothing in
> run 7 may be cited as evidence about the router.

**F12, in full.** The registered wording:

> If the 95 percent confidence interval on `mean_deleted - mean_kept` in the
> primary has an **upper bound strictly below +1.0 screens**, deleting the axis
> is **refuted for this target** on a 60-minute clock at `--room-bias 0.25`,
> reported as refuted, and the four entries stay in every later profile.

The interval is `[-7.070204, +4.403537]`. Its upper bound is **+4.40**, not
strictly below +1.0, so the interval does not exclude a positive effect of at
least one screen. **The deletion is not refuted for this target.** That is not a
finding in the deletion's favour. It is the design's resolution limit, which the
registration computed and published before the run, and which it called "close
to unfireable" at the registered sd in the same breath.

**F13, in full.** The registered wording:

> If **any** deleted-arm cell reads **fewer** primary screens than **every**
> kept-arm cell, `min(deleted) < min(kept)`, the deletion is **not credited**
> for whatever the arm means show, reported as "the deleted arm's worst cell is
> below the kept-arm floor", all six values printed.

`min(deleted) = 3` and `min(kept) = 3`. The deleted arm's worst cell is **not**
below the kept-arm floor, it is level with it, so **the deletion is not denied
credit by F13.** All six values: kept 7, 3, 3 and deleted 3, 3, 3. F13 is a
floor test, not a credit, and there is no favourable primary here for it to have
overridden.

**F14, in full.** The registered wording:

> If **any** deleted-arm cell's `cells` at 60 minutes is **not below**
> `min(cells)` over the three kept-arm cells, the archive did not collapse live
> as the two measured factors said it would. That cell is reported as "mechanism
> absent", its `archive.stats.json` `key_config` is printed, and the primary
> comparison is reported **with F14 fired beside it** and with no credit or
> refutation claimed for the axis, because a change whose mechanism did not fire
> has not been tested.

The kept-arm floor is **24,173**. The three deleted-arm cells read **5,465**,
**7,640** and **8,047**, all below it, by factors of 4.42, 3.16 and 3.00.
**No cell is mechanism-absent, F14 does not fire, and the primary comparison is
therefore reported without an F14 flag beside it.** The change's mechanism fired
in every cell it was supposed to fire in. The registration called F14 "the
reading run 7 is most likely to produce something from", and it did: **the
mechanism is confirmed live and the axis is still untested by the primary.**

---

## The within-condition sds this target has measured

| order | condition | cells | values | sd | receipt |
|---|---|---|---|---|---|
| 1 | door, `--room-bias 0.0`, sig kept, 60 min | R6-1, R6-3, R6-5 | 2, 3, 4 | **1.000000** | `run6/adjudication.json` |
| 2 | door, `--room-bias 0.25`, sig kept, 60 min | R6-2, R6-4, R6-6 | 7, 3, 3 | **2.309401** | `run6/adjudication.json` |
| 3 | door, `--room-bias 0.25`, sig kept, 60 min | R7-1, R7-3, R7-5 | 7, 3, 3 | **2.309401** | `run7/adjudication.json` |
| 4 | door, `--room-bias 0.25`, sig deleted, 60 min | R7-2, R7-4, R7-6 | 3, 3, 3 | **0.000000** | `run7/adjudication.json` |

**The second within-condition sd this target has measured on the
`--room-bias 0.25` base with the axis kept is 2.309401**, row 3, from R7-1, R7-3
and R7-5. The first, row 2, is 2.309401. They agree to every digit, and they
agree for the plainest possible reason: the two arms produced the same three
primary values in the same seed order. **The prior the registered minimum
detectable effect was computed from has now been measured twice on this target
and has not moved.** Run 7 did not register a replicate of run 6 and does not
claim one, its design row reading "one run per cell, a seventh cell is a seventh
registration"; the kept arm simply sits in the condition run 6's router-on arm
sat in, and the second reading is free.

**The first within-condition sd on the `--room-bias 0.25` base with the axis
deleted is 0.000000**, row 4, which is the reading the registration named as one
of the three things run 7 was worth the box for. It is stated with its size:
three cells at n = 3 all landing on 3 is an sd of 0 in this sample, not evidence
that the condition has no variance. Run 7's own pooled sd across the two arms is
**1.632993**, against run 6's 1.779513.

---

## The kept arm reproduced run 6's router-on arm, cell for cell

This is not a registered test and no verdict rides on it. It is stated because
the two conditions are identical on every registered knob and the comparison is
free.

| | R6-2 / R7-1 (seed 1234) | R6-4 / R7-3 (seed 5678) | R6-6 / R7-5 (seed 9012) |
|---|---|---|---|
| F1b | 7 / **7** | 3 / **3** | 3 / **3** |
| F1b screen points | identical set | identical set | identical set |
| lit `LEVEL-1` ordinals | 32 / **32** | 10 / **10** | 8 / **8** |
| depth | 11 / **11** | 6 / **6** | 3 / **3** |
| `rooms` | 44 / **44** | 14 / **14** | 14 / **14** |
| `cells` | 34,259 / 33,669 | 24,053 / 24,173 | 27,861 / 27,905 |
| `steps` | 5,592,032 / 5,445,184 | not compared | not compared |

Same profile (`configs/zelda_l1_roomgraph_run3.yaml`), same `--room-bias 0.25`,
same seeds, same 60-minute clock, same 8 workers, same step ceiling, same root.
The solver's bytes differ by one comment block between the two runs
(`dbbe4a2c...` and `2fa73620...`) and `ast.parse` of the two sources is
identical, which correction 2 of the registration establishes.

**What reproduced is the metric, not the run.** `cells` and `steps` differ in
every pair, so the two runs did not execute the same search; eight workers on a
wall clock do not. The primary, the lit ordinal set, the depth and the room count
came out the same anyway, in all three pairs. That is a stronger statement about
F1b's stability on this target than anything run 7 was registered to produce.

---

## The registered cost did not appear

The registration stated the risk of deleting the axis in advance:

> Without it, a state that holds the key and a state that does not, at the same
> `(sect, psig, area, y_band, gx)`, are one cell, and the archive keeps the one
> with the better score and, on a tie, fewer steps. If a route past the
> 60-minute frontier needs the key, the deleted arm can lose it by domination.

Read per cell from the frame test's `inventory_histogram`, exemplars carrying a
key:

| cell | R7-1 | R7-2 | R7-3 | R7-4 | R7-5 | R7-6 |
|---|---|---|---|---|---|---|
| arm | kept | deleted | kept | deleted | kept | deleted |
| exemplars with a key | 2 of 39 | 0 of 10 | 0 of 12 | **2 of 12** | 0 of 11 | **2 of 10** |

**Two of the three deleted-arm cells carry a key-bearing exemplar and only one of
the three kept-arm cells does.** No cell of either arm shows the key being lost
by domination on this clock. This is reported and is not a falsifier of the
primary, per limitation 6.

---

## What run 7 establishes, and what it does not

**It establishes that the mechanism is real and lives at the size the argument
needed.** Deleting the four `state_sig` entries cut the live archive by 6.16x,
3.16x and 3.47x on the three seeds, and F14 confirms every deleted-arm cell
below the kept-arm floor. The registration's case for choosing BL-8 over four
other candidates was an archive lever measured off-line at 5.01x and 5.93x; the
lever measured live, in the run, is 3.16x to 6.16x. The direction and the order
of magnitude hold. The precise factor does not: the kept-arm cells' own re-key
factor reads 3.18 to 4.16 against a registered expectation of "near 5".

**It does not settle the axis.** The primary difference is -1.33 screens against
a registered minimum detectable effect of 5.24 and a realised half-width of 5.74.
Five of the six cells read 3. F12 cannot fire on this spread and did not, F13
came level rather than below and did not, and the registration wrote both
outcomes down before the run. **The axis is neither credited nor refuted, and the
four `state_sig` entries stay where they are until something with more resolution
says otherwise.**

**A smaller archive did not buy more screens.** The deleted arm searched with 3
to 6 times fewer cells and reached the same three screens in every cell. On this
target, at this clock, at this bias, the duplicate load the axis creates was not
the binding constraint on the primary. That is a statement about 60 minutes on
Level 1 and not about the archive design.

Also unchanged and re-confirmed per cell, all six: `sel_deep` 0 on every row, so
the S-1 sentinel defect ran live in every cell and the deep-selection arm drew
from an empty pool throughout, constant across arms exactly as registered.
`max_area` 255 in every cell, the low byte of the `ROOM_UNKNOWN` sentinel.
`solutions` 0 in every cell, a compile-time 0 under both profiles that must
never be cited as searched and found none. `room_cap_hits` 0 and
`room_edges_dropped` 0 in every cell. `death_kills` and `death_kill_roots` are
absent from every progress row of every cell, not zero, because the death arm is
off by absence.

**Direction scarcity, unchanged.** `edges_pan` per cell: R7-1 **6**, and **0** in
the other five. Five of six cells recorded zero pan edges in a full hour while
running at `--room-bias 0.25`, so in those five the router routed on a direction
signal that did not exist, on both arms equally. In every cell, as in every
registered run before it, **every null-direction edge is a fade edge and every
pan edge carries a direction** (`falsifiers_f1_to_f6.json`, `dir_cross_tab`).

**S-8's near-side share proxy**, `route_macros_injected / router_picks`, defined
on all six cells because the router is on in all six: 1.1653, 1.1613, 1.1618,
1.1624, 1.1587, 1.1625. All six land in the `>= 0.5` band, whose registered
reading is that the near test is not the binding constraint. Run 6's three
router-on cells read 1.1651, 1.1614 and 1.1586. Reported, not tested.

**No claim moves.** Section 14's ledger line is EXHIBITION and it registers that
no claim moves. In the registration's own closing words: "No claim moves, and no
sentence in the repo `README.md` or `CLAIMS.md` is proposed to move on anything
registered here." F12 did not fire, so its registered consequence, reporting the
deletion refuted and keeping the four entries on the strength of a refutation, is
not triggered. F13 did not fire. F14 did not fire, so no cell is reported
mechanism-absent. **No sentence in the repo `README.md` or `CLAIMS.md` moves on
these verdicts, and none is proposed.**

---

## The baselines, asserted before any run 7 number was reported

`run7_report.py.txt` re-derives runs 2 to 5 from their own committed receipts,
reads run 6's six cells from their own committed reports, and aborts before
printing a single run 7 number if any of the ten misses section 14's table. All
ten rows matched.

| run or cell | lit `LEVEL-1` at 60 min | F1b at 60 min | depth at 60 min | `cells` at 60 min |
|---|---|---|---|---|
| run 2 | 8 | 2 | 4 (ordinal 25) | not comparable |
| run 3 | 8 | 3 | 5 (ordinal 10) | 28,737 |
| run 4 | 9 | 3 | 6 (ordinal 10) | 23,358 |
| run 5 | 8 | 3 | 5 (ordinal 9) | 22,782 |
| R6-1 | 7 | 2 | 4 | 28,614 |
| R6-2 | 32 | 7 | 11 | 34,259 |
| R6-3 | 9 | 3 | 5 | 25,543 |
| R6-4 | 10 | 3 | 6 | 24,053 |
| R6-5 | 13 | 4 | 5 | 26,874 |
| R6-6 | 8 | 3 | 3 | 27,861 |

Run 4's and run 5's values also match their own committed `run4_report.json` and
`run5_report.json`, which is the independent check on the re-derivation that the
registration names.

---

## How the primary was re-derived, independently of the cells' own reports

1. **Every cell's `SHA256SUMS` verifies and the listed set equals the present
   set**, 22 files listed and 22 present in each of the six cells.

   ```
   $ cd docs/receipts/zelda_l1/run7/cell1 && shasum -a 256 -c SHA256SUMS
   ... 22 of 22 OK
   ```

2. Each cell's `room_index.json` hashes to the value its own
   `rooms_frame_test.json` records in `index_sha256` and its own
   `R7-N_report.json` records in `room_index_sha256`.

3. **The committed frame test was re-run from the ROM, twice per cell.** The
   frame test script is byte-identical across all six cells and to run 4's, run
   5's and run 6's copies, sha256
   `22a14d86a2eeafc359c1b10a4e0dbfb1c57b0161bb773d650e65cae131594b75`. The ROM
   is `89232edf4f9b52e3cb872094bc78973de080befca2ddea893b6e936066514d4e` and the
   root state is
   `528dfbfdbd355980c1f7a2b2466b199cba41ba7539208ff29ee621ad83bc24f0`, both the
   digests section 14 registers.

   * **Pass A**, on each cell's **committed** `room_index.json`: all 22 output
     fields equal the committed `rooms_frame_test.json` except `index`, which
     the script writes as the path it was handed. Six of six.
   * **Pass B**, on the scratch run directory's `room_index.json`, the path the
     cell's own `analyze.sh` used: **byte-identical** to the committed
     `rooms_frame_test.json`. Six of six.

   Recorded in `frame_test_rerun_from_rom.json` and
   `frame_test_rerun_from_rom.stdout.txt`.

4. **The sig-collapse factor was re-derived by a different program.** The
   committed `key_collapse_probe.py.txt` is not the code inside
   `run7_report.py.txt`; it is the stdlib probe the registration used to argue
   for BL-8 in the first place. Run on all six cells' `traces.pkl`, it
   reproduces every distinct-key count, every zeroed count and every
   `traces.pkl` sha256 the cell reports carry. Output in
   `collapse_probe_rerun.txt`.

5. Only then were the six `R7-N_report.json` files opened for the arm
   comparison. **All six agree** on the primary, on the lit ordinal count and on
   the depth secondary.

---

## Files in this directory

| file | what it is |
|---|---|
| `PREREG_2026-09-09.md` | the registration, section 14, sha256 `7b6a939e739662b9d96f42e828b3acb0fb67feb6230553fabe26b8da1bf6ea3a` |
| `run7_report.py.txt` | the analysis script, committed before any run 7 compute, run unchanged |
| `key_collapse_probe.py.txt`, `nt_pages_probe.py.txt`, `nt1_onset.py.txt` | the registration's three stdlib probes |
| `adjudicate.sh.txt` | the run-level adjudication driver, as run |
| `adjudication.json`, `adjudication.stdout.txt` | the run-level report and the script's output |
| `frame_test_rerun_from_rom.py.txt` and its `.json` / `.stdout.txt` | the frame test re-run from the ROM, both passes, per cell |
| `load_test_limitation_1.py.txt` and its `.json` / `.stdout.txt` | limitation 1's load test across the six timelines |
| `falsifiers_f1_to_f6.py.txt` and its `.json` / `.stdout.txt` | F1 to F6 read per cell |
| `collapse_probe_rerun.txt` | the sig collapse re-derived by the other committed probe |
| `adjudicate.stdout.txt` | the driver's whole output, in order |
| `cell1` to `cell6` | the six cells' receipts, each with its own `SHA256SUMS` |
| `SHA256SUMS` | this directory's manifest, in run 6's shape: the top-level files plus each cell's own `SHA256SUMS` |
