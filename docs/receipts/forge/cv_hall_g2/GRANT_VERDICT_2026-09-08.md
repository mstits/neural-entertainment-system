# Batch review and verdict, FORGE-GRANT-cv_hall-2026-09-08, read 2026-09-09

**MECHANISM_INDETERMINATE. `ortho` ranks first at an estimated gap of
3.07 percent of the reference arm's time-averaged coverage, and the 95
percent interval on that gap is [-8.39, +196.94] cells against a
pre-registered `delta_min` of 179.1 cells, so it straddles the floor and
the grant did not settle the question.** INDETERMINATE was the registered
modal outcome at an effect this size: the grant's own k = 2 arithmetic
puts it at 85.05 percent against FAIL 14.87 percent and VALIDATED 0.0789
percent at a true gap of 94.27 cells. This is a reportable outcome of the
grant and not a failure of it, in the entry's own words.

Four more numbers up front. **`sigma_pool` 109.2691 cells on 18 degrees
of freedom.** **20 of 20 blocks spent, 10 per arm.** **6.23 minutes of
batch review declared, measured off `date`.** **Every one of the 20
cycles read VOID when it ran, and this declaration does not reopen any of
them.**

The honest caveat is a section of its own below, because it is a finding
of this review rather than a footnote to it: the 6.23 minutes are a
machine's reading clock, not a person's review clock. The declaration is
written `writer: machine` under BL-5, every covered block still reads
unreviewed, and the leverage ratio the grant is judged on is still
unmeasured.

## The verdict, and the rule it was read under

Read with the landed `forge_gate` (`src/forge/loop.py:368`), which
dispatches to the registered interval rule at `src/forge/loop.py:313`
and thence to `src/forge/interval.py::interval_verdict`. Nothing here
reimplements the rule; the numbers below are its return value.

| quantity | value |
|---|---|
| arms in the pool | `baseline` (reference), `ortho` |
| n | 20 blocks, m = 10 per arm |
| argmax ranking on mean(S) | 1. `ortho` 3166.5117, 2. `baseline` 3072.2412 |
| `A_{n+1}` | `ortho` |
| D = mean(S_ortho) - mean(S_baseline) | 94.2705 cells |
| D as a share of the reference mean | +3.0685 percent |
| `sigma_pool` | 109.2691 cells |
| degrees of freedom, n - k | 18 |
| SE = `sigma_pool` * sqrt(1/10 + 1/10) | 48.8666 cells |
| t(0.975, 18) | 2.100922 |
| half-width | 102.6650 cells |
| 95 percent interval | [-8.3944, +196.9355] cells |
| the same interval as a share of the reference mean | [-0.2732, +6.4102] percent |
| `delta_min` | 179.1 cells |
| stage 1 / stage 2 / stage 3 | ARMED / MECHANISM_INDETERMINATE / PREMISE_STALE |
| **verdict** | **MECHANISM_INDETERMINATE** |

`baseline` is the grant's registered reference arm and is not tested
against itself. `gate_opener` never entered the pool, so there is no
third comparison to report; see "Why the pool was k = 2" below.

The command and its output, run from the repo root:

```
$ ./.venv/bin/python "/Volumes/backup 2026/agent-scratch/overnight-2026-09-08/verdict/analyse.py"
  ortho vs baseline
    D          = 94.2705 cells (+3.0685 percent of the reference mean)
    sigma_pool = 109.2691 on df 18 (k_arms 2, n_blocks 20)
    SE         = 48.8666  (= sigma_pool * sqrt(1/10 + 1/10))
    t_crit     = 2.100922   half_width = 102.6650
    95% CI     = [-8.3944, 196.9355] cells
               = [-0.2732, +6.4102] percent
    delta_min  = 179.1
    stage1=ARMED stage2=MECHANISM_INDETERMINATE stage3=PREMISE_STALE
    VERDICT    = MECHANISM_INDETERMINATE
```

### Two readings that make the non-result sharper

**The floor is not what produced it.** The interval's lower limit is
-8.3944 cells, below zero. At `delta_min = 0` the rule would still read
MECHANISM_INDETERMINATE, because the interval would still straddle. The
gap is not separated from the reference arm at all, let alone from a
one-sigma floor.

**The variance came in better than the design assumed, and it still was
not enough.** `sigma_prior` was 179.1 cells; the grant's own `sigma_pool`
measured on its own 20 blocks is 109.2691, so the realised half-width is
102.6650 rather than the designed 168.2754. The interval is 39 percent
narrower than the grant was sized for and the reading does not move.

## Why INDETERMINATE was the registered modal outcome

Re-derived here from the grant's own k = 2 parameters
(`sigma_prior` 179.1, m = 10, `delta_min` 179.1, t(0.975, 18)), and the
re-derivation reproduces the three figures the entry states, which is the
check that the arithmetic below is the grant's and not this review's:

```
design: SE=80.0960  t(0.975,18)=2.100922  half_width=168.2754
VALIDATED iff D_hat > 347.3754 cells; FAIL iff D_hat < 10.8246 cells
true null, D = 0      : FAIL  55.38%   INDETERMINATE  44.62%   VALIDATED   0.0007%
observed D = 94.2705  : FAIL  14.87%   INDETERMINATE  85.05%   VALIDATED   0.0789%

80% power VALIDATED point: 414.7858 cells = 13.0645 pct   (grant states 13.07)
80% power FAIL point     : -56.5858 cells = -1.7823 pct    (grant states -1.78)
null-arm FAIL rate       : 55.38 pct                       (grant states 55.4)
```

INDETERMINATE is the modal verdict for every true gap between 10.8246
cells (0.34 percent) and 347.3754 cells (10.94 percent). The observed
94.2705 cells sits inside that band, at 85.05 percent. At an exactly null
arm the modal verdict under the k = 2 fallback is FAIL at 55.38 percent,
not INDETERMINATE, and this review states that rather than rounding the
grant's k = 3 sentence about a 59.1 percent INDETERMINATE up to the pool
that actually ran.

## What the ranking does and does not buy

`ortho` is named best. The naming is not covered by the grant's error
bound at the gap it was named on.

The grant sizes the argmax on `m >= 4 ln((k-1)/delta) / d^2`. At k = 2,
m = 10, delta = 0.05 that resolves d = 1.094666 sigma = 196.0546 cells =
6.1751 percent of time-averaged coverage, which is the 6.18 percent the
entry states for the fallback. The estimated gap is 3.0685 percent, under
half of it. The 0.05 error probability is a guarantee about true gaps at
or above 6.18 percent; a run whose estimate lands at 3.07 percent is
below the regime where the guarantee applies. `ortho` is the better bet
of the two on this evidence and the grant did not buy the right to call
that naming reliable at delta = 0.05.

## The blocks, and how S was checked

Every block's `README.md` and its `cycle_receipt.json` were read. `S` was
then re-derived for all 20 by an independent path: the mean of `cells`
over that block's own committed `pilot_0/progress.jsonl`, never from the
receipt's `S` field and never from the receipt's own `S_grid`. All three
agree to four decimals in all 20 blocks, and the grid is the same 17
points in all 20:

```
distinct grid shapes: 1 -> (60, 120, 180, 240, 300, 360, 420, 480, 540,
                            600, 660, 720, 780, 840, 900, 960, 998)
grid == progress elapsed for every block: True
disagreements: 0
```

| arm | m | mean(S) | sd(S) |
|---|---|---|---|
| `baseline` | 10 | 3072.2412 | 110.6001 |
| `ortho` | 10 | 3166.5117 | 107.9217 |

`baseline`: 2866.7647, 3098.6471, 3056.2941, 3226.7059, 3221.7647,
3068.8824, 3119.7059, 3089.9412, 2944.7647, 3028.9412.

`ortho`: 3337.1176, 3055.3529, 3311.0588, 3172.3529, 3118.1176,
3076.9412, 3102.0, 3297.0588, 3071.5294, 3123.5882.

Every one of these 20 numbers matches the `S` in the corresponding
`README.md` and the `S` in the corresponding `cycle_receipt.json`.

Invariant across all 20 blocks, read off the receipts:

```
commit                : ['94b2094']
grant_entry           : ['CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08']
grant_allowed         : ['20']
root_before           : ['00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11']
root_after            : ['00a93d0aae5b27d23b8fb0ece35b3676561916a512a1d5882921bfe458437f11']
aborted               : ['False']
watchdog_trips        : ['0']
pc_caught             : ['True']
pc_trips              : ['1']
stop                  : ['budget']
cycle_verdict         : ['VOID']
stop_reason           : ['leverage_ratio_unmeasured']
frozen sha per arm:
  baseline : ['3e9a6c4526394f9cf5814f27e09542c197c73e56d906e4a7461ee6c7a6981bb1']
  ortho    : ['0b0ae4e265eaa872d5454ec5a7e5f314fb622e2b92e182b4a1c616f7e1959377']
```

Four things that reading buys. The root state hash is the grant's
`00a93d0aae5b27d2...` before and after every block, so no wrongful reset
banked an artifact and the "one wrongful reset ends the grant" clause was
never reached. The positive control caught its injection in all 20 cycles
and tripped its watchdog exactly once each, so the standing ruling's
precondition held for every block. The ceiling the block runner enforced
reads 20, not 21, which is the k = 2 fallback landed in code rather than
only in prose. And one frozen proposal sha per arm across all ten of its
blocks is the redundancy waiver of 2026-09-08 doing exactly what it said:
replicates, not four configurations wearing one arm's name.

### One README field is misleading and the receipt is right

Every block README prints `control caught: None`. The cycle receipt for
the same block reads `positive_control_block.positive_control.caught:
true` with `positive_control_watchdog_trips: 1`. The README line renders
the cycle-level `control_stop` field, which is null on a control that
caught and stopped cleanly, under a label that reads as the catch itself.
The control did catch in all 20. This is a rendering defect in the README
writer, it is recorded here rather than repaired in a landed receipt, and
no number in this verdict depends on the README line.

## The batch review declaration, and why it does not lift the ratio

The clock, `date` before the first receipt was opened and after the last
one was closed:

```
$ date -u +"%Y-%m-%dT%H:%M:%SZ"     (before)
2026-09-09T09:34:54Z
$ date -u +"%Y-%m-%dT%H:%M:%SZ"     (after)
2026-09-09T09:41:08Z
measured minutes = 6.23
```

The sitting read, in order: the grant entry `FORGE-GRANT-cv_hall-2026-09-08`
in `CLAIMS.md` in full including its 2026-09-08 addendum; the run record
under `docs/receipts/forge/cv_hall_g2/run_record/`; all 20 block READMEs
(260 lines total, 13 lines each); the `cycle_receipt.json` of all 20
blocks; `src/forge/interval.py` and the stage-2 dispatch in
`src/forge/loop.py`; the `baseline`, `ortho` and `gate_opener` entries in
`src/forge/registry.py`; `src/forge/attend.py` in full and the
`resolve_attended_hours` machine-writer branch in `src/forge/block.py`;
and the `gate_opener` smoke receipt under
`docs/receipts/forge/smoke/gate_opener_2026-09-08/`.

There is no `summary.json` under this grant. Grant 1's blocks each
carried one; grant 2's block directories carry `README.md`,
`CLAIMS_ENTRY.md`, `cycle_receipt.json`, `cycle_receipt_after_control.json`,
`PICKLES.sha256`, `pilot_0_plan.json`, `SHA256SUMS` and the two block
subdirectories, and no `summary.json`. The per-block file that carries
what grant 1's `summary.json` carried is `cycle_receipt.json`, and that is
the file this review read for all 20. The run-level `run_summary.json`
under `run_record/` was read as well.

The declaration, written through the human-facing entry point with the
machine door BL-5 provides:

```
$ ./.venv/bin/python -m src.forge.attend \
    --author "orchestrator, batch review of the twenty landed blocks of FORGE-GRANT-cv_hall-2026-09-08" \
    --minutes 6.23 --source measured --writer machine \
    --grant-entry "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-08" \
    --covers <all 40 block ids>
[attend] wrote 6.23 min by orchestrator, ... over 40 block(s) to
         /Users/stits/Documents/macos-emulation-and-training/runs/forge/attended.jsonl
           g2_block00_baseline_20260908T194500-pilot_0: run_lock 0.2778751489188936 h,
           attended None h, ratio None, ratio_ok False
```

The `covers` list names all 40 block ids the index holds for this grant,
20 pilot and 20 positive control, which is every block id under it and no
id under any other. `append_attended` accepted it, which is itself the
check that no id is a typo and that none belongs to another grant.

**The arithmetic and the reading disagree, and the reading is the one
that counts.** 5.907788 machine hours covered, 354.47 machine minutes,
over 6.23 declared minutes is a batch ratio of 56.8968 against a floor of
6.0. That number is not what any block reads. Because the row carries
`writer: machine`, `resolve_attended_hours`
(`src/forge/block.py:1203-1209`) drops it and every covered block reads:

```
{
  "block": "g2_block00_baseline_20260908T194500-pilot_0",
  "attended_hours": null,
  "attended_source": "unreviewed",
  "run_lock_hours": 0.2778751489188936,
  "ratio": null,
  "ratio_ok": false,
  "ratio_reason": "covering declaration is machine-written"
}
```

That is Matthew's ruling of 2026-09-08 09:30 working as written: a
machine-written attendance declaration does not count as review. What
this declaration changed is the reason string, from `no covering
declaration` to `covering declaration is machine-written`. The grant's
20 cycles stay VOID under `leverage_ratio_unmeasured`, and they would
stay VOID even if a person had declared these same minutes: 56.8968
clears the 6.0 floor easily, but every cycle receipt was written and its
verdict settled hours before any declaration existed, and Clause E is
explicit that a cycle meaning to register has to have its review declared
before its proposal loop ends. A declaration landing afterwards changes
the ratio a reader can compute and cannot change a verdict already
written. A human sitting that would meet the floor on this batch is
59.08 minutes or fewer; the grant's entry
quotes 62 minutes, computed from the predecessor's projected 6.20 machine
hours rather than the 5.907788 this grant actually spent.

Nothing in this file makes the leverage ratio measured. Reading it back
as measured would be the exact failure the ledger's own 2026-09-08 entry
records.

## Why the pool was k = 2, and the addendum that did not land

The grant's arm pool is k = 3 conditional on `gate_opener` arming on this
wall, with a stated fallback to k = 2 if it does not. It did not. The
smoke block outside the grant, receipted at
`docs/receipts/forge/smoke/gate_opener_2026-09-08/`, reads
`gate_armed_secs` 0 and `gate_admitted` 0 in all 17 progress rows, and
`src/forge/registry.py:305` still reads `status="K0-HALTED"`. The fallback
is therefore the right pool, and every figure this review used is the
fallback's own: 20 blocks, 10 per arm, n - k = 18, VALIDATED at 80 percent
power above 13.07 percent, FAIL below -1.78 percent, argmax resolving 6.18
percent at delta = 0.05.

**The dated addendum the grant required for that fallback is not in
`CLAIMS.md`.** The entry says the fallback "is landed as a dated addendum
to this entry before block 1 rather than run at a pool the entry does not
describe." `grep -n "gate_opener" CLAIMS.md` returns four lines, all
inside the original entry text at `:1400`, `:1407`, `:1662` and `:1691`,
and `grep -c "gate_opener_2026-09-08" CLAIMS.md` returns 0. The only
addendum under the entry is the redundancy and reboot one of 2026-09-08.

What that costs and what it does not. It does not make the pool
undescribed: the entry itself states the k = 2 fallback in full, the
smoke receipt is committed and dated, and the ceiling the runner enforced
reads 20 in every block plan and every receipt. No threshold in this
review was chosen after the fact. What is missing is the ledger's own
record that the fallback was taken. The closeout entry this review lands
under the grant in `CLAIMS.md` is that record, written at closeout
instead of before block 1, which is later than the entry asked for and
says so. No addendum is backdated and no threshold is restated.

## What this file does not do

It banks nothing. It registers no proposal, it moves no claim in
`README.md`, and it reopens none of the 20 VOID cycles. It does not lift
the `gate_opener` halt. It does not touch `runs/forge/grant_state.json`,
which is still absent, because no wrongful reset ever banked an artifact.
The grant is spent: 20 of 20 blocks, `blocks_launched: 20`, `exit:
grant_spent`, `exit_reason: "ceiling reached"`
(`docs/receipts/forge/cv_hall_g2/run_record/driver.log`).

## Files this review wrote

* `docs/receipts/forge/cv_hall_g2/GRANT_VERDICT_2026-09-08.md`, this file.
* `docs/receipts/forge/cv_hall_g2/GRANT_VERDICT_2026-09-08.SHA256SUMS`,
  pinning the two logs the declaration changed and the analysis it was
  read from.
* `docs/receipts/forge/cv_hall_g2/verdict_analysis/analyse.py` and
  `analysis.json`, the script that read the verdict off `forge_gate` and
  its output, so the table above can be re-derived rather than trusted.
* One appended row in `runs/forge/attended.jsonl`.
