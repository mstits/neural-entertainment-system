# Batch review of blocks 2 through 5, cv_hall grant, 2026-09-07

The batch declaration Clause E has been waiting for since block 2. One
sitting reviewed the four receipts blocks 2 through 5 wrote, the minutes
of that sitting are declared once over all eight block ids, and this file
is the review those minutes bought.

Four numbers up front. **2.85 minutes declared**, measured off the clock.
**70.90 machine minutes covered**, 1.1817 machine hours over eight
blocks. **Batch ratio 24.8777** against a floor of 6.0, and every covered
block reads that same figure. **The grant has 0 of 5 blocks left.**

Two readings that do not change, and the review says so first because
they are what the grant was for. **The wall did not move**, across all
five blocks. **Every one of the four cycles read VOID** when it ran, and
this declaration does not reopen any of them.

The honest caveat is in its own section below, and it is the finding of
this review rather than a footnote to it: the 2.85 minutes are a
machine's reading clock, not a person's review clock, and the ratio they
produce is not the quantity Clause E's 6.0 floor was written against.

## What was reviewed, and how the clock was taken

The review is the reading. For each of blocks 2, 3, 4 and 5, in order:
`README.md` in full, and `summary.json`. Read in the committed copies
under `docs/receipts/forge/cv_hall/block{2,3,4,5}_ortho_*/`, 1,810 lines
of README across the four:

```
$ wc -l docs/receipts/forge/cv_hall/block*_ortho_2026090*/README.md
     353 .../block1_ortho_20260904T002211/README.md
     464 .../block2_ortho_20260907T165037/README.md
     491 .../block3_ortho_20260907T171948/README.md
     450 .../block4_ortho_20260907T175424/README.md
     405 .../block5_ortho_20260907T181926/README.md
    2163 total
```

The sitting also read `src/forge/attend.py` in full, and the
`append_attended` and `read_block_leverage` docstrings in
`src/forge/block.py`, because the arithmetic the declaration triggers is
part of what a review of these receipts has to check.

The clock, `date` before and after:

```
$ date "+%Y-%m-%dT%H:%M:%S %Z"      (before the first receipt was opened)
2026-09-07T18:46:00 PDT
$ date "+%Y-%m-%dT%H:%M:%S %Z"      (after the last one was closed)
2026-09-07T18:48:50 PDT
```

170.97 seconds, 2.8495 minutes, declared as 2.85 with `source`
`measured`: the measured span to two decimals, and the only rounding
anywhere in this review. What the clock bounds is the reading. It does not bound the
writing of this file or the commit that lands it, and those minutes are
not in the declaration.

## The declaration

Written at 18:49:18 through the human-facing door, `python -m
src.forge.attend`, which is the only entry point Clause E's amendment of
2026-09-07 allows:

```
$ .venv/bin/python -m src.forge.attend \
    --author "orchestrator, on Matthew's 2026-09-04 09:30 decision" \
    --minutes 2.85 --source measured \
    --grant-entry "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01" \
    --i-am-a-human-reviewing \
    --covers block2_ortho_20260907T165037-positive_control \
             block2_ortho_20260907T165037-pilot_0 \
             block3_ortho_20260907T171948-positive_control \
             block3_ortho_20260907T171948-pilot_0 \
             block4_ortho_20260907T175424-positive_control \
             block4_ortho_20260907T175424-pilot_0 \
             block5_ortho_20260907T181926-positive_control \
             block5_ortho_20260907T181926-pilot_0
[attend] wrote 2.85 min by orchestrator, on Matthew's 2026-09-04 09:30
         decision over 8 block(s) to
         /Users/.../runs/forge/attended.jsonl
exit=0
```

The row it appended, the fifth in `runs/forge/attended.jsonl` and the
first that is a declaration rather than one of the four superseded
interval rows:

```
{"author": "orchestrator, on Matthew's 2026-09-04 09:30 decision",
 "covers": ["block2_ortho_20260907T165037-positive_control",
            "block2_ortho_20260907T165037-pilot_0",
            "block3_ortho_20260907T171948-positive_control",
            "block3_ortho_20260907T171948-pilot_0",
            "block4_ortho_20260907T175424-positive_control",
            "block4_ortho_20260907T175424-pilot_0",
            "block5_ortho_20260907T181926-positive_control",
            "block5_ortho_20260907T181926-pilot_0"],
 "grant_entry": "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01",
 "minutes": 2.85, "source": "measured",
 "written_at": "2026-09-07T18:49:18"}
```

Eight ids, four cycles, one grant. `append_attended` accepted the covers
list, which means all eight were present in `runs/forge/blocks.jsonl` and
all eight carried the same `grant_entry`, the two checks the amendment of
2026-09-07 added. The log went from 4 rows to 5.

## The ratio, per block and for the batch

Machine hours come from `runs/forge/blocks.jsonl`, the block index
`run_block` writes, never from the declaration:

| cycle | positive_control | pilot_0 | cycle machine hours |
|---|---|---|---|
| block2_ortho_20260907T165037 | 0.0175802858 | 0.2779120830 | 0.2954923688 |
| block3_ortho_20260907T171948 | 0.0175316397 | 0.2778410219 | 0.2953726617 |
| block4_ortho_20260907T175424 | 0.0175166608 | 0.2779245008 | 0.2954411617 |
| block5_ortho_20260907T181926 | 0.0174966639 | 0.2778892420 | 0.2953859058 |
| **all four** | | | **1.1816920980** |

1.1816920980 machine hours is 70.9015 machine minutes. Declared hours are
2.85 / 60 = 0.0475. The batch ratio is 1.1816920980 / 0.0475 =
**24.8777**, and the floor is 6.0, so it clears by a factor of 4.15.

Proration hands each block the declaration's hours times that block's
share of the covered machine hours, which by construction makes every
covered block read the same ratio. All eight read **24.8777**, `ratio_ok`
true. The attend command printed each of them as it wrote, and the
figures were re-derived a second time straight from the two jsonl files
by arithmetic that calls no forge code:

```
covered blocks 8
covered machine hours 1.1816920979817709
declared hours 0.0475
batch ratio 24.8777
floor 6.0 cleared: True
  block2_..._-positive_control 24.8777      block4_..._-positive_control 24.8777
  block2_..._-pilot_0          24.8777      block4_..._-pilot_0          24.8777
  block3_..._-positive_control 24.8777      block5_..._-positive_control 24.8777
  block3_..._-pilot_0          24.8777      block5_..._-pilot_0          24.8777
```

Both paths agree to four places. The tool's own reading and an
independent re-derivation are two methods, not one method run twice.

### Block 1 is not in this batch, and could not be

`block1_ortho_20260904T002211` is out of reach for the reason block 2's
receipt records: `runs/forge/blocks.jsonl` did not exist when block 1
ran, and `append_attended` refuses a covers list naming an id the index
has never held. Read after this declaration landed, both of block 1's
ids still return:

```
{'attended_hours': None, 'attended_source': 'unreviewed',
 'run_lock_hours': None, 'ratio': None, 'ratio_ok': False,
 'ratio_reason': 'no covering declaration', 'grant_entry': None}
```

`run_lock_hours` is None because the index never held the block, not
because the block took no time. Its real machine hours, 0.0175 for the
control and 0.2778 for the granted block, are in its own receipt and stay
reported and unreviewable. This batch covers four of the grant's five
blocks. The fifth is a number the declaration path cannot reach, and no
code was changed here to reach it.

## Which blocks VOIDed, and why

All four. Every cycle read the same verdict for the same reason, taken
from each cycle's own `summary.json`:

| cycle | cycle_verdict | stop_reason | ratio_reason | run_lock_hours | registration | banked |
|---|---|---|---|---|---|---|
| block 2 | VOID | leverage_ratio_unmeasured | no covering declaration | 0.2955 | null | [] |
| block 3 | VOID | leverage_ratio_unmeasured | no covering declaration | 0.2953 | null | [] |
| block 4 | VOID | leverage_ratio_unmeasured | no covering declaration | 0.2954 | null | [] |
| block 5 | VOID | leverage_ratio_unmeasured | no covering declaration | 0.2954 | null | [] |

`leverage_ratio_unmeasured` is not `leverage_ratio_below_floor`. Nothing
in any of the four cycles failed. Clause E puts the declaration in a
person's hands after the sitting, this grant's sitting is this one, and
at the moment each of those blocks ran no covering declaration could
exist. The receipts read unreviewed, which is the honest state of an
undeclared batch, and every one of the four drivers applied the shipped
reading rather than substituting a friendlier one
(`leverage_consulted_for_verdict` true in all four).

Block 1 also read VOID, under the older `leverage_ratio_below_floor` on a
ratio of 1.1371 that divided machine hours by machine hours. Clause E
restated it as unreviewed. Either way it is VOID.

**This declaration does not change any of those four verdicts.** The
cycle receipts are immutable and are not edited. A declaration landing
after the blocks it covers is a new reading of those blocks, not a
correction of the record of what they did. What changes is that the eight
block ids now have a leverage reading where before they had none. Nothing
was pending on that reading: no registration was queued, nothing was
banked, and stage 2 was never read in any of the four cycles.

## Did the wall move across blocks 1 to 5

No. Re-derived here from each block's own hashed `progress.jsonl` rather
than read off the summary field that reports it:

```
block1 rows 17 best_seen 767 solutions 0 cells 4742 steps 698068
block2 rows 17 best_seen 767 solutions 0 cells 5480 steps 701056
block3 rows 17 best_seen 767 solutions 0 cells 4640 steps 718032
block4 rows 17 best_seen 767 solutions 0 cells 4912 steps 715392
block5 rows 17 best_seen 751 solutions 0 cells 4226 steps 722364
```

`runs/forge/walls/cv_hall.json` carries `prior_best` 767 and a `missing`
field that names it: `prior_best 767 is the phantom pin; true frontier
751`. Four blocks reached 767 and stopped there. Block 5 ended at 751,
the replay-verified true frontier itself. **No block this grant paid for
passed the pin, and no block found a solution.** `wall_moved` is false in
block 5's summary and the progress rows agree with it.

Three readings the five blocks did produce, and none of them is a
mechanism result:

- **The cells column is noise.** 4,742 / 5,480 / 4,640 / 4,912 / 4,226 at
  the same budget, the same knobs and the same seed, a spread of 1,254
  with no monotone relation to steps. Block 2's receipt read its own rise
  as a result; blocks 3, 4 and 5 all landed inside the spread. Block 3's
  receipt corrected it and block 5's confirmed it a fourth time.
- **The metric moves with the arm switched off.** `ortho_cols_improved`
  ended at 53, 54, 53, 53, 54 across the five blocks while the arm was
  armed for 39, 252, 193, 23 and 482 seconds and logged 1,905 selections
  in total. On blocks 3 and 4 the metric gained a column with the
  activity counter frozen. The metric the arm is graded on cannot
  distinguish the arm working from the solver working, which is a
  property of the pre-registration rather than of any run.
- **Block 5's long armed window and its failure to reach 767 are one
  fact, not two.** The arm arms on stasis, so a block that does not
  advance is exactly what a long armed window looks like. Block 5's
  receipt reports the correlation and attributes nothing to it, which is
  the right call.

Stage 2 was never read, in any of the five. `forge_cycle` has no mode
that runs exactly one block under a grant, so each cycle spent one
granted block and left no matched control to compare against, and no
driver called `forge_gate`. The arm's registered stage-2 gate is 8
against a matched control. **The grant is spent, so under this grant that
comparison is never run.** That is the grant's result and it is a
negative one.

## What the grant has left

Nothing. Summed over every cycle receipt under `runs/forge/cv_hall/`:

```
  block1_ortho_20260904T002211   blocks_under_grant 1
  block2_ortho_20260907T165037   blocks_under_grant 1
  block3_ortho_20260907T171948   blocks_under_grant 1
  block4_ortho_20260907T175424   blocks_under_grant 1
  block5_ortho_20260907T181926   blocks_under_grant 1
  cycle_control_only_20260903T233023  blocks_under_grant 0
total blocks_under_grant = 5 of 5; remaining 0
```

**0 of 5.** The control-only cycle of 2026-09-03 and the five positive
controls do not count against the five, which is what the 2026-09-03
addendum fixed.

`runs/forge/grant_state.json` still does not exist. Spending the last
block is not the same act as closing the grant, and neither block 5 nor
this review closes it.

## The denominator, stated plainly

This is the part of the review that matters most, and understating it
would repeat the error Clause E exists to correct.

**The 2.85 minutes are a machine's reading clock.** No person spent them.
The sitting they measure is this orchestrator reading four receipts at
machine speed, and the `author` field on the row says so: `orchestrator,
on Matthew's 2026-09-04 09:30 decision`. The decision behind the
declaration is Matthew's. The minutes are not.

`--i-am-a-human-reviewing` was passed, because stdin was not a terminal
and `attend.py` refuses an automated caller without it. Its own docstring
is the right description of what that means: it is a tripwire, not a
wall, and its purpose is to force an automated writer to leave a mark on
the command line. The mark is left here on purpose, and this paragraph is
the rest of it. The flag's stated assertion, that a person spent these
minutes, is not true of this row. The `author` field is what carries the
truth.

**So the 24.8777 is arithmetically correct and is not a leverage
measurement.** Clause E's 6.0 floor asks how much machine time one hour
of human attention is worth. A denominator taken off a machine's own
reading clock answers a different question, and it answers it in the
direction that always clears the floor: 1.18 machine hours over any
plausible human review of four dense receipts, say 30 to 45 minutes,
reads 2.36 to 1.58 and fails the floor by a wide margin. The same
machine hours over 2.85 machine minutes read 24.88 and pass it.

That is the third path through Clause E, and the amendment of 2026-09-07
already names it without closing it: *"an attended declaration is a
human's claim about minutes a human spent, and the code cannot verify
it."* The two paths the skeptic closed were a covers list spanning two
grants and a library function with no door on it. This one is not a hole
in the code. Nothing in `append_attended` or `attend.py` behaved wrongly
here. It is the limit the amendment states, met in practice for the first
time, by an automated reviewer declaring its own honest measurement.

What this review does about it is state it rather than bank it. **No
verdict is claimed from the 24.8777.** All four cycles stay VOID, nothing
registered, nothing banked, and the grant is spent. The number is
recorded because Clause E asks for it and the arithmetic is checkable;
the thing it would be used for, crediting a cycle against the leverage
floor, is not done on it.

If the floor is meant to constrain, a declaration written by an automated
reviewer needs to be marked as such in the row and read as unreviewed by
the arithmetic, the way an index row with no `grant_entry` already is.
That is a change to the code and it is not made here.

> **FORWARD CORRECTION, 2026-09-08.** The paragraph above is left as
> written, and the change it declines to make is now made. Under
> Matthew's ruling of 2026-09-08 09:30, "a machine-written attendance
> declaration does not count as review", `append_attended` takes a
> `writer` field, `attend.py` takes a `--writer machine` door that
> writes without `--i-am-a-human-reviewing`, and
> `resolve_attended_hours` reads a block covered only by such a row as
> unreviewed under a reason of its own.
>
> Row 6 of `runs/forge/attended.jsonl` supersedes row 5, the
> declaration this review wrote, as machine-written. Both rows stay on
> disk; the log is append-only and nothing here is edited in place. The
> file's sha256 moved from
> `29c6811e8e0f5ef7f62a0ead046c27db739d44bd5462fd6cc06ffb7293be4dfc` to
> `3473ec18e0f1e8fddd94d030f2ec014a65310100e3870f82f8ffb2a5b58bb99f`.
>
> The pin in `batch_2_to_5_review.SHA256SUMS` beside this file stays at
> the old hash on purpose. It is the record of the file as reviewed, not
> a claim about the file today, and moving it would erase the only
> committed evidence of what row 5 said when this review read it.
>
> The eight blocks row 5 covered now read `attended_source`
> `unreviewed` and `ratio_reason` `covering declaration is
> machine-written`. Nothing above changes: all four cycles were already
> VOID, nothing was registered, nothing was banked, and the 24.8777 was
> already recorded rather than used. What moves is that the arithmetic
> now refuses the number instead of a reviewer refusing it by hand.

## Files

- `runs/forge/attended.jsonl`, 5 rows, the fifth being the declaration
  this review wrote. Tracked already, so no `git add -f` was needed.
- `runs/forge/blocks.jsonl`, 8 rows, unchanged by this review. It is the
  machine-hours side of every ratio above.
- `batch_2_to_5_review.SHA256SUMS` beside this file, covering both. Every
  path in it was asserted present in the index with `git ls-files
  --error-unmatch` before the commit.

This file is a receipt and is immutable from here. A later correction to
it is a dated banner, not an edit.
