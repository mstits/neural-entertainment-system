# The 2026-12-15 → 2026-12-18 review process, as a runbook

This document records how the current tree was audited and fixed, so the
next maintainer (human or agent) can repeat the method rather than
reinvent it. It was written after the waves it describes, from the
process's own receipts; it is a description of what was actually done,
including the parts that failed first.

## Shape of the process

Eight waves between 2026-12-15 and 2026-12-18 produced the current tree
(PR_DESCRIPTION.md §1: 183 files, +16,220/−1,805). Each wave had five
phases:

1. **Parallel static audits of subsystems.** Several auditors ran at
   once, each owning a disjoint subsystem (CPU fast path, PPU, mappers,
   solver/trainer integrity, savestate, tooling, GUI, evidence
   machinery). Disjoint scope was deliberate: two auditors on the same
   file produce duplicate findings and merge fights, not extra coverage.
2. **Adjudication in a single thread.** Findings were NOT acted on by
   the auditor that found them. They came back to one thread, which
   re-traced each candidate defect adversarially -- the goal being to
   kill the finding, not confirm it -- and returned CONFIRMED / REFUTED /
   UNVERIFIED. Adjudication in the same thread as the fixes is what kept
   a refuted finding from being quietly "fixed" anyway.
3. **File-disjoint batched fixers.** Confirmed findings were grouped by
   file (never by subsystem) and dispatched to fixers whose file sets
   did not overlap, so concurrent edits could not collide. One fixer
   owns one file for the whole wave; if two findings touch the same
   file they ride together in the same batch.
4. **Per-wave QA sweep.** No wave closed without all three:
   - every changed Python file passes `ast.parse`;
   - every changed Rust file passes brace/paren balance compared against
     `HEAD` (the delta, not absolute counts, so pre-existing imbalance
     does not mask a new one) plus a one-file `clang -c` syntax check
     for `cpu_asm.s`;
   - the claims/docs touched by the wave are re-read against the code.
   This sweep is a syntax gate only. It has never substituted for a
   compile, and must never be described as if it did.
5. **Wave report.** What was confirmed, what was refuted, what was
   deferred as oracle-gated. Refuted findings are part of the record.

The whole regime ran under a no-compile constraint (shared machine,
concurrent in-flight work): no compiling, no running project code, no
tests. Everything above is designed to be safe under that constraint.
The compile-and-test gate is downstream and MUST run before merge; the
tests authored statically are listed in PR_DESCRIPTION.md §3 and none of
them had executed anywhere at authoring time.

## Grounding rules (earned the hard way)

One early wave returned findings with citations to code that did not
exist at the cited location -- line numbers that were plausible, findings
that sounded right, no code behind them. The rules below exist because
of that wave, not in anticipation of it:

- **Every finding cites code actually read that session**, with
  file:line. If an auditor did not open the file in that session, the
  finding is not reportable; "I remember this from a previous pass" is
  not evidence.
- **Anything not directly verified says `UNVERIFIED` in so many words.**
  An unverified claim is allowed; an unverified claim dressed as a
  verified one is the cardinal failure.
- **Locate by symbol, not by line number.** Line numbers rot within a
  wave (concurrent fixers shift every file they touch); citations name
  the function and the code text, with line numbers as a convenience
  only. A finding whose only handle is "mapper19.rs:112" is not
  findable after the next fix lands.
- **Re-read at adjudication time.** The adjudicator re-reads the cited
  code before ruling. A citation that checks out is confirmed by the
  code, not by trust in the auditor.

## Claims-ledger discipline

- **Verdicts are never invented.** A result that has not been measured
  does not exist in CLAIMS.md, and an auditor does not get to upgrade
  "should now pass" into "passes."
- **Corrections land as dated addenda.** Existing CLAIMS.md text is
  never silently rewritten; a superseded figure gets a dated ADDENDUM
  entry naming what it supersedes (see CLAIMS.md ADDENDUM 2026-12-18 for
  the audit-wave example: purity counts corrected, two fidelity changes
  registered oracle-validated-pending).
- **Oracle-gated items are documented, not blind-fixed.** Where a defect
  can only be settled by a Mesen run, a hardware cross-check, or a live
  measurement, the fix is forbidden: the item goes into PR_DESCRIPTION
  §4 (explicitly NOT done) with what would settle it. Fixing blind
  converts a known open item into an unknown regression. Wave 2c's VRC
  IRQ fix is the worked example: the arithmetic was corrected and
  hand-verified statically, and the result was still filed as
  oracle-validated-pending rather than confirmed.
- **Dead code is still load-bearing evidence.** One audit was misled by
  dead code: a line encoding correct intent (`add w2, w7, #4` in the
  indexed-read path) had been dead since an earlier change, and an
  audit pattern-matched on the live surrounding code instead. The rule
  now: before concluding a behavior, check whether the code implementing
  it is actually reached -- grep the caller, trace the branch, don't
  infer from adjacency.

## What cannot be fixed statically

Classify every finding into one of three buckets before dispatching a
fixer. Bucket 3 findings are documentation work, not code work:

1. **Statically fixable** -- logic errors provable by reading: inverted
   conditions, missing resets, reward-shaping exploits with arithmetic
   you can hand-check, savestate fields appended at the wrong position.
2. **Compile/exec-gated** -- anything whose correctness needs the code to
   build and run: new tests (authored, labeled MUST-RUN, never
   executed), ASM handlers that must assemble, any "does it still
   replay byte-exact" question.
3. **Oracle-gated** -- correctness against ground truth this repo does
   not possess at review time: Mesen lockstep results, blargg
   test-ROM gauntlet runs, hardware cross-checks, live measured
   constants (the MMC3 A12 constant, DMC stall variance). These get a
   documented entry naming the oracle, never a guess.

## Failure modes actually hit (so you don't re-hit them)

- **Fabricated citations** (one wave) → the grounding rules above.
- **Audit misled by dead code** (indexed reads) → trace reachability
  before concluding behavior.
- **Stale line numbers** mid-wave → cite by symbol and code text.
- **Duplication across auditors** on overlapping scope → keep audit
  scopes file-disjoint.
- **Refuted findings resurfacing as "fixes"** → adjudicate and fix in
  separate threads, and make the refutation part of the wave record.
- **Syntax gate mistaken for a compile gate** → it is not; say so in
  every report that cites it.
- **Docs drifting from code they describe** → docs are in the QA sweep,
  same as code; ARCHITECTURE.md was re-read against the tree at wave
  end, and its stale savestate paragraph was the cheapest bug the wave
  fixed.

## Repeating the process (checklist)

1. Partition the tree into file-disjoint subsystem scopes; write the
   partition down.
2. Launch parallel auditors, one per scope, with the grounding rules in
   the brief and the requirement that every finding carries
   code-read-this-session citations and a bucket classification.
3. Adjudicate in one thread: re-trace adversarially, re-read the cited
   code, rule CONFIRMED / REFUTED / UNVERIFIED, and record the
   refutations.
4. Batch CONFIRMED findings by file into file-disjoint fixer groups;
   each fixer also updates the docs that describe its files.
5. Run the per-wave QA sweep (py parse, Rust balance vs HEAD, asm
   syntax check, docs re-read). Fix or bounce anything that fails.
6. Update the ledgers: CLAIMS.md via dated addendum only; PR_DESCRIPTION
   §3 (must-run tests) and §4 (oracle-gated open items) as the handoff.
7. Hand off with the compile/test gate explicitly downstream and every
   static-only artifact labeled as such.
