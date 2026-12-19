# T1 productization: stall watchdog → diagnosis bundle → agent dispatch

Date: 2026-12-17. Status: proposal + implementation, default-off.

## The gap this closes

`README.md` names T1 as "scheduled, not shipped": the productized form of
the diagnosis-dispatch loop -- stall watchdog fires, a self-contained
diagnosis bundle is emitted, and an agent (or an operator) classifies the
wall and relaunches -- exists today only as three disconnected pieces:

1. `update_stall` (`scripts/go_explore_solve.py:3465`) bumps
   `flat_windows` and the 60 s progress line writes a stderr STALL
   WARNING. Nothing downstream consumes it.
2. `scripts/stall_discriminator.py` measures DYING vs
   SURVIVING-AND-STUCK -- but only when a human remembers to run it.
3. `src/training/wall_taxonomy.py` classifies a stalled run from
   telemetry -- but is deliberately RUNTIME-INERT (the `GATED` verdict was
   struck by two falsification receipts), so its verdicts are an offline
   instrument, exactly what a bundle should carry and nothing a loop
   should act on.

This proposal ships the wiring between them without overriding any of the
deliberate decisions above.

## Design

### 1. The bundle (`src/training/diagnosis_bundle.py`, new, pure)

One function, `build_bundle(run_dir, profile_path=None, *, tail_lines=40)`
returning a JSON-able dict. Pure: reads files, computes nothing that
steps an emulator, imports nothing from the solver module. Sections:

- `identity`: run dir, profile path, first/last progress timestamp,
  elapsed, ROM and profile sha when the manifest carries them.
- `stall_evidence`: the flat-window series reconstructed from the
  progress lines (`stall_flat_windows`), the current value, cells/step/sps
  series tails, frontier position (`max_area`, `max_gx_in_max_area`,
  `max_sect`), `solutions`.
- `coverage`: `c_local`, `c_local_band` and their deltas when the line
  carries them (MISSING_TELEMETRY entry #1 -- never back-filled, carried
  verbatim).
- `taxonomy`: `telemetry_from_paths(progress_path, archive_path=…)` fed
  to `gated_wall_verdict`, included WITH its `CALIBRATION_TAG` and with
  any abstention verbatim. The bundle is an offline instrument, so the
  struck-classification rules apply to it in full: an `INDETERMINATE`
  verdict is transmitted as `INDETERMINATE`, never resolved downstream.
- `discriminator`: the exact command line that runs
  `scripts/stall_discriminator.py` for this profile, and -- when a
  previously-run verdict file exists -- its parsed output.
- `candidate_arms`: the static, versioned table of shipped arms
  (inversion, coverage recipes, ortho, barren filter, hold macros, door /
  kill-key / time-bins, lock objective), each with its flag names, its
  arming precondition expressed over bundle telemetry, and whether that
  precondition is MET / UNMEASURED / NOT MET for this run. Advisory
  only -- see "What the bundle deliberately does not do".
- `receipt_pointers`: the run's own receipts directory and the three
  dispatch receipts cited by `wall_taxonomy`, so an agent reading the
  bundle reads the falsifications too.

### 2. Solver wiring (default-off, byte-identity preserved)

New flag `--diagnose-bundle-dir DIR` (absent by default). When the stall
watchdog's `flat_windows` crosses `--diagnose-bundle-at` (default 3, i.e.
3 flat minutes -- one past the existing 2-minute warning), the solver
writes `DIR/bundle_<elapsed>.json` once per stall episode (a latch, the
`StallNotifier` pattern: re-armed only when the frontier actually moves)
and fires a best-effort `notify_macos` notification naming the bundle
path.

When the flag is absent, nothing is written, nothing is imported at
run time beyond the existing module set, and the progress line is
byte-identical to today's. The bundle is written AFTER the progress line
that tripped it, from the same `now` reading, so a receipt can always
pair the two.

### 3. Dispatch (`scripts/diagnose_stall.py`, new CLI, + `make diagnose`)

`python scripts/diagnose_stall.py --run runs/<dir>` prints the bundle as
an agent-ready markdown brief: verdict, evidence, the arm table, the
falsification receipts, and the two questions T1 exists to answer (is
this DYING or SURVIVING-AND-STUCK; which armed-if-armed arm is licensed
by the telemetry). It dispatches to a human or an agent; it does not run
one. `make diagnose RUN=<dir>` wraps it.

## What the bundle deliberately does not do

- It does not arm anything. Self-arming remains gated per the standing
  invariant (no arm joins T0 without default-off byte-identity plus its
  own validation gate); the heuristic-inversion arm keeps its existing
  self-arming path untouched.
- It does not resolve `INDETERMINATE`. After two falsification receipts
  there is no constant left that separates a stuck run from one about to
  finish (the 8-4 lesson); the bundle carries the abstention and the
  evidence, and the deciding reader is the agent/human T1 names.
- It does not import the solver module, so a bundle can be built for a
  dead run directory long after the process is gone.

## Validation gates

- Unit tests over synthetic progress.jsonl / archive summaries: bundle
  section presence, stall latch semantics, arm-table preconditions
  (MET/UNMEASURED/NOT MEASURED computed from injected telemetry),
  abstention passthrough.
- Default-off byte-identity: a solver run with no `--diagnose-bundle-dir`
  produces a progress line and stderr stream identical to the pre-change
  build (asserted by the existing progress-line golden tests staying
  untouched).

## Implementation addendum (2026-12-17, same day -- what shipped vs. what is
written above)

The proposal above was written before the implementation landed; four
details drifted. Recorded here rather than silently edited, per the
ledger discipline (a reader reconciling a receipt against this document
should not have to diff the code to learn which sections exist):

1. **`coverage` is not its own section.** `c_local`, `c_local_band` and
   `c_local_delta` are carried -- verbatim, MISSING_TELEMETRY respected --
   but inside `stall_evidence` (stall_series emits them alongside the
   flat-window series, and the brief's evidence block prints them). One
   section fewer than promised, zero data dropped.
2. **`discriminator` is a command, not a section.** The bundle carries
   `discriminator_cmd` (the exact stall_discriminator.py line for the
   profile). The promised "previously-run verdict file, parsed" is NOT
   implemented -- no verdict parsing exists, so a reader must run the
   discriminator themselves; the brief says so explicitly.
3. **`receipt_pointers` shipped as `required_receipts`** -- the static,
   versioned list of falsification/dispatch receipts (the four in
   `REQUIRED_RECEIPTS`). The "run's own receipts directory" pointer is
   NOT implemented; the run dir is carried in `identity.run_dir` and
   the reader walks it from there.
4. **`identity` carries `profile`, `profile_note`, `has_progress`,
   `progress_path`** -- not the promised ROM/profile sha. The manifest
   fallback that would have sourced them probes keys no writer emits
   (write_run_manifest has never recorded a profile field); as of this
   addendum the bundle names that gap in `profile_note` instead of
   shipping a silent null. ROM sha can be added when a writer records
   it; the schema_version stays 1 until then.

Also: the bundle filename is `bundle_e<elapsed>_<run-tag>.json` (8-hex
digest of the resolved run dir), not the bare `bundle_<elapsed>.json`
written here -- two runs sharing a --diagnose-bundle-dir must not clobber
each other's bundles. And `diagnose_stall.py --bundle` on an unreadable
bundle exits 2 with the `--run` fallback named, instead of tracebacking.
