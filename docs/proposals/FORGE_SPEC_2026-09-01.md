# The Forge — specification, revision 2 (2026-09-01)

Status: DRAFT, ratification by Matthew pending; built 2026-09-01/02, commits 0a1b2f5 (a), 661a4e3 (b), 9881f86 (c), 8c0e16a (e), e80c123 (f), 02ddd13 (d), plus the landing commit that carries this file, the two wall manifests and the two FORGE-GRANT entries. This copy is the reports-directory original verbatim except for this status paragraph and one substitution in section 5, where the attribution grep's literal pattern is replaced by a reference so the committed tree never carries the pattern itself.

**Status note added 2026-09-02: the protocol described here has not been exercised.**
No live block has run, on either wall, under either grant. `runs/forge/` holds the two
wall manifests and nothing else: there is no `runs/forge/<wall_id>/<cycle_id>/` receipt
directory and no `runs/forge/grant_state.json`. Section 4's live-validation protocol has
not run past step 2 (the two FORGE-GRANT entries landing in `CLAIMS.md`); step 1's
precondition, row (f) PASS on a real solver child, is unmet, so no wall reached step 3
and no cycle receipt exists. Row (f) stands at PASS-SYNTHETIC plus a launch smoke test,
its corrected real-child receipt is not in the tree, and row (d) is unrun. The protocol
is NO-GO on that condition. Current status is recorded in this repository's
`MISTAKES.md`, entries dated 2026-09-02, and in the two grant entries in `CLAIMS.md`,
each of which states that nothing starts under it until the real-child receipt exists.
This note is an addition to the copy the paragraph above describes, and it ratifies
nothing.

Pre-registered before the build; revised once, pre-ratification, against the five review
findings (§0). After ratification, corrections are dated addenda, never edits (LG design
rule 6). Every `path:line` is against the committed tree `git show e9fcf13:<path>` in
`/Users/stits/Documents/macos-emulation-and-training`. Research files: SD
(`research/stall-detection-and-diagnosis.md`), LG (`research/ledger-and-gates.md`), PS
(`research/program-search-for-heuristics.md`), LE (`research/llm-guided-exploration.md`),
PA (`research/repo-prior-art.md`), MAP (`00-MAP.md`). Copied verbatim into
`docs/proposals/` by the build.

## 0. Revision 2: what changed, and one new fact

1. **Campaign verdict was unbuildable as written** — `runs/cv_hall_ortho_ctrl/` holds no
   `A*_result.json`, and cv_hall's staleness spans three directories. §2a now defines a
   wall as a family via a manifest, states what each member shape contributes, re-derives
   `MIN_TERMINAL` from disk, and carries cv_hall's own `distinct_roots:1` (not contra's 2).
2. **Citations re-run against `e9fcf13`:** `journal()` is `scripts/engine_driver.py:130`;
   the GATE-OPENER section is `scripts/go_explore_solve.py:3241` (`:3225` is `count_wmax`);
   the ortho FORGE entry starts at `CLAIMS.md:199`. `--ortho :8954` and `stall_flat_windows
   :8393` were right for `e9fcf13` and wrong for the working tree (below).
3. **§4 counts match the bullets:** (a) 7 tests + 2 registry entries (a seventh test
   added); (f) 6 tests + 1 registry entry.
4. **§2c no longer claims field identity with `Mechanism`.**
5. **§3's repair-round count is marked as ours.**

**New fact.** The working tree is dirty: 178 insertions in 8 files, +22 lines in
`scripts/go_explore_solve.py` (numbers shift +2 from `:3117`, +22 from `:8057`); the 16:53
not-slow receipt on that tree reads **10 failed, 6065 passed**, all ten in the WIP-modified
`tests/test_go_explore_chain.py` (`receipts/pytest_receipt.log:527-536`). `PROGRESS.md`'s
6062/0 baseline is clean `e9fcf13`. §5 adds step 0 to pin the tree.

## 1. Claim and scope

**Claim.** The Forge is machinery that lets the solver fleet detect, from its own telemetry,
that a wall has stopped moving; assemble a diagnosis bundle from receipts it already holds;
pick a registered search arm by index; propose, pilot, gate and adversarially review a
candidate mechanism inside a bounded, watchdog-gated block; and register what survives into
the arm library with a ledger entry that states plainly whether its validation gate was
met. Every step emits a receipt that can read VOID; every gate has a fixture proving it can say no.

**Ledgers.** The Forge lives in the FORGE ledger, which classifies machinery, not play
(`CLAIMS.md:124-131`). Any clear a forged arm produces is an EXHIBITION result in its own
ledger; FORGE entries carry no clear rate, episode count or protocol number, and the two are
never merged into one sentence (`CLAIMS.md:152-158`; LG finding 7).

**Tier-3 sentence, instantiated per FORGE entry (LG design rule 4).** *Designing this arm
is LLM guidance of exploration in the plain sense; it is permitted under CLAIMS.md's purity
boundary because the design is game-agnostic machinery, its knob settings are derived only
from this run's own telemetry (named in the entry), and it references no route, map,
disassembly, or game-specific instruction — the test "could this decision have been made by
a party who has never seen the game" holds.* (`CLAIMS.md:168-195`.)

**What it is NOT.** Not learned: *learn, learned, learns, learning, self-taught* are
banned on every surface it writes (`CLAIMS.md:160-166`). Not a guarantee of clears: tonight
passes if every piece produced its receipt and every gate was shown able to fail, not if a
wall fell. Not a cause claim: STALLED is a rate claim only (SD design rules 1, 3). Not a
resurrection of `WallClass.GATED`, falsified vocabulary; citing it in a Forge artifact is a
defect (`src/training/wall_taxonomy.py:8-34,444-453`).

## 2. Architecture — the six pieces

New code lives in `src/forge/` (pure functions, importable by tests the way
`tests/test_anti_vacuity_gates.py` imports real gate functions). No CLI ships with
this revision: `scripts/forge.py` is unwritten, and every piece is reached only as a
library import or through the engine's `--forge` hook (`scripts/engine_driver.py`).
Receipts go to
`runs/forge/<wall_id>/<cycle_id>/`; the engine-facing verdict stream is
`runs/engine/stall_receipts.jsonl`, sibling of `proposed_claims.jsonl`
(`scripts/engine_driver.py:60`). Nothing writes `CLAIMS.md` except the build's own commit
(§2e). Every threshold-shaped gate is registered in a new
`tests/test_forge_gates.py::FORGE_REGISTRY` with the `(verdict key, positive, negative)`
shape of `tests/test_anti_vacuity_gates.py:235-244`; any site the scanner
(`scripts/anti_vacuity_scan.py:15-23`) finds in `src/forge/` is registered there too, or the
drift test fails by name (`tests/test_anti_vacuity_gates.py:247-263`; LG open question 3).

### (a) Watchdog — the STALLED verdict

**Purpose.** Turn the existing, unacted stall counter into a verdict the engine journals.
Two independent kinds, because one clock cannot see both walls (SD finding 8, design rule
2): `kind:"archive"` is in-run and clock-driven and applies only to a *live* child (a
piece-(f) block); `kind:"campaign"` is cross-run and receipt-driven. Both walls are
campaign-kind tonight (all three cv_hall runs ended at `stall_flat_windows=0`).

**Wall = family, by manifest** `runs/forge/walls/<wall_id>.json`, written by the build.
Membership is scope, like a config; detection stays self-measured: the verdict reads only
what members recorded. No glob heuristics (SD open question 1, decided). cv_hall's manifest:
`prior_best:767`, `prior_best_replay_verified:false` (receipt
`runs/cv_hall_ortho_a/archive.stats.json`), three `shape:"progress"` members
`runs/cv_hall_{ortho_a,ortho_ctrl,true_frontier_1}`. contra's:
```json
{"wall_id": "contra_wall", "prior_best": 3072, "prior_best_replay_verified": true,
 "prior_best_receipt": "docs/research/CONTRA_WALL_2026-08-27.md:16-22",
 "members": [
  {"dir": "runs/contra_wall/A1", "shape": "receipt", "receipt": "boundary_probe.json", "terminal_field": "beat_3072", "best_field": "global_max_gx", "root_family": "solve20"},
  {"dir": "runs/contra_wall/A4", "shape": "receipt", "receipt": "probe_release_report.json", "terminal_field": null, "best_field": "max_gx_observed", "root_family": "solve20"},
  {"dir": "runs/contra_wall/A7", "shape": "receipt", "receipt": "attack_a7_results.json", "terminal_field": "global_beat_3072", "best_field": "global_max_gx_alive", "root_family": "head_wall"},
  {"dir": "runs/contra_wall/A8", "shape": "receipt", "receipt": "A8_result.json", "terminal_field": "breakthrough_found", "best_field": "max_progress_seen", "root_family": "head_wall"}]}
```
A2, A3, A5, A6 follow A1's shape (`beat_3072`); `A7/*_PASS1_CONTAMINATED.json` is not a
member. `root_family` comes from `CONTRA_WALL_2026-08-27.md:205-206` ("five root from
`solve20/archive.pkl`, three from `head_wall_*.state`"); A7's recorded root paths are dead
scratchpad paths, so the family label is the only root identity the receipts can supply.

**What each member shape contributes.** `shape:"progress"`: the last line of
`progress.jsonl` (60 s cadence; `cells, steps, elapsed_s, solutions, max_gx_in_max_area,
stall_flat_windows`, written at `scripts/go_explore_solve.py:8393`); `best_seen` =
`archive.stats.json["best_score"]`, else the tail's `max_gx_in_max_area`; root id = sha256
of `roots.json` bytes (PA §3.3: root states, not directories); `terminal_no_advance` iff
`solutions == 0 and best_seen <= prior_best`. No `breakthrough_found` exists here and none
is invented. `shape:"receipt"`: the named file; `terminal_no_advance` iff the named
`terminal_field` exists and is boolean `False`; `terminal_field: null` (A4 carries only a
prose `verdict: "FALSIFIED…"`) makes the member UNMEASURED, listed in `missing`; prose
is not a receipt field (PA §4); `best_seen` = `best_field`; root id = `root_family`. Any
member: `advance` iff `solutions > 0` or `best_seen > prior_best`.

**Verdict rule** (`MIN_TERMINAL=3`). `terminal_runs` = members with `terminal_no_advance`;
`advances` = members with `advance`. ADVANCING iff `advances > 0`; STALLED iff `advances ==
0 and terminal_runs >= MIN_TERMINAL`; WATCHING iff `advances == 0 and 0 < terminal_runs <
MIN_TERMINAL`; UNMEASURED iff no member parsed. `degraded:true` whenever
`prior_best_replay_verified` is false or any member is UNMEASURED.

**`MIN_TERMINAL` re-derived from disk.** cv_hall: 3 progress-shaped members, identical
`roots.json` (`runs/cv_chain_hw2/entrances/entrance_after_2.state`, so `distinct_roots:1`),
`best_score` 767/767/767, `solutions` 0/0/0, steps 8,972,160 / 9,135,920 / 5,711,310 →
`terminal_runs:3, advances:0`. contra: 7 falsy-boolean members (A1-A3, A5-A8) + A4
unmeasured → `terminal_runs:7, distinct_roots:2`. Three is the largest value both walls
clear; cv_hall clears it exactly, so the boundary test sits at 3. CLAIMS.md's "five arms,
~110M steps" (`:247-248`) counts runs not on disk under `runs/cv_hall_*`; the verdict says so.

**Output** — the cv_hall verdict as it must read tonight:
```json
{"verdict": "STALLED", "kind": "campaign", "wall_id": "cv_hall",
 "source": "runs/forge/walls/cv_hall.json", "measure": "advances==0 and terminal_runs>=MIN_TERMINAL",
 "evidence": {"terminal_runs": 3, "advances": 0, "distinct_roots": 1, "prior_best": 767,
              "best_seen": [767, 767, 767], "solutions": [0, 0, 0],
              "steps": [8972160, 9135920, 5711310], "members_unmeasured": []},
 "threshold": {"MIN_TERMINAL": 3}, "degraded": true,
 "missing": ["replay_verified_frontier: prior_best 767 is the phantom pin; true frontier 751 (PA §3.2)"],
 "t": "2026-09-01T…"}
```
`kind:"archive"` on a live child's tail: STALLED iff `stall_flat_windows >=
FROZEN_WINDOWS_MAX (12)` and `steps >= EFFORT_MIN_STEPS (250_000)`
(`src/training/wall_taxonomy.py:159,149`); WATCHING at `>= 2` (`scripts/go_explore_solve.py:8378`);
ADVANCING otherwise; UNMEASURED on an empty tail. `evidence` holds raw numbers, never a derived ratio (SD rule 7).

**Files.** New `src/forge/stall.py` (`archive_verdict`, `campaign_verdict`, pure;
`archive_verdict` replays the real `update_stall()`, `scripts/go_explore_solve.py:3115`).
Wiring in `scripts/engine_driver.py`: a sibling check `stall_check(state, repo)` called once
`plan()` (`:702`) has chosen a wall-bound action, not a `guard_reasons` member (`:1288`),
because a stalled wall routes that wall's next action and does not halt the engine (SD rule
5). Latched per wall in `state["stalled_notified"][wall_id]` as `state["blocked_notified"]`
latches (`:1323-1329`); journaled via `journal()` (`:130`) before anything acts on it;
appended to `runs/engine/stall_receipts.jsonl`. Default-off behind `--forge`: flag absent, journal byte-identical to today.
(Wired-consumer addendum, 2026-12-17: the stream gained its read halves --
`stall_check` notifies on the STALLED transition and returns the newly-stalled walls;
`tick` routes `scripts/diagnose_stall.py --run <member>` into the token lane as
`stall_diag_<wall>` when the plan is exhausted and the lane is free, writing
`runs/engine/stall_brief_<wall>.md`; `--stall-report` reads the receipts plus brief
status. Likewise `runs/engine/proposed_claims.jsonl` gained the consumer its writer's
docstring always claimed: `--landing` surfaces queued rows whose rendered
CLAIMS_ENTRY.md exists, notifies, and marks their `frozen_sha256` in
`state["landed_proposed"]`; landing into CLAIMS.md stays the separate human commit.
Without these, both files were write-only queues -- the one defect class this spec
exists to refuse.)

**Tests** (`tests/test_forge_stall.py`, 7 + 2 registry entries, each revert-verified):
- `test_archive_verdict_stalled_at_threshold` — 12 flat rows, steps ≥ 250k → STALLED.
  Corrupt `>=` to `>` → fails at exactly 12.
- `test_archive_verdict_advancing_on_real_cv_hall_tail` — fixture copy of the last 5
  `cv_hall_ortho_ctrl` rows → ADVANCING. Corrupt: hardcode STALLED.
- `test_archive_verdict_unmeasured_on_empty_tail` — zero rows → UNMEASURED, never
  ADVANCING. Corrupt: default the empty case to ADVANCING.
- `test_campaign_stalled_on_progress_shaped_family` — three fixture dirs, identical
  `roots.json`, 767/767/767, 0 solutions → STALLED, `terminal_runs:3, distinct_roots:1`.
  Corrupt: count directories, not root hashes → 3 → fails.
- `test_campaign_stalled_on_receipt_family_with_prose_only_member` — three falsy-boolean
  receipts + one prose-`verdict` receipt → STALLED, `terminal_runs:3,
  members_unmeasured:["A4"]`. Corrupt: parse the prose as falsy → `terminal_runs:4`,
  `missing` empty → fails.
- `test_campaign_advancing_when_one_member_beats_prior` — one member `best_seen:800` →
  ADVANCING. Corrupt: ignore `best_seen` → fails.
- `test_engine_journal_byte_identical_without_forge_flag` — `tick(dry=True)` journal bytes
  equal with the module present and `--forge` absent. Corrupt: emit the stall row
  unconditionally → fails.
- FORGE_REGISTRY entries for `archive_verdict` and `campaign_verdict` (LG rule 8).

**Addendum, 2026-09-03 (Clause A), adding a per-member elapsed floor to the campaign STALLED rule above.** The verdict rule above reads STALLED on `advances == 0 and terminal_runs >= MIN_TERMINAL`, which is a count of members with no clock in it. Section 7's first "most likely wrong" sentence names what that count cannot see: all three cv_hall members ended still finding cells (`stall_flat_windows=0`), so "no member beat 767" is as consistent with three runs that ran out of clock as with a wall, and `MIN_TERMINAL` was fit to the same three members it judges. A second condition is added beside it, on `shape:"progress"` members only, which are the members that record a clock at all. A member whose last progress row reads `elapsed_s` below `MIN_MEMBER_ELAPSED_S`, or carries no numeric `elapsed_s` at all, is UNMEASURED rather than terminal: it is named in `evidence.members_below_elapsed_floor`, its own reading is carried in `evidence.elapsed_s`, its reason is appended to `missing`, and it makes the verdict `degraded`.

The floor is 3600 seconds, re-derived from disk the way `MIN_TERMINAL` was. The cv_hall members' last rows read `elapsed_s` 5401, 5401 and 3601, so one hour is the largest round value none of the three falls below, and it is also three times the 1200-second block bound both grants fix, which is the effort one cycle spends before it is allowed to conclude anything about a wall. `advance` is deliberately not gated on the floor: a short run that found a solution or beat `prior_best` still disproves a wall, and only the no-advance reading needs a clock behind it. A `shape:"receipt"` member records no elapsed field, so the floor cannot be applied to it and is not; the receipt reading is unchanged. Both walls' pre-registered Section 4 row (a) numbers therefore stand: cv_hall's shortest member sits one second above the floor, and contra_wall's `terminal_runs:7` is untouched. `src/forge/stall.py` enforces the floor inside `campaign_verdict`, through `_member_progress`, and `tests/test_forge_stall.py::test_campaign_member_below_the_elapsed_floor_is_not_terminal` fails by name when the floor is removed.

### (b) Diagnosis bundle

**Purpose.** Everything a designer may see about a wall, and nothing else
(`CLAIMS.md:168-195`: telemetry in). No game content, captions, or cell renderings (LE
rules 4, 16). **Input:** a STALLED verdict plus the manifest members' receipts. **Output:**
```json
{"wall_id": "…", "verdict": {…piece (a) object…},
 "frontier_shape": {"certainty": "confirmed_by_receipt|candidate|not_probed", "data": {…raw boundary_axis_profile() output…}},
 "cell_rate_history": {"certainty": "…", "data": [{"elapsed_s": 0, "cells": 0, "stall_flat_windows": 0}, …]},
 "ram_observables": {"certainty": "not_probed", "data": null},
 "mechanism_class": [{"class": "KEY_BLIND|SCRIPTED_RELEASE|OBSERVABLE_DEFECT|UNKNOWN",
   "certainty": "…", "receipt": "docs/proposals/gate_opener_arm_2026-08-11.md:139-215"}],
 "arms_tried": [{"arm": "ortho", "knobs": {"mode": "up"}, "verdict": "FIRED",
   "outcome": "MECHANISM_VALIDATED/PREMISE_STALE", "receipt": "CLAIMS.md:223-242"}],
 "missing": ["replay_verified_frontier", "fresh discover_observables run on frontier band"]}
```
`mechanism_class` is a list (contra needs two at once, SD finding 13) from a controlled
vocabulary sourced only from receipts on disk before the cycle starts (SD design rule 6;
open question 4 decided). `cell_rate_history` is the raw trailing series of the newest
progress-shaped member, bounded to the last `WINDOW_RECORDS*6` rows (LE rule 5); empty for
a receipt-only wall, stated in `missing`, which copies `MISSING_TELEMETRY`'s style
(`src/training/wall_taxonomy.py:394`): name the gap, never omit it.

**Files.** New `src/forge/bundle.py::build_bundle(wall_id, verdict)`. Reads
`boundary_axis_profile()` (`src/training/wall_taxonomy.py:962`) against the newest member's
`archive.pkl` when present, the manifest's receipts when not (SD design rule 8).
`discover_observables.py` (`:812,841,940,1094,1556`) is referenced as `ram_observables`, not run tonight: `not_probed`, stated.

**Tests** (`tests/test_forge_bundle.py`, 4):
`test_bundle_cv_hall_reports_key_blind_from_receipt` — fixture archive with six constant
axes and one live 1-bit axis → `KEY_BLIND`, `confirmed_by_receipt`; corrupt: drop the
constant-axis count → `UNKNOWN`. `test_bundle_contra_from_receipts_only_yields_two_classes`
— fixture `A8_result.json` + `A6_RECEIPT.json` → `[SCRIPTED_RELEASE candidate,
OBSERVABLE_DEFECT confirmed]`, `ram_observables.certainty == "not_probed"`; corrupt: default
`ram_observables` to `confirmed_by_receipt`. `test_bundle_never_contains_gated_vocabulary`
— no `GATED`/`saturated` in the serialized bundle; corrupt: add the word to a remedy string.
`test_bundle_string_fields_are_controlled_vocabulary_or_paths` — every string leaf is an
enum member, a repo path, or a `path:line` receipt; corrupt: add a free-text `notes` field.

### (c) Mechanism registry and arm selection

**Purpose.** The library of arms a cycle may select or extend, and an index-only selector
(LE rules 1-3: an index cannot name an arm that does not exist). **Registry entry**
(`src/forge/registry.py::ARMS`, a tuple of a new `Arm` dataclass modeled on the
armed-signal + activity-counter pattern of `Mechanism`,
`scripts/check_mechanism_receipt.py:95-118`: same `activity_kind` vocabulary, new field
names, not the same class):
```json
{"name": "ortho", "kind": "arm", "flag": "--ortho", "off_value": "off",
 "knobs": {"--ortho-pin-secs": 120.0, "--ortho-bias": 0.30, "--ortho-band": 1, "--ortho-weight": 4.0, "--ortho-macro-p": 0.0},
 "armed_signal": "ortho_armed()", "activity_counter": "ortho_selections", "activity_kind": "cumulative",
 "gate_fn": "ortho_cols_improved>=8",
 "inertness_test": "tests/test_go_explore_solve.py::test_the_ortho_arm_stays_inert_at_the_shipped_cli_defaults",
 "forge_entry": "CLAIMS.md:199", "status": "FORGE-PENDING-VALIDATION", "wall_classes": ["KEY_BLIND"], "history": []}
```
Seeded with `ortho` (flag `scripts/go_explore_solve.py:8954`; `ortho_pool :3141`,
`ortho_armed :3150`; counters `ortho_selections`, `ortho_cols_improved` as written in
`runs/cv_hall_ortho_a/progress.jsonl`), `lock` (flag `:9012`; `lock_armed :3167`,
`lock_clocks :3176`, `in_lock_key :3194`; inertness guard
`tests/test_go_explore_solve.py:3561`; counter name read from `progress_line()` at build
time; none found means UNAUDITABLE and unarmable, logged, not patched), and `gate_opener`
(flag `:9084`, shipped choices `{off, enumerate}`; PA §1.3's `{probe,search,off}` is the
proposal's CLI, not what shipped; section `:3241`, `gate_armed :3269`; counters
`gate_armed`/`gate_armed_secs`; status `K0-HALTED`, pickable per PA open question 1: option
B, sound-but-uncertified). No `activity_counter`, no arming (PA §4; `check_mechanism_receipt.py:26-40`).

**Selection.** `select_arm(bundle, ARMS) -> {"index": i, "knobs": {…}, "redundant_with":
[...], "reason_codes": [...]}`. Three bounded calls (LE rule 1): most promising index, knob
values expressible from `bundle` fields only, novelty against `arms_tried` on knob-space
distance (LE rule 14). Tonight: a deterministic table lookup on `mechanism_class`; the agentic version is a two-way door (§6).

**Tests** (`tests/test_forge_registry.py`, 4):
`test_every_registered_arm_has_activity_counter_or_is_unarmable` — corrupt: register
`activity_counter: None` with `status: ARMED`. `test_select_returns_index_in_range_only` —
corrupt: return a name. `test_select_marks_tried_arm_redundant` — `arms_tried` has `ortho
up`, proposal `ortho up` → `redundant_with:["ortho"]`; corrupt: ignore history.
`test_select_on_key_blind_never_picks_spatial_only_arm` (PA §3.1) — corrupt: drop the class
filter.

### (d) Forge loop — §3. Files `src/forge/loop.py` (`forge_cycle`, `forge_gate`), `src/forge/proposal.py`; tests in §3.

### (e) FORGE ledger writer

> **Vocabulary constraint (added 2026-09-01 from the no-ai-slop pass over the repo docs):** the entry template must not emit interpretive metadiscourse. (Corrected 2026-09-01 19:45: the `status_plain` value template below previously read "Status at forging, stated plainly: …", which this constraint bans; the key stays, the rendered line now reads "Status at forging: gate met|not met, <what the gate measured>". Piece (e) renders the corrected form.) In particular no field or phrase of the form "stated plainly", "the honest reading is", "to be clear", no whole-sentence bold, no caps-label lines, no aphorism kicker; the entry states the gate outcome and the receipts and stops. The `check_vocabulary` gate in §2(e) covers these patterns as well as the banned verbs.

**Purpose.** Render every ledger artifact the Forge emits in the shape of the one existing
entry (`CLAIMS.md:199-262`; LG finding 5) and refuse anything that breaks vocabulary.
**Entry** (rendered Markdown; fields in this order, LG rule 3):
```json
{"status": "FORGE-PENDING-VALIDATION|FORGE-VALIDATED-MECHANISM|FORGE-VOID|FORGE-GRANT",
 "arm": "name", "flag": "--x", "commit": "sha", "date": "2026-09-02",
 "detection": "telemetry read + what was ruled out", "mechanism": "full knob surface + composition",
 "review": "specific findings fixed", "gate": "test count + inertness-mirror test name",
 "tier3_sentence": "…§1 verbatim, telemetry named…",
 "status_plain": "Status at forging: gate met|not met, <what the gate measured>",
 "citable_as": "…no clear may be attributed to it…", "addenda": []}
```
**Output paths.** `runs/forge/<wall>/<cycle>/CLAIMS_ENTRY.md` plus a row in
`runs/engine/proposed_claims.jsonl`. Landing into `CLAIMS.md` is a commit under the owner's
name (`CLAIMS.md:140-144`); tonight the build lands exactly two FORGE-GRANT entries (§4),
required by the ruling before any block runs (`PROGRESS.md`); `CLAIMS.md` has none today (0
hits in 4,544 lines). Corrections are appended addenda, WITHDRAWN/STANDS (LG rule 6; PA §4).

**Files.** `src/forge/ledger.py::render_entry`, `::check_vocabulary(text)`
(case-insensitive `\b(learn|learned|learns|learning|self-taught)\b`, plus a refusal of any
digit-bearing "clear rate / episodes / protocol" phrase inside a FORGE entry).

**Tests** (`tests/test_forge_ledger.py`, 5): `test_render_has_all_eight_sections_in_order`
— corrupt: swap `review` and `gate`. `test_banned_verb_refused` — `"the arm learned"` →
refused; corrupt: drop `learned` from the regex. `test_clear_rate_refused_in_forge_entry` —
`"3/10 clears"` → refused; corrupt: allow digits before "clear".
`test_tier3_sentence_present_and_names_telemetry` — corrupt: empty `telemetry` list.
`test_addendum_appends_never_rewrites` — original bytes unchanged after an addendum;
corrupt: rewrite in place.

### (f) Block runner

**Purpose.** A Forge pilot touches the emulator only through a bounded, watchdog-gated
unattended block with hard abort, per the phase-3 ruling (`PROGRESS.md`). Piece (d) calls
(f); (f) never calls (d). **Input, a block plan:** `{wall_id, cycle_id, cmd,
root_state_sha, max_secs (1200), max_steps (2_000_000), grant_entry
("CLAIMS.md#FORGE-GRANT-…"), attended_log ("runs/forge/attended.jsonl"),
inject_wrongful_reset (false)}`. The child launches as the engine launches actions (`scripts/engine_driver.py:1073-1081`, via `scripts/detach.py`).

**Wrongful reset, defined.** Between consecutive progress rows or lock reads: `cells[t] <
cells[t-1]`, or the child's root-state hash differs from `root_state_sha`, or `read_lock()`
(`src/utils/run_lock.py:93`) reports a holder pid other than the child's, or `solutions`
decreases. Any one trips the watchdog: SIGTERM the child, `release()` the lock (`:150`), bank nothing.

**Addendum, 2026-09-02 (FORGE-FIX-4), extending the wrongful-reset definition above.**
The definition as written compares values, so it says nothing about a watchdog input that
stops being readable at all. `_sha_of_file` and `run_lock.read_lock` both return `None` on
an unreadable file, and both comparisons were gated on non-`None`, so deleting or chmod-ing
the root state mid-block, or truncating the child's `.run.lock`, switched its condition OFF
for the rest of the block and the run reached `_bank_solutions`. Two conditions are added,
in the same fixed order: a root state that HAS been read and then will not read is
`root_state_lost` (the runner writes the sandbox copy itself before launch, so it always
has), and a `.run.lock` that is present on disk and does not parse is `lock_unreadable`. A
lock that is simply GONE is deliberately not a trip: a child unlinks its own lock as it
exits, before the process dies, so "missing" cannot be told from a clean stop without
racing that teardown. `abort_reason` therefore takes two more values.

**Block receipt** (fields fixed by the ruling; LG rule 9):
```json
{"wall_id": "…", "cycle_id": "…", "grant_entry": "CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01",
 "started": "…", "ended": "…", "stop": "budget|stalled|abort|complete",
 "attended_hours": 0.5, "run_lock_hours": 0.33, "ratio_machine_per_attended": 0.67, "ratio_ok": false,
 "watchdog_trips": 0, "positive_control": {"injected": true, "caught": true, "banked_from_reset": 0},
 "fabricated_clears_unretracted": 0, "banked": ["runs/forge/…/sandbox/receipt.json"],
 "aborted": false, "abort_reason": null}
```
LG open questions 1-2 decided: `watchdog_trips` must be 0 to bank (an archive-kind STALLED
stop from piece (a) is `stop:"stalled"`, clean, not a trip); the ≥6 machine-h per attended-h
ratio is reported with `ratio_ok`, not refused; the grant is judged on the cycle receipt,
not the block. No `grant_entry` anchor in `CLAIMS.md`, no start. The moment a wrongful reset
banks an artifact, the runner writes `GRANT_ENDED` to `runs/forge/grant_state.json` and refuses every later block.

**Addendum, 2026-09-02 (FORGE-FIX-2), superseding the `positive_control` literal above
and the first test paragraph below.** `positive_control` carries six keys, not three:
`injected` (the plan's request flag, meaning unchanged), `injected_done` (the injection
actually wrote bytes), `injected_sha` (the fingerprint the injection left), `root_sha_at_trip`
(the fingerprint the watchdog read at the trip), `caught`, and `banked_from_reset`. `caught`
is no longer a copy of `injected`. `src/forge/block.py::positive_control_caught` computes it,
and it reads true only when the injection fired, the trip reason was `root_state_mismatch`,
and `root_sha_at_trip == injected_sha`. The three added keys let a reviewer re-derive `caught`
from the receipt alone. `test_positive_control_injected_reset_is_caught` no longer proves what
the paragraph below says it proves: its original half runs a child with no `--root-state`, so
the injection cannot fire, and it now asserts `injected_done:false, caught:false`; a second
half with a correct `--root-state` asserts the gate saying yes. Two tests are added beside it,
`test_uninjected_trip_reports_no_positive_control` and
`test_positive_control_caught_requires_the_injections_own_sha`, so the test count in the
heading below is superseded too.

**Files.** `src/forge/block.py` (`run_block`, `wrongful_reset`), extending
`src/utils/run_lock.py` (`acquire :106`, `release :150`). Modeled on
`tests/test_terminal_stasis.py` and `tests/test_stability_audit_guards.py` (LG finding 11).

**Tests** (`tests/test_forge_block.py`, 6 + 1 registry entry):
`test_positive_control_injected_reset_is_caught` — `inject_wrongful_reset` makes a
synthetic child emit cells 100→150→40; receipt reads `caught:true, banked:[]`; corrupt:
compare `<=` instead of `<` (a flat read trips first and masks the decrease) → fails on
`banked_from_reset`; corrupt 2: remove the SIGTERM → fails on `ended`.
`test_clean_block_banks_with_zero_trips` — monotone child → `banked` non-empty,
`watchdog_trips:0`; corrupt: trip on flat. `test_budget_stop_at_max_secs_and_max_steps` —
corrupt: drop either bound. `test_refuses_without_grant_anchor` — corrupt: skip the anchor
grep. `test_grant_ended_refuses_all_later_blocks` — corrupt: ignore `grant_state.json`.
`test_ratio_reported_not_refused` — 0.5 attended vs 0.33 machine → `ratio_ok:false`, block
still ran; corrupt: refuse on ratio. FORGE_REGISTRY entry for `wrongful_reset` (positive:
decreasing cells; negative: monotone).

## 3. The forge loop (piece d)

**Roles.** A **designer** agent produces proposals from the bundle, the registry entry it
was pointed at, and an abstracted arm interface (signatures of `ortho_pool`/`ortho_armed`,
not solver source; LE open question 1 decided, so `classify_transition`'s game branches at
`scripts/go_explore_solve.py:878` never enter context). A **refuter** agent, a separate
call, tries to break each proposal on four counts: purity (any route, map, address, or
game-name-specific instruction), redundancy (knob-space distance to `arms_tried`), vacuity
(a gate clause that cannot fail), budget (cannot arm within `max_secs`). The **gate** is
deterministic code (`forge_gate`), never a model; it decides.

**Proposal** (`runs/forge/<wall>/<cycle>/proposal_<k>.md`, house format of
`docs/proposals/gate_opener_arm_2026-08-11.md` §1-7; PS rule 2), frozen (sha256 recorded)
before the pilot:
```json
{"kind": "knob|arm", "arm_index": 0, "knobs": {"--ortho-pin-secs": 60.0},
 "wall_class_addressed": "KEY_BLIND", "why_tried_arms_dont_fit": "…",
 "patch": null, "tests_added": [], "inertness_mirror": "test name",
 "gate": {"stage1": "activity_counter FIRED, n_obs>0",
          "stage2": {"metric": "cols_improved", "threshold": 8, "vs": "matched_control"},
          "stage3": ["G1a frontier>prior_best replay-verified", "G1b solved exit", "G1c transition"]},
 "kill": ["throughput cost >40%", "archive >3x cells with no frontier motion", "counter INERT"],
 "budget": {"max_secs": 1200, "max_steps": 2000000, "seed": 1, "control": "same seed, flag off"},
 "tier3_sentence": "…"}
```
`kind:"knob"` re-parameterizes a registered arm from telemetry (a run setting, recorded with
the run; not itself a FORGE entry). `kind:"arm"` carries a solver patch plus tests and must
pass default-off byte-identity and the inertness mirror before any pilot
(`CLAIMS.md:145-148`; LG rule 1); schema-supported and fixture-tested tonight, live only if §5 finishes early.

**Sandbox.** `K=3` proposals per cycle (LE rule 9), at most 2 refute/repair rounds each
(the count is ours; LE rule 12 establishes only that the loop is capped, citing Voyager's 4
and OMNI-EPIC's 5), each survivor piloted by one piece-(f) block plus one shared matched
control at identical seed and budget with the flag at its `off_value` (PA §4). Receipts:
the block receipt, the pilot's `progress.jsonl`, and a `check_mechanism_receipt`-style counter reading.

**Gate — three stages, split verdict** (PS rule 4; ortho precedent `CLAIMS.md:223-242`).
1. ARMED: the arm's `activity_counter` read FIRED with `n_obs>0`; INERT or UNAUDITABLE →
VOID, stage 2 never runs. 2. MECHANISM: the pre-registered `stage2.metric` beats the control
by the pre-registered threshold → MECHANISM_VALIDATED, else MECHANISM_FAIL. 3. PREMISE: any
stage-3 clause true on replay → PREMISE_CROSSED, else PREMISE_STALE; reported, never
required for registration. A crossing the control also produces is the taxonomy's own
falsifier, reported as such, not as a pass (PA §4). Anti-vacuity: `forge_gate` is in
FORGE_REGISTRY with a positive fixture (FIRED + metric over threshold → VALIDATED) and a
negative fixture (a null candidate whose knob equals `off_value`, so the counter reads INERT
→ VOID). The null candidate also runs live once per cycle as the in-situ negative control; a cycle in which it does not read VOID is itself VOID.

**Registration and arming.** A MECHANISM_VALIDATED `arm` proposal appends an `ARMS` entry
(§2c) and a FORGE ledger entry via (e) in one commit; a `knob` proposal appends its setting
to the registry entry's `history` and the run's receipt. Discards are logged as `FORGE-VOID`
rows with stage and reason (PS rule 7), never silently retried under a new name. A
registered arm is armed on its wall only by a later block under a dated grant; the FORGE
entry says PENDING-VALIDATION until that block's stage-2 receipt exists.

**Stop conditions.** (1) any proposal reaches MECHANISM_VALIDATED; (2) all proposals
VOID/FAIL after their repair rounds; (3) any block reports `watchdog_trips>0` or
`aborted:true`, the cycle is VOID, nothing registers; (4) cycle budget exhausted: `3 pilots
+ 1 control + 1 null` blocks, ≈100 min machine time; (5) `grant_state.json` reads
`GRANT_ENDED`.

**Tests** (`tests/test_forge_loop.py`, 7): `test_gate_void_when_counter_inert` (corrupt:
skip stage 1); `test_gate_validated_only_over_threshold` (corrupt: `>=` to `>` at exactly
8); `test_gate_reports_control_crossing_as_falsifier` (corrupt: credit the candidate);
`test_cycle_void_when_null_candidate_not_void` (corrupt: drop the null run);
`test_cycle_stops_after_two_repair_rounds` (corrupt: loop to 3);
`test_refuter_rejects_address_literal_in_proposal` (fixture containing `0x0450` → refused;
corrupt: drop the regex); `test_arm_proposal_requires_inertness_mirror_before_pilot`
(corrupt: pilot with `patch` set and `tests_added` empty).

## 4. Pre-registered gates for tonight

| piece | PASS | FAIL | VOID |
|---|---|---|---|
| (a) | cv_hall manifest (3 members) → `campaign` STALLED, `terminal_runs:3, advances:0, distinct_roots:1, degraded:true`; contra manifest (8 members) → STALLED, `terminal_runs:7, distinct_roots:2, members_unmeasured:["A4"]`; engine journal byte-identical without `--forge`; 7 tests + 2 registry entries green | Either wall reads ADVANCING or WATCHING with all members readable, or the byte-identity test fails | A member's files unreadable → member in `missing`; if that drops a wall below `MIN_TERMINAL` the row is VOID (reported), not FAIL |
| (b) | cv_hall bundle → `KEY_BLIND confirmed_by_receipt`; contra → two classes; both `ram_observables: not_probed`; 4 tests green | A bundle contains free text, `GATED`, or a class with no receipt path | `archive.pkl` unreadable → `frontier_shape.certainty: not_probed`, bundle still emitted |
| (c) | 3 seeded arms, each auditable or marked UNAUDITABLE; selection on both bundles returns an index with `redundant_with` populated for cv_hall (`ortho up` tried); 4 tests green | Selector returns a spatial-only arm for `KEY_BLIND`, or a name | — |
| (d) | One full cycle per wall inside grant blocks; null candidate reads VOID; every proposal frozen before its pilot; 7 tests green | Null candidate reads anything but VOID; a proposal edited after pilot start (hash mismatch) | Cycle aborted by (f); or budget exhausted before the null control ran |
| (e) | Two FORGE-GRANT entries landed; vocabulary check refuses the two fixture violations; 5 tests green | Any Forge-written text contains a banned verb or a clear rate | — |
| (f) | Positive control caught on the synthetic child AND once on a real solver child (`inject_wrongful_reset:true` on a 3-min block, `banked:[]`); 6 tests + 1 registry entry green | Injected reset not caught, or anything banked from it; the grant ends before it starts | Real solver child fails to launch (environment), synthetic control still passes: (f) PASS-SYNTHETIC only, live blocks do not run |

**Live-validation protocol (two walls under the ruling).**
1. No block runs before (f) PASS on the real child. Test gate (§5) green first.
2. Build lands `FORGE-GRANT-cv_hall-2026-09-01` and `FORGE-GRANT-contra_wall-2026-09-01`
   in `CLAIMS.md`: manifest path, root-state sha, block bounds (1200 s / 2.0M steps), max
   blocks (5 per wall), the receipt fields, and "one wrongful reset that banks an artifact
   ends the grant."
3. Per wall, in order: (a) verdict → (b) bundle → (c) selection → (d) cycle, each block
   through (f). cv_hall pilots `kind:"knob"` on `ortho` (pin-secs/bias/band from
   `cell_rate_history`) from the shared root `entrance_after_2.state`; contra pilots
   `kind:"knob"` on `lock` from a `_LANDING` root; if its bundle carries `OBSERVABLE_DEFECT
   confirmed`, the cycle is expected to read VOID at stage 1 or 2 and says so (PA §2).
4. Receipts as ruled, per cycle: attended hours beside run-lock hours with the ≥6:1 check,
   `watchdog_trips` sum 0, the positive control, zero unretracted fabricated clears, the
   grant anchor, `runs/forge/<wall>/<cycle>/cycle_receipt.json`, copied to `receipts/`.
5. Any clear during a pilot → EXHIBITION entry in the run's solutions ledger citing the
   flag and commit; the FORGE entry says only whether its gate was met.

**Addendum, 2026-09-03 (Clause B), deciding the leverage ratio the cycle receipt reports.** Live-validation point 4 above fixes the cycle receipt to carry attended hours beside run-lock hours with the six-machine-hours-per-attended-hour check, and `write_cycle_receipt` has computed `ratio_ok` since the first cycle receipt it wrote. Nothing read it. `forge_cycle` settled its verdict without consulting the field, so a cycle could report a leverage ratio under the floor and register a mechanism anyway. The field is read now, and it reads VOID. `src/forge/loop.py::leverage` derives the ratio from the block receipts the cycle has run, attended hours as the maximum across blocks and run-lock hours as the sum, and `forge_cycle` consults it at the two points where a cycle is about to settle on a verdict that is not already VOID: immediately before a MECHANISM_VALIDATED proposal would register, and at the end of the proposal loop. A ratio below `RATIO_FLOOR` with attended hours above zero sets `cycle_verdict` to VOID and `stop_reason` to `leverage_ratio_below_floor`; nothing registers, and no ledger entry is written or queued.

The zero-attended case is decided here in words rather than left to fall out of the arithmetic. When no attended hour has been logged the ratio is undefined, not favourable, and `forge_cycle` reads VOID with `stop_reason` `leverage_ratio_unmeasured`. Reading an absent measurement as a pass is the same failure the FORGE-FIX-4 addendum in section 2f closed one level down, where a watchdog input that stopped being readable switched its own condition off for the rest of a block; a leverage check that treated an empty attended log as satisfied would put that shape back at the cycle level, and every unattended cycle would register on a reading nobody took. `src/forge/block.py::append_attended` is the hook that supplies the reading, and it is one call per interval the operator is actually at the keyboard. The block-level decision in section 2f is unchanged: `run_block` still reports `ratio_ok` and still never refuses on it, per LG open question 2. What changes is the cycle, which is what the ruling named as the thing the grant is judged on. `tests/test_forge_loop.py::test_cycle_voids_when_the_leverage_ratio_is_under_the_floor` and `tests/test_forge_loop.py::test_cycle_voids_when_no_attended_hour_was_logged` fail by name when either reading is removed.

**Addendum, 2026-09-03 (Clause C), a cycle that runs its control and stops.** Clause A and Clause B above each decide what a cycle does with readings it already has. This one decides which blocks a cycle launches at all, and it adds a parameter rather than a rule. `forge_cycle(..., stop_after_positive_control=True)` ends the cycle immediately after the positive-control block has run and passed `check_positive_control`: no null block, no matched control, no pilot. The verdict is VOID, `stop_reason` is `stopped_after_positive_control`, and the cycle receipt's `blocks_under_grant` reads 0, because the control block is not one of the grant's five. That accounting is fixed by the CLAIMS.md addendum of 2026-09-03 under FORGE-GRANT-cv_hall-2026-09-01 and this parameter does not move it. Nothing registers, nothing is queued and nothing banks, for the same reason every other VOID path here does none of those things.

The parameter is read after the control's own verdict and never before, and that ordering is the safety property worth stating. It can end a cycle early; it can never carry one past a control that did not catch. A cycle asked to stop after a control whose watchdog stayed asleep still reads `positive_control_not_caught`. The default is False, so a cycle that does not ask for this behaves exactly as Clause A and Clause B leave it, and no verdict rule above moves. `tests/test_forge_loop.py::test_cycle_can_stop_after_the_positive_control_with_no_block_under_grant` fails by name when the branch is deleted, and `tests/test_forge_loop.py::test_stopping_after_the_control_cannot_carry_a_control_that_failed` fails by name when the branch is moved above the control's check.

Why the parameter exists at all: the second condition of the conditional ruling of 2026-09-01 is a positive control against a grant's own root state, and what the ruling judges is a cycle, read off its cycle receipt. A direct `run_block` call answers the first half and not the second. Without this parameter the only way to exercise the control through `forge_cycle` against a real grant is to launch the null block, the matched control and at least one pilot beside it, which spends blocks the grant meant for search on a question about the watchdog.

**Addendum, 2026-09-04 (Clause D), what "attended" means in the leverage ratio Clause B reads.** Clause B decided that the ratio is read and that a cycle under the floor is VOID. It did not say what the denominator is, and the code underneath it answered by subtraction: `src/forge/block.py::append_attended` took `start` and `end` stamps, `_attended_hours` summed the intervals, and any caller could hand it two readings of a clock. Block 1 of FORGE-GRANT-cv_hall-2026-09-01 did exactly that. Its driver called the hook with `start` set to the driver's own `t0` and let `end` default to the wall clock, so the attended column became the block's duration, the ratio divided machine hours by machine hours, and cycle `block1_ortho_20260904T002211` read `ratio_machine_per_attended` 1.1371 with `attended_hours` 0.2597 against `run_lock_hours` 0.2953. A leverage ratio computed that way cannot be under six by accident and cannot be over six at all: it is arithmetic about one clock, wearing the name of a measurement about a person.

Attended time is HUMAN minutes, ruled by Matthew on 2026-09-04. An attended row is a declaration and nothing else: `{author, minutes, source, block, written_at}`, where `source` is `"declared"` (an estimate the operator stands behind) or `"measured"` (a number they took off their own clock), and `written_at` is an audit stamp that no arithmetic reads. `append_attended` refuses `start`, `end`, `who` and `checked` with `AttendedSourceError`, and refuses a row with no author, no block, an unknown source, or non-numeric or negative minutes. `_attended_rows` applies the same test on the way back in, so an interval row appended past the hook by any other writer contributes zero hours rather than the span between its stamps. The four legacy rows in `runs/forge/attended.jsonl`, written under the old shape, therefore read as zero declared minutes and not as 0.555 hours; they are left in place as the record of what happened.

A block that finds no declared row naming it does not divide by nothing. It takes the grant's standing declaration of what one block costs a person, `GRANT_DECLARED_REVIEW_MINUTES_PER_BLOCK` (five minutes: the launch preflight plus the receipt read after it, fixed by the CLAIMS.md addendum of 2026-09-04 under FORGE-GRANT-cv_hall-2026-09-01), writes that row into the shared log under its own block id, and records `attended_source: "grant_default"` in its receipt. `attended_source` joins the receipt fields the grant fixes and takes `"declared"`, `"measured"`, `"mixed"`, `"grant_default"` or `"attended_hours_fn"`; a cycle receipt carries one entry per block in `attended_sources`. Writing the fallback as a row rather than keeping it inside one block's arithmetic is what keeps a multi-block cycle honest: the cycle takes attended hours as the maximum across blocks, so a fallback that left no row would let a five-block cycle claim one block's five minutes.

The ratio is unchanged in form: `run_lock_hours / attended_hours`, run-lock hours summed across blocks and attended hours the maximum, the floor still 6.0, `run_block` still reporting and never refusing, Clause B still reading VOID at the same two points. Two arithmetic details move with it. Hours are rounded once, into the receipt, and the ratio is taken from the unrounded values, because a receipt whose own two numbers do not divide to the ratio printed beside them is a receipt nobody can check. And an empty attended log now means something narrower than it did: not "nobody logged an hour" but "no row and no grant default", so `leverage_ratio_unmeasured` survives for receipts that carry no attended hours at all.

What this rule does not do is make the cv_hall grant's cycles pass. At the grant's own block ceiling of `max_secs` 1200, a block is 0.3333 machine-hours, and five declared minutes is 0.0833 attended hours: the ratio is exactly 4.0, every cycle reads VOID under `leverage_ratio_below_floor`, and adding blocks does not move it, because both sides grow together. Six machine-hours per attended hour at a twenty-minute block ceiling requires a declared review cost under 3.33 minutes per block. That is a live question for the grant, not something this clause settles by choosing a friendlier number: the fix that makes the floor reachable is longer blocks, several blocks per declared review interval, or a floor set against the block bounds it is applied to. Block 1 re-read under this clause is 1.7714, still VOID, and the ratification note's expectation that human minutes would put it "well above the 6:1 floor" is withdrawn.

`tests/test_forge_block.py::test_declared_attended_minutes_decide_the_block_ratio` fails by name when a block's wall clock can reach the attended column: it pins a twenty-minute block at ratio 4.0 with `ratio_ok` false on five declared minutes and 10.0 with `ratio_ok` true on two. `tests/test_forge_block.py::test_attended_row_refuses_an_interval_from_the_block_clock` fails by name when the write-side refusal is deleted, and `tests/test_forge_block.py::test_attended_hours_ignore_a_wall_clock_row_written_past_the_api` fails by name when the read-side filter is loosened. `tests/test_forge_block.py::test_block_with_no_declaration_takes_the_grant_declared_review_cost` fails by name when the fallback stops writing its row.

**Addendum, 2026-09-07 (Clause E), attended minutes are declared per review, over a batch of blocks.** Clause D decided that the denominator is human minutes and that only a person states them. It then had to say what a block does when nobody has stated any, and it answered with a standing per-block declaration: five minutes a block, written into the log by the block itself, reported as `attended_source: "grant_default"`. Clause D named the arithmetic that answer produces and did not settle it. At the cv_hall grant's own `max_secs` ceiling of 1200 a block is 0.3333 machine-hours against 0.0833 attended hours, exactly 4.0, and adding blocks moves nothing because both sides grow together. A floor of 6.0 was unreachable by construction, for every block, however the block ran.

Matthew ruled on 2026-09-04 at 09:30 (ratification note, `reports/macos-emulation-and-training/2026-09-03-RATIFICATION-DECISION.md`): a person reviews a batch of blocks in one sitting and declares those minutes once; the ratio for a cycle is the machine hours of the blocks a declaration covers divided by the declared minutes; blocks with no covering declaration read as unreviewed, not as free; the VOID reading stays.

An attended row is a declaration and names what it covers: `{author, minutes, source, covers, written_at}`, where `covers` is a non-empty list of block ids and `source` is still `"declared"` or `"measured"`. A block's attended hours are the covering declaration's hours prorated by that block's share of the covered blocks' machine hours, `declared_hours * h_i / sum(h_c for c in covers)`, which makes every block one declaration covers read the SAME ratio: the covered machine hours over the declared hours, however the machine hours fall inside the batch. Four twenty-minute blocks under one ten-minute declaration each read 8.0. A cycle sums both columns, where Clause D took the maximum of the attended one: under Clause D every block read the whole log, so summing would have multiplied one operator's hours by the block count, and under Clause E a block carries only its own share and the shares of one declaration add back up to the minutes declared.

Machine hours come from a block index, `runs/forge/blocks.jsonl`, one row per block that reached its receipt, `{block, run_lock_hours, receipt_path, written_at}`, appended by `run_block` before it reads the log. It is machine fact and no part of it is anybody's statement, which is why it is a separate file. It also decides which block ids exist: `append_attended` refuses a declaration naming an id the index has never held, because prorating a person's minutes across a block that never ran shrinks every real block's share and inflates its ratio, so a typo in a block id would read as leverage.

The per-block default is removed, not softened. `GRANT_DECLARED_REVIEW_MINUTES_PER_BLOCK` and `attended_source: "grant_default"` are gone from `src/forge/block.py`; no receipt on disk carried either, because no block ran between Clause D and Clause E. A block no declaration covers reads unreviewed: `attended_hours` null, `ratio_machine_per_attended` null, `ratio_ok` false, and a new receipt field `ratio_reason` carrying `"no covering declaration"`. Null is not zero and the receipt has to be able to say which. `ratio_reason` distinguishes the three ways a block can have no ratio: nobody reviewed it, the review was declared at zero minutes (`"covering declaration is zero minutes"`), or the block held the lock for no measurable time and took no share of a real review (`"block took no share of the covering declaration"`). A reason that named the wrong cause would send a reader hunting for a review that is not missing. `attended_source` now takes `"declared"`, `"measured"`, `"mixed"`, `"unreviewed"` or `"attended_hours_fn"`. The cycle receipt carries `ratio_reason` and `unreviewed_blocks` beside the ratio, and one unreviewed block makes the whole cycle unreviewed, because that block's machine hours are real while its review is unknown and a ratio over the rest would count the machine time and drop the review.

Clause B is unchanged in form and reads what Clause E gives it. Its two consultation points, immediately before a validated proposal registers and at the end of the proposal loop, take the covering declaration when there is one and read unreviewed when there is not; unreviewed returns `leverage_ratio_unmeasured`, which Clause B already reads VOID. `src/forge/loop.py::leverage` takes the reading from the declarations rather than from a receipt column, because a block receipt is written before anyone has reviewed the batch and its own answer is stale the moment a declaration lands. The cycle receipt is written from that same reading rather than recomputing it, so the ratio printed in the receipt cannot disagree with the ratio the verdict was settled on.

What this clause does not do is make a cycle pass without a person. A declaration can only name blocks that have run, so a cycle whose blocks finish before anyone reviews them reads unreviewed at both consultation points and registers nothing. A cycle that means to register has to have its review declared before its proposal loop ends. That is the consequence Clause E takes on in place of the 4.0 ceiling it removes, and it is stated here rather than left to be discovered. Block 1 of FORGE-GRANT-cv_hall-2026-09-01 reads unreviewed under this clause: 1.1371 as it ran, 1.7714 under Clause D's default, and now null with `ratio_reason` `"no covering declaration"` against unchanged run-lock hours of 0.2953. All three are VOID.

`tests/test_forge_block.py::test_one_declaration_over_four_blocks_reads_eight_to_one` fails by name when a declaration stops covering a batch or stops prorating by machine-hour share: it pins four full-length blocks under one ten-minute declaration at 8.0 with `ratio_ok` true, and an uneven two-block batch at a share proportional to lock hours. `tests/test_forge_block.py::test_blocks_with_no_covering_declaration_read_unreviewed` fails by name when an uncovered block reads a number instead of null. `tests/test_forge_block.py::test_declaration_naming_an_unknown_block_is_refused` fails by name when the index check is removed. `tests/test_forge_block.py::test_a_block_with_no_declaration_takes_no_default` fails by name when any per-block default returns. `tests/test_forge_loop.py::test_leverage_reads_the_declaration_written_after_the_blocks` fails by name when `leverage` stops reading the log a receipt was written before.

**Amendment, 2026-09-07 (Clause E), a covers list is scoped to one grant, and a declaration is a human's claim.** A skeptic replayed six adversarial paths against the Clause E code above on 2026-09-07 and two of them made `ratio_ok` read true with no genuine review behind the number. Both are closed here. The clause's arithmetic is unchanged; what changes is what a `covers` list is allowed to contain, and where a declaration is allowed to be written from.

*Padding across grants.* Proration divides a sitting's minutes by the covered blocks' machine hours, so every id a `covers` list names shrinks every other id's share. The block index was one flat namespace across every grant and every wall, and the only membership check was that an id EXISTED. Padding a genuine ten-minute review of one 1.0-machine-hour cv_hall block with one already-run 50.0-machine-hour block from the contra_wall grant took the target's share from 1.0/1.0 to 1.0/51.0, its attended hours from 0.16667 to 0.00327, and its reading from 6.0 (borderline, right at the floor) to 306.0. Fifty-one times the leverage, bought with no further minute of review, and both ids real. The fix is that a block index row now carries the grant its block ran under, `{block, run_lock_hours, grant_entry, receipt_path, written_at}`, taken from the plan's grant anchor. `run_block` can always supply it because a plan with no anchor is refused at `no_grant_anchor` before any row is written. `append_attended` refuses a `covers` list whose blocks do not all carry the same `grant_entry`, and refuses a declaration whose stated `grant_entry` disagrees with what the index says its blocks ran under; the accepted row records the grant it was scoped to, so the log says what the arithmetic assumed. `resolve_attended_hours` and `read_block_leverage` prorate within one grant: a declaration is read only when its grant matches the block's, and inside a declaration only same-grant covered blocks enter the denominator. That second half is what defends a row hand-written past the API, and its error runs in the conservative direction, since dropping a foreign block from the denominator can only make a target's attended hours LARGER and its ratio SMALLER. An attended row with no `grant_entry` is a third superseded shape beside the Clause D interval and the Clause D per-block row: `_attended_rows` drops it, so the blocks it names read unreviewed rather than free. An index row with no grant is dropped by the same reasoning, which makes its block read as one the index never held.

*Who wrote the declaration.* `append_attended` validates a declaration's shape and cannot see who called it. `author` is a string; a script passing `author="ci-bot"` produced a valid declaration and a block reading `ratio 24.0, ratio_ok true`, indistinguishable from a person's. No automated call site existed in `src/` or `scripts/` at the time, but that was a fact about which scripts happened to exist rather than a property the code enforced. A library function cannot fix this, so the boundary is a new entry point, `src/forge/attend.py`, run as `python -m src.forge.attend --author NAME --minutes N --covers ID [ID ...]`, which refuses to write when stdin is not a terminal unless the caller passes `--i-am-a-human-reviewing`. Stated plainly, because overstating it would be the same error the clause exists to correct: **a declaration is a human's claim about minutes a human spent, and the code cannot verify it beyond this guard.** The flag is not authentication and proves nothing about who is at the keyboard; a script can pass it as easily as a person. What it does is make an interactive session pass without ceremony while an automated writer has to state, in a command line that appears in a shell history and a process list, that a person is standing behind the minutes. It is a tripwire against a declaration appearing as a side effect of some other automation, not a wall against a determined one. The grant's leverage ratio has a human number in its denominator, and nothing in this repository can make that number honest.

`tests/test_forge_block.py::test_every_block_index_row_names_its_grant` fails by name when the index row's grant requirement is removed, and takes the two tests below with it. `tests/test_forge_block.py::test_a_declaration_cannot_span_two_grants` fails by name when the write-side multi-grant refusal is deleted, and pins both the refused 306.0 padding and the accepted 12.0 same-grant two-block batch, so what is refused is the second grant and not the batch. `tests/test_forge_block.py::test_proration_counts_only_the_declarations_own_grant` fails by name when the read-side scoping is dropped. `tests/test_forge_attend.py::test_a_non_interactive_caller_is_refused_without_the_human_flag` fails by name when the TTY guard is deleted, and `tests/test_forge_attend.py::test_the_human_flag_lets_the_same_declaration_through` pins the guard's limit rather than a property it does not have: the same `ci-bot` author writes successfully once the flag is passed.


**Addendum, 2026-09-08 (Clause F), the third stage-2 verdict, and the rule that returns it.** Section 3's gate above gives stage 2 two readings: the pre-registered metric beats the matched control by the pre-registered threshold and reads MECHANISM_VALIDATED, or it does not and reads MECHANISM_FAIL. A grant whose blocks run cleanly and land between them has no word for what happened, so it reports that the mechanism was ruled out. MECHANISM_INDETERMINATE is added beside the two, and neither of them is renamed: Section 6's one-way door forbids renaming the verdict words `MECHANISM_VALIDATED/FAIL` and permits addenda, and this is one. The cost of not having it is on the record. The five spent blocks of FORGE-GRANT-cv_hall-2026-09-01 put the whole range of their registered gate metric at one column (`ortho_cols_improved` 53, 54, 53, 53, 54, `CLAIMS.md:1099`, `:1110`) against a registered threshold of 8, so every ordered pairing of them reads MECHANISM_FAIL, and `tests/test_forge_loop.py::test_stage2_is_unreachable_from_the_five_committed_pilot_readings` already pins that stage 2 was arithmetically unreachable from those readings before block 1 launched.

Stage 2 now reads one of two rules and the frozen proposal says which, so the rule a gate runs is fixed before the pilot rather than by what the runner hands it. The threshold rule is unchanged in form, code and verdicts, and stays the default for a proposal that registers no floor. The interval rule is registered by a proposal carrying `gate.stage2.delta_min` (or `gate.stage2.rule: "interval"`), and is the grant 2 design's (`reports/macos-emulation-and-training/2026-09-08-forge-grant-2/design.md` section 2, amended by `design-r2.md` sections 1 to 3). With `S` the per-block decision statistic, `m` blocks an arm, `n` blocks and `k` arms in the grant, and `sigma_pool` the pooled within-arm sd of `S` on `n - k` degrees of freedom:

```
D    = mean(S_a) - mean(S_b)
SE   = sigma_pool * sqrt(1/m_a + 1/m_b)
CI   = D  plus or minus  t(0.975, n - k) * SE
```

MECHANISM_VALIDATED iff the interval lies wholly above `delta_min`, MECHANISM_FAIL iff wholly below, MECHANISM_INDETERMINATE iff it straddles it. Both comparisons are strict, so an interval whose limit sits exactly on `delta_min` reads INDETERMINATE, which is the boundary the design's own power arithmetic uses: at a true gap of exactly `delta_min` the rule validates 2.5 percent of the time at every block count, because that is the size of a one-sided 2.5 percent test at its own null, so no budget buys MECHANISM_VALIDATED there and no grant may promise one. **Blocks are the unit of replication and rows are not.** The progress rows inside a block are one decaying cumulative series rather than replicates, so counting them as observations inflates the degrees of freedom by 16x on the grant 1 shape and shrinks the half-width by about a factor of five; `tests/test_forge_interval.py::test_rows_are_not_the_unit_of_replication` prices that difference, and it flips a reading from INDETERMINATE to MECHANISM_VALIDATED.

The arithmetic is `src/forge/interval.py`, which computes its own Student t quantile (nothing under `src/forge/` imports scipy, and the verdict turns on the fourth decimal of `t(0.975, 18) = 2.10092`) and holds the three verdict strings `src/forge/loop.py` imports rather than re-declaring. `forge_gate` takes an optional `pooled_readings` argument carrying every arm's blocks in the grant, because `k` and the degrees of freedom are properties of the grant and not of the pair being compared: the design's 21-block figures are k = 3 numbers, and a gate handed only the pair reports the k = 2 reading and says so in `stage2_interval["k_arms"]`. Every path on which the rule cannot be read is VOID and never a verdict: an absent `delta_min`, a reading with no `block_values`, a `None` among them (the BL-2 absent-metric reading of commit `8bda65b`, on a block series instead of a scalar), or a pool with no degrees of freedom. A proposal registered under the interval rule is never judged under the threshold rule as a fallback.

How a proposal comes to carry the rule. `src/forge/proposal.py` builds every frozen `gate.stage2` from the arm's registered `gate_fn` through `src/forge/registry.py`'s `gate_metric`, `gate_threshold` and `gate_rule`, in one function, so the metric the shared-channel invariant checks and the rule the gate runs are read off the same string. `gate_rule` reads the interval rule for a metric in `registry.INTERVAL_GATE_METRICS`, which holds `cells`, the key the per-block statistic `S` is the time average of, and the number to the right of `>=` is then `delta_min` rather than a threshold; an interval-rule proposal carries `rule`, `delta_min` and no `threshold` key, and the refuter's vacuity check reads the floor under the rule the proposal registered. Every arm in the second cv_hall grant's pool (`baseline`, `ortho`, `gate_opener`) registers `cells>=179.1`, 1.0 `sigma_prior` in cells at 1000 second blocks, so the pool is compared on one key under one rule by construction. Any other metric reads the threshold rule in its original shape, and an arm with no `gate_fn` carries `registry.NO_GATE_METRIC`, a name no progress row emits, so it reads VOID. `ortho_cols_improved` is retired rather than recalibrated: `registry.RETIRED_GATE_METRICS` carries the receipt and `retired_gate_metric_violations` refuses it at any threshold, with `tests/test_forge_registry.py::test_a_retired_gate_metric_cannot_come_back_at_a_lower_threshold` pinning that. The Section 2c example above still prints `"gate_fn": "ortho_cols_improved>=8"` for `ortho`; it is the dated pre-registration of 2026-09-01 and is left as written, the registry is the live value.

Three things this clause does not do. It does not change registration: `forge_cycle` registers a MECHANISM_VALIDATED survivor and nothing else, and an INDETERMINATE proposal discards under its own verdict as its reason. It does not rename the cycle-level stop string `ALL_VOID_OR_FAIL`, which is cited in landed receipts and whose renaming is a separate ruling. And it wires no runner: nothing in the tree assembles a per-block `S` series into a reading yet, so no cycle can reach the interval rule until the grant 2 block runner passes `block_values`. A proposal that registers no floor keeps reading the threshold rule exactly as before; a proposal built from a pool arm registers the interval rule and, through the default reading function, reads VOID at `PILOT_BLOCK_VALUES_ABSENT` until the series is supplied, never a threshold verdict.

`tests/test_forge_loop.py::test_interval_rule_reads_indeterminate_on_the_five_committed_readings` fails by name when the straddle branch is collapsed back into MECHANISM_FAIL, reading the five committed blocks against a reference arm at their own mean. `::test_interval_rule_is_indeterminate_at_a_gap_of_exactly_delta_min` fails when the interval is replaced by a point comparison of `D` against the floor. `::test_a_proposal_registering_delta_min_never_falls_back_to_the_threshold` fails when a missing block series falls back to the threshold rule. `tests/test_forge_gates.py`'s `FORGE_REGISTRY` carries `forge_gate.interval` keyed on MECHANISM_INDETERMINATE, because neither of its existing `forge_gate` entries can observe a rule that has stopped being able to return the third verdict.

## 5. Build order and effort (Phase 2, one live writer)

| # | piece | commit subject | est. |
|---|---|---|---|
| 0 | tree pin | **No stash (denied by policy and this repo's incident class).** The "dirty tree" seen during drafting was the run-lock prerequisite (DO-5) being built; it committed as `fa289d4` with its gate green. Step 0 = wait for DO-5's Pool and Floor commits, verify `git status` clean, run `make test-fast --deselect tests/test_night2_runner.py::test_dry_run_passes_live`, record the count in `PROGRESS.md` as the baseline. Operator-run. | 0.2 h |
| 1 | (a) | `forge: STALLED verdict from wall manifests and the stall watchdog, journaled to the engine` | 2.3 h |
| 2 | (b) | `forge: diagnosis bundle for progress-shaped and receipt-shaped walls` | 2.5 h |
| 3 | (c) | `forge: mechanism registry and index-only arm selection` | 1.5 h |
| 4 | (e) | `forge: FORGE ledger writer with vocabulary and no-clear-rate checks` | 1.0 h |
| 5 | (f) | `forge: bounded block runner with wrongful-reset watchdog and positive control` | 2.0 h |
| 6 | (d) | `forge: propose, pilot, gate and review loop over the registry` | 3.0 h |
| 7 | spec+grants | `forge: land the specification, two wall manifests and two block-grant entries` | 0.5 h |
| 8 | live | two cycles, ≈100 min machine time each, overlapped with 6 where (f) is done | 2.0 h |

Total ≈15.1 h against the window ending 08:27; steps 0-5 must be green by 02:00 or step 6
ships fixture-tested only and the live protocol runs (a)-(c) plus one (f) positive-control
block per wall. (f) precedes (d) because (d)'s pilots are (f) blocks. Step 0 is Matthew's
call at ratification (committing the WIP is allowed), but the ten
`tests/test_go_explore_chain.py` failures must then be fixed before step 1; they are code,
not environment state, and are not excluded by name.

**Test gate, every commit.** `make test-fast` (`Makefile:164`): the step-0 count (expected
6062 passed, 0 failed on clean `e9fcf13`, per `PROGRESS.md`) + every test added above, zero
failures, zero new skips. `make test` prerequisites (`Makefile:161`: `rust-check
unsafe-inventory-check clear-lint purity-check mistakes-check`) green. The slow suite may
run; `tests/test_night2_runner.py::test_dry_run_passes_live` is excluded **by name** with
`--deselect`, per `PROGRESS.md` (environment state, DO-19); any other slow failure is a
FAIL. Before each commit, two greps at zero hits: the diff for
the attribution patterns the build rules name (this copy does not repeat them; the reports-directory original does), and `check_vocabulary` over every new `.md` and docstring.

## 6. One-way doors vs two-way doors

**One-way.** (1) The FORGE status vocabulary (`FORGE-PENDING-VALIDATION`,
`FORGE-VALIDATED-MECHANISM`, `FORGE-VOID`, `FORGE-GRANT`) and the verdict words
`STALLED/WATCHING/ADVANCING/UNMEASURED`, `MECHANISM_VALIDATED/FAIL`, `PREMISE_CROSSED/STALE`:
once cited elsewhere they cannot be renamed, only addended. (2) The registry entry schema
(§2c) once a second arm is registered: every later gate and receipt keys on those fields.
(3) The FORGE-GRANT entry: its bounds and receipt fields are the ruling's terms; loosening
them is a new ruling, not an edit. (4) The wrongful-reset definition: an artifact banked
under a weaker definition is fabricated under a stronger one. (5) The wall-manifest schema (§2a) once a verdict citing it lands in `CLAIMS.md`.

**Two-way.** Thresholds (`MIN_TERMINAL=3`, `K=3`, repair rounds 2, pilot 1200 s / 2.0M
steps), manifest *membership* (adding a run is an addendum, not a schema change), the
selector's agentic form, `src/forge/` and `runs/forge/` layout, `ratio_ok` reported-not-refused, the step-0 stash, `instrument`-kind proposals (§7).

## 7. Not decided, and the three sentences most likely wrong

**Not decided here.** Whether an instrument repair (contra's broken hp observable,
`A6_RECEIPT.json`) is a Forge mechanism or out of scope (PA open question 3); whether piece
(b) gets a reusable RAM-probe library or each wall keeps needing an A-series script (SD open
question 3); whether the agentic selector replaces the table lookup; the K0 fork (PA open
question 1, parked as pickable, uncertified); whether cv_hall's manifest grows to the runs
behind CLAIMS.md's "five arms" once they are located.

**Most likely wrong, with the receipt that settles each.**
1. *"`MIN_TERMINAL=3` with `best_seen <= prior_best` is a stall, not three runs that each
   ran out of clock."* All three cv_hall members hit their deadline still finding cells
   (`stall_flat_windows=0`, SD finding 8); "no run beat 767" is what a longer run could
   falsify. Receipt: the first cv_hall pilot block's tail, where `max_gx_in_max_area > 767`
   inside 1200 s means the rule confused budget exhaustion with a wall, and `MIN_TERMINAL`
   must also require a per-member `elapsed_s` floor (two-way door).
2. *"A 1200 s / 2.0M-step pilot can produce a non-VOID stage-1 reading on the Castlevania
   hall."* Ortho took 120 s to pin and 5401 s to bank 37,345 selections (`CLAIMS.md:226`;
   PS open question 4). Receipt: the first cv_hall block's counter reading, FIRED with
   `n_obs>0`, or INERT, in which case the budget doubles once.
3. *"On-disk receipts alone let a bundle assign `mechanism_class` without a fresh probe."*
   Both walls' classes came from bespoke A-series scripts (SD findings 13, 15). Receipt:
   `ram_observables.certainty` on both bundles tonight reads `not_probed`; a refuter
   rejecting a proposal for lacking a probe the bundle could not supply means the class was assigned on thinner evidence than the vocabulary implies, and (b) needs the probe library.
