"""Re-verify the contra_lock2 wall-tape replay receipt: zero life losses,
gx exactly 3072, never above it.

PROVENANCE -- Reconstruction 2026-12-18 -- the original
runs/contra_lock2/_LANDING/replay_check.py is absent from the repo and
git history; this tool was rebuilt from the ledger citations and
replay_sweep conventions. It has NOT produced the banked receipt; re-run
it against the tape set to re-establish the exhibit.

WHAT THE CITATIONS SAY THE ORIGINAL DID (the spec this file implements):

  CLAIMS.md:3424 and docs/research/CONTRA_LOCK2_2026-08-27.md:483/533/623:
  the three longest wall tapes from each of the four runs (B-O1, B-O2,
  B-O3, B-O4 -- twelve tapes, 1,254 to 1,507 actions, all carrying
  root_id "entrance") replayed from `roms/Contra (USA)_start.state.bin`
  on a fresh `Pool(num_workers=1, frame_skip=4)` with the solver's own
  ordering (`set_headless` -> `set_skip_preprocess` -> `reset_all` ->
  `load_worker_state` -> rooting NOOP). Result banked: 12/12 reach gx
  exactly 3072, 0/12 exceed it, and 12/12 hold `lives` at 2 from first
  action to last -- `first_life_change_at: null` everywhere.

  So the predicate is TWO-part, and both halves are from the citations:
  (1) ZERO LIFE LOSSES -- the lives count never decreases below its
  start (the receipt is stronger than that and reports NO change at
  all, which is what `first_life_change_at: null` asserts; this tool
  asserts the loss half hard and reports the no-change half as a
  separate field); (2) the run reaches the documented wall -- final gx
  exactly 3072, max gx never above it. Nothing else is claimed; the
  solver's `is_clear` is deliberately NOT part of this predicate: on
  this profile `level_key: []` makes `is_clear`'s opening test
  `() > ()`, a constant False (configs/contra.yaml documents this), so
  a clear hook could never have fired and the receipts never claim one.

WHY THESE ADDRESSES (the repo's own witnessed bytes, not new ones):

  lives  $0032 -- `configs/contra.yaml` `solve.lives` (3-probe
  re-verified 2026-08-10, "starts at 2, decrements on death") and the
  same constant nes_core's `ContraReward::RAM_LIVES` carries. The
  config's own comment names $0090 as REFUTED (an animation byte that
  free-runs 0->1->2 after lives hits 0) and $002C as measured inert;
  neither is used here.
  gx     ($0064 << 8) | $0065 -- `configs/contra.yaml`
  `solve.progress: {lo: 0x0065, hi: 0x0064}`, re-verified 2026-08-10 by
  the 3-probe protocol, the pair the gx-3072 wall itself is receipted
  against. Both are read FROM THE PROFILE at run time so this tool can
  never silently diverge from what the repo witnesses.

TORN READS. gx is a two-byte read and this game's page byte is updated
one instruction after its low byte (the gx-767 phantom, solver §12). A
sample taken between the two stores is a position the game was never
in -- on this wall a tear could fabricate gx > 3072 and fail a good
tape. So gx is filtered by the solver's own reject-only
`progress_glitch` under the profile's `smooth: hampel` mode, and every
rejected sample is counted and reported (`progress_glitches`) rather
than silently dropped -- the same discipline the run telemetry's
`progress_glitches: 0` line was held to.

BINARY PROVENANCE. Per run: the machine is read from that run's own
`archive.stats.json` `hw_provenance` (hw_flags, frame_skip,
nes_core.sha256_16) when it exists -- recorded beats assumed, and the
tier used is stated per run. The replaying core is hashed once via the
same resolution `replay_sweep.replaying_core_hash` uses, each verdict
carries `core_match` against its run's recorded hash (None = not
evaluated, never guessed), and the whole run is flagged against the
campaign core the research document pins (`54366c20d32f71cc`) --
cross-build tape replay is documented as untrustworthy for this game,
so a core that is neither the recorded one nor the documented one is
STATED, never absorbed. The root blob is hashed and compared against
the start-state sha256 the research document prints; a mismatch fails
the gate unless --allow-undocumented-root says the caller re-rooted on
purpose.

TAPE SOURCE. The twelve tapes were banked inside the runs' archives, so
this tool reads each run's `traces.pkl` (cell key -> trace record; the
record's element 1 is the action trace) and takes the --per-run longest
traces whose cell key sits in the top gx bucket -- the wall. archive.pkl
is NOT loaded: traces.pkl carries everything needed (key, trace,
root_id) and does not cost a multi-GB unpickle. A cell is "wall" the
way the campaign counted it: `land_verify`'s `wall=` count is cells at
the top gx bucket, and `key[-1]` is the gx bucket (the lock predicate's
own `key[-1] >= topgx - band` reads the same slot).

USAGE -- COMPUTE-BOUND, run exclusively:

    .venv/bin/python scripts/replay_check.py \\
        --out runs/replay_check/report.json

Point --runs-root elsewhere to audit a different landing; --list
displays what would be replayed without touching the emulator.

The emulator import is lazy (inside `main`), matching
scripts/replay_sweep.py, so every bookkeeping function here is
unit-testable with no ROM and no nes_core.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional, Sequence

REPO = Path(__file__).resolve().parent.parent

# ---- documented constants (docs/research/CONTRA_LOCK2_2026-08-27.md
# header; every one is checked against the artifacts actually used and
# every disagreement is REPORTED, never absorbed) -----------------------

#: nes_core the campaign ran under (document header).
DOCUMENTED_CORE_SHA16 = "54366c20d32f71cc"
#: ROM and start state the receipt names, with their recorded digests.
DOCUMENTED_ROM = "roms/Contra (USA).nes"
DOCUMENTED_ROM_SHA256 = (
    "26541a5550ee22deeb3d5484e4a96130219b58cff74d068fb1eb6567fa5e5519")
DOCUMENTED_ROOT_STATE = "roms/Contra (USA)_start.state.bin"
DOCUMENTED_ROOT_STATE_SHA256 = (
    "b99f9be8e0266f6dbe8ac71bc591b0deec08e66e7925707d265965a4aab922c3")
#: The wall itself (gx // 16 == bucket 192, receipted as bucket 192
#: across all six archives).
WALL_GX = 3072
GX_BUCKET = 16
#: frame_skip the citation names explicitly (`Pool(num_workers=1,
#: frame_skip=4)`); used when a run's own provenance does not record one.
DOCUMENTED_FRAME_SKIP = 4
#: The four runs the twelve tapes came from. Discovery is by
#: traces.pkl, not by this list; the list is what a run dir is checked
#: against so an unexpected archive cannot blend in silently.
EXPECTED_RUNS = ("B-O1", "B-O2", "B-O3", "B-O4")
#: Sub-archive dirs that are NOT one of the four runs (land_verify
#: counts B-O3's control archive as its own line; `smoke` is B-O4's;
#: A-fals is the refuted 7th approach whose tapes are KNOWN to die).
EXCLUDED_RUN_DIR_NAMES = {"control_off", "smoke", "a-fals"}
#: Name parts that mark a directory as not a live claim (replay_sweep's
#: rule, reused verbatim).
QUARANTINE_MARKERS = ("INVALID", "quarantine")

NOOP = 0


@dataclass
class TapeSpec:
    """One wall tape selected for replay, with everything the verdict
    row needs BEFORE the emulator runs."""
    run: str                 # run-dir name (B-O1..B-O4 expected)
    run_dir: str             # dir traces.pkl came from, repo-relative
    cell_key: tuple          # the archive cell key (key[-1] = gx bucket)
    root_id: str             # "entrance" for every wall trace, receipted
    trace: bytes             # action indices, element 1 of the record
    n_actions: int
    trace_sha16: str         # sha256_16 of the trace bytes
    root_path: str           # resolved root blob
    root_sha16: Optional[str]
    root_source: str         # provenance tier the root was resolved at
    recorded_root_lives: Optional[int]   # roots.json's word, when it has one
    hw_flags: tuple
    frame_skip: int
    recorded_core_sha16: Optional[str]   # run's archive.stats.json word


@dataclass
class Verdict:
    run: str
    tape: str                # short display name: run/trace_sha16
    status: str              # PASS | FAIL | ERROR
    reason: str
    n_actions: int = 0
    root_sha16: Optional[str] = None
    trace_sha16: Optional[str] = None
    start_lives: Optional[int] = None
    first_life_change_at: Optional[int] = None   # null on the receipt
    first_life_loss_at: Optional[int] = None     # the hard predicate
    end_gx: Optional[int] = None
    max_gx: Optional[int] = None
    progress_glitches: int = 0
    core_match: Optional[bool] = None


# ---- discovery ---------------------------------------------------------

def discover_runs(runs_root: Path) -> list[Path]:
    """Directories under `runs_root` that hold a traces.pkl -- one per
    run -- excluding the sub-archives and quarantine-marked names the
    receipts do not count among the four runs.

    Depth-unbounded glob rather than a hardcoded B-O*/run1 layout: the
    receipts list B-O2 as a bare dir and B-O1 as run1/, so the layout
    is not assumed, it is read."""
    if not runs_root.is_dir():
        return []
    out: list[Path] = []
    for tp in sorted(runs_root.glob("**/traces.pkl")):
        d = tp.parent
        rel = str(d.relative_to(runs_root))
        parts = {p.lower() for p in d.relative_to(runs_root).parts}
        if parts & EXCLUDED_RUN_DIR_NAMES:
            continue
        if any(m.lower() in rel.lower() for m in QUARANTINE_MARKERS):
            continue
        out.append(d)
    return out


def select_wall_tapes(records: dict, per_run: int) -> list[tuple]:
    """The longest traces whose cell sits in the TOP gx bucket.

    `records` is traces.pkl: cell key -> (root_id, trace, ...) -- the
    7-tuple (plus optional 8th/9th elements) observe() writes; element 1
    is the trace. The wall is the campaign's own definition (cells at
    the top gx bucket); length comes from the trace itself, which IS
    best_steps for the banking record.

    Returns [(cell_key, rec)] longest-first, at most `per_run`.
    """
    if not records:
        return []
    top = max(int(k[-1]) for k in records)
    wall = [(k, rec) for k, rec in records.items() if int(k[-1]) == top]
    wall.sort(key=lambda kr: -len(kr[1][1]))
    return wall[:per_run]


def read_run_provenance(run_dir: Path) -> dict:
    """The run's recorded machine, from `archive.stats.json`
    `hw_provenance` (stamped by go_explore_solve.flush). Empty dict when
    the run records nothing -- 'assumed' must be distinguishable from
    'recorded', so the caller reports which tier it used."""
    p = run_dir / "archive.stats.json"
    try:
        rec = json.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    hp = rec.get("hw_provenance")
    return hp if isinstance(hp, dict) else {}


def resolve_root(run_dir: Path, root_id: str,
                 fallback: Path) -> tuple[Path, Optional[int], str]:
    """(root blob path, recorded lives, provenance tier) for a trace.

    Tier 1 -- the run's own roots.json entry for this root_id (the
    solver's `self.roots`, flushed as {path, start_wd, lives}).
    Tier 2 -- the documented start state the citations name.
    The tier is returned so a verdict row can never present a
    documented fallback as the run's own record."""
    rj = run_dir / "roots.json"
    try:
        roots = json.loads(rj.read_text())
    except (OSError, ValueError):
        roots = {}
    info = roots.get(root_id) if isinstance(roots, dict) else None
    if isinstance(info, dict) and info.get("path"):
        p = Path(info["path"])
        if not p.is_absolute():
            p = REPO / p
        lives = info.get("lives")
        return (p, int(lives) if isinstance(lives, (int, float)) else None,
                f"run roots.json ({rj})")
    return (fallback, None, "documented start state (roots.json had "
            f"no entry for root_id {root_id!r})")


# ---- the predicate (pure; no emulator) ---------------------------------

def judge(samples: Sequence[tuple], start_lives: int,
          wall_gx: int) -> dict:
    """Apply the two-part cited predicate to a replay's samples.

    `samples` is [(step, lives, gx, gx_hi, gx_lo)] -- ACCEPTED gx samples
    only (torn reads are counted separately by the caller and never
    become state). Pure so the predicate is testable without a ROM.

    Returns the fields a verdict row carries. PASS iff no life loss AND
    the run ends on the wall exactly (final accepted gx == wall AND max
    accepted gx == wall -- reaching 3072 and never exceeding it).
    """
    first_life_change: Optional[int] = None
    first_life_loss: Optional[int] = None
    max_gx: Optional[int] = None
    end_gx: Optional[int] = None
    for step, lives, gx, _hi, _lo in samples:
        if first_life_change is None and lives != start_lives:
            first_life_change = step
        if lives < start_lives and first_life_loss is None:
            first_life_loss = step
        if max_gx is None or gx > max_gx:
            max_gx = gx
        end_gx = gx
    reasons = []
    if first_life_loss is not None:
        reasons.append(f"life loss at step {first_life_loss} "
                       f"(lives {start_lives} -> below)")
    if end_gx != wall_gx:
        reasons.append(f"final gx {end_gx} != {wall_gx}")
    elif max_gx is not None and max_gx > wall_gx:
        reasons.append(f"gx exceeded {wall_gx} (max {max_gx})")
    return {
        "first_life_change_at": first_life_change,
        "first_life_loss_at": first_life_loss,
        "end_gx": end_gx,
        "max_gx": max_gx,
        "ok": not reasons,
        "reason": ("zero life losses; gx reached the wall exactly and "
                   "never exceeded it" if not reasons
                   else "; ".join(reasons)),
    }


def evaluate_gate(verdicts: Sequence[Verdict], min_scored: int = 1,
                  n_undocumented_root: int = 0,
                  allow_undocumented_root: bool = False) -> tuple[bool, str]:
    """The gate. Every tape must PASS -- a receipt re-established from
    eleven of twelve tapes is not the receipt -- and a floor applies so
    an all-ERROR run cannot pass on zero verified tapes (the
    NOT-EVALUABLE sharpening replay_sweep shipped 2026-12-18).

    Core mismatches are counted into the message but never into the
    decision (replay_sweep's rule); an undocumented root blob IS in the
    decision unless --allow-undocumented-root, because replaying a
    different start state verifies nothing about this receipt."""
    failed = [v for v in verdicts if v.status in ("FAIL", "ERROR")]
    passed = [v for v in verdicts if v.status == "PASS"]
    scored = len(passed) + len([v for v in verdicts if v.status == "FAIL"])
    mismatch = [v for v in verdicts if v.core_match is False]
    msg = (f"{len(passed)}/{len(verdicts)} verified with zero life losses "
           f"on the wall; {len(failed)} failure(s)")
    if failed:
        msg += ": " + ", ".join(v.tape for v in failed[:6])
    if mismatch:
        msg += f"; {len(mismatch)} tape(s) with core mismatch"
    if n_undocumented_root:
        msg += (f"; {n_undocumented_root} tape(s) replayed from a root "
                f"blob that is NOT the documented start state")
    if scored < min_scored:
        return False, (f"GATE NOT EVALUABLE: only {scored} scored tape(s) "
                       f"(PASS+FAIL; floor --min-scored={min_scored}). "
                       "Nothing was verified. " + msg)
    ok = not failed and (n_undocumented_root == 0 or allow_undocumented_root)
    return ok, msg


def sha256_16(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def sha256_full(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def print_summary(verdicts: Sequence[Verdict]) -> None:
    """The summary table -- verdict rows above it were printed as they
    landed, replay_sweep's streaming style."""
    print(f"\n{'run':6s} {'status':6s} {'actions':>7s} {'end_gx':>7s} "
          f"{'max_gx':>7s} {'lives':>5s} {'chg@':>5s} {'loss@':>5s} "
          f"{'glitch':>6s}  tape")
    for v in verdicts:
        def f(x, w):
            return "" if x is None else f"{x:>{w}}"
        print(f"{v.run:6s} {v.status:6s} {v.n_actions:7d} "
              f"{f(v.end_gx, 7)} {f(v.max_gx, 7)} "
              f"{f(v.start_lives, 5)} {f(v.first_life_change_at, 5)} "
              f"{f(v.first_life_loss_at, 5)} {v.progress_glitches:6d}  "
              f"{v.tape}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs-root", default="runs/contra_lock2",
                    help="campaign root holding one traces.pkl per run "
                         "(default: the documented runs/contra_lock2 "
                         "layout)")
    ap.add_argument("--per-run", type=int, default=3,
                    help="longest wall tapes taken per run (the receipt's "
                         "twelve = 3 x 4 runs)")
    ap.add_argument("--root-state", default=DOCUMENTED_ROOT_STATE,
                    help="fallback root blob when a run's roots.json does "
                         "not name one (default: the documented start "
                         "state)")
    ap.add_argument("--profile", default="configs/contra.yaml",
                    help="solve profile supplying rom/action_space/"
                         "frame_skip and the witnessed lives+progress "
                         "addresses")
    ap.add_argument("--rom", default=None,
                    help="override the profile's rom (the documented ROM "
                         "is the default via the profile)")
    ap.add_argument("--wall-gx", type=int, default=WALL_GX,
                    help="the documented wall gx the end condition "
                         "asserts (3072)")
    ap.add_argument("--gx-bucket", type=int, default=GX_BUCKET,
                    help="gx bucket width the cell keys were built with")
    ap.add_argument("--min-scored", type=int, default=1,
                    help="floor of scored tapes (PASS+FAIL) below which "
                         "the gate fails as NOT EVALUABLE")
    ap.add_argument("--allow-undocumented-root", action="store_true",
                    help="pass when re-rooting on a blob other than the "
                         "documented start state; without it such a run "
                         "fails the gate (it verifies nothing about the "
                         "banked receipt)")
    ap.add_argument("--out", default="runs/replay_check/report.json")
    ap.add_argument("--stamp", default="unstamped",
                    help="caller-supplied timestamp (kept out of the code "
                         "so the report is reproducible)")
    ap.add_argument("--limit", type=int, default=0,
                    help="cap total tapes (debug)")
    ap.add_argument("--list", action="store_true",
                    help="show discovered runs and selected tapes, no "
                         "emulator")
    args = ap.parse_args(argv)

    runs_root = REPO / args.runs_root
    runs = discover_runs(runs_root)
    if not runs:
        print(f"[replay_check] no run dir with traces.pkl under "
              f"{runs_root} -- the campaign artifacts are gitignored; "
              "nothing to verify here", file=sys.stderr)
        return 2

    unexpected = [r.name for r in runs if r.name not in EXPECTED_RUNS]
    if unexpected:
        print(f"[replay_check] NOTE: run dir(s) outside the receipt's "
              f"four runs: {', '.join(unexpected)}", flush=True)

    # ---- witnessed addresses: the profile's own words, never new ones --
    import yaml
    profile = yaml.safe_load((REPO / args.profile).read_text()) or {}
    solve = profile.get("solve") or {}
    lives_addr = solve.get("lives")
    prog = solve.get("progress") or {}
    gx_lo, gx_hi = prog.get("lo"), prog.get("hi")
    smooth = prog.get("smooth", "off")
    if lives_addr is None or gx_lo is None or gx_hi is None:
        print(f"[replay_check] {args.profile} does not witness "
              f"solve.lives / solve.progress lo+hi -- refusing to guess "
              f"an address the profile does not carry", file=sys.stderr)
        return 2
    lives_addr = int(lives_addr)
    gx_lo, gx_hi = int(gx_lo), int(gx_hi)

    specs: list[TapeSpec] = []
    run_provenance_tier: dict[str, str] = {}
    for run_dir in runs:
        records = pickle.loads((run_dir / "traces.pkl").read_bytes())
        prov = read_run_provenance(run_dir)
        run_provenance_tier[str(run_dir.relative_to(REPO))] = (
            "recorded (archive.stats.json hw_provenance)" if prov
            else "assumed (no archive.stats.json hw_provenance)")
        for key, rec in select_wall_tapes(records, args.per_run):
            root_id, trace = rec[0], rec[1]
            root_path, rec_lives, root_tier = resolve_root(
                run_dir, root_id, REPO / args.root_state)
            specs.append(TapeSpec(
                run=run_dir.name,
                run_dir=str(run_dir.relative_to(REPO)),
                cell_key=tuple(key),
                root_id=str(root_id),
                trace=bytes(trace),
                n_actions=len(trace),
                trace_sha16=hashlib.sha256(bytes(trace)).hexdigest()[:16],
                root_path=str(root_path),
                root_sha16=sha256_16(root_path),
                root_source=root_tier,
                recorded_root_lives=rec_lives,
                hw_flags=tuple(prov.get("hw_flags") or ()),
                frame_skip=int((prov.get("frame_skip")
                                or DOCUMENTED_FRAME_SKIP)),
                recorded_core_sha16=(
                    ((prov.get("nes_core") or {}).get("sha256_16"))
                    if prov else None),
            ))
    if args.limit:
        specs = specs[:args.limit]

    # The wall cross-check: the top bucket must be the documented wall.
    if specs:
        top_bucket = max(int(s.cell_key[-1]) for s in specs)
        if top_bucket * args.gx_bucket != args.wall_gx:
            print(f"[replay_check] WARNING: top gx bucket {top_bucket} x "
                  f"{args.gx_bucket} != documented wall {args.wall_gx} -- "
                  "this corpus is not the wall the receipt names; every "
                  "verdict below is about THAT corpus, not the receipt.",
                  file=sys.stderr)

    if args.list:
        print(f"{len(runs)} run(s); {len(specs)} tape(s) selected")
        for d, tier in run_provenance_tier.items():
            print(f"  {d}: machine provenance {tier}")
        for s in specs:
            print(f"  {s.run}  {s.n_actions:5d} actions  "
                  f"bucket={s.cell_key[-1]}  root={s.root_id}  "
                  f"root_sha={s.root_sha16}  trace_sha={s.trace_sha16}  "
                  f"core={s.recorded_core_sha16}  "
                  f"flags={list(s.hw_flags)}  root_src={s.root_source}")
        return 0

    if not specs:
        print("[replay_check] runs found but no wall tapes selected -- "
              "empty or unreadable traces.pkl", file=sys.stderr)
        return 2

    # ---- lazy emulator imports, per replay_sweep ------------------------
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from src.training.profile_utils import action_space_to_bitmasks
    from src.training.tape_replay import TapePlayer, load_root
    from scripts.go_explore_solve import progress_glitch
    from scripts.replay_sweep import replaying_core_hash

    rom_path = Path(REPO / (args.rom or profile.get("rom")
                            or solve.get("rom") or DOCUMENTED_ROM))
    bitmasks = action_space_to_bitmasks(profile["action_space"])

    # BINARY PROVENANCE, once, up front -- replay_sweep's discipline.
    replaying_sha, core_hash_error = replaying_core_hash()
    if replaying_sha is None:
        sys.stderr.write(
            "[replay_check] WARNING: could not hash the replaying "
            f"nes_core ({core_hash_error}). core_match is 'not "
            "evaluated' for every tape -- the provenance check is BLIND "
            "for this run, not passing.\n")
    core_is_documented = (replaying_sha == DOCUMENTED_CORE_SHA16)
    if not core_is_documented:
        sys.stderr.write(
            f"[replay_check] WARNING: replaying core {replaying_sha} is "
            f"not the campaign core the research document pins "
            f"({DOCUMENTED_CORE_SHA16}). Cross-build tape replay is "
            "documented as untrustworthy for this game; a divergence "
            "here is not evidence about the original receipt.\n")
    rom_sha = sha256_full(rom_path)
    rom_matches = rom_sha == DOCUMENTED_ROM_SHA256
    if not rom_matches:
        sys.stderr.write(
            f"[replay_check] WARNING: ROM {rom_path} sha {rom_sha} does "
            "not match the documented campaign ROM.\n")

    verdicts: list[Verdict] = []
    n_undocumented_root = 0
    for spec in specs:
        try:
            root_blob = load_root(Path(spec.root_path), list(spec.hw_flags))
            with TapePlayer(rom=str(rom_path), bitmasks=bitmasks,
                            frame_skip=spec.frame_skip,
                            hw_flags=spec.hw_flags) as pl:
                # The rooting NOOP frame establishes the lives baseline --
                # exactly what seed()/replay_verify order does.
                samples: list[tuple] = []
                glitches = 0
                hist: list[tuple] = []
                start_lives: Optional[int] = None
                for step, ram in pl.play(root_blob, spec.trace):
                    lv = int(ram[lives_addr])
                    if start_lives is None:
                        start_lives = lv
                    hi, lo = int(ram[gx_hi]), int(ram[gx_lo])
                    gx = (hi << 8) | lo
                    sample = (gx, hi, lo)
                    if progress_glitch(smooth, hist, sample):
                        glitches += 1     # counted, never used as state
                    else:
                        samples.append((step, lv, gx, hi, lo))
                    hist.append(sample)
            if start_lives is None:
                raise RuntimeError("replay produced no frames")
            j = judge(samples, start_lives, args.wall_gx)
            undocumented = spec.root_sha16 is not None and (
                spec.root_sha16 != DOCUMENTED_ROOT_STATE_SHA256[:16])
            if undocumented:
                n_undocumented_root += 1
            status = "PASS" if j["ok"] else "FAIL"
            reason = j["reason"]
            if undocumented:
                reason += ("; root blob is NOT the documented start "
                           "state (recorded in the report)")
            if spec.recorded_root_lives is not None \
                    and spec.recorded_root_lives != start_lives:
                reason += (f"; NOTE roots.json recorded lives "
                           f"{spec.recorded_root_lives}, root shows "
                           f"{start_lives}")
            verdicts.append(Verdict(
                run=spec.run, tape=f"{spec.run}/{spec.trace_sha16}",
                status=status, reason=reason,
                n_actions=spec.n_actions, root_sha16=spec.root_sha16,
                trace_sha16=spec.trace_sha16, start_lives=start_lives,
                first_life_change_at=j["first_life_change_at"],
                first_life_loss_at=j["first_life_loss_at"],
                end_gx=j["end_gx"], max_gx=j["max_gx"],
                progress_glitches=glitches))
        except KeyboardInterrupt:
            raise
        except BaseException as e:   # noqa: BLE001 -- one bad tape is one
            # ERROR row, never the end of the run (replay_sweep's rule;
            # BaseException because machine_from_profile-class helpers
            # abort with SystemExit, which is not an Exception).
            verdicts.append(Verdict(
                run=spec.run, tape=f"{spec.run}/{spec.trace_sha16}",
                status="ERROR", reason=f"{type(e).__name__}: {e}"[:160],
                n_actions=spec.n_actions, root_sha16=spec.root_sha16,
                trace_sha16=spec.trace_sha16))
        # core_match: against the run's own recorded hash; None when
        # either side is unknown -- never guessed.
        v = verdicts[-1]
        v.core_match = (None if replaying_sha is None
                        or spec.recorded_core_sha16 is None
                        else spec.recorded_core_sha16 == replaying_sha)
        print(f"  {v.status:5s} {v.run:6s} {v.n_actions:5d} actions  "
              f"{v.reason[:80]}", flush=True)

    ok, msg = evaluate_gate(verdicts, min_scored=args.min_scored,
                            n_undocumented_root=n_undocumented_root,
                            allow_undocumented_root=(
                                args.allow_undocumented_root))
    print_summary(verdicts)

    report = {
        "stamp": args.stamp,
        "provenance": (
            "Reconstruction 2026-12-18 -- the original "
            "runs/contra_lock2/_LANDING/replay_check.py is absent from "
            "the repo and git history; this tool was rebuilt from the "
            "ledger citations and replay_sweep conventions. It has NOT "
            "produced the banked receipt; re-run it against the tape "
            "set to re-establish the exhibit."),
        "predicate": ("zero life losses (lives never below its start) "
                      "AND final gx == wall AND max gx <= wall"),
        "witnessed_addresses": {
            "lives": f"0x{lives_addr:04X} (configs/contra.yaml "
                     "solve.lives; nes_core ContraReward::RAM_LIVES)",
            "gx": f"({gx_hi:#06x} << 8) | {gx_lo:#06x} "
                  "(configs/contra.yaml solve.progress)",
        },
        "documented": {
            "campaign_core_sha16": DOCUMENTED_CORE_SHA16,
            "replaying_core_sha16": replaying_sha,
            "core_hash_error": core_hash_error,
            "core_is_documented": core_is_documented,
            "rom": DOCUMENTED_ROM,
            "rom_sha256_matches": rom_matches,
            "root_state": DOCUMENTED_ROOT_STATE,
            "n_undocumented_root": n_undocumented_root,
        },
        "machine_provenance_tier": run_provenance_tier,
        "n_tapes": len(verdicts),
        "counts": {s: sum(1 for v in verdicts if v.status == s)
                   for s in {v.status for v in verdicts}},
        "n_core_mismatch": sum(1 for v in verdicts
                               if v.core_match is False),
        "gate_passed": ok,
        "gate_message": msg,
        "verdicts": [asdict(v) for v in verdicts],
    }
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"\n{msg}")
    print(f"gate_passed={ok}  report={out}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
