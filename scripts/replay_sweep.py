"""Replay every banked solver tape from its own recorded root.

WHY. A banked solution is a claim: "these actions, from this state, clear
this level." Two of the SMB tapes do not honour it — `1-3 sol_001` and
`1-4 sol_003` fail to replay from their recorded roots — and they were
found by hand, one at a time. Nothing ever swept the set, so the true
failure rate across 298 banked tapes is unknown. An EXHIBITION claim that
cannot be replayed is not a receipt; it is an assertion.

PRE-REGISTERED GATE (written before the sweep runs, per CLAIMS.md):

  Every banked tape replays from its recorded root to a terminal state
  its own profile's `is_clear` predicate accepts.

  PASS = zero failures other than the two already-quarantined tapes
  above. Any third failure is a new finding: that tape is quarantined,
  never repaired, and any claim resting on it is re-scoped.

  A tape that ERRORS (missing root, unreadable actions, absent profile)
  counts as a FAILURE, not as a skip. "Cannot be checked" and "passes"
  are different states and this gate will not merge them.

  (2026-12-18: nor will it pass on an empty result. UNSCORABLE was never
  a pass, but a corpus that was 100% UNSCORABLE used to return True from
  `evaluate_gate` anyway. Now fewer than `--min-scored` scored tapes
  (PASS+FAIL, default floor 1) fails the gate as NOT EVALUABLE.)

HONESTY ABOUT THE PREDICATE. Verification uses `make_game(profile)` and
that game's own `is_clear` / `level_key` — the identical predicate the
solver used to declare the clear in the first place. It is deliberately
not a reimplementation: a second, hand-written predicate would let a
tape "pass" a standard the solver never held it to, or fail one it never
claimed.

BINARY PROVENANCE. Each tape records the `nes_core` build that produced
it. A tape banked under a different core than the one replaying it can
fail for reasons that are not the tape's fault, so the report records
both hashes per tape and flags mismatches separately from failures.
That distinction is the whole reason this sweep gates the DMC/ASM `.so`
migration rather than the other way round.

(2026-12-18: the two sentences above used to describe a comparison that
did not exist -- `core_match` was declared and never written, and the
replaying hash came from a hardcoded .venv path whose miss produced a
silent null. Now: the replaying core is hashed ONCE at startup via the
same resolution `go_explore_solve._core_build_id` used to stamp the
tapes; a hash that cannot be computed is a loud stderr warning plus an
explicit `replaying_core_sha16: null` and a `core_hash_error` field;
every verdict carries `core_match`; and the gate line reports "N tapes
with core mismatch" separately from failures.)

The emulator import is lazy (inside `main`), matching
scripts/hazard_collect.py, so every bookkeeping function here is
unit-testable with no ROM and no nes_core.

Usage — COMPUTE-BOUND, run exclusively:

    .venv/bin/python scripts/replay_sweep.py \\
        --glob 'runs/**/solutions/*.json' --out runs/replay_sweep/report.json
"""
from __future__ import annotations

import argparse
import glob as globmod
import hashlib
import json
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

REPO = Path(__file__).resolve().parent.parent

# Tapes already found non-reproducing by hand and quarantined. Listed so
# the gate can distinguish "known" from "new" without ever treating a
# known failure as acceptable.
KNOWN_BAD = (
    "runs/ge_1_3_solve/solutions/sol_001.json",
    "runs/ge_1_4_solve/solutions/sol_003.json",
)

NOOP = 0


@dataclass
class TapeSpec:
    tape: str
    actions: str
    root_state: str
    profile: str
    start_wd: Optional[list]
    clear_wd: Optional[list]
    steps: Optional[int]
    core_sha16: Optional[str]
    # "recorded" | "recovered from <manifest>" | "" (unknown). A recovered
    # profile is weaker evidence than a recorded one and is never reported
    # as equivalent.
    profile_source: str = ""


@dataclass
class Verdict:
    tape: str
    status: str          # PASS | FAIL | ERROR
    reason: str
    replayed_steps: int = 0
    end_key: Optional[list] = None
    core_match: Optional[bool] = None


def discover_tapes(pattern: str, root: Path = REPO) -> list[Path]:
    """Solution jsons matching `pattern`, sorted, quarantine excluded.

    Quarantined directories keep their tapes on purpose but must not be
    swept as if they were live claims.
    """
    hits = [Path(p) for p in globmod.glob(str(root / pattern), recursive=True)]
    kept = [p for p in hits if "INVALID" not in str(p)
            and "quarantine" not in str(p).lower()]
    # 2026-12-18: the name-rule exclusion used to be silent, so an
    # over-broad quarantine dir or a glob that swept quarantined copies
    # silently shrank the corpus and the gate ran on fewer tapes than
    # anyone believed. Scoping is now one visible summary line.
    excluded = len(hits) - len(kept)
    if excluded:
        print(f"excluded {excluded} path(s) by the INVALID/quarantine "
              f"name rule")
    return sorted(kept)


def read_tape(path: Path, root: Path = REPO) -> TapeSpec:
    """Parse one solution json into the fields the replay needs.

    Solver args live under `solver_args` on some tapes and at top level on
    others; both shapes are read rather than assuming one.
    """
    rec = json.loads(path.read_text())
    sa = rec.get("solver_args") or {}

    def pick(*keys: str) -> Any:
        for k in keys:
            if rec.get(k) is not None:
                return rec[k]
            if sa.get(k) is not None:
                return sa[k]
        return None

    actions = rec.get("actions_file") or str(path).replace(
        ".json", ".actions.npy")
    core = ((rec.get("hw_provenance") or {}).get("nes_core")
            or {}).get("sha256_16")
    return TapeSpec(
        tape=str(path.relative_to(root)) if path.is_absolute() else str(path),
        actions=actions,
        root_state=pick("root_state") or "",
        profile=pick("profile") or "",
        start_wd=pick("start_wd"),
        clear_wd=pick("clear_wd"),
        steps=pick("steps"),
        core_sha16=core,
    )


def build_consumer_index(root: Path = REPO) -> dict[Path, tuple[str, str]]:
    """actions-file -> (profile, manifest) from everything that CONSUMED a tape.

    97 of 298 banked tapes never recorded the profile they were solved
    under, and no run-directory manifest carries it either (checked: 0 of
    103 recoverable that way). But the artifacts BUILT from those tapes do
    — restart-state manifests, demo provenance sidecars and ladder indexes
    all name both the tape's actions file and the profile used to replay
    it. So provenance is recovered from the consumer rather than the
    producer.

    Keyed on the RESOLVED path, never the basename: every level's tape is
    called `sol_000.actions.npy`, so a basename index silently maps 1-3's
    tape to 2-1's profile. The first version of this index did exactly
    that and reported a confident, wrong answer.

    A recovered profile is weaker evidence than a recorded one — it says
    "something replayed this tape under that profile", not "the solver
    used it". `read_tape` marks the difference in `profile_source` so a
    report can never present the two as equivalent.
    """
    index: dict[Path, tuple[str, str]] = {}
    seen: set[str] = set()
    for pattern in ("checkpoints/**/*.json", "runs/**/index.json",
                    "runs/**/manifest.json"):
        for m in root.glob(pattern):
            key = str(m)
            if key in seen:
                continue
            seen.add(key)
            try:
                rec = json.loads(m.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(rec, dict):
                continue
            src = rec.get("source_solution")
            src = src if isinstance(src, dict) else {}
            actions = src.get("actions") or rec.get("actions")
            profile = src.get("profile") or rec.get("profile")
            if isinstance(actions, str) and isinstance(profile, str):
                try:
                    index.setdefault(Path(actions).resolve(),
                                     (profile, str(m)))
                except (OSError, ValueError):
                    continue
    return index


def resolve_profile(spec: TapeSpec,
                    index: dict[Path, tuple[str, str]],
                    root: Path = REPO) -> TapeSpec:
    """Fill a missing profile from the consumer index, marking the source."""
    if spec.profile and (root / spec.profile).exists():
        spec.profile_source = "recorded"
        return spec
    try:
        key = Path(root / spec.actions).resolve()
    except (OSError, ValueError):
        return spec
    hit = index.get(key)
    if hit and (root / hit[0]).exists():
        spec.profile = hit[0]
        spec.profile_source = f"recovered from {hit[1]}"
    return spec


def sibling_profiles(specs: Sequence[TapeSpec]) -> dict[str, str]:
    """solutions-dir -> profile, from whichever tapes in it DID resolve.

    Tapes sharing a `solutions/` directory came out of one solver
    invocation, so they share its profile. When some siblings resolved
    and others did not, the directory's profile is known and the gap is
    bookkeeping.

    This is the WEAKEST of the three provenance tiers and is labelled as
    such, never merged with the other two:

      recorded            the tape names its own profile
      consumer manifest   something that replayed the tape names it
      sibling             a tape from the same solve names it

    A directory whose resolved siblings disagree yields nothing — an
    ambiguous directory is not evidence, and guessing here would be
    exactly the "confident and wrong" failure the basename index made.
    """
    by_dir: dict[str, set[str]] = {}
    for sp in specs:
        if sp.profile and sp.profile_source:
            by_dir.setdefault(str(Path(sp.tape).parent), set()).add(sp.profile)
    return {d: next(iter(v)) for d, v in by_dir.items() if len(v) == 1}


def resolve_from_siblings(spec: TapeSpec, sibs: dict[str, str],
                          root: Path = REPO) -> TapeSpec:
    if spec.profile and (root / spec.profile).exists():
        return spec
    hit = sibs.get(str(Path(spec.tape).parent))
    if hit and (root / hit).exists():
        spec.profile = hit
        spec.profile_source = "recovered from sibling tapes in the same solve"
    return spec


def resolve_hw_flags(spec: TapeSpec, default_hw_flags: tuple,
                     root: Path = REPO) -> tuple:
    """The tape's own recorded hw flags win over the profile's defaults.

    Replaying under different flags diverges the trace and produces a
    false FAIL — three Castlevania tapes failed exactly this way while
    same-family tapes with matching lineage passed. The tape's own
    lineage wins; a tape with no recorded lineage replays under the
    profile's.
    """
    rec_hw = ((json.loads((root / spec.tape).read_text()).get("hw_provenance")
              or {}).get("hw_flags"))
    if rec_hw is None:
        # Older tapes carry no lineage of their own, but their ROOT often
        # does: entrance blobs ship a .state.json sidecar recording the
        # hw flags the machine ran with. Three Castlevania tapes failed
        # as "never satisfied is_clear" purely because their root was
        # built under ['reset_alignment','mmio_read_timing',
        # 'dmc_stall_timing','nmi_poll_timing'] and the replay ran under
        # the profile's defaults — the trace diverges from frame one.
        side = root / (spec.root_state + ".json")
        if side.exists():
            try:
                rec_hw = json.loads(side.read_text()).get("hw_flags")
            except (OSError, json.JSONDecodeError):
                rec_hw = None
    return tuple(rec_hw) if rec_hw is not None else default_hw_flags


def spec_problems(spec: TapeSpec, root: Path = REPO) -> list[str]:
    """Everything missing BEFORE the emulator is started.

    Checked up front so a sweep of 298 tapes reports all its unusable
    inputs at once instead of dying on the first one.
    """
    bad: list[str] = []
    for label, rel in (("root_state", spec.root_state),
                       ("actions", spec.actions),
                       ("profile", spec.profile)):
        if not rel:
            bad.append(f"{label} not recorded")
        elif not (root / rel).exists():
            bad.append(f"{label} missing: {rel}")
    if spec.clear_wd is None:
        bad.append("clear_wd not recorded — nothing to verify against")
    return bad


def verify_ram_trace(
    rams: Sequence[Any],
    spec: TapeSpec,
    is_clear: Callable[[Any], bool],
) -> Verdict:
    """PURE: does this RAM trace reach a clear? Emulator-free, so testable.

    Kept separate from the replay itself because the interesting logic is
    here and the stepping is not. `rams` is the trace
    `src/training/tape_replay.replay_tape` returns — that module is
    documented as "the repo's ONE banked-tape replay convention", so this
    sweep consumes it rather than driving a Pool by hand. An earlier draft
    of this file did drive a Pool by hand; re-deriving a convention that
    already exists is waste, and it would also have diverged from the
    frame_skip / hw_flags lineage `TapePlayer` enforces.

    The verdict is taken at the FIRST clearing frame. A tape that clears
    and then keeps stepping can leave the cleared state — scoring the
    final frame instead would report a false negative on a good tape.
    """
    if not rams:
        return Verdict(spec.tape, "FAIL", "empty trace", 0)

    # A predicate already true at the ROOT verifies nothing. 111 of this
    # sweep's first 171 passes were "cleared at frame 0" — the tape had
    # not acted yet, so the only thing demonstrated was that its recorded
    # start_wd does not describe the state it is rooted at. Counting those
    # as PASS would have reported a corpus as verified on a 65% false
    # rate, which is worse than not sweeping at all.
    #
    # This is UNSCORABLE rather than FAIL, per the brief: the tape may be
    # perfectly good and its provenance merely mislabelled. Refusing to
    # score it is honest; calling it broken is not.
    # A tape whose own sidecar records clear_wd == start_wd was banked
    # under a predicate THIS verifier does not implement. SMB finales are
    # the live case: 8-4's ending never advances world/level — the game
    # sets opermode ($0770==2), which the level-advance predicate cannot
    # see. Scoring that FAIL would quarantine a sound tape for the
    # verifier's own blindness.
    if spec.clear_wd is not None and spec.start_wd is not None \
            and list(spec.clear_wd) == list(spec.start_wd):
        return Verdict(spec.tape, "UNSCORABLE",
                       "banked under a predicate this verifier does not "
                       "implement (clear_wd == start_wd; e.g. a finale "
                       "detected via opermode, not level advance)", 0)

    if is_clear(rams[0]):
        return Verdict(
            spec.tape, "UNSCORABLE",
            "clear predicate already satisfied at the root, before the "
            "tape acts — start_wd does not describe this root state", 0)

    for i, ram in enumerate(rams[1:], start=1):
        if is_clear(ram):
            return Verdict(spec.tape, "PASS", f"cleared at frame {i}", i)
    n = len(rams)
    return Verdict(spec.tape, "FAIL",
                   f"trace of {n} frames never satisfied is_clear", n)


def clear_predicate(game, start_key: tuple) -> Callable[[Any], bool]:
    """The tape's own win test — `is_clear` OR `is_finale` (fixed 2026-08-26).

    `GenericGame` reaches a win through two independent methods, and the
    sweep was only asking one of them:

        is_clear(start_key, ram)   opens `level_key(ram) > tuple(start_key)`
        is_finale(start_key, ram)  opens `tuple(start_key) == tuple(f["level_key"])`

    Strict-greater vs equality, on the same empty key, is the whole
    difference. With `level_key: []` — 40 of the 45 solve profiles — the
    first is `() > ()`, False for every RAM state that can exist, while the
    second is `() == ()`, True, leaving a live byte test. So a profile whose
    only hook is `finale:` wins through a method the sweep never called, and
    every one of its tapes was scored `FAIL: never satisfied is_clear`.

    Excitebike is the only such profile today and it has no banked tape in
    the sweep's corpus, so nothing was mis-scored in practice — but this is
    exactly the shape the clear-detection campaign exists to catch: the
    check reports the same thing whether the predicate works or is absent.
    `scripts/clear_detect.py` already gets this right (it checks both); this
    brings the sweep in line.

    `getattr` rather than a bare call: the adapter is duck-typed, and a
    caller-supplied game without the second method must degrade to the
    first, not raise mid-sweep."""
    def _fires(ram) -> bool:
        if game.is_clear(start_key, ram):
            return True
        finale = getattr(game, "is_finale", None)
        return bool(finale(start_key, ram)) if finale is not None else False
    return _fires


def resolve_start_key(spec: TapeSpec) -> tuple | None:
    """The tape's recorded entrance key, or None if it recorded none.

    `is not None`, NOT truthiness (fixed 2026-08-26). `start_wd` is
    `Optional[list]`, and the two falsy values mean opposite things:

        None  the sidecar did not record a key at all
        []    the key WAS recorded, and it is empty

    An empty recorded key is not an edge case, it is the common case —
    every profile shipping `level_key: []` banks exactly that, which is 40
    of the 45 solve profiles. The previous `if spec.start_wd else None`
    collapsed both onto None, so the sweep reported
    `ERROR: "start_wd not recorded"` for tapes that HAD recorded it.
    `evaluate_gate` counts ERROR as a failure and never as a skip, so those
    tapes were scored as sweep failures; worse, the handler written for
    exactly this shape (`clear_wd == start_wd` -> UNSCORABLE, in
    `verify_ram_trace`) could never run, because the ERROR branch
    `continue`s before the trace is ever verified.

    Reproduced on both `runs/detector_gate_20260810/{kirby,double_dragon}`
    tapes, each carrying `start_wd: []` and `clear_wd: []`."""
    return tuple(spec.start_wd) if spec.start_wd is not None else None


def evaluate_gate(verdicts: Sequence[Verdict],
                  known_bad: Sequence[str] = KNOWN_BAD,
                  min_scored: int = 1) -> tuple[bool, str]:
    """The pre-registered gate. ERROR counts as failure, never as a skip.

    2026-12-18, two sharpenings:

    UNSCORABLE is not a pass either. This used to return `not new`, so a
    corpus that was 100% UNSCORABLE -- nothing verified at all -- passed
    the gate. Now a floor applies: fewer than `min_scored` scored tapes
    (PASS + FAIL) and the gate fails as NOT EVALUABLE with an explicit
    message instead of a silent pass on zero verified tapes.

    Core provenance mismatches are counted into the gate line but never
    into the pass/fail decision -- they flag "the failure may not be the
    tape's fault", which is a different finding from a failed tape.
    """
    kb = set(known_bad)
    unscorable = [v for v in verdicts if v.status == "UNSCORABLE"]
    failed = [v for v in verdicts if v.status in ("FAIL", "ERROR")]
    fail_only = [v for v in verdicts if v.status == "FAIL"]
    new = [v for v in failed if v.tape not in kb]
    known_hit = [v for v in failed if v.tape in kb]
    passed = len(verdicts) - len(failed) - len(unscorable)
    # Scored = tapes actually JUDGED (PASS + FAIL). ERROR is a failure for
    # the pass/fail decision but is NOT a score -- counting it here would let
    # an all-ERROR corpus clear the floor without a single verified tape.
    scored = passed + len(fail_only)
    mismatch = [v for v in verdicts if v.core_match is False]
    msg = (f"{passed}/{len(verdicts)} replay; "
           f"{len(unscorable)} UNSCORABLE (root already satisfies the "
           f"predicate); "
           f"{len(known_hit)} known-bad reproduced as bad; "
           f"{len(new)} NEW failure(s); "
           f"{len(mismatch)} tape(s) with core mismatch")
    if new:
        msg += ": " + ", ".join(v.tape for v in new[:6])
    if scored < min_scored:
        return False, (f"GATE NOT EVALUABLE: only {scored} scored tape(s) "
                       f"(PASS+FAIL; floor --min-scored={min_scored}). "
                       "Nothing was verified; a silent pass is not "
                       "available. " + msg)
    return (not new), msg


def attach_core_match(verdicts: Sequence[Verdict],
                      specs: Sequence[TapeSpec],
                      replaying_sha16: Optional[str]) -> None:
    """Populate `Verdict.core_match` for EVERY verdict (2026-12-18).

    Until now `core_match` was declared on the dataclass and never written
    anywhere -- the report claimed a per-tape provenance comparison that
    never ran. The rule:

      replaying hash unknown        -> None (NOT evaluated; never guessed)
      tape records no core hash     -> True (nothing to disagree with)
      otherwise                     -> equality

    Runs after the sweep loop so ERROR verdicts (which never reach the
    trace) carry the flag too -- provenance is a property of the tape, not
    of whether its replay got far enough to be scored.
    """
    by_tape = {s.tape: s.core_sha16 for s in specs}
    for v in verdicts:
        if replaying_sha16 is None:
            v.core_match = None
            continue
        tape_sha = by_tape.get(v.tape)
        v.core_match = (True if tape_sha is None
                        else tape_sha == replaying_sha16)


def replaying_core_hash() -> tuple[Optional[str], Optional[str]]:
    """Hash the nes_core binary THIS process would replay with.

    Mirrors `go_explore_solve._core_build_id`'s resolution exactly -- that
    is the function that stamped `hw_provenance.nes_core.sha256_16` onto
    the tapes, so only the same resolution is comparable against them.
    (The previous hardcoded `.venv/lib/python3.11/.../nes_core.abi3.so`
    path silently missed on any layout change and the banked report carried
    `replaying_core_sha16: null` forever without a word.)

    Returns (sha16, error); exactly one side is None. A None sha16 is
    NEVER silent -- `main` warns loudly on stderr and the report records
    the error in `core_hash_error`.

    Lazy `import nes_core` per the module's import discipline: this is an
    emulator-adjacent function, called only from `main`.
    """
    try:
        import nes_core
        so = Path(nes_core.__file__).with_name("nes_core.abi3.so")
        if not so.exists():
            so = Path(nes_core.nes_core.__file__)
        return hashlib.sha256(so.read_bytes()).hexdigest()[:16], None
    except Exception as e:   # noqa: BLE001 -- any failure must be reportable
        return None, f"{type(e).__name__}: {e}"


def build_report(verdicts: Sequence[Verdict], stamp: str,
                 core_sha16: Optional[str] = None,
                 core_hash_error: Optional[str] = None,
                 min_scored: int = 1) -> dict:
    ok, msg = evaluate_gate(verdicts, min_scored=min_scored)
    counts: dict[str, int] = {}
    for v in verdicts:
        counts[v.status] = counts.get(v.status, 0) + 1
    return {
        "stamp": stamp,
        # Explicit null when the hash could not be computed -- paired with
        # core_hash_error so "unknown" is a stated state, never a quiet one
        # (2026-12-18; the banked report carried a bare null silently).
        "replaying_core_sha16": core_sha16,
        "core_hash_error": core_hash_error,
        "n_tapes": len(verdicts),
        "counts": counts,
        "n_core_mismatch": sum(1 for v in verdicts if v.core_match is False),
        "gate_passed": ok,
        "gate_message": msg,
        "known_bad": list(KNOWN_BAD),
        "verdicts": [asdict(v) for v in verdicts],
    }


def sha256_16(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--glob", default="runs/**/solutions/*.json")
    ap.add_argument("--out", default="runs/replay_sweep/report.json")
    ap.add_argument("--workers", type=int, default=4,
                    help="pool workers; keep low while a campaign runs")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-scored", type=int, default=1,
                    help="floor of scored tapes (PASS+FAIL) below which the "
                         "gate fails as NOT EVALUABLE instead of passing on "
                         "zero verified tapes (added 2026-12-18)")
    ap.add_argument("--stamp", default="unstamped",
                    help="caller-supplied timestamp (kept out of the code "
                         "so the report is reproducible)")
    ap.add_argument("--list", action="store_true",
                    help="report discoverable/unusable tapes, no emulator")
    args = ap.parse_args(argv)

    tapes = discover_tapes(args.glob)
    if args.limit:
        tapes = tapes[:args.limit]
    specs = [read_tape(p) for p in tapes]

    if args.list:
        bad = [(s.tape, spec_problems(s)) for s in specs]
        unusable = [(t, ps) for t, ps in bad if ps]
        print(f"{len(specs)} tape(s) discovered; {len(unusable)} unusable")
        for t, ps in unusable[:40]:
            print(f"  {t}: {'; '.join(ps)}")
        return 0

    # Lazy, per scripts/hazard_collect.py: importing the emulator at
    # module scope would make every function above untestable without a ROM.
    # scripts/ is not the import root; the repo is (matches every other
    # script here that imports src.training.*).
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import yaml
    from src.training.tape_replay import (
        TapePlayer, load_root, machine_from_profile)
    from scripts.go_explore_solve import make_game
    import numpy as np

    # BINARY PROVENANCE, once, up front (2026-12-18): hash the replaying
    # core via the same resolution the solver used to stamp the tapes. A
    # failure here is a LOUD warning and an explicit null in the report --
    # it used to be a silent null, and the banked 310-tape report carried
    # one without a word.
    replaying_sha, core_hash_error = replaying_core_hash()
    if replaying_sha is None:
        sys.stderr.write(
            "[replay_sweep] WARNING: could not hash the replaying nes_core "
            f"({core_hash_error}). core_match is 'not evaluated' for every "
            "tape and the report carries replaying_core_sha16: null -- the "
            "provenance check is BLIND for this run, not passing.\n")

    index = build_consumer_index()
    specs = [resolve_profile(s_, index) for s_ in specs]
    specs = [resolve_from_siblings(s_, sibling_profiles(specs))
             for s_ in specs]

    verdicts: list[Verdict] = []
    for spec in specs:
        problems = spec_problems(spec)
        if problems:
            verdicts.append(Verdict(spec.tape, "ERROR", "; ".join(problems)))
            continue
        # 2026-12-18: the start_wd check used to sit AFTER the replay, so a
        # tape missing the field burned a full emulator replay before
        # ERRORing on a fact readable from the json alone. Ask first.
        try:
            start_key = resolve_start_key(spec)
        except Exception as e:
            verdicts.append(Verdict(spec.tape, "ERROR",
                                    f"start_wd unusable: {e}"))
            continue
        if start_key is None:
            verdicts.append(Verdict(spec.tape, "ERROR",
                                    "start_wd not recorded"))
            continue
        try:
            profile = yaml.safe_load((REPO / spec.profile).read_text())
            # Some solve profiles carry no rom key at all, which aborted
            # the whole sweep partway with "pass --rom explicitly".
            # The tape records the ROM it was made against; fall back to it.
            rom_hint = ((profile or {}).get("rom_path")
                        or (json.loads((REPO / spec.tape).read_text())
                            .get("solver_args") or {}).get("rom"))
            rom, frame_skip, bitmasks, hw_flags = machine_from_profile(
                profile, rom=rom_hint)
            # The tape records the hw flags it was made under. Replaying
            # under different flags diverges the trace and produces a
            # false FAIL — see resolve_hw_flags for the recovery order.
            hw_flags = resolve_hw_flags(spec, hw_flags)
            game = make_game(profile)
            root = load_root(REPO / spec.root_state, hw_flags)
            actions = np.load(REPO / spec.actions, allow_pickle=False)
            with TapePlayer(rom=rom, bitmasks=bitmasks,
                            frame_skip=frame_skip, hw_flags=hw_flags) as pl:
                rams = [ram for _step, ram in pl.play(root, actions)]
            verdicts.append(verify_ram_trace(
                rams, spec, clear_predicate(game, start_key)))
        except BaseException as e:   # noqa: BLE001 — see below
            # BaseException, not Exception: machine_from_profile aborts
            # with SystemExit when a profile carries no rom key, and
            # SystemExit is not an Exception. Catching only Exception let
            # a single unusable tape terminate a 298-tape sweep partway,
            # which is why two consecutive full sweeps produced no report
            # at all. One bad input is one ERROR row, never the end of the
            # run. KeyboardInterrupt is re-raised so the sweep stays
            # interruptible.
            if isinstance(e, KeyboardInterrupt):
                raise
            verdicts.append(Verdict(spec.tape, "ERROR",
                                    f"{type(e).__name__}: {e}"[:160]))
        print(f"  {verdicts[-1].status:5s} {verdicts[-1].tape}"
              f"  {verdicts[-1].reason[:70]}", flush=True)

    # 2026-12-18: populate core_match on every verdict (PASS/FAIL/ERROR/
    # UNSCORABLE alike) before the report -- the comparison this sweep
    # documents now actually runs.
    attach_core_match(verdicts, specs, replaying_sha)
    report = build_report(verdicts, stamp=args.stamp,
                          core_sha16=replaying_sha,
                          core_hash_error=core_hash_error,
                          min_scored=args.min_scored)
    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{report['gate_message']}")
    print(f"gate_passed={report['gate_passed']}  report={out}")
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
