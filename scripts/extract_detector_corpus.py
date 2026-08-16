"""Build the labeled clear-detection regression corpus from banked runs.

The corpus is a set of telemetry WINDOWS, each labeled at creation time
from solver-log evidence (replay verification + counterfactual-gate
verdicts) that already exists on disk — labels are never assigned by the
detector under test, and once the manifest is frozen it is never edited
(the freeze writes a sha256 sidecar; the gate recomputes it).

Two phases:
  --plan     Scan source logs/dirs and write an extraction plan
             (candidate windows per label class, with provenance:
             source log, line number, verbatim verdict JSON). Pure log
             parsing — safe anywhere, touches no emulator.
  --extract  Densify each planned window into per-frame observables by
             replaying its action tape from its root state. THIS NEEDS
             THE EMULATOR and is deliberately not wired yet: see
             ReplayDensifier, which fails loudly with instructions.
             After densification the manifest is frozen (windows.json +
             windows.json.sha256) and must never change.

Label classes and the gate contract live in this module so the corpus
gate test and any consumer score against one definition. The gate
refuses a corpus that is missing any label class or the two mandatory
sources (double_dragon combat-blip false clears, kirby room-transition
windows) — a 100% detector score on a corpus that omits its hard cases
is meaningless and the gate makes it unachievable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Iterable, Optional

REPO = Path(__file__).resolve().parent.parent

SCHEMA_VERSION = 1

# --------------------------------------------------------------------------
# Label classes
# --------------------------------------------------------------------------

TRUE_CLEAR = "TRUE_CLEAR"
FALSE_CLEAR_COMBAT_BLIP = "FALSE_CLEAR_COMBAT_BLIP"
FALSE_CLEAR_STATE_ARTIFACT = "FALSE_CLEAR_STATE_ARTIFACT"
ROOM_TRANSITION_NONCLEAR = "ROOM_TRANSITION_NONCLEAR"
ROOM_TRANSITION_TRUE_CLEAR = "ROOM_TRANSITION_TRUE_CLEAR"
DEATH_NONCLEAR = "DEATH_NONCLEAR"

LABEL_CLASSES = (
    TRUE_CLEAR,
    FALSE_CLEAR_COMBAT_BLIP,
    FALSE_CLEAR_STATE_ARTIFACT,
    ROOM_TRANSITION_NONCLEAR,
    ROOM_TRANSITION_TRUE_CLEAR,
    DEATH_NONCLEAR,
)

# Mandatory membership: (game, allowed labels). The gate fails unless
# every tuple is satisfied by at least one window.
MANDATORY_MEMBERS = (
    ("double_dragon", (FALSE_CLEAR_COMBAT_BLIP,)),
    ("double_dragon", (FALSE_CLEAR_STATE_ARTIFACT,)),
    ("kirby", (ROOM_TRANSITION_NONCLEAR,)),
    ("kirby", (ROOM_TRANSITION_TRUE_CLEAR,)),
)

WINDOW_REQUIRED_FIELDS = (
    "id", "game", "label", "source_run", "source_log", "source_log_line",
    "event_json", "replay_cmd", "rationale",
)
# Set at extraction time (None until the blob exists):
WINDOW_BLOB_FIELDS = ("window_blob", "sha256")


# --------------------------------------------------------------------------
# Solver-log parsing (formats verbatim from go_explore_solve output)
# --------------------------------------------------------------------------

_REJECT_RE = re.compile(r"^\[go_explore_solve\] CLEAR REJECTED (\{.*\})\s*$")
_CF_RE = re.compile(r"^\[go_explore_solve\] counterfactual probe (\{.*\})\s*$")


def parse_solver_log(text: str) -> list:
    """Extract labeled events from a go_explore_solve log.

    Returns dicts: {kind, line_no, json} where kind is
    'replay_rejected' or 'counterfactual' (whose json['verdict'] is
    'commits', 'state_artifact', ...). Narration duplicates
    ('*** CLEAR REJECTED ...') are ignored — only the machine-readable
    lines count, so every event carries its verbatim verdict JSON.
    """
    events = []
    for i, line in enumerate(text.splitlines(), start=1):
        m = _REJECT_RE.match(line)
        if m:
            events.append({
                "kind": "replay_rejected",
                "line_no": i,
                "json": json.loads(m.group(1)),
            })
            continue
        m = _CF_RE.match(line)
        if m:
            events.append({
                "kind": "counterfactual",
                "line_no": i,
                "json": json.loads(m.group(1)),
            })
    return events


def classify_event(event: dict, game: str = "double_dragon") -> Optional[str]:
    """Map a parsed solver-log event to a label class, or None.

    Replay-rejected fabricated clears are only classed as combat-blip
    for the brawler that defines that failure mode; the same event kind
    from another game stays unclassified rather than borrowing a label.
    """
    if event["kind"] == "replay_rejected":
        return FALSE_CLEAR_COMBAT_BLIP if game == "double_dragon" else None
    if event["kind"] == "counterfactual":
        verdict = event["json"].get("verdict")
        if verdict == "state_artifact":
            return FALSE_CLEAR_STATE_ARTIFACT
        if verdict == "commits":
            return TRUE_CLEAR
    return None


# --------------------------------------------------------------------------
# Extraction plan
# --------------------------------------------------------------------------

# Source inventory: which banked artifacts feed which label classes.
# Log-derived classes are planned mechanically; trace-derived classes
# (room transitions, death windows) need an emulator replay to locate
# their windows, so plan entries carry requires_replay=True.
DEFAULT_SOURCES = {
    "smb": {
        "trace_windows": [
            {"label": TRUE_CLEAR,
             "source_run": "ge_chain_final_b",
             "rationale": "banked replay-verifiable level solutions — "
                          "calibration anchors; any detector miss here "
                          "is a detector bug by construction"},
        ],
    },
    "double_dragon": {
        "logs": [
            "detector_gate_20260810/double_dragon.log",
            "detector_gate_20260810/double_dragon_cf.log",
            "detector_gate_20260810/double_dragon_cf2.log",
            "detector_gate_20260810/double_dragon_final.log",
        ],
    },
    "kirby": {
        "logs": ["detector_gate_20260810/kirby.log",
                 "detector_gate_20260810/kirby_cf.log"],
        "trace_windows": [
            {"label": ROOM_TRANSITION_TRUE_CLEAR,
             "source_run": "detector_gate_20260810/kirby",
             "rationale": "banked 1252-action clear, counterfactual "
                          "commits at agreement 0.75"},
            {"label": ROOM_TRANSITION_NONCLEAR,
             "source_run": "detector_gate_20260810/kirby",
             "rationale": "door/room transitions mid-trajectory that "
                          "must not fire the detector; located by "
                          "replaying the banked trace"},
        ],
    },
    "gradius": {
        "logs": ["detector_gate_20260810/gradius.log"],
        "trace_windows": [
            {"label": DEATH_NONCLEAR,
             "source_run": "detector_gate_20260810/gradius",
             "rationale": "death events (lives-drop veto regression: "
                          "the fixed mode must stay fixed)"},
        ],
    },
}


def build_plan(runs_root: Path, sources: dict = None) -> dict:
    """Scan source logs and produce the extraction plan.

    Pure log parsing; missing sources are recorded as missing, not
    skipped silently.
    """
    sources = sources if sources is not None else DEFAULT_SOURCES
    runs_root = Path(runs_root)
    plan = {
        "kind": "extraction_plan",
        "schema_version": SCHEMA_VERSION,
        "runs_root": str(runs_root),
        "created_at": time.time(),
        "candidates": [],
        "pending_replay": [],
        "missing_sources": [],
        "counts_by_label": {},
    }
    for game, spec in sources.items():
        for rel in spec.get("logs", ()):
            log_path = runs_root / rel
            if not log_path.exists():
                plan["missing_sources"].append(str(log_path))
                continue
            for ev in parse_solver_log(log_path.read_text()):
                label = classify_event(ev, game=game)
                if label is None:
                    continue
                plan["candidates"].append({
                    "game": game,
                    "label": label,
                    "source_log": str(log_path),
                    "source_log_line": ev["line_no"],
                    "event_json": ev["json"],
                    "source_run": str(log_path.with_suffix("")),
                })
        for tw in spec.get("trace_windows", ()):
            entry = dict(tw)
            entry["game"] = game
            entry["requires_replay"] = True
            run_dir = runs_root / tw["source_run"]
            if not run_dir.exists():
                plan["missing_sources"].append(str(run_dir))
                continue
            entry["source_run"] = str(run_dir)
            plan["pending_replay"].append(entry)
    counts: dict = {}
    for c in plan["candidates"]:
        counts[c["label"]] = counts.get(c["label"], 0) + 1
    for p in plan["pending_replay"]:
        counts.setdefault(p["label"], 0)  # planned, size known at replay
    plan["counts_by_label"] = counts
    return plan


# --------------------------------------------------------------------------
# Densification — the emulator integration point (NOT WIRED)
# --------------------------------------------------------------------------

class IntegrationPointNotWired(RuntimeError):
    pass


class ReplayDensifier:
    """Turns a planned window into per-frame observables by replay.

    NOT WIRED YET — on purpose. Wiring it means: load the window's root
    state, replay its action tape slice [t0, t1] through the emulator at
    full observable density (the same replay machinery
    go_explore_solve.py uses for verification), and write the per-frame
    observable array as the window blob. Until that exists, --extract
    must fail loudly rather than emit an empty or fabricated corpus.
    """

    def densify(self, planned_window: dict, out_path: Path) -> None:
        raise IntegrationPointNotWired(
            "corpus densification not wired: replaying "
            f"{planned_window.get('source_run', '?')} requires the "
            "emulator (root state + action tape -> per-frame "
            "observables). Run --extract only in a compute window, "
            "after wiring ReplayDensifier.densify to the replay "
            "verification machinery. Refusing to fabricate windows."
        )


# --------------------------------------------------------------------------
# Manifest schema + freeze + gate
# --------------------------------------------------------------------------

def validate_manifest(manifest: dict) -> list:
    """Structural schema check; returns a list of problems."""
    problems = []
    if not isinstance(manifest, dict):
        return ["manifest is not a mapping"]
    if manifest.get("schema_version") != SCHEMA_VERSION:
        problems.append(
            f"schema_version must be {SCHEMA_VERSION}, got "
            f"{manifest.get('schema_version')!r}")
    windows = manifest.get("windows")
    if not isinstance(windows, list) or not windows:
        problems.append("windows must be a non-empty list")
        return problems
    seen_ids = set()
    for i, w in enumerate(windows):
        if not isinstance(w, dict):
            problems.append(f"windows[{i}] is not a mapping")
            continue
        for f in WINDOW_REQUIRED_FIELDS:
            if f not in w:
                problems.append(f"windows[{i}] missing field {f!r}")
        wid = w.get("id")
        if wid in seen_ids:
            problems.append(f"duplicate window id {wid!r}")
        seen_ids.add(wid)
        if w.get("label") not in LABEL_CLASSES:
            problems.append(
                f"windows[{i}] unknown label {w.get('label')!r}")
    return problems


def manifest_sha256(manifest_bytes: bytes) -> str:
    return hashlib.sha256(manifest_bytes).hexdigest()


def freeze_manifest(manifest: dict, out_dir: Path) -> Path:
    """Write windows.json + its sha256 sidecar. Refuses to overwrite:
    labels are frozen at creation and never edited."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "windows.json"
    if manifest_path.exists():
        raise FileExistsError(
            f"{manifest_path} already exists — the corpus manifest is "
            "frozen at creation and never rewritten. A revision needs a "
            "new corpus directory and a logged deviation memo.")
    problems = validate_manifest(manifest)
    if problems:
        raise ValueError(f"refusing to freeze invalid manifest: {problems}")
    manifest = dict(manifest)
    manifest["frozen_at"] = time.time()
    payload = json.dumps(manifest, sort_keys=True, indent=1).encode()
    manifest_path.write_bytes(payload)
    sidecar_path = out_dir / "windows.json.sha256"
    sidecar_path.write_text(manifest_sha256(payload))
    # Frozen means frozen: drop write bits on both files so a casual
    # coordinated rewrite of manifest + sidecar fails at the filesystem
    # before any gate runs.
    manifest_path.chmod(0o444)
    sidecar_path.chmod(0o444)
    return manifest_path


def check_corpus_gate(corpus_dir: Path) -> list:
    """The corpus gate. Returns problems; empty list == gate passes.

    Order matters: membership is enforced BEFORE any detector scoring
    can happen, so a corpus that omits a mandatory case fails here.
    """
    corpus_dir = Path(corpus_dir)
    manifest_path = corpus_dir / "windows.json"
    sidecar_path = corpus_dir / "windows.json.sha256"
    if not manifest_path.exists():
        return [f"no frozen manifest at {manifest_path}"]
    raw = manifest_path.read_bytes()
    problems = []
    if not sidecar_path.exists():
        problems.append("missing windows.json.sha256 freeze receipt")
    elif sidecar_path.read_text().strip() != manifest_sha256(raw):
        problems.append(
            "windows.json content does not match its freeze sha256 — "
            "the manifest was edited after freezing (labels are "
            "immutable)")
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as e:
        return problems + [f"unparseable manifest: {e}"]
    problems += validate_manifest(manifest)
    if not isinstance(manifest.get("windows"), list):
        return problems
    if not manifest.get("frozen_at"):
        problems.append("manifest has no frozen_at — not a frozen corpus")
    windows = [w for w in manifest["windows"] if isinstance(w, dict)]
    by_label: dict = {}
    for w in windows:
        by_label.setdefault(w.get("label"), []).append(w)
    for label in LABEL_CLASSES:
        if not by_label.get(label):
            problems.append(f"label class {label} has no windows")
    for game, labels in MANDATORY_MEMBERS:
        if not any(w.get("game") == game and w.get("label") in labels
                   for w in windows):
            problems.append(
                f"mandatory member missing: game={game} with label in "
                f"{labels} (omitting a hard case invalidates any score)")
    return problems


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-root", type=Path, default=REPO / "runs",
                    help="where the source run directories live")
    ap.add_argument("--out", type=Path,
                    default=REPO / "tests" / "detector_corpus",
                    help="corpus output directory")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true",
                      help="scan sources, write extraction_plan.json "
                           "(no emulator)")
    mode.add_argument("--extract", action="store_true",
                      help="densify planned windows + freeze manifest "
                           "(EMULATOR REQUIRED; fails loudly until "
                           "ReplayDensifier is wired)")
    mode.add_argument("--gate", action="store_true",
                      help="run the corpus gate against --out and exit "
                           "nonzero on any problem")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.gate:
        problems = check_corpus_gate(args.out)
        for p in problems:
            print(f"GATE FAIL: {p}")
        print("corpus gate: " + ("PASS" if not problems else
                                 f"{len(problems)} problem(s)"))
        return 0 if not problems else 1

    plan = build_plan(args.runs_root)
    if args.plan:
        args.out.mkdir(parents=True, exist_ok=True)
        plan_path = args.out / "extraction_plan.json"
        plan_path.write_text(json.dumps(plan, indent=1))
        print(f"plan: {len(plan['candidates'])} log-derived candidates, "
              f"{len(plan['pending_replay'])} trace-window specs pending "
              f"replay, {len(plan['missing_sources'])} missing sources "
              f"-> {plan_path}")
        print(json.dumps(plan["counts_by_label"], indent=1, sort_keys=True))
        if plan["missing_sources"]:
            for m in plan["missing_sources"]:
                print(f"MISSING SOURCE: {m}")
            return 1
        return 0

    # --extract
    densifier = ReplayDensifier()
    for i, planned in enumerate(plan["candidates"] + plan["pending_replay"]):
        densifier.densify(planned, args.out / "windows" / f"w{i:05d}.npz")
    raise AssertionError("unreachable: densifier must have raised")


if __name__ == "__main__":
    sys.exit(main())
