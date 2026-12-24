"""Segment rotation scheduler (process/data layer, no rendering).

Sequences segments from a roster, supervises each segment's component
subprocesses, journals every state transition to disk, and queues
replay items for segments that end CLEAR with a receipt path.
Properties enforced and tested:

  * component failure is contained to the SEGMENT: a component that
    fails to launch, or exits before the segment's end, is an incident -
    the remaining components are torn down and the segment restarts
    within its slot, up to a bounded retry budget. Retries exhausted →
    the segment is recorded CRASH and the scheduler advances. A
    component failure never terminates or restarts the scheduler
    process itself.
  * the journal is the state (crash-only design): an append-only,
    fsync'd JSONL journal is the single source of truth. A restarted
    process replays the journal and resumes - an interrupted segment is
    restarted, the replay-item queue is rebuilt. Replay tolerates torn
    tails and structurally-foreign lines. An exclusive lock allows at
    most one live writer per journal; a second writer refuses to start.
  * every roster entry carries an explicit label (EXHIBITION | LEARNED,
    validated by scripts/show_overlay.py). There is no default: an
    unlabeled entry cannot enter the rotation.

Outcome vocabulary is imported from scripts/soak_harness.py verbatim so
the two segment lifecycles stay alignable; that module is not modified.
Replay-item delivery is at-least-once: the enqueue is journaled before
the segment's end record and an item is retired only by its end record,
so a crash inside a dispatch window can repeat an item but never drop
one. With no player injected, queue entries persist across restarts.

The CLI refuses to run until real component command lines are wired;
`--selfcheck` exercises the scheduler with stub sleep components.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

# Import via the canonical `scripts.` package path so classes are
# identical whether this module is loaded as `scripts.show_rotation`
# (tests) or run from anywhere else - a top-level `import show_overlay`
# would mint a second LedgerError class.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.show_overlay import validate_ledger  # noqa: E402
from scripts.soak_harness import (  # noqa: E402 - shared outcome vocabulary
    OUTCOME_BUDGET,
    OUTCOME_CLEAR,
    OUTCOME_CRASH,
    OUTCOMES,
)


class ComponentWiringNotDone(RuntimeError):
    """Raised where real component command lines must be plugged in."""


class ComponentLaunchError(RuntimeError):
    """A component subprocess could not be started."""

    def __init__(self, component: str, cause: BaseException):
        super().__init__(f"component {component!r} failed to launch: {cause}")
        self.component = component
        self.cause = cause


class RotationLockError(RuntimeError):
    """A second live writer was refused on an already-held journal."""


@dataclass(frozen=True)
class ComponentSpec:
    """One supervised subprocess of a segment."""
    name: str
    argv: Tuple[str, ...]


@dataclass(frozen=True)
class ShowEntry:
    """One roster entry. `ledger` is mandatory - see show_overlay."""
    name: str
    config: str
    budget_s: float
    ledger: str
    root_state: Optional[str] = None


def entries_from_dicts(dicts: Sequence[dict],
                       default_budget_s: float = 480.0,
                       labels: Optional[Mapping[str, str]] = None,
                       ) -> List[ShowEntry]:
    """Build entries. A tier comes from the entry's own `ledger:` key, or
    failing that from `labels[name]`. An entry with neither is an error:
    the tier is never defaulted.

    The mapping exists so a roster that must stay byte-stable (the frozen
    soak roster, whose sha256 is recorded in every soak manifest) can be
    played by the show without editing it.
    """
    entries: List[ShowEntry] = []
    seen = set()
    for i, g in enumerate(dicts):
        if not isinstance(g, dict) or "name" not in g or "config" not in g:
            raise ValueError(f"games[{i}] must have 'name' and 'config'")
        name = str(g["name"])
        if name in seen:
            raise ValueError(f"duplicate game name {name!r}")
        seen.add(name)
        # An inline key always wins and is always validated - even when it
        # is explicitly null, which is a typo, not a request for a lookup.
        if "ledger" in g:
            tier = g["ledger"]
        elif labels is not None and name in labels:
            tier = labels[name]
        else:
            raise ValueError(
                f"games[{i}] ({name!r}) has no 'ledger' and no label was "
                "supplied for it - every segment must be labeled EXHIBITION "
                "or LEARNED; there is no default")
        entries.append(ShowEntry(
            name=name,
            config=str(g["config"]),
            budget_s=float(g.get("budget_s", default_budget_s)),
            ledger=validate_ledger(tier),
            root_state=(str(g["root_state"])
                        if g.get("root_state") is not None else None),
        ))
    if not entries:
        raise ValueError("empty games list")
    return entries


def load_ledger_labels(path: Path) -> Dict[str, str]:
    """Load a game-name -> ledger-tier mapping. Every value is validated
    up front so a typo fails at load, not mid-rotation."""
    path = Path(path)
    data = yaml.safe_load(path.read_bytes())
    if isinstance(data, dict) and isinstance(data.get("labels"), dict):
        data = data["labels"]
    if not isinstance(data, dict) or not data:
        raise ValueError(
            f"labels {path}: expected a non-empty mapping of game name -> "
            "EXHIBITION|LEARNED (optionally under a 'labels:' key)")
    out: Dict[str, str] = {}
    for k, v in data.items():
        try:
            out[str(k)] = validate_ledger(v)
        except Exception as e:
            raise ValueError(f"labels {path}: {k!r}: {e}") from e
    return out


def load_show_roster(path: Path,
                     default_budget_s: float = 480.0,
                     labels: Optional[Mapping[str, str]] = None,
                     ) -> List[ShowEntry]:
    """Load a roster YAML (games list + a ledger tier for every entry,
    inline or from `labels`)."""
    path = Path(path)
    data = yaml.safe_load(path.read_bytes())
    if not isinstance(data, dict) or not isinstance(data.get("games"), list):
        raise ValueError(f"roster {path}: expected mapping with a 'games' list")
    try:
        return entries_from_dicts(data["games"], default_budget_s, labels)
    except ValueError as e:
        raise ValueError(f"roster {path}: {e}") from e


# ---------------------------------------------------------------------------
# Journal (the state)
# ---------------------------------------------------------------------------

@dataclass
class RotationState:
    """State reconstructed by replaying a journal."""
    seg_count: int = 0                     # segments with a segment_end
    next_index: int = 0                    # roster index of the next segment
    interrupted: Optional[dict] = None     # open segment_start, if any
    queue: List[dict] = field(default_factory=list)  # pending replay items
    incidents: int = 0
    started: bool = False


class RotationJournal:
    """Append-only fsync'd JSONL journal; replayable into RotationState."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def append(self, event: str, **fields) -> dict:
        rec = {"t": time.time(), "event": event, **fields}
        line = json.dumps(rec, sort_keys=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return rec

    def records(self) -> List[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn tail write - crash-only tolerance
            if isinstance(rec, dict):
                out.append(rec)
            # non-object JSON lines are foreign, not records: skipped
        return out

    @classmethod
    def replay(cls, path: Path) -> RotationState:
        """Rebuild state from a journal, tolerating malformed records.

        A record missing the fields the reducer needs is skipped the
        same way a torn line is: resume must survive any journal
        content. A replay item is retired only by its ``interstitial_end``
        record - a started-but-not-ended item stays pending, so a crash
        mid-dispatch repeats the item rather than dropping it.
        """
        st = RotationState()
        open_seg: Optional[dict] = None
        ended = set()
        queue: Dict[str, dict] = {}
        for rec in cls(path).records():
            ev = rec.get("event")
            if ev == "rotation_start":
                st.started = True
            elif ev == "segment_start":
                open_seg = rec
            elif ev == "segment_end":
                if open_seg is not None and open_seg.get("seq") == rec.get("seq"):
                    open_seg = None
                st.seg_count = max(st.seg_count, int(rec.get("seq", 0)))
                st.next_index = int(rec.get("roster_index", 0)) + 1
            elif ev == "component_incident":
                st.incidents += 1
            elif ev == "interstitial_enqueued":
                iq_id = rec.get("id")
                if iq_id is not None:
                    queue[iq_id] = rec
            elif ev == "interstitial_end":
                iq_id = rec.get("id")
                if iq_id is not None:
                    ended.add(iq_id)
        if open_seg is not None:
            st.interrupted = open_seg
            st.next_index = int(open_seg.get("roster_index", st.next_index))
            st.seg_count = max(st.seg_count, int(open_seg.get("seq", 0)) - 1)
        st.queue = [queue[k] for k in queue if k not in ended]
        return st


# ---------------------------------------------------------------------------
# Segment supervisor
# ---------------------------------------------------------------------------

class SegmentSupervisor:
    """Runs one segment's components inside its slot; restart-on-failure."""

    def __init__(self, journal: RotationJournal, *,
                 max_restarts: int = 2,
                 poll_interval: float = 0.05,
                 term_grace_s: float = 5.0,
                 clock: Callable[[], float] = time.monotonic):
        self.journal = journal
        self.max_restarts = int(max_restarts)
        self.poll_interval = float(poll_interval)
        self.term_grace_s = float(term_grace_s)
        self.clock = clock

    def _launch(self, components: Sequence[ComponentSpec],
                seg_dir: Path, attempt: int) -> List[Tuple[ComponentSpec, subprocess.Popen]]:
        """Start every component or raise ComponentLaunchError.

        On a failed Popen (missing binary, permissions, any OSError) the
        already-started part of the set is torn down before raising, so
        a partial launch never leaks processes.
        """
        procs: List[Tuple[ComponentSpec, subprocess.Popen]] = []
        for spec in components:
            log_path = seg_dir / f"{spec.name}.attempt{attempt}.log"
            with log_path.open("ab") as log:
                try:
                    p = subprocess.Popen(
                        list(spec.argv), stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True)
                except OSError as exc:
                    self._stop_all(procs)
                    raise ComponentLaunchError(spec.name, exc) from exc
            procs.append((spec, p))
        (seg_dir / "components.json").write_text(json.dumps(
            {"attempt": attempt,
             "components": [{"name": s.name, "pid": p.pid}
                            for s, p in procs]}, indent=1))
        return procs

    def _stop_all(self, procs) -> None:
        for _, p in procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except (ProcessLookupError, PermissionError):
                    pass
        deadline = self.clock() + self.term_grace_s
        for _, p in procs:
            while p.poll() is None and self.clock() < deadline:
                time.sleep(self.poll_interval)
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
                try:
                    # bounded: a process wedged in uninterruptible sleep
                    # must not hang teardown forever
                    p.wait(timeout=self.term_grace_s)
                except subprocess.TimeoutExpired:
                    pass

    def _watch(self, procs, deadline: float):
        """Until deadline: return (spec, returncode) on first death, else None."""
        while self.clock() < deadline:
            for spec, p in procs:
                rc = p.poll()
                if rc is not None:
                    return spec, rc
            time.sleep(self.poll_interval)
        return None

    def run_segment(self, entry: ShowEntry,
                    components: Sequence[ComponentSpec],
                    seg_dir: Path, seq: int) -> Tuple[str, int]:
        """Supervise one segment slot. Returns (outcome, attempts).

        OUTCOME_BUDGET when the component set held until the slot's end,
        OUTCOME_CRASH when the retry budget (or the slot) was exhausted
        by component deaths or launch failures. Refinement to CLEAR is
        the caller's job. A launch failure is journaled as a
        component_incident with returncode null and runs through the
        same bounded-retry path as a post-launch death - it never
        propagates out of the supervisor.
        """
        deadline = self.clock() + entry.budget_s
        attempt = 0
        while True:
            attempt += 1
            try:
                procs = self._launch(components, seg_dir, attempt)
            except ComponentLaunchError as exc:
                self.journal.append(
                    "component_incident", seq=seq, game=entry.name,
                    component=exc.component, returncode=None,
                    error=str(exc.cause), attempt=attempt)
            else:
                died = self._watch(procs, deadline)
                self._stop_all(procs)
                if died is None:
                    return OUTCOME_BUDGET, attempt
                spec, rc = died
                self.journal.append(
                    "component_incident", seq=seq, game=entry.name,
                    component=spec.name, returncode=rc, attempt=attempt)
            if attempt > self.max_restarts:
                self.journal.append(
                    "segment_retry_budget_exhausted", seq=seq,
                    game=entry.name, attempts=attempt)
                return OUTCOME_CRASH, attempt
            if self.clock() >= deadline:
                self.journal.append(
                    "segment_slot_exhausted_during_restart", seq=seq,
                    game=entry.name, attempts=attempt)
                return OUTCOME_CRASH, attempt
            self.journal.append(
                "segment_restart", seq=seq, game=entry.name,
                attempt=attempt + 1)


# ---------------------------------------------------------------------------
# Rotation
# ---------------------------------------------------------------------------

#: components_fn(entry, seg_dir) -> list[ComponentSpec]
ComponentsFn = Callable[[ShowEntry, Path], Sequence[ComponentSpec]]
#: outcome_fn(entry, seg_dir) -> (outcome, receipt_path|None); called only
#: when the component set survived its slot. Default: (BUDGET, None).
OutcomeFn = Callable[[ShowEntry, Path], Tuple[str, Optional[str]]]
#: interstitial_player(queue_entry) -> None; rendering seam, may be None.
InterstitialPlayer = Callable[[dict], None]


class ShowRotation:
    def __init__(self, entries: Sequence[ShowEntry], out_dir: Path,
                 components_fn: ComponentsFn, *,
                 outcome_fn: Optional[OutcomeFn] = None,
                 interstitial_player: Optional[InterstitialPlayer] = None,
                 max_segments: Optional[int] = None,
                 duration_s: Optional[float] = None,
                 max_restarts: int = 2,
                 poll_interval: float = 0.05,
                 term_grace_s: float = 5.0,
                 clock: Callable[[], float] = time.monotonic):
        if not entries:
            raise ValueError("empty roster")
        self.entries = list(entries)
        self.out_dir = Path(out_dir)
        self.components_fn = components_fn
        self.outcome_fn = outcome_fn
        self.interstitial_player = interstitial_player
        self.max_segments = max_segments
        self.duration_s = duration_s
        self.clock = clock
        self.journal = RotationJournal(self.out_dir / "rotation_journal.jsonl")
        self.supervisor = SegmentSupervisor(
            self.journal, max_restarts=max_restarts,
            poll_interval=poll_interval, term_grace_s=term_grace_s,
            clock=clock)
        self._iq_count = 0
        self._terminated = False

    def _handle_signal(self, signum, frame) -> None:
        self._terminated = True
        self.journal.append("terminate_requested", signum=signum)

    def _dispatch_one_interstitial(self, queue: List[dict]) -> None:
        """Play at most one queued item at a segment boundary (FIFO).

        With no player injected, entries stay queued - the journal never
        records a dispatch that did not happen. Items are retired by
        their ``interstitial_end`` record only, so delivery is
        at-least-once across a crash.
        """
        if self.interstitial_player is None or not queue:
            return
        item = queue.pop(0)
        self.journal.append("interstitial_start", id=item["id"],
                            game=item["game"],
                            receipt_path=item["receipt_path"])
        self.interstitial_player(item)
        self.journal.append("interstitial_end", id=item["id"])

    def _acquire_lock(self):
        """Take the single-writer lock or raise RotationLockError.

        flock is released by the kernel when the holding process dies,
        so a stale lockfile from a crashed run never blocks resume; a
        live holder always does.
        """
        lock_path = self.out_dir / "rotation.lock"
        fh = lock_path.open("a+")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.close()
            raise RotationLockError(
                f"{lock_path} is held by a live process - refusing a "
                "second writer on one journal") from None
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        return fh

    def run(self) -> dict:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        lock_fh = self._acquire_lock()
        try:
            return self._run_locked()
        finally:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            finally:
                lock_fh.close()

    def _run_locked(self) -> dict:
        state = RotationJournal.replay(self.journal.path)
        if not state.started:
            self.journal.append(
                "rotation_start",
                roster=[{"name": e.name, "ledger": e.ledger,
                         "budget_s": e.budget_s} for e in self.entries])
        else:
            self.journal.append(
                "rotation_resume", resumed_seg_count=state.seg_count,
                next_index=state.next_index,
                interrupted=(state.interrupted or {}).get("game"),
                pending_interstitials=len(state.queue))
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, self._handle_signal)
            except ValueError:
                pass  # not on the main thread (tests)
        queue = list(state.queue)
        seq = state.seg_count
        idx = state.next_index
        self._iq_count = self._next_iq_seq()
        t0 = self.clock()
        while not self._terminated:
            if self.max_segments is not None and seq >= self.max_segments:
                break
            if (self.duration_s is not None
                    and self.clock() - t0 >= self.duration_s):
                break
            self._dispatch_one_interstitial(queue)
            entry = self.entries[idx % len(self.entries)]
            seq += 1
            seg_dir = self.out_dir / "segments" / f"seg_{seq:04d}_{entry.name}"
            seg_dir.mkdir(parents=True, exist_ok=True)
            started_at = time.time()
            self.journal.append(
                "segment_start", seq=seq, roster_index=idx % len(self.entries),
                game=entry.name, config=entry.config, ledger=entry.ledger,
                budget_s=entry.budget_s, seg_dir=str(seg_dir))
            try:
                components = list(self.components_fn(entry, seg_dir))
            except ComponentWiringNotDone:
                raise  # a deliberate configuration refusal, not an incident
            except Exception as exc:
                # a components_fn failure (bad config/path construction)
                # is contained exactly like a launch failure
                self.journal.append(
                    "component_incident", seq=seq, game=entry.name,
                    component="components_fn", returncode=None,
                    error=str(exc), attempt=0)
                outcome, attempts = OUTCOME_CRASH, 0
            else:
                outcome, attempts = self.supervisor.run_segment(
                    entry, components, seg_dir, seq)
            receipt_path: Optional[str] = None
            if outcome == OUTCOME_BUDGET and self.outcome_fn is not None:
                outcome, receipt_path = self.outcome_fn(entry, seg_dir)
                if outcome not in OUTCOMES:
                    raise ValueError(f"unknown outcome {outcome!r}")
            if outcome == OUTCOME_CLEAR and receipt_path:
                # journaled BEFORE segment_end so a crash between the two
                # records cannot drop the item (at-least-once delivery)
                self._iq_count += 1
                item = {"id": f"iq_{self._iq_count:04d}",
                        "kind": "master_replay", "game": entry.name,
                        "receipt_path": receipt_path,
                        "enqueued_at": time.time()}
                queue.append(item)
                self.journal.append("interstitial_enqueued", **item)
            self.journal.append(
                "segment_end", seq=seq, roster_index=idx % len(self.entries),
                game=entry.name, ledger=entry.ledger, outcome=outcome,
                receipt_path=receipt_path, attempts=attempts,
                started_at=started_at, ended_at=time.time())
            idx += 1
        status = "terminated" if self._terminated else "completed"
        self.journal.append("rotation_end", status=status, segments=seq,
                            pending_interstitials=len(queue))
        return {"status": status, "segments": seq,
                "pending_interstitials": len(queue)}

    def _next_iq_seq(self) -> int:
        # resume-safe item ids: continue after the highest journaled
        ids = []
        for r in self.journal.records():
            if r.get("event") != "interstitial_enqueued":
                continue
            try:
                ids.append(int(str(r.get("id")).split("_")[1]))
            except (IndexError, ValueError):
                continue  # foreign record; same tolerance as replay
        return max(ids, default=0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _unwired_components(entry: ShowEntry, seg_dir: Path):
    raise ComponentWiringNotDone(
        "component wiring not done: no real command lines are connected "
        "for this rotation. Use --selfcheck to exercise the scheduler "
        "with stub components, or inject a components_fn "
        "programmatically. Refusing to run with placeholder commands.")


def _selfcheck_components(entry: ShowEntry, seg_dir: Path):
    stub = (sys.executable, "-c", "import time; time.sleep(3600)")
    return [ComponentSpec("emulator-feed", stub),
            ComponentSpec("overlay", stub),
            ComponentSpec("encoder", stub)]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--roster", type=Path, default=None,
                    help="roster yaml (games list + per-entry ledger). "
                         "Required unless --selfcheck.")
    ap.add_argument("--ledger-labels", type=Path, default=None,
                    help="yaml mapping game name -> EXHIBITION|LEARNED, for "
                         "rosters that carry no inline 'ledger:' key. An "
                         "inline key always wins; an entry with neither is "
                         "an error.")
    ap.add_argument("--out", type=Path, default=None,
                    help="rotation output dir (journal + segments)")
    ap.add_argument("--max-segments", type=int, default=None)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--selfcheck", action="store_true",
                    help="run a stub rotation (no emulator, no roster)")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.selfcheck:
        entries = [
            ShowEntry("stub_a", "<none>", 0.5, "EXHIBITION"),
            ShowEntry("stub_b", "<none>", 0.5, "EXHIBITION"),
        ]
        out = args.out or (REPO / "runs" / "show_rotation"
                           / time.strftime("selfcheck_%Y%m%dT%H%M%SZ",
                                           time.gmtime()))
        rot = ShowRotation(entries, out, _selfcheck_components,
                           max_segments=2)
        summary = rot.run()
        ok = summary["status"] == "completed" and summary["segments"] == 2
        print(f"selfcheck: {'OK' if ok else 'FAIL'} out={out} {summary}")
        return 0 if ok else 1

    if args.roster is None or args.out is None:
        ap.error("--roster and --out are required (or use --selfcheck)")
    labels = (load_ledger_labels(args.ledger_labels)
              if args.ledger_labels is not None else None)
    entries = load_show_roster(args.roster, labels=labels)
    rot = ShowRotation(
        entries, args.out, _unwired_components,
        max_segments=args.max_segments,
        duration_s=(args.hours * 3600.0 if args.hours is not None else None))
    summary = rot.run()
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
