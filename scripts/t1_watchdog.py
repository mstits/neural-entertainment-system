"""T1 escalation watchdog: stall -> probe -> confirm -> classify -> arm.

A pure state machine over injected telemetry, probes, actions and clock,
so the full ladder is testable without an emulator or a live solver. It
CONSUMES the solver's own progress telemetry (``stall_flat_windows``,
``cells``, ``pinned_secs``, ...) — the in-solver stall logic
(go_explore_solve.update_stall) is not re-implemented here — and appends
every transition to the t1_events.jsonl stream (t1_events.py, whose
schema this module treats as read-only).

Ladder (rungs are ordinal, matching the event stream):

  0 passive      monitoring only
  1 tripwire     stall detected from telemetry; sys_load is recorded on
                 every stall so CPU contention can be excluded before a
                 wall is called real
  2 probe        first agency probe (pluggable callable; stubbed in tests)
  3 confirm      hysteresis wait, then a second independent probe — no
                 single-probe action of any kind
  4 classify     deterministic wall-class predicates over the diagnosis
                 bundle; anything unmatched is "unknown", which emits the
                 bundle for out-of-loop diagnosis and STOPS (this module
                 never calls a model; nothing in-loop does)
  5 arm          arm + relaunch, only for arms explicitly enabled in the
                 config (the default config enables none)
  6 destructive  kill/restore/rotate, only if allow_destructive, and only
                 behind a probe pair with no action between its two
                 no-agency verdicts
  7 yield        surrender the slot, gated exactly like a destructive
                 action (a wrongful yield burns the slot)

Two invariants are structural here, not conventions:

- A watchdog with default config never arms, relaunches, destroys or
  yields. It detects, probes, bundles, classifies and holds.
- Destructive actions are asymmetric: a wrongful reset destroys a live
  run, dwelling merely burns budget. Every destructive step (and yield)
  requires two independent no-agency probe confirmations separated by
  the hysteresis wait, with no action executed between them; the
  executor re-checks the pair and refuses otherwise.

Probe verdicts are three-valued and fail AWAY from destruction: only a
well-formed ``{"agency": False}`` reading (a bool, no ``error`` key) is
a no-agency verdict. A probe result that is None, malformed, missing
the agency key, carrying an error, or of the wrong type is "no usable
verdict": it never counts toward the confirmation pair and the
controller holds and records (``degraded`` event) instead of acting.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import t1_events  # noqa: E402

BUNDLE_SCHEMA = "t1_bundle/1"
UNKNOWN = "unknown"

#: Destructive escalation vocabulary (rung 6). "kill" ends the current
#: solver process, "restore" relaunches from the last verified in-play
#: snapshot, "rotate" hands the slot's budget to a fresh attempt. All
#: three destroy the current run's remaining state, hence the gating.
DESTRUCTIVE_ACTIONS = ("kill", "restore", "rotate")

#: wall_class -> arm, per the dispatch table (README "arms dispatch
#: table"). Flags are the solver's own knobs; the "profile:" prefix
#: marks a profile-level actuator rather than a CLI flag. Every entry
#: carries its activation criteria and validation-gate status, and NO
#: entry is armable unless the watchdog config explicitly enables the
#: arm by name — the registry documents, the config authorizes.
ARMS: Dict[str, Dict[str, Any]] = {
    "momentum": {
        "arm": "heuristic_inversion",
        "flags": ("--inversion-pin-secs", "180"),
        "activation": "deep frontier pinned past the self-measured "
                      "saturation window while the archive still grows",
        "validation": "shipped; self-arms in-solver today (default pin 180 s)",
    },
    "coverage": {
        "arm": "coverage_recipes",
        "flags": ("--sel-mode", "count"),
        "activation": "cell-key churn / self-similar states while the "
                      "archive is flat",
        "validation": "shipped default-off; receipted in the 4-4 maze "
                      "campaign",
    },
    "orthogonal": {
        "arm": "ortho",
        "flags": ("--ortho", "up"),
        "activation": "gx pinned while y-bands starve (per-column "
                      "occupancy extremes)",
        "validation": "FORGE-PENDING-VALIDATION; agent-forged, "
                      "unvalidated, no clear attributable",
    },
    "doomed_tip": {
        "arm": "frontier_throttle",
        "flags": ("--frontier-throttle", "1"),
        "activation": "deep tips keep dying at a fixed offset past the "
                      "frontier",
        "validation": "shipped default-off (0 = off)",
    },
    "discrete_transition": {
        "arm": "hold_macros",
        "flags": ("profile:solve.room_advance",),
        "activation": "room byte advances with no progress gradient "
                      "toward the exit",
        "validation": "shipped; macros auto-derived from the profile's "
                      "own action space (derive_transition_macros)",
    },
}

#: Classifier thresholds. Overridable per-config; defaults follow the
#: solver's own conventions (inversion pin default 180 s).
DEFAULT_THRESHOLDS: Dict[str, float] = {
    "momentum_pin_s": 180.0,
    "coverage_churn_min": 0.9,
    "doomed_tip_min_deaths": 20,
    "doomed_tip_modal_frac": 0.5,
}


# ---------------------------------------------------------------------
# Telemetry summary + deterministic wall classifier
# ---------------------------------------------------------------------

#: (progress.jsonl field, summary delta name) pairs measured first->last
#: over the window.
_DELTA_FIELDS = (
    ("cells", "cells_delta"),
    ("steps", "steps_delta"),
    ("max_gx_in_max_area", "gx_delta"),
    ("max_room", "room_delta"),
    ("c_local", "c_local_delta_w"),
)

#: Last-record fields copied into the summary verbatim when present.
_LAST_FIELDS = (
    "cells", "solutions", "sps", "elapsed_s", "stall_flat_windows",
    "pinned_secs", "yband_starved_cols", "tip_deaths",
    "tip_death_modal_frac", "cell_key_churn",
)


def _num(v: Any) -> Optional[float]:
    """A usable numeric reading, or None. NaN/Inf are invalid telemetry,
    NOT numbers: a NaN that flowed into a comparison would poison every
    subsequent reading (`x <= nan` is always False), silently swallowing
    a real stall. Invalid readings are treated as missing, so the stall
    signal is evaluated from the remaining valid signals."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return v if math.isfinite(v) else None


def _json_safe(v: Any) -> Any:
    """Recursively strip non-portable values for the event stream and
    bundles: non-finite floats become None (missing), unknown types
    become their repr. Guarantees RFC-8259 output (no bare NaN/Inf)."""
    if v is None or isinstance(v, (bool, str, int)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, Mapping):
        return {str(k): _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return repr(v)


def summarize_telemetry(records: Iterable[dict]) -> dict:
    """Window deltas + latest readings, the classifier's whole input."""
    recs = [r for r in records if isinstance(r, dict)]
    out: dict = {"n_records": len(recs)}
    if not recs:
        return out
    first, last = recs[0], recs[-1]
    for src, name in _DELTA_FIELDS:
        a, b = _num(first.get(src)), _num(last.get(src))
        out[name] = (b - a) if a is not None and b is not None else None
    for src in _LAST_FIELDS:
        if src in last:
            out[src] = _json_safe(last[src])
    out["fields_present"] = sorted(set().union(*(r.keys() for r in recs)))
    return out


def classify_wall(summary: dict,
                  thresholds: Optional[Dict[str, float]] = None
                  ) -> Tuple[str, dict]:
    """Map a telemetry summary onto the dispatch table, or "unknown".

    Predicates fire only on their SPECIFIC measured signatures; a bare
    flat archive is NOT evidence of any wall class (the statistic that
    would certify a generic wall was struck upstream — 22 candidates
    over 103 archives, 0 separated stuck from about-to-finish — so a
    stall without a signature abstains to "unknown", whose only arm is
    the diagnosis bundle). Missing telemetry fields fail their
    predicate; they never default to a match.
    """
    th = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    ev: dict = {k: summary.get(k) for k in (
        "cells_delta", "steps_delta", "gx_delta", "room_delta",
        "pinned_secs", "yband_starved_cols", "tip_deaths",
        "tip_death_modal_frac", "cell_key_churn", "n_records")}
    ev["thresholds"] = th

    gx = _num(summary.get("gx_delta"))
    cells = _num(summary.get("cells_delta"))
    room = _num(summary.get("room_delta"))
    pinned = _num(summary.get("pinned_secs"))
    starved = _num(summary.get("yband_starved_cols"))
    deaths = _num(summary.get("tip_deaths"))
    modal = _num(summary.get("tip_death_modal_frac"))
    churn = _num(summary.get("cell_key_churn"))
    steps = _num(summary.get("steps_delta"))

    if room is not None and room > 0 and gx == 0:
        ev["predicate"] = "room byte advances while the gx gradient is flat"
        return "discrete_transition", ev
    if gx == 0 and starved is not None and starved > 0:
        ev["predicate"] = "gx pinned while y-band columns starve"
        return "orthogonal", ev
    if (deaths is not None and deaths >= th["doomed_tip_min_deaths"]
            and modal is not None and modal >= th["doomed_tip_modal_frac"]):
        ev["predicate"] = "deep-tip deaths concentrate at a fixed offset"
        return "doomed_tip", ev
    if (pinned is not None and pinned >= th["momentum_pin_s"]
            and cells is not None and cells > 0):
        ev["predicate"] = ("frontier pinned past the saturation window "
                           "while the archive still grows")
        return "momentum", ev
    if (churn is not None and churn >= th["coverage_churn_min"]
            and cells is not None and cells <= 0
            and steps is not None and steps > 0):
        ev["predicate"] = "cell-key churn with a flat archive"
        return "coverage", ev
    ev["predicate"] = "no known wall-class signature measured"
    return UNKNOWN, ev


# ---------------------------------------------------------------------
# Diagnosis bundle
# ---------------------------------------------------------------------

_UNSAFE_COMPONENT = re.compile(r"[^A-Za-z0-9._-]+")


def _fs_component(name: Any) -> str:
    """Collapse an identifier to a single safe path component.

    Path separators and any other non-portable characters become "_",
    so a hostile run_id can never introduce extra path segments."""
    s = _UNSAFE_COMPONENT.sub("_", str(name))
    return s or "unnamed"


def write_bundle(bundle_dir: str, *, run_id: str, game: str, ts: float,
                 sys_load: dict, config_snapshot: dict,
                 telemetry_summary: dict, probes: list,
                 wall_class: str, evidence: dict, receipts: dict) -> str:
    """Write one versioned diagnosis bundle; returns its path.

    The bundle is a diagnosis artifact for the out-of-loop tier: it arms
    nothing and authorizes nothing (same discipline as the cv_t1_roots
    staging manifests).
    """
    # A receipt entry pointing at nothing is worse than no entry: it
    # gives the bundle a receipt-shaped field it cannot back. Empty
    # values are dropped and the backing is stated outright.
    backed = {k: v for k, v in (receipts or {}).items() if v}
    bundle = {
        "schema": BUNDLE_SCHEMA,
        "purpose": "T1 diagnosis bundle. This artifact arms nothing and "
                   "authorizes nothing.",
        "generated_ts": ts,
        "run_id": run_id,
        "game": game,
        "sys_load": sys_load,
        "config": config_snapshot,
        "telemetry_summary": telemetry_summary,
        "probes": probes,
        "candidate_wall_class": wall_class,
        "evidence": evidence,
        "receipts": backed,
        "receipts_backed": bool(backed),
    }
    base = Path(bundle_dir)
    base.mkdir(parents=True, exist_ok=True)
    root = base.resolve()
    path = (root / f"t1_bundle_{_fs_component(run_id)}_{int(ts)}.json"
            ).resolve()
    # Containment is asserted on the resolved (realpath) parent, not a
    # string prefix: the bundle must live directly inside bundle_dir.
    if path.parent != root:
        raise ValueError(
            f"bundle path {str(path)!r} escapes bundle_dir {str(root)!r}")
    path.write_text(json.dumps(_json_safe(bundle), indent=1, sort_keys=True,
                               allow_nan=False) + "\n",
                    encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------
# Config + injected interfaces
# ---------------------------------------------------------------------

@dataclass
class WatchdogConfig:
    """Escalation policy. The default posture is observe-and-diagnose:
    no arms enabled, no destructive actions, no yield."""
    run_id: str
    game: str
    events_path: Optional[str] = None
    bundle_dir: str = "."
    #: Flat-archive tripwire, in consecutive flat 60 s windows. 3
    #: matches the soak backend's STALL convention so the two layers
    #: never disagree about what a stall is.
    stall_flat_windows: int = 3
    #: Frontier-pin tripwire (seconds); None = off. Requires the
    #: pinned_secs telemetry field, which today is only emitted when
    #: the ortho arm is on.
    pin_tripwire_s: Optional[float] = None
    hysteresis_wait_s: float = 10.0
    #: Anti-oscillation hysteresis: after standing down, the tripwire
    #: stays disarmed this long. A real counterfactual probe costs
    #: seconds of emulator time, so a stall/probe/recover cycle that
    #: re-fires on every tick is a probe storm, not supervision.
    #: Defaults to one progress window (the telemetry cadence).
    recover_cooldown_s: float = 60.0
    #: How long total telemetry silence after an escalation is allowed
    #: to look like "still settling" before the queue advances anyway.
    #: A killed process never reports again, so without this the
    #: recovery steps behind it are unreachable. Two progress windows.
    watch_timeout_s: float = 120.0
    window_records: int = 30
    #: Arm names (ARMS[*]["arm"]) this watchdog may arm. DEFAULT EMPTY:
    #: a default-config watchdog never emits armed/relaunched.
    enabled_arms: Tuple[str, ...] = ()
    #: Destructive rungs are opt-in twice over: this flag, and the
    #: sequence below cannot even be set without it.
    allow_destructive: bool = False
    destructive_sequence: Optional[Tuple[str, ...]] = None
    allow_yield: bool = False
    #: When set, a stall under loadavg1 above this holds the ladder at
    #: the tripwire with contention_suspect evidence instead of probing:
    #: CPU contention is excluded before a wall is called real.
    max_loadavg1: Optional[float] = None
    thresholds: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("run_id", "game"):
            v = getattr(self, name)
            if (not isinstance(v, str) or not v or ".." in v
                    or any(sep in v for sep in ("/", "\\"))
                    or any(ord(ch) < 32 for ch in v)):
                raise ValueError(
                    f"{name} must be a non-empty string without path "
                    f"separators, '..', or control characters; got {v!r}")
        known = {entry["arm"] for entry in ARMS.values()}
        bad = set(self.enabled_arms) - known
        if bad:
            raise ValueError(f"unknown arm(s) in enabled_arms: {sorted(bad)}; "
                             f"known: {sorted(known)}")
        if self.destructive_sequence is not None and not self.allow_destructive:
            raise ValueError(
                "destructive_sequence is set but allow_destructive is False "
                "— destructive actions must be explicitly enabled")
        if self.destructive_sequence is not None:
            bad = set(self.destructive_sequence) - set(DESTRUCTIVE_ACTIONS)
            if bad:
                raise ValueError(f"unknown destructive action(s): {sorted(bad)}")
        if self.stall_flat_windows < 1:
            raise ValueError("stall_flat_windows must be >= 1")
        if self.hysteresis_wait_s <= 0:
            raise ValueError("hysteresis_wait_s must be > 0 — a zero wait "
                             "collapses the probe pair into one reading")
        if self.recover_cooldown_s < 0:
            raise ValueError("recover_cooldown_s must be >= 0")
        if self.watch_timeout_s <= 0:
            raise ValueError("watch_timeout_s must be > 0 — a killed run "
                             "emits no telemetry, so a zero or negative "
                             "timeout strands the recovery steps")
        if self.window_records < 2:
            raise ValueError("window_records must be >= 2")

    def resolved_destructive_sequence(self) -> Tuple[str, ...]:
        if not self.allow_destructive:
            return ()
        if self.destructive_sequence is not None:
            return tuple(self.destructive_sequence)
        return DESTRUCTIVE_ACTIONS

    def snapshot(self) -> dict:
        out = {}
        for k, v in vars(self).items():
            if isinstance(v, tuple):
                v = list(v)
            if v is None or isinstance(v, (str, int, float, bool, list, dict)):
                out[k] = v
        return out


@dataclass
class Actions:
    """Effectors, all injected. arm(arm_name, flags, wall_class);
    relaunch(arm_name, flags); destructive(action_name); yield_slot()."""
    arm: Optional[Callable[..., Any]] = None
    relaunch: Optional[Callable[..., Any]] = None
    destructive: Optional[Callable[[str], Any]] = None
    yield_slot: Optional[Callable[[], Any]] = None


def default_sys_load() -> dict:
    try:
        l1, l5, l15 = os.getloadavg()
    except OSError:  # pragma: no cover - platform without getloadavg
        return {"loadavg1": -1.0}
    return {"loadavg1": l1, "loadavg5": l5, "loadavg15": l15,
            "cores": os.cpu_count()}


# ---------------------------------------------------------------------
# The controller
# ---------------------------------------------------------------------

class Watchdog:
    """Pure escalation controller; drive it with tick(now).

    ``telemetry`` is a callable returning the next progress record (or
    None when there is nothing new) or any iterable of records.
    ``probe`` is a callable returning a mapping with at least
    ``{"agency": bool}``; anything else is treated as "no usable
    verdict" and holds the ladder (see module docstring). Time only
    enters through tick(now), so tests own the clock completely.
    """

    def __init__(self, telemetry, probe: Callable[[], dict],
                 config: WatchdogConfig,
                 actions: Optional[Actions] = None,
                 sys_load_fn: Callable[[], dict] = default_sys_load):
        if callable(telemetry):
            self._poll = telemetry
        else:
            it = iter(telemetry)
            self._poll = lambda: next(it, None)
        self.probe = probe
        self.cfg = config
        self.actions = actions or Actions()
        self.sys_load_fn = sys_load_fn
        if config.enabled_arms and (self.actions.arm is None
                                    or self.actions.relaunch is None):
            raise ValueError("enabled_arms requires arm and relaunch actions")
        if config.allow_destructive and self.actions.destructive is None:
            raise ValueError("allow_destructive requires a destructive action")
        if config.allow_yield and self.actions.yield_slot is None:
            raise ValueError("allow_yield requires a yield_slot action")
        self.state = "passive"
        self.rung = 0
        self.window: deque = deque(maxlen=config.window_records)
        self.incident: Optional[dict] = None
        self.events: list = []

        self._flat = {"flat_windows": 0, "last_cells": None}
        #: Records seen so far, and how far judgement has already been
        #: carried. The tripwire reads window[-1], which persists after
        #: an incident resolves, so without this the same record would
        #: re-open an incident on every tick forever.
        self._seq = 0
        self._judged_through = 0
        self._cooldown_until = 0.0

    # -- event plumbing ------------------------------------------------

    def _emit(self, now: float, event: str, rung: int, **extra) -> None:
        rec = {"v": t1_events.SCHEMA_VERSION, "ts": now,
               "run_id": self.cfg.run_id, "game": self.cfg.game,
               "event": event, "rung": rung}
        rec.update(extra)
        rec = _json_safe(rec)
        if self.cfg.events_path:
            t1_events.append_event(self.cfg.events_path, rec)
        else:
            t1_events.validate_event(rec)
        self.events.append(rec)
        self.rung = rung

    # -- telemetry bookkeeping ----------------------------------------

    def _update_flat(self, rec: dict) -> None:
        # Mirrors go_explore_solve.update_stall's semantics (bump when
        # the archive failed to grow, reset otherwise) for telemetry
        # streams that lack the solver's own stall_flat_windows field.
        c = _num(rec.get("cells"))
        if c is None:
            return
        last = self._flat["last_cells"]
        self._flat["flat_windows"] = (self._flat["flat_windows"] + 1
                                      if last is not None and c <= last else 0)
        self._flat["last_cells"] = c

    def _flat_windows(self) -> int:
        last = self.window[-1] if self.window else {}
        fw = last.get("stall_flat_windows")
        if isinstance(fw, int) and not isinstance(fw, bool):
            return fw
        return self._flat["flat_windows"]

    def _tripped(self) -> Optional[dict]:
        if not self.window:
            return None
        fw = self._flat_windows()
        if fw >= self.cfg.stall_flat_windows:
            return {"tripwire": "flat_archive", "flat_windows": fw}
        ps = _num(self.window[-1].get("pinned_secs"))
        if (self.cfg.pin_tripwire_s is not None and ps is not None
                and ps >= self.cfg.pin_tripwire_s):
            return {"tripwire": "frontier_pin", "pinned_secs": ps}
        return None

    def _stall_cleared(self, rec: dict) -> bool:
        """Has the condition that opened this incident resolved itself?"""
        inc = self.incident
        if inc is None:
            return False
        if inc["tripwire"] == "frontier_pin":
            ps = _num(rec.get("pinned_secs"))
            return ps is not None and ps < float(self.cfg.pin_tripwire_s)
        c = _num(rec.get("cells"))
        if c is not None and c > inc["cells_at_open"]:
            return True
        return rec.get("stall_flat_windows") == 0

    # -- the ladder ----------------------------------------------------

    def tick(self, now: float) -> None:
        """Advance the ladder one step. Never raises on a run fault.

        This is the unattended safety layer: a probe that raises
        (emulator fork failed, OOM) or a bundle write that fails must
        not take supervision of the run down with it, and must not
        leave a half-executed escalation behind. Any such failure
        degrades to hold-and-record — dwelling is the acceptable
        failure, losing the watchdog is not. BaseException still
        propagates: KeyboardInterrupt and SystemExit belong to the
        operator, not to the run being supervised.
        """
        try:
            self._advance(now)
        except Exception as exc:
            self._hold_and_record(now, "tick failed; supervision degraded",
                                  error=repr(exc),
                                  error_type=type(exc).__name__)

    def _advance(self, now: float) -> None:
        rec = self._poll()
        if isinstance(rec, dict):
            self.window.append(rec)
            self._seq += 1
            self._update_flat(rec)
            if self.incident is not None:
                # The run is reporting again, so it is not the provably
                # dead run the post-destruction allowance covers.
                self.incident.pop("recovery_after_destruction", None)
            if self.state == "watch":
                self.incident["watch_records"] += 1
            # Recovery outranks every rung, including hold and the
            # destructive wait: a run that resumed progress is live,
            # and acting on it would be the wrongful reset.
            if self.incident is not None and self._stall_cleared(rec):
                self._recover(now, "telemetry: progress resumed")
                return
        getattr(self, "_state_" + self.state)(now)

    def _state_passive(self, now: float) -> None:
        # Judge each piece of evidence once. window[-1] outlives the
        # incident it opened, so re-reading it would re-open the same
        # incident every tick; and a run that just stood down gets one
        # cooldown window before the tripwire re-arms.
        if self._seq <= self._judged_through or now < self._cooldown_until:
            return
        trip = self._tripped()
        if trip is None:
            return
        sys_load = self.sys_load_fn()
        last = self.window[-1] if self.window else {}
        self.incident = {
            "opened_ts": now,
            "tripwire": trip["tripwire"],
            "cells_at_open": _num(last.get("cells")) or 0,
            "probes": [],
            "actions_since_probe": 0,
            "queue": [],
            "watch_records": 0,
        }
        contended = (self.cfg.max_loadavg1 is not None
                     and _num(sys_load.get("loadavg1")) is not None
                     and sys_load["loadavg1"] > self.cfg.max_loadavg1)
        if contended:
            trip = {**trip, "contention_suspect": True,
                    "max_loadavg1": self.cfg.max_loadavg1}
        self._emit(now, "stall_detected", 1, sys_load=sys_load, evidence=trip)
        if contended:
            self.state = "contention"
        else:
            self._first_probe(now)

    def _state_contention(self, now: float) -> None:
        sys_load = self.sys_load_fn()
        l1 = _num(sys_load.get("loadavg1"))
        if l1 is not None and l1 <= self.cfg.max_loadavg1:
            self._first_probe(now)

    def _first_probe(self, now: float) -> None:
        verdict = self._run_probe(now, rung=2)
        if verdict is True:
            self._recover(now, "probe: agency present — stand down")
            return
        if verdict is None:
            self._hold_and_record(now, "probe returned no usable verdict")
            return
        self.state = "confirm_wait"
        self.incident["reprobe_at"] = now + self.cfg.hysteresis_wait_s

    def _state_confirm_wait(self, now: float) -> None:
        if now < self.incident["reprobe_at"]:
            return
        verdict = self._run_probe(now, rung=3)
        if verdict is True:
            self._recover(now, "re-probe: agency present — stand down")
            return
        if verdict is None:
            self._hold_and_record(now, "re-probe returned no usable verdict")
            return
        self._confirmed(now)

    def _confirmed(self, now: float) -> None:
        summary = summarize_telemetry(self.window)
        wall_class, evidence = classify_wall(summary, self.cfg.thresholds)
        bundle_path = write_bundle(
            self.cfg.bundle_dir, run_id=self.cfg.run_id, game=self.cfg.game,
            ts=now, sys_load=self.sys_load_fn(),
            config_snapshot=self.cfg.snapshot(), telemetry_summary=summary,
            probes=list(self.incident["probes"]), wall_class=wall_class,
            evidence=evidence,
            receipts={"events_jsonl": self.cfg.events_path})
        self.incident["wall_class"] = wall_class
        self.incident["bundle_path"] = bundle_path
        self._emit(now, "classified", 4, wall_class=wall_class,
                   evidence={**evidence, "bundle_path": bundle_path})
        if wall_class == UNKNOWN:
            # No known signature: the bundle IS the output. The agentic
            # tier is invoked out-of-loop by the operator/rotation; this
            # controller stops here (and still stands down on recovery).
            self.state = "hold"
            return
        queue = []
        entry = ARMS[wall_class]
        if entry["arm"] in self.cfg.enabled_arms:
            queue.append(("arm", wall_class))
        queue.extend(("destructive", a)
                     for a in self.cfg.resolved_destructive_sequence())
        if self.cfg.allow_yield:
            queue.append(("yield", None))
        self.incident["queue"] = queue
        if not queue:
            self.state = "hold"
            return
        self._advance_queue(now)

    def _advance_queue(self, now: float) -> None:
        inc = self.incident
        if not inc["queue"]:
            self.state = "hold"
            self._record_degraded(
                now, "escalation queue exhausted; nothing further this "
                     "config may do",
                wall_class=inc.get("wall_class"),
                destroyed=bool(inc.get("destroyed")))
            return
        kind, val = inc["queue"].pop(0)
        if kind == "arm":
            entry = ARMS[val]
            flags = tuple(entry["flags"])
            self.actions.arm(entry["arm"], flags, val)
            self._emit(now, "armed", 5, arm=entry["arm"], flags=list(flags),
                       evidence={"wall_class": val,
                                 "activation": entry["activation"],
                                 "validation": entry["validation"]})
            self.actions.relaunch(entry["arm"], flags)
            self._emit(now, "relaunched", 5, arm=entry["arm"],
                       flags=list(flags))
            inc["actions_since_probe"] += 1
            inc["watch_records"] = 0
            inc["watch_since"] = now
            self._flat = {"flat_windows": 0, "last_cells": None}
            self.state = "watch"
            return
        # Destructive or yield: requires a probe pair with no action
        # between its two verdicts. The rung-2/3 pair qualifies when it
        # is still fresh; anything after an executed action needs a new
        # pair.
        rung = 7 if kind == "yield" else 6
        if self._escalation_gate() is not None:
            self._execute_escalation(now, kind, val)
            return
        inc["pending"] = (kind, val, rung)
        verdict = self._run_probe(now, rung=rung)
        if verdict is True:
            self._recover(now, "probe: agency present — stand down")
            return
        if verdict is None:
            self._hold_and_record(now, "probe returned no usable verdict")
            return
        inc["reprobe_at"] = now + self.cfg.hysteresis_wait_s
        self.state = "escalate_wait"

    def _state_watch(self, now: float) -> None:
        # A relaunch just happened; require at least one fresh telemetry
        # record before judging it, or the stale pre-relaunch window
        # escalates instantly.
        inc = self.incident
        if inc["watch_records"] >= 1:
            if self._tripped() is not None:
                self._advance_queue(now)
            return
        # Total silence since the last escalation. A `kill` produces
        # exactly this: the process is dead, so it emits no telemetry,
        # so watch never re-trips and the `restore`/`rotate` steps that
        # would revive the slot sit unreachable in the queue forever.
        # Leaving the run dead is strictly worse than dwelling, which is
        # the failure the asymmetry licenses.
        if now - inc.get("watch_since", now) < self.cfg.watch_timeout_s:
            return
        self._record_degraded(
            now, "no telemetry since the last escalation; advancing the "
                 "recovery queue",
            silent_s=now - inc.get("watch_since", now),
            after_destructive=bool(inc.get("destroyed")),
            queue=[list(q) for q in inc["queue"]])
        # A step we took ourselves already destroyed this run, and no
        # telemetry has arrived since. There is no live run left for the
        # probe pair to protect, so the recovery-directed remainder of
        # the queue may run without a fresh pair. Any telemetry at all
        # revokes this (see _advance) and normal gating resumes.
        if inc.get("destroyed"):
            inc["recovery_after_destruction"] = True
        self._advance_queue(now)

    def _state_escalate_wait(self, now: float) -> None:
        if now < self.incident["reprobe_at"]:
            return
        kind, val, rung = self.incident["pending"]
        verdict = self._run_probe(now, rung=rung)
        if verdict is True:
            self._recover(now, "re-probe: agency present — stand down")
            return
        if verdict is None:
            self._hold_and_record(now, "re-probe returned no usable verdict")
            return
        self._execute_escalation(now, kind, val)

    def _execute_escalation(self, now: float, kind: str, val) -> None:
        inc = self.incident
        # Defense in depth: the state machine already guarantees this,
        # but a destructive step re-verifies its own precondition.
        gate = self._escalation_gate()
        if gate is None:
            self.state = "hold"
            return
        if kind == "destructive":
            self.actions.destructive(val)
            self._emit(now, "escalated", 6,
                       evidence={"action": val, "destructive": True,
                                 "gate": gate})
            inc["actions_since_probe"] += 1
            inc["watch_records"] = 0
            inc["watch_since"] = now
            inc["destroyed"] = True
            self._flat = {"flat_windows": 0, "last_cells": None}
            self.state = "watch"
            return
        self.actions.yield_slot()
        self._emit(now, "yielded", 7)
        self.incident = None
        self.state = "yielded"

    def _state_hold(self, now: float) -> None:
        # Confirmed stall with nothing this config may do about it.
        # Recovery (in tick) is the only exit.
        return

    def _state_yielded(self, now: float) -> None:
        # Terminal: the slot was surrendered.
        return

    # -- probes + recovery --------------------------------------------

    @staticmethod
    def _probe_verdict(res: Any) -> Optional[bool]:
        """True = agency, False = a genuine no-agency verdict, None = no
        usable verdict. Only a mapping carrying a bool ``agency`` and no
        error is a verdict; everything else (None, wrong type, missing
        or non-bool agency, ``error`` present) is ambiguity, and per the
        wrongful-reset asymmetry ambiguity must never read as no-agency.
        """
        if not isinstance(res, Mapping):
            return None
        if res.get("error"):
            return None
        agency = res.get("agency")
        if not isinstance(agency, bool):
            return None
        return agency

    def _run_probe(self, now: float, rung: int) -> Optional[bool]:
        res = self.probe()
        verdict = self._probe_verdict(res)
        entry: dict = {"ts": now, "agency": verdict}
        if verdict is None:
            entry["invalid"] = True
        self.incident["probes"].append(entry)
        extras = ({k: v for k, v in res.items() if k != "agency"}
                  if isinstance(res, Mapping) else {})
        if verdict is None:
            self._emit(now, "probe_result", rung,
                       evidence={"agency": None, "verdict": "invalid",
                                 **extras})
            return None
        self.incident["actions_since_probe"] = 0
        self._emit(now, "probe_result", rung,
                   evidence={"agency": verdict, **extras})
        return verdict

    def _escalation_gate(self) -> Optional[str]:
        """Which rule authorizes the next destructive step, or None.

        Normally a fresh no-agency probe pair, hysteresis apart, with no
        action executed between its two verdicts. The one exception is a
        run this controller already destroyed that has been silent ever
        since: the live run the pair exists to protect is provably gone,
        so the recovery remainder of the queue may proceed. Any
        telemetry revokes it (see _advance).
        """
        inc = self.incident
        if self._confirm_pair_ok() and inc["actions_since_probe"] == 0:
            return "probe_pair"
        if inc.get("recovery_after_destruction"):
            return "post_destruction_recovery"
        return None

    def _confirm_pair_ok(self) -> bool:
        probes = self.incident["probes"]
        if len(probes) < 2:
            return False
        a, b = probes[-2], probes[-1]
        return (a["agency"] is False and b["agency"] is False
                and b["ts"] - a["ts"] >= self.cfg.hysteresis_wait_s)

    def _hold_and_record(self, now: float, why: str, **extra) -> None:
        """Fail-safe posture: park the ladder and note it in-stream.

        Used when a step cannot be completed honestly (unusable probe
        verdict, and — via the tick boundary — I/O or probe failure).
        Holding burns budget; acting on ambiguity could destroy a live
        run. Recovery via telemetry remains the exit."""
        if self.incident is not None:
            self.state = "hold"
        self._record_degraded(now, why, **extra)

    def _record_degraded(self, now: float, why: str, **extra) -> None:
        """Note a degraded step in-stream without changing posture."""
        rec = _json_safe(
            {"v": t1_events.SCHEMA_VERSION, "ts": now,
             "run_id": self.cfg.run_id, "game": self.cfg.game,
             "event": "degraded", "rung": self.rung,
             "evidence": {"why": why, "posture": self.state, **extra}})
        try:
            if self.cfg.events_path:
                t1_events.append_event(self.cfg.events_path, rec)
            else:
                t1_events.validate_event(rec)
        except Exception:
            # The stream itself is the failing resource; the in-memory
            # copy below is the record of last resort.
            pass
        self.events.append(rec)

    def _recover(self, now: float, why: str) -> None:
        self._emit(now, "recovered", 0, evidence={"why": why})
        self.incident = None
        self.state = "passive"
        self._flat = {"flat_windows": 0, "last_cells": None}
        # Everything seen up to here has now been judged and resolved,
        # and the tripwire holds its fire for one cooldown window.
        self._judged_through = self._seq
        self._cooldown_until = now + self.cfg.recover_cooldown_s
