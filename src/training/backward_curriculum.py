"""Backward start-state curriculum — reverse curriculum from a solver tape.

Salimans & Chen (arXiv:1812.03381, "Learning Montezuma's Revenge from a
Single Demonstration") do NOT imitate the demonstration: they use it only
as a source of START STATES. Training begins near the end of the tape and
the restart cursor walks BACKWARD as the policy earns each rung, until the
agent is starting from the true entrance and the demonstration has been
fully consumed. The reward is the only learning signal at every rung — no
action labels ever reach the network.

That distinction is why this module exists at all. Naive behavior cloning
on the same tapes was ELIMINATED for this stack in Dossier v3 (2026-07-23):
clone accuracy 1.0 collapsed to 0.00 success under the honest sticky
protocol. The tape is a curriculum, not a teacher.

Three pieces, all pure so they unit-test without an emulator:

* `snapshot_steps` — which action-steps a minter should snapshot, given a
  tape length and a frame stride. `scripts/mint_backward_states.py` is the
  only production caller.
* `TauScheduler` — the backward cursor. Holds a trailing success window at
  the current rung and walks tau back by a fixed number of tape entries
  once that window clears the advance threshold over enough attempts.
  Small-sample gates are the known failure mode on this project (3-episode
  gates were measured to be mirages behind a true success rate under
  1/400), so the attempt floor is a hard precondition, not a suggestion.
* `RungBudget` — the per-rung episode step cap. Deep rungs (near the
  entrance) get more room than near-flag rungs, so an attempt that will
  never resolve is cut short and SCORED instead of running out the clock.
* `draw_restart` — the length-balanced draw over {window entries, true
  entrance}. The true entrance is ALWAYS in the pool, so the terminal
  curriculum (tau == 0) is exactly the honest start distribution and the
  in-training entrance success rate is measurable throughout the run.

The window itself is `go_explore.start_window` — one implementation of
"trailing window behind an anchor" for the whole repo, already tested.

Index format (`index.json`, written by the minter, read by `load_index`):

    {"level": "1-1", "frame_skip": 4, "every_frames": 4,
     "stride_steps": 1, "n_actions": 903, ...,
     "entries": [{"step": 0, "frame": 0, "gx": 40, "area": 0,
                  "file": "s_000000.state"}, ...]}
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

INDEX_NAME = "index.json"
STATE_PREFIX = "s_"
STATE_SUFFIX = ".state"

# Defaults mirror the trainer's `reinforce.backward_curriculum` block so a
# config that omits a key and a caller that omits an argument agree.
DEFAULT_EVERY_FRAMES = 4
DEFAULT_WINDOW_FRAMES = 160
DEFAULT_ADVANCE_ACTIONS = 40
DEFAULT_ADVANCE_THRESHOLD = 0.2
DEFAULT_MIN_ATTEMPTS = 30
DEFAULT_ENTRANCE_WEIGHT = 1.0
# Within-segment gx dip (pixels) treated as sub-tile jitter rather than a
# real regression by `gx_report`. One SMB tile.
DEFAULT_GX_TOLERANCE = 16
# A drop that LANDS at or below this gx is the coordinate re-basing at a
# new region's origin (pipe / vine / castle), not a regression. One page.
DEFAULT_GX_RESET_MAX = 256

# Sentinel returned by `draw_restart` for "use the true level entrance".
ENTRANCE = -1

# Schema tag on `TauScheduler.state_dict()`. Bumped only if the meaning of
# a field changes; readers tolerate its absence.
STATE_VERSION = 1


@dataclass(frozen=True)
class StateEntry:
    """One minted savestate: where on the tape it was taken."""

    step: int      # action index the state was captured BEFORE
    frame: int     # NES frames elapsed from the tape root
    gx: int        # global x at capture (telemetry / monotonicity gate)
    area: int      # area byte at capture (segments the gx gate)
    file: str      # basename inside the states dir

    def as_dict(self) -> dict:
        return {"step": self.step, "frame": self.frame, "gx": self.gx,
                "area": self.area, "file": self.file}


# ---- minting (pure planning half) -----------------------------------


def snapshot_steps(
    n_actions: int,
    *,
    frames_per_step: int = 4,
    every_frames: int = DEFAULT_EVERY_FRAMES,
) -> list[int]:
    """Action-step indices to snapshot for a tape of `n_actions`.

    The emulator only exists at step granularity (one policy action spans
    `frames_per_step` NES frames), so a request for a state "every 4
    frames" at frame_skip 4 resolves to every step, and "every 16 frames"
    to every 4th step. A stride finer than one step is rounded UP to one
    step rather than silently duplicating states.

    The final post-clear state is deliberately NOT emitted: a restart
    there has already won and teaches nothing.
    """
    if n_actions < 0:
        raise ValueError(f"n_actions must be >= 0, got {n_actions}")
    if frames_per_step < 1:
        raise ValueError(f"frames_per_step must be >= 1, got {frames_per_step}")
    if every_frames < 1:
        raise ValueError(f"every_frames must be >= 1, got {every_frames}")
    stride = max(1, every_frames // frames_per_step)
    return list(range(0, n_actions, stride))


def stride_steps(frames_per_step: int, every_frames: int) -> int:
    """Tape steps between consecutive minted states (>= 1)."""
    if frames_per_step < 1 or every_frames < 1:
        raise ValueError("frames_per_step and every_frames must be >= 1")
    return max(1, every_frames // frames_per_step)


def state_filename(step: int) -> str:
    """Stable, sortable basename for the state minted at `step`."""
    return f"{STATE_PREFIX}{int(step):06d}{STATE_SUFFIX}"


def gx_report(
    entries: Sequence[StateEntry],
    tolerance: int = DEFAULT_GX_TOLERANCE,
    reset_max: int = DEFAULT_GX_RESET_MAX,
) -> dict:
    """Monotonicity report over a minted index's progress coordinate.

    A forward solution's global x rises, but two kinds of drop are normal
    and neither says anything about tape quality:

    * The odometer RESTARTS. Entering a pipe, a vine or a castle re-bases
      x at the new region's origin. Sometimes the area byte moves with it
      (1-2 step 115: area 1 -> 2, gx 160 -> 0) and sometimes it does not
      (1-2 step 971: area 2 throughout, gx 2656 -> 0). Either way the
      coordinate wrapped, so comparisons restart: a drop BEYOND
      `tolerance` that LANDS at or below `reset_max` opens a new segment
      instead of counting. Both halves matter — without the size test,
      ordinary jitter near a level's origin reads as a re-base.
    * Sub-tile jitter — deceleration, landing recoil, a bumped wall —
      dips x by a few pixels. Measured on the banked tapes: 47 dips on
      1-1 (max 4 px), 91 on 1-2. `tolerance` (one tile by default)
      separates that from a real regression, i.e. a tape doubling back.

    `monotone` applies both rules and is the mint gate. `strict_monotone`
    applies neither beyond the segmenting, so a caller can still see the
    raw picture. `max_drop` is the largest WITHIN-segment dip in pixels.
    """
    if tolerance < 0:
        raise ValueError(f"tolerance must be >= 0, got {tolerance}")
    if reset_max < 0:
        raise ValueError(f"reset_max must be >= 0, got {reset_max}")
    decreases = 0
    over_tol = 0
    max_drop = 0
    segment_starts: list[int] = [entries[0].step] if entries else []
    areas: list[int] = []
    for e in entries:
        if not areas or areas[-1] != e.area:
            areas.append(e.area)
    for prev, cur in zip(entries, entries[1:]):
        drop = prev.gx - cur.gx
        if prev.area != cur.area or (drop > tolerance and cur.gx <= reset_max):
            segment_starts.append(cur.step)
            continue
        if drop > 0:
            decreases += 1
            max_drop = max(max_drop, drop)
            if drop > tolerance:
                over_tol += 1
    return {
        "n": len(entries),
        "tolerance": int(tolerance),
        "reset_max": int(reset_max),
        "decreases": decreases,
        "decreases_over_tolerance": over_tol,
        "max_drop": max_drop,
        "monotone": over_tol == 0,
        "strict_monotone": decreases == 0,
        "areas": areas,
        "segments": len(segment_starts),
        "segment_starts": segment_starts,
        "gx_first": entries[0].gx if entries else 0,
        "gx_last": entries[-1].gx if entries else 0,
    }


# ---- index IO -------------------------------------------------------


def write_index(states_dir, entries: Sequence[StateEntry], meta: dict) -> Path:
    """Write `index.json` for a minted states dir. Returns its path."""
    out = Path(states_dir) / INDEX_NAME
    out.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(meta)
    rec["entries"] = [e.as_dict() for e in entries]
    out.write_text(json.dumps(rec, indent=2) + "\n")
    return out


def load_index(states_dir) -> tuple[list[StateEntry], dict]:
    """Read a minted states dir. Returns (entries, meta-without-entries).

    Entries come back sorted by tape step, which is the order the backward
    cursor indexes them in. Raises on an empty or missing index rather
    than degrading to a silent no-curriculum run.
    """
    path = Path(states_dir) / INDEX_NAME
    rec = json.loads(path.read_text())
    raw = rec.get("entries") or []
    entries = sorted(
        (StateEntry(step=int(e["step"]), frame=int(e["frame"]),
                    gx=int(e.get("gx", 0)), area=int(e.get("area", 0)),
                    file=str(e["file"]))
         for e in raw),
        key=lambda e: e.step,
    )
    if not entries:
        raise ValueError(f"{path}: index has no entries")
    meta = {k: v for k, v in rec.items() if k != "entries"}
    meta["dir"] = str(Path(states_dir))
    return entries, meta


def load_blobs(states_dir, entries: Iterable[StateEntry]) -> list[bytes]:
    """Read every minted savestate into memory, in `entries` order.

    A tape's worth of SMB states is ~20 KB each — a 1200-step level is
    ~25 MB, cheaper to hold than to re-read on every one of the thousands
    of episode restarts an iter performs.
    """
    root = Path(states_dir)
    return [(root / e.file).read_bytes() for e in entries]


# ---- the backward cursor --------------------------------------------


class TauScheduler:
    """Backward restart cursor over a minted tape.

    `tau` indexes the tape's minted entries; episodes restart from the
    trailing window ENDING at tau (see `go_explore.start_window`), so tau
    is "how far into the solution the curriculum currently starts". It
    begins at the last entry (`tau_init=-1`, right before the clear) and
    walks toward 0 (the level entrance).

    Advance rule: the trailing window of attempts AT THE CURRENT TAU must
    hold at least `min_attempts` samples and a success rate of at least
    `advance_threshold` before tau moves back by `advance_entries`. Both
    conditions are hard — the project's history with small-sample gates
    is that they certify mirages.

    Attempts that started from the true entrance are NOT tau attempts and
    must be recorded through `record_entrance` instead: mixing them in
    would drag the rung's rate down with a different distribution's
    outcomes and stall the curriculum. Their rate is tracked separately
    because it is the honest in-training signal worth logging.

    TRUNCATIONS (`count_truncations`, opt-in, default off = the historical
    behavior). An attempt that neither cleared nor died — cut off by an
    episode step cap or by the rollout boundary — is censored data, and by
    default it is dropped rather than scored. THE RECEIPT (B5 run 2,
    2026-08-09): on 1-2 the cursor sat at rung 893 for 156 iters with a
    trailing window of 0/0 while 15,914 attempts were truncated and
    dropped. Every attempt was censored, so the advance gate's attempt
    floor could never be met and the ladder stalled on an EMPTY window —
    the length-biased-truncation defect the adversarial review flagged as
    a MAJOR at implementation time. With `count_truncations` on, a
    truncated attempt scores as a FAILURE (the Salimans & Chen timeout
    convention): the window fills, the rate is honest about "did not
    clear", and a rung that cannot be learned stalls VISIBLY at 0/N
    instead of invisibly at 0/0.
    """

    __slots__ = ("n_entries", "advance_entries", "advance_threshold",
                 "min_attempts", "trailing", "count_truncations",
                 "_tau", "_window", "_advances", "_ent_att", "_ent_succ")

    def __init__(
        self,
        n_entries: int,
        *,
        tau_init: int = -1,
        advance_entries: int = DEFAULT_ADVANCE_ACTIONS,
        advance_threshold: float = DEFAULT_ADVANCE_THRESHOLD,
        min_attempts: int = DEFAULT_MIN_ATTEMPTS,
        trailing: Optional[int] = None,
        count_truncations: bool = False,
    ) -> None:
        if n_entries < 1:
            raise ValueError(f"n_entries must be >= 1, got {n_entries}")
        if advance_entries < 1:
            raise ValueError(
                f"advance_entries must be >= 1, got {advance_entries}")
        # 2026-12-17 audit: 0.0 used to be admitted and made the advance
        # gate vacuous -- `rate < 0` is false even at rate 0.0, so the
        # cursor marched back unconditionally. Aligned with the trainer's
        # own stage validation (trainer.py `_parse_curriculum_stages`:
        # "must be a number in (0, 1]"), which already rejects 0 the
        # same way. Shipped configs use 0.2-1.0, so nothing in the
        # shipped set changes behavior.
        if not 0.0 < advance_threshold <= 1.0:
            raise ValueError(
                f"advance_threshold must be a number in (0, 1], got "
                f"{advance_threshold!r} -- 0 makes the advance gate "
                f"vacuous (every rung auto-clears)")
        if min_attempts < 1:
            raise ValueError(f"min_attempts must be >= 1, got {min_attempts}")
        tau = tau_init + n_entries if tau_init < 0 else tau_init
        if not 0 <= tau < n_entries:
            raise IndexError(
                f"tau_init {tau_init} out of range for {n_entries} entries")
        self.n_entries = int(n_entries)
        self.advance_entries = int(advance_entries)
        self.advance_threshold = float(advance_threshold)
        self.min_attempts = int(min_attempts)
        self.trailing = int(trailing) if trailing else int(min_attempts)
        self.count_truncations = bool(count_truncations)
        self._tau = int(tau)
        self._window: deque = deque(maxlen=self.trailing)
        self._advances = 0
        self._ent_att = 0
        self._ent_succ = 0

    # -- state --------------------------------------------------------

    @property
    def tau(self) -> int:
        return self._tau

    @property
    def at_entrance(self) -> bool:
        """True once the cursor has walked all the way back."""
        return self._tau == 0

    @property
    def attempts(self) -> int:
        return len(self._window)

    @property
    def successes(self) -> int:
        return sum(self._window)

    @property
    def rate(self) -> float:
        return (self.successes / len(self._window)) if self._window else 0.0

    # -- bookkeeping --------------------------------------------------

    def record(self, success: bool, tau: Optional[int] = None) -> bool:
        """Score one episode that started inside the tau window.

        `tau` is the cursor the episode STARTED under. An episode that
        outlived an advance carries a stale tau and is dropped (returns
        False) — it measured a rung the curriculum has already left.
        """
        if tau is not None and int(tau) != self._tau:
            return False
        self._window.append(bool(success))
        return True

    def record_entrance(self, success: bool) -> None:
        """Score one episode that started from the true level entrance."""
        self._ent_att += 1
        self._ent_succ += int(bool(success))

    def record_truncation(self, tau: Optional[int] = None) -> bool:
        """Score one TRUNCATED tau-window episode — it hit a step cap or
        the rollout boundary without clearing and without dying.

        Returns True if the attempt landed in the trailing window (as a
        failure), False if it was dropped as censored data — which is the
        default, and which is what starved B5 run 2's advance window (see
        the class docstring). The caller counts the drops: "how much of
        this rung's evidence is being censored" is telemetry a stalled
        cursor is diagnosed from.
        """
        if not self.count_truncations:
            return False
        return self.record(False, tau=tau)

    def record_entrance_truncation(self) -> bool:
        """Same, for an episode drawn from the true entrance.

        The entrance rate is the honest in-training signal, so a truncated
        entrance attempt is a non-clear exactly like a truncated rung
        attempt: counted as a failure, or dropped, by the same knob.
        """
        if not self.count_truncations:
            return False
        self.record_entrance(False)
        return True

    def maybe_advance(self) -> bool:
        """Walk tau back if this rung is earned. Returns True if it moved."""
        if self._tau == 0:
            return False
        if len(self._window) < self.min_attempts:
            return False
        if self.rate < self.advance_threshold:
            return False
        self._tau = max(0, self._tau - self.advance_entries)
        self._window.clear()
        self._advances += 1
        return True

    # -- persistence ---------------------------------------------------

    def state_dict(self) -> dict:
        """Everything a resume needs to land back on the same rung.

        A curriculum whose cursor is not checkpointed is a curriculum that
        restarts at the ladder top on every relaunch: B4 v3 resumed from
        iter 80 with tau back at 757/757, so the at-entrance winner gate
        (the mode's deliverable selector) never fired again for the rest
        of the run. Everything the advance rule and the entrance telemetry
        read lives here — the cursor, the trailing window's CONTENTS (not
        just its rate; a half-full window must resume half-full or the
        attempt floor is silently re-armed), the advance count and the
        entrance counters.

        Pure JSON/pickle-safe types only, and every container is a fresh
        copy: the caller may keep, mutate or torch.save the result without
        reaching back into the live cursor.

        Config (`advance_entries`, `advance_threshold`, `min_attempts`,
        `trailing`) is deliberately NOT stored — it comes from the config
        file, so a resume picks up retuned gates instead of freezing the
        ones the run started with. `n_entries` IS stored, as the identity
        of the tape tau indexes: see `load_state_dict`.
        """
        return {
            "version": STATE_VERSION,
            "tau": int(self._tau),
            "n_entries": int(self.n_entries),
            "window": [bool(x) for x in self._window],
            "advances": int(self._advances),
            "entrance_attempts": int(self._ent_att),
            "entrance_successes": int(self._ent_succ),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore a cursor saved by `state_dict`. Raises on nonsense.

        Validation is strict and the caller is expected to catch: a
        checkpoint whose tape had a different number of entries makes tau
        meaningless (entry 400 of a 757-rung tape is not entry 400 of a
        re-minted 900-rung one), and silently honoring it would restart
        the curriculum at an arbitrary point in the level. Failing loudly
        lets the trainer log it and fall back to the configured `tau_init`
        — the same place a run with no checkpoint starts.

        The window is re-bound to THIS scheduler's `trailing` length, so a
        retuned `min_attempts` takes effect on resume (an over-long saved
        window keeps its most recent attempts, as the live deque would).
        """
        try:
            tau = int(state["tau"])
        except (KeyError, TypeError) as e:
            raise KeyError(f"backward curriculum state has no usable 'tau': {e}")
        n_entries = int(state.get("n_entries", self.n_entries))
        if n_entries != self.n_entries:
            raise ValueError(
                f"state was saved against a {n_entries}-entry tape but this "
                f"scheduler has {self.n_entries}: tau is not comparable — "
                "the tape was re-minted"
            )
        if not 0 <= tau < self.n_entries:
            raise ValueError(
                f"tau {tau} out of range for {self.n_entries} entries")
        window = [bool(x) for x in (state.get("window") or ())]
        advances = int(state.get("advances", 0))
        ent_att = int(state.get("entrance_attempts", 0))
        ent_succ = int(state.get("entrance_successes", 0))
        if advances < 0 or ent_att < 0 or ent_succ < 0:
            raise ValueError(
                f"negative counters in state: advances={advances}, "
                f"entrance={ent_succ}/{ent_att}")
        if ent_succ > ent_att:
            raise ValueError(
                f"entrance successes {ent_succ} exceed attempts {ent_att}")
        # Commit only after every field validated, so a rejected state
        # leaves the cursor exactly as it was.
        self._tau = tau
        self._window = deque(window, maxlen=self.trailing)
        self._advances = advances
        self._ent_att = ent_att
        self._ent_succ = ent_succ

    def snapshot(self) -> dict:
        """Loggable state. Pure — safe to call every iter."""
        return {
            "tau": self._tau,
            "n_entries": self.n_entries,
            "attempts": self.attempts,
            "successes": self.successes,
            "rate": self.rate,
            "advances": self._advances,
            "at_entrance": self.at_entrance,
            "entrance_attempts": self._ent_att,
            "entrance_successes": self._ent_succ,
            "entrance_rate": (self._ent_succ / self._ent_att
                              if self._ent_att else 0.0),
        }


# ---- the per-rung episode budget ------------------------------------


@dataclass(frozen=True)
class RungBudget:
    """How many steps an episode restarted from rung `r` may take.

        max_steps(r) = min(global_max, base + per_entry * (n_entries - r))

    THE RECEIPT (B5 run 2, 2026-08-09). The vanilla_ppo loop has no
    per-episode step cap: an attempt runs until it dies, clears, or the
    iter boundary truncates it. On 1-2 the cursor stalled 156 iters at
    rung 893 because attempts from that rung did NEITHER — they wandered
    to the rollout cap and were censored, 15,914 of them. A flat cap is
    the wrong shape for a reverse curriculum, because the distance left
    to the flag is exactly what tau measures: a near-flag rung needs ~200
    steps and a rung at the entrance needs the whole level. So the budget
    is affine in the tape distance still ahead, `n_entries - r`, which is
    the number of tape entries between the restart and the clear.

    `per_entry` is the slack multiple on that distance (the solver tape
    walks it in one step per entry; a learning policy needs several), and
    `base` is the fixed allowance every attempt gets on top — enough for
    a near-flag rung's last jump. The global cap is the trainer's rollout
    length: no episode can outlive the iter boundary anyway, so a budget
    above it is not a budget.

    Opt-in via ``reinforce.backward_curriculum.rung_step_budget:
    {base, per_entry}``; absent, no instance is built and no episode is
    ever cut short — the historical behavior.
    """

    base: int
    per_entry: float
    n_entries: int
    max_steps: int

    def __post_init__(self) -> None:
        if self.base < 1:
            raise ValueError(
                f"rung_step_budget.base must be >= 1, got {self.base}")
        if self.per_entry < 0.0:
            raise ValueError(
                f"rung_step_budget.per_entry must be >= 0, got "
                f"{self.per_entry}")
        if self.n_entries < 1:
            raise ValueError(
                f"rung_step_budget needs a tape: n_entries={self.n_entries}")
        if self.max_steps < 1:
            raise ValueError(
                f"rung_step_budget.max_steps must be >= 1, got "
                f"{self.max_steps}")

    def steps_for(self, rung: int) -> int:
        """Step cap for an episode restarted at tape entry `rung`.

        The true entrance is rung 0 (the deepest restart there is), so it
        draws the largest budget — which the global cap then usually
        swallows, leaving entrance episodes exactly as long as they were
        before this existed. Fractional steps are truncated, never
        rounded up: a budget is a ceiling.
        """
        r = min(max(int(rung), 0), self.n_entries)
        raw = self.base + self.per_entry * (self.n_entries - r)
        return max(1, min(int(self.max_steps), int(raw)))

    @staticmethod
    def parse_config(cfg) -> Optional[dict]:
        """Validate a `rung_step_budget` block. Returns its fields or None.

        None means "not configured" and the caller must then leave every
        episode uncapped — the byte-identical default path. `enabled:
        false` is honored so a profile can keep the block documented while
        turning it off. A block that IS present but malformed raises: this
        project's dead-knob bug class is a knob that parses and does
        nothing, and a pre-registered run must not discover it hours in.
        """
        if not isinstance(cfg, dict) or not cfg:
            return None
        if not bool(cfg.get("enabled", True)):
            return None
        missing = [k for k in ("base", "per_entry") if k not in cfg]
        if missing:
            raise ValueError(
                f"rung_step_budget is configured but missing {missing}; it "
                f"needs both `base` and `per_entry`")
        unknown = sorted(set(cfg) - {"base", "per_entry", "enabled"})
        if unknown:
            raise ValueError(
                f"rung_step_budget has unregistered keys {unknown}; it takes "
                f"`base`, `per_entry` and `enabled` only")
        base = int(cfg["base"])
        per_entry = float(cfg["per_entry"])
        if base < 1:
            raise ValueError(f"rung_step_budget.base must be >= 1, got {base}")
        if per_entry < 0.0:
            raise ValueError(
                f"rung_step_budget.per_entry must be >= 0, got {per_entry}")
        return {"base": base, "per_entry": per_entry}

    @classmethod
    def from_config(
        cls, cfg, *, n_entries: int, max_steps: int,
    ) -> Optional["RungBudget"]:
        """Build from a `rung_step_budget` sub-block, or None when absent.

        `n_entries` is the minted tape's length and `max_steps` the global
        cap (the trainer's rollout length) — neither is known until the
        tape has loaded, which is why `parse_config` exists to validate
        the block's shape earlier than that.
        """
        parsed = cls.parse_config(cfg)
        if parsed is None:
            return None
        return cls(
            base=parsed["base"], per_entry=parsed["per_entry"],
            n_entries=int(n_entries), max_steps=int(max_steps),
        )


# ---- the restart draw -----------------------------------------------


def draw_restart(
    n_window: int,
    entrance_weight: float,
    rand: float,
) -> int:
    """Pick a restart from {window entries} u {true entrance}.

    Returns an index into the window, or `ENTRANCE` (-1). The draw is
    uniform over the window entries, with the entrance carrying
    `entrance_weight` entries' worth of mass — length-balanced, so the
    entrance keeps a fixed per-episode share (1/(W+1) at weight 1.0)
    instead of a share that swings with the window size. That trickle is
    what makes the honest start distribution measurable during training,
    and at tau 0 the window IS the entrance region, so the terminal
    curriculum needs no special case.

    `rand` is a caller-supplied uniform in [0, 1) — the trainer draws it
    from the same `np.random` stream everything else uses, and keeping it
    an argument makes the split testable without seeding anything.
    """
    if n_window < 0:
        raise ValueError(f"n_window must be >= 0, got {n_window}")
    if entrance_weight < 0.0:
        raise ValueError(
            f"entrance_weight must be >= 0, got {entrance_weight}")
    total = n_window + entrance_weight
    if total <= 0.0:
        return ENTRANCE
    u = float(rand) * total
    if u >= n_window:
        return ENTRANCE
    return min(int(u), n_window - 1)
