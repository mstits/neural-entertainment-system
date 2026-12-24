"""Go-Explore cell archive — first-return-then-explore for NES games.

The exploration wall this addresses: the current stack reaches later
levels only via per-level hand-authored dense reward ladders compiled
into `nes_core::rewards` (~1 hr of human labor per level, ceiling at SMB
world 1). Go-Explore (Ecoffet et al. 2021, "First return, then explore",
Nature) replaces that manual labor with a general mechanism:

  1. Discretize state into *cells* (a coarse abstraction — e.g. level +
     bucketed position, or a downsampled RAM signature).
  2. Keep an *archive*: for each visited cell, remember the best-known
     way to get there (a saved emulator state + the score/steps it took).
  3. To explore: pick a promising cell, RETURN to it by restoring its
     saved state, THEN explore from there (random / policy actions).
  4. Any new cell discovered, or any better path to a known cell, updates
     the archive. Repeat.

This repo already owns the two hard prerequisites — deterministic
`pool.save_worker_state` / `load_worker_state` and a disk state cache —
so the missing piece is exactly this archive + return-selection policy.
It generalizes across game types (SMB, Contra, Zelda, Tetris, Bubble
Bobble): only the `cell_fn` — the map from a RAM snapshot to a cell key —
is game-specific, and it is injected, not hard-coded, so the archive
itself stays game-agnostic (same design stance as `curriculum.py`).

This module is the archive + selection core, deliberately decoupled from
the trainer so it is unit-testable in isolation. The trainer integration
(swap the SMB-hardcoded warm-start block in `_run_vanilla_ppo` for
archive-driven returns) is a separate, thin step.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Hashable, Optional, Sequence, Union

# A cell key is any hashable produced from a RAM snapshot. Games inject
# their own abstraction (see cell function helpers below).
CellKey = Hashable
CellFn = Callable[[bytes], CellKey]
# Maps a cell key to its horizontal-neighbor keys (see
# `horizontal_neighbors`). Injected like `cell_fn`, so games with an
# unusual key layout can supply their own adjacency.
NeighborFn = Callable[[CellKey], tuple]

# Coefficient of the neighbor-aware location bonus in `_selection_weight`
# (Ecoffet et al. 2021, Nature: W_location = (2 - h) / 10 where h is the
# number of horizontal neighbors already present in the archive). Set to
# 0.0 to disable the bonus and recover the pure count-based weight.
W_LOCATION_COEF = 0.1

# Contract: a first task-success is NOT terminal for exploration. The
# archive's domination rule in `record()` (higher score wins; at equal
# score, FEWER steps win) means post-clear exploration keeps ratcheting
# elites toward shorter trajectories — Go-Explore's "keep improving after
# the first solution" behavior (Ecoffet et al. 2021). Nothing in this
# module early-outs on success; harvest drivers should gate their loops
# on `keep_exploring()` rather than on "found a clear".
EXPLORE_AFTER_FIRST_CLEAR = True

# Backward-algorithm start window, in FRAMES (Salimans & Chen 2018,
# arXiv:1812.03381: start states sampled from the trailing 160 frames
# behind the anchor, not from one frozen state).
START_WINDOW_FRAMES = 160


@dataclass
class Cell:
    """One archive entry: the best-known way to reach a discretized state."""

    key: CellKey
    # Opaque emulator state blob (from pool.save_worker_state) that lands
    # the env in this cell. `None` is allowed for the synthetic start cell.
    state: Optional[bytes]
    # Domain score of the best trajectory that reached this cell. Higher
    # is better; ties broken by fewer steps.
    best_score: float
    # Steps taken to reach the cell on the best trajectory.
    best_steps: int
    # How many distinct times this cell has been reached (novelty signal).
    visits: int = 1
    # How many times this cell has been CHOSEN as a return target. The
    # selection weight decays with this so exploration spreads out.
    times_chosen: int = 0
    # Whether this cell has ever been chosen and explored from. Fresh
    # cells (frontier) are favored until explored at least once.
    explored: bool = False


# ---------------------------------------------------------------------
# `Cell.state` is a PROPERTY over an instance slot named `_state`, not a
# plain attribute. The slot holds either the raw `bytes` (exactly as
# before this existed, and always when the tier is off) or an
# `archive_tier._Ref` standing in for a compressed or spilled blob; the
# getter materializes either into fresh, immutable `bytes`.
#
# Three properties this arrangement has to keep, because code outside
# this module depends on all three:
#
#   * `bytes(cell.state)` stays a COPY (it is a no-op on an immutable
#     `bytes`, and the tier never hands out a memoryview into its mmap).
#     go_explore_solve.py's frozen-exemplar fix reads a cell's state and
#     keeps it across later dominations of that same cell; handing back
#     a view would reintroduce the 86.6% exemplar-stability bug RG-1
#     closed.
#   * `pool.load_worker_state(wid, ...)` keeps receiving raw `bytes`.
#   * `archive.pkl` keeps its exact on-disk shape. `__getstate__`
#     materializes through the tier and writes the blob back out under
#     the pre-existing key `state`, so an archive saved with the tier ON
#     loads with it OFF, and every external reader that unpickles the
#     file as a bare `{key: Cell}` dict keeps working unmodified.
#     `__setstate__` accepts either key, so an archive.pkl written
#     BEFORE this change loads after it. Materialization is per-cell and
#     transient (pickle frees each temporary as it streams), so a save
#     with the tier on does not need the whole archive resident.
#
# The dataclass field is declared above so the generated `__init__`
# signature is unchanged (`Cell(key=..., state=...)`), and the generated
# `self.state = state` runs through the setter installed here. The field
# has no default, so `@dataclass` sets no class attribute for the
# property to collide with.
# ---------------------------------------------------------------------

def _cell_get_state(self):
    v = self.__dict__.get("_state")
    if v.__class__.__name__ == "_Ref":
        return v.tier.load(v)
    return v


def _cell_set_state(self, value) -> None:
    self.__dict__["_state"] = value


def _cell_getstate(self) -> dict:
    d = dict(self.__dict__)
    d.pop("_state", None)
    d["state"] = _cell_get_state(self)
    return d


def _cell_setstate(self, st) -> None:
    d = dict(st)
    if "state" in d:
        d["_state"] = d.pop("state")
    self.__dict__.update(d)


Cell.state = property(_cell_get_state, _cell_set_state)  # type: ignore[assignment]
Cell.__getstate__ = _cell_getstate  # type: ignore[attr-defined]
Cell.__setstate__ = _cell_setstate  # type: ignore[attr-defined]


def cell_state(cell) -> Optional[bytes]:
    """THE accessor for a cell's state blob. Every reader outside this
    module goes through here rather than touching `.state` directly, so
    exactly one place knows a state might be compressed or spilled.
    Returns fresh, immutable `bytes`, or None.

    Reads `.state`, which is this module's property on a real `Cell` and
    a plain attribute on the duck-typed stand-ins the tests drive the
    solver's hot loops with. Both must work: the stand-ins are not
    `Cell`s and never will be.

    Costs a DEFLATE decode (~12 us measured) when the cell is cold, so
    never call it to answer "does this cell have a state?"; that is
    `cell_has_state`, which materializes nothing."""
    if cell is None:
        return None
    return cell.state


def cell_has_state(cell) -> bool:
    """`cell.state is not None`, without materializing it. The archive
    scans in go_explore_solve.py (`_refresh_sel_cache`, the gate-sweep
    root filter) run this over every cell in the archive; routing them
    through `cell_state` would decompress the entire cold tier on every
    worker reassignment.

    The `_state` slot is the fast path and exists only on a real `Cell`.
    Everything else falls back to plain `.state`: the solver's hot loops
    are unit-tested against `SimpleNamespace(key=..., state=...)`
    stand-ins, and a peek that only understood `Cell` would silently
    report every one of them state-less (which is exactly what it did,
    for 80 tests, before this fallback existed)."""
    if cell is None:
        return False
    d = getattr(cell, "__dict__", None)
    if d is not None and "_state" in d:
        return d["_state"] is not None
    return getattr(cell, "state", None) is not None


class GoExploreSchemaError(ValueError):
    """Raised by `GoExploreArchive.load()` on a detected cell-key schema
    mismatch between the archive on disk and this instance's cell_fn."""


class GoExploreArchive:
    """A cell archive with first-return-then-explore selection.

    Game-agnostic: the only game-specific input is `cell_fn`, the map from
    a 2 KB RAM snapshot to a cell key. Everything else — insertion,
    domination, return-target selection, persistence — is generic.
    """

    def __init__(
        self,
        cell_fn: CellFn,
        *,
        seed: int = 0,
        neighbor_fn: Optional[NeighborFn] = None,
        key_schema: Optional[dict] = None,
    ) -> None:
        self.cell_fn = cell_fn
        # Adjacency used by the W_location selection bonus. Defaults to
        # the `horizontal_neighbors` convention (last key component = x
        # bucket); pass an explicit callable for custom key layouts, or
        # zero W_LOCATION_COEF to disable the bonus entirely.
        self.neighbor_fn: NeighborFn = (
            neighbor_fn if neighbor_fn is not None else horizontal_neighbors
        )
        # What a cell KEY MEANS, as JSON-scalar config (cell type + its
        # bucket/address parameters) — e.g. {"type": "smb_gx_phase",
        # "gx_bucket": 16, "y_bucket": 32}. Two archives are only
        # comparable (safe to `load()` into one another) if this agrees:
        # `smb_gx_phase_cell(gx_bucket=16)` and `smb_gx_phase_cell(
        # gx_bucket=32)` produce identically-shaped, identically-typed
        # tuple keys whose last component means a physically different
        # x-range depending on the bucket that built it, so a shape/type
        # check alone cannot catch the mismatch — only comparing this
        # config can. Auto-derived from `cell_fn.key_schema` when the
        # factory functions below set it; explicit `key_schema` overrides.
        # Left `{}` for a custom/bound cell_fn that sets no such
        # attribute (e.g. scripts/go_explore_solve.py's `game.cell_fn`,
        # which owns its own separate, more detailed lineage-check
        # system) — `load()` skips the check whenever either side is
        # empty, so this is purely additive for callers that opt in.
        self.key_schema: dict = (
            dict(key_schema) if key_schema is not None
            else dict(getattr(cell_fn, "key_schema", None) or {})
        )
        self._cells: dict[CellKey, Cell] = {}
        # Solver-side merit cache for the "lock objective" lexicographic
        # tie-break (CONTRA_WALL_2026-08-27.md, Route B / O3). Deliberately
        # NOT a `Cell` field and NOT touched by `save()`/`load()` (which
        # only persist `self._cells`): a caller that never passes `merit`
        # to `record()` never reads or writes this dict, so every existing
        # game and every existing archive on disk is unaffected. Keyed by
        # cell key, holding the merit of that cell's CURRENT representative
        # (the state `record()` most recently accepted for it) — a resumed
        # archive therefore starts every key at merit 0 (`.get(key, 0.0)`),
        # never at a value banked under a different build's merit function.
        # 2026-12-17 (M2, determinism audit -- the cost of that tradeoff, on
        # the record): the non-persistence means a resumed run's incumbents
        # read merit 0.0 in the selector's `merit_map.get` until THIS run
        # re-earns a merit for the key, so between the resume and the first
        # re-banking a resumed run under-weights lock cells relative to the
        # never-interrupted run, whose merit_map carried the banked values
        # at that same point. K6's `_merit_resumed` flag below already stops
        # the WORSE failure (a phantom 0.0 losing a tie it should win); what
        # remains is this under-weighting -- accepted here because persisting
        # a merit banked under an unknown build's function would trade a
        # bounded, K6-guarded bias for an unguarded wrong-merit comparison.
        self._merit: dict[CellKey, float] = {}
        # 2026-12-17 (K6): True once load() has replaced the cells from
        # disk. A resumed incumbent's merit is UNKNOWN -- `_merit` is
        # deliberately not persisted (a value banked under a different
        # build's merit function must not be trusted) -- but comparing new
        # merits against the DEFAULT 0.0 as if it were the incumbent's
        # real merit let any positive merit displace the incumbent at an
        # equal score: the tie broke the WRONG way relative to a fresh
        # run, where the banked merit is known. With this flag, a
        # merit-bearing observation at a resumed key cannot use merit to
        # win a tie until THIS run has banked a merit for that key; the
        # un-armed (score, then steps) rule governs until then. Fresh
        # runs are unaffected (the flag is False, so `merit_known` below
        # is always True, textually the pre-K6 rule).
        self._merit_resumed = False
        self._rng = random.Random(seed)
        # Compressed/tiered state storage (src/training/archive_tier.py).
        # `None` (the default, and every caller that never calls
        # `attach_tier()`) is the pre-tier code path byte for byte:
        # `record()` assigns the raw blob straight onto the cell.
        self._tier = None
        # Monotone counters for reporting / convergence checks.
        self.total_records = 0
        self.total_new_cells = 0
        self.total_improvements = 0

    # ---- construction / mutation ------------------------------------

    def attach_tier(self, tier) -> None:
        """Route every state this archive stores from here on through
        `tier` (an `archive_tier.ArchiveTier`). Cells already in the
        archive keep their raw blobs until the next time they are
        dominated, deliberately: walking a resumed multi-GB archive to
        compress it up front would stall the search at startup for the
        one benefit of a memory number that the next few minutes of
        domination would have reached anyway."""
        self._tier = tier

    def tier_stats(self) -> dict:
        return self._tier.stats() if self._tier is not None else {}

    def _put_state(self, cell, state: Optional[bytes]) -> None:
        """The single write path for `Cell.state`. Tier off: a plain
        assignment, identical to the pre-tier code. Tier on: the tier
        owns the blob and decides which of the three tiers it lands in."""
        if self._tier is None:
            cell.state = state
        else:
            self._tier.store(cell, state)

    def __len__(self) -> int:
        return len(self._cells)

    @property
    def cells(self) -> dict[CellKey, Cell]:
        return self._cells

    def record(
        self,
        ram: bytes,
        state: Optional[bytes],
        score: float,
        steps: int,
        key: Optional[tuple] = None,
        merit: Optional[float] = None,
    ) -> bool:
        """Observe a reached state. Returns True if this created a new
        cell or improved (dominated) an existing one — i.e. the archive
        learned something. `state` is the blob that reproduces this exact
        position (from pool.save_worker_state).

        Domination is (higher score, then FEWER steps at equal score), so
        a task-success is never terminal for the archive: post-clear
        records keep replacing elites with shorter trajectories (see
        EXPLORE_AFTER_FIRST_CLEAR / `keep_exploring`).

        `merit` is the lock-objective hook (CONTRA_WALL_2026-08-27.md,
        Route B): `None` (every caller that never passes it, and every
        non-lock key of a caller that does) leaves this a STRICT no-op —
        the comparison below is textually the pre-`merit` rule. Supplied,
        it inserts ONE extra comparator strictly BETWEEN the existing two:
        `score > best` OR `(score == best AND merit > best_merit)` OR
        `(score == best AND merit == best_merit AND steps < best_steps)`
        — so a merit-armed caller can only break ties the un-armed rule
        already broke by step count; it can never reorder two states of
        different score. Deliberately NOT a `Cell` field: kept in
        `self._merit`, which `save()`/`load()` never touch, so it cannot
        leak into `archive.pkl` or into any score/steps a plain reader of
        this archive sees.

        On a RESUMED archive (after `load()`), an incumbent whose merit
        this run has not banked yet has UNKNOWN merit, and merit breaks
        no tie against it -- the un-armed (score, steps) rule governs
        until this run records a merit for that key (2026-12-17, K6:
        comparing against the default 0.0 let a lower merit displace a
        higher-merit incumbent after a resume, inverting the fresh-run
        rule)."""
        # Caller-supplied key override: lets a harvester augment the state
        # key with trajectory features (e.g. the maze loop-count) that a
        # ram-only cell_fn cannot see. Default preserves prior behavior.
        if key is None:
            key = self.cell_fn(ram)
        self.total_records += 1
        existing = self._cells.get(key)
        if existing is None:
            cell = self._cells[key] = Cell(
                key=key, state=None, best_score=score, best_steps=steps
            )
            self._put_state(cell, state)
            self.total_new_cells += 1
            if merit is not None:
                self._merit[key] = merit
            return True

        existing.visits += 1
        # Domination: a strictly higher score, or the same score reached
        # in fewer steps, replaces the stored trajectory. This is the
        # Go-Explore "keep the best cell representative" rule and is what
        # lets the archive ratchet toward better play without any
        # hand-authored reward shaping.
        if merit is None:
            dominates = score > existing.best_score + 1e-9 or (
                abs(score - existing.best_score) <= 1e-9
                and steps < existing.best_steps
            )
        else:
            best_merit = self._merit.get(key, 0.0)
            # 2026-12-17 (K6): on a resumed archive the incumbent's merit
            # is unknown until this run banks one -- see `_merit_resumed`
            # at __init__. Until then merit may not break the tie at all;
            # the steps rule (the un-armed comparator) governs, so the
            # tie cannot break the wrong way off a default 0.0.
            merit_known = (key in self._merit) or not self._merit_resumed
            dominates = (
                score > existing.best_score + 1e-9
                or (
                    abs(score - existing.best_score) <= 1e-9
                    and merit_known
                    and merit > best_merit + 1e-9
                )
                or (
                    abs(score - existing.best_score) <= 1e-9
                    and (not merit_known
                         or abs(merit - best_merit) <= 1e-9)
                    and steps < existing.best_steps
                )
            )
        if dominates:
            existing.best_score = score
            existing.best_steps = steps
            self._put_state(existing, state)
            if merit is not None:
                self._merit[key] = merit
            self.total_improvements += 1
            return True
        return False

    def merit_of(self, key: CellKey, default: float = 0.0) -> float:
        """The banked merit for `key` (0.0 for a key that has never been
        recorded with one). Read-only accessor onto `self._merit` for
        callers outside this module (a lock-objective caller must PEEK
        the current best merit before deciding whether a new observation
        dominates, i.e. before calling `record()` at all) — kept a method
        rather than exposing the dict directly so `_merit`'s "never
        persisted, never a Cell field" contract stays enforced in one
        place."""
        return self._merit.get(key, default)

    # ---- selection --------------------------------------------------

    def _selection_weight(self, cell: Cell) -> float:
        """Higher = more likely to be chosen as a return target.

        Go-Explore biases toward cells that are under-explored. We use the
        paper's count-based form: weight decays with how often the cell
        has been chosen, with a bonus for never-yet-explored (frontier)
        cells so newly discovered territory is expanded promptly.

        On top of the count term, the paper's neighbor-aware location
        bonus (Ecoffet et al. 2021): W_location = (2 - h) / 10, where h is
        the number of the cell's horizontal neighbors (same area, x bucket
        +/- 1) already present in the archive. Cells at the edge of
        explored space — missing one or both neighbors — get an additive
        boost, so the frontier is expanded preferentially. The coefficient
        is the module constant W_LOCATION_COEF (zero it to disable).
        """
        base = 1.0 / math.sqrt(cell.times_chosen + 1)
        frontier_bonus = 2.0 if not cell.explored else 1.0
        weight = base * frontier_bonus
        if W_LOCATION_COEF > 0.0:
            neighbors = self.neighbor_fn(cell.key)
            if neighbors:
                h = sum(1 for k in neighbors if k in self._cells)
                weight += W_LOCATION_COEF * (len(neighbors) - h)
        return weight

    def select_return_cell(self) -> Optional[Cell]:
        """Pick a cell to return to and explore from, weighted toward the
        frontier. Marks it chosen/explored. Returns None on an empty
        archive."""
        if not self._cells:
            return None
        cells = list(self._cells.values())
        weights = [self._selection_weight(c) for c in cells]
        chosen = self._rng.choices(cells, weights=weights, k=1)[0]
        chosen.times_chosen += 1
        chosen.explored = True
        return chosen

    def select_return_states(self, n: int) -> list[Optional[bytes]]:
        """Convenience for the whole-pool warm-start: pick `n` return
        targets (with replacement) and return their state blobs. The
        trainer restores each env from one of these instead of the single
        SMB-hardcoded stage anchor."""
        out: list[Optional[bytes]] = []
        for _ in range(n):
            cell = self.select_return_cell()
            out.append(cell.state if cell is not None else None)
        return out

    # ---- reporting --------------------------------------------------

    def frontier_size(self) -> int:
        """Cells discovered but never yet explored from."""
        return sum(1 for c in self._cells.values() if not c.explored)

    def best_score(self) -> float:
        return max((c.best_score for c in self._cells.values()), default=0.0)

    def stats(self) -> dict:
        return {
            "cells": len(self._cells),
            "frontier": self.frontier_size(),
            "best_score": self.best_score(),
            "records": self.total_records,
            "new_cells": self.total_new_cells,
            "improvements": self.total_improvements,
            # Cell-key schema this archive's cells were built under (see
            # `__init__`); `{}` when the cell_fn carried none. Read back
            # by `load()` on a LATER archive to refuse a resume whose
            # cell_fn means something different, without changing the
            # `.pkl`'s own on-disk shape — several other readers unpickle
            # it directly as a bare `{key: Cell}` dict and must keep
            # working unmodified.
            "key_schema": dict(self.key_schema),
        }

    # ---- persistence ------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Persist the archive (cells + state blobs) to disk. Pickle is
        used because cell keys can be arbitrary hashables and state blobs
        are raw bytes; a sidecar JSON holds human-readable stats.

        Multi-GB archives (a long search can reach 10+ GB) are written to a
        `.tmp` sibling, fsync'd, then atomically renamed onto `path` — a
        crash or ENOSPC mid-write leaves the PREVIOUS good archive intact
        instead of a truncated, unreadable one (the same pattern as
        src/training/checkpointing.py's save_checkpoint_atomic). A disk-
        space guard skips the write entirely (keeping the last good
        archive) rather than risk a partial write when free space looks
        too tight for this archive's size."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # The guard itself must never be the reason a save is lost: an
        # OSError from stat()/disk_usage() (a transient FS hiccup, a
        # racing rename) would otherwise crash the exact flush this
        # exists to protect. Fail OPEN (proceed with the write) rather
        # than skip it on a guard failure.
        try:
            prev_size = path.stat().st_size if path.exists() else 0
            free = shutil.disk_usage(path.parent).free
            # Archives grow monotonically but not by huge jumps between
            # flushes; the previous file's size is the best size estimate
            # for the next write. Require headroom for a full rewrite
            # plus slack.
            required = max(prev_size * 1.2, 500_000_000)
            if free < required:
                print(f"[go_explore_archive] SKIPPING save to {path}: only "
                      f"{free/1e9:.1f}GB free, need ~{required/1e9:.1f}GB — "
                      f"keeping the last good archive on disk.", flush=True)
                return
        except OSError as e:
            print(f"[go_explore_archive] disk-space guard failed ({e}); "
                  f"proceeding with the save anyway.", flush=True)

        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with open(tmp_path, "wb") as f:
            pickle.dump(self._cells, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass  # best-effort; the rename below still leaves a consistent file
        os.replace(tmp_path, path)

        stats_tmp = path.with_suffix(".stats.json.tmp")
        with open(stats_tmp, "w") as f:
            json.dump(self.stats(), f, indent=2)
        os.replace(stats_tmp, path.with_suffix(".stats.json"))

    def load(self, path: str | Path) -> None:
        """Load a previously-saved archive, refusing a cell-key schema
        mismatch instead of silently mixing incomparable cells.

        The mismatch this guards against does not change the pickled
        keys' shape or type: `smb_gx_phase_cell(gx_bucket=16)` at
        physical x=320 and `smb_gx_phase_cell(gx_bucket=32)` at physical
        x=640 both key to a 4-tuple ending in `20` (`gx // gx_bucket`),
        so nothing about the loaded `dict[CellKey, Cell]` itself reveals
        the collision — only comparing the CONFIG that built the keys
        can. That config travels out-of-band in the `.stats.json`
        sidecar's `key_schema` field (see `stats()`), checked here
        BEFORE the (possibly multi-GB) pickle is opened, exactly so a
        cheap JSON read stands between a mismatched resume and a
        collapsed archive.

        The check is opt-in and two-sided: either an empty schema on
        THIS instance (a custom/bound `cell_fn` with no `key_schema`
        attribute, e.g. `go_explore_solve.py`'s own game classes, which
        run a separate, more detailed lineage check already) or an empty
        schema on the SAVED sidecar (an archive from before this schema
        existed, or one written by a caller with no schema at all) skips
        the comparison — this cannot newly refuse a resume that carried
        no schema on either side; it only catches a stored, positive
        disagreement between two recorded schemas.
        """
        path = Path(path)
        sidecar = path.with_suffix(".stats.json")
        if self.key_schema:
            try:
                raw_stats = json.loads(sidecar.read_text())
            except (OSError, ValueError):
                raw_stats = None
            if isinstance(raw_stats, dict):
                saved_schema = raw_stats.get("key_schema")
                if (
                    isinstance(saved_schema, dict)
                    and saved_schema
                    and saved_schema != self.key_schema
                ):
                    raise GoExploreSchemaError(
                        "GoExploreArchive.load: cell-key schema mismatch — "
                        f"archive {path} was built with cell_fn config "
                        f"{saved_schema!r}, but this archive's cell_fn "
                        f"config is {self.key_schema!r}. Loading it would "
                        "silently merge cells keyed under different "
                        "bucket/address meanings (same tuple shape, "
                        "physically different locations). Refusing to "
                        "load; use a matching cell config or a separate "
                        "checkpoint_dir."
                    )
        with open(path, "rb") as f:
            self._cells = pickle.load(f)
        # 2026-12-17 (K6): every incumbent just loaded has UNKNOWN merit --
        # see `_merit_resumed` at __init__ for the tie-break rule this
        # arms. (Deliberately not persisted with the cells: a value
        # banked under a different build's merit function must not be
        # trusted; neutral-until-re-earned is the honest middle.)
        self._merit_resumed = True


# ---------------------------------------------------------------------
# Cell-function helpers. `cell_fn` maps a 2 KB RAM snapshot to a cell key;
# the coarser the abstraction, the fewer cells and the more aggressive the
# generalization. These cover the common cases; games can supply their own.
# ---------------------------------------------------------------------


def ram_bytes_cell(addresses: list[int], bucket: int = 1) -> CellFn:
    """Cell key = a tuple of selected RAM bytes, optionally bucketed.

    The game-specific but declarative option: name the RAM addresses that
    define "where am I" (e.g. SMB: level byte $0760, x-page $006D, x-lo
    $0086 bucketed) and the archive discretizes on exactly those. Coarser
    `bucket` collapses nearby positions into one cell.
    """

    def _fn(ram: bytes) -> CellKey:
        return tuple((ram[a] // bucket) for a in addresses)

    # Recorded by GoExploreArchive.__init__ / stats() / load() to detect
    # a resume across two configs that key differently (see
    # GoExploreSchemaError). `addresses` is copied to a plain list so the
    # schema stays a JSON-scalar dict, comparable across a save/load
    # round trip.
    _fn.key_schema = {
        "type": "ram_bytes",
        "addresses": [int(a) for a in addresses],
        "bucket": int(bucket),
    }
    return _fn


def ram_downsample_cell(stride: int = 64, bucket: int = 16) -> CellFn:
    """Fully game-agnostic cell key: coarsely downsampled RAM signature.

    Samples every `stride`-th byte and buckets its value. No per-game
    knowledge — the fallback for games without a known position layout.
    Trades precision (noisy bytes like timers/RNG inflate the cell count)
    for zero configuration; pair with a larger `bucket` to compensate.
    """

    def _fn(ram: bytes) -> CellKey:
        return tuple((ram[i] // bucket) for i in range(0, len(ram), stride))

    _fn.key_schema = {
        "type": "ram_downsample",
        "stride": int(stride),
        "bucket": int(bucket),
    }
    return _fn


def smb_gx_phase_cell(gx_bucket: int = 16, y_bucket: int = 32) -> CellFn:
    """SMB cell key: (area, enemy phase, y-band, gx bucket).

    Component order matches scripts/go_explore_2_1.py exactly so the
    harvester's archive and the trainer's speak one key language and a
    copied archive stays coherent under domination/dedup. The gx bucket
    is LAST so `horizontal_neighbors` sees the x component per its
    convention. The phase component is ((ram[0x0009] >> 2) & 7):
    bits 2-4 of the frame counter. At frame_skip 4 consecutive decisions
    land 4 frames apart, so bits 0-1 are constant within a lineage and a
    raw mod-8 key collapses to 2-4 residues; bits 2-4 are the granularity
    at which enemy spawn/walk cycles genuinely differ. Eight phase
    classes keeps arrival-context diversity in the archive — the same
    (area, y, gx) reached on a different enemy phase is a DIFFERENT
    cell, so the archive holds one return state per arrival context —
    without fragmenting the key space 64-way.
    """

    def _fn(ram: bytes) -> CellKey:
        gx = (ram[0x006D] << 8) | ram[0x0086]
        return (
            ram[0x0760],
            (ram[0x0009] >> 2) & 7,
            ram[0x00CE] // y_bucket,
            gx // gx_bucket,
        )

    # `gx_bucket`/`y_bucket` are baked into what the LAST tuple component
    # MEANS (`gx // gx_bucket`) but not into its type or shape — two
    # configs produce identical-looking keys over different physical
    # x-ranges. This is exactly the config `GoExploreArchive.load()`
    # compares to refuse that resume (see GoExploreSchemaError).
    _fn.key_schema = {
        "type": "smb_gx_phase",
        "gx_bucket": int(gx_bucket),
        "y_bucket": int(y_bucket),
    }
    return _fn


# ---------------------------------------------------------------------
# Pure helpers for the Nature-spec selection / robustification quartet.
# All are side-effect-free and unit-tested in tests/test_go_explore.py.
# ---------------------------------------------------------------------


def horizontal_neighbors(key: CellKey) -> tuple:
    """The two same-area cells one x-bucket left/right of `key`.

    Convention (matches `ram_bytes_cell` usage across the repo): the key
    is a tuple whose LAST component is the horizontal-position bucket and
    whose leading components identify the area (world/level/area bytes).
    The neighbors therefore share every leading component and differ by
    +/-1 in the last. Keys without that structure (non-tuple, empty, or a
    non-int last component) have no known adjacency and yield `()`, which
    disables the W_location bonus for them.
    """
    if (
        isinstance(key, tuple)
        and key
        and isinstance(key[-1], int)
        and not isinstance(key[-1], bool)
    ):
        return (key[:-1] + (key[-1] - 1,), key[:-1] + (key[-1] + 1,))
    return ()


def keep_exploring(
    clears_found: int,
    want_clears: int,
    *,
    explore_after_first_clear: bool = EXPLORE_AFTER_FIRST_CLEAR,
) -> bool:
    """Should a harvest driver keep sampling episodes?

    Go-Explore's exploration phase does not stop at the first solution
    (Ecoffet et al. 2021): further clears keep improving the archive
    because `record()`'s domination rule replaces elites with equal-
    progress, fewer-step trajectories — the demo-shortening that makes
    later backward robustification tractable. Drivers should therefore
    loop on this predicate instead of early-outing on the first clear:

        while keep_exploring(len(demos), want) and seen < cap: ...

    With `explore_after_first_clear=False` (legacy behavior), the first
    clear is treated as terminal.
    """
    if clears_found <= 0:
        return True
    if not explore_after_first_clear:
        return False
    return clears_found < want_clears


def start_window(
    archive_or_trajectory: Union["GoExploreArchive", dict, Sequence],
    anchor_index: int,
    window_frames: int = START_WINDOW_FRAMES,
    *,
    frames_per_step: int = 1,
) -> list:
    """Candidate start entries in the trailing window behind an anchor.

    Backward robustification a la Salimans & Chen (arXiv:1812.03381)
    starts each episode from a state sampled inside a 160-FRAME window
    ending at the anchor, not from one frozen state — the single-anchor
    weld arrives with one exact enemy/firebar phase and the clone
    overfits to it (the phase curse). Callers (robustify_level.py ladder
    rungs, trainer warm starts) should draw uniformly from the returned
    list each episode instead of always loading the anchor blob.

    Two input shapes:

    * A per-step TRAJECTORY (any sequence — state blobs, (frame, blob)
      pairs, demo steps). `anchor_index` indexes the sequence (negative
      OK, Python-style); entries within `window_frames // frames_per_step`
      steps before the anchor, anchor inclusive, are returned. Pass
      `frames_per_step` = the emulator frame_skip (4 in the robustifier)
      so the window is measured in real frames.
    * A `GoExploreArchive` or its `.cells` dict. Cells are ordered by
      `best_steps` (ascending, i.e. by depth along the elite path);
      `anchor_index` indexes that ordering and the returned cells are
      those whose `best_steps` lies within the window behind the
      anchor's, anchor inclusive.

    Pure: no mutation of the archive or trajectory; raises IndexError on
    an out-of-range anchor.
    """
    if window_frames < 0:
        raise ValueError(f"window_frames must be >= 0, got {window_frames}")
    if frames_per_step < 1:
        raise ValueError(f"frames_per_step must be >= 1, got {frames_per_step}")
    window_steps = window_frames // frames_per_step

    cells_map: Optional[dict] = None
    if isinstance(archive_or_trajectory, GoExploreArchive):
        cells_map = archive_or_trajectory.cells
    elif isinstance(archive_or_trajectory, dict):
        cells_map = archive_or_trajectory

    if cells_map is not None:
        ordered = sorted(cells_map.values(), key=lambda c: c.best_steps)
        anchor = ordered[anchor_index]  # IndexError propagates
        lo = anchor.best_steps - window_steps
        return [c for c in ordered if lo <= c.best_steps <= anchor.best_steps]

    seq = list(archive_or_trajectory)
    n = len(seq)
    idx = anchor_index + n if anchor_index < 0 else anchor_index
    if not 0 <= idx < n:
        raise IndexError(
            f"anchor_index {anchor_index} out of range for trajectory of "
            f"length {n}"
        )
    return seq[max(0, idx - window_steps): idx + 1]


def learnable(p_success: float, lo: float = 0.1, hi: float = 0.9) -> bool:
    """Is a start state inside the Florensa learnability band?

    Florensa et al. (arXiv:1707.05300, reverse curriculum generation)
    keep only "goals of intermediate difficulty": starts whose estimated
    success probability lies in [lo, hi]. Below `lo` the start is
    hopeless (no learning signal); above `hi` it is mastered (wasted
    samples). Bounds are inclusive.
    """
    if not 0.0 <= lo <= hi <= 1.0:
        raise ValueError(f"need 0 <= lo <= hi <= 1, got lo={lo} hi={hi}")
    return lo <= p_success <= hi


def filter_learnable(
    starts: Sequence,
    p_success: Sequence[float],
    lo: float = 0.1,
    hi: float = 0.9,
) -> list:
    """Band-filter a start-state collection by the Florensa criterion.

    `p_success[i]` is the success estimate for `starts[i]` (e.g. a
    rolling greedy clear rate). Returns the starts whose estimate lies in
    [lo, hi] — retiring both mastered and hopeless starts (see
    `learnable`). Pure; the inputs are not mutated.
    """
    ps = list(p_success)
    if len(ps) != len(starts):
        raise ValueError(
            f"starts ({len(starts)}) and p_success ({len(ps)}) lengths differ"
        )
    return [s for s, p in zip(starts, ps) if learnable(p, lo, hi)]
