"""Compressed, tiered save-state storage for `GoExploreArchive`.

The problem: `Cell.state` is a raw 21,164-byte emulator blob and the
archive keeps one per cell, resident, forever. At the cell counts a
dungeon-scale search reaches (10^5 to 10^6) that is 2 GB to 21 GB of
live process memory whose only job is to be restored occasionally.

The shape of the fix is the standard three-tier one, and it exists
because the two costs pull in opposite directions: compressing is
expensive per byte and restoring is cheap, while `record()` overwrites a
cell's state every time a better trajectory dominates it. Compressing
eagerly would pay the full compression bill on states that are thrown
away minutes later.

  TIER 0 (hot)   raw `bytes`, exactly as before, in a capacity-bounded
                 LRU. Domination churn lands here and costs nothing.
  TIER 1 (warm)  a compressed frame held in RAM. Reached only when a
                 cell falls out of the hot LRU, so a state is compressed
                 at most once per time it goes cold.
  TIER 2 (cold)  the same frame, appended to an mmap-backed file on an
                 external volume; RAM keeps a 3-int locator.

The frame codec is delta-against-a-reference-state plus DEFLATE. The
delta matters far more than the compressor: on 1,000 real 21,164-byte
SMB blobs, DEFLATE alone gets 3.35x, and XOR-against-a-reference before
DEFLATE gets 16.85x. Two save-states from the same search differ in a
few hundred bytes of RAM, PPU and APU registers and agree everywhere
else, so the XOR is mostly zeros and DEFLATE eats zeros for free.

zstd vs DEFLATE: `zstandard` is not a dependency of this repo and this
module refuses to add one. Measured on the same 1,000 blobs, zstd level
3 reaches 16.92x and `zlib` level 6 reaches 16.85x, so the substitution
costs 0.4% of ratio. It costs 7x on compression wall time (15.2 us/cell
vs 107.1 us/cell) and nothing measurable on the restore path (p50 9.6 us
vs 11.8 us). Compression is off the hot path by construction (tier 0
absorbs the churn), so the ratio is the number that mattered and it is
a wash.

READS DO NOT PROMOTE. A cold cell that is read stays cold. That keeps
this module's only mutation point `store()`, the same place the archive
already mutates, so a reader iterating the archive can never trip over
a tier that rearranged itself underneath it. The price is that a
repeatedly-chosen cold cell pays its decode every time; at ~12 us
against a 64-step burst that follows, it does not show up.
"""

from __future__ import annotations

import mmap
import os
import threading
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Optional

try:  # numpy is in requirements.txt; the fallback keeps this importable
    import numpy as _np
except ImportError:  # pragma: no cover - numpy is a hard repo dependency
    _np = None


# Frame header. One byte, so a frame is self-describing about whether it
# needs a reference blob to decode. Anything else is a corrupt frame and
# raises rather than returning wrong bytes.
FRAME_RAW = 0xA7
FRAME_DELTA = 0xA8

#: DEFLATE level. 6 is the ratio knee measured on real SMB blobs
#: (level 1: 14.82x at 46.6 us/cell, level 6: 16.85x at 107.1 us/cell,
#: level 9: 17.12x at 704.5 us/cell). Compression is off the hot path,
#: so buy the ratio and refuse the 6.5x wall-time cliff at level 9.
DEFAULT_LEVEL = 6

#: A frame larger than this against the current reference means the
#: search has moved somewhere the reference no longer predicts (a new
#: level, a new area). Rare path only: it triggers a search across the
#: whole reference pool, and possibly minting a new reference.
REF_REFRESH_BYTES = 4096

#: Hard cap on reference blobs held raw. 8 x 21,164 B = 169 KB.
DEFAULT_MAX_REFS = 8

#: mmap file growth quantum. The file is ftruncate'd in whole chunks and
#: remapped, so a spill of N bytes costs O(N / CHUNK) remaps, not O(N).
SPILL_CHUNK = 64 * 1024 * 1024

#: Environment fallback for the spill directory, so a caller with no CLI
#: flag can still point the tier at a volume. There is deliberately no
#: default path: an unset flag and an unset env var mean "no spill tier",
#: never "spill somewhere on the local disk".
SPILL_DIR_ENV = "GX_ARCHIVE_TIER_DIR"


class ArchiveTierUnavailable(RuntimeError):
    """The spill tier was asked to start against a path that is not
    backed by a mounted volume.

    Raised instead of falling back to the local disk. A tier that
    silently writes tens of GB to the boot volume because an external
    drive was not mounted is the failure this class exists to make
    loud.
    """


def _xor(a: bytes, b: bytes) -> bytes:
    """XOR two equal-length byte strings. Always returns a fresh,
    immutable `bytes`, never a view onto either input, and never a view
    onto an mmap. `GoExploreArchive.record()` rebinds `Cell.state` on
    domination and go_explore_solve.py's frozen-exemplar fix relies on
    the value it read staying valid afterwards, so handing out a view
    would reintroduce the 86.6%-exemplar-stability bug RG-1 closed."""
    if len(a) != len(b):
        raise ValueError(f"xor length mismatch: {len(a)} vs {len(b)}")
    if _np is not None:
        return (_np.frombuffer(a, _np.uint8)
                ^ _np.frombuffer(b, _np.uint8)).tobytes()
    n = len(a)
    return (int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).to_bytes(
        n, "big")


def compress(state: bytes, parent: Optional[bytes],
             level: int = DEFAULT_LEVEL) -> bytes:
    """Encode `state` as a self-describing frame, delta'd against
    `parent` when one is usable.

    `parent=None`, and a parent of a different length, which is the
    same situation dressed differently, falls back to a plain DEFLATE
    frame. That path is not a degenerate corner: the very first state a
    fresh archive stores has no parent, and every reference blob is
    stored against itself."""
    if parent is not None and len(parent) == len(state):
        return bytes([FRAME_DELTA]) + zlib.compress(_xor(state, parent),
                                                    level)
    return bytes([FRAME_RAW]) + zlib.compress(state, level)


def restore(frame: bytes, parent: Optional[bytes]) -> bytes:
    """Decode a frame produced by `compress`. Byte-for-byte inverse.

    A delta frame with no parent is a caller error, not a recoverable
    one: returning the raw XOR would be silently wrong bytes, which is
    strictly worse than a crash."""
    if not frame:
        raise ValueError("empty archive-tier frame")
    tag = frame[0]
    body = zlib.decompress(frame[1:])
    if tag == FRAME_RAW:
        return body
    if tag == FRAME_DELTA:
        if parent is None:
            raise ValueError(
                "archive-tier delta frame decoded without its reference "
                "state; the reference pool and the frame disagree")
        return _xor(body, parent)
    raise ValueError(f"unknown archive-tier frame tag 0x{tag:02x}")


class SpillStore:
    """Append-only, mmap-backed blob file for tier 2.

    Refuses to start unless the directory it is asked to write into has
    an existing parent directory, and (on macOS, where every external
    volume lives under /Volumes) unless the volume component is actually
    a mount point. `mkdir -p` of an arbitrary path is exactly the
    behavior that turns an unmounted drive into a silent local write, so
    this creates the leaf directory and nothing above it."""

    def __init__(self, root: str | Path, *, name: str = "states") -> None:
        root = Path(root)
        parent = root.parent
        if not parent.is_dir():
            raise ArchiveTierUnavailable(
                f"archive-tier spill directory {root} cannot be created: "
                f"its parent {parent} does not exist. Refusing to create "
                f"it; an absent external volume must not become a local "
                f"write.")
        parts = root.resolve().parts
        if len(parts) >= 3 and parts[1] == "Volumes":
            volume = Path(parts[0]) / parts[1] / parts[2]
            if not os.path.ismount(volume):
                raise ArchiveTierUnavailable(
                    f"archive-tier spill directory {root} is under "
                    f"{volume}, which is not a mounted volume. Refusing "
                    f"to write the spill tier to the boot disk.")
        root.mkdir(parents=False, exist_ok=True)
        self.root = root
        self.path = root / f"{name}.bin"
        self._lock = threading.Lock()
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
        self._cursor = os.fstat(self._fd).st_size
        self._capacity = 0
        self._mm: Optional[mmap.mmap] = None
        self._grow(max(self._cursor, SPILL_CHUNK))
        self.bytes_written = 0
        self.blobs = 0

    def _grow(self, want: int) -> None:
        cap = ((want + SPILL_CHUNK - 1) // SPILL_CHUNK) * SPILL_CHUNK
        if cap <= self._capacity and self._mm is not None:
            return
        if self._mm is not None:
            self._mm.flush()
            self._mm.close()
        os.ftruncate(self._fd, cap)
        self._mm = mmap.mmap(self._fd, cap, access=mmap.ACCESS_WRITE)
        self._capacity = cap

    def append(self, blob: bytes) -> tuple[int, int]:
        with self._lock:
            off = self._cursor
            end = off + len(blob)
            if end > self._capacity:
                self._grow(end)
            assert self._mm is not None
            self._mm[off:end] = blob
            self._cursor = end
            self.bytes_written += len(blob)
            self.blobs += 1
            return off, len(blob)

    def read(self, off: int, length: int) -> bytes:
        # `bytes(...)` on the mmap slice, not the slice itself: a
        # memoryview into the map would be invalidated by the next
        # `_grow()` remap, and would hand a caller a live window onto a
        # file this class rewrites.
        # Under the lock: `_grow()` closes the live map and remaps it,
        # so an unlocked reader that had already grabbed `self._mm`
        # could slice a closed map. The background archive flush reads
        # cell states on another thread while the search keeps
        # spilling, so this is reachable. The acquire costs ~0.1 us
        # against a ~12 us decode.
        with self._lock:
            mm = self._mm
            if mm is None:
                raise ArchiveTierUnavailable("spill store is closed")
            return bytes(mm[off:off + length])

    def close(self) -> None:
        with self._lock:
            if self._mm is not None:
                self._mm.flush()
                self._mm.close()
                self._mm = None
            if self._fd is not None:
                os.ftruncate(self._fd, self._cursor)
                os.close(self._fd)
                self._fd = None  # type: ignore[assignment]


class _Ref:
    """What a demoted cell holds instead of its 21 KB of raw bytes.

    Never pickled: `Cell.__getstate__` materializes through the tier
    first, so `archive.pkl` written with the tier on is byte-shaped
    exactly like one written with it off."""

    __slots__ = ("tier", "ref_id", "frame", "off", "length")

    def __init__(self, tier, ref_id, frame=None, off=-1, length=0):
        self.tier = tier
        self.ref_id = ref_id
        self.frame = frame
        self.off = off
        self.length = length


class ArchiveTier:
    """Hot/warm/cold storage for cell states.

    `store(cell, state)` and `load(ref)` are the whole surface. The
    archive calls the first; `Cell.state`'s getter calls the second."""

    def __init__(self, *, hot_cap: int = 4096, warm_cap: int = 0,
                 spill_dir: Optional[str | Path] = None,
                 level: int = DEFAULT_LEVEL,
                 max_refs: int = DEFAULT_MAX_REFS,
                 name: str = "states") -> None:
        if int(hot_cap) < 0 or int(warm_cap) < 0:
            raise ValueError("archive tier capacities must be non-negative")
        self.hot_cap = int(hot_cap)
        # warm_cap 0 means "unbounded warm, never spill". Any positive
        # cap with no spill_dir would silently drop states, so it is
        # only honored when there is somewhere to spill to.
        self.spill = SpillStore(spill_dir, name=name) if spill_dir else None
        self.warm_cap = int(warm_cap) if self.spill is not None else 0
        self.level = int(level)
        self.max_refs = int(max_refs)
        self._lock = threading.RLock()
        self._hot: "OrderedDict[object, object]" = OrderedDict()
        self._warm: "OrderedDict[object, object]" = OrderedDict()
        self._refs: list[bytes] = []
        # Counters, all monotone, all reported by `stats()`.
        self.n_store = 0
        self.n_compress = 0
        self.n_decode = 0
        self.n_spill = 0
        self.warm_bytes = 0

    # ---- reference pool ---------------------------------------------

    def _encode(self, state: bytes) -> tuple[int, bytes]:
        """Pick a reference and encode against it. Returns (ref_id,
        frame); ref_id -1 means the frame is parentless."""
        if not self._refs:
            self._refs.append(state)
            return 0, compress(state, self._refs[0], self.level)
        rid = len(self._refs) - 1
        frame = compress(state, self._refs[rid], self.level)
        if len(frame) <= REF_REFRESH_BYTES:
            return rid, frame
        # Rare path: this state is far from the newest reference. Try
        # the rest of the pool before minting a new one, because a
        # search that oscillates between two areas would otherwise burn
        # the whole pool in a few hundred steps.
        best_id, best = rid, frame
        for i in range(len(self._refs) - 1):
            cand = compress(state, self._refs[i], self.level)
            if len(cand) < len(best):
                best_id, best = i, cand
        if len(best) > REF_REFRESH_BYTES and len(self._refs) < self.max_refs:
            self._refs.append(state)
            nid = len(self._refs) - 1
            return nid, compress(state, self._refs[nid], self.level)
        return best_id, best

    # ---- tiering ----------------------------------------------------

    def store(self, cell, state: Optional[bytes]) -> None:
        """Put `state` on `cell`, hot. Demotes whatever falls out."""
        if state is None:
            with self._lock:
                self._hot.pop(cell.key, None)
                self._uncredit(cell)
                self._warm.pop(cell.key, None)
            cell.__dict__["_state"] = None
            return
        with self._lock:
            self.n_store += 1
            self._uncredit(cell)
            cell.__dict__["_state"] = state
            self._hot[cell.key] = cell
            self._hot.move_to_end(cell.key)
            self._warm.pop(cell.key, None)
            while len(self._hot) > self.hot_cap:
                _k, victim = self._hot.popitem(last=False)
                self._demote(victim)

    def _uncredit(self, cell) -> None:
        """Give back the warm bytes a cell is about to stop holding.
        Without this, re-storing a cell that had gone warm (a domination
        after it went cold, which a long run does thousands of times)
        leaked its frame length into `warm_bytes` forever and the
        reported figure drifted upward. Accounting only.

        Bytes already appended to the spill file are NOT reclaimed: the
        store is append-only, so a re-stored cold cell leaves dead space
        behind. That is a deliberate trade (no free list, no compaction,
        no fragmentation bookkeeping in the hot path) and is quantified
        in the report."""
        old = cell.__dict__.get("_state")
        if isinstance(old, _Ref) and old.frame is not None:
            self.warm_bytes -= len(old.frame)

    def _demote(self, cell) -> None:
        raw = cell.__dict__.get("_state")
        if not isinstance(raw, (bytes, bytearray)):
            return  # already cold, or None
        raw = bytes(raw)
        ref_id, frame = self._encode(raw)
        self.n_compress += 1
        cell.__dict__["_state"] = _Ref(self, ref_id, frame=frame)
        self._warm[cell.key] = cell
        self.warm_bytes += len(frame)
        while self.warm_cap and len(self._warm) > self.warm_cap:
            _k, victim = self._warm.popitem(last=False)
            self._spill(victim)

    def _spill(self, cell) -> None:
        ref = cell.__dict__.get("_state")
        if not isinstance(ref, _Ref) or ref.frame is None:
            return
        assert self.spill is not None
        off, length = self.spill.append(ref.frame)
        self.warm_bytes -= len(ref.frame)
        # Locator BEFORE the frame is dropped. The background archive
        # flush in go_explore_solve.py reads cell states on another
        # thread while the search keeps spilling; the reverse order
        # leaves a window in which a reader sees `frame is None` and an
        # off/length that is still (-1, 0).
        ref.off = off
        ref.length = length
        ref.frame = None
        self.n_spill += 1

    def load(self, ref: _Ref) -> bytes:
        """Materialize one demoted state. Always a fresh `bytes`."""
        frame = ref.frame
        if frame is None:
            if self.spill is None:
                raise ArchiveTierUnavailable(
                    "cell state was spilled but the spill store is gone")
            frame = self.spill.read(ref.off, ref.length)
        parent = self._refs[ref.ref_id] if ref.ref_id >= 0 else None
        self.n_decode += 1
        return restore(frame, parent)

    # ---- reporting --------------------------------------------------

    def stats(self) -> dict:
        with self._lock:
            return {
                "hot_cells": len(self._hot),
                "hot_cap": self.hot_cap,
                "warm_cells": len(self._warm),
                "warm_bytes": self.warm_bytes,
                "refs": len(self._refs),
                "ref_bytes": sum(len(r) for r in self._refs),
                "stores": self.n_store,
                "compressions": self.n_compress,
                "decodes": self.n_decode,
                "spills": self.n_spill,
                "spill_bytes": self.spill.bytes_written if self.spill else 0,
                "spill_path": str(self.spill.path) if self.spill else None,
            }

    def close(self) -> None:
        if self.spill is not None:
            self.spill.close()


def resolve_spill_dir(flag: Optional[str]) -> Optional[str]:
    """CLI flag, else `GX_ARCHIVE_TIER_DIR`, else None. There is no
    hardcoded default: no configuration means no spill tier."""
    if flag:
        return flag
    env = os.environ.get(SPILL_DIR_ENV, "").strip()
    return env or None
