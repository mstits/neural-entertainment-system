"""Tests for the compressed, tiered Cell.state store.

Everything here works on REAL emulator save-states, not zeros: 1,000
21,164-byte blobs sampled from runs/ge_2_1_solve/archive.pkl and carried
in tests/fixtures/gx_states_smb_2_1_1000.xz (LZMA of the concatenation,
279 KB, provenance in the .json sidecar). Zeros would round-trip through
a broken codec, and would compress to a ratio nothing in production
resembles.
"""

from __future__ import annotations

import json
import lzma
import os
import pickle
import sys
import tempfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.training.archive_tier import (  # noqa: E402
    ArchiveTier,
    ArchiveTierUnavailable,
    SpillStore,
    compress,
    restore,
)
from src.training.go_explore import (  # noqa: E402
    Cell,
    GoExploreArchive,
    cell_has_state,
    cell_state,
)

BLOB_BYTES = 21164
FIXTURE = REPO / "tests/fixtures/gx_states_smb_2_1_1000.xz"
MANIFEST = REPO / "tests/fixtures/gx_states_smb_2_1_1000.json"


@pytest.fixture(scope="module")
def real_blobs() -> list[bytes]:
    """1,000 real SMB 2-1 save-states."""
    raw = lzma.decompress(FIXTURE.read_bytes())
    man = json.loads(MANIFEST.read_text())
    n = man["n_blobs"]
    assert len(raw) == n * BLOB_BYTES, (len(raw), n * BLOB_BYTES)
    blobs = [raw[i * BLOB_BYTES:(i + 1) * BLOB_BYTES] for i in range(n)]
    # Not zeros. If this ever trips, every ratio below is a lie.
    assert all(any(b) for b in blobs)
    assert len({b for b in blobs}) > n * 0.9, "fixture is not diverse"
    return blobs


def _tiny_cell_fn(ram: bytes):
    return (ram[0], ram[1])


# ---------------------------------------------------------------------
# 1. Codec round trip
# ---------------------------------------------------------------------

def test_compress_restore_roundtrip_1000_real_blobs(real_blobs):
    """`restore(compress(state, parent)) == state`, byte for byte, over
    1,000 real 21,164-byte blobs, against a real parent."""
    parent = real_blobs[0]
    total = 0
    for i, state in enumerate(real_blobs):
        frame = compress(state, parent)
        got = restore(frame, parent)
        assert got == state, f"blob {i} did not survive the round trip"
        assert isinstance(got, bytes)
        total += len(frame)
    # Also the thing the tier exists for: the delta has to actually pay.
    ratio = (len(real_blobs) * BLOB_BYTES) / total
    assert ratio > 8.0, f"delta+DEFLATE ratio collapsed to {ratio:.2f}x"


def test_compress_restore_roundtrip_parent_missing(real_blobs):
    """The parent-missing path: the first state a fresh archive stores
    has no reference, and must still round-trip."""
    for state in real_blobs[:200]:
        assert restore(compress(state, None), None) == state
    # A parent of the wrong length is the same situation, and must fall
    # back rather than raise or truncate.
    for state in real_blobs[:50]:
        assert restore(compress(state, b"short"), b"short") == state


def test_restore_rejects_a_delta_frame_with_no_parent(real_blobs):
    frame = compress(real_blobs[1], real_blobs[0])
    with pytest.raises(ValueError, match="reference state"):
        restore(frame, None)


def test_restore_rejects_an_unknown_frame_tag(real_blobs):
    frame = bytearray(compress(real_blobs[1], real_blobs[0]))
    frame[0] = 0x00
    with pytest.raises(ValueError, match="unknown archive-tier frame tag"):
        restore(bytes(frame), real_blobs[0])


# ---------------------------------------------------------------------
# 2. Spill tier
# ---------------------------------------------------------------------

def test_spill_roundtrip_is_byte_equal(tmp_path, real_blobs):
    """A state that went hot -> warm -> spilled comes back byte-equal."""
    tier = ArchiveTier(hot_cap=4, warm_cap=4,
                       spill_dir=tmp_path / "spill")
    try:
        cells = []
        for i, blob in enumerate(real_blobs[:200]):
            c = Cell(key=(i,), state=None, best_score=0.0, best_steps=0)
            tier.store(c, blob)
            cells.append(c)
        st = tier.stats()
        assert st["spills"] > 100, st
        for i, c in enumerate(cells):
            assert cell_state(c) == real_blobs[i], f"cell {i} came back wrong"
            assert isinstance(cell_state(c), bytes)
    finally:
        tier.close()


def test_spill_refuses_a_nonexistent_mount(tmp_path):
    """The whole point of the named error: an unmounted external volume
    must not silently become a local write."""
    missing = Path("/Volumes/definitely-not-mounted-2026/agent-scratch/spill")
    assert not missing.parent.exists()
    with pytest.raises(ArchiveTierUnavailable, match="does not exist"):
        SpillStore(missing)
    assert not missing.exists()
    assert not missing.parent.exists(), "the tier created a local directory"
    with pytest.raises(ArchiveTierUnavailable):
        ArchiveTier(hot_cap=1, warm_cap=1, spill_dir=missing)


def test_spill_refuses_a_local_path_masquerading_as_a_volume(tmp_path, monkeypatch):
    """Exercise the mount check with an existing parent on the boot disk."""
    root = tmp_path / "spill"
    volume = Path("/Volumes/test-volume")
    resolve = Path.resolve
    monkeypatch.setattr(Path, "resolve", lambda p, *a, **kw:
                        volume / "spill" if p == root else resolve(p, *a, **kw))
    checked = []

    def not_mounted(path):
        checked.append(path)
        return False

    monkeypatch.setattr(os.path, "ismount", not_mounted)
    with pytest.raises(ArchiveTierUnavailable, match="not a mounted volume"):
        SpillStore(root)
    assert checked == [volume]
    assert not root.exists()


def test_spill_store_appends_and_reads_back(tmp_path):
    s = SpillStore(tmp_path / "s")
    payloads = [os.urandom(97), os.urandom(1), os.urandom(300000)]
    locs = [s.append(p) for p in payloads]
    for p, (off, ln) in zip(payloads, locs):
        assert s.read(off, ln) == p
        assert isinstance(s.read(off, ln), bytes)
    assert s.blobs == 3
    s.close()
    # Closing truncates to the cursor, so the file is exactly the bytes
    # written and not a 64 MB sparse chunk left behind.
    assert s.path.stat().st_size == sum(len(p) for p in payloads)


# ---------------------------------------------------------------------
# 3. Transparency and compatibility
# ---------------------------------------------------------------------

def test_cell_state_is_always_immutable_bytes_never_a_view(tmp_path,
                                                           real_blobs):
    """RG-1's exemplar-stability guard, restated for the tier.

    go_explore_solve.py reads a cell's state and keeps it across later
    dominations of that same cell. If a cold read handed back a view
    onto the mmap or onto the tier's own buffer, a later spill would
    change bytes someone else is still holding, the 86.6% stability
    bug."""
    tier = ArchiveTier(hot_cap=1, warm_cap=1, spill_dir=tmp_path / "spill")
    try:
        cells = []
        for i, blob in enumerate(real_blobs[:60]):
            c = Cell(key=(i,), state=None, best_score=0.0, best_steps=0)
            tier.store(c, blob)
            cells.append(c)
        held = cell_state(cells[0])
        assert type(held) is bytes
        # Keep spilling; the held copy must not move.
        for i, blob in enumerate(real_blobs[60:200], start=60):
            c = Cell(key=(i,), state=None, best_score=0.0, best_steps=0)
            tier.store(c, blob)
        assert held == real_blobs[0]
        assert bytes(held) == real_blobs[0]
    finally:
        tier.close()


def test_cell_has_state_never_materializes(tmp_path, real_blobs):
    """The two archive-wide scans use the cheap predicate. If they used
    cell_state they would decode the entire cold tier on every worker
    reassignment."""
    tier = ArchiveTier(hot_cap=2, warm_cap=2, spill_dir=tmp_path / "spill")
    try:
        cells = []
        for i, blob in enumerate(real_blobs[:100]):
            c = Cell(key=(i,), state=None, best_score=0.0, best_steps=0)
            tier.store(c, blob)
            cells.append(c)
        before = tier.stats()["decodes"]
        assert all(cell_has_state(c) for c in cells)
        assert tier.stats()["decodes"] == before
        empty = Cell(key=("x",), state=None, best_score=0.0, best_steps=0)
        assert not cell_has_state(empty)
        assert cell_state(empty) is None
        assert cell_state(None) is None
    finally:
        tier.close()


def test_load_worker_state_receives_raw_bytes(tmp_path, real_blobs):
    """What go_explore_solve.py:7023 hands the Rust pool. A memoryview
    or a bytearray would be a different call than the one the pool has
    always been given."""
    tier = ArchiveTier(hot_cap=3, warm_cap=3, spill_dir=tmp_path / "spill")
    try:
        cells = []
        for i, blob in enumerate(real_blobs[:40]):
            c = Cell(key=(i,), state=None, best_score=0.0, best_steps=0)
            tier.store(c, blob)
            cells.append(c)
        seen = []

        class FakePool:
            def load_worker_state(self, wid, blob):
                assert type(blob) is bytes, type(blob)
                assert len(blob) == BLOB_BYTES
                seen.append(blob)

        pool = FakePool()
        for wid, c in enumerate(cells):
            pool.load_worker_state(wid, cell_state(c))
        assert seen == real_blobs[:40]
    finally:
        tier.close()


def test_pre_change_archive_pkl_loads_after_the_change(real_blobs):
    """FIXTURE 1: a REAL archive.pkl written by the code at
    bc0211a (before Cell.state became a property), carried in
    tests/fixtures/gx_archive_pre_tier.pkl. Its pickle stream applies a
    raw __dict__ carrying the key `state`, which only loads today
    because Cell.__setstate__ renames it. Hand-building the old object
    in this process would NOT test that: the new __getstate__ would
    re-encode it on the way out and the test would pass against a
    broken loader."""
    path = REPO / "tests/fixtures/gx_archive_pre_tier.pkl"
    blob = path.read_bytes()
    assert b"state" in blob, "fixture is not in the pre-change shape"

    a = GoExploreArchive(_tiny_cell_fn, seed=0)
    a.load(path)
    assert len(a) == 5
    for i in range(4):
        c = a.cells[(i, i)]
        assert cell_has_state(c)
        got = cell_state(c)
        assert type(got) is bytes
        assert got == real_blobs[i], f"cell {(i, i)} did not survive"
        assert c.best_score == float(i)
        assert c.best_steps == i
    # The state-less cell in the fixture must stay state-less.
    assert not cell_has_state(a.cells[(9, 9)])
    assert cell_state(a.cells[(9, 9)]) is None
    # It re-saves and re-loads unchanged.
    with tempfile.TemporaryDirectory() as d:
        p2 = Path(d) / "again.pkl"
        a.save(p2)
        b = GoExploreArchive(_tiny_cell_fn, seed=0)
        b.load(p2)
        assert cell_state(b.cells[(2, 2)]) == real_blobs[2]


def test_archive_saved_with_tier_on_loads_with_tier_off(tmp_path, real_blobs):
    """FIXTURE 2: save with the tier ON, load into an archive with no
    tier at all, and get the same bytes. The pickle must carry raw
    blobs, not _Ref objects."""
    on = GoExploreArchive(_tiny_cell_fn, seed=0)
    tier = ArchiveTier(hot_cap=8, warm_cap=8, spill_dir=tmp_path / "spill")
    on.attach_tier(tier)
    keys = []
    for i, blob in enumerate(real_blobs[:120]):
        k = (i // 16, i % 16)
        keys.append(k)
        on.record(b"\x00\x00", blob, float(i), i, key=k)
    path = tmp_path / "archive.pkl"
    on.save(path)
    assert tier.stats()["spills"] > 0, "nothing reached the cold tier"

    off = GoExploreArchive(_tiny_cell_fn, seed=0)
    off.load(path)
    tier.close()
    assert off._tier is None
    assert len(off) == len(on)
    for i, k in enumerate(keys):
        got = off.cells[k].state
        assert type(got) is bytes
        assert got == real_blobs[i], f"key {k} changed across save/load"
    # And the on-disk objects are plain blobs: nothing tier-shaped got
    # pickled, so an external reader that unpickles the bare dict works.
    with open(path, "rb") as f:
        bare = pickle.load(f)
    assert all(type(c.__dict__["_state"]) is bytes for c in bare.values())


def test_the_on_disk_key_is_still_named_state(tmp_path, real_blobs):
    """A reader that PREDATES this change unpickles archive.pkl and gets
    a raw `__dict__` applied straight onto its own class: it never runs
    `Cell.__setstate__`, so the key on disk has to still be `state`.
    src/training/wall_taxonomy.py's `_StateDroppingUnpickler` is exactly
    such a reader, and so is anything outside this repo.

    Checked by unpickling with `Cell` swapped for a bare class that has
    no `__setstate__`, which is what "the old reader" means concretely.
    Renaming the on-disk key would not be caught by any round-trip test
    that goes back through today's `__setstate__`.
    """
    a = GoExploreArchive(_tiny_cell_fn, seed=0)
    tier = ArchiveTier(hot_cap=2, warm_cap=2, spill_dir=tmp_path / "spill")
    a.attach_tier(tier)
    for i, blob in enumerate(real_blobs[:40]):
        a.record(b"\x00\x00", blob, float(i), i, key=(i // 8, i % 8))
    path = tmp_path / "archive.pkl"
    a.save(path)
    tier.close()

    class OldReaderCell:
        pass

    class OldReader(pickle.Unpickler):
        def find_class(self, module, name):
            if name == "Cell":
                return OldReaderCell
            return super().find_class(module, name)

    with open(path, "rb") as f:
        cells = OldReader(f).load()
    assert len(cells) == 40
    for i, (_k, c) in enumerate(sorted(cells.items())):
        d = c.__dict__
        assert "state" in d, (
            f"the on-disk key is {sorted(d)}, not `state`; every reader "
            f"that predates Cell.__setstate__ sees a state-less cell")
        assert "_state" not in d
        assert type(d["state"]) is bytes
        assert len(d["state"]) == BLOB_BYTES
        assert set(d) == {"key", "state", "best_score", "best_steps",
                          "visits", "times_chosen", "explored"}


def test_tier_off_is_a_strict_no_op(real_blobs):
    """No attach_tier: record() assigns the blob straight onto the cell,
    the same object, exactly as before this module existed."""
    a = GoExploreArchive(_tiny_cell_fn, seed=0)
    assert a._tier is None
    blob = real_blobs[3]
    a.record(b"\x01\x02", blob, 1.0, 1)
    cell = a.cells[(1, 2)]
    assert cell.state is blob
    assert cell.__dict__["_state"] is blob
    # Domination still swaps the blob in place on the same cell.
    blob2 = real_blobs[4]
    assert a.record(b"\x01\x02", blob2, 2.0, 1)
    assert cell.state is blob2


def test_domination_through_the_tier_keeps_the_newest_state(tmp_path,
                                                            real_blobs):
    a = GoExploreArchive(_tiny_cell_fn, seed=0)
    tier = ArchiveTier(hot_cap=2, warm_cap=2, spill_dir=tmp_path / "spill")
    a.attach_tier(tier)
    try:
        a.record(b"\x05\x05", real_blobs[10], 1.0, 10)
        for i in range(20):
            a.record(bytes([6, i]), real_blobs[20 + i], 1.0, 5)
        # The first cell is cold by now. Dominate it and read it back.
        assert a.record(b"\x05\x05", real_blobs[11], 9.0, 3)
        assert cell_state(a.cells[(5, 5)]) == real_blobs[11]
        assert a.cells[(5, 5)].best_score == 9.0
    finally:
        tier.close()


def test_the_accessors_work_on_duck_typed_stand_ins():
    """The solver's hot loops are unit-tested against
    `SimpleNamespace(key=..., state=...)` stand-ins, not real `Cell`s.
    An accessor that only understood `Cell`'s `_state` slot reported
    every stand-in state-less and took 80 tests down with it
    (test_terminal_stasis, test_room_router, test_lock_objective_roster
    and others). Both shapes must work."""
    from types import SimpleNamespace
    stand_in = SimpleNamespace(key=(0,), state=b"s", best_score=1.0,
                               best_steps=1, visits=1, times_chosen=0,
                               explored=False)
    assert cell_has_state(stand_in)
    assert cell_state(stand_in) == b"s"
    empty = SimpleNamespace(key=(1,), state=None)
    assert not cell_has_state(empty)
    assert cell_state(empty) is None

    class Slotted:
        __slots__ = ("key", "state")

        def __init__(self):
            self.key, self.state = (2,), b"t"

    assert cell_has_state(Slotted())
    assert cell_state(Slotted()) == b"t"

    real = Cell(key=(3,), state=b"u", best_score=0.0, best_steps=0)
    assert cell_has_state(real)
    assert cell_state(real) == b"u"


# ---------------------------------------------------------------------
# 4. Throughput regression guard (a RATIO, never a number)
# ---------------------------------------------------------------------

#: The charter's bar. The flag defaults ON only if the measured
#: cells/s ratio clears this, and this same constant is what the guard
#: below asserts, so the code and the gate cannot drift apart.
TIER_THROUGHPUT_FLOOR = 0.90

# ---------------------------------------------------------------------
# The guard's four inputs, every one of them MEASURED, not chosen. All
# come from the two `--minutes 5` runs in
# reports/macos-emulation-and-training/2026-09-03-resolve/archive-tier.md
# (same profile, root state, seed 20260903 and 8 workers) and from those
# runs' own archive stats. Re-measure and these change together.
# ---------------------------------------------------------------------

#: Seconds of real search work per archive cell. This is what the tier's
#: overhead has to be compared against: 100 us/cell is catastrophic
#: against a 100 us budget and invisible against an 8.6 ms one. The
#: SMALLEST of the four measured runs, because a guard should assume the
#: least forgiving budget it has evidence for (a_off, 35,009 cells in
#: 301 s).
SEARCH_SECONDS_PER_CELL = 0.0086

#: Times `record()` is called with a state worth storing, per cell:
#: (new_cells + improvements) / cells. Largest of the four runs (b_on).
STORES_PER_CELL = 1.733

#: Times a cell's state is read back and handed to the pool, per cell:
#: (steps / burst) / cells, one restore per burst assignment. Largest of
#: the four runs (b_on).
READS_PER_CELL = 0.283


#: A restore-heavy operating point that a legitimate config reaches:
#: reads per cell scale as 1/burst, so `--burst 8` instead of the
#: default 64 puts roughly this many restores on every cell. The guard
#: checks BOTH this and the measured point, because at the measured
#: 0.283 reads/cell the restore path is too small a term to guard: a
#: full millisecond added to every restore would still only cost 2.6%,
#: and a regression there has to be caught somewhere.
READS_PER_CELL_STRESS = 10.0


def _archive_seconds_per_cell(archive: GoExploreArchive, blobs,
                              n_cells: int,
                              reads_per_cell: float = -1.0) -> float:
    """Wall seconds of ARCHIVE work per cell on a fixed synthetic
    workload shaped like the real search's own call mix: STORES_PER_CELL
    state-bearing record()s and READS_PER_CELL cell_state() reads per
    cell, both accumulated fractionally so the mix is the measured one
    and not a rounded caricature of it.

    Deliberately measures the archive alone. The emulation a real run
    spends its time in is not simulated here, it is accounted for by
    SEARCH_SECONDS_PER_CELL, because a busy-loop surrogate would turn
    this test into a measurement of how loaded the laptop was."""
    if reads_per_cell < 0:
        reads_per_cell = READS_PER_CELL
    keys = []
    store_acc = read_acc = 0.0
    t0 = time.perf_counter()
    for i in range(n_cells):
        k = (i // 251, i % 251)
        keys.append(k)
        store_acc += STORES_PER_CELL
        n_store = int(store_acc)
        store_acc -= n_store
        for s in range(max(1, n_store)):
            archive.record(b"\x00\x00", blobs[(i + s) % len(blobs)],
                           float(i * 10 + s), i, key=k)
        read_acc += reads_per_cell
        n_read = int(read_acc)
        read_acc -= n_read
        for r in range(n_read):
            # Spread the reads UNIFORMLY back across everything recorded
            # so far, so most of them land on cells that have gone cold.
            # A near-sequential pattern would read only the hot LRU and
            # the guard would never touch the code it exists to guard
            # (`(i * 7 + r * 31) % (i + 1)` collapses to about i - 6,
            # which is always hot; that mistake made decodes 0).
            idx = (i * 2654435761 + r * 40503) % len(keys)
            c = archive.cells[keys[idx]]
            assert len(cell_state(c)) == BLOB_BYTES
    return (time.perf_counter() - t0) / n_cells


@pytest.mark.timeout(120)
@pytest.mark.parametrize("reads_per_cell,label", [
    (READS_PER_CELL, "measured mix (--burst 64)"),
    (READS_PER_CELL_STRESS, "restore-heavy mix (--burst 8)"),
])
def test_cells_per_second_ratio_clears_the_floor(tmp_path, real_blobs,
                                                 reads_per_cell, label):
    """The regression guard. Asserts a RATIO, never an absolute cells/s
    number, because an absolute number is a measurement of whatever else
    the machine was doing that minute.

    The ratio is the predicted cells/s ratio of a real run:

        ratio = budget / (budget + archive_overhead_per_cell)

    with `budget` the measured search seconds per cell and
    `archive_overhead_per_cell` the difference between this workload run
    tier-on and tier-off, back to back, on this machine, in this second.
    Both halves move together under load, so the subtraction survives a
    contended box in a way two absolute timings would not.

    Run at two operating points. At the measured one the restore path is
    a small term; the restore-heavy point is what makes a regression
    there visible, and it is not a hypothetical mix (`--burst 8` reaches
    it).

    Revert-verify: `time.sleep(0.001)` at the top of ArchiveTier.load
    fails the restore-heavy case by name; `time.sleep(0.005)` in
    ArchiveTier._demote fails both.
    """
    n = 1500

    off = GoExploreArchive(_tiny_cell_fn, seed=0)
    spc_off = _archive_seconds_per_cell(off, real_blobs, n, reads_per_cell)

    on = GoExploreArchive(_tiny_cell_fn, seed=0)
    tier = ArchiveTier(hot_cap=256, warm_cap=256,
                       spill_dir=tmp_path / "spill")
    on.attach_tier(tier)
    try:
        spc_on = _archive_seconds_per_cell(on, real_blobs, n, reads_per_cell)
        st = tier.stats()
    finally:
        tier.close()

    # The workload has to actually exercise all three tiers, or the
    # guard is measuring a code path the real run never takes.
    assert st["spills"] > 0, "the workload never reached the cold tier"
    assert st["compressions"] > 0, st
    assert st["decodes"] > 100, st

    overhead = spc_on - spc_off
    ratio = SEARCH_SECONDS_PER_CELL / (SEARCH_SECONDS_PER_CELL
                                       + max(0.0, overhead))
    assert ratio >= TIER_THROUGHPUT_FLOOR, (
        f"[{label}] archive tier predicted cells/s ratio {ratio:.4f} is "
        f"below the {TIER_THROUGHPUT_FLOOR} floor: archive costs "
        f"{spc_on * 1e6:.1f} us/cell on, {spc_off * 1e6:.1f} us/cell off, "
        f"overhead {overhead * 1e6:.1f} us/cell against a measured search "
        f"budget of {SEARCH_SECONDS_PER_CELL * 1e6:.0f} us/cell. tier={st}")


def test_argparse_default_matches_the_measured_verdict():
    """The flag's default in the code is the MEASURED verdict, not a
    hope. Four interleaved 5-minute runs (off/on/on/off, same profile,
    root state, seed 20260903 and 8 workers) gave

        off  116.309 and  99.671 cells/s   mean 107.990
        on   113.372 and  99.641 cells/s   mean 106.507
        ratio = 0.9863, above the 0.90 floor -> default ON

    so `--archive-tier` defaults to "on". If the measurement is redone
    and the verdict flips, this test is what makes someone change both
    the default and the report together."""
    src = (REPO / "scripts/go_explore_solve.py").read_text()
    measured_ratio = 106.507 / 107.990
    expected = "on" if measured_ratio >= TIER_THROUGHPUT_FLOOR else "off"
    marker = ('"--archive-tier", choices=["on", "off"], default="%s"'
              % expected)
    assert marker in src, (
        f"measured cells/s ratio {measured_ratio:.4f} vs floor "
        f"{TIER_THROUGHPUT_FLOOR} says the --archive-tier default must be "
        f"{expected!r}, and scripts/go_explore_solve.py does not say that. "
        f"Re-measure before changing either.")


def test_the_spill_tier_is_never_on_by_default():
    """Defaulting the FLAG on must not default a DISK PATH on. With no
    --archive-tier-dir and no GX_ARCHIVE_TIER_DIR there is no cold tier
    at all, and in particular nothing gets written to the boot disk."""
    from src.training.archive_tier import resolve_spill_dir
    src = (REPO / "scripts/go_explore_solve.py").read_text()
    assert '"--archive-tier-dir", type=str, default=None' in src
    old = os.environ.pop("GX_ARCHIVE_TIER_DIR", None)
    try:
        assert resolve_spill_dir(None) is None
        assert resolve_spill_dir("") is None
        os.environ["GX_ARCHIVE_TIER_DIR"] = "   "
        assert resolve_spill_dir(None) is None
        os.environ["GX_ARCHIVE_TIER_DIR"] = "/some/where"
        assert resolve_spill_dir(None) == "/some/where"
        assert resolve_spill_dir("/flag/wins") == "/flag/wins"
    finally:
        os.environ.pop("GX_ARCHIVE_TIER_DIR", None)
        if old is not None:
            os.environ["GX_ARCHIVE_TIER_DIR"] = old
    tier = ArchiveTier(hot_cap=4, warm_cap=4, spill_dir=None)
    try:
        assert tier.spill is None
        assert tier.warm_cap == 0, (
            "warm_cap must be ignored with nowhere to spill, or states "
            "would be dropped")
        assert tier.stats()["spill_path"] is None
    finally:
        tier.close()


# ---------------------------------------------------------------------
# 5. Bytes-per-cell accounting, so the report's numbers have a test
# ---------------------------------------------------------------------

def test_bytes_per_cell_drops_by_an_order_of_magnitude(tmp_path, real_blobs):
    tier = ArchiveTier(hot_cap=0, warm_cap=0, spill_dir=None)
    cells = []
    for i, blob in enumerate(real_blobs):
        c = Cell(key=(i,), state=None, best_score=0.0, best_steps=0)
        tier.store(c, blob)
        cells.append(c)
    st = tier.stats()
    warm_per_cell = st["warm_bytes"] / st["warm_cells"]
    assert st["warm_cells"] == len(real_blobs), st
    assert warm_per_cell < BLOB_BYTES / 8, warm_per_cell
    assert st["refs"] <= 8
    # And it is still lossless at that size.
    for i in (0, 1, 500, 999):
        assert cell_state(cells[i]) == real_blobs[i]


@pytest.mark.parametrize("caps", [{"hot_cap": -1}, {"warm_cap": -1}])
def test_negative_capacity_is_rejected_before_creating_spill_files(tmp_path, caps):
    with pytest.raises(ValueError, match="non-negative"):
        ArchiveTier(spill_dir=tmp_path / "spill", **caps)
    assert not (tmp_path / "spill").exists()


def test_latch_probe_restores_a_spilled_entry_once(tmp_path, real_blobs):
    from types import SimpleNamespace
    import numpy as np
    from scripts.go_explore_solve import Solver

    tier = ArchiveTier(hot_cap=0, warm_cap=1, spill_dir=tmp_path / "spill")
    try:
        archive = GoExploreArchive(lambda ram: (0,))
        archive.attach_tier(tier)
        for i in range(2):
            archive.record(b"", real_blobs[i], 1.0, 1, key=(i,))
        assert tier.stats()["spills"] == 1
        calls = []
        control = np.zeros(2048, dtype=bool)
        solver = SimpleNamespace(archive=archive, _lock_probe_cache={},
                                 _run_lock_probe=lambda blob: calls.append(blob) or control)
        for _ in range(2):
            assert Solver._lock_probe_control(solver, (0,)) is control
        assert calls == [real_blobs[0]]
    finally:
        tier.close()
