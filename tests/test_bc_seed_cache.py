"""Tests for BC demo-path resolution and seed cache-key hashing.

The colon-separator multi-demo escape hatch is the trickiest piece
— `Path(spec).exists()` on a long colon-joined string used to
raise ENAMETOOLONG on macOS and kill BC seeding before the trainer
even reached the first generation. Lock that path down.

Cache-key invalidation: any change to (demo contents, ROM CONTENTS
(2026-12-17 F3 -- no longer the path string), game name, action_space,
frame_skip, encoder_kind, start_state_path, demo provenance verdicts
(2026-12-17 F2)) must produce a different file so a stale seed never
warm-starts the wrong distribution.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from src.training.bc_seed_cache import bc_seed_cache_path, resolve_bc_demo_paths
from src.training.tape_provenance import write_provenance


def _touch(path: Path, contents: bytes = b"x") -> Path:
    path.write_bytes(contents)
    return path


def test_resolve_empty_returns_empty_list() -> None:
    assert resolve_bc_demo_paths(None) == []
    assert resolve_bc_demo_paths("") == []


def test_resolve_single_path(tmp_path: Path) -> None:
    demo = _touch(tmp_path / "a.state.bin")
    assert resolve_bc_demo_paths(str(demo)) == [demo]


def test_resolve_directory_globs_state_bins(tmp_path: Path) -> None:
    _touch(tmp_path / "a.state.bin")
    _touch(tmp_path / "b.state.bin")
    _touch(tmp_path / "noise.txt")  # should be ignored
    out = resolve_bc_demo_paths(str(tmp_path))
    assert [p.name for p in out] == ["a.state.bin", "b.state.bin"]


def test_resolve_colon_separator_list(tmp_path: Path) -> None:
    a = _touch(tmp_path / "a.state.bin")
    b = _touch(tmp_path / "b.state.bin")
    spec = f"{a}:{b}"
    assert resolve_bc_demo_paths(spec) == [a, b]


def test_resolve_colon_separator_skips_missing(tmp_path: Path, caplog) -> None:
    """Existence filter must drop entries that don't exist on disk -- and
    the shrink must be VISIBLE (F10, 2026-12-17): the skip stays
    intended behavior, but it used to drop the path with no log line at
    all, so a typo'd demo path just quietly shrank the BC dataset."""
    a = _touch(tmp_path / "a.state.bin")
    bogus = tmp_path / "missing.state.bin"
    with caplog.at_level(logging.WARNING, logger="src.training.bc_seed_cache"):
        assert resolve_bc_demo_paths(f"{a}:{bogus}") == [a]
    assert any(
        "missing.state.bin" in r.message and r.levelno == logging.WARNING
        for r in caplog.records
    ), "a skipped demo path must produce a WARNING naming the path"


def test_resolve_list_input_coerces_to_paths(tmp_path: Path) -> None:
    a = _touch(tmp_path / "a.state.bin")
    b = _touch(tmp_path / "b.state.bin")
    out = resolve_bc_demo_paths([str(a), str(b)])
    assert out == [a, b]


def test_resolve_long_colon_spec_does_not_raise_enametoolong(tmp_path: Path) -> None:
    """ENAMETOOLONG guard: a 30+ demo colon-joined spec must not crash
    on macOS even though Path(spec).exists() on the full string would
    raise OSError(63). This was the bug ENAMETOOLONG fix shipped for."""
    demos = [_touch(tmp_path / f"d{i:03d}.state.bin") for i in range(40)]
    spec = ":".join(str(p) for p in demos)
    assert len(spec) > 1000  # confirm we're past the guard threshold
    out = resolve_bc_demo_paths(spec)
    assert out == demos


def test_cache_path_is_none_when_no_demos(tmp_path: Path) -> None:
    assert bc_seed_cache_path(
        demos=[],
        rom_path="/dev/null",
        game_name="x",
        action_space=[[]],
        frame_skip=4,
        encoder_kind="nature_dqn",
        checkpoint_dir=tmp_path,
    ) is None


def test_cache_path_changes_when_demo_contents_change(tmp_path: Path) -> None:
    """Same path, different bytes → different cache file. Without this,
    re-recording a demo would silently load a stale seed."""
    demo = tmp_path / "a.state.bin"
    demo.write_bytes(b"version_one")
    p1 = bc_seed_cache_path(
        demos=[demo], rom_path="/r", game_name="g", action_space=[[]],
        frame_skip=4, encoder_kind="nature_dqn", checkpoint_dir=tmp_path,
    )
    demo.write_bytes(b"version_two")
    p2 = bc_seed_cache_path(
        demos=[demo], rom_path="/r", game_name="g", action_space=[[]],
        frame_skip=4, encoder_kind="nature_dqn", checkpoint_dir=tmp_path,
    )
    assert p1 != p2


@pytest.mark.parametrize("changed_kwarg,first,second", [
    ("rom_path",      "/rom-a", "/rom-b"),
    ("game_name",     "smb",    "zelda"),
    ("frame_skip",    4,        16),
    ("encoder_kind",  "nature_dqn", "tile_mlp"),
])
def test_cache_path_changes_with_each_load_bearing_input(
    tmp_path: Path, changed_kwarg: str, first, second,
) -> None:
    demo = _touch(tmp_path / "a.state.bin", b"fixed")
    base = dict(
        demos=[demo],
        rom_path="/rom",
        game_name="g",
        action_space=[[]],
        frame_skip=4,
        encoder_kind="nature_dqn",
        checkpoint_dir=tmp_path,
    )
    p1 = bc_seed_cache_path(**{**base, changed_kwarg: first})
    p2 = bc_seed_cache_path(**{**base, changed_kwarg: second})
    assert p1 != p2, f"{changed_kwarg} changed but cache key didn't"


def test_cache_path_prunes_stale_seeds(tmp_path: Path) -> None:
    """A bc_seed_*.pt file from a previous config combination must be
    deleted when the current call produces a different digest."""
    stale = tmp_path / "bc_seed_deadbeef0123.pt"
    stale.write_bytes(b"stale")
    demo = _touch(tmp_path / "a.state.bin")
    current = bc_seed_cache_path(
        demos=[demo], rom_path="/r", game_name="g", action_space=[[]],
        frame_skip=4, encoder_kind="nature_dqn", checkpoint_dir=tmp_path,
    )
    assert current is not None and current.name.startswith("bc_seed_")
    assert not stale.exists(), "stale BC seed not pruned"
    # The current path itself wasn't created — it's just the key.
    assert not current.exists()


def test_cache_path_does_not_delete_current(tmp_path: Path) -> None:
    """An existing file at the current cache path must NOT be unlinked
    by the prune step — that file IS the valid cache for this config."""
    demo = _touch(tmp_path / "a.state.bin", b"fixed")
    cur = bc_seed_cache_path(
        demos=[demo], rom_path="/r", game_name="g", action_space=[[]],
        frame_skip=4, encoder_kind="nature_dqn", checkpoint_dir=tmp_path,
    )
    assert cur is not None
    cur.write_bytes(b"valid_seed")
    cur2 = bc_seed_cache_path(
        demos=[demo], rom_path="/r", game_name="g", action_space=[[]],
        frame_skip=4, encoder_kind="nature_dqn", checkpoint_dir=tmp_path,
    )
    assert cur2 == cur
    assert cur.exists()
    assert cur.read_bytes() == b"valid_seed"


# ---------------------------------------------------------------------------
# F2/F3 (2026-12-17): cache-must-be-no-weaker-than-the-gate. The key now
# carries the ROM's CONTENT digest, the run's start_state_path, and each
# demo's provenance sidecar verdict -- a hit is only possible for a config
# whose direct build_dataset path would have passed check_tape_provenance.
# ---------------------------------------------------------------------------

def test_cache_path_changes_with_start_state(tmp_path: Path) -> None:
    """F2: a seed trained on warm-started tape under start state S must
    not be reused for a run configured cold (or under a different S) --
    the direct path refuses that replay, so the cache must miss too."""
    demo = _touch(tmp_path / "a.state.bin", b"fixed")
    base = dict(
        rom_path="/r", game_name="g", action_space=[[]], frame_skip=4,
        encoder_kind="nature_dqn", checkpoint_dir=tmp_path,
    )
    p_cold = bc_seed_cache_path(demos=[demo], **base)
    p_warm = bc_seed_cache_path(
        demos=[demo], **base, start_state_path="/states/1-4.state"
    )
    p_warm2 = bc_seed_cache_path(
        demos=[demo], **base, start_state_path="/states/1-2.state"
    )
    assert p_cold != p_warm
    assert p_warm != p_warm2


def test_cache_path_hashes_rom_contents_not_path(tmp_path: Path) -> None:
    """F3: the module docstring's contract says the ROM is a cache-key
    input; hashing the PATH STRING made a re-dumped ROM at the same path
    a cache HIT and an identical ROM at a new path a spurious MISS. The
    key now uses tape_provenance.rom_digest (sha256 of the contents)."""
    demo = _touch(tmp_path / "a.state.bin", b"fixed")
    rom_a = tmp_path / "rom_a.nes"
    rom_b = tmp_path / "rom_b.nes"
    rom_a.write_bytes(b"IDENTICAL_ROM_BYTES")
    rom_b.write_bytes(b"IDENTICAL_ROM_BYTES")
    kw = dict(
        demos=[demo], game_name="g", action_space=[[]], frame_skip=4,
        encoder_kind="nature_dqn", checkpoint_dir=tmp_path,
    )
    p1 = bc_seed_cache_path(rom_path=rom_a, **kw)
    p2 = bc_seed_cache_path(rom_path=rom_b, **kw)
    assert p1 == p2, "identical ROM contents at different paths must share a key"
    rom_a.write_bytes(b"RE-DUMPED_ROM_BYTES")
    p3 = bc_seed_cache_path(rom_path=rom_a, **kw)
    assert p3 != p1, "a changed ROM at the same path must invalidate the key"


def test_cache_path_changes_with_provenance_verdict(tmp_path: Path) -> None:
    """F2: each demo's sidecar verdict (backend / warm_start / rom hash --
    exactly the fields check_tape_provenance acts on) folds into the key,
    so a sidecar edited after the seed was cached cannot keep old hits
    alive."""
    demo = tmp_path / "a.state.bin"
    demo.write_bytes(b"tape")
    base = dict(
        rom_path="/r", game_name="g", action_space=[[]], frame_skip=4,
        encoder_kind="nature_dqn", checkpoint_dir=tmp_path,
    )
    p_legacy = bc_seed_cache_path(demos=[demo], **base)
    write_provenance(
        demo, kind="bc_tape", backend="nes_core", rom_path="/r",
        warm_start=None, frame_count=10,
    )
    p_cold_sidecar = bc_seed_cache_path(demos=[demo], **base)
    assert p_legacy != p_cold_sidecar, (
        "adding a sidecar must change the key (legacy -> annotated)"
    )
    write_provenance(
        demo, kind="bc_tape", backend="nes-py", rom_path="/r",
        warm_start=None, frame_count=10,
    )
    p_other_backend = bc_seed_cache_path(demos=[demo], **base)
    assert p_other_backend != p_cold_sidecar, (
        "a backend verdict change must change the key"
    )
