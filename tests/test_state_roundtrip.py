"""Regression guard: NCST state blob save/load must round-trip.

History (2026-04-21): `src/gui/play_window.py::_save_state` was
pre-pending `b"NCST\\x01"` to a blob that `env.save_state()` already
prefixed → every saved file was double-prefixed → training Start
failed with `"start-state snapshot unreadable: io error"`.

This test verifies:

1. `env.save_state()` returns a blob with exactly one NCST prefix.
2. Round-trip: save → load on fresh env → RAM matches byte-exact.
3. Save → (append extra NCST prefix manually) → load still succeeds,
   thanks to the belt-and-suspenders multi-prefix-strip in
   `python.rs::load_state`.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import nes_core


_NCST_MAGIC = b"NCST\x01"


def _make_synthetic_nrom() -> bytes:
    """Same minimal NROM as test_button_bit_alignment uses."""
    hdr = b"NES\x1a" + bytes([1, 1, 0, 0]) + b"\x00" * 8
    prg = bytearray(b"\xEA" * 0x4000)
    prg[0x0000:0x0003] = b"\x4C\x00\xC0"
    prg[0x3FFC] = 0x00
    prg[0x3FFD] = 0xC0
    return bytes(hdr) + bytes(prg) + b"\x00" * 0x2000


def _fresh_env():
    with tempfile.NamedTemporaryFile(suffix=".nes", delete=False) as f:
        f.write(_make_synthetic_nrom())
        rom = f.name
    env = nes_core.NESEnvironment(rom_path=rom, frame_skip=1)
    env.reset()
    return env, rom


def test_save_state_has_single_ncst_prefix() -> None:
    env, rom = _fresh_env()
    try:
        blob = bytes(env.save_state())
        assert blob.startswith(_NCST_MAGIC), "save_state must start with NCST\\x01"
        # After stripping the prefix once, the remaining body must
        # NOT start with NCST\x01 again. That's the double-prefix
        # bug that bit us in play_window.py; env.save_state should
        # never produce that shape on its own.
        body = blob[len(_NCST_MAGIC):]
        assert not body.startswith(_NCST_MAGIC), (
            "save_state produced double-NCST prefix — regression of the "
            "play_window.py _save_state bug from 2026-04-21"
        )
    finally:
        Path(rom).unlink(missing_ok=True)


def test_save_load_roundtrip_preserves_state() -> None:
    env_a, rom = _fresh_env()
    try:
        # Step a few times so the state isn't reset-default.
        for _ in range(20):
            env_a.step(0)
        blob = bytes(env_a.save_state())

        # Load into a fresh env and verify it's at the same spot.
        env_b = nes_core.NESEnvironment(rom_path=rom, frame_skip=1)
        env_b.reset()
        env_b.load_state(blob)

        # Stepping with the same action should produce the same RAM.
        env_a.step(0)
        env_b.step(0)
        ram_a = bytes(env_a.get_ram_range(0, 0x0800))
        ram_b = bytes(env_b.get_ram_range(0, 0x0800))
        assert ram_a == ram_b, "post-load RAM diverges from pre-load"
    finally:
        Path(rom).unlink(missing_ok=True)


def test_load_state_tolerates_double_ncst_prefix() -> None:
    """Old play_window.py wrote `NCST\\x01 NCST\\x01 <body>`. The
    load_state path now strips repeated prefixes to recover those
    pre-fix user files without manual hand-editing.
    """
    env_a, rom = _fresh_env()
    try:
        for _ in range(10):
            env_a.step(0)
        good_blob = bytes(env_a.save_state())
        # Simulate the historical bug: one extra prefix on the front.
        poisoned = _NCST_MAGIC + good_blob

        env_b = nes_core.NESEnvironment(rom_path=rom, frame_skip=1)
        env_b.reset()
        # Loader must strip both prefixes and deserialize the body.
        env_b.load_state(poisoned)
    finally:
        Path(rom).unlink(missing_ok=True)


def test_save_state_default_write_carries_the_v2_envelope() -> None:
    """M3 (2026-12-17 determinism audit): the legacy write path silently
    drops an in-flight OAM DMA -- the defect the v2-envelope default flip
    fixed. The default process (no NES_STATE_V2 in the environment) must
    produce an enveloped body, i.e. a capture that round-trips the DMA
    state. The `NES_STATE_V2=0` branch itself is not exercised here:
    `serialize::v2_writes_enabled` is a OnceLock read once per process,
    so flipping the var inside a shared pytest process would poison the
    format for every other save_state caller; the opt-out's warning is
    pinned by source structure instead (next test)."""
    env, rom = _fresh_env()
    try:
        blob = bytes(env.save_state())
        body = blob[len(_NCST_MAGIC):]
        # serialize::ENVELOPE_MAGIC = 0x5341_5645, "EVAS" little-endian;
        # has_envelope(body) is exactly this 4-byte check on the Rust
        # side (the envelope is not re-exported to Python).
        assert body[:4] == b"EVAS", (
            "default save_state must write the version-2 envelope -- a "
            "legacy body silently drops an in-flight OAM DMA"
        )
    finally:
        Path(rom).unlink(missing_ok=True)


def test_save_state_legacy_write_warns_once_naming_the_env_var() -> None:
    """M3 source pin: python.rs::save_state must warn (once per process,
    the `[nes_core]` stderr pattern) when the produced blob is legacy,
    naming the dropped state (in-flight OAM DMA) and the env var
    responsible (NES_STATE_V2=0). Detection is on the produced body via
    `has_envelope`, so an odometer-enabled machine -- which writes the v5
    envelope even under the opt-out -- does not warn spuriously."""
    repo_root = Path(__file__).resolve().parent.parent
    src = repo_root / "nes_core" / "src" / "python.rs"
    if not src.exists():
        assert False, (
            "nes_core/src/python.rs not found relative to the repo -- "
            "the source pin cannot run outside a checkout"
        )
    text = src.read_text()
    assert "has_envelope(&out[STATE_MAGIC.len()..])" in text
    assert "M3_LEGACY_WARNED" in text
    assert "NES_STATE_V2=0" in text and "OAM DMA" in text
