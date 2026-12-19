"""Provenance-sidecar pins (2026-12-17 audit H2/H3) -- no emulator.

Covers:
1. write_provenance emits the documented JSON shape next to the tape
   (sidecar only -- the tape body is never touched).
2. check_tape_provenance refuses a warm-start mismatch in BOTH
   directions (warm tape replayed cold is the H3 title-screen pairing
   bug; a cold tape replayed warm is the mirror-image poison).
3. A backend mismatch is a WARNING, not an error (old tapes with a
   backend note are still the user's data).
4. A sidecar-less (legacy) tape is noted once per process, not once
   per demo, and never fails.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from src.training import tape_provenance as tp


@pytest.fixture(autouse=True)
def _reset_legacy_note():
    """Each test starts with the module's once-per-process legacy note
    armed so per-test expectations are deterministic."""
    tp._legacy_note_shown = False
    yield
    tp._legacy_note_shown = False


def test_write_provenance_shape(tmp_path: Path) -> None:
    tape = tmp_path / "mario.bc_demo.state.bin"
    tape.write_bytes(b"\x80\x80\x00")
    sidecar = tp.write_provenance(
        tape,
        kind="bc_tape",
        backend=tp.BACKEND_NES_CORE,
        rom_path=tmp_path / "Super Mario Bros. (World).nes",
        warm_start=str(tmp_path / "stage_1_4.state.bin"),
        frame_count=3,
    )
    assert sidecar is not None and sidecar.is_file()
    assert sidecar.name == "mario.bc_demo.state.bin.provenance.json"
    data = json.loads(sidecar.read_text())
    assert data["kind"] == "bc_tape"
    assert data["backend"] == "nes_core"
    # ROM is missing on disk -> digest is None but the name is kept.
    assert data["rom_sha256"] is None
    assert "Super Mario Bros" in data["rom_name"]
    assert data["warm_start"].endswith("stage_1_4.state.bin")
    assert data["frame_count"] == 3
    # Sidecar only -- the tape bytes are untouched (byte format frozen).
    assert tape.read_bytes() == b"\x80\x80\x00"
    assert data["saved_utc"].endswith("+00:00")


def test_warm_start_mismatch_refused_both_directions(tmp_path: Path) -> None:
    warm = tmp_path / "stage_1_4.state.bin"
    tape = tmp_path / "demo.state.bin"
    tape.write_bytes(b"\x00")
    tp.write_provenance(
        tape, kind="bc_tape", backend=tp.BACKEND_NES_CORE,
        rom_path=tape, warm_start=str(warm), frame_count=1,
    )
    # H3: warm-started tape replayed cold (start_state=None) -- refuse.
    with pytest.raises(ValueError, match="provenance mismatch"):
        tp.check_tape_provenance(
            tape, consumer_backend=tp.BACKEND_NES_CORE,
            start_state_path=None,
        )
    # ...and replayed warm from a DIFFERENT state -- refuse.
    with pytest.raises(ValueError, match="provenance mismatch"):
        tp.check_tape_provenance(
            tape, consumer_backend=tp.BACKEND_NES_CORE,
            start_state_path=str(tmp_path / "other.state.bin"),
        )
    # Same state (any spelling of the path) -- allowed.
    tp.check_tape_provenance(
        tape, consumer_backend=tp.BACKEND_NES_CORE,
        start_state_path=str(warm),
    )


def test_cold_tape_replayed_warm_is_refused(tmp_path: Path) -> None:
    tape = tmp_path / "cold.state.bin"
    tape.write_bytes(b"\x00")
    tp.write_provenance(
        tape, kind="bc_tape", backend=tp.BACKEND_NES_CORE,
        rom_path=tape, warm_start=None, frame_count=1,
    )
    with pytest.raises(ValueError, match="provenance mismatch"):
        tp.check_tape_provenance(
            tape, consumer_backend=tp.BACKEND_NES_CORE,
            start_state_path=str(tmp_path / "stage_1_4.state.bin"),
        )


def test_backend_mismatch_warns_but_allows(tmp_path: Path, caplog) -> None:
    tape = tmp_path / "nespy_tape.state.bin"
    tape.write_bytes(b"\x00")
    tp.write_provenance(
        tape, kind="bc_tape", backend=tp.BACKEND_NES_PY,
        rom_path=tape, warm_start=None, frame_count=1,
    )
    with caplog.at_level(logging.WARNING, logger="src.training.tape_provenance"):
        tp.check_tape_provenance(
            tape, consumer_backend=tp.BACKEND_NES_CORE,
            start_state_path=None,
        )
    assert any("nes-py" in r.message and "nes_core" in r.message
               for r in caplog.records)


def test_legacy_tape_noted_once_per_process(tmp_path: Path, caplog) -> None:
    a = tmp_path / "a.state.bin"
    b = tmp_path / "b.state.bin"
    a.write_bytes(b"\x00")
    b.write_bytes(b"\x00")
    with caplog.at_level(logging.INFO, logger="src.training.tape_provenance"):
        tp.check_tape_provenance(
            a, consumer_backend=tp.BACKEND_NES_CORE, start_state_path=None,
        )
        tp.check_tape_provenance(
            b, consumer_backend=tp.BACKEND_NES_CORE, start_state_path=None,
        )
    notes = [r for r in caplog.records if "no .provenance.json sidecar" in r.message]
    assert len(notes) == 1, "legacy note must fire once per process, not per demo"
