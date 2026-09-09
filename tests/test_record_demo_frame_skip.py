"""The play window's --frame-skip recording, tested without an emulator.

Every test drives `src/gui/tape_recording.py`, which is pure standard
library, through a fake env and a fake window. The fake env models the
one contract the real emulator has here: `NESEnvironment.step` applies
the button mask once and then advances `frame_skip` frames with it held
(`nes_core/src/python.rs:393-397`). Nothing imports PyQt6, nothing
imports nes_core, no ROM is opened and no frame is decoded.

Two tests have to say something about the window and the script rather
than about the module. They read the source text and assert on it, and
their docstrings say so: a static read catches a window that bypasses
the recorder, and cannot catch a window that calls it wrongly at run
time. That gap is named, not hidden.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gui import tape_recording as TR  # noqa: E402

PLAY_WINDOW = ROOT / "src" / "gui" / "play_window.py"
RECORD_DEMO = ROOT / "scripts" / "record_demo.py"


class FakeEnv:
    """Stands in for NESEnvironment.step, and for nothing else.

    Counts calls and models the frame skip: one step advances
    `frame_skip` emulator frames with the mask held.
    """

    def __init__(self, frame_skip: int = 1) -> None:
        self.frame_skip = frame_skip
        self.steps: list[int] = []
        self.frames_advanced = 0

    def step(self, mask: int):
        self.steps.append(int(mask))
        self.frames_advanced += self.frame_skip
        return ("frame", False)


class FakeWindow:
    """The part of PlayWindow._tick under test: hold a mask, tick.

    The real window also paints, traces and updates a label; none of
    that touches the tapes.
    """

    def __init__(self, frame_skip: int = 1, player: str | None = None) -> None:
        self.recorder = TR.TapeRecorder(frame_skip=frame_skip, player=player)
        self.env = FakeEnv(frame_skip=frame_skip)
        self.trace_indices: list[int] = []

    def hold(self, mask: int, ticks: int = 1) -> None:
        for _ in range(ticks):
            # The window captures the frame index before the advance;
            # mirrored here so the trace's meaning is under test too.
            self.trace_indices.append(len(self.recorder.frames))
            self.recorder.advance(self.env, mask)


def _load_record_demo():
    """Import scripts/record_demo.py by path. Its module-level imports
    are argparse, sys and pathlib; PyQt6 is imported inside main()."""
    spec = importlib.util.spec_from_file_location("record_demo", RECORD_DEMO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_frame_skip_one_is_the_old_recording_byte_for_byte():
    """Catches the flag changing the default recording.

    Three ways it could: the recorder padding at frame skip 1 (the BC
    tape grows), the window stepping more than once per tick (the env
    sees extra actions), or the timer interval moving off the 16 ms
    literal the window used. Each assertion below fails on exactly one
    of those, and the last pins that no action tape is written at 1, so
    a default recording still produces one file.
    """
    masks = [0x00, 0x80, 0x80, 0x10, 0x00]
    w = FakeWindow(frame_skip=1)
    for m in masks:
        w.hold(m)

    assert w.recorder.frames == masks
    assert len(w.recorder.frames) == len(masks)
    assert w.env.steps == masks
    assert w.env.frames_advanced == len(masks)
    assert w.recorder.actions == w.recorder.frames
    assert w.recorder.bc_tape_bytes() == bytes(masks)
    assert TR.tick_interval_ms(1) == 1000 // 60 == 16
    assert w.recorder.writes_action_tape is False
    assert w.trace_indices == [0, 1, 2, 3, 4]


def test_frame_skip_four_holds_each_input_for_four_frames():
    """Catches a hold that is cosmetic, and a hold that multiplies.

    Cosmetic: the BC tape is padded four times but the env was built at
    frame skip 1, so the emulator only ever saw the key for one frame.
    `frames_advanced == 12` fails then, and only then. Multiplying: the
    window steps four times per tick, so three keypresses become twelve
    actions and the action tape counts frames, not actions.
    `env.steps == the three masks` fails then, and only then. The
    `frames` assertion additionally pins the order, so a recorder that
    holds the wrong mask (the previous tick's, say) is caught too.
    """
    masks = [0x80, 0x80, 0x10]
    w = FakeWindow(frame_skip=4)
    for m in masks:
        w.hold(m)

    assert w.env.steps == masks
    assert len(w.env.steps) == 3
    assert w.env.frames_advanced == 12
    assert w.recorder.frames == [0x80] * 8 + [0x10] * 4
    assert w.recorder.actions == masks
    assert w.trace_indices == [0, 4, 8]

    interval = TR.tick_interval_ms(4)
    assert interval == 66
    emulator_fps = 1000.0 / interval * 4
    assert 55.0 < emulator_fps < 65.0


def test_the_action_tape_bytes_are_the_action_sequence():
    """Catches an action tape cut from the wrong list.

    If it were written from the BC tape it would be four times as long
    and would start with a repeat; if the first action were dropped it
    would be one short and start with the second mask. Length, first
    byte and full equality each fail on a different one of those, and
    the inequality with the BC tape proves the two tapes are not the
    same object at frame skip 4.
    """
    seq = [0x00, 0x80, 0x40, 0x40, 0x10, 0x01]
    w = FakeWindow(frame_skip=4)
    for m in seq:
        w.hold(m)

    tape = w.recorder.action_tape_bytes()
    assert tape == bytes(seq)
    assert len(tape) == 6
    assert tape[0] == 0x00
    assert tape[1] == 0x80
    assert len(w.recorder.bc_tape_bytes()) == 24
    assert w.recorder.bc_tape_bytes() != tape


def test_the_sidecar_carries_every_field(tmp_path):
    """Catches a sidecar that loses a field or hashes the wrong file.

    The ROM and root-state fixtures hold different bytes, so a swapped
    pair of hashes fails rather than passing by coincidence, and the
    tape hash is checked against the action tape rather than the BC
    tape, which at frame skip 4 is a different byte string. The key-set
    assertion is equality, not containment, so a field added without a
    reader and a field quietly dropped both fail.
    """
    rom = tmp_path / "zelda.nes"
    rom.write_bytes(b"ROM BYTES, not a real ROM")
    root = tmp_path / "zelda_l1_entrance.state.bin"
    root.write_bytes(b"ROOT STATE BYTES, not a real state")

    w = FakeWindow(frame_skip=4, player="Matthew Stits")
    w.hold(0x80, ticks=3)
    w.recorder.mark()
    w.hold(0x10, ticks=2)

    side = w.recorder.sidecar(
        bc_tape_name="run.bc_demo.state.bin",
        tape_name="run.tape.bin",
        rom_path=str(rom),
        root_state_path=str(root),
    )

    assert set(side) == set(TR.SIDECAR_FIELDS)
    assert side["rom_sha256"] == hashlib.sha256(rom.read_bytes()).hexdigest()
    assert side["root_state_sha256"] == hashlib.sha256(
        root.read_bytes()).hexdigest()
    assert side["rom_sha256"] != side["root_state_sha256"]
    assert side["rom"] == "zelda.nes"
    assert side["root_state"] == "zelda_l1_entrance.state.bin"
    assert side["frame_skip"] == 4
    assert side["action_count"] == 5
    assert side["tape_bytes"] == 5
    assert side["tape_emulator_frames"] == 20
    assert side["bc_tape_frames"] == 20
    assert side["player"] == "Matthew Stits"
    assert side["tape_sha256"] == hashlib.sha256(
        w.recorder.action_tape_bytes()).hexdigest()
    assert side["tape_sha256"] != hashlib.sha256(
        w.recorder.bc_tape_bytes()).hexdigest()
    assert side["marks"] == [{"frame_index": 12, "action_index": 3}]
    assert "frame_skip 4" in side["tape_encoding"]
    assert "4 emulator frames" in side["tape_encoding"]
    assert "never a claim's tape" in side["standing"]
    assert "calibration" in side["standing"]


def test_the_sidecar_says_so_when_there_is_no_root_state(tmp_path):
    """Catches a null root state reported as a hash of nothing.

    A recording from power-on has no root. The honest sidecar carries
    null in both fields; the failure this catches is the sha256 of an
    empty byte string, which looks like a measurement and is not. The
    second assertion pins that exact digest as forbidden.
    """
    rom = tmp_path / "zelda.nes"
    rom.write_bytes(b"ROM BYTES")
    w = FakeWindow(frame_skip=4)
    w.hold(0x80, ticks=2)

    side = w.recorder.sidecar(
        bc_tape_name="run.bc_demo.state.bin",
        tape_name="run.tape.bin",
        rom_path=str(rom),
        root_state_path=None,
    )

    assert side["root_state"] is None
    assert side["root_state_sha256"] is None
    assert side["root_state_sha256"] != hashlib.sha256(b"").hexdigest()
    assert side["player"] is None
    assert side["marks"] == []


def test_the_hotkey_mark_records_the_frame_index():
    """Catches a mark that records the action index in the frame slot.

    At frame skip 1 those two numbers are equal and the confusion is
    invisible, so this runs at 4, where they differ by four. The chosen
    counts make every expected number distinct (20, 5, 28, 7), so a
    mark reading the wrong counter, or one taken after the tick it
    belongs to rather than before it, lands on a number no assertion
    accepts.
    """
    w = FakeWindow(frame_skip=4)
    w.hold(0x80, ticks=5)
    first = w.recorder.mark()
    w.hold(0x10, ticks=2)
    second = w.recorder.mark()

    assert first == {"frame_index": 20, "action_index": 5}
    assert second == {"frame_index": 28, "action_index": 7}
    assert first["frame_index"] != first["action_index"]
    assert w.recorder.marks == [first, second]
    assert len(w.recorder.frames) == 28


def test_the_written_files_use_the_door_roots_names_and_bytes(tmp_path):
    """Catches names off the door root's convention, and a sidecar that
    hashes a tape other than the one on disk.

    The door root is one stem with three suffixes:
    `zelda_l1_entrance.state.bin`, `.tape.bin`, `.sidecar.json`. The
    name assertions fail if the BC tape's own suffix leaks into the
    stem. The disk-hash assertion re-reads the written tape and hashes
    it independently of the recorder, so a sidecar describing a tape
    that was never written fails here rather than at replay time.
    """
    rom = tmp_path / "zelda.nes"
    rom.write_bytes(b"ROM BYTES")
    bc = tmp_path / "zelda_l1_positive_control.bc_demo.state.bin"

    w = FakeWindow(frame_skip=4, player="Matthew Stits")
    w.hold(0x80, ticks=4)
    bc.write_bytes(w.recorder.bc_tape_bytes())

    tape_path, sidecar_path, side = TR.write_side_tapes(
        w.recorder, bc, rom_path=str(rom), root_state_path=None)

    assert tape_path.name == "zelda_l1_positive_control.tape.bin"
    assert sidecar_path.name == "zelda_l1_positive_control.sidecar.json"
    assert tape_path.read_bytes() == bytes([0x80] * 4)
    assert len(tape_path.read_bytes()) == 4
    assert len(bc.read_bytes()) == 16

    on_disk = hashlib.sha256(tape_path.read_bytes()).hexdigest()
    assert side["tape_sha256"] == on_disk

    parsed = json.loads(sidecar_path.read_text())
    assert parsed == side
    assert parsed["tape"] == "zelda_l1_positive_control.tape.bin"
    assert parsed["bc_tape"] == "zelda_l1_positive_control.bc_demo.state.bin"
    assert not list(tmp_path.glob("*.tmp"))


def test_a_frame_skip_below_one_is_refused():
    """Catches a frame skip of 0 recording nothing.

    At 0 the BC tape would gain no bytes per action while the action
    tape grew, so a recording would look fine in the status line and
    produce a BC tape of length zero. The constructor must refuse it,
    and must still accept 1.
    """
    with pytest.raises(ValueError):
        TR.TapeRecorder(frame_skip=0)
    with pytest.raises(ValueError):
        TR.TapeRecorder(frame_skip=-4)
    assert TR.TapeRecorder(frame_skip=1).frame_skip == 1


def test_record_demo_exposes_frame_skip_defaulting_to_one():
    """Catches the flag missing, defaulting above 1, or not reaching the
    window.

    The parser is read for real. The pass-through is a static read of
    the script's text, which catches a flag parsed and dropped; it
    cannot catch a flag passed to a window that ignores it, which is
    what the next test is for.
    """
    mod = _load_record_demo()
    defaults = mod.build_parser().parse_args(["--rom", "x.nes"])
    assert defaults.frame_skip == 1
    assert defaults.player is None
    assert defaults.state is None

    chosen = mod.build_parser().parse_args(
        ["--rom", "x.nes", "--frame-skip", "4", "--player", "Matthew Stits"])
    assert chosen.frame_skip == 4
    assert chosen.player == "Matthew Stits"

    src = RECORD_DEMO.read_text()
    assert "frame_skip=args.frame_skip" in src
    assert "player=args.player" in src


def test_the_play_window_records_through_the_recorder():
    """Catches a window that bypasses the recorder it was given.

    A static read of `src/gui/play_window.py`, and only that: it proves
    the wiring is written, not that it runs. What it catches is the
    module being right while the window keeps its own append, its own
    60 Hz literal, or an env still built at frame skip 1, any one of
    which would leave every test above passing while a real recording
    at --frame-skip 4 came out at frame skip 1.
    """
    src = PLAY_WINDOW.read_text()

    assert "self._recorder.advance(self.env, self._current_mask)" in src
    assert "tick_interval_ms(frame_skip)" in src
    assert src.count(
        "_NESEnvironment(rom_path=rom_path, frame_skip=frame_skip") == 2
    assert "TapeRecorder(frame_skip=frame_skip, player=player)" in src
    assert "write_side_tapes(" in src

    assert "self._recorded.append(" not in src
    assert "self._timer.start(1000 // 60)" not in src
    assert "self.env.step(self._current_mask)" not in src
