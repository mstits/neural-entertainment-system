"""Tape recording for the interactive play window.

Pure standard library on purpose: no PyQt6, no nes_core, no numpy. The
window owns the pixels and the keyboard; this module owns the two tapes
and the sidecar, so the recording rules can be tested without a display
and without an emulator.

Two tapes come out of one recording session.

  * The BC tape, one byte per EMULATOR FRAME from the start of the
    recording. That is the format `--bc-demo` and `build_dataset` in
    `src/training/behavior_cloning.py` read, and it is what this window
    has always written.
  * The action tape, one byte per ACTION, in the form the Level 1 door
    root uses. `docs/receipts/zelda_l1/door/zelda_l1_entrance.sidecar.json`
    states that form: "one byte per solver step, an NES controller button
    mask ... replayed at frame_skip 4, so each byte is four emulator
    frames". It is the form the frame witness replays in its `--tape`
    mode (`docs/receipts/zelda_l1/witness/triforce_witness.py.txt`,
    `replay()`: one `step(int(m))` per tape byte at the profile's
    frame_skip).

At frame_skip 1 the two tapes are the same bytes, so only the BC tape is
written and the window behaves exactly as it did before this module
existed. At frame_skip 4 one action is held for four emulator frames:
the BC tape is four times the length of the action tape, and the action
tape is the one a receipt can cite.

The hold is the emulator's, not a padding trick. `NESEnvironment.step`
applies the button mask once and then advances `frame_skip` frames with
it held (`nes_core/src/python.rs:393-397`), so one `step` per action is
what makes an action tape byte mean four frames of a held key.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional

# The standing every report of a human-recorded route has to carry. The
# adjudication's addendum form (section 6, item 2) fixes the words:
# declared knowledge, admitted for calibration, never the tape a claim
# cites.
STANDING_NOTE = (
    "Declared knowledge for calibration, never a claim's tape. This route "
    "was played, not discovered. It enters the measurement in exactly one "
    "place: it calibrates the witness constants and provides the positive "
    "control. It decides nothing in any run and corroborates nothing."
)

# Every key the sidecar carries, pinned here so a test can assert the set
# rather than a sample of it.
SIDECAR_FIELDS = (
    "what",
    "standing",
    "tape",
    "tape_sha256",
    "tape_bytes",
    "action_count",
    "frame_skip",
    "tape_emulator_frames",
    "tape_encoding",
    "bc_tape",
    "bc_tape_frames",
    "root_state",
    "root_state_sha256",
    "rom",
    "rom_sha256",
    "player",
    "marks",
    "recorded_by",
)


def tick_interval_ms(frame_skip: int) -> int:
    """Milliseconds between ticks so the emulator runs at about 60 frames
    a second whatever the frame skip is.

    At frame_skip 1 this is 16, the literal the window used before the
    flag existed, so the default timer is unchanged. At frame_skip 4 it
    is 66: the emulator still advances about 60 frames a second and the
    human's input is sampled at about 15 Hz, which is playable for this
    game and is the rate the door root's tape was recorded at.
    """
    return (1000 * int(frame_skip)) // 60


def tape_encoding(frame_skip: int) -> str:
    """The one-line description of the action tape's bytes, in the door
    root's own words, with this recording's frame skip in it."""
    n = int(frame_skip)
    return (
        "one byte per action, an NES controller button mask "
        "(right 0x80, left 0x40, down 0x20, up 0x10, start 0x08, "
        "select 0x04, B 0x02, A 0x01, 0x00 no-op, the bits "
        "src/emulation/frame_utils.py defines); replayed at frame_skip "
        "%d, so each byte is %d emulator frames" % (n, n)
    )


def sha256_of_file(path: Optional[str]) -> Optional[str]:
    """sha256 of a file's bytes, or None when there is no file.

    Read in chunks so a ROM is not held in memory twice.
    """
    if not path:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _name_or_none(path: Optional[str]) -> Optional[str]:
    return Path(path).name if path else None


class TapeRecorder:
    """The two tapes and the marks for one recording session.

    `frames` is the BC tape, one byte per emulator frame. `actions` is
    the action tape, one byte per action. At frame_skip 1 they are the
    same sequence.
    """

    def __init__(self, frame_skip: int = 1, player: Optional[str] = None) -> None:
        frame_skip = int(frame_skip)
        if frame_skip < 1:
            raise ValueError(
                "frame_skip must be at least 1, got %d" % (frame_skip,)
            )
        self.frame_skip = frame_skip
        self.player = player
        self.frames: list[int] = []
        self.actions: list[int] = []
        self.marks: list[dict] = []

    def advance(self, env, mask: int):
        """One action: hand `mask` to the env once, record it once as an
        action and `frame_skip` times as frames.

        One `env.step` per action is what makes the hold the emulator's
        rather than this module's: `nes_core/src/python.rs:393-397`
        applies the buttons once, then advances `frame_skip` frames.
        Returns whatever `env.step` returned, so the caller still paints
        the frame and reads `done`.
        """
        mask = int(mask) & 0xFF
        frame, done = env.step(mask)
        self.actions.append(mask)
        self.frames.extend([mask] * self.frame_skip)
        return frame, done

    def mark(self) -> dict:
        """Record where the recording is right now, for the sidecar.

        Taken before the tick it belongs to, so `frame_index` is the
        index of the next frame the recorder will write and
        `action_index` the index of the next action. Both are recorded
        because at frame_skip 4 they differ by a factor of four and a
        reader must not have to guess which one a number is.
        """
        m = {
            "frame_index": len(self.frames),
            "action_index": len(self.actions),
        }
        self.marks.append(m)
        return m

    def bc_tape_bytes(self) -> bytes:
        return bytes(self.frames)

    def action_tape_bytes(self) -> bytes:
        return bytes(self.actions)

    @property
    def writes_action_tape(self) -> bool:
        """At frame_skip 1 the action tape would be the BC tape byte for
        byte, so it is not written and the default behaviour stands."""
        return self.frame_skip > 1

    def sidecar(
        self,
        *,
        bc_tape_name: str,
        tape_name: str,
        rom_path: Optional[str],
        root_state_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """The sidecar object, in the door root's shape.

        Hashes are of file bytes for the ROM and the root state, and of
        the action tape's bytes for the tape, so the sidecar can be
        checked against the three files it names without replaying
        anything.
        """
        tape = self.action_tape_bytes()
        return {
            "what": (
                "Human-recorded action tape from the interactive play "
                "window, in the Level 1 door root's form."
            ),
            "standing": STANDING_NOTE,
            "tape": tape_name,
            "tape_sha256": hashlib.sha256(tape).hexdigest(),
            "tape_bytes": len(tape),
            "action_count": len(self.actions),
            "frame_skip": self.frame_skip,
            "tape_emulator_frames": len(self.frames),
            "tape_encoding": tape_encoding(self.frame_skip),
            "bc_tape": bc_tape_name,
            "bc_tape_frames": len(self.frames),
            "root_state": _name_or_none(root_state_path),
            "root_state_sha256": sha256_of_file(root_state_path),
            "rom": _name_or_none(rom_path),
            "rom_sha256": sha256_of_file(rom_path),
            "player": self.player,
            "marks": [dict(m) for m in self.marks],
            "recorded_by": (
                "src/gui/play_window.py, driven by scripts/record_demo.py "
                "--frame-skip %d" % self.frame_skip
            ),
        }


def derive_tape_paths(bc_tape_path) -> tuple[Path, Path]:
    """Names for the action tape and the sidecar beside a BC tape.

    The door root's three files are `zelda_l1_entrance.state.bin`,
    `zelda_l1_entrance.tape.bin` and `zelda_l1_entrance.sidecar.json`:
    one stem, three suffixes. Strip the BC tape's suffix back to that
    stem and reuse the other two.
    """
    p = Path(bc_tape_path)
    name = p.name
    for suffix in (".bc_demo.state.bin", ".state.bin", ".bin"):
        if name.endswith(suffix) and len(name) > len(suffix):
            name = name[: -len(suffix)]
            break
    return p.with_name(name + ".tape.bin"), p.with_name(name + ".sidecar.json")


def atomic_write(path, data: bytes) -> None:
    """Write through a temp file and os.replace, the shape the window
    already used for the BC tape.

    The corruption this avoids: a half-written action tape sitting beside
    a sidecar that hashes the whole one.
    """
    target = str(path)
    tmp = target + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, target)
    except OSError:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise


def write_side_tapes(
    recorder: TapeRecorder,
    bc_tape_path,
    *,
    rom_path: Optional[str],
    root_state_path: Optional[str] = None,
) -> tuple[Path, Path, dict]:
    """Write the action tape and its sidecar beside an already-written
    BC tape, and return both paths and the sidecar object.

    The tape lands before the sidecar that hashes it, so a sidecar on
    disk always has its tape on disk too.
    """
    tape_path, sidecar_path = derive_tape_paths(bc_tape_path)
    atomic_write(tape_path, recorder.action_tape_bytes())
    side = recorder.sidecar(
        bc_tape_name=Path(bc_tape_path).name,
        tape_name=tape_path.name,
        rom_path=rom_path,
        root_state_path=root_state_path,
    )
    atomic_write(
        sidecar_path, (json.dumps(side, indent=2) + "\n").encode("utf-8")
    )
    return tape_path, sidecar_path, side
