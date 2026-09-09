"""The env frame mode: its name, its two values and its default, stated
once. Every writer of a machine description imports from here and
derives the value from the flag list it configured the env with.
Nothing spells a mode out by hand.

WHAT THE FIELD MEANS. `NESEnvironment.step` and `Worker::advance_one_frame`
run a fixed 29,781 CPU cycles per env step unless `set_hw_frame_anchor`
is on (nes_core/src/python.rs:233 and :1032, nes_core/src/pool.rs:165
and :221). An NTSC frame is 29,780.5 cycles, so the fixed step creeps
through the PPU frame and the two machines read an open-loop tape's
button masks on different frames (docs/receipts/mesen/
fork_54536_2026-09-08.md, section 5: the flagship tape under
`--hw-flags frame_anchor` is NOT HELD, Mario dying at frame 2,594). A
tape, a run's archive and a parity receipt are each bound to the mode
they were produced in, so the mode is recorded wherever the machine is
already described, under the key FIELD, with exactly the values in
MODES.

THE DEFAULT IS A DEFINITION, NOT A GUESS. Every record written before
this field existed was produced with the anchor off: at commit 52a4e23
no JSON under docs/receipts or runs names `frame_anchor` in its
hw_flags (grep -rl frame_anchor docs/receipts runs --include='*.json'
returns nothing), while 129 tracked files record `"hw_flags": []`. A
record without the field is therefore FIXED_29781 by definition, and no
committed file is edited to say so. The one shape that must NOT be read
that way is a record whose hw_flags name `frame_anchor` and that
carries no frame_mode: that is an unlabelled anchored record, and
`recorded_frame_mode` raises on it instead of reporting the fixed step.

WHERE THE VALUE COMES FROM. The only path that turns the anchor on from
Python is the `set_hw_<name>(True)` loop over the resolved flag list
(`apply_hw_flags` in scripts/go_explore_solve.py; the same loop in
scripts/mesen_parity.py). nes_core exposes the setter and no getter, so
`frame_mode_for(flags)` over that same list is the env configuration as
Python can observe it. A writer passes the list it configured the env
with; a reader calls `recorded_frame_mode` on the record it was handed.
"""
from __future__ import annotations

from typing import Mapping, Optional

#: The key every machine description carries.
FIELD = "frame_mode"
#: The default: exactly 29,781 CPU cycles per env step, matching nes-py.
FIXED_29781 = "fixed_29781"
#: The hardware-true step: one real PPU frame per env step.
HW_ANCHOR = "hw_anchor"
MODES = (FIXED_29781, HW_ANCHOR)
#: What a record without the field means.
DEFAULT = FIXED_29781
#: The hw flag whose setter is `set_hw_frame_anchor`.
ANCHOR_FLAG = "frame_anchor"
#: The fixed step's length, for readers that want the number, not the name.
CYCLES_PER_FIXED_STEP = 29781


class FrameModeError(ValueError):
    """A record's frame mode cannot be read: the field holds a value
    outside MODES, the record names the anchor flag without recording a
    mode, or the field contradicts the record's own hw_flags. The
    message names the record and the offending value."""


def _flag_names(hw_flags) -> set:
    """The flag names in a list, a tuple, or the CLI's comma string
    (`--hw-flags a,b`, `"none"`), as `resolve_hw_flags` reads them."""
    if isinstance(hw_flags, str):
        hw_flags = hw_flags.split(",")
    names = set()
    for n in (hw_flags or ()):
        n = str(n).strip()
        if n.startswith("set_hw_"):
            n = n[len("set_hw_"):]
        names.add(n)
    return names


def frame_mode_for(hw_flags) -> str:
    """The mode an env runs in under this resolved flag list: HW_ANCHOR
    when the list names ANCHOR_FLAG (the method spelling
    `set_hw_frame_anchor` and the CLI's comma string are tolerated, as
    `resolve_hw_flags` tolerates them), else FIXED_29781. No other flag
    moves the frame length."""
    return HW_ANCHOR if ANCHOR_FLAG in _flag_names(hw_flags) else FIXED_29781


def recorded_frame_mode(record: Optional[Mapping], *,
                        label: str = "record") -> str:
    """The mode a written record claims.

    Field present and in MODES: that value, provided the record's own
    hw_flags (when it has any) agree with it. Field absent: DEFAULT,
    unless the record's hw_flags name the anchor flag, which is the
    unlabelled anchored shape. Anything else raises FrameModeError with
    `label` in the message. `record` may be a parity receipt, a state
    sidecar, an `hw_provenance` block, a receipts.json, or None."""
    rec = record or {}
    value = rec.get(FIELD)
    flags = rec.get("hw_flags")
    implied = frame_mode_for(flags) if flags is not None else None
    if value is not None:
        if value not in MODES:
            raise FrameModeError(
                f"{label}: {FIELD} is {value!r}, not one of {MODES}")
        if implied is not None and implied != value:
            raise FrameModeError(
                f"{label}: {FIELD} says {value} but its own hw_flags "
                f"{flags or '[]'} put the env in {implied}; the "
                f"record contradicts itself and cannot be read as either")
        return value
    if implied == HW_ANCHOR:
        raise FrameModeError(
            f"{label}: hw_flags names {ANCHOR_FLAG} but no {FIELD} is "
            f"recorded; an anchored record written before the field "
            f"existed cannot be read as {FIXED_29781}")
    return DEFAULT


def sidecar_frame_mode_conflict(sidecar: Optional[Mapping], hw_flags,
                                *, label: str = "sidecar") -> Optional[str]:
    """The named reason a root blob's recorded frame mode disagrees with
    the mode this run's flags put the env in, or None when they agree.

    A sidecar without the field is fixed_29781 by definition and agrees
    with any run whose flags do not name the anchor. A sidecar that
    cannot be read as a mode (see `recorded_frame_mode`) is reported
    with the reader's message rather than read as either mode."""
    want = frame_mode_for(hw_flags)
    try:
        have = recorded_frame_mode(sidecar, label=label)
    except FrameModeError as e:
        return str(e)
    if have == want:
        return None
    return (f"{label} was built in {FIELD} {have} but this run's flags "
            f"{list(hw_flags) or '[]'} put the env in {want}")
