"""The bank gate: a tape may not enter a ledger without a FULL-LENGTH
Mesen parity receipt for that tape's own sha256.

WHAT THIS CLOSES. Until now a tape was banked on nes_core's word alone.
The two Mesen cross-checks that exist are both PARTIAL -- 12,000 of the
Super Mario Bros run's 124,808 frames (9.6%, `docs/receipts/parity/
smb_mesen_2026-09-01/MANIFEST.md`) and 6,964 frames of a Bubble Bobble
rounds 1-3 chain (`docs/receipts/parity/bubble_bobble_mesen_2026-09-01/
RULING.md`) -- and neither says anything about the frames it did not
replay. A gate that accepted a partial receipt would read as coverage
the run does not have, so `frames_compared` must reach the tape's own
length or the receipt is refused exactly like a missing one.

THE TAPE'S IDENTITY IS THE RAW ARRAY BYTES. `sha256(arr.tobytes())`,
never the `.npy` FILE: numpy prepends a ~128-byte header, so a naive
file hash differs on an intact artifact. That misread read as an
integrity failure on a good tape and froze a 127G archival decision on
2026-08-29; `docs/receipts/full_run/VERIFY.md` pins the domain and
`tests/test_full_run_receipt_integrity.py` is the recipe. This module
uses the same domain so a receipt and a ledger entry are comparable by
hash without either side re-deriving anything.

THE RECEIPT MUST BE FOR THE ROM THE TAPE WILL RUN ON. `tape_sha256`
hashes the action ARRAY, not the replay, so on its own a receipt says
nothing about which cartridge it was replayed against: a receipt
produced against ROM B satisfies the gate for a tape being banked to
run on ROM A. So the gate also cross-checks `rom_sha256`: callers pass
the ROM being banked for (`rom_sha256=`) and a receipt recorded against
any other ROM is refused like a missing one. A caller that genuinely
cannot know the ROM passes `rom_sha256=None`, and that never passes
silently either -- the returned receipt records a DEGRADED verdict
naming the gap, so a later reader can tell an unchecked ROM from a
verified one.

WHAT IS NOT GATED, STATED RATHER THAN IMPLIED. A solver writing its own
`solutions/` directory (`scripts/go_explore_solve.py:3663`,
`scripts/go_explore_2_1.py:113`) is NOT gated and cannot be: a parity
receipt for a tape the search has just discovered cannot exist yet, and
refusing to save a discovery would delete the search's only output.
`solutions/` is the search's scratch, not a ledger. The gate sits where
a tape crosses OUT of scratch and into something later work cites:
`scripts/assemble_full_run.py` before it writes `receipts.json`, and
`src/forge/block.py::_bank_solutions` before it returns.

THE RECEIPT MUST BE FOR THE TAPE'S OWN FRAME MODE. The env steps either
a fixed 29,781 CPU cycles or one real PPU frame (`src/utils/
frame_mode.py`), and an open-loop tape is bound to the mode it was
searched in: the flagship tape replayed under `--hw-flags frame_anchor`
is NOT HELD with Mario dying at frame 2,594 (`docs/receipts/mesen/
fork_54536_2026-09-08.md` section 5). So a receipt whose `frame_mode`
differs from the tape's recorded lineage is refused with the mode
named, exactly like a partial one. A tape without a recorded mode, and
a receipt without the field, are both `fixed_29781` by definition: no
committed receipt is edited, and every one of them stays valid for the
fixed-step tapes it was made for.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Optional, Sequence

from src.utils.frame_mode import (  # noqa: E402
    DEFAULT as DEFAULT_FRAME_MODE, MODES as FRAME_MODES, FrameModeError,
    recorded_frame_mode,
)

REPO = Path(__file__).resolve().parents[2]

RECEIPT_NAME = "parity_receipt.json"
DEFAULT_RECEIPT_ROOT = REPO / "docs" / "receipts" / "parity"
# Extra receipt roots, os.pathsep-separated. Exists so a test can point
# the gate at a tmp_path instead of the committed tree; it ADDS roots
# and can never disable the gate.
RECEIPT_ROOT_ENV = "NES_PARITY_RECEIPT_DIRS"

# Fields a receipt must carry before it is allowed to satisfy the gate.
# A receipt missing any of them is not evidence of a replay, whatever
# its `parity_held` says.
REQUIRED_FIELDS = ("tape_sha256", "frames_compared", "rom_sha256",
                   "mesen_cmd", "lua_sha256", "parity_held")


class ParityReceiptError(RuntimeError):
    """Raised by ``require_parity_receipt`` when a tape may not be
    banked. The message always names the tape sha256, so the operator
    can find or produce the receipt without reading this file."""


def receipt_roots(extra: Optional[Sequence[Path]] = None) -> list:
    """Every directory searched for receipts, in order. The committed
    tree first, then anything in ``NES_PARITY_RECEIPT_DIRS``, then
    explicit ``extra``."""
    roots = [DEFAULT_RECEIPT_ROOT]
    env = os.environ.get(RECEIPT_ROOT_ENV, "")
    roots += [Path(p) for p in env.split(os.pathsep) if p.strip()]
    roots += [Path(p) for p in (extra or [])]
    return roots


def iter_receipts(extra: Optional[Sequence[Path]] = None) -> Iterable:
    """Every ``parity_receipt.json`` under every root, as
    ``(path, parsed)``. A receipt that will not parse is skipped rather
    than crashing the bank, but it can never satisfy the gate either."""
    for root in receipt_roots(extra):
        if not root.is_dir():
            continue
        for path in sorted(root.rglob(RECEIPT_NAME)):
            try:
                yield path, json.loads(path.read_text())
            except (OSError, ValueError):
                continue


def tape_identity(path: Path):
    """``(sha256, frames)`` for a banked ``.npy`` tape, or ``None`` if
    the file is not a tape AT ALL -- a wrong extension, or a ``.npy``
    that holds no 1-D integer array.

    A ``.npy`` that exists but cannot be read (truncated mid-write,
    corrupt header) is NOT "not a tape": it is a tape whose parity
    evidence cannot be checked, and skipping it would bank a file with
    zero parity evidence as if it were a sidecar. Same for a 1-D float
    array, which is never a legal tape. Both raise
    ``ParityReceiptError`` rather than returning None, so the bank gate
    refuses loudly instead of silently passing.

    ``frames`` is None here on purpose: a bare action array does not
    record its own ``frame_skip``, and inventing one would let a
    12,000-frame receipt satisfy a 124,808-frame tape. The caller
    supplies the frame count from the artifact that knows it (the run's
    ``receipts.json`` for the full run, the profile's ``frame_skip`` for
    a solver tape)."""
    if path.suffix != ".npy":
        return None
    import numpy as np
    try:
        arr = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise ParityReceiptError(
            f"[parity_gate] refusing to bank {path.name}: it is a .npy "
            "that cannot be read (truncated or corrupt), so its parity "
            "status is unknowable and it is not a sidecar to pass "
            f"through. sha256 domain: raw array bytes. Cause: {exc}"
        ) from exc
    if getattr(arr, "ndim", 0) != 1 or arr.size == 0:
        return None
    if arr.dtype.kind == "f":
        raise ParityReceiptError(
            f"[parity_gate] refusing to bank {path.name}: a 1-D float "
            "array is never a legal action tape, and refusing loudly is "
            "the only way a corrupted or mislabeled .npy cannot slip "
            "past the gate as if it were metadata.")
    if arr.dtype.kind not in ("u", "i"):
        return None
    return hashlib.sha256(arr.tobytes()).hexdigest(), int(arr.size)


def tape_lineage_frame_mode(tape_path: Path) -> str:
    """The frame mode a solver tape's own sidecar records.

    ``sol_NNN.actions.npy`` sits next to ``sol_NNN.json``
    (``src/training/tape_replay.py::solution_paths``), and the sidecar's
    ``hw_provenance`` names the machine the search ran on. No sidecar,
    or a sidecar without the field, is ``fixed_29781`` by definition. A
    sidecar that names ``frame_anchor`` without the field raises
    ``FrameModeError``: it is an unlabelled anchored tape and must not
    bank as fixed. An unreadable sidecar raises ``ParityReceiptError``,
    because a tape whose lineage cannot be read cannot be banked."""
    p = Path(tape_path)
    if not p.name.endswith(".actions.npy"):
        return DEFAULT_FRAME_MODE
    side = p.with_name(p.name[:-len(".actions.npy")] + ".json")
    if not side.exists():
        return DEFAULT_FRAME_MODE
    try:
        rec = json.loads(side.read_text())
    except (OSError, ValueError) as exc:
        raise ParityReceiptError(
            f"[parity_gate] refusing to bank {p.name}: its sidecar {side} "
            f"does not parse ({exc}), so the tape's frame mode is "
            f"unknown.") from exc
    if not isinstance(rec, dict):
        return DEFAULT_FRAME_MODE
    prov = rec.get("hw_provenance")
    return recorded_frame_mode(prov if isinstance(prov, dict) else rec,
                               label=str(side))


def require_parity_receipt(tape_sha: str, frames: int, *,
                           label: str = "tape",
                           rom_sha256: Optional[str] = None,
                           extra_roots: Optional[Sequence[Path]] = None,
                           frame_mode: Optional[str] = None) -> dict:
    """Return the full-length parity receipt for ``tape_sha``, or raise.

    ``frames`` is the tape's length IN REAL FRAMES (actions x
    frame_skip). ``frame_mode`` is the mode the tape's own lineage
    records; ``None`` means the caller has no record, which is
    ``fixed_29781`` by definition. A receipt satisfies the gate only
    when all of:

      * its ``tape_sha256`` equals ``tape_sha`` -- a forged receipt
        pointing at some other tape is refused here, and the refusal
        names both hashes;
      * its ``frame_mode`` (absent reads ``fixed_29781``) equals the
        tape's -- a replay on the other frame length is refused by
        name, since the tape's masks were searched against one input
        point and the other machine reads them on different frames;
      * its ``frames_compared`` is at least ``frames`` -- the two
        existing partial receipts (12,000 and 6,964 frames) are refused
        by this clause, which is the whole point of the word
        "full-length";
      * ``parity_held`` is true;
      * every field in ``REQUIRED_FIELDS`` is present;
      * when ``rom_sha256`` is given, its ``rom_sha256`` equals the ROM
        being banked for. The tape hash is over the action array, not
        the replay, so without this clause a receipt produced against
        ROM B banks a tape destined for ROM A.

    ``rom_sha256=None`` (a caller that genuinely cannot know the ROM)
    does NOT pass silently: the returned receipt carries
    ``gate_rom_check: "degraded ..."`` so the unchecked ROM is visible
    to every later reader of the verdict. A verified receipt carries
    ``gate_rom_check: "verified"``.

    ``frames_compared`` is compared with ``>=`` rather than ``==``
    because the reference tape is phase-extended: `mesen_parity.py`
    feeds Mesen the tape plus its input-phase no-ops, so a run of a
    124,808-frame tape legitimately compares 124,808 frames and never
    fewer. Anything short is a partial run.
    """
    if not tape_sha:
        raise ParityReceiptError(
            f"[parity_gate] refusing to bank {label}: no tape sha256 was "
            "computed, so no receipt can be matched against it.")
    want_mode = DEFAULT_FRAME_MODE if frame_mode is None else str(frame_mode)
    if want_mode not in FRAME_MODES:
        raise FrameModeError(
            f"[parity_gate] {label}: frame_mode {want_mode!r} is not one "
            f"of {FRAME_MODES}")
    frames = int(frames)
    rom_sha = (str(rom_sha256).strip().lower()
               if rom_sha256 is not None else None)
    near_misses = []
    for path, rec in iter_receipts(extra_roots):
        if rec.get("tape_sha256") != tape_sha:
            continue
        missing = [f for f in REQUIRED_FIELDS if f not in rec]
        if missing:
            near_misses.append(
                f"{path}: matches the tape sha but is missing "
                f"{', '.join(missing)}")
            continue
        try:
            have_mode = recorded_frame_mode(rec, label=str(path))
        except FrameModeError as exc:
            near_misses.append(f"{path}: {exc}")
            continue
        if have_mode != want_mode:
            near_misses.append(
                f"{path}: FRAME MODE MISMATCH, the receipt's replay stepped "
                f"nes_core in {have_mode} but the tape's recorded lineage is "
                f"{want_mode}; a replay on the other frame length is not "
                f"evidence for this tape")
            continue
        compared = int(rec.get("frames_compared") or 0)
        if compared < frames:
            near_misses.append(
                f"{path}: PARTIAL, frames_compared={compared} < "
                f"{frames} frames of tape")
            continue
        if not rec.get("parity_held"):
            near_misses.append(
                f"{path}: full length but parity_held is false")
            continue
        rec_rom = str(rec.get("rom_sha256") or "").strip().lower()
        if rom_sha is not None and rec_rom != rom_sha:
            near_misses.append(
                f"{path}: ROM MISMATCH, receipt ran rom_sha256 "
                f"{rec_rom[:16] or '<empty>'}... but this tape is being "
                f"banked for {rom_sha[:16]}...")
            continue
        # Copy, never mutate: the parsed receipt is the operator's
        # artifact on disk, and the verdict below is the GATE's, not
        # the parity run's.
        verdict = dict(rec)
        if rom_sha is not None:
            verdict["gate_rom_check"] = "verified"
        else:
            verdict["gate_rom_check"] = (
                "degraded: the gate was not given the sha256 of the ROM "
                "being banked for, so the receipt's rom_sha256 was NOT "
                "cross-checked")
        return verdict

    detail = ("\n  " + "\n  ".join(near_misses)) if near_misses else ""
    searched = ", ".join(str(r) for r in receipt_roots(extra_roots))
    raise ParityReceiptError(
        f"[parity_gate] refusing to bank {label}: no full-length Mesen "
        f"parity receipt for tape sha256 {tape_sha} covering all "
        f"{frames} frames in frame_mode {want_mode}.{detail}\n"
        f"  searched: {searched}\n"
        f"  produce one with: python scripts/mesen_parity.py --tape "
        f"<tape.npy> --rom <rom.nes> --out "
        f"docs/receipts/parity/<name>/")


def gate_bank_files(paths: Sequence[Path], *, frame_skip: int = 1,
                    label: str = "solution",
                    rom_sha256: Optional[str] = None,
                    extra_roots: Optional[Sequence[Path]] = None,
                    frame_mode: Optional[str] = None) -> list:
    """Run the gate over every file about to be banked and return the
    tapes it cleared, as ``(path, sha, frames)``.

    ``rom_sha256`` is threaded to ``require_parity_receipt``: a receipt
    recorded against a different ROM than the one being banked for is
    refused, and ``None`` degrades the verdict (recorded on the returned
    receipt) rather than skipping the check silently.

    Non-tape files (a solver's ``sol_*.json`` sidecar, a log, a state
    blob) carry no replayable tape and pass through untouched -- the
    gate is about tapes, and pretending a metadata file needs a parity
    receipt would make the refusal meaningless. Every ``.npy`` holding a
    1-D integer array IS a tape and must have its receipt, and a
    ``.npy`` that cannot be read at all is refused loudly (see
    ``tape_identity``): a truncated tape is exactly the artifact most
    in need of a refusal, never a pass.

    ``frame_mode`` is the tapes' lineage mode when the caller knows it.
    When it is ``None`` each tape's own sidecar is read
    (``tape_lineage_frame_mode``), so a solver's ``solutions/`` bank
    gets the rule without its caller changing; a tape whose sidecar
    cannot be read as a mode refuses with the reason named.
    """
    cleared = []
    for p in paths:
        ident = tape_identity(Path(p))
        if ident is None:
            continue
        sha, actions = ident
        frames = actions * max(1, int(frame_skip))
        mode = frame_mode
        if mode is None:
            try:
                mode = tape_lineage_frame_mode(Path(p))
            except FrameModeError as exc:
                raise ParityReceiptError(
                    f"[parity_gate] refusing to bank {label} {Path(p).name}: "
                    f"{exc}") from exc
        require_parity_receipt(sha, frames,
                               label=f"{label} {Path(p).name}",
                               rom_sha256=rom_sha256,
                               extra_roots=extra_roots,
                               frame_mode=mode)
        cleared.append((str(p), sha, frames))
    return cleared
