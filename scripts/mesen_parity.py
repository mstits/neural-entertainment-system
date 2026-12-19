"""Full-length Mesen 2 parity for a banked tape, and the receipt a bank
gate can check.

Takes a tape (`.npy` of uint8 action bytes, or a raw `.bin`) and a ROM,
replays the SAME tape on Mesen 2 and on nes_core, and writes
`<out>/parity_receipt.json`: the tape sha256 in the raw action-byte
domain, the ROM sha256, the frame count compared, per-boundary RAM
hashes from both sides, agreement counts, the exact Mesen command line,
and the sha256 of the Lua that drove Mesen.

WHY THIS SCRIPT EXISTS AS ONE COMMAND. The two sides carry different
phase corrections and `nes_core_ram_dump.py` refuses to apply both in
one run, so the documented recipe
(`docs/receipts/parity/smb_mesen_2026-09-01/MANIFEST.md`) is two
commands plus a hand-built Mesen tape plus a hand-written comparison.
Every step of that is a place to guess a convention. Guessing one of
them produced the withdrawn 2026-09-01 Bubble Bobble NOT HELD verdict
(`docs/receipts/parity/bubble_bobble_mesen_2026-09-01/RULING.md`): a
"divergence" that was the harness, not the emulator.

THE PHASE IS SWEPT, NEVER ASSUMED. `--emit-phase` is optional. Without
it the script runs Mesen once per candidate phase over a short prefix,
scores each against the nes_core dump, and records the whole sweep table
in the receipt before running the winner at full length. That is the
check the Bubble Bobble ruling asks for ("the SMB fix was three separate
Mesen runs with three shifted tapes"), made automatic. Passing
`--emit-phase` pins a phase and the receipt records that it was pinned,
so a reader can tell a measured phase from a declared one.

TAPE DOMAIN. A solve lineage at `frame_skip=N` stores ONE byte per
ACTION. The Mesen Lua polls once per real frame and can only consume one
byte per real frame. `--one-byte-per-action --frame-skip N` expands the
tape N-fold for the reference side; `frames_compared` in the receipt is
always in real frames, and the tape sha256 is always over the ORIGINAL
action bytes, the domain `docs/receipts/full_run/VERIFY.md` pins and the
gate compares.

NO SHARED /tmp. `scripts/tracing/mesen_cv_tape_dump.lua` hard-codes
three /tmp paths and the caller hard-codes `--timeout=90`. Two runs on
one machine then silently trample each other, and a full-length tape at
Mesen's measured throughput needs minutes, not 90 s. This script
instantiates the Lua into `<out>/` with per-run paths and derives the
timeout from the frame count.

Usage:

    python scripts/mesen_parity.py \
        --tape docs/receipts/full_run/full_tape.npy \
        --rom "roms/Super Mario Bros. (World).nes" \
        --frame-skip 4 --one-byte-per-action \
        --boundaries docs/receipts/full_run/receipts.json \
        --out docs/receipts/parity/smb_full_2026-09-03
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.tracing.nes_core_ram_dump import materialize_tape  # noqa: E402
from src.utils.frame_mode import frame_mode_for, recorded_frame_mode  # noqa: E402

RAM_BYTES = 2048
DEFAULT_MESEN = "/Applications/Mesen.app/Contents/MacOS/Mesen"
SOURCE_LUA = REPO / "scripts" / "tracing" / "mesen_cv_tape_dump.lua"

# Candidate input phases when --emit-phase is not pinned. 2 is the
# env.reset() lineage the SMB manifest measured, 1 the
# reset_no_advance() lineage; 0 and 3 are in the sweep so a winning 2 is
# a measurement and not a cherry-pick.
PHASE_CANDIDATES = (0, 1, 2, 3)
# Row offsets tried against each phase. The two harnesses disagree by a
# frame on WHERE in the frame they read RAM (nes_core dumps after
# `step`, the Lua on `endFrame` after `inputPolled`), so the row that
# matches is not always the row with the same index.
ROW_OFFSETS = (-2, -1, 0, 1, 2)
# Prefix length, in real frames, the phase sweep is scored on. Long
# enough to cross SMB's title screen and the first level transition,
# short enough that four Mesen runs cost under a minute.
SWEEP_PREFIX_FRAMES = 4000

# Gameplay bytes checked at every level boundary. SMB's world/level
# pair and operating mode are the bytes assemble_full_run.py itself
# verifies each boundary on (scripts/assemble_full_run.py:191, :201).
SMB_GAMEPLAY_BYTES = {"world": 0x75F, "level": 0x75C,
                      "opermode": 0x770, "lives": 0x75A}


def scrub(obj, repo: Path = REPO):
    """Every path in a committed receipt, rendered without machine
    detail: the repo root becomes ``<repo>`` and the user's home ``~``.

    The receipt is a committed artifact and a receipt naming
    ``/Volumes/<somebody's disk>/...`` is both noise and a leak of where
    the run happened. The command line stays EXACT in the run log next
    to it, which is not committed; what is committed is the same command
    with one documented substitution, so a reader can reproduce it by
    putting their own repo root back."""
    home = str(Path.home())
    if isinstance(obj, str):
        return obj.replace(str(repo), "<repo>").replace(home, "~")
    if isinstance(obj, list):
        return [scrub(v, repo) for v in obj]
    if isinstance(obj, dict):
        return {k: scrub(v, repo) for k, v in obj.items()}
    return obj


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_tape(path: Path) -> np.ndarray:
    """The tape as uint8 ACTION bytes. `.npy` is loaded through numpy so
    the sha256 lands in the raw-action-byte domain
    (`docs/receipts/full_run/VERIFY.md`: hashing the .npy FILE gives a
    different digest on an intact artifact, and that misread froze a
    127G archival decision on 2026-08-29)."""
    if path.suffix == ".npy":
        arr = np.load(path)
    else:
        arr = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    arr = np.ascontiguousarray(arr).astype(np.uint8, copy=False)
    if arr.ndim != 1:
        raise SystemExit(f"[mesen_parity] tape {path} is not 1-D: "
                         f"shape {arr.shape}")
    return arr


def expand_to_frames(actions: np.ndarray, frame_skip: int,
                     one_byte_per_action: bool) -> np.ndarray:
    """One byte per REAL frame, which is the only thing the Mesen Lua can
    consume. A lineage tape at `frame_skip=N` holds one byte per action
    and is repeated N times; a tape already in frame domain is returned
    unchanged. Mixing the two silently drops or duplicates frames, so
    `--frame-skip >1` without `--one-byte-per-action` is refused in
    `validate_args`, exactly as `nes_core_ram_dump.py` refuses it."""
    if not one_byte_per_action or frame_skip == 1:
        return actions
    return np.repeat(actions, frame_skip)


def derive_timeout(frames: int, fps: float = 250.0,
                   floor_s: int = 60) -> int:
    """Mesen's `--timeout` in seconds, from the frame count and a
    conservative measured throughput, never the hard-coded 90 the
    Bubble Bobble run used. A full SMB tape is 124,808 frames: at the
    ~350 fps this machine measures, 90 s cuts the run off at a quarter
    of the tape and the dump is short rather than wrong, which is the
    harder failure to notice."""
    return max(floor_s, int(frames / fps * 2.0) + floor_s)


def instantiate_lua(out: Path, tape_path: Path, dump_path: Path,
                    status_path: Path) -> Path:
    """`mesen_cv_tape_dump.lua` with its three hard-coded /tmp paths
    replaced by per-run paths under `out`. The body is otherwise
    byte-identical, and both sha256s go in the receipt so a reader can
    diff the copy against the source."""
    src = SOURCE_LUA.read_text()
    subs = {
        r'local TAPE_PATH = ".*"': f'local TAPE_PATH = "{tape_path}"',
        r'local DUMP_PATH = ".*"': f'local DUMP_PATH = "{dump_path}"',
        r'local STATUS_PATH = ".*"': f'local STATUS_PATH = "{status_path}"',
    }
    body = src
    for pat, rep in subs.items():
        body, n = re.subn(pat, rep, body, count=1)
        if n != 1:
            raise SystemExit(
                f"[mesen_parity] could not parameterise {SOURCE_LUA}: "
                f"pattern {pat!r} matched {n} times, expected 1. The Lua "
                "changed shape; fix this substitution rather than "
                "shipping a run that writes to /tmp.")
    dest = out / "mesen_tape_dump.lua"
    dest.write_text(body)
    return dest


def run_mesen(mesen: str, rom: Path, tape_bytes: bytes,
              out: Path, tag: str, timeout_s: int) -> dict:
    """One Mesen replay. Returns the run record that goes in the receipt
    (command line, wall time, dump path and hash, status file text)."""
    tape_path = out / f"mesen_tape_{tag}.bin"
    dump_path = out / f"mesen_ram_{tag}.bin"
    status_path = out / f"mesen_status_{tag}.txt"
    for p in (dump_path, status_path):
        if p.exists():
            p.unlink()
    tape_path.write_bytes(tape_bytes)
    lua_run = instantiate_lua(out, tape_path, dump_path, status_path)
    if tag != "final":
        lua_run = lua_run.rename(out / f"mesen_tape_dump_{tag}.lua")
    cmd = [mesen, "--testRunner", "--noaudio", "--novideo", "--noinput",
           str(lua_run), str(rom), f"--timeout={timeout_s}"]
    t0 = time.time()
    # No `nice`/`env`/`time`/`xargs` wrapper: SIP purges DYLD_* across
    # such an exec and the loader aborts before main.
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=timeout_s + 120)
    wall = time.time() - t0
    expected = len(tape_bytes) * RAM_BYTES
    got = dump_path.stat().st_size if dump_path.exists() else 0
    if got != expected:
        tail = (proc.stdout or "")[-2000:] + (proc.stderr or "")[-2000:]
        raise SystemExit(
            f"[mesen_parity] Mesen dump {dump_path} is {got} bytes, "
            f"expected {expected} ({len(tape_bytes)} frames x {RAM_BYTES}). "
            f"Mesen exited {proc.returncode} after {wall:.1f}s with "
            f"timeout={timeout_s}. Tail:\n{tail}")
    (out / f"mesen_run_{tag}.log").write_text(
        f"$ {' '.join(cmd)}\nexit {proc.returncode}  wall {wall:.2f}s\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}\n")
    return {"tag": tag, "cmd": cmd, "exit_code": proc.returncode,
            "wall_s": round(wall, 2), "timeout_s": timeout_s,
            "frames": len(tape_bytes),
            "tape_sha256": sha256_bytes(tape_bytes),
            "dump": str(dump_path), "dump_sha256": sha256_file(dump_path),
            "lua": str(lua_run), "lua_sha256": sha256_file(lua_run),
            "status": (status_path.read_text().strip()
                       if status_path.exists() else "")}


def nes_core_dump(rom: Path, frame_tape: np.ndarray, out_path: Path,
                  hw_flags: list, load_state: Path | None) -> dict:
    """The nes_core side, at `frame_skip=1`, one row per frame.

    Deliberately NOT the lineage's native `frame_skip=N`: the reference
    side can only be fed one byte per real frame, so both sides must be
    stepped in frame domain for the comparison to mean anything.
    `verify_lineage` is what proves that expansion reproduces the
    lineage, and it runs before any Mesen time is spent.

    Tape byte 0 is the root frame (dumped as row 0, never stepped),
    the `nes_core_cv_ram_dump.py` convention `nes_core_ram_dump.py`
    inherits."""
    import nes_core
    env = nes_core.NESEnvironment(rom_path=str(rom), frame_skip=1)
    for name in hw_flags:
        getattr(env, f"set_hw_{name}")(True)
    if load_state is not None:
        env.reset()
        env.load_state(load_state.read_bytes())
    else:
        # The banked full-run lineage is Pool.reset_all(), which cold
        # resets and advances one frame (nes_core/src/pool.rs:172-207),
        # the same contract as env.reset().
        env.reset()
    t0 = time.time()
    with open(out_path, "wb") as f:
        f.write(bytes(env.get_ram_range(0, RAM_BYTES)))
        for byte in frame_tape.tolist():
            env.step(int(byte))
            f.write(bytes(env.get_ram_range(0, RAM_BYTES)))
    return {"rows": int(frame_tape.size) + 1, "out": str(out_path),
            "wall_s": round(time.time() - t0, 2),
            "frame_skip": 1, "hw_flags": hw_flags,
            # Derived from the list the set_hw_ loop above applied, so
            # the dump record names the frame length the env stepped.
            "frame_mode": frame_mode_for(hw_flags),
            "sha256": sha256_file(out_path)}


def tape_lineage_frame_mode(boundaries_doc, label: str = "--boundaries"):
    """The frame mode the tape's own lineage record claims, or None when
    no lineage record was given. `--boundaries` is the run's
    receipts.json; a record without the field is fixed_29781 by
    definition (src/utils/frame_mode.py), and one that names
    frame_anchor without the field raises rather than read as fixed."""
    if boundaries_doc is None:
        return None
    return recorded_frame_mode(boundaries_doc, label=label)


def verify_lineage(rom: Path, actions: np.ndarray, frame_tape: np.ndarray,
                   frame_skip: int, boundaries: list, hw_flags: list) -> dict:
    """Prove the expanded tape reproduces its own lineage BEFORE Mesen
    sees it.

    The `frame_skip=1` expansion is replayed and its RAM at each level
    boundary is compared against the native `frame_skip=N` replay of the
    original action tape. A tape that does not reproduce its own lineage
    cannot say anything about a second emulator, and skipping this ten
    second check is what produced the withdrawn Bubble Bobble verdict
    (`.../bubble_bobble_mesen_2026-09-01/RULING.md`, receipt 3)."""
    import nes_core
    fs_n = nes_core.NESEnvironment(rom_path=str(rom), frame_skip=frame_skip)
    for name in hw_flags:
        getattr(fs_n, f"set_hw_{name}")(True)
    fs_n.reset()
    fs_1 = nes_core.NESEnvironment(rom_path=str(rom), frame_skip=1)
    for name in hw_flags:
        getattr(fs_1, f"set_hw_{name}")(True)
    fs_1.reset()

    want = {int(b) for b in boundaries} or {int(actions.size)}
    rows = []
    frame_i = 0
    for i, a in enumerate(actions.tolist(), start=1):
        fs_n.step(int(a))
        for _ in range(frame_skip):
            fs_1.step(int(frame_tape[frame_i]))
            frame_i += 1
        if i in want:
            ram_n = bytes(fs_n.get_ram_range(0, RAM_BYTES))
            ram_1 = bytes(fs_1.get_ram_range(0, RAM_BYTES))
            rows.append({"step": i, "frame": frame_i,
                         "diff_bytes": sum(x != y for x, y in
                                           zip(ram_n, ram_1)),
                         "sha256_fs%d" % frame_skip: sha256_bytes(ram_n),
                         "sha256_fs1": sha256_bytes(ram_1)})
    return {"boundaries_checked": len(rows),
            "byte_exact": all(r["diff_bytes"] == 0 for r in rows),
            "rows": rows}


def score_alignment(ours: np.memmap, theirs: np.memmap, offset: int,
                    n: int) -> dict:
    """Median / p90 / max differing RAM bytes per frame when Mesen row
    `i + offset` is compared against nes_core row `i`, over the first
    `n` comparable rows. Lower is better; the winner is the alignment
    the receipt records."""
    lo = max(0, -offset)
    hi = min(ours.shape[0], theirs.shape[0] - offset, lo + n)
    if hi <= lo:
        return {"offset": offset, "rows": 0, "median": RAM_BYTES,
                "p90": RAM_BYTES, "max": RAM_BYTES, "exact_rows": 0}
    a = ours[lo:hi]
    b = theirs[lo + offset:hi + offset]
    diffs = np.count_nonzero(a != b, axis=1)
    return {"offset": offset, "rows": int(hi - lo),
            "median": float(np.median(diffs)),
            "p90": float(np.percentile(diffs, 90)),
            "max": int(diffs.max()),
            "exact_rows": int((diffs == 0).sum())}


def open_rows(path: Path) -> np.memmap:
    size = path.stat().st_size
    if size % RAM_BYTES:
        raise SystemExit(f"[mesen_parity] {path} is {size} bytes, not a "
                         f"whole number of {RAM_BYTES}-byte rows")
    return np.memmap(path, dtype=np.uint8, mode="r",
                     shape=(size // RAM_BYTES, RAM_BYTES))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tape", required=True,
                    help=".npy of uint8 action bytes, or a raw .bin")
    ap.add_argument("--rom", required=True)
    ap.add_argument("--out", required=True,
                    help="receipt directory; created if absent")
    ap.add_argument("--frame-skip", type=int, default=1,
                    help="the lineage's frame_skip (default 1)")
    ap.add_argument("--one-byte-per-action", action="store_true",
                    help="the tape holds one byte per ACTION, not one "
                         "per real frame; required with --frame-skip >1")
    ap.add_argument("--emit-phase", type=int, default=None,
                    help="pin the input phase instead of sweeping it "
                         "(2 = env.reset() lineage, 1 = reset_no_advance)")
    ap.add_argument("--row-offset", type=int, default=None,
                    help="pin the dump row offset instead of sweeping it")
    ap.add_argument("--materialize", type=int, default=0,
                    help="no-op frames to insert (tape_replay.py:249)")
    ap.add_argument("--materialize-at", type=int, default=1,
                    help="tape-file offset the no-op block goes after")
    ap.add_argument("--hw-flags", default="",
                    help="comma list of hw flag names, or 'none'")
    ap.add_argument("--load-state", default=None,
                    help="root state blob instead of a cold boot")
    ap.add_argument("--boundaries", default=None,
                    help="receipts.json whose levels[].end_step give the "
                         "boundary steps hashed on both sides")
    ap.add_argument("--mesen", default=DEFAULT_MESEN)
    ap.add_argument("--timeout", type=int, default=None,
                    help="Mesen --timeout seconds (default: derived from "
                         "the frame count, never a fixed 90)")
    ap.add_argument("--sweep-prefix-frames", type=int,
                    default=SWEEP_PREFIX_FRAMES)
    ap.add_argument("--skip-lineage-check", action="store_true",
                    help="skip the fs=1-reproduces-fs=N proof (only for a "
                         "tape already in frame domain)")
    ap.add_argument("--keep-dumps", action="store_true",
                    help="keep the multi-hundred-MB raw RAM dumps")
    return ap


def validate_args(args) -> None:
    if args.frame_skip > 1 and not args.one_byte_per_action:
        raise SystemExit(
            "[mesen_parity] --frame-skip >1 requires "
            "--one-byte-per-action: a lineage tape at frame_skip N holds "
            "one byte per action, the Mesen Lua consumes one byte per "
            "real frame, and guessing between them drops or duplicates "
            "frames.")
    if args.frame_skip < 1:
        raise SystemExit("[mesen_parity] --frame-skip must be >= 1")
    if args.emit_phase is not None and args.emit_phase < 0:
        raise SystemExit("[mesen_parity] --emit-phase must be >= 0")
    if args.materialize and args.materialize_at == 0:
        raise SystemExit(
            "[mesen_parity] --materialize-at 0 puts the no-op block in "
            "front of the root frame; straight after it is 1.")


def main(argv: list | None = None) -> int:
    args = build_parser().parse_args(argv)
    validate_args(args)

    # Absolute, always. Mesen is launched as a separate process and its
    # cwd is its own business; a relative path baked into the generated
    # Lua makes `io.open` return nil, the callback errors, Mesen sits
    # until `--timeout` and exits 255 with a ZERO-byte dump. Measured
    # this session on `--out docs/receipts/parity/smb_full_2026-09-03`,
    # where the smoke run with an absolute --out had passed.
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rom = Path(args.rom).resolve()
    tape_path = Path(args.tape).resolve()

    actions = load_tape(tape_path)
    tape_sha = sha256_bytes(actions.tobytes())
    frame_tape = expand_to_frames(actions, args.frame_skip,
                                  args.one_byte_per_action)
    frames_total = int(frame_tape.size)

    hw_flags = [n.strip() for n in (args.hw_flags or "").split(",")
                if n.strip() and n.strip().lower() != "none"]
    load_state = Path(args.load_state) if args.load_state else None

    boundaries = []
    boundary_src = None
    doc = None
    if args.boundaries:
        boundary_src = Path(args.boundaries)
        doc = json.loads(boundary_src.read_text())
        boundaries = [int(lv["end_step"]) for lv in doc.get("levels", [])]

    # The frame length this run steps nes_core in, derived from the flag
    # list the set_hw_ loops apply, against the mode the tape's lineage
    # records. A run on the other machine is a legitimate diagnostic
    # (that is how docs/receipts/mesen/fork_54536_2026-09-08.md section
    # 5 was measured) but its receipt is not evidence for the tape, and
    # src/utils/parity_gate.py refuses it by name; say so up front.
    frame_mode = frame_mode_for(hw_flags)
    tape_frame_mode = tape_lineage_frame_mode(
        doc, label=str(boundary_src) if boundary_src else "--boundaries")
    if tape_frame_mode is not None and tape_frame_mode != frame_mode:
        print(f"[mesen_parity] WARNING: the tape's recorded lineage is "
              f"{tape_frame_mode} but this run steps nes_core in "
              f"{frame_mode} (hw_flags {hw_flags or '[]'}). The receipt "
              f"records both; the bank gate will refuse it for this tape.",
              flush=True)

    print(f"[mesen_parity] tape {tape_path} sha256 {tape_sha[:16]} "
          f"({actions.size} actions -> {frames_total} frames)", flush=True)

    lineage = None
    if not args.skip_lineage_check and args.frame_skip > 1:
        print("[mesen_parity] proving the expanded tape reproduces its "
              "own frame_skip=%d lineage..." % args.frame_skip, flush=True)
        lineage = verify_lineage(rom, actions, frame_tape, args.frame_skip,
                                 boundaries, hw_flags)
        print(f"[mesen_parity] lineage byte_exact={lineage['byte_exact']} "
              f"over {lineage['boundaries_checked']} boundaries", flush=True)
        if not lineage["byte_exact"]:
            raise SystemExit(
                "[mesen_parity] the frame-domain expansion does NOT "
                "reproduce the frame_skip=%d lineage byte-for-byte. A "
                "tape that cannot reproduce its own lineage says nothing "
                "about a second emulator; fix the expansion before "
                "spending Mesen time." % args.frame_skip)

    # Our side: root byte + every real frame, materialize applied, no
    # phase shift. One dump serves the sweep and the final comparison.
    ours_tape = materialize_tape(bytes([0]) + frame_tape.tobytes(),
                                 args.materialize, args.materialize_at)
    ours_path = out / "nes_core_ram.bin"
    print(f"[mesen_parity] nes_core side: {len(ours_tape)} rows", flush=True)
    ours_rec = nes_core_dump(rom, np.frombuffer(ours_tape[1:], dtype=np.uint8),
                             ours_path, hw_flags, load_state)
    print(f"[mesen_parity] nes_core done in {ours_rec['wall_s']}s", flush=True)
    ours = open_rows(ours_path)

    # Phase sweep. Every candidate gets its own Mesen run over the same
    # prefix; the receipt keeps the whole table so a winning phase is
    # visibly a measurement.
    sweep = []
    if args.emit_phase is None or args.row_offset is None:
        pre_n = min(args.sweep_prefix_frames, frames_total)
        pre_tape = ours_tape[:pre_n + 1]
        phases = ([args.emit_phase] if args.emit_phase is not None
                  else list(PHASE_CANDIDATES))
        for p in phases:
            fed = bytes([0]) * p + pre_tape
            rec = run_mesen(args.mesen, rom, fed, out,
                            f"sweep_p{p}", derive_timeout(len(fed)))
            theirs = open_rows(Path(rec["dump"]))
            offs = ([args.row_offset] if args.row_offset is not None
                    else list(ROW_OFFSETS))
            for off in offs:
                s = score_alignment(ours, theirs, off, pre_n)
                s["phase"] = p
                s["mesen_wall_s"] = rec["wall_s"]
                sweep.append(s)
                print(f"[mesen_parity] sweep phase={p} offset={off:+d} "
                      f"median={s['median']} p90={s['p90']} "
                      f"max={s['max']} exact={s['exact_rows']}", flush=True)
            del theirs
            if not args.keep_dumps:
                Path(rec["dump"]).unlink(missing_ok=True)
        # 2026-12-17 audit (S2): score_alignment returns rows=0 on an
        # empty overlap; min() over those could crown a zero-row
        # candidate as the "swept" winner. Score only candidates that
        # actually overlapped; if none did, fall through to the
        # non-swept default instead of recording a hollow measurement.
        scored = [s for s in sweep if s["rows"] > 0]
        if scored:
            best = min(scored, key=lambda s: (s["median"], s["p90"],
                                              s["max"]))
            phase, row_offset = best["phase"], best["offset"]
            phase_source = "swept"
        else:
            print("[mesen_parity] sweep measured zero overlapping rows "
                  "on every candidate; keeping default phase",
                  file=sys.stderr, flush=True)
            phase = (args.emit_phase if args.emit_phase is not None
                     else PHASE_CANDIDATES[0])
            row_offset = (args.row_offset if args.row_offset is not None
                          else 0)
            best = None
            phase_source = "default"
    else:
        phase, row_offset = args.emit_phase, args.row_offset
        best = None
        phase_source = "pinned"
    print(f"[mesen_parity] alignment {phase_source}: phase={phase} "
          f"row_offset={row_offset:+d}", flush=True)

    # Full-length reference run at the winning phase.
    fed_full = bytes([0]) * phase + ours_tape
    timeout_s = args.timeout or derive_timeout(len(fed_full))
    print(f"[mesen_parity] Mesen full run: {len(fed_full)} frames, "
          f"--timeout={timeout_s}", flush=True)
    final = run_mesen(args.mesen, rom, fed_full, out, "final",
                      timeout_s)
    print(f"[mesen_parity] Mesen full run done in {final['wall_s']}s",
          flush=True)
    theirs = open_rows(Path(final["dump"]))

    # Comparison over every row both sides have.
    lo = max(0, -row_offset)
    hi = min(ours.shape[0], theirs.shape[0] - row_offset)
    diffs = np.empty(hi - lo, dtype=np.int32)
    chunk = 4096
    for s in range(lo, hi, chunk):
        e = min(s + chunk, hi)
        diffs[s - lo:e - lo] = np.count_nonzero(
            ours[s:e] != theirs[s + row_offset:e + row_offset], axis=1)
    # One-frame tolerance, the SMB manifest's own reporting convention:
    # a byte counted as differing only if it differs at row i AND at
    # i-1 and i+1, so a scene reload committed one frame apart is not
    # counted 2048 times.
    tol = np.minimum(diffs, np.minimum(
        np.concatenate(([diffs[0]], diffs[:-1])),
        np.concatenate((diffs[1:], [diffs[-1]]))))

    # Is a NOT HELD verdict an alignment artifact? The sweep above is
    # scored on a 4,000-frame prefix, so re-score every row offset over
    # the WHOLE tape at the winning phase. If some other offset were the
    # real one, it would win here. This is the check whose absence
    # produced the withdrawn Bubble Bobble verdict, applied to the one
    # degree of freedom that survives the sweep.
    full_scan = [score_alignment(ours, theirs, off, ours.shape[0])
                 for off in ROW_OFFSETS]
    for s in full_scan:
        print(f"[mesen_parity] full-length offset {s['offset']:+d}: "
              f"median={s['median']} p90={s['p90']}", flush=True)

    gameplay = {}
    for name, addr in SMB_GAMEPLAY_BYTES.items():
        a = np.asarray(ours[lo:hi, addr])
        b = np.asarray(theirs[lo + row_offset:hi + row_offset, addr])
        eq = (a == b)
        # +-1 frame tolerance, matching the RAM convention above.
        eq_t = eq | np.concatenate(([False], eq[:-1])) \
                 | np.concatenate((eq[1:], [False]))
        gameplay[name] = {"addr": f"${addr:04X}",
                          "agree": int(eq.sum()),
                          "agree_1frame_tol": int(eq_t.sum()),
                          "of": int(hi - lo)}

    # WHERE it forks, not just that it does. A verdict of NOT HELD is
    # only usable if it names a frame: a fork at frame 1 is a phase or
    # materialize mistake (the withdrawn Bubble Bobble shape), a fork
    # tens of thousands of frames in, after the two sides have agreed on
    # every gameplay byte, is the open-loop brittleness the repo already
    # documents for unanchored frame slicing. `sustained` skips the
    # one-frame flicker where the two cores commit a scene reload a
    # frame apart: a fork counts only once the bytes stay apart.
    divergence = {}
    for name, addr in SMB_GAMEPLAY_BYTES.items():
        a = np.asarray(ours[lo:hi, addr])
        b = np.asarray(theirs[lo + row_offset:hi + row_offset, addr])
        ne = np.flatnonzero(a != b)
        rec_d = {"first_differing_frame": None, "sustained_from_frame": None}
        if ne.size:
            rec_d["first_differing_frame"] = int(ne[0])
            run_len = 600  # 10 s at 60 Hz
            for idx in ne:
                if idx + run_len <= a.size and (a[idx:idx + run_len]
                                                != b[idx:idx + run_len]).all():
                    rec_d["sustained_from_frame"] = int(idx)
                    rec_d["nes_core"] = int(a[idx])
                    rec_d["mesen"] = int(b[idx])
                    break
        divergence[name] = rec_d
        print(f"[mesen_parity] divergence {name}: {rec_d}", flush=True)

    # Per-boundary hashes, the receipt's per-level-boundary evidence.
    boundary_rows = []
    for lv, step in zip(json.loads(boundary_src.read_text())["levels"]
                        if boundary_src else [], boundaries):
        # 2026-12-18: the banked smb_full_2026-09-03 receipt
        # (docs/receipts/parity/smb_full_2026-09-03/) predates both the S1
        # materialize-offset correction below and the S2 zero-row sweep
        # guard -- it was produced with the pre-S1 row indexing. Reproducing
        # it requires matching that era's flags: under `--materialize`,
        # boundary rows shift by the materialize offset, so this tool will
        # index different rows than the receipt records.
        # ours row index: root row is 0, so frame f lands in row f+1 --
        # the boundary row is the one after stepping frame
        # `step*frame_skip - 1`, which sits at tape offset `step*frame_skip`.
        # 2026-12-17 audit (S1): `--materialize` inserts `materialize` NOOP
        # rows after tape offset `materialize_at`
        # (nes_core_ram_dump.materialize_tape), so that tape offset is
        # post-insertion -- shifted by `materialize` rows in this dump --
        # iff `step*frame_skip >= materialize_at`.
        row = step * args.frame_skip + (
            args.materialize if step * args.frame_skip >= args.materialize_at
            else 0)
        if not (lo <= row < hi):
            continue
        o = bytes(ours[row])
        t = bytes(theirs[row + row_offset])
        boundary_rows.append({
            "level": lv.get("level"), "end_step": step, "ours_row": row,
            "mesen_row": row + row_offset,
            "nes_core_ram_sha256": sha256_bytes(o),
            "mesen_ram_sha256": sha256_bytes(t),
            "ram_diff_bytes": int(diffs[row - lo]),
            "gameplay": {n: {"nes_core": o[a], "mesen": t[a],
                             "agree": bool(o[a] == t[a])}
                         for n, a in SMB_GAMEPLAY_BYTES.items()},
        })
    boundaries_agree = sum(
        1 for b in boundary_rows
        if all(g["agree"] for g in b["gameplay"].values()))

    held = (bool(boundary_rows)
            and boundaries_agree == len(boundary_rows)
            and gameplay.get("lives", {}).get("agree_1frame_tol", 0)
                == int(hi - lo))

    receipt = {
        "schema": "mesen_parity_receipt/1",
        "produced_by": "scripts/mesen_parity.py",
        "produced_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                         time.gmtime()),
        "tape": str(tape_path),
        "tape_sha256": tape_sha,
        "tape_sha256_domain": ("raw uint8 action bytes (arr.tobytes()), "
                               "not the .npy file"),
        "tape_actions": int(actions.size),
        "rom": str(rom), "rom_sha256": sha256_file(rom),
        "frame_skip": args.frame_skip,
        "one_byte_per_action": bool(args.one_byte_per_action),
        "frames_compared": frames_total,
        "rows_compared": int(hi - lo),
        "materialize": args.materialize,
        "materialize_at": args.materialize_at,
        "hw_flags": hw_flags,
        "frame_mode": frame_mode,
        "tape_frame_mode": tape_frame_mode,
        "load_state": str(load_state) if load_state else None,
        "input_phase": phase,
        "input_phase_source": phase_source,
        "row_offset": row_offset,
        "phase_sweep": sweep,
        "lineage_check": lineage,
        "nes_core": ours_rec,
        "mesen_cmd": final["cmd"],
        "mesen_cmd_str": " ".join(final["cmd"]),
        "mesen_exit_code": final["exit_code"],
        "mesen_status": final["status"],
        "mesen_wall_s": final["wall_s"],
        "mesen_timeout_s": final["timeout_s"],
        "mesen_tape_sha256": final["tape_sha256"],
        "mesen_ram_dump_sha256": final["dump_sha256"],
        "lua_source": str(SOURCE_LUA),
        "lua_source_sha256": sha256_file(SOURCE_LUA),
        "lua_sha256": final["lua_sha256"],
        "ram_diff_exact": {
            "median": float(np.median(diffs)),
            "p90": float(np.percentile(diffs, 90)),
            "max": int(diffs.max()),
            "zero_rows": int((diffs == 0).sum())},
        "ram_diff_1frame_tol": {
            "median": float(np.median(tol)),
            "p90": float(np.percentile(tol, 90)),
            "max": int(tol.max()),
            "zero_rows": int((tol == 0).sum())},
        "gameplay_agreement": gameplay,
        "gameplay_divergence": divergence,
        "full_length_offset_scan": full_scan,
        "boundaries_source": str(boundary_src) if boundary_src else None,
        "boundaries_total": len(boundary_rows),
        "boundaries_agree": boundaries_agree,
        "boundaries": boundary_rows,
        "parity_held": bool(held),
        "parity_criterion": ("every level boundary agrees on world, level, "
                             "opermode and lives, and the lives byte agrees "
                             "on every compared frame under a one-frame "
                             "tolerance"),
        "scope": "CPU RAM $0000-$07FF only; no framebuffer comparison",
    }
    receipt["path_substitutions"] = {
        "<repo>": "the repository root this run was made from",
        "~": "the operating user's home directory"}
    (out / "parity_receipt.json").write_text(
        json.dumps(scrub(receipt), indent=2))

    del theirs, ours
    if not args.keep_dumps:
        Path(final["dump"]).unlink(missing_ok=True)
        ours_path.unlink(missing_ok=True)
        for p in out.glob("mesen_tape_sweep_*.bin"):
            p.unlink(missing_ok=True)
        (out / "mesen_tape_final.bin").unlink(missing_ok=True)

    print(f"[mesen_parity] {'HELD' if held else 'NOT HELD'}: "
          f"{boundaries_agree}/{len(boundary_rows)} boundaries agree, "
          f"{frames_total} frames compared -> "
          f"{out / 'parity_receipt.json'}", flush=True)
    return 0 if held else 2


if __name__ == "__main__":
    sys.exit(main())
