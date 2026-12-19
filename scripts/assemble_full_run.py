"""Assemble and verify the complete power-on -> princess run of SMB.

Stitches the clean-chain solutions (runs/ge_chain_final_a: 1-1..4-3,
runs/ge_chain_final_b: 4-4..8-3, + the 8-4 finale) into ONE controller tape
of per-step button masks, starting from an actual cold boot (reset, title,
START) with zero state loads anywhere. Replays the tape end-to-end on a
fresh pool, verifying every level boundary (world/level bytes) and the
finale (operating mode 2, the THANK YOU MARIO screen), and writes:

  runs/full_run/full_tape.npy      -- uint8 button mask per frame-skip step
  runs/full_run/receipts.json      -- per-level boundary step + wd + verify
  runs/full_run/final_frame.png    -- the ending screen from THIS replay

Transition contract (mirrors go_explore_chain.extract_next_entrance): each
level's solution actions are consumed only UP TO the first wd-change step,
then a settle — SETTLE_NOOPS no-ops, then no-ops held until wd is stable
for STABLE_FOR consecutive steps (capped at SETTLE_CAP) — then one
convention no-op before the next level's actions (go_explore_solve steps
one no-op after rooting). The 8-4 finale runs its full trace (the ending
never changes wd) plus a tail of no-ops so the princess scene plays out
on tape.

Optional: --video renders the verified tape to an mp4 via ffmpeg.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from nes_core import Pool  # noqa: E402
from src.training.profile_utils import action_space_to_bitmasks  # noqa: E402
from src.utils import parity_gate  # noqa: E402
from src.utils.frame_mode import frame_mode_for  # noqa: E402

ROM = str(REPO / "roms/Super Mario Bros. (World).nes")
START_MASK = 0x08

# Boot prefix (mirrors the power_on_1-1.state creation exactly): one
# convention step, 60 title-wait no-ops, 3 START presses, 36 settle no-ops.
BOOT = [0] * 1 + [0] * 60 + [START_MASK] * 3 + [0] * 37  # byte-exact vs power_on_1-1.state

# Entrance-settle contract — matches go_explore_chain.extract_next_entrance's
# judge_transition defaults exactly (settle=8, stable_for=45,
# settle_cap=600). A flat SETTLE_NOOPS-step settle can snapshot
# mid-transition; holding for STABLE_FOR consecutive stable reads is what
# the entrance blobs this splice must line up with actually do.
SETTLE_NOOPS = 8
STABLE_FOR = 45
SETTLE_CAP = 600


def settle_to_stable_wd(step, settle=SETTLE_NOOPS, stable_for=STABLE_FOR,
                         settle_cap=SETTLE_CAP):
    """Run `settle` no-ops, then no-ops until (world, level) holds stable
    for `stable_for` consecutive steps (capped at `settle_cap`). Mirrors
    go_explore_chain.extract_next_entrance's settle exactly, so this
    splice lands on the same frame an extracted entrance blob would have
    been snapshotted on. Returns the final ram.

    2026-12-17 audit (S11): also sets `.stabilized` on this function --
    True only when stability was actually reached within the cap, False
    when the cap was exhausted first, in which case the returned ram is
    UNstabilized and the caller must say so in the receipt. (An
    attribute rather than a tuple return, so the existing
    `ram = settle_to_stable_wd(step)` call shape -- and the test that
    pins it -- stays valid.)"""
    ram = None
    for _ in range(settle):
        ram = step(0)
    key = (int(ram[0x75F]), int(ram[0x75C]))
    stable = 0
    for _ in range(settle_cap):
        if stable >= stable_for:
            break
        ram = step(0)
        k = (int(ram[0x75F]), int(ram[0x75C]))
        if k == key:
            stable += 1
        else:
            key, stable = k, 0
    settle_to_stable_wd.stabilized = stable >= stable_for
    return ram


def level_dirs():
    a = sorted(Path("runs/ge_chain_final_a").glob("lvl_*"))
    b = sorted(Path("runs/ge_chain_final_b").glob("lvl_*"))
    b = [d for d in b if "8-4" not in d.name or "retry" in d.name]
    dirs = a + [d for d in b if "retry" not in d.name] + \
        [Path("runs/ge_chain_final_b/lvl_16_8-4_retry")]
    out = []
    for d in dirs:
        sols = sorted(d.glob("solutions/sol_*.actions.npy"))
        if sols:
            out.append((d.name, sols[0]))
    return out


def recorded_profile(sol: Path) -> str | None:
    """The action_space profile `sol` was solved under, per its sidecar
    json, if recorded. Solver args live under `solver_args` on some
    sidecars and at top level on others (mirrors
    scripts/replay_sweep.py's `pick`); absent on legacy sidecars that
    predate this field."""
    j = Path(str(sol).replace(".actions.npy", ".json"))
    if not j.exists():
        return None
    rec = json.loads(j.read_text())
    return rec.get("profile") or (rec.get("solver_args") or {}).get("profile")


def check_recorded_profile(sol: Path, bm, profile: str) -> None:
    """Raise if `sol` was recorded solved under a different action_space
    profile than `profile` (the one `bm` was built from) whose bitmasks
    actually disagree with `bm`. Silent when no profile is recorded
    (legacy sidecars) or when the recorded profile's bitmasks agree —
    only a real mismatch can splice a wrong-but-plausible button tape."""
    rp = recorded_profile(sol)
    if rp is None or rp == profile:
        return
    rp_bm = action_space_to_bitmasks(
        yaml.safe_load(Path(rp).read_text())["action_space"])
    # 2026-12-17 audit (S10): explicit raise, not `assert` -- `python -O`
    # strips assert statements, and this gate is load-bearing. Raised as
    # AssertionError to keep the contract tests/test_assemble_full_run.py
    # pins (an explicit raise is not stripped by -O either way).
    if tuple(rp_bm) != tuple(bm):
        raise AssertionError(
            f"assemble_full_run: profile mismatch: {sol}: recorded solved "
            f"under profile {rp!r} whose action_space bitmasks {rp_bm} "
            f"disagree with this run's --profile {profile!r} bitmasks "
            f"{bm} -- decoding it through the wrong table would silently "
            f"splice a wrong-but-plausible button tape")


def check_recorded_frame_mode(sol: Path, frame_mode: str) -> None:
    """Raise if `sol` was solved in a different frame mode than the one
    this assembly replays in. A tape found under one env step length
    does not replay under the other (docs/receipts/mesen/
    fork_54536_2026-09-08.md section 5), so a splice across modes is a
    wrong-but-plausible button tape. A sidecar without the field, or no
    sidecar, is fixed_29781 by definition (every ge_chain_final_*
    solution predates the field and is one)."""
    have = parity_gate.tape_lineage_frame_mode(sol)
    assert have == frame_mode, (
        f"{sol}: solved in frame_mode {have} but this assembly replays in "
        f"{frame_mode}; a tape found under one frame length does not replay "
        f"under the other")


def receipts_document(*, fs: int, tape_len: int, sha: str, levels: list,
                      hw_flags: list) -> dict:
    """The receipts.json body. `frame_mode` is derived from the flag list
    the replay pool was configured with (the same list the set_hw_ loop
    in main applied before reset_all), never written by hand. A reader
    of an older receipts.json without the field gets fixed_29781 by
    definition (src/utils/frame_mode.py)."""
    return {
        "rom": "Super Mario Bros. (World).nes",
        "frame_skip": fs,
        "cold_boot": True, "state_loads": 0,
        "steps": tape_len, "frames": tape_len * fs,
        "duration_s": tape_len * fs / 60.0,
        "tape_sha256": sha,
        # The domain matters: sha256 over tape_arr.tobytes() (raw uint8
        # action bytes), NOT over the .npy file, whose ~128-byte header
        # makes a naive file hash differ. Recorded explicitly since
        # 2026-08-29, when the unstated domain read as an integrity
        # failure on an intact banked tape and froze a 127G archival
        # decision. tests/test_full_run_receipt_integrity.py is the
        # verification recipe.
        "tape_sha256_domain": "raw uint8 action bytes (arr.tobytes()), "
                              "not the .npy file",
        "hw_flags": list(hw_flags),
        "frame_mode": frame_mode_for(hw_flags),
        "levels": levels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="configs/smb_4_4_micro.yaml")
    ap.add_argument("--out", default="runs/full_run")
    ap.add_argument("--video", default=None, help="mp4 output path")
    ap.add_argument("--tail-noops", type=int, default=400)
    args = ap.parse_args()
    prof = yaml.safe_load(Path(args.profile).read_text())
    bm = action_space_to_bitmasks(prof["action_space"])
    fs = int(prof.get("frame_skip", 4))
    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)

    levels = level_dirs()
    print(f"[assemble] {len(levels)} level solutions on the chain")
    # 2026-12-17 audit (S10): explicit raise -- `python -O` strips asserts
    # and the level inventory is load-bearing.
    if len(levels) != 32:
        raise SystemExit(f"assemble_full_run: level inventory: expected "
                         f"32 levels, found {len(levels)}")

    # The profile's solve.hw_flags, applied before reset_all exactly as
    # scripts/go_explore_solve.py's apply_hw_flags does (reset_alignment
    # changes boot cycle accounting, so the order is load-bearing). The
    # flagship profile pins none, so the replay is bit-identical to the
    # pre-field one; the list is what frame_mode is derived from.
    hw_flags = [str(n) for n in
                ((prof.get("solve") or {}).get("hw_flags") or [])]
    pool = Pool(rom_path=ROM, num_workers=1, frame_skip=fs)
    for name in hw_flags:
        getattr(pool, f"set_hw_{name}")(True)
    frame_mode = frame_mode_for(hw_flags)
    pool.set_headless(args.video is None)
    pool.reset_all()                      # COLD BOOT — no state loads, ever

    tape: list[int] = []
    receipts = []
    video_proc = None
    if args.video:
        video_proc = subprocess.Popen(
            ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", "256x240", "-r", str(60 // fs), "-i", "-",
             "-vf", "scale=768:720:flags=neighbor",
             "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart",
             args.video],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=open("/tmp/ffmpeg_err.log", "w"))

    def step(mask: int):
        r = pool.step_all(np.array([mask], dtype=np.uint8))
        tape.append(mask)
        if video_proc is not None and r[0][0] is not None:
            video_proc.stdin.write(np.asarray(r[0][0]).astype(np.uint8).tobytes())
        return bytes(r[0][2])

    for m in BOOT:
        ram = step(m)
    wd = (int(ram[0x75F]), int(ram[0x75C]))
    print(f"[assemble] after boot: wd={wd}")
    # 2026-12-17 audit (S10): explicit raise -- `python -O` strips asserts
    # and the boot watchdog is load-bearing.
    if wd != (0, 0):
        raise SystemExit(f"assemble_full_run: boot watchdog: boot did "
                         f"not reach 1-1: {wd}")
    ram = step(0)                         # solver rooting convention no-op

    for name, sol in levels:
        check_recorded_profile(sol, bm, args.profile)
        check_recorded_frame_mode(sol, frame_mode)
        acts = np.load(sol).astype(int)
        start_wd = (int(ram[0x75F]), int(ram[0x75C]))
        is_finale = (start_wd == (7, 3))
        transitioned = False
        for a in acts:
            ram = step(bm[int(a)])
            wd = (int(ram[0x75F]), int(ram[0x75C]))
            if not is_finale and wd != start_wd:
                transitioned = True
                break
        if is_finale:
            for _ in range(args.tail_noops):
                ram = step(0)
            ok = int(ram[0x770]) == 2
            receipts.append({"level": name, "end_step": len(tape),
                             "verify": "opermode==2", "ok": bool(ok)})
            print(f"[assemble] {name}: FINALE opermode={int(ram[0x770])} "
                  f"{'VERIFIED' if ok else '*** FAILED ***'}")
            # 2026-12-17 audit (S10): explicit raise -- `python -O`
            # strips asserts and the finale check is load-bearing.
            if not ok:
                raise SystemExit("assemble_full_run: finale: did not "
                                 "reach the victory mode")
            break
        # 2026-12-17 audit (S10): explicit raise -- `python -O` strips
        # asserts and the on-chain transition check is load-bearing.
        if not transitioned:
            raise SystemExit(f"assemble_full_run: transition: {name}: "
                             f"solution did not transition on-chain")
        ram = settle_to_stable_wd(step)   # settle (mirrors entrance extraction)
        # 2026-12-17 audit (S11): record whether the settle actually
        # reached stability; an entrance spliced from an exhausted-cap
        # settle is not a stabilized one.
        if not settle_to_stable_wd.stabilized:
            print(f"[assemble] WARNING {name}: settle cap exhausted "
                  f"before stability; receipt records "
                  f"settle_stabilized=false", file=sys.stderr)
        receipts.append({"level": name, "end_step": len(tape),
                         "wd_after": [int(ram[0x75F]), int(ram[0x75C])],
                         "settle_stabilized":
                             bool(settle_to_stable_wd.stabilized),
                         "ok": True})
        print(f"[assemble] {name}: cleared -> wd={(int(ram[0x75F]), int(ram[0x75C]))} "
              f"@step {len(tape)}")
        ram = step(0)                     # convention no-op (solver rooting)

    if video_proc is not None:
        video_proc.stdin.close(); video_proc.wait()
    # final frame from THIS replay
    try:
        from PIL import Image
        r = pool.step_all(np.zeros(1, dtype=np.uint8))
        if r[0][0] is not None:
            Image.fromarray(np.asarray(r[0][0]).astype(np.uint8)).save(
                outdir / "final_frame.png")
    except Exception:
        pass
    pool.shutdown()

    tape_arr = np.array(tape, dtype=np.uint8)
    np.save(outdir / "full_tape.npy", tape_arr)
    sha = hashlib.sha256(tape_arr.tobytes()).hexdigest()

    # THE BANK GATE. `receipts.json` is what every later reader cites,
    # so it is the point where this tape stops being a replay and starts
    # being a claim. It is not written unless a FULL-LENGTH Mesen parity
    # receipt exists for this exact tape sha (src/utils/parity_gate.py).
    # The tape itself is saved above, before the gate, on purpose: the
    # receipt cannot be produced without the tape, so the refusal path
    # has to leave the operator something to run parity ON. Re-run this
    # script after the parity run and the same deterministic tape passes.
    try:
        parity = parity_gate.require_parity_receipt(
            sha, len(tape) * fs, label="the full-run tape",
            frame_mode=frame_mode,
            # The tape hash covers the actions, not the cartridge, so the
            # gate also pins which ROM the receipt ran on.
            rom_sha256=hashlib.sha256(Path(ROM).read_bytes()).hexdigest())
    except parity_gate.ParityReceiptError as exc:
        (outdir / "PARITY_REQUIRED.json").write_text(json.dumps({
            "tape": str(outdir / "full_tape.npy"),
            "tape_sha256": sha,
            "tape_sha256_domain": ("raw uint8 action bytes "
                                   "(arr.tobytes()), not the .npy file"),
            "steps": len(tape), "frames": len(tape) * fs,
            "hw_flags": hw_flags,
            "frame_mode": frame_mode,
            "refusal": str(exc),
            "next_command": [
                "python", "scripts/mesen_parity.py",
                "--tape", str(outdir / "full_tape.npy"),
                "--rom", ROM, "--frame-skip", str(fs),
                "--one-byte-per-action",
                "--hw-flags", ",".join(hw_flags) or "none",
                "--out", "docs/receipts/parity/<name>/"],
        }, indent=2))
        print(f"[assemble] REFUSED to write receipts.json:\n{exc}")
        raise SystemExit(3)
    print(f"[assemble] parity receipt OK: "
          f"{parity['frames_compared']} frames compared on Mesen")

    (outdir / "receipts.json").write_text(json.dumps(receipts_document(
        fs=fs, tape_len=len(tape), sha=sha, levels=receipts,
        hw_flags=hw_flags), indent=2))
    print(f"[assemble] COMPLETE: {len(tape)} steps ({len(tape)*fs/60.0:.0f}s "
          f"of gameplay), tape sha256 {sha[:16]}…")


if __name__ == "__main__":
    main()
