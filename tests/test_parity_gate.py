"""Gates on the bank gate: a tape may not enter a ledger without a
FULL-LENGTH Mesen parity receipt for its own sha256.

Three named cases, each revert-verified against the line it guards (the
revert and the observed failure are recorded in each test's docstring):

  * no receipt at all refuses, with the tape sha in the message;
  * a forged receipt refuses -- both forgeries, a receipt pointing at
    some other tape's sha and a receipt whose `frames_compared` falls
    short of the tape;
  * a matching, full-length, held receipt passes.

Plus the case the charter names explicitly: the two receipts that
already exist (Super Mario Bros at 12,000 frames, Bubble Bobble at
6,964) are PARTIAL and must be refused for the 124,808-frame full-run
tape, so "cross-checked against Mesen" cannot be read as coverage the
run does not have.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.forge.block import _bank_solutions  # noqa: E402
from src.utils import parity_gate  # noqa: E402
from src.utils.frame_mode import FIXED_29781, HW_ANCHOR  # noqa: E402
from src.utils.parity_gate import (  # noqa: E402
    ParityReceiptError, gate_bank_files, require_parity_receipt,
    tape_identity, tape_lineage_frame_mode,
)

# The committed flagship tape, and the frames a receipt must cover for
# it. Both read from the banked artifacts rather than typed in, so a
# re-assembled tape cannot silently drift away from this file.
FULL_RUN = REPO / "docs" / "receipts" / "full_run"


def write_tape(path: Path, n: int = 64, seed: int = 0) -> str:
    """A tape file plus its sha256 in the domain the gate uses:
    `sha256(arr.tobytes())`, never the .npy FILE (numpy's ~128-byte
    header makes a file hash differ on an intact artifact --
    docs/receipts/full_run/VERIFY.md)."""
    arr = (np.arange(n, dtype=np.uint8) + seed) % 200
    np.save(path, arr)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def write_receipt(root: Path, name: str, tape_sha: str, frames: int,
                  held: bool = True, **over) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    rec = {
        "schema": "mesen_parity_receipt/1",
        "tape_sha256": tape_sha,
        "frames_compared": frames,
        "rom_sha256": "0" * 64,
        "mesen_cmd": ["/Applications/Mesen.app/Contents/MacOS/Mesen",
                      "--testRunner", "--noaudio", "--novideo", "--noinput"],
        "lua_sha256": "1" * 64,
        "parity_held": held,
    }
    rec.update(over)
    p = d / "parity_receipt.json"
    p.write_text(json.dumps(rec, indent=2))
    return p


# --------------------------------------------------------------------
# 1. No receipt at all.
# --------------------------------------------------------------------

def test_bank_without_a_parity_receipt_refuses_and_names_the_tape_sha(
        tmp_path):
    """A block that produced a real tape and has no Mesen receipt for it
    must not bank, and the refusal must carry the tape's own sha256 so
    the operator can produce the receipt without reading the gate's
    source.

    Revert-verify (live, this session): deleting the
    `parity_gate.gate_bank_files(...)` call from
    `src/forge/block.py::_bank_solutions` makes this test fail with
    "DID NOT RAISE <class 'ParityReceiptError'>" and leaves
    `sandbox/sol_0.actions.npy` on disk; restored, it passes.
    """
    child = tmp_path / "out"
    (child / "solutions").mkdir(parents=True)
    sha = write_tape(child / "solutions" / "sol_0.actions.npy")
    receipts = tmp_path / "receipts"
    receipts.mkdir()

    with pytest.raises(ParityReceiptError) as exc:
        _bank_solutions(child, tmp_path, parity_roots=[receipts])

    assert sha in str(exc.value), (
        "the refusal must name the tape sha256 the operator has to "
        f"produce a receipt for; got: {exc.value}")
    assert not (child / "sandbox" / "sol_0.actions.npy").exists(), (
        "the gate must refuse BEFORE the copy: a half-filled sandbox/ "
        "is itself a bank")


def test_a_non_tape_solution_file_is_not_blocked_by_the_gate(tmp_path):
    """The gate is about tapes. A solver's JSON sidecar carries no
    replayable actions (`runs/*/solutions/sol_*.json` records
    `"actions": <count>`, an integer), and demanding a parity receipt
    for a metadata file would make the refusal meaningless.

    Revert-verify: changing `tape_identity` to return an identity for
    every file makes this test fail with ParityReceiptError on
    `sol_0.json`; restored, it passes.
    """
    child = tmp_path / "out"
    (child / "solutions").mkdir(parents=True)
    (child / "solutions" / "sol_0.json").write_text(
        json.dumps({"provenance": "search", "steps": 12, "actions": 12}))
    receipts = tmp_path / "receipts"
    receipts.mkdir()

    banked = _bank_solutions(child, tmp_path, parity_roots=[receipts])
    assert banked and banked[0].endswith("sandbox/sol_0.json")


# --------------------------------------------------------------------
# 2. Forged receipts.
# --------------------------------------------------------------------

def test_bank_with_a_forged_receipt_whose_tape_sha_does_not_match_refuses(
        tmp_path):
    """A receipt for SOME tape is not a receipt for THIS tape. The
    forgery here is the cheapest one available: a real, full-length,
    held receipt copied next to a different tape.

    Revert-verify (live, this session): dropping the
    `if rec.get("tape_sha256") != tape_sha: continue` comparison from
    `require_parity_receipt` makes this test fail with "DID NOT RAISE";
    restored, it passes.
    """
    child = tmp_path / "out"
    (child / "solutions").mkdir(parents=True)
    sha = write_tape(child / "solutions" / "sol_0.actions.npy", seed=1)
    other_sha = hashlib.sha256(b"a different tape entirely").hexdigest()
    receipts = tmp_path / "receipts"
    write_receipt(receipts, "forged_wrong_tape", other_sha, frames=10_000)

    with pytest.raises(ParityReceiptError) as exc:
        _bank_solutions(child, tmp_path, parity_roots=[receipts])
    assert sha in str(exc.value)
    assert not (child / "sandbox").exists() or not list(
        (child / "sandbox").iterdir())


def test_bank_with_a_receipt_shorter_than_the_tape_refuses_as_partial(
        tmp_path):
    """The second forgery: right tape sha, but the run covered fewer
    frames than the tape holds. This is the clause the word
    "full-length" lives in -- without it the 12,000-frame Super Mario
    Bros receipt would satisfy a 124,808-frame tape and 90% of the run
    would be banked on nes_core's word alone.

    Revert-verify (live, this session): changing the
    `if compared < frames` clause in `require_parity_receipt` to
    `if False` makes this test fail with "DID NOT RAISE"; restored, it
    passes.
    """
    child = tmp_path / "out"
    (child / "solutions").mkdir(parents=True)
    sha = write_tape(child / "solutions" / "sol_0.actions.npy", n=100, seed=2)
    receipts = tmp_path / "receipts"
    write_receipt(receipts, "partial", sha, frames=40)

    with pytest.raises(ParityReceiptError) as exc:
        _bank_solutions(child, tmp_path, frame_skip=4,
                        parity_roots=[receipts])
    msg = str(exc.value)
    assert "PARTIAL" in msg and "frames_compared=40" in msg, msg
    assert "400 frames of tape" in msg, (
        "100 actions at frame_skip 4 is 400 real frames; the refusal "
        f"must say so. got: {msg}")


def test_a_full_length_receipt_that_says_parity_did_not_hold_refuses(
        tmp_path):
    """A receipt is evidence of a replay, not of agreement. One that ran
    the whole tape and recorded a divergence must refuse.

    Revert-verify: deleting the `if not rec.get("parity_held")` clause
    makes this test fail with "DID NOT RAISE"; restored, it passes.
    """
    receipts = tmp_path / "receipts"
    sha = hashlib.sha256(b"tape").hexdigest()
    write_receipt(receipts, "not_held", sha, frames=500, held=False)
    with pytest.raises(ParityReceiptError) as exc:
        require_parity_receipt(sha, 500, extra_roots=[receipts])
    assert "parity_held is false" in str(exc.value)


def test_a_receipt_missing_the_mesen_command_line_refuses(tmp_path):
    """A receipt with no `mesen_cmd` records no run. Refusing on the
    missing field rather than trusting `parity_held` keeps a
    hand-written JSON from standing in for a replay.

    Revert-verify: emptying `REQUIRED_FIELDS` makes this test fail with
    "DID NOT RAISE"; restored, it passes.
    """
    receipts = tmp_path / "receipts"
    sha = hashlib.sha256(b"tape2").hexdigest()
    d = receipts / "no_cmd"
    d.mkdir(parents=True)
    (d / "parity_receipt.json").write_text(json.dumps(
        {"tape_sha256": sha, "frames_compared": 999, "parity_held": True}))
    with pytest.raises(ParityReceiptError) as exc:
        require_parity_receipt(sha, 999, extra_roots=[receipts])
    assert "missing" in str(exc.value)


# --------------------------------------------------------------------
# 3. A real receipt passes.
# --------------------------------------------------------------------

def test_bank_with_a_matching_full_length_receipt_passes(tmp_path):
    """The positive control. Without it the three refusals above are
    satisfied by a gate that refuses everything, which is not a gate.

    Revert-verify (live, this session): flipping the comparison in
    `require_parity_receipt` to `compared <= frames` makes this test
    fail (the equal-length receipt is rejected as PARTIAL) while the
    partial-receipt test above still passes; restored, both pass.
    """
    child = tmp_path / "out"
    (child / "solutions").mkdir(parents=True)
    sha = write_tape(child / "solutions" / "sol_0.actions.npy", n=100, seed=3)
    receipts = tmp_path / "receipts"
    write_receipt(receipts, "real", sha, frames=400)

    banked = _bank_solutions(child, tmp_path, frame_skip=4,
                             parity_roots=[receipts])
    assert banked == ["out/sandbox/sol_0.actions.npy"], banked
    assert (child / "sandbox" / "sol_0.actions.npy").exists()


# --------------------------------------------------------------------
# The charter's explicit case: the receipts that already exist are
# PARTIAL and stay refused.
# --------------------------------------------------------------------

def test_the_existing_partial_receipts_do_not_cover_the_full_run_tape(
        tmp_path):
    """The two Mesen cross-checks on record are 12,000 frames of the
    Super Mario Bros run (`docs/receipts/parity/smb_mesen_2026-09-01/
    MANIFEST.md`, 9.6% of the tape) and 6,964 frames of a Bubble Bobble
    chain. Neither says anything about the frames it did not replay, so
    neither may bank the 124,808-frame full-run tape.

    Revert-verify: raising the receipt's `frames_compared` to 124808
    makes this test fail (the gate accepts); restored, it refuses.
    """
    arr = np.load(FULL_RUN / "full_tape.npy")
    sha = hashlib.sha256(arr.tobytes()).hexdigest()
    frames = json.loads((FULL_RUN / "receipts.json").read_text())["frames"]
    assert frames == arr.size * 4 == 124_808

    receipts = tmp_path / "receipts"
    write_receipt(receipts, "smb_mesen_2026-09-01", sha, frames=12_000)
    write_receipt(receipts, "bubble_bobble_mesen_2026-09-01", sha,
                  frames=6_964)

    with pytest.raises(ParityReceiptError) as exc:
        require_parity_receipt(sha, frames, label="the full-run tape",
                               extra_roots=[receipts])
    msg = str(exc.value)
    assert "frames_compared=12000 < 124808" in msg, msg
    assert "frames_compared=6964 < 124808" in msg, msg


def test_tape_identity_hashes_the_array_not_the_npy_file(tmp_path):
    """The domain that froze a 127G archival decision on 2026-08-29.
    `sha256(arr.tobytes())` and `sha256(<file bytes>)` differ on an
    INTACT tape because numpy writes a ~128-byte header, so the gate and
    `docs/receipts/full_run/VERIFY.md` must agree on which one is the
    tape's identity.

    Revert-verify: changing `tape_identity` to hash the file bytes makes
    this test fail on the first assertion; restored, it passes.
    """
    p = tmp_path / "t.npy"
    sha = write_tape(p, n=257, seed=7)
    ident = tape_identity(p)
    assert ident is not None
    assert ident == (sha, 257)
    assert ident[0] != hashlib.sha256(p.read_bytes()).hexdigest()
    assert tape_identity(tmp_path / "nope.json") is None


def test_assemble_full_run_calls_the_gate_before_writing_receipts_json():
    """The gate has to sit in the writer, not only in a doc. This reads
    `scripts/assemble_full_run.py` and asserts the
    `require_parity_receipt` call comes before the `receipts.json`
    write, which is the ordering that makes a refusal mean the ledger
    entry was never created.

    Revert-verify: moving the gate call after the `receipts.json` write
    makes this test fail on the ordering assertion; restored, it passes.
    """
    src = (REPO / "scripts" / "assemble_full_run.py").read_text()
    gate_at = src.index("parity_gate.require_parity_receipt")
    write_at = src.index('(outdir / "receipts.json").write_text')
    assert gate_at < write_at, (
        "require_parity_receipt must run BEFORE receipts.json is "
        "written, or a refused tape still lands in the ledger")
    assert "PARITY_REQUIRED.json" in src, (
        "the refusal path must leave the operator the tape sha and the "
        "command that produces the receipt")


def test_the_committed_full_run_parity_receipt_is_full_length_and_not_held():
    """The 2026-09-03 run replayed all 124,808 frames of the flagship
    tape on Mesen 2 and recorded a fork: Mario loses a life on Mesen at
    frame 58,166 that he does not lose on nes_core, and the run ends at
    the title screen instead of the ending. So the committed receipt is
    full-length AND `parity_held` false, and the gate must still refuse
    the tape.

    Pinning both halves here keeps the state honest in both directions:
    nobody can quietly downgrade the run to a partial one, and nobody
    can flip `parity_held` without this test's message changing with it.

    Revert-verify: setting `parity_held` to true in the committed
    receipt makes this test fail on the refusal assertion; restored, it
    passes.
    """
    rec_path = (REPO / "docs" / "receipts" / "parity" /
                "smb_full_2026-09-03" / "parity_receipt.json")
    rec = json.loads(rec_path.read_text())
    arr = np.load(FULL_RUN / "full_tape.npy")
    sha = hashlib.sha256(arr.tobytes()).hexdigest()
    frames = json.loads((FULL_RUN / "receipts.json").read_text())["frames"]

    assert rec["tape_sha256"] == sha, "the receipt is for this tape"
    assert rec["frames_compared"] == frames == 124_808, (
        "full length, not the 12,000-frame partial of 2026-09-01")
    assert rec["lineage_check"]["byte_exact"] is True, (
        "the frame-domain expansion must reproduce the frame_skip=4 "
        "lineage before any Mesen time is spent")
    assert rec["input_phase_source"] == "swept", (
        "a declared phase is not a measured one")
    assert rec["parity_held"] is False
    assert rec["boundaries_agree"] == 15 and rec["boundaries_total"] == 32

    with pytest.raises(ParityReceiptError) as exc:
        require_parity_receipt(sha, frames, label="the full-run tape")
    assert "parity_held is false" in str(exc.value), str(exc.value)


def test_the_committed_receipt_carries_no_machine_specific_paths():
    """A committed receipt says where a run happened only as `<repo>`
    and `<out>`. `scripts/mesen_parity.py::scrub` is what does it, and
    the commit "No machine-specific detail in the repo at all" is why.

    Revert-verify: dropping the `scrub(...)` call from the receipt write
    and re-running the parity script reintroduces the absolute paths;
    checked here against the committed bytes rather than by re-running.
    """
    d = REPO / "docs" / "receipts" / "parity" / "smb_full_2026-09-03"
    for f in sorted(d.iterdir()):
        text = f.read_text()
        for bad in ("/Users/", "/Volumes/", "agent-scratch"):
            assert bad not in text, f"{f.name} leaks {bad}"
    rec = json.loads((d / "parity_receipt.json").read_text())
    assert rec["mesen_cmd_str"].startswith(
        "/Applications/Mesen.app/Contents/MacOS/Mesen --testRunner")
    assert "<repo>/roms/" in rec["mesen_cmd_str"]


# --------------------------------------------------------------------
# The frame-mode rule: a receipt is evidence only for the frame length
# the tape was searched in (src/utils/frame_mode.py, and the charter at
# reports/.../2026-09-08-mesen-fork/frame-mode/CHARTER.md).
# --------------------------------------------------------------------

def test_a_receipt_in_the_other_frame_mode_is_refused_with_both_modes_named(
        tmp_path):
    """Catches the gate accepting an anchored replay as evidence for a
    fixed-step tape. The receipt is full length, held, and for the
    right sha; only its frame mode differs. It must be refused, and
    the refusal must name both modes so the operator knows it is not
    a partial or a forgery."""
    receipts = tmp_path / "receipts"
    sha = hashlib.sha256(b"fixed tape").hexdigest()
    write_receipt(receipts, "anchored_replay", sha, frames=500,
                  hw_flags=["frame_anchor"], frame_mode=HW_ANCHOR)
    with pytest.raises(ParityReceiptError) as exc:
        require_parity_receipt(sha, 500, extra_roots=[receipts])
    msg = str(exc.value)
    assert "FRAME MODE MISMATCH" in msg, msg
    assert HW_ANCHOR in msg and FIXED_29781 in msg, msg
    assert "PARTIAL" not in msg and "parity_held" not in msg


def test_an_old_receipt_without_the_field_reads_as_fixed_and_banks_only_a_fixed_tape(
        tmp_path):
    """Catches either wrong reading of absence: a gate that refuses
    every pre-field receipt (the committed SMB and Bubble Bobble ones
    have no frame_mode) fails the first two calls; a gate that reads
    absence as "any mode" fails the third, where the same receipt must
    not bank an anchored tape."""
    receipts = tmp_path / "receipts"
    sha = hashlib.sha256(b"old tape").hexdigest()
    write_receipt(receipts, "pre_field", sha, frames=500)
    assert require_parity_receipt(sha, 500, extra_roots=[receipts])
    assert require_parity_receipt(sha, 500, extra_roots=[receipts],
                                  frame_mode=FIXED_29781)
    with pytest.raises(ParityReceiptError) as exc:
        require_parity_receipt(sha, 500, extra_roots=[receipts],
                               frame_mode=HW_ANCHOR)
    assert "FRAME MODE MISMATCH" in str(exc.value)


def test_an_anchored_tape_banks_only_on_an_anchored_receipt(tmp_path):
    """The positive control for the other mode. Catches a gate that
    only ever accepts fixed_29781: an anchored tape with a matching
    anchored receipt must pass, and the refusal message for a missing
    receipt must name the mode it searched for."""
    receipts = tmp_path / "receipts"
    sha = hashlib.sha256(b"anchored tape").hexdigest()
    write_receipt(receipts, "anchored", sha, frames=500,
                  hw_flags=["frame_anchor"], frame_mode=HW_ANCHOR)
    rec = require_parity_receipt(sha, 500, extra_roots=[receipts],
                                 frame_mode=HW_ANCHOR)
    assert rec["frame_mode"] == HW_ANCHOR
    with pytest.raises(ParityReceiptError) as exc:
        require_parity_receipt(hashlib.sha256(b"other").hexdigest(), 500,
                               extra_roots=[receipts], frame_mode=HW_ANCHOR)
    assert f"in frame_mode {HW_ANCHOR}" in str(exc.value)


def test_an_unlabelled_anchored_receipt_is_refused_not_read_as_fixed(
        tmp_path):
    """Catches the misread the decision document warns about: a receipt
    whose hw_flags name frame_anchor but that carries no frame_mode
    (an anchored run from before the field). It must not bank a fixed
    tape as if it were a fixed receipt, and it must not bank an
    anchored tape either, since it cannot be read as a mode at all."""
    receipts = tmp_path / "receipts"
    sha = hashlib.sha256(b"tape").hexdigest()
    write_receipt(receipts, "unlabelled", sha, frames=500,
                  hw_flags=["frame_anchor"])
    for mode in (None, FIXED_29781, HW_ANCHOR):
        with pytest.raises(ParityReceiptError) as exc:
            require_parity_receipt(sha, 500, extra_roots=[receipts],
                                   frame_mode=mode)
        assert "no frame_mode" in str(exc.value), (mode, str(exc.value))


def test_gate_bank_files_reads_the_tape_lineage_from_its_sidecar(tmp_path):
    """Catches the forge bank ignoring the tape's own sidecar. A
    solver tape whose sol_N.json records hw_provenance.frame_mode
    hw_anchor must be refused against a fixed receipt with the modes
    named, cleared against an anchored one, and a tape with no sidecar
    must clear against a fixed receipt as before."""
    sols = tmp_path / "solutions"
    sols.mkdir()
    sha_a = write_tape(sols / "sol_000.actions.npy", n=50, seed=4)
    (sols / "sol_000.json").write_text(json.dumps(
        {"provenance": "search", "hw_provenance": {
            "hw_flags": ["frame_anchor"], "frame_skip": 4,
            "frame_mode": HW_ANCHOR}}))
    sha_b = write_tape(sols / "sol_001.actions.npy", n=50, seed=5)
    assert tape_lineage_frame_mode(sols / "sol_000.actions.npy") == HW_ANCHOR
    assert tape_lineage_frame_mode(sols / "sol_001.actions.npy") == FIXED_29781

    fixed_only = tmp_path / "fixed_receipts"
    write_receipt(fixed_only, "a", sha_a, frames=200)
    write_receipt(fixed_only, "b", sha_b, frames=200)
    with pytest.raises(ParityReceiptError) as exc:
        gate_bank_files([sols / "sol_000.actions.npy"], frame_skip=4,
                        extra_roots=[fixed_only])
    assert "FRAME MODE MISMATCH" in str(exc.value)
    assert gate_bank_files([sols / "sol_001.actions.npy"], frame_skip=4,
                           extra_roots=[fixed_only])

    both = tmp_path / "both_receipts"
    write_receipt(both, "a", sha_a, frames=200,
                  hw_flags=["frame_anchor"], frame_mode=HW_ANCHOR)
    write_receipt(both, "b", sha_b, frames=200)
    cleared = gate_bank_files(sorted(sols.glob("*.npy")), frame_skip=4,
                              extra_roots=[both])
    assert [c[1] for c in cleared] == [sha_a, sha_b]


def test_an_unlabelled_anchored_tape_sidecar_refuses_the_bank(tmp_path):
    """Catches a solver tape whose sidecar names frame_anchor without
    the field banking as a fixed tape: gate_bank_files must refuse
    with a ParityReceiptError (the type the forge catches) that says
    the field is missing, before any receipt is consulted."""
    sols = tmp_path / "solutions"
    sols.mkdir()
    sha = write_tape(sols / "sol_000.actions.npy", n=50, seed=6)
    (sols / "sol_000.json").write_text(json.dumps(
        {"hw_provenance": {"hw_flags": ["frame_anchor"], "frame_skip": 4}}))
    receipts = tmp_path / "receipts"
    write_receipt(receipts, "a", sha, frames=200)
    with pytest.raises(ParityReceiptError) as exc:
        gate_bank_files([sols / "sol_000.actions.npy"], frame_skip=4,
                        extra_roots=[receipts])
    assert "no frame_mode" in str(exc.value)


def test_the_committed_full_run_receipt_carries_no_frame_mode_and_reads_fixed():
    """Catches an edit to a banked receipt. The 2026-09-03 parity
    receipt and the flagship receipts.json predate the field; their
    absence of it is what makes them fixed_29781 by definition, and a
    backfilled field would be a rewrite of history."""
    rec = json.loads((REPO / "docs" / "receipts" / "parity" /
                      "smb_full_2026-09-03" / "parity_receipt.json").read_text())
    rc = json.loads((FULL_RUN / "receipts.json").read_text())
    assert "frame_mode" not in rec and rec["hw_flags"] == []
    assert "frame_mode" not in rc and "hw_flags" not in rc
    from src.utils.frame_mode import recorded_frame_mode
    assert recorded_frame_mode(rec) == FIXED_29781
    assert recorded_frame_mode(rc) == FIXED_29781


def test_assemble_passes_the_tape_frame_mode_to_the_gate():
    """Catches the flagship assembly calling the gate without the mode
    it replayed under, which would gate every assembly as fixed by
    default whatever the profile's flags said. The call must pass
    `frame_mode=`, and receipts.json must be built by
    receipts_document, which derives the field from the flag list."""
    src = (REPO / "scripts" / "assemble_full_run.py").read_text()
    gate_at = src.index("parity_gate.require_parity_receipt(")
    call = src[gate_at:gate_at + 200]
    assert "frame_mode=frame_mode" in call, call
    assert 'json.dumps(receipts_document(' in src


def test_solver_solutions_dirs_are_documented_as_ungated():
    """`scripts/go_explore_solve.py` and `scripts/go_explore_2_1.py`
    write `solutions/` and are NOT gated: a parity receipt for a tape
    the search has just discovered cannot exist yet. That is a design
    decision, and it is only honest if it is written down where the gate
    lives rather than left for a reader to infer from its absence.

    Revert-verify: deleting the paragraph from the module docstring
    makes this test fail; restored, it passes.
    """
    doc = parity_gate.__doc__ or ""
    assert "go_explore_solve.py" in doc and "go_explore_2_1.py" in doc
    assert "NOT gated" in doc


# --------------------------------------------------------------------
# 4. The receipt must be for the ROM being banked for.
# --------------------------------------------------------------------

ROM_A = "a" * 64
ROM_B = "b" * 64


def test_a_receipt_for_a_different_rom_refuses(tmp_path):
    """`tape_sha256` is over the action ARRAY, not the replay, so a
    receipt on its own says nothing about which cartridge it ran
    against: one produced against ROM B would otherwise satisfy the
    gate for a tape being banked to run on ROM A.

    Revert-verify: deleting the `ROM MISMATCH` clause from
    `require_parity_receipt` makes this test fail with "DID NOT RAISE";
    restored, it passes.
    """
    receipts = tmp_path / "receipts"
    sha = hashlib.sha256(b"tape-rom-check").hexdigest()
    write_receipt(receipts, "wrong_rom", sha, frames=500, rom_sha256=ROM_B)
    with pytest.raises(ParityReceiptError) as exc:
        require_parity_receipt(sha, 500, extra_roots=[receipts],
                               rom_sha256=ROM_A)
    assert "ROM MISMATCH" in str(exc.value), str(exc.value)


def test_a_receipt_for_the_matching_rom_passes_and_is_marked_verified(
        tmp_path):
    """The positive control for the ROM clause: the right ROM passes,
    and the returned receipt says so, so a reader of the verdict can
    tell a ROM-verified bank from an unchecked one."""
    receipts = tmp_path / "receipts"
    sha = hashlib.sha256(b"tape-rom-ok").hexdigest()
    write_receipt(receipts, "right_rom", sha, frames=500, rom_sha256=ROM_A)
    rec = require_parity_receipt(sha, 500, extra_roots=[receipts],
                                 rom_sha256=ROM_A.upper())
    assert rec["gate_rom_check"] == "verified"


def test_no_rom_sha256_marks_the_verdict_degraded_instead_of_passing(
        tmp_path):
    """A caller that genuinely cannot know the ROM passes
    `rom_sha256=None`, and that must stay VISIBLE: the returned receipt
    records a degraded verdict naming the gap, so an unchecked ROM can
    never be mistaken for a verified one.

    Revert-verify: returning `rec` unmarked when `rom_sha256` is None
    makes this test fail on the `degraded` assertion; restored, it
    passes.
    """
    receipts = tmp_path / "receipts"
    sha = hashlib.sha256(b"tape-no-rom").hexdigest()
    write_receipt(receipts, "unknown_rom", sha, frames=500)
    rec = require_parity_receipt(sha, 500, extra_roots=[receipts],
                                 rom_sha256=None)
    assert "degraded" in rec["gate_rom_check"], rec["gate_rom_check"]
    assert "NOT" in rec["gate_rom_check"] and "cross-checked" in rec[
        "gate_rom_check"], rec["gate_rom_check"]


def test_a_corrupt_npy_refuses_loudly_instead_of_passing_as_a_sidecar(
        tmp_path):
    """A truncated .npy fails np.load, and the old `except Exception:
    return None` folded that into "not a tape" -- silently banking a
    truncated tape with zero parity evidence. It must refuse loudly
    instead.

    Revert-verify: restoring `except Exception: return None` in
    `tape_identity` makes this test fail with "DID NOT RAISE"; restored,
    it passes.
    """
    child = tmp_path / "out"
    (child / "solutions").mkdir(parents=True)
    tape = child / "solutions" / "sol_0.actions.npy"
    write_tape(tape)
    data = tape.read_bytes()
    tape.write_bytes(data[: len(data) // 2])  # truncated mid-write
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    with pytest.raises(ParityReceiptError) as exc:
        _bank_solutions(child, tmp_path, parity_roots=[receipts])
    assert "cannot be read" in str(exc.value), str(exc.value)


def test_a_float_npy_refuses_loudly_instead_of_passing_as_a_sidecar(
        tmp_path):
    """A 1-D float array is never a legal action tape. Skipping it as
    'metadata' would let a corrupted or mislabeled tape through the
    gate; refusing loudly cannot be confused with a pass."""
    child = tmp_path / "out"
    (child / "solutions").mkdir(parents=True)
    np.save(child / "solutions" / "sol_0.actions.npy",
            np.arange(64, dtype=np.float64))
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    with pytest.raises(ParityReceiptError) as exc:
        _bank_solutions(child, tmp_path, parity_roots=[receipts])
    assert "float" in str(exc.value), str(exc.value)


def test_a_multi_dimensional_npy_state_blob_still_passes_as_a_non_tape(
        tmp_path):
    """The boundary the two refusals above must not over-run: a .npy
    that plainly is not an action tape (2-D, like a saved state blob)
    still passes through untouched. A load FAILURE or a 1-D float array
    is refused; wrong SHAPE is 'not a tape'."""
    child = tmp_path / "out"
    (child / "solutions").mkdir(parents=True)
    np.save(child / "solutions" / "state_blob.npy",
            np.zeros((4, 4), dtype=np.float64))
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    banked = _bank_solutions(child, tmp_path, parity_roots=[receipts])
    assert banked and banked[0].endswith("sandbox/state_blob.npy")
