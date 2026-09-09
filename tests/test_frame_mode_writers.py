"""The frame_mode writers outside the solver: scripts/mesen_parity.py's
dump record and receipt, scripts/assemble_full_run.py's receipts.json,
and scripts/verify_full_run.py's env configuration and replay receipt.

Every test names the corruption it catches, and each corruption is one
its own assertions distinguish. No emulator: nes_core is replaced by a
fake module whose NESEnvironment records what it was told, and that
record is the expected value. Importing the three scripts imports the
installed nes_core module, which is a load, not a run.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.utils.frame_mode import (  # noqa: E402
    FIXED_29781, HW_ANCHOR, FrameModeError,
)


class _FakeEnv:
    """Records set_hw_* calls; steps nothing; returns zero RAM."""
    instances: list = []

    def __init__(self, rom_path, frame_skip=1):
        self.calls = []
        self.steps = 0
        _FakeEnv.instances.append(self)

    def __getattr__(self, name):
        if name.startswith("set_hw_"):
            return lambda on: self.calls.append((name, on))
        raise AttributeError(name)

    def reset(self):
        pass

    def load_state(self, blob):
        pass

    def step(self, action):
        self.steps += 1

    def get_ram_range(self, lo, n):
        return bytes(n)


def _anchor_was_set(env: _FakeEnv) -> bool:
    return ("set_hw_frame_anchor", True) in env.calls


# --------------------------------------------------------------------
# scripts/mesen_parity.py
# --------------------------------------------------------------------

@pytest.mark.parametrize("flags", [[], ["mmio_read_timing"],
                                   ["frame_anchor"],
                                   ["reset_alignment", "frame_anchor"]])
def test_nes_core_dump_records_the_frame_mode_it_configured(
        monkeypatch, tmp_path, flags):
    """Catches the nes_core dump record naming a mode the env was not
    put in. The expected value is read back from the fake env's own
    set_hw_ calls: a literal in the record fails on half the rows, and
    keying on the wrong flag fails on the mixed list."""
    from scripts import mesen_parity
    _FakeEnv.instances.clear()
    monkeypatch.setitem(sys.modules, "nes_core",
                        types.SimpleNamespace(NESEnvironment=_FakeEnv))
    rec = mesen_parity.nes_core_dump(
        tmp_path / "rom.nes", np.zeros(3, dtype=np.uint8),
        tmp_path / "ours.bin", list(flags), None)
    env = _FakeEnv.instances[-1]
    assert rec["hw_flags"] == list(flags)
    assert rec["frame_mode"] == (HW_ANCHOR if _anchor_was_set(env)
                                 else FIXED_29781)
    assert rec["rows"] == 4 and env.steps == 3


def test_tape_lineage_frame_mode_reads_the_boundaries_document():
    """Catches the receipt's tape_frame_mode being invented: with no
    --boundaries it must be None (unknown, not fixed), a pre-field
    receipts.json reads fixed_29781, an anchored one reads hw_anchor,
    and an unlabelled anchored one raises rather than read as fixed."""
    from scripts.mesen_parity import tape_lineage_frame_mode
    assert tape_lineage_frame_mode(None) is None
    assert tape_lineage_frame_mode({"frames": 124808, "levels": []}) == FIXED_29781
    assert tape_lineage_frame_mode(
        {"hw_flags": ["frame_anchor"], "frame_mode": "hw_anchor"}) == HW_ANCHOR
    with pytest.raises(FrameModeError):
        tape_lineage_frame_mode({"hw_flags": ["frame_anchor"]})


def test_the_parity_receipt_derives_its_frame_mode_from_the_flags():
    """Catches a literal mode string in the receipt writers. The receipt
    dict in mesen_parity.py must take frame_mode from the variable that
    frame_mode_for(hw_flags) set, and no writer in scope may spell a
    mode as a string literal in its source."""
    src = (REPO / "scripts" / "mesen_parity.py").read_text()
    assert "frame_mode = frame_mode_for(hw_flags)" in src
    assert '"frame_mode": frame_mode,' in src
    assert '"tape_frame_mode": tape_frame_mode,' in src
    for rel in ("scripts/mesen_parity.py", "scripts/assemble_full_run.py",
                "scripts/verify_full_run.py", "src/utils/parity_gate.py",
                "scripts/go_explore_solve.py"):
        text = (REPO / rel).read_text()
        for literal in ('"fixed_29781"', "'fixed_29781'",
                        '"hw_anchor"', "'hw_anchor'"):
            assert literal not in text, f"{rel} spells {literal} by hand"


# --------------------------------------------------------------------
# scripts/assemble_full_run.py
# --------------------------------------------------------------------

@pytest.mark.parametrize("flags,want", [([], FIXED_29781),
                                        (["frame_anchor"], HW_ANCHOR)])
def test_receipts_document_records_the_mode_of_the_flags_it_replayed_under(
        flags, want):
    """Catches receipts.json carrying a default regardless of the pool's
    flags, or losing a pre-field key: the document must carry
    frame_mode equal to the flag list's mode, the flag list itself, and
    every key the 2026-07-27 receipts.json already had."""
    from scripts.assemble_full_run import receipts_document
    doc = receipts_document(fs=4, tape_len=10, sha="ab" * 32,
                            levels=[{"level": "lvl_01_1-1"}],
                            hw_flags=flags)
    assert doc["frame_mode"] == want and doc["hw_flags"] == list(flags)
    for key in ("rom", "frame_skip", "cold_boot", "state_loads", "steps",
                "frames", "duration_s", "tape_sha256", "levels"):
        assert key in doc, key
    assert doc["frames"] == 40 and doc["steps"] == 10


def test_assemble_refuses_a_solution_solved_in_the_other_mode(tmp_path):
    """Catches a splice across frame modes: a solution whose sidecar
    records hw_anchor must not assemble into a fixed replay, and a
    pre-field solution (no sidecar field) must, exactly as the flagship
    chain's 32 solutions do."""
    from scripts.assemble_full_run import check_recorded_frame_mode
    sols = tmp_path / "solutions"
    sols.mkdir()
    old = sols / "sol_000.actions.npy"
    np.save(old, np.zeros(3, dtype=np.int64))
    (sols / "sol_000.json").write_text(json.dumps({"provenance": "search"}))
    check_recorded_frame_mode(old, FIXED_29781)
    anchored = sols / "sol_001.actions.npy"
    np.save(anchored, np.zeros(3, dtype=np.int64))
    (sols / "sol_001.json").write_text(json.dumps(
        {"hw_provenance": {"hw_flags": ["frame_anchor"], "frame_skip": 4,
                           "frame_mode": "hw_anchor"}}))
    with pytest.raises(AssertionError) as exc:
        check_recorded_frame_mode(anchored, FIXED_29781)
    assert HW_ANCHOR in str(exc.value) and FIXED_29781 in str(exc.value)
    check_recorded_frame_mode(anchored, HW_ANCHOR)


def test_assemble_applies_the_profile_flags_before_the_cold_boot():
    """Catches the flags being applied after reset_all, which boots a
    different power-on lineage under reset_alignment (measured
    2026-08-07, apply_hw_flags' docstring), or not at all, which would
    make receipts.json's frame_mode a claim about a pool that was not
    configured that way."""
    src = (REPO / "scripts" / "assemble_full_run.py").read_text()
    apply_at = src.index('getattr(pool, f"set_hw_{name}")(True)')
    mode_at = src.index("frame_mode = frame_mode_for(hw_flags)")
    reset_at = src.index("pool.reset_all()")
    assert apply_at < reset_at and mode_at < reset_at


# --------------------------------------------------------------------
# scripts/verify_full_run.py
# --------------------------------------------------------------------

def test_configure_frame_mode_sets_the_anchor_only_for_hw_anchor():
    """Catches the verifier replaying the flagship on the wrong machine:
    fixed_29781 must set nothing (the env's default IS the fixed step),
    hw_anchor must call set_hw_frame_anchor(True) and nothing else, and
    a third spelling must stop the run rather than silently replay
    fixed."""
    from scripts.verify_full_run import configure_frame_mode
    env = _FakeEnv("rom")
    assert configure_frame_mode(env, FIXED_29781) == FIXED_29781
    assert env.calls == []
    assert configure_frame_mode(env, HW_ANCHOR) == HW_ANCHOR
    assert env.calls == [("set_hw_frame_anchor", True)]
    with pytest.raises(SystemExit):
        configure_frame_mode(_FakeEnv("rom"), "anchored")


def test_verify_reads_the_mode_from_receipts_json_and_sets_it_before_reset():
    """Catches the verifier hard-coding the mode, or setting it after
    env.reset() (the setter's order rule, nes_core/src/python.rs:483).
    The mode must come from recorded_frame_mode over the receipts.json
    document, be applied before the first reset, and land in the
    replay receipt."""
    src = (REPO / "scripts" / "verify_full_run.py").read_text()
    assert "recorded_frame_mode(rc" in src
    set_at = src.index("configure_frame_mode(\n        env")
    reset_at = src.index("env.reset()")
    assert set_at < reset_at
    assert '"frame_mode": frame_mode,' in src
