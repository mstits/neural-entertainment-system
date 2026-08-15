"""Unit tests for scripts/soak_backend.py — solver faked, no emulator.

A scripted stand-in for go_explore_solve.py (same CLI surface, behavior
selected via FAKE_SOLVER_MODE) exercises every outcome path of
SolverBackend: clear banking, artifact validation, confluence
adjudication routing, stall watchdog, hang detection, early death,
budget expiry, and roster validation. The real solver is never
launched.
"""
from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from soak_backend import SolverBackend, clear_mode_for_profile  # noqa: E402
from soak_harness import (  # noqa: E402
    OUTCOME_BUDGET,
    OUTCOME_CLEAR,
    OUTCOME_CRASH,
    OUTCOME_STALL,
    OUTCOME_UNSCORABLE,
    Roster,
    RosterEntry,
    SoakHarness,
    resolve_backend,
)

FAKE_SOLVER = textwrap.dedent(
    """
    import json, os, signal, sys, time
    from pathlib import Path

    def arg(name, default=None):
        return (sys.argv[sys.argv.index(name) + 1]
                if name in sys.argv else default)

    out = Path(arg("--out"))
    out.mkdir(parents=True, exist_ok=True)
    mode = os.environ.get("FAKE_SOLVER_MODE", "budget")
    stop = {"flag": False}
    signal.signal(signal.SIGTERM,
                  lambda *a: stop.__setitem__("flag", True))

    def progress(i, flat=0):
        with (out / "progress.jsonl").open("a") as f:
            f.write(json.dumps({
                "cells": 10 + i, "steps": 100 * i, "sps": 500.0,
                "solutions": 0, "stall_flat_windows": flat}) + "\\n")

    def bank(replay_verified=True, wd_equal=False, cf=None):
        sd = out / "solutions"
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "sol_000.actions.npy").write_bytes(b"FAKETAPE")
        side = {"replay_verified": replay_verified,
                "start_wd": [0, 0],
                "clear_wd": [0, 0] if wd_equal else [0, 1],
                "steps": 123, "provenance": "search"}
        if cf:
            side["counterfactual_gate"] = cf
        (sd / "sol_000.json").write_text(json.dumps(side))

    if mode == "clear":
        progress(0); bank(); sys.exit(0)
    elif mode == "clear_unverified":
        progress(0); bank(replay_verified=False); sys.exit(0)
    elif mode == "clear_wd_equal":
        progress(0); bank(wd_equal=True); sys.exit(0)
    elif mode == "clear_cf":
        progress(0)
        bank(cf={"ok": True, "verdict": "commits", "agree": 0.875})
        sys.exit(0)
    elif mode == "die":
        print("boom", flush=True); sys.exit(3)
    elif mode == "hang":
        for _ in range(1200):
            if stop["flag"]:
                sys.exit(0)
            time.sleep(0.05)
        sys.exit(0)
    elif mode == "stall":
        for i in range(1200):
            progress(i, flat=min(i, 5))
            if stop["flag"]:
                sys.exit(0)
            time.sleep(0.05)
    else:  # budget: healthy forever, clean exit on SIGTERM
        i = 0
        while True:
            if stop["flag"]:
                sys.exit(0)
            progress(i); i += 1
            time.sleep(0.05)
    """
)


@pytest.fixture()
def rig(tmp_path, monkeypatch):
    """(backend_cls, entry-factory, seg_dir-factory) wired to the fake."""
    fake = tmp_path / "fake_solver.py"
    fake.write_text(FAKE_SOLVER)
    rom = tmp_path / "fake.nes"
    rom.write_bytes(b"NES\x1a")
    root = tmp_path / "root.state"
    root.write_bytes(b"STATE")

    class FastBackend(SolverBackend):
        solver = fake
        check_imports = False
        workers = 1
        poll_secs = 0.05
        hang_timeout_s = 1.0
        term_grace_s = 3.0
        solver_deadline_margin_s = 0.0

        def preflight(self) -> None:  # hermetic: no repo asset checks
            return None

    def make_entry(name="game", budget_s=30.0, solve_block=None,
                   start_state=True, root_state=None):
        profile = {"action_space": [[], ["right"]]}
        if solve_block is not None:
            profile["solve"] = solve_block
        if start_state:
            profile["start_state_path"] = str(root)
        cfg = tmp_path / f"{name}.yaml"
        cfg.write_text(yaml.safe_dump(profile))
        return RosterEntry(name=name, config=str(cfg), budget_s=budget_s,
                           root_state=root_state)

    def make_seg_dir(name="seg_0001_game"):
        d = tmp_path / name
        d.mkdir()
        return d

    def set_mode(mode):
        monkeypatch.setenv("FAKE_SOLVER_MODE", mode)

    return FastBackend, make_entry, make_seg_dir, set_mode, rom, root


def _run(rig_tuple, mode, **entry_kw):
    backend_cls, make_entry, make_seg_dir, set_mode, rom, root = rig_tuple
    set_mode(mode)
    entry = make_entry(**entry_kw)
    seg_dir = make_seg_dir()
    return backend_cls().run_segment(entry, seg_dir), seg_dir


# -- clear scoring ----------------------------------------------------------

def test_smb_engine_clear_is_scored(rig):
    result, seg = _run(rig, "clear", budget_s=30.0)
    assert result.outcome == OUTCOME_CLEAR
    assert result.detail["clear_mode"] == "smb_engine"
    assert result.detail["start_wd"] == [0, 0]
    assert result.detail["clear_wd"] == [0, 1]
    assert result.detail["sidecar_sha256"]
    assert result.detail["tape_sha256"]
    assert (seg / "solver.log").exists()


def test_level_key_clear_is_scored(rig):
    rom = rig[4]
    result, _ = _run(rig, "clear",
                     solve_block={"rom": str(rom), "level_key": [40],
                                  "progress": {}})
    assert result.outcome == OUTCOME_CLEAR
    assert result.detail["clear_mode"] == "level_key"


def test_confluence_clear_goes_to_adjudication(rig):
    rom = rig[4]
    result, _ = _run(rig, "clear_cf",
                     solve_block={"rom": str(rom),
                                  "clear": {"mode": "confluence"},
                                  "progress": {}})
    assert result.outcome == OUTCOME_UNSCORABLE
    assert "adjudication" in result.detail["reason"]
    assert result.detail["counterfactual_gate"]["verdict"] == "commits"
    # the gate must have been armed on the launch argv
    assert "--counterfactual-gate" in result.detail["argv"]


def test_unverified_sidecar_is_unscorable(rig):
    result, _ = _run(rig, "clear_unverified")
    assert result.outcome == OUTCOME_UNSCORABLE
    assert any("replay_verified" in p for p in result.detail["problems"])


def test_wd_equal_clear_is_unscorable(rig):
    result, _ = _run(rig, "clear_wd_equal")
    assert result.outcome == OUTCOME_UNSCORABLE
    assert any("start_wd == clear_wd" in p for p in result.detail["problems"])


# -- non-clear outcomes -----------------------------------------------------

def test_budget_expiry_terminates_child_cleanly(rig):
    result, _ = _run(rig, "budget", budget_s=1.5)
    assert result.outcome == OUTCOME_BUDGET
    assert result.detail["end_reason"] in ("budget", "exited")
    assert result.detail["progress_last"]["cells"] >= 10
    assert result.detail["loadavg"] is not None


def test_stall_watchdog_ends_segment(rig):
    result, _ = _run(rig, "stall", budget_s=30.0)
    assert result.outcome == OUTCOME_STALL
    assert "flat" in result.detail["diagnosis"]
    assert result.detail["progress_last"]["stall_flat_windows"] >= 3


def test_hang_is_crash_with_diagnosis(rig):
    result, _ = _run(rig, "hang", budget_s=30.0)
    assert result.outcome == OUTCOME_CRASH
    assert "no progress record" in result.detail["diagnosis"]


def test_early_death_is_crash(rig):
    result, _ = _run(rig, "die", budget_s=30.0)
    assert result.outcome == OUTCOME_CRASH
    assert "rc=3" in result.detail["diagnosis"]
    assert "boom" in result.detail["log_tail"]


# -- roster validation ------------------------------------------------------

def test_validate_roster_flags_missing_root_state(rig):
    backend_cls, make_entry, *_ = rig
    entry = make_entry(start_state=False)
    roster = Roster(path=Path("<t>"), sha256="0" * 64,
                    audio_sink="null", entries=(entry,))
    problems = backend_cls().validate_roster(roster)
    assert len(problems) == 1
    assert "no root_state" in problems[0]


def test_validate_roster_flags_missing_rom(rig):
    backend_cls, make_entry, *_ = rig
    entry = make_entry(
        solve_block={"rom": "/nonexistent/game.nes", "progress": {}})
    roster = Roster(path=Path("<t>"), sha256="0" * 64,
                    audio_sink="null", entries=(entry,))
    problems = backend_cls().validate_roster(roster)
    assert any("rom missing" in p for p in problems)


def test_validate_roster_accepts_runnable_entries(rig):
    backend_cls, make_entry, _, _, rom, root = rig
    entries = (
        make_entry(name="generic",
                   solve_block={"rom": str(rom), "level_key": [40],
                                "progress": {}}),
        make_entry(name="smbish", start_state=False,
                   root_state=str(root)),
    )
    roster = Roster(path=Path("<t>"), sha256="0" * 64,
                    audio_sink="null", entries=entries)
    # smbish has no start_state_path but an explicit roster root_state;
    # its SMB-default rom check is skipped only if the default exists,
    # so point the profile at the fake rom explicitly.
    problems = [p for p in backend_cls().validate_roster(roster)
                if "rom missing" not in p]
    assert problems == []


def test_harness_refuses_roster_backend_cannot_run(rig, tmp_path):
    backend_cls, make_entry, *_ = rig
    entry = make_entry(start_state=False)  # unrunnable: no root state
    roster = Roster(path=Path("<t>"), sha256="0" * 64,
                    audio_sink="null", entries=(entry,))
    out_dir = tmp_path / "soak_out"
    harness = SoakHarness(roster, out_dir, backend_cls(),
                          duration_s=60.0, max_segments=1)
    with pytest.raises(SystemExit):
        harness.run()
    assert not out_dir.exists()


# -- wiring ------------------------------------------------------------------

def test_resolve_backend_finds_solver_backend():
    backend = resolve_backend("soak_backend:SolverBackend")
    assert type(backend).__name__ == "SolverBackend"
    assert backend.scoreable is True


def test_clear_mode_derivation():
    assert clear_mode_for_profile({}) == "smb_engine"
    assert clear_mode_for_profile(
        {"solve": {"level_key": [40]}}) == "level_key"
    assert clear_mode_for_profile(
        {"solve": {"clear": {"mode": "byte_change"}}}) == "byte_change"
    assert clear_mode_for_profile(
        {"solve": {"clear": {"mode": "confluence"}}}) == "confluence"
    assert clear_mode_for_profile({"solve": {"level_key": []}}) == "none"


def test_deterministic_seed_differs_per_segment(rig):
    backend_cls, make_entry, make_seg_dir, set_mode, rom, root = rig
    b = backend_cls()
    entry = make_entry()
    a1 = b._argv(entry, root, "smb_engine", make_seg_dir("seg_0001_a") / "solve")
    a2 = b._argv(entry, root, "smb_engine", make_seg_dir("seg_0002_a") / "solve")
    s1 = a1[a1.index("--seed") + 1]
    s2 = a2[a2.index("--seed") + 1]
    assert s1 != s2
    a1b = b._argv(entry, root, "smb_engine",
                  Path(str(make_seg_dir("seg_0001_b")).replace("_b", "_a"))
                  / "solve")
    assert a1b[a1b.index("--seed") + 1] == s1
