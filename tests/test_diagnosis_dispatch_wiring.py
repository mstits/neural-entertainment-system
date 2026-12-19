"""Tests for the solver-side T1 diagnosis dispatch.

The contract under test (docs/proposals/DIAGNOSIS_DISPATCH_T1_2026-12-17.md):
default-off byte-identity, once-per-stall-episode latch, re-arm on real
frontier movement only, and the bundle lands on disk with the tripping
progress line inside it. The dispatch is driven through a stub object —
``_maybe_write_diagnosis_bundle`` reads only the attributes __init__ sets,
so a full Solver (and an emulator pool) is not needed to test the wiring.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.go_explore_solve import Solver  # noqa: E402
from src.training import diagnosis_bundle as db  # noqa: E402


def make_stub(tmp_path, *, diag_dir="diag", at=3, flat=3, latch=False,
              cells=1000):
    """The attributes __init__ gives the dispatch, nothing more."""
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    (run / "progress.jsonl").write_text(json.dumps({
        "elapsed_s": 600, "cells": cells, "solutions": 0,
        "stall_flat_windows": flat, "max_area": 0, "max_sect": 0,
    }) + "\n")
    stub = SimpleNamespace(
        _diag_dir=diag_dir, _diag_at=at, _diag_latch=latch,
        _diag_profile="configs/mario.yaml", out=run,
        _stall={"last_cells": cells, "last_t": 0.0, "flat_windows": flat},
    )
    return stub, run


def test_default_off_writes_nothing(tmp_path, capsys):
    """The byte-identity gate: no --diagnose-bundle-dir, no writes, no
    imports, no stderr. The dispatch is one attribute read and a return."""
    stub, run = make_stub(tmp_path, diag_dir=None)
    before = sorted(p.name for p in run.rglob("*"))
    Solver._maybe_write_diagnosis_bundle(stub)
    assert sorted(p.name for p in run.rglob("*")) == before
    assert "DIAGNOSIS" not in capsys.readouterr().err


def test_latch_fires_once_per_stall_episode(tmp_path, capsys):
    stub, run = make_stub(tmp_path, diag_dir=tmp_path / "diag")
    Solver._maybe_write_diagnosis_bundle(stub)
    err = capsys.readouterr().err
    assert "DIAGNOSIS BUNDLE" in err
    written = list((tmp_path / "diag").glob("bundle_*.json"))
    assert len(written) == 1
    # Second call at the same flat depth: latched, no second bundle.
    Solver._maybe_write_diagnosis_bundle(stub)
    assert len(list((tmp_path / "diag").glob("bundle_*.json"))) == 1
    assert stub._diag_latch is True


def test_threshold_not_reached_no_bundle(tmp_path):
    stub, _ = make_stub(tmp_path, diag_dir=tmp_path / "diag", at=3, flat=2)
    Solver._maybe_write_diagnosis_bundle(stub)
    assert stub._diag_latch is False
    assert not (tmp_path / "diag").exists()


def test_rearm_on_real_frontier_movement(tmp_path):
    """flat_windows returning to 0 (update_stall saw new cells) re-arms
    the latch; burst housekeeping resets are NOT progress — only the
    zero crossing re-arms."""
    stub, _ = make_stub(tmp_path, diag_dir=tmp_path / "diag", latch=True)
    stub._stall["flat_windows"] = 0
    Solver._maybe_write_diagnosis_bundle(stub)
    assert stub._diag_latch is False


def test_bundle_contains_tripping_line(tmp_path):
    """The bundle is written after the tripping line lands on disk, so
    the run's own progress tail — the line that tripped it — is inside."""
    stub, run = make_stub(tmp_path, diag_dir=tmp_path / "diag", flat=3)
    Solver._maybe_write_diagnosis_bundle(stub)
    (bundle_path,) = (tmp_path / "diag").glob("bundle_*.json")
    bundle = json.loads(bundle_path.read_text())
    lines = db.read_progress_tail(run / "progress.jsonl")
    assert lines, "the run's own progress line must exist"
    assert bundle["stall_evidence"]["records"] == len(lines)
    assert bundle["identity"]["profile"] == "configs/mario.yaml"


def test_bundle_failure_is_nonfatal(tmp_path, capsys, monkeypatch):
    """A bundle failure must never take down the search it diagnoses."""
    stub, _ = make_stub(tmp_path, diag_dir=tmp_path / "diag")
    import src.training.diagnosis_bundle as bmod
    monkeypatch.setattr(bmod, "write_bundle",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("disk full")))
    Solver._maybe_write_diagnosis_bundle(stub)  # must not raise
    err = capsys.readouterr().err
    assert "diagnosis bundle failed" in err
    assert "disk full" in err
    # And the latch stays set: one failed episode does not spin retries.
    assert stub._diag_latch is True


def test_explore_reset_does_not_clear_latch_contract():
    """The latch re-arms ONLY via flat_windows == 0 in the dispatch —
    i.e. the contract lives in one place, not scattered over explore()."""
    import inspect
    src = inspect.getsource(Solver._maybe_write_diagnosis_bundle)
    assert "flat == 0" in src
    assert "_diag_latch = False" in src
