"""Tests for the T1 diagnosis bundle (src/training/diagnosis_bundle.py).

Covers the three things the proposal's validation-gates section names:
bundle section construction from synthetic run artifacts, the
advisory arm table's MET/UNMEASURED/NOT MET semantics, and the
taxonomy abstention passing through verbatim (including the
degraded/missing accounting on the progress-only path).
"""
from __future__ import annotations

import json

import pytest

from src.training import diagnosis_bundle as db
from src.training import wall_taxonomy as wt


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def write_progress(path, lines):
    path.write_text("\n".join(json.dumps(ln) for ln in lines) + "\n")


def make_lines(n=8, cells=1000, flat=3, steps_start=100000,
               steps_step=1000, **over):
    """A tail of progress lines the way go_explore_solve.py writes them."""
    out = []
    for i in range(n):
        ln = {
            "schema_version": 1,
            "t": "2026-12-17T00:00:00",
            "elapsed_s": 600 + i * 60,
            "cells": cells,
            "max_area": 1,
            "max_gx_in_max_area": 42,
            "max_sect": 3,
            "solutions": 0,
            "steps": steps_start + i * steps_step,
            "sps": 900.0,
            "stall_flat_windows": flat,
        }
        ln.update(over)
        out.append(ln)
    return out


# --------------------------------------------------------------------------
# bundle construction
# --------------------------------------------------------------------------

def test_bundle_from_synthetic_run(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    write_progress(run / "progress.jsonl", make_lines(flat=3))
    bundle = db.build_bundle(run, profile_path="configs/mario.yaml")
    assert bundle["schema_version"] == db.BUNDLE_SCHEMA_VERSION
    assert bundle["identity"]["profile"] == "configs/mario.yaml"
    assert bundle["identity"]["has_progress"] is True
    ev = bundle["stall_evidence"]
    assert ev["records"] == 8
    assert ev["cells"] == 1000
    assert ev["stall_flat_windows"] == 3
    assert ev["flat_windows_series"] == [3] * 8
    assert ev["max_area"] == 1
    assert bundle["discriminator_cmd"] is not None
    assert "stall_discriminator.py" in bundle["discriminator_cmd"]
    assert "configs/mario.yaml" in bundle["discriminator_cmd"]
    # The advisory table is present and every row carries a status.
    rows = bundle["candidate_arms"]
    assert rows, "arm table must never be empty"
    assert all(r["status"] in (db.MET, db.NOT_MET, db.UNMEASURED)
               for r in rows)
    # The falsification receipts ride with every bundle.
    assert bundle["required_receipts"] == list(db.REQUIRED_RECEIPTS)


def test_bundle_missing_run_dir_does_not_raise(tmp_path):
    """A bundle builds (empty sections, explicit Nones) for a run that
    died before its first flush — it must never be the thing that
    refuses to exist."""
    bundle = db.build_bundle(tmp_path / "nope", profile_path="p.yaml")
    assert bundle["stall_evidence"]["records"] == 0
    assert bundle["taxonomy"] is None
    assert bundle["taxonomy_error"] is None
    assert bundle["candidate_arms"]


def test_bundle_torn_final_line_skipped(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    lines = make_lines(3)
    text = "\n".join(json.dumps(ln) for ln in lines) + '\n{"torn'
    (run / "progress.jsonl").write_text(text)
    bundle = db.build_bundle(run)
    assert bundle["stall_evidence"]["records"] == 3


def test_bundle_profile_falls_back_to_manifest(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    (run / "run_manifest.json").write_text(json.dumps(
        {"profile": "configs/castlevania.yaml"}))
    write_progress(run / "progress.jsonl", make_lines(2))
    bundle = db.build_bundle(run)
    assert bundle["identity"]["profile"] == "configs/castlevania.yaml"
    assert "castlevania" in bundle["discriminator_cmd"]


def test_bundle_names_the_gap_when_no_writer_records_a_profile(tmp_path):
    """The shipped run manifest (write_run_manifest) has never emitted a
    `profile` or `profile_path` field — it records trainer provenance.
    So on a real run the manifest fallback finds nothing, and the bundle
    must SAY so in identity.profile_note with a null discriminator_cmd,
    rather than silently shipping profile=None as if the profile were
    merely unknown. (A manifest that DOES carry the key is honored —
    see the fallback test above, whose fixture writer does.)"""
    run = tmp_path / "run1"
    run.mkdir()
    (run / "run_manifest.json").write_text(json.dumps(
        {"game": "rygar", "rom_path": "roms/rygar.nes", "seed": 7}))
    write_progress(run / "progress.jsonl", make_lines(2))
    bundle = db.build_bundle(run)
    assert bundle["identity"]["profile"] is None
    assert bundle["discriminator_cmd"] is None
    note = bundle["identity"]["profile_note"]
    assert "no profile source" in note
    assert "never emitted" in note
    # And a run with no manifest at all gets the same named gap.
    run2 = tmp_path / "run2"
    run2.mkdir()
    write_progress(run2 / "progress.jsonl", make_lines(2))
    bundle2 = db.build_bundle(run2)
    assert bundle2["identity"]["profile_note"] is not None


def test_write_bundle_names_elapsed(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    write_progress(run / "progress.jsonl", make_lines(4))
    out = db.write_bundle(run, tmp_path / "bundles", "configs/x.yaml")
    assert out.exists()
    loaded = json.loads(out.read_text())
    assert loaded["stall_evidence"]["elapsed_s"] == 600 + 3 * 60
    assert out.name == "bundle_e000780.json" or out.name.startswith(
        "bundle_e")


# --------------------------------------------------------------------------
# taxonomy pass-through
# --------------------------------------------------------------------------

def test_taxonomy_runs_and_passthrough_abstention(tmp_path):
    """On the progress-only path the verdict degrades exactly the way
    wall_taxonomy says it must: a degraded floor class or an honest
    abstention, never a struck class, never GATED vocabulary."""
    run = tmp_path / "run1"
    run.mkdir()
    # INSUFFICIENT: too few records for the classifier's floor
    # (MIN_RECORDS = 12, WINDOW_RECORDS = 10).
    write_progress(run / "progress.jsonl", make_lines(2))
    bundle = db.build_bundle(run)
    assert bundle["taxonomy_error"] is None
    tax = bundle["taxonomy"]
    assert tax is not None
    assert tax["wall_class"] == wt.WallClass.INSUFFICIENT.value
    assert tax["degraded"] is True
    # The struck vocabulary may not reappear through the bundle.
    assert "gated" not in json.dumps(tax).lower()


def test_taxonomy_indeterminate_carries_missing_fields(tmp_path):
    """A long stalled run (past the record floor and the effort floor)
    reaches the terminal abstention, which names every field the
    progress-only path lacked — the archive frontier among them."""
    run = tmp_path / "run1"
    run.mkdir()
    # 13 records past MIN_RECORDS=12, window_steps past
    # EFFORT_MIN_STEPS=250k over the trailing WINDOW_RECORDS=10
    # (40k steps/line x 10 = 400k).
    write_progress(run / "progress.jsonl",
                   make_lines(13, cells=5000, flat=9,
                              steps_start=1_000_000, steps_step=40_000))
    bundle = db.build_bundle(run)
    tax = bundle["taxonomy"]
    assert tax is not None
    assert tax["wall_class"] == wt.WallClass.INDETERMINATE.value
    assert tax["degraded"] is True
    assert "frontier_bucket_cells" in tax["missing"]
    assert "gated" not in json.dumps(tax).lower()


def test_taxonomy_resolved_beats_stall(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    write_progress(run / "progress.jsonl", make_lines(40, solutions=1))
    bundle = db.build_bundle(run)
    assert bundle["taxonomy"]["wall_class"] == wt.WallClass.RESOLVED.value


def test_taxonomy_error_recorded_not_raised(tmp_path, monkeypatch):
    run = tmp_path / "run1"
    run.mkdir()
    write_progress(run / "progress.jsonl", make_lines(5))

    def boom(*a, **k):
        raise RuntimeError("taxonomy exploded")

    monkeypatch.setattr(wt, "telemetry_from_paths", boom)
    bundle = db.build_bundle(run)
    assert bundle["taxonomy"] is None
    assert bundle["taxonomy_error"] is not None
    assert "taxonomy exploded" in bundle["taxonomy_error"]


# --------------------------------------------------------------------------
# c_local is carried verbatim, never back-filled
# --------------------------------------------------------------------------

def test_c_local_carried_when_present(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    write_progress(run / "progress.jsonl",
                   make_lines(4, c_local=77, c_local_band=12,
                              c_local_delta=5))
    ev = db.build_bundle(run)["stall_evidence"]
    assert ev["c_local"] == 77
    assert ev["c_local_band"] == 12
    assert ev["c_local_delta"] == 5


def test_c_local_absent_means_absent(tmp_path):
    run = tmp_path / "run1"
    run.mkdir()
    write_progress(run / "progress.jsonl", make_lines(4))
    ev = db.build_bundle(run)["stall_evidence"]
    assert "c_local" not in ev


# --------------------------------------------------------------------------
# the advisory arm table
# --------------------------------------------------------------------------

def test_arm_table_rows_are_complete():
    for arm in db.ARM_TABLE:
        assert {"name", "flags", "self_arming", "wall_class",
                "precondition", "needs"} <= set(arm)


def test_arm_status_unmeasured_when_evidence_missing():
    for arm in db.ARM_TABLE:
        if arm["needs"]:
            assert db.arm_status(arm, {}) == db.UNMEASURED
        else:
            # A row with no measurable precondition has no opinion.
            assert db.arm_status(arm, {}) == db.UNMEASURED


def test_arm_status_flips_on_pinned_frontier():
    inv = next(a for a in db.ARM_TABLE if a["name"] == "heuristic-inversion")
    assert db.arm_status(inv, {"stall_flat_windows": 0}) == db.NOT_MET
    assert db.arm_status(inv, {"stall_flat_windows": 2}) == db.MET
    ortho = next(a for a in db.ARM_TABLE if a["name"] == "ortho")
    assert db.arm_status(ortho, {"stall_flat_windows": 2}) == db.NOT_MET
    assert db.arm_status(ortho, {"stall_flat_windows": 2,
                                 "max_gx_in_max_area": 9}) == db.MET


def test_candidate_arms_every_row_scored():
    ev = {"stall_flat_windows": 2, "max_gx_in_max_area": 9, "max_sect": 1}
    rows = db.candidate_arms(ev)
    assert len(rows) == len(db.ARM_TABLE)
    assert all(r["status"] != db.UNMEASURED
               for r in rows if r["name"] in
               ("heuristic-inversion", "ortho", "lock-objective"))
    # The rows with no shipped measurement stay honest about it.
    names = {r["name"] for r in rows if r["status"] == db.UNMEASURED}
    assert "coverage-recipes" in names
    assert "barren-filter" in names
    assert "hold-macros" in names


def test_unmeasured_is_not_not_met():
    """The three-valued vocabulary is load-bearing: an instrument that
    never looked must not be reported as having ruled an arm out."""
    assert db.UNMEASURED != db.NOT_MET
    assert db.UNMEASURED != db.MET
