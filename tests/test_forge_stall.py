"""src/forge/stall.py -- the STALLED verdict, both kinds.

FORGE_SPEC_2026-09-01.md §2a. Each test is revert-verified against a
named corruption (in the test's own docstring) and, where the real
cv_hall/contra_wall data on disk is the fixture, checked against
numbers pulled straight from the repo's own runs/ directory rather than
hand-picked constants -- so a future edit to those receipts is a
red test, not a silently-stale one.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.forge.stall import (  # noqa: E402
    EFFORT_MIN_STEPS, FROZEN_WINDOWS_MAX, MIN_MEMBER_ELAPSED_S,
    archive_verdict, campaign_verdict,
)
from tests.skip_gates import requires  # noqa: E402

# The two tests below read run data off the real repo root. runs/ is gitignored
# (.gitignore:86), so a clean clone carries no member run directories. Each
# test gates on the files it reads that a clean clone actually lacks, not on
# the repo root, which is always present and therefore gates nothing.
CV_HALL_TAIL = "runs/cv_hall_ortho_ctrl/progress.jsonl"
# One member's data per wall. The two wall manifests those members belong to,
# runs/forge/walls/{cv_hall,contra_wall}.json, are TRACKED despite the runs/
# ignore (git ls-files runs/forge lists both), so every clone carries them and
# gating on them would gate nothing. What a clean clone lacks is the member
# dirs the manifests point at: campaign_verdict then measures nothing and
# returns UNMEASURED, which is the STALLED != UNMEASURED failure this gate
# turns into a skip.
WALL_MEMBER_DATA = (
    "runs/cv_hall_ortho_a/roots.json",
    "runs/contra_wall/A1/boundary_probe.json",
)


def test_frozen_windows_max_and_effort_min_steps_match_wall_taxonomy():
    """src/forge/stall.py deliberately DUPLICATES these two constants
    rather than importing src.training.wall_taxonomy (that module is
    kept runtime-inert on purpose; importing it from src/forge/ would
    fail tests/test_wall_taxonomy.py::test_module_is_not_wired_into_any_
    runtime_dispatch by name). This is the tripwire that keeps the
    duplicate honest: tests/ is exempt from that isolation guard, so
    this file may import wall_taxonomy directly to compare values.

    Revert-verify: change stall.py's FROZEN_WINDOWS_MAX to 11 (or
    EFFORT_MIN_STEPS to any other value) and this fails.
    """
    from src.training import wall_taxonomy as wt

    assert FROZEN_WINDOWS_MAX == wt.FROZEN_WINDOWS_MAX
    assert EFFORT_MIN_STEPS == wt.EFFORT_MIN_STEPS


# --------------------------------------------------------------- archive

def test_archive_verdict_stalled_at_threshold():
    """One baseline row (primes the watchdog) plus 12 flat rows at the
    same cell count, steps clearing EFFORT_MIN_STEPS -> STALLED with
    evidence.flat_windows == 12.

    Revert-verify: change the `>=` on flat_windows in archive_verdict to
    `>` and this fails -- 12 flat rows would then read WATCHING, not
    STALLED, at exactly the threshold this test pins.
    """
    tail = [{"cells": 500, "steps": 100}]
    for i in range(12):
        tail.append({"cells": 500, "steps": 100 + (i + 1) * 25_000})
    v = archive_verdict(tail, wall_id="w")
    assert v["verdict"] == "STALLED"
    assert v["kind"] == "archive"
    assert v["evidence"]["flat_windows"] == 12
    assert v["evidence"]["steps"] >= 250_000


def test_archive_verdict_watching_when_windows_clear_but_effort_short():
    """12 flat windows (clears FROZEN_WINDOWS_MAX) but cumulative steps
    stay under EFFORT_MIN_STEPS -> WATCHING, not STALLED. Pins the second
    conjunct in archive_verdict's STALLED test as load-bearing on its own.

    Revert-verify: drop the `and steps >= effort_min_steps` conjunct from
    archive_verdict (STALLED on flat_windows alone) and this fails --
    with 12 flat windows and steps well under the effort floor it would
    read STALLED instead of WATCHING.
    """
    tail = [{"cells": 500, "steps": 100}]
    for i in range(12):
        tail.append({"cells": 500, "steps": 100 + (i + 1) * 2_000})
    v = archive_verdict(tail, wall_id="w")
    assert v["evidence"]["flat_windows"] == 12
    assert v["evidence"]["steps"] < 250_000
    assert v["verdict"] == "WATCHING"
    assert v["evidence"]["steps"] == tail[-1]["steps"]


def test_archive_verdict_watching_at_two_flat_windows():
    """A short tail -- one baseline row plus 2 flat rows -- clears the
    WATCHING floor (flat_windows>=2) without going near STALLED's
    thresholds.

    Revert-verify: change the `>=` on the WATCHING branch's flat_windows
    check to `>` and this fails -- 2 flat windows would then read
    ADVANCING instead of WATCHING at exactly the threshold this test pins.
    """
    tail = [{"cells": 10, "steps": 5}, {"cells": 10, "steps": 6}, {"cells": 10, "steps": 7}]
    v = archive_verdict(tail, wall_id="w")
    assert v["evidence"]["flat_windows"] == 2
    assert v["verdict"] == "WATCHING"


@requires(CV_HALL_TAIL)
def test_archive_verdict_advancing_on_real_cv_hall_tail():
    """The real last 5 rows of runs/cv_hall_ortho_ctrl/progress.jsonl --
    cells strictly increasing every row -- must replay to ADVANCING.

    Revert-verify: hardcode the verdict to "STALLED" inside
    archive_verdict and this fails against real, still-growing data.
    """
    lines = (ROOT / "runs" / "cv_hall_ortho_ctrl" / "progress.jsonl").read_text().splitlines()
    tail = [json.loads(line) for line in lines[-5:]]
    assert tail == sorted(tail, key=lambda r: r["cells"]), (
        "fixture assumption broken: the real tail is no longer monotone "
        "increasing in cells -- re-pick the tail rows for this test")
    v = archive_verdict(tail, wall_id="cv_hall_ortho_ctrl")
    assert v["verdict"] == "ADVANCING"
    assert v["evidence"]["flat_windows"] == 0


def test_archive_verdict_unmeasured_on_empty_tail():
    """Zero rows -> UNMEASURED, never ADVANCING.

    Revert-verify: change the empty-tail branch's default verdict to
    "ADVANCING" and this fails.
    """
    v = archive_verdict([], wall_id="w")
    assert v["verdict"] == "UNMEASURED"
    assert v["verdict"] != "ADVANCING"


# -------------------------------------------------------------- campaign

def _write_progress_member(d: Path, *, cells: int, solutions: int,
                            steps: int, best_score: int,
                            roots_bytes: bytes,
                            elapsed_s=5401) -> None:
    # elapsed_s defaults to the real cv_hall members' own reading (5401),
    # not the 100 it used to hardcode: Clause A (spec addendum
    # 2026-09-03) gates a member's NO-ADVANCE reading on its clock, and
    # a fixture family standing in for a stalled wall has to have run
    # long enough for "stalled" to mean anything.
    d.mkdir(parents=True, exist_ok=True)
    row = {"t": "2026-01-01T00:00:00", "elapsed_s": elapsed_s, "cells": cells,
           "max_area": 0, "max_gx_in_max_area": best_score, "max_sect": 0,
           "solutions": solutions, "best_sol_actions": None,
           "steps": steps, "sps": 1000, "stall_flat_windows": 0}
    (d / "progress.jsonl").write_text(json.dumps(row) + "\n")
    (d / "archive.stats.json").write_text(json.dumps({"best_score": best_score}))
    (d / "roots.json").write_bytes(roots_bytes)


def _write_receipt_member(d: Path, name: str, fields: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(fields))


def test_campaign_stalled_on_progress_shaped_family(tmp_path):
    """Three fixture dirs, byte-identical roots.json, best_score/
    solutions matching the real cv_hall shape -> STALLED,
    terminal_runs:3, distinct_roots:1.

    Revert-verify: change the root-id computation from
    sha256(roots.json bytes) to counting directories instead (so three
    distinct dirs always read distinct_roots:3) -- the assertion below
    on distinct_roots==1 then fails even though terminal_runs stays 3.
    """
    roots = b'{"root": "entrance_after_2.state"}'
    for name in ("m1", "m2", "m3"):
        _write_progress_member(tmp_path / name, cells=131561, solutions=0,
                                steps=8_000_000, best_score=767,
                                roots_bytes=roots)
    manifest = {
        "wall_id": "fixture_cv", "prior_best": 767,
        "prior_best_replay_verified": False,
        "members": [{"dir": n, "shape": "progress"} for n in ("m1", "m2", "m3")],
    }
    v = campaign_verdict(manifest, repo=tmp_path)
    assert v["verdict"] == "STALLED"
    assert v["evidence"]["terminal_runs"] == 3
    assert v["evidence"]["advances"] == 0
    assert v["evidence"]["distinct_roots"] == 1
    assert v["degraded"] is True


def test_campaign_stalled_on_receipt_family_with_prose_only_member(tmp_path):
    """Three falsy-boolean receipts (beat_3072: false) plus one receipt
    whose only field is a prose "verdict" string (no boolean terminal
    field) -> STALLED, terminal_runs:3, members_unmeasured:["A4"].

    Revert-verify: in _member_receipt, treat a non-boolean/missing
    terminal_field value as falsy (parse the prose as terminal_no_advance
    anyway) instead of returning unmeasured -- terminal_runs becomes 4
    and members_unmeasured / missing go empty, and both assertions below
    fail.
    """
    for name in ("A1", "A2", "A3"):
        _write_receipt_member(tmp_path / name, "r.json",
                               {"beat_3072": False, "global_max_gx": 3072})
    _write_receipt_member(tmp_path / "A4", "r.json",
                           {"verdict": "FALSIFIED at this budget"})
    manifest = {
        "wall_id": "fixture_contra", "prior_best": 3072,
        "prior_best_replay_verified": True,
        "members": [
            {"dir": "A1", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat_3072", "best_field": "global_max_gx",
             "root_family": "solve20"},
            {"dir": "A2", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat_3072", "best_field": "global_max_gx",
             "root_family": "solve20"},
            {"dir": "A3", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat_3072", "best_field": "global_max_gx",
             "root_family": "head_wall"},
            {"dir": "A4", "shape": "receipt", "receipt": "r.json",
             "terminal_field": None, "best_field": None,
             "root_family": "solve20"},
        ],
    }
    v = campaign_verdict(manifest, repo=tmp_path)
    assert v["verdict"] == "STALLED"
    assert v["evidence"]["terminal_runs"] == 3
    assert v["evidence"]["members_unmeasured"] == ["A4"]
    assert v["missing"], "A4's gap must be named in `missing`, not omitted"


def test_campaign_advancing_when_one_member_beats_prior(tmp_path):
    """One receipt member's best_field beats prior_best (800 > 767) ->
    ADVANCING, regardless of how many other members are terminal.

    Revert-verify: drop the `best_seen > prior_best` half of the advance
    test in campaign_verdict (only "solutions > 0" left) and this fails,
    since none of these fixture members ever report a solutions field.
    """
    _write_receipt_member(tmp_path / "beats", "r.json", {"score": 800})
    _write_receipt_member(tmp_path / "flat1", "r.json", {"score": 767})
    _write_receipt_member(tmp_path / "flat2", "r.json", {"score": 767})
    manifest = {
        "wall_id": "fixture_advance", "prior_best": 767,
        "prior_best_replay_verified": True,
        "members": [
            {"dir": "beats", "shape": "receipt", "receipt": "r.json",
             "terminal_field": None, "best_field": "score",
             "root_family": "x"},
            {"dir": "flat1", "shape": "receipt", "receipt": "r.json",
             "terminal_field": None, "best_field": "score",
             "root_family": "x"},
            {"dir": "flat2", "shape": "receipt", "receipt": "r.json",
             "terminal_field": None, "best_field": "score",
             "root_family": "x"},
        ],
    }
    v = campaign_verdict(manifest, repo=tmp_path)
    assert v["verdict"] == "ADVANCING"
    assert v["evidence"]["advances"] == 1


def test_campaign_watching_below_min_terminal(tmp_path):
    """Two terminal (no-advance) progress members, no advances --
    terminal_runs:2 sits under MIN_TERMINAL (3), so the wall reads
    WATCHING, not STALLED.

    Revert-verify: change MIN_TERMINAL in stall.py from 3 to 2 and this
    fails -- two terminal members would then clear the (lowered)
    threshold and the wall reads STALLED instead.
    """
    roots = b'{"root": "entrance_after_2.state"}'
    for name in ("m1", "m2"):
        _write_progress_member(tmp_path / name, cells=131561, solutions=0,
                                steps=8_000_000, best_score=767,
                                roots_bytes=roots)
    manifest = {
        "wall_id": "fixture_watching", "prior_best": 767,
        "prior_best_replay_verified": True,
        "members": [{"dir": n, "shape": "progress"} for n in ("m1", "m2")],
    }
    v = campaign_verdict(manifest, repo=tmp_path)
    assert v["verdict"] == "WATCHING"
    assert v["evidence"]["terminal_runs"] == 2
    assert v["evidence"]["advances"] == 0


def test_campaign_not_degraded_when_fully_measured_and_replay_verified(tmp_path):
    """A family with prior_best_replay_verified True and every member
    parsed (none unmeasured) must read degraded:False -- the only prior
    coverage of `degraded` pinned it True (both existing assertions),
    so the False side of the flag was never proven reachable.

    Revert-verify: hardcode `degraded = True` in campaign_verdict (in
    place of the `(not prior_best_replay_verified) or
    bool(members_unmeasured)` expression) and this fails.
    """
    roots = b'{"root": "entrance_after_2.state"}'
    for name in ("m1", "m2", "m3"):
        _write_progress_member(tmp_path / name, cells=131561, solutions=0,
                                steps=8_000_000, best_score=767,
                                roots_bytes=roots)
    manifest = {
        "wall_id": "fixture_not_degraded", "prior_best": 767,
        "prior_best_replay_verified": True,
        "members": [{"dir": n, "shape": "progress"} for n in ("m1", "m2", "m3")],
    }
    v = campaign_verdict(manifest, repo=tmp_path)
    assert v["verdict"] == "STALLED"
    assert v["evidence"]["members_unmeasured"] == []
    assert v["degraded"] is False


def test_campaign_unreadable_member_drops_to_missing_not_terminal(tmp_path):
    """A manifest member whose directory has no progress.jsonl (the
    spec's PASS/FAIL/VOID table for this piece, FORGE_SPEC_2026-09-01.md
    row (a): "A member's files unreadable -> member in `missing`; if
    that drops a wall below MIN_TERMINAL the row is VOID (reported), not
    FAIL") is recorded in `missing`, counted as neither terminal nor
    advancing, and -- with only 2 of what would otherwise be 3 terminal
    members -- drops the wall from what would be STALLED to WATCHING.

    Revert-verify: in campaign_verdict, replace the unreadable-member
    `continue` with `terminal_runs += 1` (treat an unreadable member as
    terminal instead of dropping it) and this fails -- terminal_runs
    becomes 3 and the wall reads STALLED.
    """
    roots = b'{"root": "entrance_after_2.state"}'
    for name in ("m1", "m2"):
        _write_progress_member(tmp_path / name, cells=131561, solutions=0,
                                steps=8_000_000, best_score=767,
                                roots_bytes=roots)
    manifest = {
        "wall_id": "fixture_missing_member", "prior_best": 767,
        "prior_best_replay_verified": True,
        "members": [{"dir": n, "shape": "progress"} for n in ("m1", "m2", "ghost")],
    }
    v = campaign_verdict(manifest, repo=tmp_path)
    assert v["verdict"] == "WATCHING"
    assert v["evidence"]["terminal_runs"] == 2
    assert v["evidence"]["advances"] == 0
    assert any(entry.startswith("ghost: unreadable") for entry in v["missing"])


@requires(*WALL_MEMBER_DATA)
def test_campaign_verdict_matches_real_cv_hall_and_contra_wall_manifests():
    """The two manifests the build lands (runs/forge/walls/{cv_hall,
    contra_wall}.json) against the real repo data, pinned to the exact
    numbers FORGE_SPEC_2026-09-01.md §4 row (a) pre-registers.

    Revert-verify: change _member_progress's root-id computation from
    sha256(roots.json bytes) to str(dir_path) (same corruption as
    test_campaign_stalled_on_progress_shaped_family, exercised here
    against the real on-disk cv_hall manifest instead of a fixture) --
    cv_hall's three real member dirs are of course all distinct paths,
    so distinct_roots becomes 3 and the assertion below fails.
    """
    from src.forge.stall import load_wall_manifest

    cv = campaign_verdict(load_wall_manifest("cv_hall"), repo=ROOT)
    assert cv["verdict"] == "STALLED"
    assert cv["evidence"]["terminal_runs"] == 3
    assert cv["evidence"]["advances"] == 0
    assert cv["evidence"]["distinct_roots"] == 1
    assert cv["degraded"] is True

    # Clause A: the floor was re-derived from these three readings, and
    # the shortest of them sits one second above it. If a future member
    # lands under the floor the wall stops reading STALLED, which is the
    # point, and this assertion says so before the verdict does.
    assert min(cv["evidence"]["elapsed_s"]) >= MIN_MEMBER_ELAPSED_S
    assert cv["evidence"]["members_below_elapsed_floor"] == []
    assert cv["threshold"]["MIN_MEMBER_ELAPSED_S"] == MIN_MEMBER_ELAPSED_S

    contra = campaign_verdict(load_wall_manifest("contra_wall"), repo=ROOT)
    assert contra["verdict"] == "STALLED"
    assert contra["evidence"]["terminal_runs"] == 7
    assert contra["evidence"]["distinct_roots"] == 2
    assert contra["evidence"]["members_unmeasured"] == ["A4"]


def test_campaign_member_below_the_elapsed_floor_is_not_terminal(tmp_path):
    """Clause A (FORGE_SPEC addendum, 2026-09-03). Three
    progress-shaped members with no advance between them, but each
    stopped after 600 seconds: MIN_TERMINAL counts three and would have
    read STALLED, which cannot tell three runs that hit a wall from
    three runs that ran out of clock. Under the floor each member is
    UNMEASURED instead, `terminal_runs` is 0, the wall reads UNMEASURED
    rather than STALLED, every member is named in
    `members_below_elapsed_floor`, and the verdict is `degraded`.

    Revert-verify: remove the `elapsed_s is None or elapsed_s <
    min_elapsed_s` branch from `_member_progress` (restore the
    unconditional `terminal_no_advance`) and this fails by name at
    `verdict == "UNMEASURED"`, reading STALLED with `terminal_runs` 3.
    """
    roots = b'{"root": "entrance_after_2.state"}'
    for name in ("m1", "m2", "m3"):
        _write_progress_member(tmp_path / name, cells=131561, solutions=0,
                                steps=8_000_000, best_score=767,
                                roots_bytes=roots, elapsed_s=600)
    manifest = {
        "wall_id": "fixture_short", "prior_best": 767,
        "prior_best_replay_verified": True,
        "members": [{"dir": n, "shape": "progress"} for n in ("m1", "m2", "m3")],
    }
    v = campaign_verdict(manifest, repo=tmp_path)

    assert v["verdict"] == "UNMEASURED"
    assert v["evidence"]["terminal_runs"] == 0
    assert v["evidence"]["advances"] == 0
    assert v["evidence"]["members_below_elapsed_floor"] == ["m1", "m2", "m3"]
    assert v["evidence"]["members_unmeasured"] == ["m1", "m2", "m3"]
    assert v["evidence"]["elapsed_s"] == [600, 600, 600]
    assert v["threshold"]["MIN_MEMBER_ELAPSED_S"] == MIN_MEMBER_ELAPSED_S
    assert v["degraded"] is True
    assert any("elapsed_s" in m and "floor" in m for m in v["missing"])

    # One second over the floor is over the floor: the same family, with
    # the clock the real cv_hall members recorded, still reads STALLED.
    for name in ("m1", "m2", "m3"):
        _write_progress_member(tmp_path / name, cells=131561, solutions=0,
                                steps=8_000_000, best_score=767,
                                roots_bytes=roots,
                                elapsed_s=MIN_MEMBER_ELAPSED_S + 1)
    over = campaign_verdict(manifest, repo=tmp_path)
    assert over["verdict"] == "STALLED"
    assert over["evidence"]["terminal_runs"] == 3
    assert over["evidence"]["members_below_elapsed_floor"] == []


def test_campaign_member_with_no_elapsed_reading_is_not_terminal(tmp_path):
    """A progress tail that carries no numeric `elapsed_s` at all
    supplies no clock, and an absent reading is not a reading that
    passed. The member is UNMEASURED rather than terminal, exactly like
    one under the floor, and `advance` is still read from it: a short or
    unclocked run that beat `prior_best` still disproves a wall, and
    only the no-advance reading needs the clock behind it.

    Revert-verify: default the missing value to the floor
    (`elapsed_s = raw_elapsed if isinstance(...) else min_elapsed_s`)
    and this fails by name at `terminal_runs == 0`, reading 2.
    """
    roots = b'{"root": "entrance_after_2.state"}'
    for name in ("m1", "m2"):
        _write_progress_member(tmp_path / name, cells=1000, solutions=0,
                                steps=8_000_000, best_score=767,
                                roots_bytes=roots, elapsed_s=None)
    # A third member with no clock that DID beat prior_best: advance is
    # a blanket rule and is not gated on the floor.
    _write_progress_member(tmp_path / "m3", cells=1000, solutions=0,
                            steps=8_000_000, best_score=800,
                            roots_bytes=roots, elapsed_s=None)
    manifest = {
        "wall_id": "fixture_noclock", "prior_best": 767,
        "prior_best_replay_verified": True,
        "members": [{"dir": n, "shape": "progress"} for n in ("m1", "m2", "m3")],
    }
    v = campaign_verdict(manifest, repo=tmp_path)

    assert v["evidence"]["terminal_runs"] == 0
    assert v["evidence"]["advances"] == 1
    assert v["verdict"] == "ADVANCING"
    assert v["evidence"]["members_below_elapsed_floor"] == ["m1", "m2", "m3"]
    assert v["evidence"]["elapsed_s"] == []
    assert v["degraded"] is True

# ------------------------------------------------------------------ wiring

def test_engine_journal_byte_identical_without_forge_flag(tmp_path, monkeypatch):
    """tick(dry=True) with a STALLED wall manifest sitting on disk, the
    Forge module fully importable, but `--forge` (forge=False, the
    default) absent: the journal is exactly the one "idle" row a
    pre-Forge engine would have written -- byte-identical.

    Revert-verify: in tick(), change `if forge: stall_check(state, repo)`
    to call stall_check(state, repo) unconditionally -- the STALLED
    fixture wall then journals an extra "stall_verdict" row before the
    idle row and this fails.
    """
    import scripts.engine_driver as ed

    engine_dir = tmp_path / "engine"
    monkeypatch.setattr(ed, "ENGINE_DIR", engine_dir)
    monkeypatch.setattr(ed, "JOURNAL", engine_dir / "journal.jsonl")
    monkeypatch.setattr(ed, "STATE_PATH", engine_dir / "state.json")
    monkeypatch.setattr(ed, "STALL_RECEIPTS", engine_dir / "stall_receipts.jsonl")
    monkeypatch.setattr(ed, "emulator_busy", lambda: None)
    monkeypatch.setattr(ed, "plan", lambda state, repo=ed.REPO, emulator_only=None: None)
    # Freeze journal()'s timestamp so the "byte-identical" claim below is
    # a literal byte comparison, not a same-shape-minus-clock one.
    monkeypatch.setattr(ed.time, "time", lambda: 1735689600.0)

    walls_dir = tmp_path / "runs" / "forge" / "walls"
    walls_dir.mkdir(parents=True)
    stalled_manifest = {
        "wall_id": "fixture_wall", "prior_best": 767,
        "prior_best_replay_verified": True,
        "members": [
            {"dir": "m1", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat", "best_field": "score",
             "root_family": "x"},
            {"dir": "m2", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat", "best_field": "score",
             "root_family": "x"},
            {"dir": "m3", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat", "best_field": "score",
             "root_family": "x"},
        ],
    }
    (walls_dir / "fixture_wall.json").write_text(json.dumps(stalled_manifest))
    for name in ("m1", "m2", "m3"):
        _write_receipt_member(tmp_path / name, "r.json",
                               {"beat": False, "score": 700})

    state = {"attempts": {}, "consecutive_failures": 0, "halted": None,
             "running": None, "completed": {}}
    rec = ed.tick(state, repo=tmp_path, dry=True, forge=False)

    assert rec["decision"] == "idle"
    journal_bytes = ed.JOURNAL.read_bytes()
    expected = (json.dumps({"type": "tick", "decision": "idle",
                             "reason": "nothing left in the computed plan",
                             "t": 1735689600.0})
                + "\n").encode()
    assert journal_bytes == expected
    assert not ed.STALL_RECEIPTS.exists()
    assert "stalled_notified" not in state


def test_stall_check_survives_malformed_manifest(tmp_path, monkeypatch):
    """A malformed wall manifest (missing "wall_id", which campaign_verdict
    reads unconditionally with `manifest["wall_id"]`) must not stop the
    engine. stall_check's own try/except covers only json.loads(); the
    wall_id lookup and campaign_verdict() call for each manifest sat
    outside it, so a bad manifest under runs/forge/walls/ raised straight
    through stall_check -> tick() -> the while-True loop in main(), which
    has no try around tick() either.

    A second, well-formed manifest is glob-sorted after the bad one, to
    prove the bad manifest is skipped rather than aborting the whole scan.

    Revert-verify: move the `try/except Exception` back to wrapping only
    the campaign_verdict() call's neighbor (i.e. drop the except around
    campaign_verdict) and this fails with KeyError('wall_id') instead of
    the tick record and journal row asserted below.
    """
    import scripts.engine_driver as ed

    engine_dir = tmp_path / "engine"
    monkeypatch.setattr(ed, "ENGINE_DIR", engine_dir)
    monkeypatch.setattr(ed, "JOURNAL", engine_dir / "journal.jsonl")
    monkeypatch.setattr(ed, "STATE_PATH", engine_dir / "state.json")
    monkeypatch.setattr(ed, "STALL_RECEIPTS", engine_dir / "stall_receipts.jsonl")
    monkeypatch.setattr(ed, "emulator_busy", lambda: None)
    monkeypatch.setattr(ed, "plan", lambda state, repo=ed.REPO, emulator_only=None: None)
    monkeypatch.setattr(ed.time, "time", lambda: 1735689600.0)

    walls_dir = tmp_path / "runs" / "forge" / "walls"
    walls_dir.mkdir(parents=True)

    # Malformed: no "wall_id" key. campaign_verdict does manifest["wall_id"]
    # unconditionally (stall.py:235) -- KeyError, not a parse failure
    # json.loads would ever raise.
    (walls_dir / "bad_wall.json").write_text(json.dumps(
        {"prior_best": 100, "members": []}))

    # Well-formed, sorts after "bad_wall.json", proves the scan continues.
    _write_receipt_member(tmp_path / "beats", "r.json", {"score": 800})
    (walls_dir / "good_wall.json").write_text(json.dumps({
        "wall_id": "fixture_good", "prior_best": 767,
        "prior_best_replay_verified": True,
        "members": [
            {"dir": "beats", "shape": "receipt", "receipt": "r.json",
             "terminal_field": None, "best_field": "score",
             "root_family": "x"},
        ],
    }))

    state = {"attempts": {}, "consecutive_failures": 0, "halted": None,
             "running": None, "completed": {}}

    rec = ed.tick(state, repo=tmp_path, dry=True, forge=True)

    assert rec["decision"] == "idle"

    lines = [json.loads(line) for line in ed.JOURNAL.read_text().splitlines()]
    skip_rows = [r for r in lines if r.get("type") == "stall_check_error"]
    assert len(skip_rows) == 1
    assert skip_rows[0]["manifest"].endswith("bad_wall.json")

    # The well-formed manifest after it was still scanned: ADVANCING
    # verdicts never latch stalled_notified, but a wrong per-manifest
    # exception guard would have stopped the loop before reaching it,
    # and the journal would carry no trace it was ever read.
    assert "fixture_good" not in state.get("stalled_notified", {})


# ------------------------------------------------------- engine consumers

def test_a_newly_stalled_wall_routes_its_diagnosis_brief(tmp_path, monkeypatch):
    """The STALLED stream's first consumer. forge=True, plan exhausted, a
    wall reads STALLED for the first time: tick() routes
    stall_diag_<wall_id> (scripts/diagnose_stall.py --run <member>
    --out runs/engine/stall_brief_<wall_id>.md) and the journal carries
    the routing row. The diagnosis is the read-only token work a
    stalled wall earns instead of another burst into the same wall.

    Revert-verify: delete the `if action is None and forge and stalled`
    routing block in tick() -- the tick reads "idle" and no
    stall_diag_routed row is journaled.
    """
    import scripts.engine_driver as ed

    engine_dir = tmp_path / "engine"
    monkeypatch.setattr(ed, "ENGINE_DIR", engine_dir)
    monkeypatch.setattr(ed, "JOURNAL", engine_dir / "journal.jsonl")
    monkeypatch.setattr(ed, "STATE_PATH", engine_dir / "state.json")
    monkeypatch.setattr(ed, "STALL_RECEIPTS", engine_dir / "stall_receipts.jsonl")
    monkeypatch.setattr(ed, "emulator_busy", lambda: None)
    monkeypatch.setattr(ed, "plan", lambda state, repo=ed.REPO, emulator_only=None: None)
    notified: list[tuple[str, str]] = []
    monkeypatch.setattr(ed, "_notify", lambda t, m: notified.append((t, m)))

    walls_dir = tmp_path / "runs" / "forge" / "walls"
    walls_dir.mkdir(parents=True)
    (walls_dir / "fixture_wall.json").write_text(json.dumps({
        "wall_id": "fixture_wall", "prior_best": 767,
        "prior_best_replay_verified": True,
        "members": [
            {"dir": "m1", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat", "best_field": "score",
             "root_family": "x"},
            {"dir": "m2", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat", "best_field": "score",
             "root_family": "x"},
            {"dir": "m3", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat", "best_field": "score",
             "root_family": "x"},
        ],
    }))
    for name in ("m1", "m2", "m3"):
        _write_receipt_member(tmp_path / name, "r.json",
                               {"beat": False, "score": 700})

    state = {"attempts": {}, "consecutive_failures": 0, "halted": None,
             "running": None, "completed": {}}
    rec = ed.tick(state, repo=tmp_path, dry=True, forge=True)

    assert rec["decision"] == "dry-run"
    assert rec["action"] == "stall_diag_fixture_wall"
    rows = [json.loads(l) for l in ed.JOURNAL.read_text().splitlines()]
    routed = [r for r in rows if r.get("type") == "stall_diag_routed"]
    assert len(routed) == 1 and routed[0]["wall_id"] == "fixture_wall"
    # The verdict reached the receipt stream AND the owner's screen --
    # write-only streams are how receipts die.
    assert ed.STALL_RECEIPTS.exists()
    assert any("fixture_wall" in t for t, _ in notified)
    # The latch governs journal/receipt/notify, not routing: a
    # transition tick that found the plan busy must not cost the wall
    # its brief, so a steady-STALLED wall whose brief still does not
    # exist is routed again on the next exhausted tick. (Dry-run never
    # consumes attempts, so the retry here is unbounded exactly the way
    # a real run's is not.)
    rec2 = ed.tick(state, repo=tmp_path, dry=True, forge=True)
    assert rec2["decision"] == "dry-run"
    assert rec2["action"] == "stall_diag_fixture_wall"
    routed2 = [json.loads(l) for l in ed.JOURNAL.read_text().splitlines()
               if json.loads(l).get("type") == "stall_diag_routed"]
    assert len(routed2) == 2

    # Once the brief exists, the wall is done: no re-route, and the
    # tick reads idle again.
    brief = engine_dir / "stall_brief_fixture_wall.md"
    brief.write_text("# fixture brief\n")
    rec3 = ed.tick(state, repo=tmp_path, dry=True, forge=True)
    assert rec3["decision"] == "idle"

    # A diagnosis that kept failing walks into the attempts cap and
    # stops routing -- bounded retry, not an unbounded crash-loop.
    brief.unlink()
    state["attempts"] = {"stall_diag_fixture_wall": ed.MAX_ATTEMPTS_PER_ACTION}
    rec4 = ed.tick(state, repo=tmp_path, dry=True, forge=True)
    assert rec4["decision"] == "idle"


def test_the_diagnosis_never_displaces_the_plan(tmp_path, monkeypatch):
    """Plan has work and a wall newly reads STALLED in the same tick:
    the plan's action launches and the diagnosis waits -- a stalled wall
    routes its own arm when the plan is exhausted; it never preempts the
    pipeline the engine already chose.

    Revert-verify: move the routing block above the
    `if not launchable(action)` fallback (or drop the
    `action is None` guard) -- tick() launches stall_diag_* here.
    """
    import scripts.engine_driver as ed

    engine_dir = tmp_path / "engine"
    monkeypatch.setattr(ed, "ENGINE_DIR", engine_dir)
    monkeypatch.setattr(ed, "JOURNAL", engine_dir / "journal.jsonl")
    monkeypatch.setattr(ed, "STATE_PATH", engine_dir / "state.json")
    monkeypatch.setattr(ed, "STALL_RECEIPTS", engine_dir / "stall_receipts.jsonl")
    monkeypatch.setattr(ed, "emulator_busy", lambda: None)
    monkeypatch.setattr(ed, "_notify", lambda t, m: None)
    planned = ed.Action(id="plan_action", kind="suite",
                        cmd=["scripts/suite_check.py"],
                        needs_emulator=False, gate="suite")
    monkeypatch.setattr(ed, "plan",
                        lambda state, repo=ed.REPO, emulator_only=None: planned)

    walls_dir = tmp_path / "runs" / "forge" / "walls"
    walls_dir.mkdir(parents=True)
    (walls_dir / "fixture_wall.json").write_text(json.dumps({
        "wall_id": "fixture_wall", "prior_best": 767,
        "prior_best_replay_verified": True,
        "members": [
            {"dir": "m1", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat", "best_field": "score",
             "root_family": "x"},
            {"dir": "m2", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat", "best_field": "score",
             "root_family": "x"},
            {"dir": "m3", "shape": "receipt", "receipt": "r.json",
             "terminal_field": "beat", "best_field": "score",
             "root_family": "x"},
        ],
    }))
    for name in ("m1", "m2", "m3"):
        _write_receipt_member(tmp_path / name, "r.json",
                               {"beat": False, "score": 700})

    state = {"attempts": {}, "consecutive_failures": 0, "halted": None,
             "running": None, "completed": {}}
    rec = ed.tick(state, repo=tmp_path, dry=True, forge=True)

    assert rec["decision"] == "dry-run"
    assert rec["action"] == "plan_action"


def test_stall_diagnosis_action_needs_no_member_dirs_to_exist():
    """A STALLED wall whose member dirs are all gone routes nothing --
    the verdict stays journaled and notified, and no action is
    fabricated around paths that do not exist."""
    import scripts.engine_driver as ed
    a = ed.stall_diagnosis_action(
        {"wall_id": "w", "member_dirs": ["nope_a", "nope_b"]},
        repo=Path("/nonexistent"))
    assert a is None


def test_landing_candidates_skip_landed_and_missing_entries(tmp_path, monkeypatch):
    """PROPOSED's read half, and -- since F5 (2026-12-17) -- run_landing's
    consumption check. Of three queued rows: one already consumed (its
    frozen_sha256 recorded in landed_proposed), one whose rendered
    entry file is gone, one whose commit anchor IS readable in
    CLAIMS.md, and one whose commit anchor is NOT (the human's landing
    never happened). Only the proven one is consumed; the unproven one
    re-surfaces on the next call. The queue itself is never rewritten.

    Before F5, run_landing marked a row landed on NOTIFY alone, so a
    row the human never landed was consumed the moment it was printed
    and never re-surfaced.

    Revert-verify: make run_landing consume every surfaced row without
    reading CLAIMS.md -- the unproven row's sha lands in
    landed_proposed and the re-surface assertion below fails.
    """
    import scripts.engine_driver as ed

    engine_dir = tmp_path / "engine"
    monkeypatch.setattr(ed, "ENGINE_DIR", engine_dir)
    monkeypatch.setattr(ed, "PROPOSED", engine_dir / "proposed_claims.jsonl")
    monkeypatch.setattr(ed, "STATE_PATH", engine_dir / "state.json")
    monkeypatch.setattr(ed, "JOURNAL", engine_dir / "journal.jsonl")
    monkeypatch.setattr(ed, "_notify", lambda t, m: None)

    live_entry = tmp_path / "CLAIMS_ENTRY_live.md"
    live_entry.write_text("entry")
    (engine_dir).mkdir(parents=True, exist_ok=True)
    rows = [
        {"wall_id": "w1", "arm": "a1", "status": "MECHANISM_VALIDATED",
         "frozen_sha256": "sha-consumed", "commit": "aaaaaaa",
         "entry_path": str(tmp_path / "CLAIMS_ENTRY_gone.md")},
        {"wall_id": "w2", "arm": "a2", "status": "MECHANISM_VALIDATED",
         "frozen_sha256": "sha-landed", "commit": "bbbbbbb",
         "entry_path": str(live_entry)},
        {"wall_id": "w3", "arm": "a3", "status": "MECHANISM_VALIDATED",
         "frozen_sha256": "sha-not-yet", "commit": "ccccccc",
         "entry_path": str(live_entry)},
    ]
    ed.PROPOSED.write_text("".join(json.dumps(r) + "\n" for r in rows))
    # The ledger: only bbbbbbb's entry has actually been landed by the
    # human. The rendered entry header carries its own commit anchor,
    # so a landed entry puts the anchor here.
    (tmp_path / "CLAIMS.md").write_text(
        "## Claims\n\n**FORGE-VALIDATED-MECHANISM ... commit `bbbbbbb`,"
        " 2026-12-17.** ...\n")

    state = {"landed_proposed": ["sha-consumed"]}
    cands = ed.landing_candidates(state, repo=tmp_path)
    assert [c["frozen_sha256"] for c in cands] == ["sha-landed",
                                                   "sha-not-yet"]

    # run_landing surfaces both, but consumes only the one CLAIMS.md
    # proves; the unproven row stays queued and re-surfaces next call.
    n = ed.run_landing(state, repo=tmp_path)
    assert n == 2
    assert sorted(state["landed_proposed"]) == ["sha-consumed",
                                                "sha-landed"]
    still = ed.landing_candidates(state, repo=tmp_path)
    assert [c["frozen_sha256"] for c in still] == ["sha-not-yet"]
    assert ed.PROPOSED.read_text() == "".join(
        json.dumps(r) + "\n" for r in rows)


def test_forge_timestamps_are_utc_and_carry_an_explicit_zone():
    """F7 (2026-12-17): the forge had two clocks -- loop.py's cycle
    receipts read gmtime (UTC) while stall.py's verdict ``t`` read
    naive LOCAL time, and neither carried a zone suffix, so a verdict
    an hour off the receipt it cites could not be told from a timezone
    bug. Both ``_now_iso`` functions must return UTC with an explicit
    suffix.

    Corrupt: revert stall.py's ``_now_iso`` to the naive local
    ``time.strftime`` -- the suffix assertion fails (and on a machine
    set off UTC, the parsed hour disagrees with UTC too).
    """
    from src.forge import stall as stall_mod
    from src.forge import loop as loop_mod

    for now_iso in (stall_mod._now_iso(), loop_mod._now_iso()):
        assert now_iso.endswith("+00:00"), now_iso
        parsed = datetime.fromisoformat(now_iso)
        assert parsed.tzinfo is not None
        assert parsed.utcoffset() == timedelta(0)
        # The wall clock and the forge clock agree to the minute: the
        # timestamp is UTC, not local-with-a-label.
        assert abs(parsed - datetime.now(timezone.utc)) < timedelta(minutes=2)


def test_stall_check_refuses_a_degraded_verdict(tmp_path, monkeypatch):
    """The real runs/forge/walls/cv_hall.json manifest has
    prior_best_replay_verified: false -- its 767 prior_best is the
    phantom pin the true frontier of 751 falsifies (PA §3.2) -- so
    campaign_verdict() on it always reads degraded: true, whatever
    verdict it lands on. stall_check() must refuse that verdict outright:
    no stall_verdict row, no STALL_RECEIPTS append, one latched
    stall_verdict_refused row naming the manifest's own "missing" gap.

    Calls stall_check() directly, not tick(): tick() would route through
    emulator_busy(), which is a real `ps` probe of the whole machine, not
    of anything this test controls, and any go_explore_solve running on
    this box during the run would make tick() return "wait" before
    stall_check() ever executes -- the same environmental reason
    test_engine_journal_byte_identical_without_forge_flag and
    test_stall_check_survives_malformed_manifest already carry.

    Revert-verify: delete the `if verdict["degraded"]:` guard (and its
    `continue`) from stall_check so the STALLED branch runs unguarded --
    this fails: STALL_RECEIPTS now exists, a stall_verdict row appears,
    and no stall_verdict_refused row is ever written.
    """
    import shutil

    import scripts.engine_driver as ed

    engine_dir = tmp_path / "engine"
    monkeypatch.setattr(ed, "ENGINE_DIR", engine_dir)
    monkeypatch.setattr(ed, "JOURNAL", engine_dir / "journal.jsonl")
    monkeypatch.setattr(ed, "STATE_PATH", engine_dir / "state.json")
    monkeypatch.setattr(ed, "STALL_RECEIPTS", engine_dir / "stall_receipts.jsonl")
    monkeypatch.setattr(ed.time, "time", lambda: 1735689600.0)

    walls_dir = tmp_path / "runs" / "forge" / "walls"
    walls_dir.mkdir(parents=True)
    shutil.copy(ROOT / "runs" / "forge" / "walls" / "cv_hall.json",
                walls_dir / "cv_hall.json")

    state = {"attempts": {}, "consecutive_failures": 0, "halted": None,
             "running": None, "completed": {}}

    ed.stall_check(state, repo=tmp_path)

    assert not ed.STALL_RECEIPTS.exists()

    lines = [json.loads(line) for line in ed.JOURNAL.read_text().splitlines()]
    stall_verdict_rows = [r for r in lines if r.get("type") == "stall_verdict"]
    refused_rows = [r for r in lines if r.get("type") == "stall_verdict_refused"]

    assert stall_verdict_rows == []
    assert len(refused_rows) == 1
    assert refused_rows[0]["wall_id"] == "cv_hall"
    assert refused_rows[0]["reason"] == "degraded"
    assert any("phantom pin" in m for m in refused_rows[0]["missing"])

    # Latched: a second call with the same manifest on disk must not
    # re-journal a second stall_verdict_refused row for the same wall.
    ed.stall_check(state, repo=tmp_path)
    lines = [json.loads(line) for line in ed.JOURNAL.read_text().splitlines()]
    refused_rows = [r for r in lines if r.get("type") == "stall_verdict_refused"]
    assert len(refused_rows) == 1
