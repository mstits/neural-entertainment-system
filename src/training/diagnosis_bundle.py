"""T1 diagnosis bundle: a stalled solver run, packaged for a deciding reader.

WHAT THIS IS
------------
The productized middle of the T1 loop named in
``docs/proposals/DIAGNOSIS_DISPATCH_T1_2026-12-17.md``: the solver's
stall watchdog fires, ``go_explore_solve.py`` writes one JSON bundle via
:func:`write_bundle`, and a human or an agent reads it with
``scripts/diagnose_stall.py``. The bundle carries everything a deciding
reader needs and nothing that decides for them.

WHAT IT DELIBERATELY IS NOT
---------------------------
* It does not arm anything. Self-arming stays gated per the standing
  invariant (no arm joins T0 without default-off byte-identity plus its
  own validation gate); ``candidate_arms`` is an advisory table whose
  every row carries its precondition and whether THIS run measured it.
* It does not resolve an ``INDETERMINATE`` wall verdict. The taxonomy's
  abstention is transmitted verbatim, calibration tag and all -- after
  two falsification receipts there is no constant that separates a
  stuck search from one about to finish, and the bundle does not
  manufacture one.
* It does not import the solver module (a bundle must build for a dead
  run directory long after the process is gone), and it never steps an
  emulator: every field here is read off files the run already wrote.

RUNTIME STATUS: pure over files. The solver imports this module only
behind ``--diagnose-bundle-dir`` (default off), so a run without the
flag is byte-identical to the pre-T1 build and the progress line is
untouched either way -- the bundle is written beside the line, never
into it.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Optional

#: Receipts a bundle reader must read before acting on any arm table
#: row. The first three are the falsification record that shaped the
#: wall taxonomy's current shape; the last is the campaign receipt that
#: showed a clear detector silent by construction being read as data.
REQUIRED_RECEIPTS = (
    "docs/receipts/dispatch/gated_wall_calibration_2026-08-10.md",
    "docs/receipts/dispatch/k_falsifier_2026-08-10.md",
    "docs/receipts/dispatch/size_decoupled_statistic_2026-08-11.md",
    "docs/research/CLEAR_DETECTION_CAMPAIGN_2026-08-26.md",
)

#: The discriminator command a bundle recommends, as a format template.
#: Everything comes from the profile's own DISCOVERED observables
#: (stall_discriminator.py's own contract), so the template names only
#: what the run dir already names.
DISCRIMINATOR_CMD = (
    ".venv/bin/python scripts/stall_discriminator.py "
    "--profile {profile} --episodes 64 --steps 400"
)

#: Schema version. Bumped when a section's meaning changes; a receipt
#: must never be readable as if it came from a different bundle shape.
BUNDLE_SCHEMA_VERSION = 1


# --------------------------------------------------------------------------
# Progress-line reading
# --------------------------------------------------------------------------

def read_progress_tail(path: str | Path, tail: int = 40) -> list[dict]:
    """The last `tail` lines of a solver ``progress.jsonl``, parsed.

    Malformed JSON lines are skipped, not fatal: a run killed mid-write
    has a torn final line and the bundle should still build. Returns
    ``[]`` for a missing file so a bundle can be built for a run that
    died before its first flush.
    """
    p = Path(path)
    if not p.exists():
        return []
    lines = p.read_text(errors="replace").splitlines()
    out: list[dict] = []
    for ln in lines[-max(1, int(tail)):]:
        try:
            obj = json.loads(ln)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def stall_series(lines: list[dict]) -> dict[str, Any]:
    """Stall evidence over a progress-line tail, pure.

    Reads ``stall_flat_windows``, ``cells``, ``solutions``,
    ``max_area`` / ``max_gx_in_max_area`` / ``max_sect`` and ``sps``
    when the lines carry them (older lines may lack any of these; every
    read defaults, never KeyErrors).
    """
    if not lines:
        return {"records": 0}
    last = lines[-1]

    def _get(key: str, default: Any = None) -> Any:
        return last.get(key, default)

    cells_series = [ln.get("cells") for ln in lines if "cells" in ln]
    sps_series = [ln.get("sps") for ln in lines if "sps" in ln]
    flat = [ln.get("stall_flat_windows") for ln in lines
            if "stall_flat_windows" in ln]
    out: dict[str, Any] = {
        "records": len(lines),
        "cells": _get("cells"),
        "solutions": _get("solutions"),
        "max_area": _get("max_area"),
        "max_gx_in_max_area": _get("max_gx_in_max_area"),
        "max_sect": _get("max_sect"),
        "stall_flat_windows": _get("stall_flat_windows"),
        "elapsed_s": _get("elapsed_s"),
        "flat_windows_series": flat,
        "cells_first_last": ([cells_series[0], cells_series[-1]]
                             if cells_series else None),
        "sps_first_last": ([sps_series[0], sps_series[-1]]
                           if sps_series else None),
    }
    c_local = _get("c_local")
    if c_local is not None:
        # MISSING_TELEMETRY entry #1: carried verbatim, never
        # back-filled from the archive -- the whole finding of
        # size_decoupled_statistic_2026-08-11 §11 is that no
        # cross-sectional statistic substitutes for the series.
        c_band = _get("c_local_band")
        c_delta = _get("c_local_delta")
        out["c_local"] = c_local
        out["c_local_band"] = c_band
        out["c_local_delta"] = c_delta
    return out


# --------------------------------------------------------------------------
# The advisory arm table
# --------------------------------------------------------------------------

#: Status vocabulary for ``candidate_arms``. Deliberately three-valued:
#: a precondition this bundle could not measure is UNMEASURED, and
#: reporting it as NOT MET would be the vacuous-gate pattern in
#: miniature -- an arm ruled out by an instrument that never looked.
MET = "MET"
NOT_MET = "NOT MET"
UNMEASURED = "UNMEASURED"

#: The shipped arm table. Static and versioned; mirrors README's
#: telemetry→wall-class→mechanism table plus the lock objective, with
#: each row's precondition expressed over the evidence a bundle
#: carries. `needs` names the evidence keys the status check reads; a
#: key the bundle lacks makes the row UNMEASURED by construction.
ARM_TABLE: tuple[dict[str, Any], ...] = (
    {
        "name": "heuristic-inversion",
        "flags": ["--inversion-pin-secs"],
        "self_arming": True,
        "wall_class": "momentum wall",
        "precondition": "deep frontier pinned for the pin window",
        "needs": ("stall_flat_windows",),
    },
    {
        "name": "coverage-recipes",
        "flags": ["--sel-mode count", "--gx-bucket", "--y-band"],
        "self_arming": False,
        "wall_class": "coverage wall",
        "precondition": "cell-key churn / self-similar states -- not yet "
                        "measured by any shipped telemetry series",
        "needs": (),
    },
    {
        "name": "ortho",
        "flags": ["--ortho up|down"],
        "self_arming": False,
        "wall_class": "orthogonal wall",
        "precondition": "gx pinned while y-bands starve",
        "needs": ("stall_flat_windows",),
    },
    {
        "name": "barren-filter",
        "flags": ["--frontier-throttle"],
        "self_arming": False,
        "wall_class": "doomed-tip drain",
        "precondition": "deep tips keep dying at a fixed offset",
        "needs": (),
    },
    {
        "name": "hold-macros",
        "flags": ["solve.hold_macros (profile)"],
        "self_arming": False,
        "wall_class": "discrete transition",
        "precondition": "room bytes change with no progress gradient",
        "needs": (),
    },
    {
        "name": "lock-objective",
        "flags": ["--lock-objective", "--lock-pin-secs"],
        "self_arming": False,
        "wall_class": "terminal-bucket starvation",
        "precondition": "frontier pinned with the deepest gx/section "
                        "bucket unchanged",
        "needs": ("stall_flat_windows", "max_sect", "max_gx_in_max_area"),
    },
)


def arm_status(arm: Mapping[str, Any], evidence: Mapping[str, Any]) -> str:
    """MET / NOT MET / UNMEASURED for one arm row, pure.

    Conservative by construction: only the rows whose precondition the
    bundle's own telemetry can measure return MET or NOT MET, and even
    those return MET only on the signal the row names, never on a
    proxy. Rows whose needs are absent from the evidence return
    UNMEASURED -- the instrument did not look, so it has no opinion.
    """
    needs = arm.get("needs", ())
    missing = [k for k in needs if evidence.get(k) is None]
    if missing:
        return UNMEASURED
    name = arm.get("name")
    flat = evidence.get("stall_flat_windows")
    if name == "heuristic-inversion":
        # The arm self-arms on the solver's own _pin_time clock; a flat
        # window is corroboration that the clock is running, not the
        # trigger. Reported as MET only in that advisory sense.
        return MET if (flat or 0) >= 1 else NOT_MET
    if name == "ortho":
        gx = evidence.get("max_gx_in_max_area")
        # gx pinned (flat windows) is half the precondition; y-band
        # starvation is a per-column archive read this bundle does not
        # do, so a pinned gx alone is advisory-MET at most.
        return MET if (flat or 0) >= 1 and gx is not None else NOT_MET
    if name == "lock-objective":
        sect = evidence.get("max_sect")
        gx = evidence.get("max_gx_in_max_area")
        return (MET if (flat or 0) >= 1 and sect is not None
                and gx is not None else NOT_MET)
    # Rows with unmeasurable preconditions reach here only if their
    # `needs` list is empty but no check exists -- stay UNMEASURED.
    return UNMEASURED


def candidate_arms(evidence: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The advisory arm table scored against one run's evidence."""
    rows: list[dict[str, Any]] = []
    for arm in ARM_TABLE:
        rows.append({
            "name": arm["name"],
            "flags": list(arm["flags"]),
            "self_arming": arm["self_arming"],
            "wall_class": arm["wall_class"],
            "precondition": arm["precondition"],
            "status": arm_status(arm, evidence),
        })
    return rows


# --------------------------------------------------------------------------
# The bundle
# --------------------------------------------------------------------------

def build_bundle(run_dir: str | Path,
                 profile_path: str | Path | None = None,
                 *,
                 tail_lines: int = 40,
                 archive_pickle: bool = False) -> dict[str, Any]:
    """Assemble the diagnosis bundle for one run directory. Pure over files.

    Never raises for absent run artifacts (progress.jsonl, archive
    sidecar, manifest): each absence becomes an explicit ``None`` or an
    empty section, because a bundle that refuses to build for a run
    that died mid-write is exactly the silent failure this exists to
    end. A failure of the OPTIONAL taxonomy pass is caught and recorded
    under ``taxonomy_error`` rather than lost.

    ``archive_pickle=False`` (the default, and what the live solver
    uses) keeps the bundle's taxonomy pass off the multi-GB
    ``archive.pkl`` entirely: the effort sidecar (``archive.stats.json``,
    ~130 bytes) is still read from the run directory by
    ``read_archive_counters``, which is the free denominator, and the
    verdict degrades exactly the way the taxonomy itself says a
    progress-only verdict should (``degraded=True``, the missing
    ``frontier_bucket_cells`` named in ``missing``). ``archive_pickle=True``
    is for offline bundles where unpickling the archive is acceptable.
    """
    run = Path(run_dir)
    progress = run / "progress.jsonl"
    archive_path: Optional[Path] = None
    if archive_pickle and (run / "archive.pkl").exists():
        archive_path = run / "archive.pkl"

    lines = read_progress_tail(progress, tail_lines)
    evidence = stall_series(lines)

    taxonomy: Optional[dict[str, Any]] = None
    taxonomy_error: Optional[str] = None
    if lines:
        try:
            # Local import so the module loads without the taxonomy's
            # heavy deps (numpy, pickle machinery) absent -- the bundle
            # degrades to telemetry-only, loudly, rather than failing.
            from src.training import wall_taxonomy as wt
            tel = wt.telemetry_from_paths(progress, archive_path=archive_path)
            taxonomy = wt.gated_wall_verdict(tel).as_dict()
        except Exception as e:  # noqa: BLE001 -- recorded, never raised
            taxonomy_error = f"{type(e).__name__}: {e}"

    profile: Optional[str] = None
    profile_note: Optional[str] = None
    if profile_path is not None:
        profile = str(profile_path)
    else:
        # A live solver knows --profile; an offline caller may not, so
        # fall back to the run manifest when one exists. HONESTY NOTE
        # (repair, 2026-12-17): the shipped writer -- run_manifest.py's
        # write_run_manifest -- records trainer provenance (game, rom,
        # seed, hyperparams) and has NEVER emitted a `profile` or
        # `profile_path` field, so on every real run this loop probed
        # keys no writer produces and silently shipped profile=None
        # (and a null discriminator_cmd) while reading as if it had
        # recovered the profile. The key probe is kept -- a manifest
        # from a writer that does record the profile is honored, and
        # the test fixture pins it -- but when nothing is found the gap
        # is now NAMED in the bundle instead of hidden in the shape.
        for name in ("run_manifest.json", "manifest.json"):
            mf = run / name
            if mf.exists():
                try:
                    manifest = json.loads(mf.read_text())
                except (ValueError, TypeError):
                    break
                for key in ("profile", "profile_path"):
                    if manifest.get(key):
                        profile = str(manifest[key])
                        break
                if profile:
                    break
        if profile is None:
            profile_note = (
                "no profile source: the caller passed no --profile and "
                "the run manifest records no profile field "
                "(write_run_manifest has never emitted one), so "
                "discriminator_cmd is null -- run "
                "scripts/stall_discriminator.py by hand with the "
                "profile this run was launched under")

    bundle: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "run_dir": str(run),
        "identity": {
            "profile": profile,
            "profile_note": profile_note,
            "has_progress": bool(lines),
            "progress_path": str(progress),
        },
        "stall_evidence": evidence,
        "taxonomy": taxonomy,
        "taxonomy_error": taxonomy_error,
        "discriminator_cmd": (DISCRIMINATOR_CMD.format(profile=profile)
                              if profile else None),
        "candidate_arms": candidate_arms(evidence),
        "required_receipts": list(REQUIRED_RECEIPTS),
    }
    return bundle


def write_bundle(run_dir: str | Path, out_dir: str | Path,
                 profile_path: str | Path | None = None,
                 *,
                 tail_lines: int = 40,
                 archive_pickle: bool = False) -> Path:
    """Build the bundle and write it under ``out_dir``, returning the path.

    The filename carries the run's elapsed seconds, not wall-clock time,
    so two bundles from the same stall episode sort next to each other
    and a receipt can name a bundle by the progress line that tripped
    it. Caller (the solver) owns the once-per-stall-episode latch.

    The stem also carries an 8-hex digest of the run dir (repair,
    2026-12-17): the solver's --diagnose-bundle-dir is shared across
    runs of a campaign, and `bundle_e001200.json` from two different
    runs landing in one directory collides -- the second write clobbers
    the first bundle, and the first run's stall receipt now points at
    the second run's evidence. Sorting within a run is unchanged (the
    digest suffix is constant for the run); across runs the digests
    differ, so nothing clobbers. The digest is of the RESOLVED run dir,
    so it is stable across processes and machines that share the same
    layout, and it costs one sha256 of a short string per bundle.
    """
    run = Path(run_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bundle = build_bundle(run, profile_path, tail_lines=tail_lines,
                          archive_pickle=archive_pickle)
    elapsed = bundle["stall_evidence"].get("elapsed_s")
    run_tag = hashlib.sha256(
        str(run.resolve()).encode("utf-8", "surrogateescape")
    ).hexdigest()[:8]
    stem = (f"bundle_e{int(elapsed):06d}_{run_tag}"
            if elapsed is not None else f"bundle_{run_tag}")
    path = out / f"{stem}.json"
    path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n")
    return path
