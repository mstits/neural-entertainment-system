"""Provenance sidecars for GUI-recorded BC tapes and start states.

Written by the Play window next to every saved tape / start state
(`<name>.state.bin` → `<name>.state.bin.provenance.json`), read back by
every consumer of those files (`behavior_cloning.build_dataset`, which
serves both the trainer's BC warm-start and scripts/bc_pretrain.py).

Why this exists (2026-12-17 audit, H2/H3): the tape body is a raw
byte-per-frame action mask with no header, so nothing in the file says
which backend produced it or whether it was recorded warm-started. Two
silent-divergence modes followed:

  * nes-py-produced tapes replayed through nes_core step differently
    (nes-py is quarantined to comparison scripts by
    requirements-legacy-bakeoff.txt, but the GUI playback path could
    still produce tapes under NES_PY_BACKEND=1).
  * A warm-started tape (recorded at the 1-4 entrance via
    --start-state) replayed from cold boot pairs its first bytes
    against title-screen frames (H3).

The tape byte format itself is NOT touched -- provenance lives only in
the sidecar, and every check here degrades to a logged warning for
legacy files (no sidecar), never a hard failure of old recordings.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

# Appended to the artifact filename: `foo.state.bin` ->
# `foo.state.bin.provenance.json`.
SIDECAR_SUFFIX = ".provenance.json"

BACKEND_NES_CORE = "nes_core"
BACKEND_NES_PY = "nes-py"


def provenance_path(target: str | Path) -> Path:
    return Path(str(target) + SIDECAR_SUFFIX)


def rom_digest(rom_path: str | Path) -> tuple[Optional[str], str]:
    """(sha256 hex of the ROM file or None if unreadable, filename)."""
    name = Path(rom_path).name
    try:
        return hashlib.sha256(Path(rom_path).read_bytes()).hexdigest(), name
    except OSError:
        return None, name


def write_provenance(
    target: str | Path,
    *,
    kind: str,
    backend: str,
    rom_path: str | Path,
    warm_start: Optional[str],
    frame_count: int,
) -> Optional[Path]:
    """Write `<target>.provenance.json` next to a saved tape/start state.

    `kind` is "bc_tape" or "start_state"; `warm_start` is the start
    state the recording was made under, or None for a cold boot.
    Best-effort: a failed sidecar write must never fail the tape save
    itself (the tape is still usable, just unannotated) -- log and
    return None.
    """
    sha, rom_name = rom_digest(rom_path)
    payload = {
        "kind": kind,
        "backend": backend,
        "rom_sha256": sha,
        "rom_name": rom_name,
        "warm_start": str(warm_start) if warm_start else None,
        "frame_count": int(frame_count),
        "saved_utc": datetime.now(timezone.utc).isoformat(),
    }
    sidecar = provenance_path(target)
    try:
        sidecar.write_text(json.dumps(payload, indent=2))
    except OSError as exc:
        log.warning(
            "could not write provenance sidecar %s (%s); the saved "
            "artifact is unannotated and consumers will treat it as a "
            "legacy tape", sidecar.name, exc,
        )
        return None
    return sidecar


def read_provenance(target: str | Path) -> Optional[dict]:
    """Return the sidecar dict for `target`, or None if absent/malformed."""
    sidecar = provenance_path(target)
    if not sidecar.is_file():
        return None
    try:
        data = json.loads(sidecar.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# Warn ONCE per process about sidecar-less (legacy) tapes -- a BC run
# with six demos should not print six identical legacy notes.
_legacy_note_shown = False


def check_tape_provenance(
    tape_path: str | Path,
    *,
    consumer_backend: str,
    start_state_path: Optional[str],
) -> None:
    """Gate one BC demo tape before replay. Raises on provenance
    CONTRADICTION, warns on provenance difference:

    * warm-start mismatch (sidecar warm_start vs the caller's
      start_state_path, in either direction) → ValueError. Replaying a
      tape under the wrong boot state pairs every frame against
      geometry it was never recorded on; that is a dataset poisoner,
      not a warning (H3, 2026-12-17).
    * backend mismatch → logged warning only. nes-py-recorded bytes
      replayed through nes_core diverge silently, but old tapes with a
      backend note are still the user's data -- warn, don't destroy.
    * no sidecar → single legacy-tape note per process, no failure.
    """
    global _legacy_note_shown
    prov = read_provenance(tape_path)
    if prov is None:
        if not _legacy_note_shown:
            _legacy_note_shown = True
            log.info(
                "BC tape %s has no %s sidecar -- legacy tape; assuming it "
                "matches the run's replay configuration (backend=%s, "
                "start_state=%s)",
                Path(tape_path).name, SIDECAR_SUFFIX,
                consumer_backend, start_state_path or "(cold boot)",
            )
        return

    warm = prov.get("warm_start")
    have = Path(start_state_path).resolve() if start_state_path else None
    want = Path(warm).resolve() if warm else None
    if have != want:
        raise ValueError(
            f"BC tape {Path(tape_path).name} provenance mismatch: it was "
            f"recorded {'warm-started from ' + str(want) if want else 'from cold boot'}"
            f" but this replay is configured "
            f"{'warm-started from ' + str(have) if have else 'cold boot'}. "
            "Replaying under the wrong boot state pairs the tape's frames "
            "against geometry they were never recorded on. Pass the "
            "matching --start-state (or none) for this tape; see the "
            f"sidecar {Path(tape_path).name}{SIDECAR_SUFFIX}."
        )

    tape_backend = prov.get("backend")
    if tape_backend and tape_backend != consumer_backend:
        log.warning(
            "BC tape %s was recorded on backend %r but is being replayed "
            "on %r -- nes-py and nes_core diverge on CPU/PPU timing, so "
            "the replayed states may not match what the recording "
            "drove. (nes-py is quarantined to comparison scripts by "
            "requirements-legacy-bakeoff.txt.)",
            Path(tape_path).name, tape_backend, consumer_backend,
        )
