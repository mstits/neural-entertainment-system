"""AUTHORED STATICALLY 2026-12-18 — run before merge.

Pins the pid+uuid tmp-suffix fix in
`src/training/run_manifest._atomic_write_json` (2026-12-17 audit,
ported from CheckpointManager.save_iter): the tmp name used to be the
FIXED `<path>.json.tmp`, so two writers sharing a checkpoint dir raced
their buffered writes onto one shared tmp inode and either could
promote interleaved bytes by rename. The suffix now carries pid +
a uuid4 slice, and the file is fsynced before the rename.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from src.training.run_manifest import _atomic_write_json, write_run_manifest


def _profile() -> dict:
    return {
        "name": "Super Mario Bros.",
        "reinforce": {"trainer_mode": "vanilla_ppo", "encoder": "smb_tiles"},
    }


def test_write_run_manifest_leaves_no_tmp_files_behind(tmp_path: Path) -> None:
    """A CLEAN write must promote its tmp and leave no `*.tmp*` orphans
    in the checkpoint dir. (A crash mid-write may still orphan one —
    that tradeoff is documented in the helper — but a completed write
    may not.)"""
    p = write_run_manifest(
        tmp_path,
        game="Super Mario Bros.",
        rom_path="roms/Super Mario Bros. (World).nes",
        start_state_path=None,
        seed=1,
        profile=_profile(),
        num_envs=2,
        frame_skip=4,
        created_at=1000.0,
    )
    assert p == tmp_path / "run_manifest.json"
    m = json.loads(p.read_text())
    assert m["seed"] == 1
    assert sorted(x.name for x in tmp_path.glob("*.tmp*")) == []


def test_final_file_holds_the_last_payload_after_repeated_writes(
        tmp_path: Path) -> None:
    """Two sequential writes to the same path (the launcher then
    vanilla_ppo's CheckpointManager callback): each rename must land
    whole — the final file is exactly the second payload, valid JSON,
    never a mix."""
    path = tmp_path / "run_manifest.json"
    _atomic_write_json(path, {"writer": "a", "n": 1})
    _atomic_write_json(path, {"writer": "b", "n": 2})
    assert json.loads(path.read_text()) == {"writer": "b", "n": 2}
    assert sorted(x.name for x in tmp_path.glob("*.tmp*")) == []


def test_concurrent_writer_simulation_produces_distinct_tmp_names(
        tmp_path: Path, monkeypatch) -> None:
    """Interleaved-writer simulation: two writers to the same target
    must each open a DISTINCT tmp inode. The tmp name's unique parts are
    pid + uuid — assert both writers' tmp names differ and each carries
    the pid. (True thread interleaving isn't simulated; distinct tmp
    names are the property that makes interleaving safe, so pinning the
    names is the point.)"""
    seen: list[str] = []
    real_replace = Path.replace

    def spy(self: Path, target) -> None:
        seen.append(self.name)
        real_replace(self, target)

    monkeypatch.setattr(Path, "replace", spy)

    target = tmp_path / "run_manifest.json"
    _atomic_write_json(target, {"writer": "a"})
    _atomic_write_json(target, {"writer": "b"})

    assert len(seen) == 2
    assert seen[0] != seen[1], (
        "two writers to the same manifest got the SAME tmp name — the "
        "shared-inode race this helper exists to prevent")
    for name in seen:
        # shape: <name>.json.tmp.<pid>.<uuid8>
        parts = name.split(".")
        assert parts[-2] == str(os.getpid())
        assert len(parts[-1]) == 8
        assert name.startswith("run_manifest.json.tmp.")
