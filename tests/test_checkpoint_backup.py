"""BL-38: a second, verified copy of every checkpoint dir's winners and newest rotation.

scripts/checkpoint_backup.py copies `winners/`, the newest
`vanilla_ppo_iter_*.pt` and `run_manifest.json` from each checkpoint
dir to an existing root on a second volume, re-reads every copy and
holds its sha256 equal to the source's, and writes
`backup_manifest.json` beside the copies.

Every tree here lives under tmp_path; nothing real is read or copied.
The gate test holds the winner's sha256 equal on both sides and in the
manifest. The tampered-copy test corrupts the copy after the rename so
the re-read catches it: exit 1, the file named, the manifest without
it. The refusal tests cover an absent destination (never created), a
dangling symlink (its target named), a path under an unmounted volume,
an absent source, a source with nothing checkpoint-shaped in it, and a
destination on the same device as a source without the override.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import checkpoint_backup as cb  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checkpoint_dir(root: Path, name: str = "super_mario_bros") -> Path:
    src = root / name
    (src / "winners").mkdir(parents=True)
    (src / "winners" / "best.pt").write_bytes(os.urandom(4096))
    (src / "winners" / "best.json").write_text('{"metric_value": 3.5}\n')
    (src / "vanilla_ppo_iter_00010.pt").write_bytes(os.urandom(2048))
    (src / "vanilla_ppo_iter_00020.pt").write_bytes(os.urandom(2048))
    (src / "vanilla_ppo_iter_00100.pt").write_bytes(os.urandom(2048))
    (src / "run_manifest.json").write_text('{"seed": 7}\n')
    (src / "metrics.jsonl").write_text("{}\n")
    return src


def _run(args: list[str], capsys) -> tuple[int, str, str]:
    rc = cb.main(args)
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_winner_sha256_matches_on_both_volumes(tmp_path, capsys):
    """The BL-38 gate: after a run, the winner's sha256 is equal on the
    source volume, on the destination volume, and in the manifest."""
    src = _checkpoint_dir(tmp_path / "local")
    dest = tmp_path / "second_volume"
    dest.mkdir()

    rc, out, err = _run([str(src), "--dest", str(dest), "--allow-same-volume"], capsys)

    assert rc == 0, err
    copy = dest / src.name / "winners" / "best.pt"
    assert copy.is_file()
    assert _sha(copy) == _sha(src / "winners" / "best.pt")

    manifest = json.loads((dest / src.name / cb.BACKUP_MANIFEST).read_text())
    by_path = {e["path"]: e for e in manifest["files"]}
    assert by_path["winners/best.pt"]["sha256"] == _sha(copy)
    assert by_path["winners/best.pt"]["size"] == 4096
    assert set(by_path) == {
        "winners/best.pt", "winners/best.json",
        "vanilla_ppo_iter_00100.pt", "run_manifest.json",
    }
    # Only the newest rotation crosses; the older two and the
    # metrics sidecar stay where they were.
    assert not (dest / src.name / "vanilla_ppo_iter_00010.pt").exists()
    assert not (dest / src.name / "vanilla_ppo_iter_00020.pt").exists()
    assert not (dest / src.name / "metrics.jsonl").exists()
    assert "4 verified" in out and "0 mismatched" in out
    assert manifest["source"] == str(src.resolve())


def test_keep_newest_widens_the_rotation(tmp_path, capsys):
    src = _checkpoint_dir(tmp_path / "local")
    dest = tmp_path / "second_volume"
    dest.mkdir()
    rc, _, err = _run([str(src), "--dest", str(dest), "--allow-same-volume",
                       "--keep-newest", "2"], capsys)
    assert rc == 0, err
    assert (dest / src.name / "vanilla_ppo_iter_00100.pt").is_file()
    assert (dest / src.name / "vanilla_ppo_iter_00020.pt").is_file()
    assert not (dest / src.name / "vanilla_ppo_iter_00010.pt").exists()


def test_rerun_verifies_without_rewriting(tmp_path, capsys):
    src = _checkpoint_dir(tmp_path / "local")
    dest = tmp_path / "second_volume"
    dest.mkdir()
    _run([str(src), "--dest", str(dest), "--allow-same-volume"], capsys)
    copy = dest / src.name / "winners" / "best.pt"
    before = copy.stat().st_mtime_ns

    rc, out, err = _run([str(src), "--dest", str(dest), "--allow-same-volume"], capsys)

    assert rc == 0, err
    assert "0 copied, 4 verified" in out
    assert copy.stat().st_mtime_ns == before
    manifest = json.loads((dest / src.name / cb.BACKUP_MANIFEST).read_text())
    assert all(e["copied"] is False for e in manifest["files"])


def test_tampered_copy_fails_verification_and_stays_out_of_manifest(
        tmp_path, capsys, monkeypatch):
    """Revert-verified failure for the gate: corrupt the copy after the
    rename and the re-read must catch it."""
    src = _checkpoint_dir(tmp_path / "local")
    dest = tmp_path / "second_volume"
    dest.mkdir()
    real_replace = os.replace

    def corrupting_replace(a, b):
        real_replace(a, b)
        if Path(b).name == "best.pt":
            with open(b, "ab") as f:
                f.write(b"\x00")

    monkeypatch.setattr(cb.os, "replace", corrupting_replace)

    rc, out, err = _run([str(src), "--dest", str(dest), "--allow-same-volume"], capsys)

    assert rc == 1
    assert "MISMATCH" in err and "winners/best.pt" in err
    assert "1 mismatched" in err
    assert _sha(dest / src.name / "winners" / "best.pt") != _sha(src / "winners" / "best.pt")
    manifest = json.loads((dest / src.name / cb.BACKUP_MANIFEST).read_text())
    assert "winners/best.pt" not in {e["path"] for e in manifest["files"]}
    assert len(manifest["files"]) == 3


def test_absent_destination_is_refused_and_never_created(tmp_path, capsys):
    src = _checkpoint_dir(tmp_path / "local")
    dest = tmp_path / "not_mounted" / "copies"

    rc, out, err = _run([str(src), "--dest", str(dest), "--allow-same-volume"], capsys)

    assert rc == 2
    assert err.startswith("REFUSED: destination ")
    assert str(dest) in err and "does not exist" in err
    assert not dest.exists() and not dest.parent.exists()
    assert out == ""


def test_dangling_symlink_destination_is_refused_by_target(tmp_path, capsys):
    """The repo's own shape: checkpoints -> /Volumes/backup 2026/... with
    the volume absent. The refusal names both the link and its target."""
    src = _checkpoint_dir(tmp_path / "local")
    target = tmp_path / "backup 2026" / "nes-bulk-data" / "copies"
    link = tmp_path / "copies_link"
    link.symlink_to(target)

    rc, _, err = _run([str(src), "--dest", str(link), "--allow-same-volume"], capsys)

    assert rc == 2
    assert str(link) in err and str(target) in err
    assert "does not exist" in err
    assert not target.exists()


def test_dangling_symlink_source_is_refused_by_target(tmp_path, capsys):
    dest = tmp_path / "second_volume"
    dest.mkdir()
    target = tmp_path / "backup 2026" / "nes-bulk-data" / "checkpoints"
    link = tmp_path / "checkpoints"
    link.symlink_to(target)

    rc, _, err = _run([str(link), "--dest", str(dest), "--allow-same-volume"], capsys)

    assert rc == 2
    assert err.startswith("REFUSED: source ")
    assert str(link) in err and str(target) in err
    assert list(dest.iterdir()) == []


def test_path_under_unmounted_volume_is_refused(tmp_path):
    """A directory under <volumes>/<name> that exists but is not a mount
    point is a stale mount root, not a volume. Probed against a
    tmp_path stand-in for /Volumes so the test touches nothing real."""
    volumes = tmp_path / "Volumes"
    dest = volumes / "backup 2026" / "copies"
    dest.mkdir(parents=True)

    with pytest.raises(cb.Refusal) as exc:
        cb.probe(dest, role="destination", volumes=volumes)
    assert str(volumes / "backup 2026") in str(exc.value)
    assert "not mounted" in str(exc.value)

    src = _checkpoint_dir(tmp_path / "local")
    with pytest.raises(cb.Refusal, match="not mounted"):
        cb.plan([src], dest, allow_same_volume=True, volumes=volumes)
    assert list(dest.iterdir()) == []


def test_absent_source_is_refused(tmp_path, capsys):
    dest = tmp_path / "second_volume"
    dest.mkdir()
    src = tmp_path / "local" / "nowhere"

    rc, _, err = _run([str(src), "--dest", str(dest), "--allow-same-volume"], capsys)

    assert rc == 2
    assert f"source {src} does not exist" in err
    assert list(dest.iterdir()) == []


def test_source_with_nothing_checkpoint_shaped_is_refused(tmp_path, capsys):
    dest = tmp_path / "second_volume"
    dest.mkdir()
    src = tmp_path / "local" / "logs"
    src.mkdir(parents=True)
    (src / "run.log").write_text("hello\n")

    rc, _, err = _run([str(src), "--dest", str(dest), "--allow-same-volume"], capsys)

    assert rc == 2
    assert "nothing here is a checkpoint dir" in err and str(src.resolve()) in err
    assert list(dest.iterdir()) == []


def test_same_device_is_refused_without_override(tmp_path, capsys):
    src = _checkpoint_dir(tmp_path / "local")
    dest = tmp_path / "second_volume"
    dest.mkdir()

    rc, _, err = _run([str(src), "--dest", str(dest)], capsys)

    assert rc == 2
    assert "same device" in err and "--allow-same-volume" in err
    assert list(dest.iterdir()) == []


def test_colliding_source_names_are_refused(tmp_path, capsys):
    a = _checkpoint_dir(tmp_path / "box_a")
    b = _checkpoint_dir(tmp_path / "box_b")
    dest = tmp_path / "second_volume"
    dest.mkdir()

    rc, _, err = _run([str(a), str(b), "--dest", str(dest), "--allow-same-volume"], capsys)

    assert rc == 2
    assert "distinct directory names" in err
    assert list(dest.iterdir()) == []


def test_json_report_carries_counts_and_manifest_path(tmp_path, capsys):
    src = _checkpoint_dir(tmp_path / "local")
    dest = tmp_path / "second_volume"
    dest.mkdir()

    rc, out, _ = _run([str(src), "--dest", str(dest), "--allow-same-volume", "--json"], capsys)

    assert rc == 0
    report = json.loads(out)
    assert report[0]["copied"] == 4 and report[0]["verified"] == 4
    assert report[0]["failed"] == []
    assert Path(report[0]["manifest"]).is_file()
