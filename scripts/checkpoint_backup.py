#!/usr/bin/env python3
"""Copy each checkpoint dir's winners and newest rotation to a second volume, and prove the copy.

`.gitignore` drops `checkpoints/`, `checkpoints_*/` and `runs/`, so every
checkpoint exists in exactly one place, on one volume, behind the 40 GB
disk floor and nothing else. This script makes the second copy: for
each checkpoint dir given, the `winners/` subtree, the newest
`vanilla_ppo_iter_*.pt` files (`--keep-newest`, default 1) and
`run_manifest.json` when present are copied under
`<dest>/<checkpoint dir name>/`, each copy is re-read and its sha256
held equal to the source's, and `backup_manifest.json` lands beside the
copies with one entry per file (relative path, size, sha256, mtime).
A copy that already matches by size and sha256 is verified and not
rewritten, so a re-run costs one read per file.

Refusals, all by name, all before any byte is written:

* a source or destination that does not exist, or a symlink whose
  target does not exist (on this machine `checkpoints/` and
  `runs/live_show` point into `/Volumes/backup 2026`, which is not
  always mounted; a dangling link is reported with its target);
* a destination under `/Volumes/<name>` whose volume is not mounted;
* a destination root that is absent: it is never created, because an
  absent volume and an empty volume look the same to `mkdir -p` and
  only one of them is a backup;
* a destination on the same device as a source, unless
  `--allow-same-volume` says the caller knows (a second copy on the
  disk that fails is not a second copy);
* two sources whose directory names collide under `<dest>`.

Retention on either side is not this script's decision (decision E1 is
open); it deletes nothing, anywhere.

Exit 0 when every file verified, 1 when a copy failed to verify, 2 on a
refusal.

    .venv/bin/python scripts/checkpoint_backup.py checkpoints/super_mario_bros \\
        --dest "/Volumes/backup 2026/nes-checkpoint-copies"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import NamedTuple, Optional

WINNERS_SUBDIR = "winners"
ITER_GLOB = "vanilla_ppo_iter_*.pt"
ITER_RE = re.compile(r"vanilla_ppo_iter_(\d+)\.pt$")
RUN_MANIFEST = "run_manifest.json"
BACKUP_MANIFEST = "backup_manifest.json"
VOLUMES = Path("/Volumes")
CHUNK = 8 * 1024 * 1024


class Refusal(Exception):
    """Raised before any write, with the path that stopped the run in the message."""


def probe(path: Path, *, role: str, volumes: Path = VOLUMES) -> Path:
    """Return `path` resolved, or raise Refusal naming why it cannot be used.

    Checked in this order: a dangling symlink (reported with its
    target), a path under `<volumes>/<name>` whose volume directory is
    not a mount point (unmounted), a path that does not exist (absent),
    a path that is not a directory.
    """
    if path.is_symlink():
        target = Path(os.readlink(path))
        if not target.is_absolute():
            target = path.parent / target
        if not os.path.exists(target):
            raise Refusal(
                f"{role} {path} is a symlink to {target}, which does not "
                f"exist (volume not mounted?)")
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(volumes)
    except ValueError:
        rel = None
    if rel is not None and rel.parts:
        volume = volumes / rel.parts[0]
        if not os.path.ismount(volume):
            raise Refusal(
                f"{role} {path} is under {volume}, which is not mounted")
    if not resolved.exists():
        raise Refusal(f"{role} {path} does not exist")
    if not resolved.is_dir():
        raise Refusal(f"{role} {path} is not a directory")
    return resolved


def iter_number(path: Path) -> int:
    m = ITER_RE.search(path.name)
    return int(m.group(1)) if m else -1


def select_files(source: Path, keep_newest: int) -> list[Path]:
    """The files one checkpoint dir contributes, as paths relative to it.

    `winners/**` in full, the `keep_newest` highest-numbered
    `vanilla_ppo_iter_*.pt` at the top level (the same files
    CheckpointManager.resume would load), and `run_manifest.json`.
    """
    chosen: list[Path] = []
    winners = source / WINNERS_SUBDIR
    if winners.is_dir():
        chosen.extend(p.relative_to(source)
                      for p in sorted(winners.rglob("*")) if p.is_file())
    iters = sorted((p for p in source.glob(ITER_GLOB) if p.is_file()),
                   key=iter_number)
    if keep_newest > 0:
        chosen.extend(p.relative_to(source) for p in iters[-keep_newest:])
    manifest = source / RUN_MANIFEST
    if manifest.is_file():
        chosen.append(manifest.relative_to(source))
    return chosen


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def copy_verified(src: Path, dst: Path) -> tuple[str, bool]:
    """Copy src to dst through a temp file and rename, then re-read dst.

    Returns `(sha256 of src, copied)`. `copied` is False when dst
    already held the same size and sha256 and was left alone. Raises
    ValueError when the bytes read back from dst hash differently from
    the source, with both hashes in the message.
    """
    src_hash = sha256_file(src)
    src_size = src.stat().st_size
    if dst.is_file() and dst.stat().st_size == src_size \
            and sha256_file(dst) == src_hash:
        return src_hash, False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with open(src, "rb") as fin, open(tmp, "wb") as fout:
        for block in iter(lambda: fin.read(CHUNK), b""):
            fout.write(block)
        fout.flush()
        os.fsync(fout.fileno())
    os.replace(tmp, dst)
    dst_hash = sha256_file(dst)
    if dst_hash != src_hash:
        raise ValueError(
            f"{dst} read back as sha256 {dst_hash}, source {src} is {src_hash}")
    return src_hash, True


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class SourceResult(NamedTuple):
    source: Path
    dest: Path
    copied: int
    verified: int
    failed: list[str]
    manifest: Optional[Path]


def backup_one(source: Path, dest_root: Path, *, keep_newest: int) -> SourceResult:
    """Copy one checkpoint dir's selection under `dest_root/<source.name>`.

    Every file is hashed on the source side and re-read on the
    destination side; the manifest records only hashes that matched.
    A mismatch is recorded in `failed` and the manifest is still
    written for the files that did verify.
    """
    files = select_files(source, keep_newest)
    if not files:
        raise Refusal(
            f"source {source} holds no {WINNERS_SUBDIR}/, no {ITER_GLOB} "
            f"and no {RUN_MANIFEST}; nothing here is a checkpoint dir")
    dest = dest_root / source.name
    entries = []
    copied = verified = 0
    failed: list[str] = []
    for rel in files:
        src = source / rel
        dst = dest / rel
        try:
            digest, did_copy = copy_verified(src, dst)
        except ValueError as e:
            failed.append(str(e))
            continue
        st = src.stat()
        entries.append({
            "path": rel.as_posix(),
            "size": st.st_size,
            "sha256": digest,
            "source_mtime": st.st_mtime,
            "copied": did_copy,
        })
        copied += int(did_copy)
        verified += 1
    manifest_path: Optional[Path] = None
    if entries:
        manifest_path = dest / BACKUP_MANIFEST
        write_json_atomic(manifest_path, {
            "source": str(source),
            "dest": str(dest),
            "written_at": time.time(),
            "keep_newest": keep_newest,
            "files": entries,
        })
    return SourceResult(source, dest, copied, verified, failed, manifest_path)


def plan(sources: list[Path], dest: Path, *, allow_same_volume: bool,
         volumes: Path = VOLUMES) -> tuple[list[Path], Path]:
    """Probe every path and the device split before any write. Raises Refusal."""
    dest_r = probe(dest, role="destination", volumes=volumes)
    resolved: list[Path] = []
    seen: dict[str, Path] = {}
    for s in sources:
        r = probe(s, role="source", volumes=volumes)
        if r.name in seen and seen[r.name] != r:
            raise Refusal(
                f"sources {seen[r.name]} and {r} would both land under "
                f"{dest_r / r.name}; give them distinct directory names")
        seen[r.name] = r
        if not allow_same_volume and r.stat().st_dev == dest_r.stat().st_dev:
            raise Refusal(
                f"destination {dest} is on the same device as source {s} "
                f"(st_dev {dest_r.stat().st_dev}); a copy on the disk that "
                f"fails is not a backup. Pass --allow-same-volume to override.")
        resolved.append(r)
    return resolved, dest_r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", type=Path,
                    help="checkpoint dirs (each holds winners/ and/or "
                         "vanilla_ppo_iter_*.pt)")
    ap.add_argument("--dest", type=Path, required=True,
                    help="existing root on the second volume; never created")
    ap.add_argument("--keep-newest", type=int, default=1,
                    help="how many of the newest vanilla_ppo_iter_*.pt to "
                         "copy per source (default 1; 0 copies winners "
                         "and the run manifest only)")
    ap.add_argument("--allow-same-volume", action="store_true",
                    help="permit a destination on the same device as a "
                         "source (tests, dry runs on one disk)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        sources, dest = plan(args.sources, args.dest,
                             allow_same_volume=args.allow_same_volume)
        results = [backup_one(s, dest, keep_newest=args.keep_newest)
                   for s in sources]
    except Refusal as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2

    rc = 0
    for r in results:
        if r.failed:
            rc = 1
        if args.json:
            continue
        status = "FAILED" if r.failed else "OK"
        print(f"{status} {r.source} -> {r.dest}: {r.copied} copied, "
              f"{r.verified} verified, {len(r.failed)} mismatched"
              + (f"; manifest {r.manifest}" if r.manifest else ""),
              file=sys.stderr if r.failed else sys.stdout)
        for line in r.failed:
            print(f"  MISMATCH {line}", file=sys.stderr)
    if args.json:
        print(json.dumps([{
            "source": str(r.source), "dest": str(r.dest),
            "copied": r.copied, "verified": r.verified,
            "failed": r.failed,
            "manifest": str(r.manifest) if r.manifest else None,
        } for r in results], indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
