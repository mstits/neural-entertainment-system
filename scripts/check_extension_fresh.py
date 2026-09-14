#!/usr/bin/env python3
"""Refuse `make test` when the installed nes_core extension predates its source.

Nothing in the `test` prerequisite chain rebuilds the PyO3 extension
pytest imports as `nes_core`: `rust-check` runs `cargo check`, which
compiles and installs nothing, and the only builder is `make build`
(`maturin develop --release`). So pytest can pass against whatever .so
`make build` last wrote into the venv, however many Rust edits ago that
was, and nothing in the gate's output says so.

This check reads the installed .so's modification time and the
modification time of every file the extension is built from
(nes_core/src/**/*.rs, Cargo.toml, Cargo.lock, pyproject.toml). Any
source newer than the .so means a stale extension: exit 1, naming the
.so, its build id and the newest source. The build id is the sha256_16
of the .so bytes that src/training/run_manifest.py stamps into every
run manifest, so the binary this gate names is the one a manifest
would have recorded.

Modification times, not a hash of a fresh build: a fresh build is
`make build`, and this gate exists to say when that must run, not to
run it. A checkout that rewrites a source file without changing it
trips the gate too; `make build` clears it either way.

    .venv/bin/python scripts/check_extension_fresh.py
    .venv/bin/python scripts/check_extension_fresh.py --so x.so --crate nes_core
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import NamedTuple, Optional

REPO = Path(__file__).resolve().parent.parent
CRATE = REPO / "nes_core"
SO_NAME = "nes_core.abi3.so"
BUILD_TARGET = "make build"

# Everything maturin compiles into the .so. tests/, benches/ and
# examples/ under nes_core/ are left out on purpose: editing them
# cannot change the extension.
SOURCE_GLOBS = ("src/**/*.rs",)
SOURCE_FILES = ("Cargo.toml", "Cargo.lock", "pyproject.toml")


def build_id(so: Path) -> dict:
    """The id `_nes_core_build_id` in src/training/run_manifest.py
    records: the .so's basename and the first sixteen hex digits of its
    sha256. tests/test_check_extension_fresh.py holds the two equal on
    the installed extension."""
    return {"module": so.name,
            "sha256_16": hashlib.sha256(so.read_bytes()).hexdigest()[:16]}


def source_files(crate: Path) -> list[Path]:
    found: list[Path] = []
    for pattern in SOURCE_GLOBS:
        found.extend(p for p in crate.glob(pattern) if p.is_file())
    for name in SOURCE_FILES:
        p = crate / name
        if p.is_file():
            found.append(p)
    return sorted(found)


def installed_extension() -> Optional[Path]:
    """The .so this interpreter imports as nes_core, resolved the way
    run_manifest.py resolves it, or None when nes_core is not installed
    here."""
    try:
        import nes_core
    except ImportError:
        return None
    so = Path(nes_core.__file__).with_name(SO_NAME)
    if so.exists():
        return so
    try:
        return Path(nes_core.nes_core.__file__)
    except AttributeError:
        return None


class Freshness(NamedTuple):
    so: Path
    so_mtime: float
    newest: Path
    newest_mtime: float
    stale: bool
    build: dict


def check(so: Path, crate: Path) -> Freshness:
    """Compare the .so against the newest source it was built from.
    Raises FileNotFoundError when the crate has no sources to compare
    against, which is a broken checkout rather than a fresh or stale
    extension."""
    sources = source_files(crate)
    if not sources:
        raise FileNotFoundError(f"no nes_core sources under {crate}")
    newest = max(sources, key=lambda p: p.stat().st_mtime)
    so_mtime = so.stat().st_mtime
    newest_mtime = newest.stat().st_mtime
    return Freshness(so, so_mtime, newest, newest_mtime,
                     so_mtime < newest_mtime, build_id(so))


def _span(seconds: float) -> str:
    seconds = abs(int(seconds))
    if seconds < 90:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 90:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours}h{minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d{hours:02d}h"


def report(f: Freshness) -> str:
    lag = _span(f.newest_mtime - f.so_mtime)
    if f.stale:
        return (f"STALE nes_core extension: {f.so} (build {f.build['sha256_16']}) "
                f"is {lag} older than {f.newest}; run `{BUILD_TARGET}`")
    return (f"nes_core extension {f.so.name} build {f.build['sha256_16']} "
            f"is {lag} newer than {f.newest}, the newest source")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--so", type=Path, default=None,
                    help="extension to check (default: the one this "
                         "interpreter imports as nes_core)")
    ap.add_argument("--crate", type=Path, default=CRATE,
                    help="crate directory holding src/ and Cargo.toml")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    so = args.so if args.so is not None else installed_extension()
    if so is None or not so.is_file():
        where = (str(so) if so is not None
                 else f"the nes_core package of {sys.executable}")
        print(f"MISSING nes_core extension: nothing at {where}; "
              f"run `{BUILD_TARGET}`", file=sys.stderr)
        return 1
    try:
        f = check(so, args.crate)
    except FileNotFoundError as e:
        print(f"check_extension_fresh: {e}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({
            "so": str(f.so), "so_mtime": f.so_mtime,
            "newest_source": str(f.newest), "newest_mtime": f.newest_mtime,
            "stale": f.stale, "build": f.build,
        }, indent=2))
    else:
        print(report(f), file=sys.stderr if f.stale else sys.stdout)
    return 1 if f.stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
