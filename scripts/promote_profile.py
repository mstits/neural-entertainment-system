#!/usr/bin/env python3
"""Promote a scratch profile into configs/ under a pinned sha256, and launch
a registered run only when the profile on disk still matches that pin.

Two subcommands, one mechanism:

  promote SRC --name NAME [--force]
      Copies SRC to configs/NAME.yaml, reads the copy back, hashes the
      bytes it actually wrote, and records that hash in
      configs/NAME.yaml.sha256 in `shasum -a 256` form. Refuses to touch
      a target or a pin that already exists unless --force is passed.
      Refuses a NAME that would resolve outside configs/.

  launch --profile PATH [--sha256 HEX] [-- CMD ARGS...]
      Recomputes the profile's sha256 and compares it with the pin (the
      --sha256 argument, or the sidecar PATH.sha256 when the argument is
      absent). On a mismatch it prints both hashes and exits 3 without
      running anything. On a match it prints the launch record, whose
      `launch` line cites the pinned hash beside the argv, and then execs
      CMD when one follows `--`. The command's own `--profile` token must
      name the file that was verified, so the hash checked is the hash of
      the profile the solver will read.

Until this landed every registered Zelda cell carried its own hand-edited
copy of the same shasum-and-compare block (run 6's cell 1 launcher under
docs/receipts/zelda_l1/run6/cell1/launch.sh.txt is the committed
exemplar; run 7's six were adapted from it by hand). The hash comparison
was rewritten per run and tested by none. This script is the one copy,
and tests/test_promote_profile.py is its test.

Exit codes follow the run 6 launcher: 0 verified (and, with a command,
whatever the command returns), 2 usage or a refused write, 3 profile
mismatch. The box lock is a separate concern with its own module; a
launcher that wants both composes them:

  .venv/bin/python src/utils/box_lock.py hold --owner R8-1 \\
      --kind registered-run --reason "run 8 cell 1" -- \\
    .venv/bin/python scripts/promote_profile.py launch \\
      --profile configs/zelda_l1_roomgraph_run7.yaml -- \\
    caffeinate -is .venv/bin/python scripts/go_explore_solve.py \\
      --profile configs/zelda_l1_roomgraph_run7.yaml ...

`promote` writes into configs/ and nowhere else; `launch` writes nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CONFIGS_DIR = REPO / "configs"
PIN_SUFFIX = ".sha256"

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_MISMATCH = 3


def sha256_of(path: Path) -> str:
    """The hex sha256 of the file's bytes, the same value `shasum -a 256`
    prints."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pin_path_for(profile: Path) -> Path:
    """The sidecar that records a profile's pinned hash: PATH.sha256."""
    return profile.with_name(profile.name + PIN_SUFFIX)


def read_pin(pin: Path) -> str:
    """The hash recorded in a pin file. The file holds one `shasum -a 256`
    line, `<hex>  <name>`; only the first field is the pin."""
    text = pin.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("pin file %s is empty" % pin)
    return text.split()[0].lower()


def target_for(configs_dir: Path, name: str) -> Path:
    """configs/NAME.yaml, refusing a name that escapes configs/."""
    if not name or name != Path(name).name:
        raise ValueError(
            "--name is a bare file name, not a path: %r" % name)
    if not name.endswith(".yaml"):
        name = name + ".yaml"
    target = (configs_dir / name).resolve()
    root = configs_dir.resolve()
    if target.parent != root:
        raise ValueError(
            "%s resolves outside %s" % (target, root))
    return target


def promote(src: Path, name: str, configs_dir: Path, force: bool,
            out=sys.stdout, err=sys.stderr) -> int:
    """Copy SRC to configs/NAME.yaml and pin the hash of the bytes written.

    Returns the exit code. The two writes are the target and its pin; the
    function opens nothing else for writing."""
    if not src.is_file():
        print("promote: source %s is not a file" % src, file=err)
        return EXIT_USAGE
    try:
        target = target_for(configs_dir, name)
    except ValueError as exc:
        print("promote: refused: %s" % exc, file=err)
        return EXIT_USAGE
    if not configs_dir.is_dir():
        print("promote: configs dir %s is not a directory" % configs_dir,
              file=err)
        return EXIT_USAGE
    pin = pin_path_for(target)
    for existing in (target, pin):
        if existing.exists() and not force:
            print("promote: refused: %s exists; pass --force to replace it"
                  % existing, file=err)
            return EXIT_USAGE

    shutil.copyfile(src, target)
    written = sha256_of(target)
    source = sha256_of(src)
    if written != source:
        print("promote: the copy at %s hashes %s but the source hashes %s"
              % (target, written, source), file=err)
        return EXIT_USAGE
    pin.write_text("%s  %s\n" % (written, target.name), encoding="utf-8")

    print("promoted %s" % target, file=out)
    print("profile_path %s" % _display(target), file=out)
    print("profile_sha256 %s" % written, file=out)
    print("pin %s" % _display(pin), file=out)
    return EXIT_OK


def _display(path: Path) -> str:
    """Repo-relative when the path is under the repo, absolute otherwise."""
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def _profile_token(command: List[str]) -> Optional[str]:
    """The value the command passes to --profile, in either spelling."""
    for index, token in enumerate(command):
        if token == "--profile" and index + 1 < len(command):
            return command[index + 1]
        if token.startswith("--profile="):
            return token[len("--profile="):]
    return None


def launch(profile: Path, expected: Optional[str], command: List[str],
           out=sys.stdout, err=sys.stderr, exec_fn=os.execvp) -> int:
    """Verify the profile against its pin, print the launch record, and exec
    the command when one was given.

    Returns the exit code when nothing is exec'd. `exec_fn` replaces the
    process on the happy path; tests substitute a recorder."""
    if not profile.is_file():
        print("launch: profile %s is not a file" % profile, file=err)
        return EXIT_USAGE
    if expected is None:
        pin = pin_path_for(profile)
        if not pin.is_file():
            print("launch: no --sha256 given and no pin at %s" % pin,
                  file=err)
            return EXIT_USAGE
        try:
            expected = read_pin(pin)
        except ValueError as exc:
            print("launch: %s" % exc, file=err)
            return EXIT_USAGE
    expected = expected.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef"
                                  for c in expected):
        print("launch: %r is not a sha256 hex digest" % expected, file=err)
        return EXIT_USAGE

    if command:
        named = _profile_token(command)
        if named is None:
            print("launch: the command passes no --profile; the verified "
                  "file must be the one the solver reads", file=err)
            return EXIT_USAGE
        if Path(named).resolve() != profile.resolve():
            print("launch: the command's --profile %s is not the verified "
                  "profile %s" % (named, profile), file=err)
            return EXIT_USAGE

    measured = sha256_of(profile)
    print("profile_path %s" % _display(profile), file=out)
    print("profile_sha256_expected %s" % expected, file=out)
    print("profile_sha256_measured %s" % measured, file=out)
    if measured != expected:
        print("profile_match false", file=out)
        print("PROFILE MISMATCH, ABORT: %s hashes %s, pinned %s"
              % (profile, measured, expected), file=err)
        return EXIT_MISMATCH
    print("profile_match true", file=out)
    if not command:
        return EXIT_OK
    print("launch profile_sha256=%s argv=%s" % (expected, " ".join(command)),
          file=out)
    out.flush()
    err.flush()
    try:
        exec_fn(command[0], command)
    except OSError as exc:
        print("launch: cannot exec %s: %s" % (command[0], exc), file=err)
        return EXIT_USAGE
    return EXIT_OK


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="promote_profile",
        description="Pin a profile's sha256 in configs/ and launch a "
                    "registered run only while the file still matches it.")
    sub = ap.add_subparsers(dest="cmd")

    p_promote = sub.add_parser(
        "promote", help="copy a scratch profile into configs/ and pin it")
    p_promote.add_argument("src", help="the scratch profile to copy")
    p_promote.add_argument("--name", required=True,
                           help="bare file name under configs/, "
                                ".yaml added when missing")
    p_promote.add_argument("--configs-dir", default=str(DEFAULT_CONFIGS_DIR),
                           help="the directory to write into "
                                "(default: the repo's configs/)")
    p_promote.add_argument("--force", action="store_true",
                           help="replace an existing target and pin")

    p_launch = sub.add_parser(
        "launch", help="verify a profile against its pin, then exec CMD")
    p_launch.add_argument("--profile", required=True,
                          help="the registered profile to verify")
    p_launch.add_argument("--sha256", default=None,
                          help="the pinned hash; default: PATH.sha256")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command: List[str] = []
    if "--" in argv:
        cut = argv.index("--")
        command = argv[cut + 1:]
        argv = argv[:cut]
    if not argv:
        _parser().print_usage(sys.stderr)
        return EXIT_USAGE
    args = _parser().parse_args(argv)

    if args.cmd == "promote":
        if command:
            print("promote takes no command after --", file=sys.stderr)
            return EXIT_USAGE
        return promote(Path(args.src), args.name, Path(args.configs_dir),
                       args.force)
    if args.cmd == "launch":
        return launch(Path(args.profile), args.sha256, command)

    _parser().print_usage(sys.stderr)
    return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
