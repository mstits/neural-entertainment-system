"""One heavy job on this box at a time, across every checkout.

`run_lock.acquire` locks a path a single script owns, and
`run_lock.acquire_resource` keys on a name under `runs/.locks/` inside
whichever checkout the caller happens to be in. Neither can express the
rule the ledger keeps asking for: while a registered run owns this
machine, no full pytest suite, no cargo build and no emulator starts,
"on the live tree or in any clone". A per checkout lock is invisible to
a suite running in a scratch clone, so this lock lives outside every
checkout: `NES_BOX_LOCK` when set, else `~/.local/state/nes/box.lock`.

The body is one JSON line so it can carry who holds the box, what kind
of job it is, why, and when it expects to be done. Liveness is
`run_lock.lock_pid_is_live`, imported rather than copied, so pid reuse
after an unclean shutdown is caught here exactly as it is there.

CLI, for shells and Makefiles:

    python src/utils/box_lock.py status [--json]
    python src/utils/box_lock.py require-free --me make
    python src/utils/box_lock.py wait --minutes 25
    python src/utils/box_lock.py hold --owner R7-3 --kind registered-run \
        --reason "registered run 7 cell 3" --minutes 75 -- CMD ARGS...
    python src/utils/box_lock.py release

`hold` writes the lock with its own pid and then execs CMD, so the pid
in the lock is the solver's pid and the lock goes stale the moment the
solver exits. Exit 3 means held, 2 means usage, 0 means free or done.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, List, Optional

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.run_lock import lock_pid_is_live, pid_start_time

# "held" for every entry point: the CLI, the pytest session hook and the
# Makefile prerequisite all agree on one number so a caller can branch on
# it without parsing text.
EXIT_HELD = 3
EXIT_USAGE = 2

KINDS = ("registered-run", "forge-run", "wave", "other")


def box_lock_path() -> Path:
    """Where the box lock lives for this environment."""
    override = os.environ.get("NES_BOX_LOCK")
    if override:
        return Path(override)
    return Path.home() / ".local" / "state" / "nes" / "box.lock"


DEFAULT_PATH = box_lock_path()


def _resolve(path: Optional[Path]) -> Path:
    """None means "ask the environment now" rather than at import time."""
    return box_lock_path() if path is None else Path(path)


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _until_iso(minutes: Optional[float]) -> Optional[str]:
    if minutes is None:
        return None
    end = datetime.now(timezone.utc) + timedelta(minutes=float(minutes))
    return end.replace(microsecond=0).isoformat()


@dataclass
class Holder:
    pid: int
    pid_start: str
    owner: str
    kind: str
    reason: str
    since: str
    until: Optional[str]
    cmd: str
    path: Path


def read(path: Path = DEFAULT_PATH) -> Optional[Holder]:
    """Parse the lock file. Missing or unparseable reads as None.

    An unparseable lock is stale by definition: nothing can release a
    record no one can identify.
    """
    path = _resolve(path)
    try:
        raw = path.read_text()
        blob = json.loads(raw)
        pid = int(blob["pid"])
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return Holder(
        pid=pid,
        pid_start=str(blob.get("pid_start") or ""),
        owner=str(blob.get("owner") or "unknown"),
        kind=str(blob.get("kind") or "other"),
        reason=str(blob.get("reason") or ""),
        since=str(blob.get("since") or ""),
        until=blob.get("until") or None,
        cmd=str(blob.get("cmd") or ""),
        path=path,
    )


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


def holder(path: Path = DEFAULT_PATH) -> Optional[Holder]:
    """The live holder of the box, or None.

    A stale file (dead pid, a reused pid with another start time, or an
    unparseable body) is unlinked on the way out, so the next caller
    sees a free box instead of a permanent block.
    """
    path = _resolve(path)
    found = read(path)
    if found is None:
        if path.exists():
            _unlink(path)
        return None
    if lock_pid_is_live(found.pid, found.pid_start):
        return found
    _unlink(path)
    return None


def hold(
    owner: str,
    kind: str,
    reason: str,
    minutes: Optional[float] = None,
    path: Path = DEFAULT_PATH,
    pid: Optional[int] = None,
    cmd: Optional[str] = None,
) -> Optional[Holder]:
    """Take the box for `pid` (this process by default).

    Returns None on success, or the live holder that refused us. The
    create is O_CREAT|O_EXCL so two racing holders cannot both read "no
    lock" and then overwrite each other; one stale reclaim is attempted
    and then we give up rather than loop against something recreating
    the file. This is `run_lock.acquire`'s shape with a JSON body.
    """
    path = _resolve(path)
    pid = os.getpid() if pid is None else int(pid)
    body = json.dumps(
        {
            "pid": pid,
            "pid_start": pid_start_time(pid) or "",
            "owner": owner,
            "kind": kind,
            "reason": reason,
            "since": _now_iso(),
            "until": _until_iso(minutes),
            "cmd": " ".join(sys.argv) if cmd is None else cmd,
        }
    ) + "\n"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    for attempt in (1, 2):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            with os.fdopen(fd, "w") as handle:
                handle.write(body)
            return None
        except FileExistsError:
            found = read(path)
            if found is not None and lock_pid_is_live(found.pid, found.pid_start):
                return found
            if attempt == 2:
                return found or Holder(
                    pid=-1, pid_start="", owner="unknown", kind="other",
                    reason="unreadable lock kept being recreated",
                    since="", until=None, cmd="", path=path,
                )
            _unlink(path)
    return None


def release(path: Path = DEFAULT_PATH, force: bool = False) -> bool:
    """Drop the lock when it is ours or already dead.

    A live foreign holder is left in place and False is returned, unless
    `force` says otherwise. Releasing somebody else's registered run by
    accident is the failure this refuses.
    """
    path = _resolve(path)
    found = read(path)
    if found is None:
        if path.exists():
            _unlink(path)
        return True
    live = lock_pid_is_live(found.pid, found.pid_start)
    if force or not live or found.pid == os.getpid():
        _unlink(path)
        return True
    return False


def refuse_if_held(me: str, path: Path = DEFAULT_PATH) -> Optional[Holder]:
    """The live holder when it is not this process, else None.

    `me` is recorded nowhere; it names the refused caller in the
    message so a reader knows what just declined to start.
    """
    found = holder(path)
    if found is not None and found.pid != os.getpid():
        return found
    return None


def wait_free(
    path: Path = DEFAULT_PATH,
    max_s: float = 1500.0,
    poll_s: float = 30.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.time,
) -> Optional[Holder]:
    """Block until the box is free. None when it freed, else the holder
    still live at the deadline. The clock and sleep are injectable so a
    test can prove the deadline without waiting on one."""
    deadline = clock_fn() + float(max_s)
    while True:
        found = holder(path)
        if found is None:
            return None
        if clock_fn() >= deadline:
            return found
        sleep_fn(float(poll_s))


def describe(h: Holder) -> str:
    """One line naming who holds the box, since when, and why."""
    return (
        "box held by {owner} ({kind}, pid {pid}) since {since} "
        "until {until}: {reason}"
    ).format(
        owner=h.owner, kind=h.kind, pid=h.pid, since=h.since or "unknown",
        until=h.until or "open", reason=h.reason or "no reason recorded",
    )


def _as_json(h: Holder) -> str:
    blob = {
        "pid": h.pid, "pid_start": h.pid_start, "owner": h.owner,
        "kind": h.kind, "reason": h.reason, "since": h.since,
        "until": h.until, "cmd": h.cmd, "path": str(h.path),
    }
    return json.dumps(blob, sort_keys=True)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="box_lock", description=__doc__)
    sub = ap.add_subparsers(dest="cmd")

    p_status = sub.add_parser("status", help="print the holder, if any")
    p_status.add_argument("--json", action="store_true")
    p_status.add_argument("--path", default=None)

    p_free = sub.add_parser("require-free", help="exit 3 while the box is held")
    p_free.add_argument("--me", required=True)
    p_free.add_argument("--path", default=None)

    p_wait = sub.add_parser("wait", help="block until the box is free")
    p_wait.add_argument("--minutes", type=float, required=True)
    p_wait.add_argument("--poll", type=float, default=30.0)
    p_wait.add_argument("--path", default=None)

    p_hold = sub.add_parser("hold", help="take the box, then exec a command")
    p_hold.add_argument("--owner", required=True)
    p_hold.add_argument("--kind", required=True, choices=list(KINDS))
    p_hold.add_argument("--reason", required=True)
    p_hold.add_argument("--minutes", type=float, default=None)
    p_hold.add_argument("--path", default=None)
    p_hold.add_argument("--no-exec", action="store_true")

    p_rel = sub.add_parser("release", help="drop the lock")
    p_rel.add_argument("--force", action="store_true")
    p_rel.add_argument("--path", default=None)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    tail: List[str] = []
    if "--" in argv:
        cut = argv.index("--")
        tail = argv[cut + 1:]
        argv = argv[:cut]
    if not argv:
        _parser().print_usage(sys.stderr)
        return EXIT_USAGE
    args = _parser().parse_args(argv)
    path = _resolve(args.path)

    if args.cmd == "status":
        found = holder(path)
        if found is None:
            print(json.dumps({"held": False}) if args.json else "box free")
            return 0
        print(_as_json(found) if args.json else describe(found))
        return EXIT_HELD

    if args.cmd == "require-free":
        found = refuse_if_held(args.me, path=path)
        if found is None:
            return 0
        print(describe(found) + "; " + args.me + " does not start while the "
              "box is held", file=sys.stderr)
        return EXIT_HELD

    if args.cmd == "wait":
        found = wait_free(path=path, max_s=args.minutes * 60.0,
                          poll_s=args.poll)
        if found is None:
            print("box free")
            return 0
        print(describe(found) + "; still held at the deadline", file=sys.stderr)
        return EXIT_HELD

    if args.cmd == "release":
        return 0 if release(path=path, force=args.force) else EXIT_HELD

    if args.cmd == "hold":
        if not tail:
            print("hold needs a command: ... hold --owner O --kind K "
                  "--reason R -- CMD ARGS...", file=sys.stderr)
            return EXIT_USAGE
        found = hold(args.owner, args.kind, args.reason, minutes=args.minutes,
                     path=path, cmd=" ".join(tail))
        if found is not None:
            print(describe(found), file=sys.stderr)
            return EXIT_HELD
        if args.no_exec:
            try:
                return subprocess.run(tail).returncode
            finally:
                release(path=path)
        try:
            sys.stdout.flush()
            sys.stderr.flush()
            os.execvp(tail[0], tail)
        except OSError as exc:
            release(path=path)
            print("cannot exec " + tail[0] + ": " + str(exc), file=sys.stderr)
            return EXIT_USAGE

    _parser().print_usage(sys.stderr)
    return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())
