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

A second file sits beside the lock, `<lock>.reclaim`, and is empty on
purpose: it is the flock'd mutex every reclaim of a stale lock is taken
under, so the entry a reclaimer unlinks is the entry it just read. It is
never unlinked and holds no state. Deleting it is safe but pointless.

CLI, for shells and Makefiles:

    python src/utils/box_lock.py status [--json]
    python src/utils/box_lock.py require-free --me make
    python src/utils/box_lock.py wait --minutes 25
    python src/utils/box_lock.py hold --owner R7-3 --kind registered-run \
        --reason "registered run 7 cell 3" --minutes 75 -- CMD ARGS...
    python src/utils/box_lock.py release

`hold` writes the lock with its own pid, exports that pid to CMD and
everything CMD starts as NES_BOX_HOLDER_PID, and then execs CMD, so
the pid in the lock is the solver's pid and the lock goes stale the
moment the solver exits. Exit 3 means held, 2 means usage, 0 means
free or done.

Python API, for the heavy entry points themselves:

    from src.utils import box_lock
    box_lock.guard("live_solve_show")   # exits 3 while the box is held

`guard` exists because the Makefile's `box-free` prerequisite only
covers callers that arrive through make, and make is not the only door.
`scripts/show_launcher.py` launches the show with `subprocess.Popen`,
and every one of these scripts runs fine as a bare
`python scripts/<name>.py`. A gate that lives only in the Makefile is a
gate on one of three doors. `tests/conftest.py` already put the same
refusal inside pytest for exactly this reason; `guard` is that move for
the scripts, with one implementation instead of one per caller.

Who the guard lets through is `started_by`: the holder itself, and
any process started under it, which is what a suite or a solver
running under `hold` starts as its subprocesses. Kinship is read two
ways, the parent chain from `ps` and the NES_BOX_HOLDER_PID marker
`hold` exports, so a child that lost its chain (a parent that exited,
a double fork) still proves its line. A process that is neither is a
stranger, and a stranger is refused whatever launched it: a scheduled
job that starts nine minutes into a wave shares no chain with the
wave's holder and carries no marker, which is the incident this lock
came out of.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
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

# Exported by the CLI's `hold` to the command it runs and inherited by
# everything under that command. `started_by` reads it back, and
# honours it only when it names the pid that holds the lock now, so a
# marker left over from an earlier hold cannot pass a stranger.
HOLDER_PID_ENV = "NES_BOX_HOLDER_PID"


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


STUCK_UNREADABLE = "stale lock could not be removed"
STUCK_RECREATED = "unreadable lock kept being recreated"


def _unlink(path: Path) -> bool:
    """Drop a stale lock, reporting whether the path is really gone.

    The failure that matters is a removal that cannot happen: a
    directory sitting at the lock path, or a stale file in a directory
    this process cannot write. Swallowing that error let every reader
    answer "free" for a state `hold` can never take.
    """
    try:
        path.unlink()
    except FileNotFoundError:
        return True
    except OSError:
        return not path.exists()
    return True


def _stuck(path: Path, reason: str) -> Holder:
    """The holder that stands for a lock nothing here can clear.

    Readers get a holder rather than None so `status`, `require-free`,
    `wait`, `release` and `hold` all refuse on one file state instead
    of handing back three different answers.
    """
    return Holder(
        pid=-1, pid_start="", owner="unknown", kind="other",
        reason=reason + ": " + str(path), since="", until=None, cmd="",
        path=path,
    )


def _create(path: Path, body: str) -> None:
    """Put the whole record at `path` in one step, or raise
    FileExistsError because someone has it.

    Creating the lock with O_CREAT|O_EXCL and writing the body
    afterwards leaves the lock present and zero bytes for the length of
    that gap. Anything that reads the lock in the gap parses nothing,
    and `read` calls an unparseable lock stale by definition, so
    `holder` unlinks it and reports a free box while the holder that
    just created it believes it owns the box. The body goes to a
    private temp file in the lock's own directory instead, and the temp
    file is hard linked onto the lock path: the path either does not
    exist or holds the complete record, never anything in between.

    `os.link` raises FileExistsError when the destination exists, which
    is the same refusal O_EXCL gave, so the create is still the
    decision: of two processes that both see no lock, exactly one gets
    the file. It needs a filesystem with hard links and the temp file is
    made in the lock's own directory to keep both names on one
    filesystem; the OSError from a filesystem without them is left to
    propagate, since a lock that cannot be published in one step is not
    a lock worth reporting as taken.

    A directory that refuses the temp file refuses the lock's own create
    too. When the lock is already there, that is the refusal the caller
    is owed and O_EXCL would have reported it without ever reaching the
    directory's mode, so FileExistsError is raised rather than the
    directory's own error, and `hold` names the holder instead of
    blaming the filesystem.

    No fsync: the record only has to be visible to other readers on
    this machine, which the page cache already guarantees, and a crash
    that loses it also kills the pid the lock names, so what survives
    reads as stale either way.
    """
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent), prefix="." + path.name + ".", suffix=".tmp",
        )
    except OSError:
        if path.exists():
            raise FileExistsError(
                errno.EEXIST, os.strerror(errno.EEXIST), str(path))
        raise
    tmp = Path(tmp_name)
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "w") as handle:
            handle.write(body)
        os.link(str(tmp), str(path))
    finally:
        _unlink(tmp)


def reclaim_guard_path(path: Path) -> Path:
    """The reclaim mutex beside `path`. Created once, never unlinked.

    Named apart from any refusal helper: this file gates the reclaim of a
    stale lock, it does not decide whether a caller may start.
    """
    path = _resolve(path)
    return path.parent / (path.name + ".reclaim")


@contextmanager
def _reclaim_guard(path: Path):
    """Hold the reclaim mutex for `path` across processes and threads.

    Reclaiming a stale lock is a read, an unlink and a create: three
    syscalls, and the file can be replaced between any two of them. A
    reclaimer that unlinks by path alone therefore deletes whatever sits
    there at that instant, which may be the fresh lock a concurrent
    winner just wrote, and then creates its own on top. That is how two
    processes both take the box.

    `flock` on a sibling file that is never unlinked closes the window:
    the entry that gets unlinked is the entry that was just read, because
    nothing else can be reclaiming in between. The mutex is advisory,
    lives on the open file description, and the kernel drops it when the
    holder exits or execs a command that closes the fd, so unlike the
    lock it guards it cannot itself go stale. Every unlink of the lock
    file happens under it.

    Yields True while the mutex is held and False when the directory
    refuses the guard file. False means nothing may be reclaimed:
    reclaiming with no exclusion is the failure this exists to stop. A
    directory that refuses this file also refuses the lock's own unlink,
    so the caller reports the lock as held on the same evidence
    `_unlink` returning False gives it, rather than raising an OSError
    at a reader that only asked who holds the box.
    """
    try:
        fd = os.open(str(reclaim_guard_path(path)),
                     os.O_CREAT | os.O_RDWR, 0o644)
    except OSError:
        yield False
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
    except OSError:
        os.close(fd)
        yield False
        return
    try:
        yield True
    finally:
        os.close(fd)


def holder(path: Path = DEFAULT_PATH) -> Optional[Holder]:
    """The live holder of the box, or None.

    A stale file (dead pid, a reused pid with another start time, or an
    unparseable body) is unlinked on the way out, so the next caller
    sees a free box instead of a permanent block.

    The unlink happens under `_reclaim_guard`, and only after a second
    read still reports the file stale. Every read-only check lands here
    (`refuse_if_held`, the pytest session hook, `make box-free`), and one
    that deleted the lock a registered run wrote between the first read
    and the unlink would then report a free box while that run is still
    going. A live holder found on the second read is returned, not
    deleted.

    A stale lock that will not unlink is not a free box either. `hold`
    cannot take that path, so it is reported as held rather than
    cleared, naming the file a human has to deal with. The same applies
    when the reclaim mutex itself cannot be created: nothing may be
    reclaimed without it, so the lock stands.
    """
    path = _resolve(path)
    found = read(path)
    if found is not None and lock_pid_is_live(found.pid, found.pid_start):
        return found
    if found is None and not path.exists():
        return None
    with _reclaim_guard(path) as guarded:
        found = read(path)
        if found is None:
            if not path.exists():
                return None
            if not guarded or not _unlink(path):
                return _stuck(path, STUCK_UNREADABLE)
            return None
        if lock_pid_is_live(found.pid, found.pid_start):
            return found
        if not guarded or not _unlink(path):
            return found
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
    record is published by `_create` in one step, so two racing holders
    cannot both read "no lock" and then overwrite each other and no
    reader can catch the lock half written; one stale reclaim is
    attempted and then we give up rather than loop against something
    recreating the file. This is `run_lock.acquire`'s shape with a JSON
    body.

    The reclaim runs under `_reclaim_guard`, and the read that calls the
    file stale, the unlink and the replacing create are all inside it.
    Unguarded, two holders that read the same stale body both unlink by
    path and both create: the second unlink deletes the first winner's
    live lock, and `hold` returns None twice for one box. A reclaim that
    cannot happen, because the mutex or the unlink was refused, returns
    the holder that stands for the lock nothing here can clear rather
    than taking the box.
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
    try:
        _create(path, body)
        return None
    except FileExistsError:
        pass
    with _reclaim_guard(path) as guarded:
        found = read(path)
        if found is not None and lock_pid_is_live(found.pid, found.pid_start):
            return found
        if not guarded or not _unlink(path):
            return found or _stuck(path, STUCK_UNREADABLE)
        try:
            _create(path, body)
            return None
        except FileExistsError:
            found = read(path)
            if found is not None and lock_pid_is_live(found.pid, found.pid_start):
                return found
            return found or _stuck(path, STUCK_RECREATED)


def release(path: Path = DEFAULT_PATH, force: bool = False) -> bool:
    """Drop the lock when it is ours or already dead.

    A live foreign holder is left in place and False is returned, unless
    `force` says otherwise. Releasing somebody else's registered run by
    accident is the failure this refuses, so the read that decides and
    the unlink that acts on it both run under `_reclaim_guard`: read
    outside it and the lock can be reclaimed and replaced before the
    unlink, which drops the new holder's lock instead of the dead one.

    False also covers the lock this process was entitled to drop and
    could not, so a caller never reads a still-locked box as released.
    """
    path = _resolve(path)
    if not path.exists():
        return True
    with _reclaim_guard(path) as guarded:
        found = read(path)
        if found is None:
            if not path.exists():
                return True
            return bool(guarded) and _unlink(path)
        live = lock_pid_is_live(found.pid, found.pid_start)
        if force or not live or found.pid == os.getpid():
            return bool(guarded) and _unlink(path)
        return False


def parent_pids() -> dict:
    """pid -> parent pid for every process `ps` can see, {} if it cannot.

    One `ps -axo pid=,ppid=` rather than one `ps -p` per step, so the
    walk in `ancestors` reads a single snapshot of the table.
    """
    try:
        out = subprocess.run(
            ["ps", "-axo", "pid=,ppid="], capture_output=True, text=True,
            timeout=20.0,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    table = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            table[int(parts[0])] = int(parts[1])
    return table


def ancestors(pid: int, table: Optional[dict] = None) -> List[int]:
    """The parent chain above `pid`, nearest first.

    Stops before pid 1: launchd is above every process on the machine,
    so a chain that reached it would make everything kin to a lock
    held for pid 1, and nothing legitimate holds the box as launchd. A
    table read from `ps` cannot cycle, but the walk is bounded anyway
    so a corrupt table cannot spin it.
    """
    if table is None:
        table = parent_pids()
    chain: List[int] = []
    cur = table.get(pid)
    while (cur is not None and cur > 1 and cur not in chain
           and len(chain) < 256):
        chain.append(cur)
        cur = table.get(cur)
    return chain


def started_by(pid: int) -> bool:
    """True when this process is `pid` or runs under it.

    Two readings, either of which answers yes. The parent chain from
    `ps`: a script the suite starts has the suite as its parent, and a
    worker that script starts has it as a grandparent. The
    NES_BOX_HOLDER_PID marker: `hold` exports its own pid to the
    command it execs, every descendant inherits it, and a descendant
    whose chain was cut (its parent exited and it was reparented to
    launchd, or it double forked on purpose) still carries it.

    The marker counts only when it names `pid`, the holder of the lock
    being asked about now. A marker left in the environment by an
    earlier hold names a pid that is not this holder's and is ignored.
    The marker is not a credential: the lock is advisory among
    cooperating jobs on one machine, and anything that can set an
    environment variable can also delete the lock file.

    `pid` at or below zero is nobody, including the pid -1 that stands
    for a lock nothing here can clear. A `ps` that cannot be read gives
    an empty chain, so the answer falls to the marker and the own pid,
    which refuses rather than lets through.
    """
    if pid <= 0:
        return False
    me = os.getpid()
    if pid == me:
        return True
    if os.environ.get(HOLDER_PID_ENV, "").strip() == str(pid):
        return True
    return pid in ancestors(me)


def refuse_if_held(me: str, path: Path = DEFAULT_PATH) -> Optional[Holder]:
    """The live holder unless this process runs under it, else None.

    `me` is recorded nowhere; it names the refused caller in the
    message so a reader knows what just declined to start.

    Somebody else is any process that is not the holder and was not
    started by it; see `started_by`. A subprocess of the holder is the
    holder's own work, which is how a suite running under `hold`
    starts every script it tests, and how a solver under `hold` starts
    its workers. The 2026-09-09 landing refused exactly those and lost
    seventeen tests to `eval_game does not start while the box is
    held`.
    """
    found = holder(path)
    if found is not None and not started_by(found.pid):
        return found
    return None


def _refusal_line(me: str, h: Holder) -> str:
    """The one line every refusing entry point prints, worded once."""
    return describe(h) + "; " + me + " does not start while the box is held"


def guard(me: str, path: Path = DEFAULT_PATH) -> None:
    """Refuse to start heavy work while somebody else holds the box.

    Returns None when the box is free, or when this process is the
    holder or runs under it (`started_by`), so a job can run under its
    own lock and start what it needs. Otherwise prints
    the holder line to stderr and raises `SystemExit(EXIT_HELD)`, so a
    script that calls this as the first statement of `main` exits 3 the
    way `make box-free` does.
    """
    found = refuse_if_held(me, path=path)
    if found is None:
        return
    print(_refusal_line(me, found), file=sys.stderr)
    raise SystemExit(EXIT_HELD)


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
        print(_refusal_line(args.me, found), file=sys.stderr)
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
        os.environ[HOLDER_PID_ENV] = str(os.getpid())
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
