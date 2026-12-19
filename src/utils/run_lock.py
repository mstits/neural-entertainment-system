"""Fingerprinted run-locks for processes that write shared paths.

One process per lockfile: a trainer per checkpoint dir, a chain watcher
per receipt tree, an eval pipeline per ladder dir. The lock is a small
text file:

    <pid> <optional free text>
    <ps -o lstart= fingerprint of that pid>
    <extra context lines, e.g. the ROM path>

The PID alone is not identity: after an unclean shutdown (OOM-kill,
power loss) macOS can reissue a dead process's PID to an unrelated
process within seconds of boot, which would make a stale lock look live
forever and permanently block every later unattended restart. The
start-time fingerprint (line 2) catches PID reuse; when either
fingerprint can't be determined the check stays conservative and
reports live. Release is ownership-checked the same way: a process
unlinks a lock only when its PID line names that process, so a
watcher cleaning up after its child cannot delete a lock a live
holder (including one that reclaimed the child's stale lock) owns.

History: this file extracts `scripts/train_game.py`'s `.run.lock`
implementation so other writers can share it. Two dated incidents made
the case — two chain watchers running the same 192-eval ladder against
shared receipt paths (2026-08-29, harmless only because eval rewrites
are deterministic), and a `git update-ref` race on `refs/heads/main`
between concurrent sessions. Both are the same defect: concurrent
writers on shared state with no mutual exclusion. Shell users get the
same protection via the CLI:

    python -m src.utils.run_lock runs/foo/.watch.lock -- ./chain.sh ...

which acquires (or exits 75 if a live holder exists), runs the command,
and releases on exit.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# EX_TEMPFAIL from sysexits.h: "try again later" — the conventional exit
# for "another instance is already running".
EXIT_HELD = 75


def pid_start_time(pid: int) -> Optional[str]:
    """Best-effort start-time fingerprint for `pid` (via `ps -o lstart=`).

    Returns None if `ps` is unavailable or the PID can't be resolved —
    callers must treat that as "unknown", never as "confirmed different
    process".
    """
    try:
        out = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True, text=True, timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out or None


def lock_pid_is_live(pid: int, recorded_start: str) -> bool:
    """True iff `pid` is still the process that recorded `recorded_start`.

    A bare `os.kill(pid, 0)` only proves *some* process currently holds
    that PID (success), or that one exists but isn't ours
    (PermissionError) — not that it's the same process that wrote the
    lock. Comparing start-time fingerprints catches PID reuse; when
    either fingerprint can't be determined this stays conservative and
    reports live.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # some process holds this PID, not us — check the fingerprint
    if not recorded_start:
        return True
    current_start = pid_start_time(pid)
    return current_start is None or current_start == recorded_start


@dataclass
class LockHolder:
    pid: int
    start: str
    raw: str  # full lock text, for error messages


def read_lock(path: Path) -> Optional[LockHolder]:
    """Parse an existing lockfile. None = missing or unparseable (an
    unparseable lock is stale by definition — nothing can release it)."""
    try:
        raw = Path(path).read_text()
        lines = raw.splitlines()
        pid = int(lines[0].split()[0])
    except (OSError, ValueError, IndexError):
        return None
    start = lines[1] if len(lines) > 1 else ""
    return LockHolder(pid=pid, start=start, raw=raw)


def acquire(path: Path, extra: str = "") -> Optional[LockHolder]:
    """Try to take the lock. Returns None on success, or the live
    holder that refused us.

    Creation uses O_CREAT|O_EXCL so two racing acquirers can't both
    conclude "no lock" from a stat and then overwrite each other (the
    read-check-write pattern this replaces had exactly that window). A
    stale lock (dead PID, PID-reuse mismatch, or unparseable content)
    is unlinked and the create retried once.

    The reclaim itself has a race, narrowed here rather than eliminated
    (POSIX has no compare-and-delete): A and B can both judge the same
    lock stale, A unlinks it and creates its own, and B — which read
    the lock as stale BEFORE A's create — must not let its unlink land
    on A's fresh lock. So the (inode, device) observed when the lock
    was judged stale is re-checked immediately before the unlink, and a
    changed inode skips the unlink entirely; the O_EXCL create then
    settles it, and a second EEXIST is a failure to acquire (the new
    holder is returned), never a silent success.

    Raises OSError only for filesystem failures on the create itself —
    callers decide whether that's fatal (a watcher should refuse; a
    trainer historically warns and continues).
    """
    path = Path(path)
    body = f"{os.getpid()}\n{pid_start_time(os.getpid()) or ''}\n{extra}"
    if extra and not body.endswith("\n"):
        body += "\n"
    for attempt in (1, 2):
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                         0o644)
            with os.fdopen(fd, "w") as f:
                f.write(body)
            return None
        except FileExistsError:
            holder = read_lock(path)
            if holder is not None and lock_pid_is_live(holder.pid,
                                                       holder.start):
                return holder
            # Stale (dead, reused-PID, or unparseable): reclaim.
            if attempt == 2:
                # Two stale-reclaim rounds means something else keeps
                # recreating it faster than we can claim it; treat the
                # last-read holder as live rather than loop.
                return holder or LockHolder(pid=-1, start="",
                                            raw="<unreadable>")
            # Capture the identity of the lock JUST judged stale, so
            # the unlink below can verify it is still that file.
            try:
                judged = path.stat()
                judged = (judged.st_ino, judged.st_dev)
            except OSError:
                continue  # vanished under us; just race the create
            try:
                now = path.stat()
                if (now.st_ino, now.st_dev) != judged:
                    # Someone else reclaimed between our read and now;
                    # the file on disk is THEIR fresh lock. Do not
                    # touch it — let the O_EXCL create below fail with
                    # EEXIST and report the new holder.
                    continue
                path.unlink()
            except OSError:
                continue  # vanished under us; just race the create
    return None  # unreachable; loop always returns


def release(path: Path) -> bool:
    """Remove the lockfile if it is ours or its holder is dead. Never
    raises.

    The forge watcher's cleanup once unlinked its own child's `.run.lock`
    unconditionally: correct when the child it had just SIGKILLed was
    still the holder, but a race can put ANOTHER process's fresh lock at
    that path between the child's death and the cleanup, and a non-holder
    deleting a live holder's lock is exactly the failure the lock exists
    to prevent. So release reads the lock body (pid on line 1, start-time
    fingerprint on line 2) and refuses — loudly, returning False — when
    it names a live PID that is not this process. A dead or unparseable
    holder is stale by the same verdict `read_lock` hands the next
    acquirer, so removing the lockfile here IS that reclaim, and leaving
    it after a refusal is always safe: the next acquirer either sees the
    live holder or stale-reclaims a dead one.
    """
    path = Path(path)
    try:
        raw = path.read_text()
    except OSError:
        return False  # already gone; nothing to release
    held_pid: Optional[int] = None
    recorded_start = ""
    try:
        lines = raw.splitlines()
        held_pid = int(lines[0].split()[0])
        recorded_start = lines[1] if len(lines) > 1 else ""
    except (ValueError, IndexError):
        pass  # unparseable: stale by definition, same as read_lock says
    if (held_pid is not None and held_pid != os.getpid()
            and lock_pid_is_live(held_pid, recorded_start)):
        print(f"[run_lock] {path} NOT released: it names live PID "
              f"{held_pid}, not this process ({os.getpid()}). A "
              "non-holder never deletes a live holder's lock.",
              file=sys.stderr)
        return False
    try:
        path.unlink()
    except OSError:
        return False
    return True


# ---------------------------------------------------------------------------
# Named-resource locks: same fingerprint/stale-reclaim semantics as the
# per-output-dir lock above, but keyed by a shared RESOURCE name rather than
# a path any one script owns. A path-based `.run.lock` stops two instances
# of the SAME script from colliding on the SAME --out; it says nothing about
# a different script that touches the same physical resource through a
# different --out. The emulator pool is exactly that resource: multiple
# writers (collect_substrate_pairs.py, interference_falsifier.py,
# eval_shared_substrate.py, go_explore_solve.py) step it from unrelated
# output paths, and only one can hold it at a time.
_RESOURCE_LOCK_DIR = Path(__file__).resolve().parents[2] / "runs" / ".locks"


def _resource_lock_path(name: str) -> Path:
    return _RESOURCE_LOCK_DIR / f"{name}.lock"


def acquire_resource(name: str, extra: str = "") -> Optional[LockHolder]:
    """Try to take the named-resource lock (e.g. "emulator-pool").

    Same contract as `acquire`: None on success, or the live holder that
    refused us. The lockfile lives under a fixed repo-relative location
    (`runs/.locks/<name>.lock`), not under any caller's own --out, so
    unrelated scripts stepping the same resource see each other.
    """
    path = _resource_lock_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return acquire(path, extra=extra)


def release_resource(name: str) -> None:
    """Release the named-resource lock. Never raises."""
    release(_resource_lock_path(name))


def main(argv: Optional[list] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 3 or argv[1] != "--":
        print("usage: python -m src.utils.run_lock <lockfile> -- "
              "<command> [args...]", file=sys.stderr)
        return 2
    lock_path = Path(argv[0])
    cmd = argv[2:]
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    holder = acquire(lock_path, extra=" ".join(cmd))
    if holder is not None:
        print(f"[run_lock] {lock_path} held by live PID {holder.pid} — "
              f"refusing to run a second instance.", file=sys.stderr)
        return EXIT_HELD
    try:
        return subprocess.call(cmd)
    finally:
        release(lock_path)


if __name__ == "__main__":
    raise SystemExit(main())
