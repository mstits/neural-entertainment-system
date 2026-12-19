"""The shared fingerprinted run-lock (src/utils/run_lock.py).

Extracted from train_game.py after two dated concurrent-writer
incidents (duplicate chain watchers on one ladder 2026-08-29; the
update-ref race before that). The contract under test: one live holder
per lockfile, stale locks (dead PID / reused PID / unparseable) are
reclaimed, and the CLI wrapper refuses a second instance with exit 75.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import src.utils.run_lock as run_lock  # noqa: E402
from src.utils.run_lock import (  # noqa: E402
    EXIT_HELD,
    acquire,
    acquire_resource,
    lock_pid_is_live,
    pid_start_time,
    read_lock,
    release,
    release_resource,
)


def test_acquire_fresh_then_release(tmp_path):
    lock = tmp_path / ".run.lock"
    assert acquire(lock, extra="roms/x.nes") is None
    holder = read_lock(lock)
    assert holder.pid == os.getpid()
    assert "roms/x.nes" in holder.raw
    release(lock)
    assert not lock.exists()


def test_second_acquire_refuses_while_holder_lives(tmp_path):
    lock = tmp_path / ".run.lock"
    assert acquire(lock) is None
    # Same process is trivially alive: the second acquire must refuse
    # and name the holder.
    holder = acquire(lock)
    assert holder is not None and holder.pid == os.getpid()


def test_stale_dead_pid_is_reclaimed(tmp_path):
    lock = tmp_path / ".run.lock"
    # A child that has exited: its PID is (very likely) unclaimed, and
    # even if recycled the recorded fingerprint won't match.
    proc = subprocess.run([sys.executable, "-c", "print('x')"],
                          capture_output=True)
    assert proc.returncode == 0
    dead_pid = 999999  # above macOS PID_MAX (99998) — guaranteed dead
    lock.write_text(f"{dead_pid}\nWed Jan  1 00:00:00 2020\n")
    assert acquire(lock) is None, "a dead holder must be reclaimed"
    assert read_lock(lock).pid == os.getpid()


def test_pid_reuse_is_not_mistaken_for_liveness(tmp_path):
    lock = tmp_path / ".run.lock"
    # A LIVE pid (ours) but a fingerprint from a different boot era:
    # that's PID reuse, and the lock is stale.
    lock.write_text(f"{os.getpid()}\nWed Jan  1 00:00:00 2020\n")
    assert not lock_pid_is_live(os.getpid(), "Wed Jan  1 00:00:00 2020")
    assert acquire(lock) is None


def test_unparseable_lock_is_stale(tmp_path):
    lock = tmp_path / ".run.lock"
    lock.write_text("not-a-pid\n")
    assert read_lock(lock) is None
    assert acquire(lock) is None


def test_stale_reclaim_does_not_delete_another_acquirers_fresh_lock(
        tmp_path, monkeypatch):
    """THE STALE-RECLAIM RACE. A and B both judge lock L stale; A
    unlinks it and creates lock_A; B -- which read L as stale BEFORE
    A's create -- must not let its unconditional unlink land on A's
    fresh lock, or both processes believe they hold the lock. The fix
    re-checks the (inode, device) observed when the lock was judged
    stale immediately before unlinking, skips the unlink when it
    changed, and lets the O_EXCL create settle it: a second EEXIST is
    a failure to acquire, never a silent success.

    Simulated here by stubbing `Path.stat` so the second stat inside
    `acquire` (the re-check) observes a different inode than the first
    (the judgment) -- exactly what another acquirer's reclaim in
    between looks like.

    Revert-verify: deleting the re-check (unlinking unconditionally)
    makes this test fail -- the lock is deleted and acquire reports
    success; restored, the lock survives and acquire reports failure.
    """
    import pathlib

    lock = tmp_path / ".run.lock"
    dead_pid = 999999  # above macOS PID_MAX -- guaranteed dead
    lock.write_text(f"{dead_pid}\nWed Jan  1 00:00:00 2020\n")

    class _Stat:
        def __init__(self, ino, dev):
            self.st_ino, self.st_dev = ino, dev

    seen = []

    def fake_stat(path, **kwargs):
        seen.append(1)
        if len(seen) == 1:
            return _Stat(1001, 1)   # the lock just judged stale
        return _Stat(2002, 1)       # someone else's fresh lock

    monkeypatch.setattr(pathlib.Path, "stat", fake_stat)

    holder = acquire(lock)
    assert holder is not None, (
        "the retried O_EXCL create hit EEXIST: that is a failure to "
        "acquire (the new holder is returned), never a silent success")
    assert lock.exists(), (
        "the stale-reclaim path must NOT delete a lock whose inode "
        "changed between judgment and unlink -- that file is now "
        "another acquirer's live lock")
    assert read_lock(lock).pid == dead_pid, (
        "the lock that survived is the one on disk; acquire must not "
        "have touched it")


def test_release_with_a_foreign_holders_lock_does_not_unlink(
        tmp_path, capsys):
    """A non-holder deleting a live holder's lock is exactly the
    failure the lock exists to prevent -- and the forge watcher once
    did it to its own child: run_block's cleanup called `release` on a
    lockfile the CHILD process created. `release` now reads the lock
    body and refuses to unlink a PID that is not this process.

    Revert-verify: restoring the old unconditional `Path(path).unlink()`
    makes this test fail (the lock is gone) and the forge watcher's
    cleanup deletes a live holder's lock; restored, it passes.
    """
    lock = tmp_path / ".run.lock"
    holder = os.getppid()  # alive, and not this process
    lock.write_text(f"{holder}\n{pid_start_time(holder)}\n"
                    "held by another process\n")
    assert release(lock) is False
    assert lock.exists(), (
        "a foreign holder's lock must be left in place, where the next "
        "acquirer either sees the live holder or stale-reclaims a dead "
        "one -- leaving it is always safe, deleting it is not")
    assert str(holder) in capsys.readouterr().err, (
        "the refusal must be loud, not a silent no-op")


def test_release_still_removes_our_own_lock(tmp_path):
    """The ownership check must not break the ordinary case: the
    process that acquired the lock can still release it."""
    lock = tmp_path / ".run.lock"
    assert acquire(lock, extra="pytest") is None
    assert release(lock) is True
    assert not lock.exists()


def test_missing_fingerprint_stays_conservative():
    # No recorded start-time + a live PID = live (never "confirmed
    # different process" on missing data).
    assert lock_pid_is_live(os.getpid(), "")
    my_start = pid_start_time(os.getpid())
    assert my_start  # ps must resolve our own PID on macOS
    assert lock_pid_is_live(os.getpid(), my_start)


def test_cli_runs_command_and_releases(tmp_path):
    lock = tmp_path / ".watch.lock"
    r = subprocess.run(
        [sys.executable, "-m", "src.utils.run_lock", str(lock),
         "--", sys.executable, "-c", "import sys; sys.exit(7)"],
        cwd=REPO, capture_output=True,
    )
    assert r.returncode == 7, "wrapper must pass through the exit code"
    assert not lock.exists(), "wrapper must release on exit"


def test_cli_refuses_second_instance_with_exit_75(tmp_path):
    lock = tmp_path / ".watch.lock"
    # First instance: hold the lock while a second tries to start.
    first = subprocess.Popen(
        [sys.executable, "-m", "src.utils.run_lock", str(lock),
         "--", sys.executable, "-c",
         "import time,sys; print('up',flush=True); time.sleep(30)"],
        cwd=REPO, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert first.stdout.readline().strip() == "up"
        second = subprocess.run(
            [sys.executable, "-m", "src.utils.run_lock", str(lock),
             "--", sys.executable, "-c", "print('should not run')"],
            cwd=REPO, capture_output=True, text=True, timeout=30,
        )
        assert second.returncode == EXIT_HELD
        assert "should not run" not in second.stdout
    finally:
        first.kill()
        first.wait()


def test_cli_usage_error_without_separator():
    r = subprocess.run(
        [sys.executable, "-m", "src.utils.run_lock", "some.lock", "cmd"],
        cwd=REPO, capture_output=True,
    )
    assert r.returncode == 2


def _claim(lock, pid, extra="", timeout=30):
    return subprocess.run(
        [sys.executable, "-m", "src.utils.run_lock", "--claim", str(lock),
         "--pid", str(pid), "--extra", extra],
        cwd=REPO, capture_output=True, text=True, timeout=timeout,
    )


def test_claim_holds_under_the_pid_it_was_given_not_the_interpreters(
        tmp_path):
    """Catches a claim that is dead the moment it is made.

    `--claim` exists for a shell whose protected span is its own body:
    it claims at the top and releases from an EXIT trap. The claiming
    interpreter exits immediately, so a lock recorded under THAT pid is
    stale a moment later and the next claimer reclaims it, which leaves
    the span looking guarded and guarded by nothing.
    scripts/forge_unattended.sh passes `--pid $$` for exactly this
    reason, and this pins the three properties it depends on: the lock
    records the pid it was given, a second claim is refused while that
    pid lives and names it, and the lock is reclaimed once that pid is
    gone so a killed launch does not wedge the box.

    Corruption this test distinguishes: the `pid` argument dropped from
    `acquire`, or `--pid` dropped from the claim. Under it the second
    claim below succeeds instead of returning 75.
    """
    lock = tmp_path / "launch.lock"
    stand_in = subprocess.Popen(["/bin/sleep", "30"])
    try:
        first = _claim(lock, stand_in.pid, extra="the shell, pid %d"
                       % stand_in.pid)
        assert first.returncode == 0, first.stderr
        recorded = lock.read_text().splitlines()
        assert recorded[0].split()[0] == str(stand_in.pid), (
            "the lock must record the pid it was given, not the "
            "interpreter's: %r" % recorded
        )
        assert recorded[1] == pid_start_time(stand_in.pid)

        second = _claim(lock, os.getpid())
        assert second.returncode == EXIT_HELD, (
            "a claim while the recorded pid lives must be refused, got "
            "rc %d: %s" % (second.returncode, second.stderr)
        )
        assert str(stand_in.pid) in second.stderr
        assert lock.read_text().splitlines()[0].split()[0] == str(
            stand_in.pid), "a refused claim must not rewrite the lock"
    finally:
        stand_in.kill()
        stand_in.wait()

    # The holder is gone: the lock is stale, and reclaiming it is what
    # keeps a launch killed mid-span from blocking every later one.
    third = _claim(lock, os.getpid())
    assert third.returncode == 0, third.stderr
    assert lock.read_text().splitlines()[0].split()[0] == str(os.getpid())

    released = subprocess.run(
        [sys.executable, "-m", "src.utils.run_lock", "--release", str(lock)],
        cwd=REPO, capture_output=True, text=True, timeout=30,
    )
    assert released.returncode == 0, released.stderr
    assert not lock.exists()


# ---------------------------------------------------------------------------
# Named-resource locks (acquire_resource/release_resource): a path lock
# stops two instances of the SAME script colliding on the SAME --out; it
# says nothing about a DIFFERENT script stepping the same physical
# resource (the emulator pool) from an unrelated --out. `_RESOURCE_LOCK_DIR`
# is monkeypatched to tmp_path in every test below so these never touch
# the real repo's runs/.locks/ directory.
# ---------------------------------------------------------------------------

def test_acquire_resource_fresh_then_release(tmp_path, monkeypatch):
    monkeypatch.setattr(run_lock, "_RESOURCE_LOCK_DIR", tmp_path / "locks")
    assert acquire_resource("emulator-pool", extra="pytest") is None
    lock = tmp_path / "locks" / "emulator-pool.lock"
    assert lock.exists()
    holder = read_lock(lock)
    assert holder.pid == os.getpid()
    assert "pytest" in holder.raw
    release_resource("emulator-pool")
    assert not lock.exists()


def test_second_acquire_resource_refuses_while_holder_lives(tmp_path,
                                                             monkeypatch):
    monkeypatch.setattr(run_lock, "_RESOURCE_LOCK_DIR", tmp_path / "locks")
    assert acquire_resource("emulator-pool") is None
    # Same process is trivially alive: a second acquire on the SAME
    # resource name — regardless of caller, --out, or script — must
    # refuse and name the live holder.
    holder = acquire_resource("emulator-pool")
    assert holder is not None and holder.pid == os.getpid()
    release_resource("emulator-pool")
    assert acquire_resource("emulator-pool") is None, (
        "acquire must succeed again once the first holder released"
    )
    release_resource("emulator-pool")


def test_resource_lock_is_keyed_by_name_not_a_shared_singleton(tmp_path,
                                                                monkeypatch):
    """Two DIFFERENT resource names must not contend with each other —
    only same-name callers do."""
    monkeypatch.setattr(run_lock, "_RESOURCE_LOCK_DIR", tmp_path / "locks")
    assert acquire_resource("emulator-pool") is None
    assert acquire_resource("some-other-resource") is None
    release_resource("emulator-pool")
    release_resource("some-other-resource")
