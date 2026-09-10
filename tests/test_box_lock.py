"""Tests for the box lock (`src/utils/box_lock.py`).

Every test names, in its docstring, the corruption of the module it
catches: change the module that way and this test fails. None of these
touches the real lock path; each passes an explicit `path` or sets
`NES_BOX_LOCK` in a subprocess environment.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BOX_LOCK_PY = REPO_ROOT / "src" / "utils" / "box_lock.py"

from src.utils import box_lock  # noqa: E402  (after REPO_ROOT is known)


def _live_child():
    """A process that stays alive for the length of a test."""
    return subprocess.Popen(["/bin/sleep", "30"])


def _stub_holder(pid=4242, owner="R7-1"):
    return box_lock.Holder(
        pid=pid, pid_start="Tue Sep  9 09:00:00 2026", owner=owner,
        kind="registered-run", reason="registered run 7 cell 1",
        since="2026-09-09T09:00:00+00:00", until=None, cmd="",
        path=Path("/nowhere/box.lock"),
    )


def test_hold_refuses_a_second_holder_and_names_owner_and_reason(tmp_path):
    """Catches: the create opened with O_CREAT|O_TRUNC instead of
    O_CREAT|O_EXCL, so the second holder silently overwrites the first
    and `hold` returns None instead of the refusing holder."""
    lock = tmp_path / "box.lock"
    child = _live_child()
    try:
        first = box_lock.hold(
            "R7-3", "registered-run", "registered run 7 cell 3",
            minutes=75, path=lock, pid=child.pid,
        )
        assert first is None

        refused = box_lock.hold("wave", "wave", "afternoon wave", path=lock)

        assert refused is not None
        assert refused.owner == "R7-3"
        assert refused.reason == "registered run 7 cell 3"
        assert refused.pid == child.pid
        assert box_lock.read(lock).pid == child.pid
        assert "R7-3" in box_lock.describe(refused)
    finally:
        child.kill()
        child.wait()


def test_a_dead_pid_is_stale_and_reclaimed(tmp_path):
    """Catches: every parseable lock treated as live (the
    `lock_pid_is_live` call dropped from `hold`/`holder`), so a lock left
    behind by a process that already exited blocks the box forever."""
    lock = tmp_path / "box.lock"
    dead = subprocess.Popen(["/bin/sleep", "0"])
    dead.wait()

    assert box_lock.hold("ghost", "other", "already exited", path=lock,
                         pid=dead.pid) is None
    assert box_lock.read(lock).pid == dead.pid

    assert box_lock.hold("wave", "wave", "afternoon wave", path=lock) is None
    assert box_lock.read(lock).pid == os.getpid()
    assert box_lock.holder(lock).owner == "wave"


def test_a_reused_pid_with_a_different_start_is_stale(tmp_path):
    """Catches: liveness compared by pid alone (the `pid_start`
    fingerprint dropped), so a pid the OS reissued to an unrelated
    process reads as the original holder still running."""
    lock = tmp_path / "box.lock"
    lock.write_text(json.dumps({
        "pid": os.getpid(),
        "pid_start": "Thu Jan  1 00:00:00 1970",
        "owner": "R6-1", "kind": "registered-run",
        "reason": "a run that ended in 1970",
        "since": "1970-01-01T00:00:00+00:00", "until": None, "cmd": "",
    }) + "\n")

    assert box_lock.read(lock) is not None
    assert box_lock.holder(lock) is None
    assert not lock.exists()


def test_a_lock_that_will_not_unlink_reads_as_held_by_every_entry_point(
        tmp_path):
    """Catches: `_unlink` swallowing its OSError and returning nothing, so
    `holder` cannot tell a removal that happened from one that could not
    and answers None either way. One file state then gets three answers:
    `status` and `require-free` say free, `release` says done without
    removing anything, and `hold` fails closed on the same path. Consumers
    of the box lock open the gate while producers can never start."""
    if os.geteuid() == 0:
        pytest.skip("root ignores the directory mode this test relies on")

    # A directory at the lock path: unreadable as JSON, and unlink refuses.
    wedged = tmp_path / "box.lock"
    wedged.mkdir()

    stuck = box_lock.holder(wedged)
    assert stuck is not None, "a lock nothing can remove is not a free box"
    assert str(wedged) in stuck.reason
    assert box_lock.refuse_if_held("make", path=wedged) is not None
    assert box_lock.release(path=wedged, force=True) is False
    assert wedged.is_dir(), "release reported a removal it never performed"
    refused = box_lock.hold("wave", "wave", "afternoon wave", path=wedged)
    assert refused is not None
    assert refused.reason == stuck.reason, (
        "hold and status disagree about the same file state"
    )
    cli = subprocess.run([sys.executable, str(BOX_LOCK_PY), "status",
                          "--path", str(wedged)], capture_output=True,
                         text=True)
    assert cli.returncode == box_lock.EXIT_HELD, cli.stdout + cli.stderr

    # A stale lock in a directory this process cannot write.
    readonly = tmp_path / "readonly"
    readonly.mkdir()
    ghost = readonly / "box.lock"
    dead = subprocess.Popen(["/bin/sleep", "0"])
    dead.wait()
    ghost.write_text(json.dumps({
        "pid": dead.pid, "pid_start": "Thu Jan  1 00:00:00 1970",
        "owner": "ghost", "kind": "registered-run",
        "reason": "a run that already exited",
        "since": "1970-01-01T00:00:00+00:00", "until": None, "cmd": "",
    }) + "\n")
    readonly.chmod(0o555)
    try:
        held = box_lock.holder(ghost)
        assert held is not None, "a stale lock nothing can clear is not free"
        assert held.owner == "ghost"
        assert box_lock.refuse_if_held("pytest", path=ghost) is not None
        assert box_lock.release(path=ghost, force=True) is False
        assert ghost.exists(), "release reported a removal it never performed"
        blocked = box_lock.hold("wave", "wave", "afternoon wave", path=ghost)
        assert blocked is not None and blocked.owner == "ghost"
    finally:
        readonly.chmod(0o755)


def _ask_a_child(me, lock, env_extra=None, depth=1):
    """Ask `refuse_if_held` from a python `depth` processes below this one.

    The child prints KIN when it may start and REFUSED <owner> when it
    may not. The NES_BOX_HOLDER_PID marker is scrubbed from its
    environment unless `env_extra` puts one back, so a test that means
    to exercise the parent chain cannot be answered by a marker the
    suite itself is running under, and one that means to exercise the
    marker controls its value.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.pop(box_lock.HOLDER_PID_ENV, None)
    env.update(env_extra or {})
    code = (
        "from src.utils import box_lock;"
        "h = box_lock.refuse_if_held(%r, path=%r);"
        "print('KIN' if h is None else 'REFUSED ' + h.owner)" % (me, str(lock))
    )
    argv = [sys.executable, "-c", code]
    for _ in range(depth - 1):
        # Each wrapper waits for what it starts, so the chain is intact
        # for as long as the innermost python is asking.
        argv = [sys.executable, "-c",
                "import subprocess, sys;"
                " sys.exit(subprocess.call(sys.argv[1:]))",
                *argv]
    return subprocess.run(argv, capture_output=True, text=True, env=env,
                          cwd=str(REPO_ROOT), timeout=60)


def test_refuse_if_held_passes_the_holder_and_refuses_a_stranger(tmp_path):
    """Catches: the own-pid clause dropped from `refuse_if_held`, so the
    process that holds the box refuses itself and a job can never run
    under its own lock; and `started_by` answering yes for a process
    that neither holds the box nor runs under the holder, which would
    let a bench start in the middle of a registered run.

    The stranger is a python this test starts while the box is held
    for a sleep this test also started: its parent chain reaches this
    test and never the sleep, and it carries no marker."""
    lock = tmp_path / "box.lock"
    assert box_lock.hold("pytest", "other", "this very session",
                         path=lock) is None
    assert box_lock.refuse_if_held("pytest", path=lock) is None
    assert box_lock.release(path=lock)

    child = _live_child()
    try:
        assert box_lock.hold("R7-1", "registered-run",
                             "registered run 7 cell 1", path=lock,
                             pid=child.pid) is None
        out = _ask_a_child("stranger", lock)
    finally:
        child.kill()
        child.wait()

    assert out.returncode == 0, out.stderr
    assert "REFUSED R7-1" in out.stdout


def test_a_descendant_of_the_holder_is_kin_by_its_parent_chain(tmp_path):
    """Catches: `started_by` reading only its own pid, or only its
    immediate parent, so a script the suite starts, or a worker that
    script starts, is refused by the suite's own lock. That is the
    2026-09-09 landing: the suite ran under `hold`, and seventeen tests
    failed on `eval_game does not start while the box is held`. The
    marker is scrubbed from both children, so only the chain answers."""
    lock = tmp_path / "box.lock"
    assert box_lock.hold("pytest", "other", "this very session",
                         path=lock) is None
    try:
        child = _ask_a_child("eval_game", lock, depth=1)
        grandchild = _ask_a_child("eval_game", lock, depth=2)
    finally:
        box_lock.release(path=lock)

    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == "KIN", child.stdout
    assert grandchild.returncode == 0, grandchild.stderr
    assert grandchild.stdout.strip() == "KIN", grandchild.stdout


def test_a_process_carrying_the_holders_pid_in_its_environment_is_kin(
        tmp_path):
    """Catches: the NES_BOX_HOLDER_PID marker ignored by `started_by`,
    which leaves a holder's child whose parent chain was cut (a parent
    that exited, a double fork) with no way to prove its line; and the
    marker honoured whatever it says, which would let a marker left by
    an earlier hold pass a stranger. The box is held for a sleep this
    test started, so the chain cannot answer and only the marker can."""
    lock = tmp_path / "box.lock"
    child = _live_child()
    try:
        assert box_lock.hold("R7-2", "registered-run",
                             "registered run 7 cell 2", path=lock,
                             pid=child.pid) is None
        marked = _ask_a_child(
            "eval_game", lock,
            env_extra={box_lock.HOLDER_PID_ENV: str(child.pid)})
        mismarked = _ask_a_child(
            "eval_game", lock,
            env_extra={box_lock.HOLDER_PID_ENV: str(os.getpid())})
    finally:
        child.kill()
        child.wait()

    assert marked.returncode == 0, marked.stderr
    assert marked.stdout.strip() == "KIN", marked.stdout
    assert mismarked.returncode == 0, mismarked.stderr
    assert "REFUSED R7-2" in mismarked.stdout


def test_the_parent_chain_stops_before_launchd(tmp_path):
    """Catches: `ancestors` walking up to pid 1. Every process on the
    machine descends from launchd, so a walk that reached it would make
    everything kin to a lock that names pid 1, and the guard would
    never refuse it. The lock here names pid 1 with launchd's real
    start time, so the lock reads live and only the walk decides."""
    lock = tmp_path / "box.lock"
    assert box_lock.hold("launchd", "other", "pid 1", path=lock,
                         pid=1) is None
    try:
        assert 1 not in box_lock.ancestors(os.getpid())
        refused = box_lock.refuse_if_held("bench_hot_path", path=lock)
    finally:
        box_lock.release(path=lock, force=True)
    assert refused is not None and refused.pid == 1


def test_hold_exports_its_pid_to_the_command_and_everything_under_it(
        tmp_path):
    """Catches: the CLI's `hold` running its command without the
    NES_BOX_HOLDER_PID marker, so a descendant that lost its parent
    chain is refused by the lock it runs under. The command reads the
    marker, its own pid and the pid in the lock: after the exec all
    three are one number, and under --no-exec the marker still names
    the lock's pid, which is then the wrapper's and not the command's."""
    lock = tmp_path / "box.lock"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.pop(box_lock.HOLDER_PID_ENV, None)
    code = (
        "import json, os; from pathlib import Path;"
        "from src.utils import box_lock;"
        "print(json.dumps({'marker': os.environ.get(%r), 'pid': os.getpid(),"
        " 'lock': box_lock.read(Path(%r)).pid}))"
        % (box_lock.HOLDER_PID_ENV, str(lock))
    )
    base = [sys.executable, str(BOX_LOCK_PY), "hold", "--owner", "suite",
            "--kind", "other", "--reason", "test", "--path", str(lock)]

    execd = subprocess.run(base + ["--", sys.executable, "-c", code],
                           capture_output=True, text=True, env=env,
                           cwd=str(REPO_ROOT), timeout=60)
    assert execd.returncode == 0, execd.stderr
    got = json.loads(execd.stdout.strip().splitlines()[-1])
    assert got["marker"] == str(got["pid"]) == str(got["lock"]), got

    wrapped = subprocess.run(base + ["--no-exec", "--", sys.executable, "-c",
                                     code],
                             capture_output=True, text=True, env=env,
                             cwd=str(REPO_ROOT), timeout=60)
    assert wrapped.returncode == 0, wrapped.stderr
    got = json.loads(wrapped.stdout.strip().splitlines()[-1])
    assert got["marker"] == str(got["lock"]), got
    assert got["marker"] != str(got["pid"]), got


def test_hold_then_exec_puts_the_command_pid_in_the_lock(tmp_path):
    """Catches: `subprocess.run` in place of `os.execvp` in the CLI's
    hold. Both leave the wrapper's pid in the lock, so the pid alone
    cannot tell them apart; what distinguishes them is that after an exec
    the pid in the lock IS the command, which `ps -o comm=` reads as
    sleep rather than a python. Without the exec the command is a child,
    `ps` reads python, and the lock outlives nothing."""
    lock = tmp_path / "box.lock"
    proc = subprocess.Popen([
        sys.executable, str(BOX_LOCK_PY), "hold", "--owner", "t",
        "--kind", "other", "--reason", "r", "--path", str(lock),
        "--", "/bin/sleep", "2",
    ])
    try:
        comm = ""
        for _ in range(50):
            if lock.exists() and box_lock.read(lock) is not None:
                comm = subprocess.run(
                    ["ps", "-o", "comm=", "-p", str(proc.pid)],
                    capture_output=True, text=True,
                ).stdout.strip()
                if comm.endswith("sleep"):
                    break
            time.sleep(0.1)

        assert box_lock.read(lock).pid == proc.pid
        assert comm.endswith("sleep"), "ps read %r for the lock pid" % comm
        assert box_lock.holder(lock) is not None
    finally:
        proc.wait(timeout=30)

    assert box_lock.holder(lock) is None
    assert not lock.exists()


def test_the_cli_status_exit_code_is_3_while_held_and_0_when_free(tmp_path):
    """Catches: `status` returning 0 unconditionally, which makes every
    shell caller that branches on the exit code read a held box as
    free."""
    lock = tmp_path / "box.lock"
    child = _live_child()
    try:
        assert box_lock.hold("R7-3", "registered-run", "cell 3", path=lock,
                             pid=child.pid) is None
        held = subprocess.run([sys.executable, str(BOX_LOCK_PY), "status",
                               "--path", str(lock)], capture_output=True,
                              text=True)
        assert held.returncode == 3
        assert "R7-3" in held.stdout
    finally:
        child.kill()
        child.wait()

    box_lock.release(path=lock, force=True)
    free = subprocess.run([sys.executable, str(BOX_LOCK_PY), "status",
                           "--path", str(lock)], capture_output=True,
                          text=True)
    assert free.returncode == 0
    assert "free" in free.stdout


def test_wait_returns_when_the_holder_dies_and_the_holder_at_the_deadline(
        monkeypatch):
    """Catches: the deadline check dropped from `wait_free`, so a caller
    told to wait 25 minutes waits forever on a box nobody releases. The
    fake clock raises once it has been read more than ten times, which is
    what a loop with no deadline does here."""
    class Clock:
        def __init__(self):
            self.t = 1000.0
            self.reads = 0

        def time(self):
            self.reads += 1
            if self.reads > 10:
                raise AssertionError("wait_free never reached its deadline")
            return self.t

        def sleep(self, seconds):
            self.t += seconds

    def sequence(items):
        pending = list(items)

        def fake_holder(path=box_lock.DEFAULT_PATH):
            if not pending:
                raise AssertionError("wait_free probed past its sequence")
            return pending.pop(0)

        return fake_holder

    stub = _stub_holder()

    clock = Clock()
    monkeypatch.setattr(box_lock, "holder", sequence([stub, stub, None]))
    assert box_lock.wait_free(max_s=1500.0, poll_s=30.0,
                              sleep_fn=clock.sleep, clock_fn=clock.time) is None

    clock = Clock()
    monkeypatch.setattr(box_lock, "holder", sequence([stub, stub, stub, stub]))
    late = box_lock.wait_free(max_s=60.0, poll_s=30.0, sleep_fn=clock.sleep,
                              clock_fn=clock.time)
    assert late is stub


def test_pytest_refuses_to_start_while_the_box_is_held(tmp_path):
    """Catches: the `pytest_sessionstart` hook removed from
    tests/conftest.py, so a suite starts in the middle of a registered
    run and exits 0 instead of 3."""
    lock = tmp_path / "box.lock"
    child = _live_child()
    env = dict(os.environ)
    env["NES_BOX_LOCK"] = str(lock)
    argv = [sys.executable, "-m", "pytest", "--co", "-q", "-p",
            "no:cacheprovider", "tests/test_box_lock.py"]
    try:
        assert box_lock.hold("R7-3", "registered-run", "registered run 7 cell 3",
                             path=lock, pid=child.pid) is None
        held = subprocess.run(argv, capture_output=True, text=True, env=env,
                              cwd=str(REPO_ROOT))
        assert held.returncode == 3, held.stdout + held.stderr
        assert "held by" in held.stdout + held.stderr
    finally:
        child.kill()
        child.wait()

    box_lock.release(path=lock, force=True)
    free = subprocess.run(argv, capture_output=True, text=True, env=env,
                          cwd=str(REPO_ROOT))
    assert free.returncode == 0, free.stdout + free.stderr


def test_make_box_free_refuses_while_held(tmp_path):
    """Catches: the `box-free` target absent from the Makefile, so every
    heavy target that lists it as a prerequisite loses its guard. Without
    the target make prints "No rule to make target" and the owner never
    appears in the output."""
    if shutil.which("make") is None:
        pytest.skip("make is not on PATH")

    lock = tmp_path / "box.lock"
    child = _live_child()
    env = dict(os.environ)
    env["NES_BOX_LOCK"] = str(lock)
    try:
        assert box_lock.hold("R7-3", "registered-run", "registered run 7 cell 3",
                             path=lock, pid=child.pid) is None
        held = subprocess.run(["make", "-s", "box-free"], capture_output=True,
                              text=True, env=env, cwd=str(REPO_ROOT))
        assert held.returncode != 0
        assert "R7-3" in held.stdout + held.stderr
    finally:
        child.kill()
        child.wait()

    box_lock.release(path=lock, force=True)
    free = subprocess.run(["make", "-s", "box-free"], capture_output=True,
                          text=True, env=env, cwd=str(REPO_ROOT))
    assert free.returncode == 0, free.stdout + free.stderr


def _park_on_the_stale_read(monkeypatch, owner, seconds=0.5):
    """Park the first reader of `owner`'s lock between the read and what
    it does next, and report when it has parked.

    That gap is the whole defect: a reclaimer reads a body, calls it
    stale, and only then unlinks by path. A second thread standing in for
    a second process runs inside the gap, which is what a second process
    does on a busy box without needing 20 rounds of luck to prove it.
    """
    parked = threading.Event()
    real_read = box_lock.read

    def read_then_park(path=box_lock.DEFAULT_PATH):
        found = real_read(path)
        if found is not None and found.owner == owner and not parked.is_set():
            parked.set()
            time.sleep(seconds)
        return found

    monkeypatch.setattr(box_lock, "read", read_then_park)
    return parked, real_read


def _dead_pid():
    """A pid that has certainly exited, for a lock that is stale on
    arrival."""
    dead = subprocess.Popen(["/bin/sleep", "0"])
    dead.wait()
    return dead.pid


def test_a_stale_reclaim_never_hands_the_box_to_two_holders(tmp_path,
                                                            monkeypatch):
    """Catches: the stale reclaim in `hold` unlinking by path with no
    reclaim guard around the read that called the lock stale. Two holders
    that both read the same stale body then both delete whatever sits at
    that path and both create their own, so the second unlink drops the
    first winner's live lock, `hold` returns None twice, and two heavy
    jobs run on one box against this module's own contract that `hold`
    returns the holder which refused us."""
    lock = tmp_path / "box.lock"
    assert box_lock.hold("ghost", "other", "already exited", path=lock,
                         pid=_dead_pid()) is None

    parked, real_read = _park_on_the_stale_read(monkeypatch, "ghost")
    second = []

    def second_holder():
        parked.wait(10)
        second.append(box_lock.hold("second", "wave", "second holder",
                                    path=lock))

    thread = threading.Thread(target=second_holder)
    thread.start()
    try:
        outcomes = {"first": box_lock.hold("first", "wave", "first holder",
                                           path=lock)}
    finally:
        thread.join(30)
    assert not thread.is_alive()
    assert second, "the second holder never returned"
    outcomes["second"] = second[0]

    won = sorted(name for name, got in outcomes.items() if got is None)
    assert won == ["first"] or won == ["second"], (
        "both holders took the box: %r"
        % {name: (None if got is None else got.owner)
           for name, got in outcomes.items()})
    refused = [got for got in outcomes.values() if got is not None][0]
    assert refused.owner == won[0]
    on_disk = real_read(lock)
    assert on_disk is not None, "the winner's lock was deleted"
    assert on_disk.owner == won[0]


def test_a_read_only_holder_check_never_deletes_a_fresh_lock(tmp_path,
                                                             monkeypatch):
    """Catches: `holder` unlinking a stale lock by path with no reclaim
    guard around the read that called it stale. `refuse_if_held`, the
    pytest session hook in tests/conftest.py and the Makefile's box-free
    prerequisite all reach the box through this one read-only call, so
    the unguarded unlink deletes the lock a registered run took a moment
    earlier and then answers "box free" to every one of them."""
    lock = tmp_path / "box.lock"
    assert box_lock.hold("ghost", "other", "already exited", path=lock,
                         pid=_dead_pid()) is None

    parked, real_read = _park_on_the_stale_read(monkeypatch, "ghost")
    child = _live_child()
    took = []

    def registered_run():
        parked.wait(10)
        took.append(box_lock.hold("R7-3", "registered-run",
                                  "registered run 7 cell 3", path=lock,
                                  pid=child.pid))

    thread = threading.Thread(target=registered_run)
    thread.start()
    try:
        seen = box_lock.holder(lock)
        thread.join(30)
        assert not thread.is_alive()
        assert took == [None], "the registered run did not get a free box"
        survivor = real_read(lock)
        assert survivor is not None, \
            "the read-only check deleted the registered run's lock"
        assert survivor.owner == "R7-3"
        assert seen is not None, "the box read as free during a registered run"
        assert seen.owner == "R7-3"
    finally:
        child.kill()
        child.wait()


def test_the_lock_is_never_observable_empty_while_hold_publishes_it(
        tmp_path, monkeypatch):
    """Catches: `hold` creating the lock with O_CREAT|O_EXCL and writing
    the JSON body afterwards, which leaves the lock path present and
    zero bytes for the length of that gap. A reader that lands in the
    gap parses nothing, `read` calls an unparseable lock stale by
    definition, `holder` unlinks it and reports a free box, and `hold`
    returns None to a caller that now believes it owns a lock file that
    is gone. The probe below is that reader, run at the instant the
    lock path first comes into existence rather than sampled against a
    window that is tens of microseconds wide."""
    lock = tmp_path / "box.lock"
    child = _live_child()
    raw_at_create = []
    seen_at_create = []
    reentrant = []

    real_open = os.open
    real_link = os.link

    def probe():
        """A `status` reader, at the moment the lock path appears."""
        if reentrant or not lock.exists():
            return
        reentrant.append(1)
        try:
            raw_at_create.append(lock.read_bytes())
            seen_at_create.append(box_lock.holder(lock))
        finally:
            reentrant.pop()

    def open_probe(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        probe()
        return fd

    def link_probe(*args, **kwargs):
        result = real_link(*args, **kwargs)
        probe()
        return result

    try:
        monkeypatch.setattr(os, "open", open_probe)
        monkeypatch.setattr(os, "link", link_probe)
        taken = box_lock.hold(
            "R9-3", "registered-run", "registered run 9 cell 3",
            minutes=75, path=lock, pid=child.pid,
        )
        monkeypatch.undo()

        assert taken is None
        assert raw_at_create, "the probe never ran: no call created the lock path"
        assert raw_at_create[0] != b"", (
            "a reader saw the lock path at zero bytes; the body lands later"
        )
        assert json.loads(raw_at_create[0])["owner"] == "R9-3"
        assert seen_at_create[0] is not None, (
            "a status reader parsed nothing, called the lock stale and "
            "unlinked it while hold was still claiming success"
        )
        assert seen_at_create[0].owner == "R9-3"

        assert lock.exists(), "hold reported success with no lock file on disk"
        assert box_lock.read(lock).pid == child.pid

        refused = box_lock.hold("wave", "wave", "afternoon wave", path=lock)
        assert refused is not None, "a second holder took a box already held"
        assert refused.owner == "R9-3"
    finally:
        monkeypatch.undo()
        child.kill()
        child.wait()

    assert not list(tmp_path.glob(".box.lock.*.tmp")), (
        "a temp file was left beside the lock"
    )




def test_make_box_free_runs_without_a_venv(tmp_path):
    """Catches: the `box-free` recipe naming `.venv/bin/python` outright,
    so the guard cannot run in a checkout that has no venv. Put the bare
    path back and make stops with ".venv/bin/python: No such file or
    directory" before the lock file is ever opened, in the fresh clone
    this lock exists to guard.

    The tree this builds has no .venv on purpose, so the test proves the
    fallback whether or not the checkout running it has one.
    """
    if shutil.which("make") is None:
        pytest.skip("make is not on PATH")

    tree = tmp_path / "clone"
    (tree / "src" / "utils").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "Makefile", tree / "Makefile")
    shutil.copy(REPO_ROOT / "src" / "__init__.py", tree / "src" / "__init__.py")
    for name in ("__init__.py", "box_lock.py", "run_lock.py"):
        shutil.copy(REPO_ROOT / "src" / "utils" / name,
                    tree / "src" / "utils" / name)
    assert not (tree / ".venv").exists()

    lock = tmp_path / "box.lock"
    env = dict(os.environ)
    env["NES_BOX_LOCK"] = str(lock)

    free = subprocess.run(["make", "-s", "box-free"], capture_output=True,
                          text=True, env=env, cwd=str(tree))
    assert free.returncode == 0, free.stdout + free.stderr

    child = _live_child()
    try:
        assert box_lock.hold("R7-3", "registered-run", "registered run 7 cell 3",
                             path=lock, pid=child.pid) is None
        held = subprocess.run(["make", "-s", "box-free"], capture_output=True,
                              text=True, env=env, cwd=str(tree))
        assert held.returncode != 0
        assert "R7-3" in held.stdout + held.stderr
    finally:
        child.kill()
        child.wait()
