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


def test_refuse_if_held_passes_the_holder_and_refuses_a_stranger(tmp_path):
    """Catches: the own-pid clause dropped from `refuse_if_held`, so the
    process that holds the box refuses itself and a job can never run
    under its own lock."""
    lock = tmp_path / "box.lock"
    assert box_lock.hold("pytest", "other", "this very session",
                         path=lock) is None

    assert box_lock.refuse_if_held("pytest", path=lock) is None

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    code = (
        "from src.utils import box_lock;"
        "h = box_lock.refuse_if_held('stranger', path=%r);"
        "print('REFUSED', h.owner if h else 'NONE')" % str(lock)
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, env=env, cwd=str(REPO_ROOT))

    assert out.returncode == 0, out.stderr
    assert "REFUSED pytest" in out.stdout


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
    if not (REPO_ROOT / ".venv" / "bin" / "python").exists():
        pytest.skip(".venv/bin/python is absent; the box-free recipe needs it")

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
