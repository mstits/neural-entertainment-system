"""Every door into a heavy job refuses while the box is held.

BOX-5: the box lock's refusal lived only in the Makefile's `box-free`
prerequisite, and only ten targets named it. `make show`, `make train`,
`make bench-hot`, `make selftest`, `make verify-full-run` and the rest
launched their script with the box held by a registered run. Make was
also never the only door: `scripts/show_launcher.py` launches the show
with `subprocess.Popen`, and every one of these scripts runs as a bare
`python scripts/<name>.py`.

So there are two claims here and a test for each:

  1. every make target that starts heavy work reaches `box-free`,
  2. every heavy entry point calls `box_lock.guard` itself,

plus an execution proof that the guard really exits 3 and names the
holder, a proof that the process holding the box is not refused by
its own lock, and a proof that a subprocess the holder starts is not
refused either while a stranger still is. The suite runs under
`box_lock.py hold` and starts eval_game and train_game as
subprocesses, and on 2026-09-09 a guard that refused them cost a
landing; `started_by` in src/utils/box_lock.py is the exemption, and
tests/test_box_lock.py pins both of its readings.

Nothing here touches the real lock: every test passes an explicit path
under `tmp_path` or sets `NES_BOX_LOCK` in a subprocess environment.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

from src.utils import box_lock  # noqa: E402  (after REPO_ROOT is known)


# Every make target that starts heavy work: an emulator, a training or
# eval run, a GUI, a cargo build, a benchmark, or a cargo clean that
# would pull the build tree out from under a running one. Each is named
# with the work it starts, so adding a target here is a claim someone
# can check against its recipe.
HEAVY_MAKE_TARGETS = {
    "setup-check": "loads torch + MPS and probes nes_core",
    "setup-game": "boots the emulator to capture a start state",
    "train": "a training run",
    "eval": "eval episodes on the emulator",
    "demo": "plays a checkpoint and records a gif",
    "gui": "the desktop GUI, with emulators in it",
    "show": "the live-solve window, under caffeinate -dis",
    "launcher": "the control panel, which Popens the show",
    "control-panel": "alias for launcher",
    "test": "the full pytest suite",
    "test-fast": "the pytest suite minus slow tests",
    "selftest-learning": "a real training loop for ~25s",
    "selftest": "constructs the Qt windows",
    "parity": "nes_core vs nes-py diff harness",
    "pool-test": "cargo test with the python feature",
    "rom-scan": "probes every ROM in a directory, 8 workers",
    "rom-scan-static-selftest": "pytest over the static-screen detector",
    "build": "maturin release build",
    "build-pgo": "instrumented build plus rebuild",
    "build-pgo-apply": "reapplies the PGO profile",
    "rust-check": "cargo check",
    "purity-check": "cargo test --lib win_witness_guard",
    "probe-purity": "drives the emulator over unwitnessed ROMs",
    "ppu_layout_check": "cargo build of an example",
    "ppu-batch-profile": "cargo build plus a profiling run",
    "bench": "preprocess and policy micro-benches",
    "bench-hot": "trainer hot path, 16 workers",
    "bench-scaling": "worker sweep to 32",
    "bench-phases": "CPU+APU vs PPU split inside pool_step",
    "bench-all": "every bench in turn",
    "clean-rust": "cargo clean under a possibly running build",
    "verify-full-run": "2 to 4 minute cold-boot replay",
}

# Targets that deliberately stay ungated: they read files and print.
# Listed so the split is a decision on the record rather than an
# omission, and so a target that grows an emulator has to move.
LIGHT_MAKE_TARGETS = {
    "help", "scoreboard", "clean", "engine", "engine-check",
    "provenance-check", "mistakes-check", "clear-lint", "mechanism-check",
    "unsafe-inventory-check", "adoption-check", "extension-fresh-check",
    "self-matching-wait-check", "lineage-check",
    "worktree-census", "git-safe-selftest", "census-selftest", "box-free",
    "diagnose",
}

# The heavy entry points themselves, keyed by the name each passes to
# `box_lock.guard`. These are the scripts a make target runs, and the
# same scripts a person or another script can run directly.
HEAVY_ENTRY_POINTS = {
    "scripts/live_solve_show.py": "live_solve_show",
    "scripts/show_launcher.py": "show_launcher",
    "scripts/train_game.py": "train_game",
    "scripts/eval_game.py": "eval_game",
    "scripts/demo_game.py": "demo_game",
    "scripts/bench.py": "bench",
    "scripts/bench_hot_path.py": "bench_hot_path",
    "scripts/bench_worker_scaling.py": "bench_worker_scaling",
    "scripts/bench_emulator_phases.py": "bench_emulator_phases",
    "scripts/verify_full_run.py": "verify_full_run",
    "scripts/rom_library_scan.py": "rom_library_scan",
    "scripts/probe_unwitnessed_bytes.py": "probe_unwitnessed_bytes",
    "src/gui/main.py": "gui",
    "tests/gui_selftest.py": "gui_selftest",
}

REQUIRE_FREE = "box_lock.py require-free"

# The cheapest heavy entry point to start: stdlib, then nes_core. Used
# for the execution proof so the test costs one interpreter start rather
# than a torch import.
EXEC_PROBE = "scripts/bench_worker_scaling.py"

# The entry point the suite starts most, and the one the 2026-09-09
# failures named. Its argparse answers --help after the guard and
# before any work, so a start is exit 0 with a usage line.
KIN_PROBE = "scripts/eval_game.py"


def _live_child():
    """A process that stays alive for the length of a test."""
    return subprocess.Popen(["/bin/sleep", "30"])


def _make_dry_run(target: str) -> str:
    """What `make -n <target>` would run, as text."""
    out = subprocess.run(
        ["make", "-n", target],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120,
    )
    return out.stdout + out.stderr


@pytest.mark.parametrize("target", sorted(HEAVY_MAKE_TARGETS))
def test_every_heavy_make_target_requires_a_free_box(target):
    """Catches: a heavy target with no `box-free` prerequisite, which is
    what `make show` and `make bench-hot` were before BOX-5. `make -n`
    expands the prerequisite chain, so this reads the same closure make
    itself would run."""
    printed = _make_dry_run(target)
    assert REQUIRE_FREE in printed, (
        "make " + target + " (" + HEAVY_MAKE_TARGETS[target] + ") does not "
        "reach box-free; it would start with a registered run holding the "
        "box. Recipe as make -n prints it:\n" + printed
    )


def test_the_heavy_and_light_target_lists_cover_the_makefile():
    """Catches: a target added to the Makefile and to neither list, so
    the gate question was never asked about it."""
    text = (REPO_ROOT / "Makefile").read_text()
    declared = set()
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_][A-Za-z0-9_. -]*):(?![=])", line)
        if not m:
            continue
        for name in m.group(1).split():
            declared.add(name)
    unclassified = declared - set(HEAVY_MAKE_TARGETS) - LIGHT_MAKE_TARGETS
    assert not unclassified, (
        "Makefile targets in neither HEAVY_MAKE_TARGETS nor "
        "LIGHT_MAKE_TARGETS: " + ", ".join(sorted(unclassified))
    )


@pytest.mark.parametrize("rel", sorted(HEAVY_ENTRY_POINTS))
def test_every_heavy_entry_point_guards_the_box_itself(rel):
    """Catches: the refusal left in the Makefile only, so
    `python scripts/live_solve_show.py` and show_launcher's own
    subprocess.Popen (scripts/show_launcher.py, `subprocess.Popen(argv`)
    start heavy work with the box held."""
    name = HEAVY_ENTRY_POINTS[rel]
    source = (REPO_ROOT / rel).read_text()
    call = 'box_lock.guard("' + name + '")'
    assert call in source, rel + " never calls " + call


@pytest.mark.parametrize("rel", sorted(HEAVY_ENTRY_POINTS))
def test_the_guard_is_the_first_thing_each_entry_point_does(rel):
    """Catches: the guard placed after the work it is supposed to
    precede, which passes the grep above while the emulator is already
    running."""
    source = (REPO_ROOT / rel).read_text()
    name = HEAVY_ENTRY_POINTS[rel]
    body = source.split('box_lock.guard("' + name + '")')[0]
    entry = re.search(r"^def (main\(\) -> int|run\(\) -> None):$", body, re.M)
    assert entry is not None, rel + ": no entry function before the guard"
    after_def = body[entry.end():]
    for line in after_def.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # A docstring, a sys.path line and an import are setup, not work.
        if stripped.startswith(('"""', "'", "import ", "from ", "sys.path")):
            continue
        pytest.fail(
            rel + ": " + repr(stripped) + " runs before box_lock.guard"
        )


def test_a_heavy_entry_point_exits_three_and_names_the_holder(tmp_path):
    """Catches: the guard wired in but not refusing, the execution
    proof behind the two source greps above. The lock is a tmp file
    named by NES_BOX_LOCK, so the real box lock is never touched."""
    lock = tmp_path / "box.lock"
    child = _live_child()
    try:
        refused = box_lock.hold(
            "R9-1", "registered-run", "registered run 9 cell 1",
            minutes=75, path=lock, pid=child.pid,
        )
        assert refused is None, "could not stage the held lock"

        env = dict(os.environ)
        env["NES_BOX_LOCK"] = str(lock)
        out = subprocess.run(
            [sys.executable, EXEC_PROBE],
            cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
            timeout=180,
        )
    finally:
        child.terminate()
        child.wait(timeout=10)

    assert out.returncode == box_lock.EXIT_HELD, (
        EXEC_PROBE + " returned " + str(out.returncode) + ", not "
        + str(box_lock.EXIT_HELD) + "\nstdout:\n" + out.stdout
        + "\nstderr:\n" + out.stderr
    )
    assert "R9-1" in out.stderr
    assert "registered run 9 cell 1" in out.stderr
    assert "bench_worker_scaling does not start" in out.stderr


def test_the_guard_lets_the_box_holder_run_under_its_own_lock(tmp_path):
    """Catches: `guard` refusing on any live lock rather than on a lock
    somebody else holds, which would stop a run from doing its own work
    the moment it took the box."""
    lock = tmp_path / "box.lock"
    assert box_lock.hold(
        "R9-2", "forge-run", "grant 2, 4 blocks", minutes=75, path=lock,
    ) is None
    try:
        assert box_lock.guard("the holder itself", path=lock) is None
    finally:
        box_lock.release(path=lock)


def test_the_guard_is_silent_when_the_box_is_free(tmp_path):
    """Catches: a guard that refuses on a missing or stale lock, which
    would block every heavy job on a quiet machine."""
    assert box_lock.guard("anything", path=tmp_path / "absent.lock") is None


def test_the_guard_refuses_an_unrelated_live_holder(tmp_path, capsys):
    """Catches: `started_by` treating an unrelated process as kin (a
    walk that returns True on pid 1, say), which would let a bench start
    in the middle of a registered run."""
    lock = tmp_path / "box.lock"
    child = _live_child()
    try:
        assert box_lock.hold(
            "R9-3", "registered-run", "registered run 9 cell 3",
            path=lock, pid=child.pid,
        ) is None
        with pytest.raises(SystemExit) as excinfo:
            box_lock.guard("bench_hot_path", path=lock)
    finally:
        child.terminate()
        child.wait(timeout=10)

    assert excinfo.value.code == box_lock.EXIT_HELD
    assert "R9-3" in capsys.readouterr().err


def test_a_subprocess_spawned_by_the_holder_starts_while_a_stranger_does_not(
        tmp_path):
    """Catches: `guard` refusing the holder's own children, which is
    what the 2026-09-09 landing did: the suite ran under
    `box_lock.py hold`, every test that started eval_game as a
    subprocess got exit 3, and the landing was reverted. The holder
    here is the CLI's hold execing a python that starts eval_game, the
    way the suite starts it; the stranger is the same eval_game started
    from this test while a sleep holds the box. Both pass --help, so a
    start is exit 0 with a usage line and a refusal is exit 3 naming
    the holder."""
    lock = tmp_path / "box.lock"
    env = dict(os.environ)
    env["NES_BOX_LOCK"] = str(lock)
    env.pop(box_lock.HOLDER_PID_ENV, None)
    probe = [sys.executable, str(REPO_ROOT / KIN_PROBE), "--help"]

    child = _live_child()
    try:
        assert box_lock.hold(
            "R9-4", "registered-run", "registered run 9 cell 4",
            path=lock, pid=child.pid,
        ) is None
        stranger = subprocess.run(probe, cwd=str(REPO_ROOT), env=env,
                                  capture_output=True, text=True,
                                  timeout=180)
    finally:
        child.terminate()
        child.wait(timeout=10)
    assert stranger.returncode == box_lock.EXIT_HELD, (
        stranger.stdout + stranger.stderr)
    assert "R9-4" in stranger.stderr
    assert "eval_game does not start" in stranger.stderr

    box_lock.release(path=lock, force=True)
    starter = (
        "import json, subprocess, sys;"
        "r = subprocess.run(%r, capture_output=True, text=True);"
        "print(json.dumps({'rc': r.returncode, 'out': r.stdout[:200],"
        " 'err': r.stderr[:500]}))" % probe
    )
    held = subprocess.run(
        [sys.executable, str(REPO_ROOT / "src" / "utils" / "box_lock.py"),
         "hold", "--owner", "suite", "--kind", "other", "--reason",
         "the suite starting its scripts", "--path", str(lock),
         "--", sys.executable, "-c", starter],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
        timeout=180,
    )
    assert held.returncode == 0, held.stdout + held.stderr
    got = json.loads(held.stdout.strip().splitlines()[-1])
    assert got["rc"] == 0, got
    assert got["out"].startswith("usage:"), got
