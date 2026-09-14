"""scripts/drill_box_lock_suite.sh: its shape and its --dry-run plan.

The drill replays the 2026-09-09 refusal (MISTAKES.md, 2026-09-09
[false-alarm], the entry-point guards refusing the suite's own children)
in a scratch clone against a held lock. Nothing here runs the drill: it
clones the repo and starts eval_game, which is the landing's job on the
box. What is pinned here is what can be pinned without that: the script
parses, it never waits on the process table, it points NES_BOX_LOCK at a
lock under its own scratch and never at the real one, its expected exit
code for the stranger is the module's EXIT_HELD rather than a copy, and
--dry-run prints the plan and creates nothing.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DRILL = ROOT / "scripts" / "drill_box_lock_suite.sh"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import box_lock  # noqa: E402


def _dry_run(tmp_path: Path, *extra: str, env_extra=None):
    """Run the drill with --dry-run and a scratch under tmp_path, the
    probes' interpreter being this one (a worktree has no .venv)."""
    env = dict(os.environ)
    env.pop(box_lock.HOLDER_PID_ENV, None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        ["bash", str(DRILL), "--dry-run", "--scratch", str(tmp_path / "scratch"),
         "--python", sys.executable, *extra],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
    )


def test_the_drill_parses_as_bash():
    out = subprocess.run(["bash", "-n", str(DRILL)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_the_drill_never_waits_on_the_process_table():
    """The 2026-09-09 [false-alarm] entry on the self-matching pgrep: no
    agent waits on the process table. The drill's one wait is for the
    lock file to appear, bounded by LOCK_WAIT_S."""
    text = DRILL.read_text()
    assert "pgrep" not in text
    assert re.search(r'^until \[ -s "\$\{LOCK\}" \]; do$', text, re.M), (
        "the wait for the lock is on the lock file, not on a process")
    assert re.search(r'^LOCK_WAIT_S=\d+$', text, re.M)


def test_the_drill_points_every_probe_at_a_scratch_lock():
    """Catches: a probe started against the real lock, which would make
    the drill hold or read the box it exists to leave alone."""
    text = DRILL.read_text()
    starts = [l for l in text.splitlines() if 'NES_BOX_LOCK="${LOCK}"' in l]
    assert len(starts) >= 4, starts
    assert 'LOCK="${SCRATCH}/box.lock"' in text
    assert ".local/state/nes" not in text
    # The stranger must not inherit a real hold's marker.
    assert text.count("env -u NES_BOX_HOLDER_PID") >= 3


def test_the_drill_reads_the_held_exit_code_from_the_module():
    """Catches: `3` written into the drill beside EXIT_HELD, the
    hand-copied numeral the stale-artifact rule names."""
    text = DRILL.read_text()
    assert "print(box_lock.EXIT_HELD)" in text
    body = text.split("set -euo pipefail", 1)[1]
    assert not re.search(r'= "?3"?\s*\]', body), "a literal 3 stands in for EXIT_HELD"


def test_dry_run_prints_the_plan_and_creates_nothing(tmp_path):
    """The plan names the scratch lock, both starts, and the exit code
    each must produce; the scratch and its lock do not exist afterwards,
    and a real NES_BOX_LOCK in the environment is neither named nor
    touched."""
    real = tmp_path / "real.lock"
    out = _dry_run(tmp_path, env_extra={"NES_BOX_LOCK": str(real)})
    assert out.returncode == 0, out.stdout + out.stderr
    plan = out.stdout
    scratch = tmp_path / "scratch"
    assert str(scratch / "box.lock") in plan
    assert str(scratch / "clone") in plan
    assert "real.lock" not in plan
    assert not real.exists()
    assert not scratch.exists()
    assert "2026-09-09" in plan
    assert "box_lock.py hold --owner mech-fix-landing" in plan
    assert "scripts/eval_game.py --help" in plan
    assert "must exit %d (box_lock.EXIT_HELD)" % box_lock.EXIT_HELD in plan
    assert "eval_game does not start while the box is held" in plan
    assert "must exit 0 with a usage line" in plan
    assert "[dry-run] nothing was run, no clone was made, no lock was written." in plan
    assert plan.strip().endswith("no lock was written.")


def test_dry_run_names_the_head_it_would_clone(tmp_path):
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()
    out = _dry_run(tmp_path)
    assert out.returncode == 0, out.stderr
    assert re.search(r"^  source:   .* at %s$" % head, out.stdout, re.M), out.stdout


def test_an_unknown_flag_is_a_usage_error(tmp_path):
    out = _dry_run(tmp_path, "--suite")
    assert out.returncode == 2
    assert "unknown argument: --suite" in out.stderr
    assert not (tmp_path / "scratch").exists()


def test_a_missing_interpreter_is_a_preflight_error_not_a_run(tmp_path):
    env = dict(os.environ)
    out = subprocess.run(
        ["bash", str(DRILL), "--dry-run", "--scratch", str(tmp_path / "scratch"),
         "--python", str(tmp_path / "no-such-python")],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
    )
    assert out.returncode == 2
    assert "no interpreter at" in out.stderr
    assert not (tmp_path / "scratch").exists()
