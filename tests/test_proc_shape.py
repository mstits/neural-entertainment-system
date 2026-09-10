"""src/utils/proc_shape.py: a process is what its launch shape says it is.

Every test names, in its docstring, the corruption of proc_shape.py that
it catches, and asserts something that corruption changes. The two
incidents behind the file are a quiet box refused because a shell quoted
`go_explore_solve` (MISTAKES.md 2026-09-08, twelve phantom rows from one
zsh) and sibling pytest runs killed because their argv named
`tests/test_live_solve_show.py` (MISTAKES.md 2026-09-03).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils import proc_shape  # noqa: E402


# The 2026-09-08 record, rows 1 to 5 of
# /Volumes/backup 2026/agent-scratch/forge-grant2-night-2026-09-08/run/
# preflight_processes.txt (sha256 5804a912ad204c101cdeaac0d38c629eb196d
# 9a3de230dbc2ecf748446f2fe45), reshaped into what `ps -axo pid=,command=`
# prints: one process, six lines, only the first carrying a pid.
ZSH_CMD = (
    "/bin/zsh -c source /Users/x/.cache/snapshots/snapshot-zsh.sh "
    "2>/dev/null || true && export DEEP_SESSION_ID=2bce9d97 "
    "&& eval 'sleep 590; ps -axo pid=,command= | grep go_explore_solve' "
    "&& cargo pytest train_game"
)
PS_MULTILINE = (
    "  38013 /bin/zsh -c source /Users/x/.cache/snapshots/snap.sh "
    "2>/dev/null || true && export DEEP_SESSION_ID=2bce9d97\n"
    "export SESSION_TRANSCRIPT_PATH=/Users/x/.cache/sessions/p.jsonl\n"
    ": && setopt NO_EXTENDED_GLOB 2>/dev/null || true && eval 'sleep 590; "
    "ps -axo pid=,command= | grep go_explore_solve'\n"
    "import json,sys\n"
    "try:\n"
    "    for l in open(sys.argv[1]):\n"
    "        pass\n"
    "  40001 /bin/zsh -l\n"
)


def test_a_python_running_the_solver_script_is_a_solver():
    """Catches: classify matching on argv[0] only.

    With only the interpreter examined, both commands below are a bare
    `python` and read None, so the assertions on "solver" fail.
    """
    assert proc_shape.classify(
        ".venv/bin/python scripts/go_explore_solve.py --out x") == "solver"
    assert proc_shape.classify(
        "/usr/bin/python3.11 /abs/scripts/go_explore_solve.py") == "solver"
    assert proc_shape.classify("/usr/bin/python3.11") is None


def test_a_shell_quoting_the_solver_word_is_not_a_solver():
    """Catches: any(word in cmd for word in patterns) substring matching.

    Under substring matching the zsh row reads "solver" (it carries
    go_explore_solve, train_game, pytest and cargo inside a quoted eval)
    and busy() is not empty, so both assertions fail. This is the exact
    text class that refused a quiet box on 2026-09-08.
    """
    assert "go_explore_solve" in ZSH_CMD          # the word really is there
    assert proc_shape.classify(ZSH_CMD) is None
    assert proc_shape.classify("pgrep -f go_explore_solve") is None
    assert proc_shape.classify("grep -c go_explore_solve x.log") is None
    assert proc_shape.classify(
        "caffeinate -i /bin/zsh -c 'python scripts/train_game.py'") is None
    rows = [(38013, ZSH_CMD), (38014, "pgrep -f go_explore_solve")]
    assert proc_shape.busy(rows) == []


def test_the_real_shell_is_not_fooled():
    """Catches: substring matching, against a real process table.

    A live /bin/sh whose argv quotes go_explore_solve, train_game, pytest
    and cargo appears in ps and must not appear in busy(); under
    substring matching its pid does, so the assertion fails. The test's
    own process is a `suite` row (pytest is running it) and is removed by
    exclude_pids, not by any property of the classifier.
    """
    sh = subprocess.Popen(
        ["/bin/sh", "-c", ": go_explore_solve train_game pytest cargo; "
                          "sleep 3"])
    py = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(3)"])
    try:
        rows = None
        deadline = time.time() + 3.0
        while time.time() < deadline:
            rows = proc_shape.ps_rows()
            assert rows is not None
            seen = {pid for pid, _ in rows}
            if sh.pid in seen and py.pid in seen:
                break
            time.sleep(0.05)
        assert rows is not None
        table = dict(rows)
        # Non-vacuity: ps saw both children, and the shell's own command
        # text carries all four words.
        assert sh.pid in table and py.pid in table
        for word in ("go_explore_solve", "train_game", "pytest", "cargo"):
            assert word in table[sh.pid], table[sh.pid]

        hits = {pid for pid, _, _ in
                proc_shape.busy(rows, exclude_pids=(os.getpid(),))}
        assert sh.pid not in hits
        assert py.pid not in hits
    finally:
        for proc in (sh, py):
            proc.kill()
            proc.wait(timeout=10)


def test_pytest_shapes_are_suites():
    """Catches: the -m clause dropped from classify.

    Without it `-m` is an ordinary flag and its module argument `pytest`
    is looked up as a script basename, which is in no SCRIPTS set, so
    `python -m pytest tests/ -q` reads None and the first assertion
    fails. A path separator is what tells the pytest console script from
    the module name, which is why the third form still resolves.
    """
    assert proc_shape.classify(
        ".venv/bin/python -m pytest tests/ -q") == "suite"
    assert proc_shape.classify("/x/.venv/bin/pytest tests/") == "suite"
    assert proc_shape.classify(
        "/x/.venv/bin/python /x/.venv/bin/pytest tests/") == "suite"
    assert proc_shape.classify("python -m pytest_cov_plugin") is None


def test_cargo_and_rustc_are_builds():
    """Catches: rustc dropped from BUILD.

    A cargo build shells out to rustc, and the rustc processes outlive
    the parent's visible command on a long crate. With rustc gone from
    BUILD the second assertion reads None instead of "build".
    """
    assert proc_shape.classify("cargo build --release") == "build"
    assert proc_shape.classify(
        "rustc --crate-name nes_core --edition=2021 src/lib.rs") == "build"
    assert proc_shape.classify("cargo-audit --version") is None


def test_multiline_argv_is_one_row_and_never_a_pid():
    """Catches: a line-by-line parse of ps output.

    Line by line, the continuation lines `export`, `:`, `import`, `try:`
    each become a row whose pid column is not a number, so the row count
    is 8 rather than 2 and int() on the pid raises. That parse is what
    turned one zsh into twelve busy processes on 2026-09-08.
    """
    rows = proc_shape.read_ps(PS_MULTILINE)
    assert len(rows) == 2, rows
    assert [pid for pid, _ in rows] == [38013, 40001]
    assert all(isinstance(pid, int) for pid, _ in rows)
    joined = dict(rows)[38013]
    assert "go_explore_solve" in joined       # the word survived the join
    assert "import json,sys" in joined
    assert "for l in open(sys.argv[1]):" in joined
    assert proc_shape.busy(rows) == []


def test_an_unreadable_ps_reads_busy_not_quiet(monkeypatch, capsys):
    """Catches: ps_rows returning [] instead of None on failure.

    An empty list is a quiet box, so the CLI would exit 0 and every
    caller would launch onto a machine it cannot see. Both assertions
    below flip: ps_rows() is [] not None, and the CLI exits 0 not 3.
    """
    def boom(*a, **k):
        raise OSError("no ps")

    assert proc_shape.ps_rows(run=boom) is None

    monkeypatch.setattr(proc_shape.subprocess, "run", boom)
    assert proc_shape.main(["busy"]) == 3
    assert "process table unreadable" in capsys.readouterr().err


def test_driver_and_engine_rows_are_their_own_kinds():
    """Catches: the driver or engine names folded into the solver set.

    A scheduler waiting for the box is not a job holding it. Folded in,
    the driver row reads "solver", it lands in the default HEAVY kinds,
    and two schedulers deadlock each other; the first and third
    assertions fail.
    """
    drv = "python scripts/forge_grant_driver.py --out x"
    eng = ".venv/bin/python scripts/engine_driver.py --once"
    assert proc_shape.classify(drv) == "driver"
    assert proc_shape.classify(eng) == "engine"
    rows = [(11, drv), (12, eng), (13, "python scripts/train_game.py")]
    assert [p for p, _, _ in proc_shape.busy(rows)] == [13]
    assert [p for p, _, _ in
            proc_shape.busy(rows, kinds=("driver", "engine"))] == [11, 12]
    assert proc_shape.busy(rows, kinds=("driver",),
                           exclude_pids=(11,)) == []


def test_the_cli_prints_rows_and_exit_codes(tmp_path, capsys):
    """Catches: the CLI exiting 0 whatever it found.

    A shell script gates on the exit code, so a constant 0 is a gate that
    never fires. The busy table below must exit 3 and name the pid; the
    quiet one must exit 0 and print nothing.
    """
    busy_file = tmp_path / "busy.txt"
    busy_file.write_text(
        "  4242 .venv/bin/python scripts/train_game.py --level 2-1\n"
        f"  4243 {ZSH_CMD}\n")
    assert proc_shape.main(["busy", "--ps-file", str(busy_file)]) == 3
    out = capsys.readouterr().out
    assert "4242" in out and "trainer" in out and "train_game.py" in out
    assert "4243" not in out

    quiet_file = tmp_path / "quiet.txt"
    quiet_file.write_text(f"  4243 {ZSH_CMD}\n  4244 /bin/zsh -l\n")
    assert proc_shape.main(["busy", "--ps-file", str(quiet_file)]) == 0
    assert capsys.readouterr().out == ""
