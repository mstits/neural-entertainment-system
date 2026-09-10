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
import re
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
# 9a3de230dbc2ecf748446f2fe45), in its two renderings of one process.
# ZSH_CMD is the one `ps` gives: the whole command on a single line, an
# argv newline escaped as the four characters \012 rather than broken.
# PGREP_MULTILINE is the one `pgrep -fl` gives: the same single process
# across six physical lines, only the first carrying a pid. macOS `ps
# -axo pid=,command=` never prints that shape, which is why the fixture
# is named for the producer that really splits a row, and which
# test_the_2026_09_08_split_belongs_to_pgrep_not_to_ps measures below.
ZSH_CMD = (
    "/bin/zsh -c source /Users/x/.cache/snapshots/snapshot-zsh.sh "
    "2>/dev/null || true && export DEEP_SESSION_ID=2bce9d97 "
    "&& eval 'sleep 590; ps -axo pid=,command= | grep go_explore_solve' "
    "&& cargo pytest train_game"
)
PGREP_MULTILINE = (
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


def test_pgrep_multiline_output_is_one_row_and_never_a_pid():
    """Catches: the continuation rejoin deleted from read_ps.

    Line by line, the continuation lines `export`, `:`, `import`, `try:`
    each become a row whose pid column is not a number, so the row count
    is 8 rather than 2 and int() on the pid raises. That parse is what
    turned one zsh into twelve busy processes on 2026-09-08, in the
    `while IFS= read -r line` loop over `pgrep -fl` at
    `scripts/forge_unattended.sh:348-374` (commit 648bd0c). This is the
    portability guard and not the incident fix: macOS ps never hands
    read_ps this shape, and
    test_ps_escapes_newlines_so_only_pgrep_splits_rows holds that line.
    """
    rows = proc_shape.read_ps(PGREP_MULTILINE)
    assert len(rows) == 2, rows
    assert [pid for pid, _ in rows] == [38013, 40001]
    assert all(isinstance(pid, int) for pid, _ in rows)
    joined = dict(rows)[38013]
    assert "go_explore_solve" in joined       # the word survived the join
    assert "import json,sys" in joined
    assert "for l in open(sys.argv[1]):" in joined
    assert proc_shape.busy(rows) == []


def test_ps_escapes_newlines_so_only_pgrep_splits_rows():
    r"""Catches: a comment in proc_shape.py blaming `ps` for a split row.

    Two halves. The live half is the ground truth: a process whose argv
    holds a real newline comes back from `ps -axo pid=,command=` on one
    line with `\012` in it, so read_ps rejoins nothing over a whole live
    table, while `pgrep -fl` on the same pid really does print two
    physical lines that read_ps has to rejoin. The evidence half asserts
    the file says so. Before the fix the read_ps docstring claimed such a
    process "prints across several lines" under `ps`, which points the
    next reader at the wrong producer and invites another pgrep-driven
    box check; the evidence assertions fail on that text and pass on the
    corrected text. The live half is what keeps the evidence half honest:
    were macOS ever to change, the live half would fail first.
    """
    marker = "f8probe%d" % os.getpid()
    sh = subprocess.Popen(
        ["/bin/sh", "-c", ': "%s\nsecond"; sleep 8; :' % marker])
    try:
        # ---- live half, part 1: ps escapes the newline, one line only.
        one = ""
        deadline = time.time() + 5.0
        while time.time() < deadline:
            got = subprocess.run(
                ["ps", "-p", str(sh.pid), "-o", "pid=,command="],
                capture_output=True, text=True)
            if marker in got.stdout:
                one = got.stdout
                break
            time.sleep(0.05)
        assert marker in one, one          # non-vacuity: ps saw the child
        assert len([x for x in one.splitlines() if x.strip()]) == 1, one
        assert "\\012" in one, one         # the escape, not a line break
        assert "second" in one, one        # the text after the newline

        # ---- live half, part 2: zero rejoins over the whole real table.
        tbl = subprocess.run(proc_shape.PS_ARGV, capture_output=True,
                             text=True)
        assert tbl.returncode == 0, tbl.stderr
        lines = [x for x in tbl.stdout.splitlines() if x.strip()]
        rows = proc_shape.read_ps(tbl.stdout)
        assert len(rows) == len(lines), (len(rows), len(lines))
        assert sh.pid in dict(rows), sh.pid
        assert "\\012" in dict(rows)[sh.pid], dict(rows)[sh.pid]

        # ---- live half, part 3: pgrep is the producer that does split.
        pg = subprocess.run(["pgrep", "-fl", marker], capture_output=True,
                            text=True)
        phys = [x for x in pg.stdout.splitlines() if x.strip()]
        assert len(phys) == 2, pg.stdout
        pg_rows = proc_shape.read_ps(pg.stdout)
        assert len(pg_rows) == 1, pg_rows
        assert pg_rows[0][0] == sh.pid, pg_rows
        assert "second" in pg_rows[0][1], pg_rows

        # ---- evidence half: the file names the producer it really is.
        doc = proc_shape.read_ps.__doc__ or ""
        assert "prints across several lines" not in doc, doc
        assert "\\012" in doc, doc
        assert "pgrep" in doc, doc

        mod = proc_shape.__doc__ or ""
        assert "pgrep -fl" in mod, mod
        assert "648bd0c" in mod, mod

        # The `# A row of ...` comment block right above the _ROW regex.
        src = Path(proc_shape.__file__).read_text()
        row_note = src.split("_ROW = re.compile")[0].rsplit("\n\n", 1)[-1]
        assert row_note.lstrip().startswith("#"), row_note
        assert "pgrep" in row_note, row_note
    finally:
        sh.kill()
        sh.wait(timeout=10)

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


def test_an_unreal_kind_name_is_refused_not_read_as_a_quiet_box(tmp_path,
                                                                capsys):
    """Catches: --kinds and busy() trusting the names they are handed.

    `busy` filters rows by kind membership, so a name no launch ever
    classifies as matches nothing and the box reads quiet. That made one
    typo in FORGE_UNATTENDED_BUSY_KINDS a silent off switch for that
    kind's half of the preflight, with `preflight_matches: 0` written
    into the run record as if the box had been checked and found idle.
    Without the check in check_kinds, the four exit-2 assertions below
    come back 0 and the two raises assertions do not raise.

    The last block is the drift guard: KINDS is what --kinds is measured
    against, so a kind classify can return but KINDS omits would be
    refused as a typo, and a kind missing from HEAVY would be quiet by
    omission in the default check.
    """
    solver = tmp_path / "solver.txt"
    solver.write_text(
        "  4242 .venv/bin/python scripts/go_explore_solve.py --out x\n")
    args = ["busy", "--ps-file", str(solver)]

    # The name spelt right sees the solver; the typo, the nonsense name
    # and the empty selection are usage errors, not a quiet box.
    assert proc_shape.main(args + ["--kinds", "solver"]) == 3
    for bad in ("solvers", "xyzzy", ",", "solvers,trainer,suite,build"):
        assert proc_shape.main(args + ["--kinds", bad]) == 2, bad
        assert "--kinds" in capsys.readouterr().err
    assert proc_shape.main(args) == 3  # default HEAVY still works

    # Same check under the library entry point, which the two drivers
    # call directly with their own constant tuples.
    rows = [(4242, "python scripts/go_explore_solve.py")]
    for bad_kinds in (("solvers",), ("solver", "suites"), ()):
        try:
            proc_shape.busy(rows, kinds=bad_kinds)
        except proc_shape.UnknownKind:
            pass
        else:
            raise AssertionError(f"{bad_kinds} was accepted")
    assert [p for p, _, _ in proc_shape.busy(rows, kinds=("solver",))] \
        == [4242]

    classifiable = set(proc_shape.SCRIPTS) | {"suite", "build"}
    assert classifiable == set(proc_shape.KINDS)
    assert set(proc_shape.HEAVY) == classifiable - set(proc_shape.SCHEDULERS)


def test_a_flag_whose_value_is_a_separate_token_never_hides_the_script():
    """Catches: the flag scan skipping the flag but not its value.

    `-W`, `-X` and `--check-hash-based-pycs` take their value as the next
    argv token. A scan that advances one token per dashed argument reads
    that value (`ignore`, `importtime`, `always`) as the script path,
    finds it in no SCRIPTS set, and answers None while the real solver
    runs. Every "flagged" assertion below reads None under that scan, so
    `busy` returns nothing and a caller gating on its exit code sees a
    quiet box with four solvers on it. The attached and value-less forms
    are the non-vacuity control: they pass either way, so a fix that
    simply stopped scanning flags would fail them.

    Grammar verified against /usr/bin/python3 3.9.6: each flagged form
    below launches, and `--check-hash-based-pycs=always` is rejected as
    an unknown option, so only the separated long form exists.
    """
    flagged = {
        "/usr/bin/python3 -W ignore /s/go_explore_solve.py 8": "solver",
        "/usr/bin/python3 -X importtime /s/go_explore_solve.py 8": "solver",
        "/usr/bin/python3 --check-hash-based-pycs always "
        "/s/go_explore_solve.py 8": "solver",
        "/usr/bin/python3 -uW ignore /s/go_explore_solve.py 8": "solver",
        "/usr/bin/python3 -W ignore /s/train_game.py": "trainer",
        ".venv/bin/python -X utf8 -m pytest tests/ -q": "suite",
        "/usr/bin/python3 -umpytest tests/ -q": "suite",
    }
    for cmd, kind in flagged.items():
        assert proc_shape.classify(cmd) == kind, cmd

    # Non-vacuity: the attached value forms and the value-less flags were
    # already correct and must stay correct.
    unchanged = {
        "/usr/bin/python3 -Wignore /s/go_explore_solve.py 8": "solver",
        "/usr/bin/python3 -Xutf8 /s/go_explore_solve.py 8": "solver",
        "/usr/bin/python3 -u -B -O /s/go_explore_solve.py 8": "solver",
        "/usr/bin/python3 /s/go_explore_solve.py 8": "solver",
        "python -m pytest_cov_plugin": None,
        "/usr/bin/python3 -W ignore -c import os": None,
        "/usr/bin/python3 -W ignore /s/not_ours.py": None,
    }
    for cmd, kind in unchanged.items():
        assert proc_shape.classify(cmd) == kind, cmd

    # A lone dash means the program came from stdin, so a later token
    # that happens to be named like one of ours is an argument to that
    # program and not a script path. Naming a pid on that evidence is
    # what killed sibling pytest runs on 2026-09-03.
    assert proc_shape.classify(
        "/usr/bin/python3 - /s/go_explore_solve.py 8") is None

    # The caller contract: the exit code a gate reads. Four live solvers
    # behind a separated flag must exit 3, not 0.
    rows = [(90000 + n, cmd) for n, cmd in enumerate(flagged)]
    hits = proc_shape.busy(rows, kinds=("solver",))
    assert [p for p, _, _ in hits] == [90000, 90001, 90002, 90003], hits


def test_module_launches_are_the_kind_they_run():
    """Catches: the -m clause answering None for every module but one.

    `python -m src.training.trainer` is this repo's documented headless
    training launch (scripts/run_ablations.sh:42, and the closing
    instructions at scripts/install_macos.sh:88); `python -m src.gui.main`
    builds the same Trainer and runs it in-process behind a Qt frame sink
    (src/gui/main.py `_run_trainer`, README.md:900). With a single
    hardcoded module name in classify, both read None and a live trainer
    is a quiet box to engine_driver.py and forge_grant_driver.py, so the
    first three assertions fail.

    The ps text in the busy row is verbatim from a real launch: a
    framework interpreter prints an absolute argv[0] whose basename is
    `Python` with a capital P.
    """
    assert proc_shape.classify(
        "python -m src.training.trainer --rom roms/z.nes") == "trainer"
    assert proc_shape.classify(
        "/x/.venv/bin/python -m src.gui.main") == "trainer"
    rows = [(89848, "/Library/Developer/CommandLineTools/Library/Frameworks/"
                    "Python3.framework/Versions/3.9/Resources/Python.app/"
                    "Contents/MacOS/Python -m src.training.trainer")]
    assert [(p, k) for p, k, _ in proc_shape.busy(rows)] == [(89848, "trainer")]

    # A module name is matched whole. A longer name that merely starts
    # with one of ours is a different module and stays None rather than
    # being guessed at, which is the same rule SCRIPTS follows.
    assert proc_shape.classify("python -m src.training.trainer_utils") is None
    assert proc_shape.classify("python -m src.training") is None
    # The installer's own venv bootstrap (scripts/install_macos.sh:42) is
    # not work, and must not read as a busy box.
    assert proc_shape.classify("python3.11 -m venv .venv") is None


_MODULE_LAUNCH = re.compile(
    r"python[0-9.]*\s+-m\s+(src\.[A-Za-z0-9_.]*[A-Za-z0-9_])")


def test_every_documented_module_launch_is_classifiable():
    """Catches: MODULES going stale the way the hardcoded name did.

    A table of module names is only as good as its last edit, and the
    single name it replaced is proof that one goes stale silently. This
    reads the operator-facing launch surfaces (`scripts/*.sh` and
    README.md), pulls every `python -m src.…` out of them, and fails on
    any that classify reads as nothing. A new headless entry point
    documented without a MODULES row fails here instead of showing up as
    a quiet box during a run.

    The `assert found` line is not decoration: a regex that stopped
    matching would leave an empty set and make every later assertion
    vacuously true, which is the failure this repo has already recorded
    once for gates.
    """
    surfaces = sorted(ROOT.glob("scripts/*.sh")) + [ROOT / "README.md"]
    found: dict[str, list[str]] = {}
    for path in surfaces:
        text = path.read_text(encoding="utf-8", errors="replace")
        for n, line in enumerate(text.splitlines(), 1):
            for mod in _MODULE_LAUNCH.findall(line):
                found.setdefault(mod, []).append(f"{path.name}:{n}")

    assert found, f"no `python -m src.…` launch found across {surfaces}"
    assert "src.training.trainer" in found, sorted(found)

    unclassified = {mod: where for mod, where in found.items()
                    if proc_shape.classify("python -m " + mod) is None}
    assert not unclassified, (
        "documented module launch reads as no kind at all, so a live one "
        f"is a quiet box: {unclassified}")


def test_an_option_argument_never_stands_in_for_the_script():
    """Catches: the walk reading the first non-flag token as the script.

    `python -W ignore scripts/go_explore_solve.py` puts `ignore` in the
    one position the walk inspects. A walk that stops at the first
    non-flag token looks up the basename `ignore`, finds it in no
    SCRIPTS set and answers None before it ever reaches the real script
    token, so a running solver reads as a quiet box and every caller of
    busy() launches on top of it. That is the opposite of this module's
    stated rule that unknown is busy, and all three box-busy checks in
    the tree share this classifier.

    `-u` is the control: a flag that takes no separate argument, which
    resolved correctly the whole time. Skipping an option's argument
    must not become "the name appears anywhere in argv", which is the
    substring test this module exists to replace, so three assertions
    below pin the cases that must stay None.
    """
    solver = "scripts/go_explore_solve.py --out x"
    # Control: no flag, and a flag that takes no argument.
    assert proc_shape.classify(f".venv/bin/python {solver}") == "solver"
    assert proc_shape.classify(f".venv/bin/python -u {solver}") == "solver"
    # The defect: flags whose value is a separate token.
    assert proc_shape.classify(
        f".venv/bin/python -W ignore {solver}") == "solver"
    assert proc_shape.classify(f".venv/bin/python -X dev {solver}") == "solver"
    assert proc_shape.classify(
        f".venv/bin/python -m cProfile {solver}") == "solver"
    assert proc_shape.classify(
        f".venv/bin/python -m cProfile -o p.prof {solver}") == "solver"
    assert proc_shape.classify(
        f"/usr/bin/python3 --check-hash-based-pycs always {solver}"
    ) == "solver"
    # The row the preflight actually reads: busy() must report it.
    rows = [(4242, f".venv/bin/python -W ignore {solver}"),
            (4243, ".venv/bin/python -X dev scripts/train_game.py")]
    assert [(p, k) for p, k, _ in proc_shape.busy(rows)] == [
        (4242, "solver"), (4243, "trainer")]
    # A suite behind the same flag is still a suite.
    assert proc_shape.classify(
        ".venv/bin/python -W ignore .venv/bin/pytest tests/") == "suite"
    # Still None: a code string, a foreign script that merely names ours
    # as an argument, and the shell of the 2026-09-08 record.
    assert proc_shape.classify(
        "python -W ignore -c import go_explore_solve.py") is None
    assert proc_shape.classify(
        "python scripts/other_tool.py --baseline "
        "scripts/go_explore_solve.py") is None
    assert proc_shape.classify(ZSH_CMD) is None
    # The step-over above is safe only while every name in SCRIPTS
    # carries the suffix the walk looks for. A name added without it
    # would be stepped over in silence, which is this same defect in a
    # different hat.
    assert proc_shape.SCRIPT_SUFFIX == ".py"
    for kind, names in proc_shape.SCRIPTS.items():
        assert all(n.endswith(proc_shape.SCRIPT_SUFFIX)
                   for n in names), (kind, names)


def test_the_module_note_names_the_option_argument_rule():
    """Catches: the Known limit note naming only the space-in-path case.

    The note at the top of proc_shape.py is what the author of the next
    launcher reads before putting `-X faulthandler` in a solver command.
    While the note named only the space-in-path limit, and the classify
    docstring described its None class as "no interpreter in argv[0]",
    nothing on the page told a reader that an option's argument had ever
    been read as the script path. One future flag would have disarmed
    every box-busy check at once with no error text. These assertions
    fail against the note as it stood at 82dcef0c.
    """
    doc = proc_shape.__doc__ or ""
    assert "-W ignore" in doc, "the note names no separate-argument flag"
    assert "option" in doc.lower(), "the note does not name option arguments"
    assert "first `.py`" in doc, "the note does not state which token wins"
    # The limit that is still real keeps its place.
    assert "space" in doc.lower(), "the space-in-path limit was dropped"


# ------------------------------------- the table against the Makefile

# A wrapper does not become the job it starts. `caffeinate -dis python
# x.py` is TWO rows in ps, a caffeinate and a python, and it is the
# python row a gate has to recognise. Stripping the wrapper here is what
# makes this test read the table ps prints rather than the text make
# hands to sh.
_WRAPPERS = {"caffeinate", "nohup", "time", "env", "stdbuf"}
_ASSIGN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SPLIT = re.compile(r"&&|\|\||;|\|")
_TARGET = re.compile(r"^([A-Za-z0-9_.\- ]+):(?!=)")

# The one Makefile launch proc_shape must not name. It lives under
# tests/ so that nothing that trains or discovers can reach it, and
# tests/test_purity_engine_sweep.py fails on its name anywhere under
# src/, scripts/ or nes_core/. This file may name it.
SCANNER = "tests/purity_engine_scan.py"


def _joined(text: str) -> list[str]:
    """Makefile lines with backslash continuations folded back together."""
    out: list[str] = []
    buf = ""
    for raw in text.splitlines():
        cur = (buf + raw.strip()) if buf else raw
        if cur.rstrip().endswith("\\"):
            buf = cur.rstrip()[:-1].rstrip() + " "
            continue
        buf = ""
        out.append(cur)
    if buf:
        out.append(buf)
    return out


def _launches() -> list[tuple[str, str]]:
    """(target, command) for every launch a Makefile recipe puts in ps.

    Recipe lines are split on the shell separators the Makefile uses, so
    `. .venv/bin/activate && python scripts/x.py` yields the python as
    its own command instead of as an argument of `.`. Only fragments
    whose head is an interpreter, pytest, cargo or rustc are returned:
    the rest are `rm`, `find`, `git` and friends, which proc_shape does
    not claim to classify and no gate asks it about.
    """
    text = (ROOT / "Makefile").read_text()
    target = ""
    out: list[tuple[str, str]] = []
    for line in _joined(text):
        if not line.startswith("\t"):
            if not line.lstrip().startswith("#"):
                m = _TARGET.match(line)
                if m:
                    target = m.group(1).strip()
            continue
        body = line.lstrip("\t").strip().lstrip("@-+ ")
        for frag in _SPLIT.split(body):
            frag = frag.strip().lstrip("( ").strip()
            while frag.endswith(")") and frag.count(")") > frag.count("("):
                frag = frag[:-1].strip()
            argv = frag.split()
            while argv and (_ASSIGN.match(argv[0])
                            or os.path.basename(argv[0]) in _WRAPPERS):
                head = os.path.basename(argv[0])
                argv = argv[1:]
                if head in _WRAPPERS:
                    while argv and argv[0].startswith("-"):
                        argv = argv[1:]
            if not argv:
                continue
            head = os.path.basename(argv[0])
            if (proc_shape.PY.match(head) or head == "pytest"
                    or head in proc_shape.BUILD):
                out.append((target, " ".join(argv)))
    return out


def _cmd_for(launches: list[tuple[str, str]], target: str) -> str:
    for name, cmd in launches:
        if name == target:
            return cmd
    raise AssertionError(f"no launch extracted for target {target!r}")


def test_every_makefile_launch_has_a_kind():
    """Catches: a script this tree launches being in no set at all.

    proc_shape knows the SHAPE of a launch, but a shape it has no name
    for reads as nothing, exactly like a pgrep does, and a gate then
    calls a loaded box quiet. Before 2026-09-09 the table named seven
    scripts and this assertion listed five Makefile targets it did not
    cover: bench, bench-hot, bench-scaling, bench-phases and show, the
    last two of which run sixteen workers and a caffeinated solve window.
    Drop any of those names back out of SCRIPTS or LIGHT and
    `unclassified` is not empty.

    One launch reads None on purpose, the quarantine scanner, and it
    is asserted present rather than skipped: a table that starts
    naming it fails here and in tests/test_purity_engine_sweep.py,
    which is where the reason lives.
    """
    launches = _launches()
    # Non-vacuity: the parse really reached the recipes in question, and
    # `make show`'s caffeinate wrapper resolved to the python it starts.
    assert len(launches) >= 25, launches
    assert "bench_hot_path.py" in _cmd_for(launches, "bench-hot")
    assert "--workers 16" in _cmd_for(launches, "bench-hot")
    show = _cmd_for(launches, "show")
    assert "live_solve_show.py" in show
    assert proc_shape.PY.match(os.path.basename(show.split()[0])), show

    unclassified = sorted({(t, c) for t, c in launches
                           if proc_shape.classify(c) is None})
    # The scanner is the one launch proc_shape must not name (see
    # SCANNER), so the decision that it is light lives here. None and
    # light read the same to every gate. It is asserted present, so a
    # scanner the Makefile stops launching, or a table that starts
    # naming it, both fail; and it is matched by its own path, so
    # nothing else that reads None can hide behind it.
    scanner = [(t, c) for t, c in unclassified if SCANNER in c.split()]
    assert [t for t, _ in scanner] == ["purity-check"], (
        "the scanner launch is not the one unclassified launch it should "
        "be; if proc_shape has started naming it, "
        "tests/test_purity_engine_sweep.py says why it must not: "
        + str(unclassified))
    rest = [x for x in unclassified if x not in scanner]
    assert rest == [], rest


def test_the_heavy_makefile_targets_read_as_busy():
    """Catches: a heavy script filed under a kind no gate asks for.

    A name in the table is not yet a name a gate sees: `light` is in the
    table and is deliberately invisible. These five targets own the
    machine, so their real recipe text has to land in HEAVY and come back
    out of busy(). File the benches as `light`, or leave `bench` and
    `show` out of EMULATOR, and both halves fail.
    """
    launches = _launches()
    for target in ("bench", "bench-hot", "bench-scaling", "bench-phases",
                   "show", "train", "eval", "demo", "rom-scan"):
        kind = proc_shape.classify(_cmd_for(launches, target))
        assert kind in proc_shape.HEAVY, (target, kind)
        assert kind in proc_shape.EMULATOR, (target, kind)

    # The finding's own repro, on the recipe text rather than a paraphrase
    # of it: both jobs live, `busy` with its default kinds names both.
    rows = [(4242, _cmd_for(launches, "bench-hot")),
            (4243, _cmd_for(launches, "show"))]
    assert [p for p, _, _ in proc_shape.busy(rows)] == [4242, 4243]
    assert [k for _, k, _ in proc_shape.busy(rows)] == ["bench", "show"]

    # A light script stays invisible to the same call, which is what
    # makes LIGHT a decision rather than a widened net.
    assert proc_shape.classify("python scripts/scoreboard.py") == "light"
    assert proc_shape.busy([(4244, "python scripts/scoreboard.py")]) == []


def test_the_2026_09_08_split_belongs_to_pgrep_not_to_ps():
    r"""Catches: this tree crediting `ps` with the twelve-row split.

    Measured on this box rather than quoted from a report. A zsh whose
    argv holds five newlines prints as ONE `ps -axo pid=,command=` line,
    every newline escaped `\012`, and as SIX `pgrep -fl` lines of which
    only the first carries a pid. A line-by-line parse can therefore
    split `pgrep -fl` output and can never split `ps` output, so the
    2026-09-08 twelve rows came from pgrep and read_ps's rejoin is a
    portability guard, not the incident fix.

    Before the correction the module docstring calls the rejoin the
    thing that "turns twelve phantom processes into one shell",
    read_ps's docstring says a multi-line argv "prints across several
    lines ... which is exactly what the 2026-09-08 record shows",
    forge_unattended.sh calls the rejoin one of "the two defects", and
    neither python file names pgrep or the escape at all, so the
    assertions on the recorded text below fail. The measurements above
    them are what keeps this from being a spelling test: if macOS ps
    ever did print a raw newline, `ps_lines == 1` fails first and the
    corrected text is the thing that would need rewriting.
    """
    token = "w8probe_argv_newline"
    script = ("export W8=" + token + "\n"
              "import_x=1\n"
              "try_y=1\n"
              ':\n'
              'eval "sleep 6"\n'
              ':\n')
    proc = subprocess.Popen(["/bin/zsh", "-c", script])
    try:
        table = ""
        ps_lines: list[str] = []
        deadline = time.time() + 4.0
        while time.time() < deadline:
            table = subprocess.run(proc_shape.PS_ARGV, capture_output=True,
                                   text=True).stdout
            ps_lines = [ln for ln in table.splitlines()
                        if ln.strip().startswith(f"{proc.pid} ")]
            if ps_lines:
                break
            time.sleep(0.05)

        # 1. ps: one line for the process, newlines escaped, and not one
        #    continuation-shaped line anywhere in the live table.
        assert len(ps_lines) == 1, ps_lines
        assert token in ps_lines[0], ps_lines[0]
        assert r"\012" in ps_lines[0], ps_lines[0]
        assert "\n" not in ps_lines[0]
        orphans = [ln for ln in table.splitlines()
                   if ln.strip() and proc_shape._ROW.match(ln) is None]
        assert orphans == [], orphans[:5]

        # 2. read_ps of that same live table: one row, a real pid, and
        #    the whole argv on it. Nothing to rejoin.
        rows = proc_shape.read_ps(table)
        mine = [(pid, cmd) for pid, cmd in rows if pid == proc.pid]
        assert len(mine) == 1, mine
        assert token in mine[0][1]
        assert proc_shape.classify(mine[0][1]) is None
        assert proc.pid not in {pid for pid, _, _ in proc_shape.busy(rows)}

        # 3. pgrep -fl on the same process: several lines, only the
        #    first with a pid. This is the shape the record has.
        pg = subprocess.run(["pgrep", "-fl", token],
                            capture_output=True, text=True).stdout
        pg_lines = [ln for ln in pg.splitlines() if ln.strip()]
        assert len(pg_lines) > 1, pg
        assert pg_lines[0].split()[0] == str(proc.pid), pg
        assert all(proc_shape._ROW.match(ln) is None
                   for ln in pg_lines[1:]), pg_lines
    finally:
        proc.kill()
        proc.wait(timeout=10)

    # 4. What this tree records about that split has to match 1 to 3.
    mod_doc = proc_shape.__doc__ or ""
    read_doc = proc_shape.read_ps.__doc__ or ""
    for doc in (mod_doc, read_doc):
        # `pgrep -fl`, not the bare word: the pre-fix module docstring
        # already says "a `pgrep`" in its list of shapes that classify
        # as nothing, which is true and is not an attribution.
        assert "pgrep -fl" in doc, doc
        assert r"\012" in doc, doc
    assert "turns twelve phantom processes into one shell" not in mod_doc
    assert "which is exactly what the 2026-09-08" not in read_doc

    sh = (ROOT / "scripts" / "forge_unattended.sh").read_text()
    step1 = sh.split("step 1: is the box actually quiet?", 1)[1]
    step1 = step1.split('for path in "$BOX_LOCK"', 1)[0]
    assert "pgrep -fl" in step1, step1
    # Pre-fix this comment reads "... and rejoins the continuation lines
    # of a multi-line argument list, which is the two defects ...". The
    # rejoin is not one of the defects and is not named here any more.
    assert "rejoins" not in step1, step1

    fixture = (ROOT / "tests" / "test_forge_unattended_sh.py").read_text()
    assert r"\012" in fixture
    assert ("the multi-line argv that the 2026-09-08 record split into "
            "twelve rows") not in fixture
