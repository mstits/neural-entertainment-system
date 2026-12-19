r"""What a process IS, read from the shape of a real launch.

Three places in this tree decide "is the box busy" by asking whether a
word appears anywhere in a process listing. That test cannot tell a
solver from a shell that quotes the solver's name. On 2026-09-08 it
refused a quiet box: `scripts/forge_unattended.sh --check` reported
twelve busy processes, and all twelve were one zsh whose command text
carried `go_explore_solve` inside a `ps | grep` line. Two defects made
those twelve rows, and neither of them is a defect of `ps`:

  * the match: `pgrep -fl go_explore_solve` hit a shell that only
    quoted the word;
  * the parse: a `while IFS= read -r line` loop over that `pgrep -fl`
    output, taking `pid="${line%% *}"`, split the one shell's
    multi-line argv into twelve rows
    (`scripts/forge_unattended.sh:348-374` at commit 648bd0c).
    `pgrep -fl` prints an argv's embedded newlines raw, so only the
    first of its lines carries a pid.

The record proves the second half rather than asserting it. Twelve rows
in /Volumes/backup 2026/agent-scratch/forge-grant2-night-2026-09-08/run/
preflight_processes.txt (sha256 5804a912ad204c101cdeaac0d38c629eb196d
9a3de230dbc2ecf748446f2fe45) whose "pid" column reads `export`, `:`,
`import`, `try:`, `except`, `PY`, `ls`, while row 1 carries the whole
command on one line with `\012` in it, which is the `ps` rendering; and
beside it, from the same run, preflight_ps_stderr.txt (sha256
9593f310da7f6063f9b05c81c4b7363ae8a56689ceba4431be0a3462b03e1103)
holding eleven `ps: Invalid process id:` lines, one for each row after
the first. `ps` was handed those tokens and rejected them. It never
printed them.

On 2026-09-03 the same substring class killed work: a kill loop matching
`live_solve_show` killed sibling pytest runs whose argv named
`tests/test_live_solve_show.py`.

A launch has a shape, and the shape is what identifies it:

  * an interpreter whose argv[0] basename is python-like, followed,
    past any options and their arguments, by a `.py` path whose
    basename is a script we know;
  * that same interpreter with `-m` and a module we know: the suite, and
    the module form of a launch that has no script wrapper, such as the
    headless trainer this repo's own install notes hand the operator;
  * a `pytest` console script;
  * `cargo` or `rustc`.

A shell, a `grep`, a `pgrep`, a `caffeinate` or a `nohup` has none of
those shapes no matter what its arguments quote, so it is classified as
nothing. That is the whole point.

Knowing a shape is not enough on its own: the table of script names has
to cover every script this tree actually launches, or a real job reads
as nothing for the same reason a `pgrep` does. So the table is checked
against the Makefile by tests/test_proc_shape.py, and callers ask for a
GROUP (`EMULATOR`, `TOOLCHAIN`, `HEAVY`) rather than listing kind names,
so a script added to the table reaches them.

Three things the callers depend on, and one of them is a guard
rather than a fix:

  * the rule: an unreadable process table is NOT a quiet box. `ps_rows` returns
    None, and every caller treats None as busy. Returning an empty list
    there would turn a broken `ps` into a green light.
  * the guard: a line that does not begin with a pid is a
    continuation of the
    previous row's command, not a new process. `ps -axo pid=,command=`
    on macOS never emits one: it escapes an embedded newline as the four
    characters `\012` and keeps the process on a single line, so over a
    full live table the rejoin fires zero times. `pgrep -fl` does emit
    one, and a line-by-line parse of `pgrep -fl` output is what split
    one shell into twelve rows on 2026-09-08, so the rejoin guards
    against pgrep-shaped text reaching this reader rather than against
    `ps`. It is a portability guard and not the incident fix;
    classifying by launch shape instead of by substring is that.
  * the walk: an option's argument is not the script. `-W ignore`, `-X dev` and
    `-m cProfile` each park a token in the position a walk that stops at
    the first non-flag argument would read as the script path, and
    `ignore` is in no SCRIPTS set, so a running solver came back None
    and the box read quiet. `classify` therefore skips every non-flag
    token that is not a `.py` path and takes the first `.py` path as the
    script. Skipping cannot skip a match: every name in SCRIPTS ends in
    `.py`. It stops at that first `.py` rather than searching the rest
    of argv, because searching argv for a name is the substring test
    this module was written to replace.

Known limits. All of them end in None, and None is a quiet box to
every caller, so each is a way a real job could be missed:

  * `classify` splits the command on whitespace, so a script path
    containing a space would misparse. No launch path in this repo has
    one; the shim tests and the run 7 cell launchers all use
    `scripts/<name>.py` under a space-free checkout.
  * a launch with no `.py` token in argv and no module we know has
    nothing to match: a script file without the suffix, or a module
    runner that names neither (`python -m mymodule`). Every launcher in
    this tree spells its script `scripts/<name>.py` or names a module
    in MODULES, so none of them is in this class.
  * the option letters that take a value are listed, not
    discovered. A future CPython that gives an existing value-less
    letter an argument would put the walk one token behind again.
    `python3 -h` lists them; the list here is `-c`, `-m`, `-W`,
    `-X` and `--check-hash-based-pycs`.

Stdlib only. Runs under /usr/bin/python3 as a script:

    python3 src/utils/proc_shape.py busy
    python3 src/utils/proc_shape.py classify -- python scripts/train_game.py
    python3 src/utils/proc_shape.py kinds --heavy
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from typing import Callable, Iterable, Optional, Sequence

# `ps` is invoked by name, not by absolute path, so a PATH shim can stand
# in for it in a test without patching this module.
PS_ARGV = ["ps", "-axo", "pid=,command="]
PS_TIMEOUT_S = 20.0

# argv[0]'s basename for an interpreter: python, python3, python3.11.
PY = re.compile(r"^python(\d+(\.\d+)?)?$", re.I)

# The script argument after the interpreter, by basename. One name
# belongs to exactly one kind; a name in two sets would make the kind
# depend on dict order.
#
# Completeness is the property that matters here, not length. Every
# python script the Makefile launches is named in this table or in LIGHT
# below, bar the one that must not be (see LIGHT), and
# tests/test_proc_shape.py reads the Makefile and fails when one is in
# neither. Until 2026-09-09 the table named seven scripts and
# the Makefile launched five heavy jobs that were in none of them: `make
# show` (the live solve window, held up by caffeinate -dis) and the four
# bench targets, one of which runs sixteen workers. A preflight read a
# box running `make bench-hot` as quiet, because a script with no kind
# is invisible to busy() rather than suspicious.
SCRIPTS = {
    "solver": {"go_explore_solve.py"},
    "trainer": {"train_game.py", "run_online_campaign.py"},
    # A sweep that drives the emulator across many ROMs, tapes or bytes
    # to produce one receipt. Long, and worthless if it was measured
    # beside something else.
    "campaign": {"hazard_collect.py", "replay_sweep.py", "eval_game.py",
                 "soak_harness.py", "rom_library_scan.py",
                 "verify_full_run.py", "probe_unwitnessed_bytes.py"},
    # A rendered playback for a human: the streaming window and the
    # recorded demo. Both hold an emulator for as long as they are up.
    "show": {"live_solve_show.py", "demo_game.py"},
    # A measurement. Sharing the box with one does not only slow it down,
    # it changes the number it prints, and in either direction.
    "bench": {"bench.py", "bench_hot_path.py", "bench_emulator_phases.py",
              "bench_worker_scaling.py"},
    # Tests run straight through the interpreter instead of through
    # pytest. The shape rules in classify() catch every pytest form;
    # these two carry no pytest in argv and would read as nothing.
    "suite": {"gui_selftest.py", "test_worktree_census.py"},
    "driver": {"forge_grant_driver.py"},
    "engine": {"engine_driver.py"},
}
BUILD = {"cargo", "rustc"}

# Every name in SCRIPTS ends in this, which is the whole licence for the
# walk in `classify` to step over a token that does not: skipping cannot
# skip a match. A name added without the suffix would be stepped over in
# silence, so tests/test_proc_shape.py asserts the invariant.
SCRIPT_SUFFIX = ".py"

# Interpreter options whose value is a SEPARATE argv token. CPython's own
# option parser consumes that token, so a scan that skips only the flag
# reads the value (`ignore`, `importtime`, `always`) as the script path
# and never looks at the real one. That reads a running solver as a quiet
# box, which is the direction that costs work. Verified against
# /usr/bin/python3 3.9.6: `-W ignore`, `-X importtime` and
# `--check-hash-based-pycs always` all launch; `--check-hash-based-pycs=always`
# is rejected as an unknown option, so only the separated long form exists.
VALUE_LETTERS = frozenset("WX")
LONG_VALUE_FLAGS = frozenset({"--check-hash-based-pycs"})

# Scripts this tree launches that do NOT own the machine: lint and
# receipt checks, status readers, and the interactive front doors. They
# are named rather than left out, so that "in no set at all" keeps one
# meaning, which is that nobody has decided yet.
#
# `main.py` and `show_launcher.py` are the two judgment calls. Both open
# a window and both can end up driving an emulator, but neither is a
# batch job: a person is sitting in front of it, the box lock is the
# mechanism for that case, and the launcher's children are separate rows
# classified on their own shapes. `main.py` is also a basename that any
# other project on this box would collide with, which is a reason it can
# be light and must never be heavy.
#
# One light launch is left out on purpose: the quarantine scanner under
# tests/, which `make purity-check` runs straight through the
# interpreter. tests/test_purity_engine_sweep.py forbids that module's
# name in anything under src/, scripts/ or nes_core/, because a module
# that reads every quarantine block must stay unreachable from code
# that trains or discovers, and a name in this table is a reach. It
# reads None here, which every gate treats exactly as it treats light;
# the decision that it is light is recorded in tests/test_proc_shape.py,
# the one tree that may name it.
LIGHT = {
    "box_lock.py", "check_adoption.py", "check_extension_fresh.py",
    "check_learned_lineage.py",
    "check_mechanism_receipt.py", "check_self_matching_wait.py",
    "check_unsafe_inventory.py",
    "clear_reachability.py", "diagnose_stall.py", "engine_status.py", "main.py",
    "mistakes_tally.py", "provenance_check.py", "scoreboard.py",
    "show_launcher.py", "worktree_census.py",
}

# Kinds grouped by what they contend for, so a caller names the group
# it means instead of freezing a list of kind names. A script added to
# the table above then reaches every caller that already asked for the
# group it lands in. A caller holding its own enumeration keeps the old
# answer without saying so, which is the second face of the same drift.
#
# The groups are written as subtractions from the classifier's own
# vocabulary, so a kind added to SCRIPTS is heavy, and an emulator
# kind, by default: a kind missing from a hand-listed group reads
# quiet, and quiet by omission is the failure this file exists to
# stop. SCHEDULERS is `driver` and `engine`, which wait for the box
# rather than hold it, so a scheduler seeing another scheduler must
# not read the box as busy. TOOLCHAIN is the build and test tools.
# EMULATOR is what is left, which is physics: these hold the machine.
#
# KINDS is every kind a gate may ask for, taken from the classifier's
# own tables rather than copied beside them, because a copy that falls
# behind rejects a real kind once `busy` starts checking names. The
# `light` answer below is deliberately NOT in it: it is a decision
# recorded about a script, not a kind anything gates on.
SCHEDULERS = ("driver", "engine")
TOOLCHAIN = ("suite", "build")
KINDS = tuple(SCRIPTS) + ("build",)
HEAVY = tuple(k for k in KINDS if k not in SCHEDULERS)
EMULATOR = tuple(k for k in HEAVY if k not in TOOLCHAIN)

# The module argument to `-m`, by dotted name. A module is not a path, so
# it has no basename, and the SCRIPTS lookup above cannot reach it: the
# module form of a launch has no `.py` token to match on. Same
# one-name-one-kind rule as SCRIPTS, and matched whole, so
# `src.training.trainer_utils` is a different module and reads None.
#
# `src.gui.main` is a trainer, not some lighter kind: it builds a Trainer
# and runs it in-process (`_run_trainer` in src/gui/main.py), owning the
# same Rust pool of NES instances. The Qt window is a frame sink on that
# loop. A box with the GUI training on it is a busy box.
#
# tests/test_proc_shape.py::test_every_documented_module_launch_is_classifiable
# reads `scripts/*.sh` and README.md and fails on any documented
# `python -m src.…` launch missing from this table, so a new headless
# entry point cannot go unclassified in silence the way the trainer did.
MODULES = {
    "pytest": "suite",
    "src.training.trainer": "trainer",
    "src.gui.main": "trainer",
}


# A row of `ps -axo pid=,command=`: leading pad, digits, one space, rest.
# Every line of a real `ps -axo` table matches this, because `ps` escapes
# an argv newline rather than breaking the line. Anything that does not
# match is a continuation line of the row above it, which is what `pgrep
# -fl` produces and `ps` does not.
_ROW = re.compile(r"^\s*(\d+)\s(.*)$")


def read_ps(text: str) -> list[tuple[int, str]]:
    r"""Rows of a `pid command` listing, continuation lines rejoined.

    macOS `ps -axo pid=,command=` does not split a process across
    lines. A newline inside an argv comes back escaped as the four
    characters `\012` on one line, so over a full live table this
    rejoin fires zero times and nothing `ps_rows` reads reaches the
    branch below.

    The branch is portability against the other producer. `pgrep -fl`
    prints those same newlines as real line breaks, and a parse that
    reads every one of its lines as a row invents processes and puts
    `export`, `try:` and `PY` in the pid column. That is the shape of
    the 2026-09-08 record, and the loop that made it read `pgrep -fl`,
    not `ps` (`scripts/forge_unattended.sh:348-374` at commit
    648bd0c). The `ps: Invalid process id:` lines sitting beside that
    record are `ps` refusing those tokens, not printing them.
    """
    rows: list[tuple[int, str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = _ROW.match(line)
        if m is None:
            if rows:
                pid, cmd = rows[-1]
                rows[-1] = (pid, (cmd + " " + line.strip()).strip())
            # A continuation before any row means the text was cut mid
            # command; there is no pid to attach it to, so it is dropped.
            continue
        rows.append((int(m.group(1)), m.group(2).strip()))
    return rows


def ps_rows(run: Optional[Callable] = None) -> Optional[list[tuple[int, str]]]:
    """read_ps of the real `ps`, or None when the table cannot be read.

    None means UNKNOWN, and every caller treats unknown as busy. `run`
    defaults to subprocess.run resolved at call time, so a test that
    patches subprocess.run reaches this function.
    """
    if run is None:
        run = subprocess.run
    try:
        out = run(PS_ARGV, capture_output=True, text=True,
                  timeout=PS_TIMEOUT_S)
    except (subprocess.SubprocessError, OSError):
        return None
    if getattr(out, "returncode", 0) != 0:
        return None
    return read_ps(out.stdout or "")


def classify(cmd: str) -> Optional[str]:
    """The kind of launch this command text is, or None.

    None is the answer for every shell, grep, pgrep, caffeinate, nohup
    and editor no matter which of our script names its arguments quote,
    because none of them has an interpreter in argv[0]. Past a python
    interpreter it is the answer when the first `.py` argument is not
    one of ours, and when argv holds no `.py` argument at all.

    The flag scan follows CPython's own option grammar, because the
    script path is whatever CPython treats as the script path. Options
    cluster behind one dash (`-uB`), a value may be attached to its
    letter (`-Wignore`) or stand as the next token (`-W ignore`), and a
    scan that assumes every dashed token consumes nothing reads that
    next token as the script path. Options and their arguments are
    walked over, not read as the script: `python -W ignore
    scripts/go_explore_solve.py` is a solver, and so is the same launch
    behind `-X dev` or `-m cProfile`.
    """
    argv = cmd.split()
    if not argv:
        return None
    head = os.path.basename(argv[0])
    if head in BUILD:
        return "build"
    if head == "pytest":
        return "suite"
    if not PY.match(head):
        return None

    i = 1
    while i < len(argv):
        arg = argv[i]
        if not arg.startswith("-"):
            base = os.path.basename(arg)
            if base == "pytest" and "/" in arg:
                # A pytest console script invoked through its interpreter,
                # e.g. .venv/bin/python .venv/bin/pytest tests/. The path
                # separator is what distinguishes it from a module name.
                return "suite"
            if not arg.endswith(SCRIPT_SUFFIX):
                # Not a script path, so it is an option's argument or a
                # runner's own: `-W ignore`, `-X dev`, `-o out.prof`.
                # Stepping over it cannot skip a match, because every name
                # in SCRIPTS ends in SCRIPT_SUFFIX; reading it as the
                # script is what hid a running solver from the preflight.
                i += 1
                continue
            # The first `.py` argument is the script, and it alone decides.
            # If it is not one of ours, this python is running something
            # else and the answer is None. The walk stops here rather than
            # looking for one of our names further along argv: that would
            # be the "does the word appear anywhere" test this module
            # replaces.
            for kind, names in SCRIPTS.items():
                if base in names:
                    return kind
            if base in LIGHT:
                # Ours, and decided: it does not own the box. "light" is
                # in no group a caller gates on and is not in KINDS, so
                # this reads the same as None to every gate, and
                # differently to the completeness test.
                return "light"
            return None
        if arg == "-":
            # A lone dash means the program was read from stdin. Every
            # token after it is that program's own argument, so none of
            # them is a script path and there is nothing to identify.
            return None
        if arg in LONG_VALUE_FLAGS:
            i += 2
            continue
        if arg.startswith("--"):
            i += 1
            continue
        # A short cluster: one dash and one or more option letters. The
        # first letter that takes a value ends the cluster, taking either
        # the rest of the cluster or the next token as that value.
        step = 1
        for j in range(1, len(arg)):
            letter = arg[j]
            if letter == "c":
                # Everything after -c is a code string, never a script
                # path, so no token in it may be read as one.
                return None
            if letter == "m":
                # -m takes a MODULE name, never a path, so MODULES answers
                # here and the SCRIPTS basename lookup never sees it.
                # Whole-name match: `python -m pytest` is the suite and
                # `python -m pytest_cov_plugin` is not. A module MODULES
                # does not know is a runner, and a runner takes the real
                # script as its own argument (`-m cProfile scripts/x.py`
                # runs x.py), so the walk carries on rather than answering
                # None while a solver stands further along argv.
                mod = arg[j + 1:]
                if mod:
                    step = 1
                else:
                    mod = argv[i + 1] if i + 1 < len(argv) else ""
                    step = 2
                kind = MODULES.get(mod)
                if kind is not None:
                    return kind
                break
            if letter in VALUE_LETTERS:
                step = 1 if j + 1 < len(arg) else 2
                break
        i += step
    return None


class UnknownKind(ValueError):
    """`kinds` named something `classify` never returns, or named nothing.

    The filter below is a membership test, so an unreal name matches no
    row and the box reads quiet. One typo in FORGE_UNATTENDED_BUSY_KINDS
    turned the preflight for that kind off and still wrote
    `preflight_matches: 0` into the run record, which is a receipt
    saying the box was checked and quiet when it was neither.
    """


def check_kinds(kinds: Sequence[str]) -> tuple[str, ...]:
    """`kinds` as a tuple, or raise UnknownKind.

    An empty selection is refused for the same reason a misspelt one is:
    a busy check against no kinds answers quiet whatever the box is
    doing. `--kinds ,` parses to exactly that.
    """
    got = tuple(kinds)
    bad = sorted({k for k in got if k not in KINDS})
    if bad:
        raise UnknownKind(
            f"{', '.join(bad)} is not a process kind. "
            f"Known kinds: {', '.join(KINDS)}")
    if not got:
        raise UnknownKind(
            f"no kinds selected, which reads quiet against any box. "
            f"Known kinds: {', '.join(KINDS)}")
    return got


def busy(rows: Iterable[tuple[int, str]],
         kinds: Sequence[str] = HEAVY,
         exclude_pids: Iterable[int] = ()) -> list[tuple[int, str, str]]:
    """(pid, kind, cmd) for every row of one of `kinds`, minus `exclude_pids`.

    Raises UnknownKind when `kinds` names a kind this module never
    assigns. A caller that asked the wrong question gets an error, not
    the empty list that a wrong question always produces.
    """
    kinds = check_kinds(kinds)
    skip = set(exclude_pids)
    out: list[tuple[int, str, str]] = []
    for pid, cmd in rows:
        if pid in skip:
            continue
        kind = classify(cmd)
        if kind is not None and kind in kinds:
            out.append((pid, kind, cmd))
    return out


# ------------------------------------------------------------------ cli

def _cmd_busy(args: argparse.Namespace) -> int:
    # Before the process table is read, so that a misspelt --kinds is an
    # exit 2 whether or not `ps` answers. Exit 2 is what argparse itself
    # returns for a bad argument, and forge_unattended.sh reads anything
    # that is neither 0 nor 3 as a refusal.
    try:
        kinds = check_kinds(
            tuple(k for k in args.kinds.split(",") if k)
            if args.kinds else HEAVY)
    except UnknownKind as exc:
        print(f"--kinds: {exc}", file=sys.stderr)
        return 2

    if args.ps_file:
        try:
            with open(args.ps_file) as fh:
                rows: Optional[list[tuple[int, str]]] = read_ps(fh.read())
        except OSError:
            rows = None
    else:
        rows = ps_rows()
    if rows is None:
        print("process table unreadable", file=sys.stderr)
        return 3
    hits = busy(rows, kinds=kinds, exclude_pids=tuple(args.exclude_pid))
    if args.json:
        print(json.dumps([{"pid": p, "kind": k, "cmd": c}
                          for p, k, c in hits]))
    else:
        for pid, kind, cmd in hits:
            print(f"{pid}\t{kind}\t{cmd}")
    return 3 if hits else 0


def _cmd_classify(args: argparse.Namespace) -> int:
    print(classify(" ".join(args.cmd)) or "none")
    return 0


def _cmd_kinds(args: argparse.Namespace) -> int:
    """Print a group's kind names, comma separated.

    This is how a shell caller asks the table what owns the machine
    instead of writing the list into itself, where it would go stale the
    next time a script is added.
    """
    groups = {"heavy": HEAVY, "emulator": EMULATOR, "toolchain": TOOLCHAIN,
              "scheduler": SCHEDULERS, "all": KINDS}
    print(",".join(groups[args.group]))
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="proc_shape")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("busy", help="list heavy processes; exit 3 if any")
    b.add_argument("--kinds", default="",
                   help=f"comma separated, one or more of "
                        f"{','.join(KINDS)}; default {','.join(HEAVY)}. "
                        f"An unknown name exits 2.")
    b.add_argument("--exclude-pid", type=int, action="append", default=[])
    b.add_argument("--ps-file", default="",
                   help="read a saved `ps -axo pid=,command=` table")
    b.add_argument("--json", action="store_true")
    b.set_defaults(fn=_cmd_busy)

    c = sub.add_parser("classify", help="print the kind of one command")
    c.add_argument("cmd", nargs="+")
    c.set_defaults(fn=_cmd_classify)

    k = sub.add_parser("kinds", help="print a group's kind names")
    grp = k.add_mutually_exclusive_group()
    for name in ("heavy", "emulator", "toolchain", "scheduler", "all"):
        grp.add_argument(f"--{name}", dest="group", action="store_const",
                         const=name, help=f"the {name} group")
    k.set_defaults(group="heavy", fn=_cmd_kinds)

    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
