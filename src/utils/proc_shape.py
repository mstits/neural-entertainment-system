"""What a process IS, read from the shape of a real launch.

Three places in this tree decide "is the box busy" by asking whether a
word appears anywhere in `ps` output. That test cannot tell a solver from
a shell that quotes the solver's name. On 2026-09-08 it refused a quiet
box: `scripts/forge_unattended.sh --check` reported twelve busy
processes, and all twelve were one zsh whose command text carried
`go_explore_solve` inside a `ps | grep` line, split into twelve rows by a
line-by-line parse of a multi-line argv (record:
/Volumes/backup 2026/agent-scratch/forge-grant2-night-2026-09-08/run/
preflight_processes.txt rows 1 to 5, whose "pid" column reads
`export`, `:`, `import`, `try:`). On 2026-09-03 the same class killed
work: a kill loop matching `live_solve_show` killed sibling pytest runs
whose argv named `tests/test_live_solve_show.py`.

A launch has a shape, and the shape is what identifies it:

  * an interpreter whose argv[0] basename is python-like, followed by a
    script path whose basename is a script we know;
  * `python -m pytest`, or a `pytest` console script;
  * `cargo` or `rustc`.

A shell, a `grep`, a `pgrep`, a `caffeinate` or a `nohup` has none of
those shapes no matter what its arguments quote, so it is classified as
nothing. That is the whole point.

Two rules the callers depend on:

  * an unreadable process table is NOT a quiet box. `ps_rows` returns
    None, and every caller treats None as busy. Returning an empty list
    there would turn a broken `ps` into a green light.
  * a `ps` line that does not begin with a pid is a continuation of the
    previous row's command, not a new process. Joining it back is what
    turns twelve phantom processes into one shell.

Known limit: `classify` splits the command on whitespace, so a script
path containing a space would misparse. No launch path in this repo has
one; the shim tests and the run 7 cell launchers all use
`scripts/<name>.py` under a space-free checkout.

Stdlib only. Runs under /usr/bin/python3 as a script:

    python3 src/utils/proc_shape.py busy
    python3 src/utils/proc_shape.py classify -- python scripts/train_game.py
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

# The first non-flag argument after the interpreter, by basename. One
# name belongs to exactly one kind; a name in two sets would make the
# kind depend on dict order.
SCRIPTS = {
    "solver": {"go_explore_solve.py"},
    "trainer": {"train_game.py", "run_online_campaign.py"},
    "campaign": {"hazard_collect.py", "replay_sweep.py", "eval_game.py",
                 "soak_harness.py"},
    "driver": {"forge_grant_driver.py"},
    "engine": {"engine_driver.py"},
}
BUILD = {"cargo", "rustc"}

# The kinds that own the machine. `driver` and `engine` are schedulers:
# they wait for the box, they do not hold it, so a scheduler seeing
# another scheduler must not read the box as busy.
HEAVY = ("solver", "trainer", "campaign", "suite", "build")
KINDS = ("solver", "trainer", "campaign", "driver", "engine", "suite",
         "build")

# A row of `ps -axo pid=,command=`: leading pad, digits, one space, rest.
# Anything else is a continuation line of the row above it.
_ROW = re.compile(r"^\s*(\d+)\s(.*)$")


def read_ps(text: str) -> list[tuple[int, str]]:
    """Rows of `ps -axo pid=,command=` output, continuation lines rejoined.

    A process whose argv contains newlines (any `zsh -c` with a here-doc
    or an embedded script) prints across several lines. Only the first
    carries the pid; the rest are the same command continued. A parse
    that reads every line as a row invents processes and puts `export`
    or `try:` in the pid column, which is exactly what the 2026-09-08
    record shows.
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
    because none of them has an interpreter in argv[0].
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
        if arg == "-m":
            # -m takes a MODULE name, never a path. `python -m pytest` is
            # the suite; `python -m pytest_cov_plugin` is not, and this is
            # the only place a bare `pytest` token means the suite.
            mod = argv[i + 1] if i + 1 < len(argv) else ""
            return "suite" if mod == "pytest" else None
        if arg == "-c":
            # Everything after -c is a code string, never a script path,
            # so no token in it may be read as one.
            return None
        if arg.startswith("-"):
            i += 1
            continue
        # The first non-flag argument is the script path, and it decides.
        # If it is not one of ours, this python is running something else
        # and the answer is None rather than a guess.
        base = os.path.basename(arg)
        if base == "pytest" and "/" in arg:
            # A pytest console script invoked through its interpreter,
            # e.g. .venv/bin/python .venv/bin/pytest tests/. The path
            # separator is what distinguishes it from a module name.
            return "suite"
        for kind, names in SCRIPTS.items():
            if base in names:
                return kind
        return None
    return None


def busy(rows: Iterable[tuple[int, str]],
         kinds: Sequence[str] = HEAVY,
         exclude_pids: Iterable[int] = ()) -> list[tuple[int, str, str]]:
    """(pid, kind, cmd) for every row of one of `kinds`, minus `exclude_pids`."""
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
    kinds = tuple(k for k in args.kinds.split(",") if k) if args.kinds \
        else HEAVY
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


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="proc_shape")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("busy", help="list heavy processes; exit 3 if any")
    b.add_argument("--kinds", default="",
                   help=f"comma separated, default {','.join(HEAVY)}")
    b.add_argument("--exclude-pid", type=int, action="append", default=[])
    b.add_argument("--ps-file", default="",
                   help="read a saved `ps -axo pid=,command=` table")
    b.add_argument("--json", action="store_true")
    b.set_defaults(fn=_cmd_busy)

    c = sub.add_parser("classify", help="print the kind of one command")
    c.add_argument("cmd", nargs="+")
    c.set_defaults(fn=_cmd_classify)

    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
