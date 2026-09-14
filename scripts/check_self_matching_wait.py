#!/usr/bin/env python3
"""Refuse `make test` when a script waits on the process table with a
pattern the waiter itself carries.

The shape, as it fired twice in two days (MISTAKES.md, 2026-09-08 on
forge_unattended.sh and 2026-09-09 on an agent's inline wait): a loop
polls `pgrep -f <word>` or `ps | grep <word>` until the word is gone,
and the word never goes, because the loop's own shell, or the grep in
its own pipeline, or a monitor shell that quotes the loop, has the word
on its command line. The waiter reads a quiet box as busy for as long
as it runs. The 2026-09-08 fix bracketed one character of the pattern
in one script; the tally counted that entry and had no view of the
other files still carrying the shape. This scan is that view, and it
runs before pytest does.

What counts. A `while` or `until` loop (shell) or a `while` statement
(python) is a wait loop; nothing here asks whether it sleeps, because
a loop that polls the table without sleeping has the same defect,
faster. Inside one, these three are findings:

  pgrep -f <literal>        the literal carries no `[x]` bracket, so a
                            shell quoting the loop matches it
  ps ... | grep <pattern>   the grep matches its own argv unless the
                            pipeline also runs `grep -v grep` or the
                            pattern brackets one character
  ps (python) plus a bare   `"<literal>" in cmd` over ps rows inside
  substring test            the same loop, the 2026-09-08 read of a
                            monitor shell as twelve solvers

Bracketing one character (`[g]o_explore_solve`) is the accepted spelling
because the regex still matches the real process and no longer matches
any argv that spells the pattern out. The mechanism built for this,
`src/utils/box_lock.py wait` and `src/utils/proc_shape.py busy`, is what
a new wait should reach for instead.

Only the top level of scripts/ is scanned (`scripts/*.sh`,
`scripts/*.py`), the set `make` and the launch scripts run. Shell
comments and heredoc bodies are blanked before the loop parse, so a
comment that names the incident, and the python this tree embeds in
heredocs, are neither findings nor loop openers. Exit 1 with one line
per finding, `path:line: SELF-MATCHING-WAIT ...`; exit 0 with the count
of scripts scanned; exit 2 when there is nothing to scan, which is a
broken checkout and not a clean one.

    .venv/bin/python scripts/check_self_matching_wait.py
    .venv/bin/python scripts/check_self_matching_wait.py --repo /path/to/copy
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import shlex
import sys
from pathlib import Path
from typing import NamedTuple

REPO = Path(__file__).resolve().parent.parent
CODE = "SELF-MATCHING-WAIT"
FIX = ("bracket one character of the pattern, or wait on a pid file, "
       "`box_lock.py wait`, or `proc_shape.py busy`")

# pgrep flags that consume the next token, so the token after them is
# not the pattern.
PGREP_VALUE_FLAGS = {"-d", "-g", "-G", "-P", "-s", "-t", "-u", "-U", "-F"}
# grep flags that consume the next token.
GREP_VALUE_FLAGS = {"-e", "-f", "-m", "-A", "-B", "-C", "-d", "-D",
                    "--regexp", "--file"}
HEREDOC = re.compile(r"(?<!<)<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
# A loop keyword only counts at the start of a statement, so an echo of
# the word "done" is not a closer.
LOOP_WORD = re.compile(
    r"(?:^|;|&&|\|\||\bdo\b|\bthen\b|\belse\b|\{|\(|!)\s*"
    r"(while|until|for|select|done)\b")
PS_PIPE = re.compile(
    r"(?:^|[;&|(!]|\bdo\b|\bthen\b|\bif\b|\bwhile\b|\buntil\b)\s*ps\b")
BRACKET = re.compile(r"\[[^\]]\]")
PY_PROCESS_CALLS = {"run", "Popen", "check_output", "check_call", "call",
                    "system", "popen", "getoutput", "getstatusoutput"}
# Words that can stand before the first command of a statement.
LEADERS = {"while", "until", "if", "elif", "do", "then", "else", "!", "time"}


class Finding(NamedTuple):
    path: str
    line: int
    loop_line: int
    message: str

    def render(self) -> str:
        return (f"{self.path}:{self.line}: {CODE} {self.message} "
                f"inside the wait loop opened at line {self.loop_line}; {FIX}")


def _bracketed(pattern: str) -> bool:
    return BRACKET.search(pattern) is not None


def _literal(token: str) -> bool:
    return "$" not in token and "`" not in token


def _unquote(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "'\"":
        return token[1:-1]
    return token


def _is_cmd(token: str, name: str) -> bool:
    """`pgrep`, `/usr/bin/pgrep`, `$(pgrep`, `n=$(pgrep` all name the
    command; `mypgrep` does not."""
    return re.fullmatch(r"(?:.*[/($`=])?" + re.escape(name), token) is not None


def _split(text: str) -> list[str]:
    try:
        return shlex.split(text, posix=True)
    except ValueError:
        return text.split()


# ----------------------------------------------------------------- shell


def blank_shell_noise(text: str) -> list[str]:
    """The script's lines with heredoc bodies and comments replaced by
    empty strings, so line numbers survive and neither can open a loop
    or hold a finding."""
    out: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.lstrip()
        if stripped.startswith("#"):
            out.append("")
            i += 1
            continue
        line = re.sub(r"\s#.*$", "", line)
        out.append(line)
        m = HEREDOC.search(line)
        i += 1
        if not m:
            continue
        tag = m.group(2)
        while i < len(lines) and lines[i].strip() != tag:
            out.append("")
            i += 1
        if i < len(lines):
            out.append("")
            i += 1
    return out


def shell_loops(lines: list[str]) -> list[tuple[int, int]]:
    """(opener line, closer line), 1-based, for every while and until
    loop, innermost included, matched by statement-start keywords."""
    stack: list[tuple[str, int]] = []
    loops: list[tuple[int, int]] = []
    for n, line in enumerate(lines, 1):
        for m in LOOP_WORD.finditer(line):
            word = m.group(1)
            if word == "done":
                if stack:
                    kind, start = stack.pop()
                    if kind in ("while", "until"):
                        loops.append((start, n))
            else:
                stack.append((word, n))
    for kind, start in stack:
        if kind in ("while", "until"):
            loops.append((start, len(lines)))
    return sorted(loops)


def _pgrep_pattern(tokens: list[str], at: int) -> tuple[bool, str | None]:
    """(uses -f, pattern) for the pgrep whose name sits at tokens[at]."""
    full = False
    j = at + 1
    while j < len(tokens):
        tok = tokens[j]
        if tok == "--":
            j += 1
            break
        if not tok.startswith("-"):
            break
        if tok in PGREP_VALUE_FLAGS:
            j += 2
            continue
        if tok.startswith("--"):
            full = full or tok == "--full"
        elif "f" in tok[1:]:
            full = True
        j += 1
    pattern = tokens[j] if j < len(tokens) else None
    return full, pattern


def _grep_pattern(tokens: list[str], at: int) -> tuple[bool, str | None]:
    """(inverts a grep, pattern) for the grep at tokens[at]. `grep -v
    grep` is the pipeline's own exemption and reads as (True, "grep")."""
    invert = False
    pattern = None
    j = at + 1
    while j < len(tokens):
        tok = tokens[j]
        if tok == "--":
            j += 1
            break
        if not tok.startswith("-"):
            break
        if tok in GREP_VALUE_FLAGS:
            if tok in ("-e", "--regexp") and j + 1 < len(tokens):
                pattern = tokens[j + 1]
            j += 2
            continue
        if tok.startswith("--"):
            invert = invert or tok == "--invert-match"
        elif "v" in tok[1:]:
            invert = True
        j += 1
    if pattern is None and j < len(tokens):
        pattern = tokens[j]
    return invert, pattern


def _segments(tokens: list[str]) -> list[list[str]]:
    segs: list[list[str]] = [[]]
    for tok in tokens:
        if tok == "|":
            segs.append([])
        elif tok.startswith("|") and not tok.startswith("||"):
            segs.append([tok[1:]] if tok[1:] else [])
        else:
            segs[-1].append(tok)
    return segs


def line_findings(text: str) -> list[str]:
    """Messages for the self-matching waits in one line of shell, or
    one shell string a python script hands to a subprocess."""
    out: list[str] = []
    raw = _split(text)
    tokens = [_unquote(t) for t in raw]
    for i, tok in enumerate(tokens):
        if not _is_cmd(tok, "pgrep"):
            continue
        full, pattern = _pgrep_pattern(tokens, i)
        if not full or pattern is None:
            continue
        if not _literal(pattern) or _bracketed(pattern):
            continue
        out.append(f"pgrep -f {pattern!r}, a bare literal any shell "
                   f"quoting this loop carries on its own command line,")
    for stmt in re.split(r";|&&|\|\|", text):
        if not PS_PIPE.search(stmt) or "|" not in stmt:
            continue
        segs = _segments([_unquote(t) for t in _split(stmt)])
        head = segs[0] if segs else []
        while head and head[0] in LEADERS:
            head = head[1:]
        if not head or not _is_cmd(head[0], "ps"):
            continue
        greps = [(k, s) for k, s in enumerate(segs[1:], 1)
                 if s and any(_is_cmd(s[0], g) for g in ("grep", "egrep", "fgrep"))]
        if not greps:
            continue
        exempt = False
        pattern = None
        for _, seg in greps:
            invert, pat = _grep_pattern(seg, 0)
            if invert and pat == "grep":
                exempt = True
            elif pattern is None:
                pattern = pat
        if exempt or pattern is None or _bracketed(pattern):
            continue
        out.append(f"ps piped to grep {pattern!r}, which matches the grep's "
                   f"own argv,")
    return out


def shell_findings(path: str, text: str) -> list[Finding]:
    lines = blank_shell_noise(text)
    loops = shell_loops(lines)
    seen: set[tuple[int, str]] = set()
    out: list[Finding] = []
    for start, end in loops:
        for n in range(start, end + 1):
            for msg in line_findings(lines[n - 1]):
                if (n, msg) in seen:
                    continue
                seen.add((n, msg))
                out.append(Finding(path, n, start, msg))
    return out


# ---------------------------------------------------------------- python


def _call_name(call: ast.Call) -> str:
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return ""


def _string_args(call: ast.Call) -> list[str]:
    """Every string constant in the call's arguments, in source order,
    so `["pgrep", "-f", "x"]` and `"pgrep -f x"` both read as the
    command line they become."""
    out: list[str] = []
    for node in list(call.args) + [kw.value for kw in call.keywords]:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                out.append(sub.value)
    return out


def python_findings(path: str, text: str) -> list[Finding]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    out: list[Finding] = []
    seen: set[tuple[int, str]] = set()
    for loop in ast.walk(tree):
        if not isinstance(loop, ast.While):
            continue
        body = [n for stmt in loop.body + loop.orelse for n in ast.walk(stmt)]
        body += list(ast.walk(loop.test))
        calls = [n for n in body if isinstance(n, ast.Call)]
        ps_call = None
        for call in calls:
            if _call_name(call) not in PY_PROCESS_CALLS:
                continue
            args = _string_args(call)
            if not args:
                continue
            first = args[0].split()[0] if args[0].split() else ""
            if _is_cmd(first, "ps") and ps_call is None:
                ps_call = call
            # The list form is one command line; a string form, alone
            # or as the argument of `bash -c`, is a shell line of its own.
            texts = [" ".join(shlex.quote(a) if " " in a else a for a in args)]
            texts += [a for a in args if " " in a]
            msgs: list[str] = []
            for text in texts:
                msgs += [m for m in line_findings(text) if m not in msgs]
            for msg in msgs:
                key = (call.lineno, msg)
                if key not in seen:
                    seen.add(key)
                    out.append(Finding(path, call.lineno, loop.lineno, msg))
        if ps_call is None:
            continue
        for node in body:
            if not isinstance(node, ast.Compare):
                continue
            if not any(isinstance(op, ast.In) for op in node.ops):
                continue
            left = node.left
            if not (isinstance(left, ast.Constant) and isinstance(left.value, str)):
                continue
            msg = (f"{left.value!r} tested as a bare substring of ps rows, "
                   f"which any shell quoting the word also carries,")
            key = (node.lineno, msg)
            if key not in seen:
                seen.add(key)
                out.append(Finding(path, node.lineno, loop.lineno, msg))
    return sorted(out, key=lambda f: (f.line, f.message))


# ------------------------------------------------------------------ main


def script_paths(repo: Path) -> list[Path]:
    scripts = repo / "scripts"
    return sorted(p for p in scripts.glob("*.sh") if p.is_file()) + \
        sorted(p for p in scripts.glob("*.py") if p.is_file())


def scan(repo: Path) -> tuple[int, list[Finding]]:
    """(scripts scanned, findings) over scripts/*.sh and scripts/*.py."""
    findings: list[Finding] = []
    paths = script_paths(repo)
    for p in paths:
        rel = p.relative_to(repo).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        if p.suffix == ".sh":
            findings.extend(shell_findings(rel, text))
        else:
            findings.extend(python_findings(rel, text))
    return len(paths), sorted(findings, key=lambda f: (f.path, f.line))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=REPO,
                    help="tree whose scripts/ is scanned (default: this repo)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    scanned, findings = scan(args.repo)
    if scanned == 0:
        print(f"check_self_matching_wait: nothing under {args.repo / 'scripts'} "
              f"to scan", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"scanned": scanned,
                          "findings": [f._asdict() for f in findings]},
                         indent=2))
    elif findings:
        for f in findings:
            print(f.render(), file=sys.stderr)
        print(f"{len(findings)} self-matching wait(s) in {scanned} scripts "
              f"under {args.repo / 'scripts'}", file=sys.stderr)
    else:
        print(f"OK: {scanned} scripts under {args.repo / 'scripts'} carry no "
              f"self-matching wait")
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
