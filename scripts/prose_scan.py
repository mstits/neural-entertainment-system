#!/usr/bin/env python3
"""Scan prose for the long dash characters and the attribution words.

Four modes: the added lines and commit messages of a commit range, the
staged diff, whole files under a set of paths, or one text file that is
not in git yet. Exit 0 when clean, 1 when there are findings, 2 on a
usage error, a git failure, or a scan that could not read what it was
told to read, so a gate can never read a failure to scan as a clean tree.

Three things that property costs, each one a defect this file has had:

* The diff is asked for with --text --no-textconv, because a committed
  `.gitattributes` line as short as `*.md -diff` otherwise makes git
  answer `Binary files a/x and b/x differ` and hand the scanner nothing.
  Whether a file is binary is then decided here, from a NUL byte in the
  section's own added text, the same test read_text_file() applies to a
  file on disk. Repo data cannot switch the scan off for a path.
* --paths names paths that must exist. A typo, or a tree that has gone
  away, is a failure to scan and exits 2; so does a --paths run that
  reached no file at all. A commit range with nothing in it is different
  and stays clean: there the emptiness is the answer.
* --exemptions prints the table and does nothing else, so it may not be
  passed beside a mode. Argparse rejects the pair rather than letting the
  table stand in for the scan the caller asked for.

This replaces the `grep -cP` and `grep -rnP` lines the receipts carry.
Under the shell an agent's tool actually runs, `grep` is /usr/bin/grep
(BSD grep, GNU compatible, 2.6.0-FreeBSD): `-P` is an invalid option, so
those lines print a usage block on stderr, nothing on stdout, and exit 2,
which a receipt reading only stdout records as a count of zero.

Run: /usr/bin/python3 scripts/prose_scan.py --repo . --range A..B
     /usr/bin/python3 scripts/prose_scan.py --repo . --staged
     /usr/bin/python3 scripts/prose_scan.py --paths docs/receipts
     /usr/bin/python3 scripts/prose_scan.py --text draft.md
     /usr/bin/python3 scripts/prose_scan.py --exemptions
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path

# The house rule names the em dash and the en dash. Unicode carries several
# more code points that render as one of those two, and a keyboard layout, a
# paste, or an autocorrect puts them in prose without anyone choosing them, so
# a class of exactly two code points reads clean on text that shows a dash.
#
# The line drawn here: every code point whose Unicode name contains DASH, plus
# U+2015 HORIZONTAL BAR, which is the em dash lookalike with a name that does
# not say so. Deliberately out: the hyphens (U+2010, U+2011, U+FF0D FULLWIDTH
# HYPHEN-MINUS, U+2E17 DOUBLE OBLIQUE HYPHEN) and U+2212 MINUS SIGN, which is
# an arithmetic operator with an honest use in prose about numbers.
#
# Written as code points so this file carries none of the characters in its
# own bytes.
DASH_POINTS = (
    0x2012,  # FIGURE DASH
    0x2013,  # EN DASH
    0x2014,  # EM DASH
    0x2015,  # HORIZONTAL BAR
    0x2E3A,  # TWO-EM DASH
    0x2E3B,  # THREE-EM DASH
    0x301C,  # WAVE DASH
    0x3030,  # WAVY DASH
    0xFE31,  # PRESENTATION FORM FOR VERTICAL EM DASH
    0xFE32,  # PRESENTATION FORM FOR VERTICAL EN DASH
    0xFE58,  # SMALL EM DASH
)
DASH = "".join(chr(point) for point in DASH_POINTS)
DASH_RE = re.compile("[" + DASH + "]")
DASH_NAME = {chr(point): "U+%04X" % point for point in DASH_POINTS}

# The four phrases the global rule lists, as whole words, case insensitive,
# plus the robot emoji. Word boundaries are what keep "fail" from matching,
# which is the substring false positive the rule itself calls out.
#
# One carve-out, and only one: the instruction file every repo carries is
# named CLAUDE.md, so that token is a PATH and naming it is not attributing
# authorship. Without the lookahead no file may refer to the rules file by
# name, which is a finding on every honest reference and none on a real
# attribution the reference is usually explaining. The carve-out is the exact
# filename; "Claude" anywhere else still reports.
ATTRIB_RE = re.compile(
    r"\b(?:(?<!\.)claude(?!\.md\b)(?!/)|anthropic|co-authored|generated with)\b|\U0001f916",
# The tool's name is a path in two places and an attribution everywhere else: the
# rules file CLAUDE.md, and the .claude/ directory that holds skills, projects and
# settings (.claude/skills/x, ~/.claude/projects/y). Both are carved out by shape;
# the bare word, and the word as an author, still report.
    re.IGNORECASE,
)

# Both ledgers write an entry heading as date, separator, title. Group 1 is
# the separator itself, and only that span is exempt.
LEDGER_HEADING_RE = re.compile(
    r"^## (?:\d{4}-\d{2}-\d{2}|\(recurring[^)]*\))\s+(\u2014)\s+"
)

HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

# What git prints instead of a hunk when it has decided a file is binary.
# With --text on the command line this should never appear; if it does, a
# file the scan was told to read was withheld from it, and that is an error
# rather than a clean section.
WITHHELD_RE = re.compile(r"^Binary files .* differ$")

# The diff both git modes ask for. --text overrides a `-diff` attribute, so a
# committed .gitattributes line cannot make git answer with a one line binary
# notice in place of the content; --no-textconv keeps a configured filter from
# rewriting what is scanned. Whether a file is really binary is then decided
# from its own bytes in added_lines().
DIFF_ARGS = ["diff", "--unified=0", "--no-color", "--text", "--no-textconv"]

WHOLE_FILE = "whole-file"
HEADING_SEPARATOR = "ledger-heading-separator"
EMBEDDED_DIFF = "embedded-diff-context"

# (glob, rule, reason). A path needing an exemption gets a row with a reason,
# never a flag on the command line. A glob with no slash matches a basename at
# any depth; a glob ending in /** matches a whole subtree.
EXEMPT = (
    ("scripts/prose_scan.py", WHOLE_FILE,
     "the scanner spells out the patterns and finding labels it looks for"),
    ("tests/test_prose_scan.py", WHOLE_FILE,
     "the fixtures must contain exactly what the scanner is meant to find"),
    ("MISTAKES.md", HEADING_SEPARATOR,
     "an entry heading separates date from title with the character, and "
     "scripts/mistakes_tally.py parses that form; the rest of the heading and "
     "every body line stay in scope"),
    (".claude/skills/**", WHOLE_FILE,
     "skill text that names the tool it runs in is documentation of that "
     "tool, not authorship attribution"),
    ("automation/pair/packets/*/inputs/**", WHOLE_FILE,
     "a verbatim slice of a named commit, pinned by the packet's inputs "
     "MANIFEST.json sha256, quotes pre-existing text rather than writing it; "
     "the slice must stay byte-identical to what the model is handed"),
    ("*.diff", EMBEDDED_DIFF,
     "in range and staged mode an added line inside a stored diff whose own "
     "first character is a space or a minus quotes pre-existing text rather "
     "than writing it"),
    ("*.patch", EMBEDDED_DIFF,
     "same as *.diff: a quoted context or removal line was not written by the "
     "commit that stored the patch"),
)


class GitError(Exception):
    """A git command that a mode depends on did not return 0."""


class ScanError(Exception):
    """Something the scan was told to read could not be read.

    A missing path, a --paths run that reached no file, a diff section git
    withheld. Every one of them exits 2, because the alternative is a scan
    that read nothing and reports a clean tree.
    """


class Counters:
    """Everything the summary line reports."""

    def __init__(self):
        self.lines = 0
        self.exempt_lines = 0
        self.exempt_files = 0
        self.binary_files = 0


def glob_match(relpath, pattern):
    """True when a repo relative posix path is covered by an EXEMPT glob."""
    if pattern.endswith("/**"):
        prefix = pattern[:-3]
        return relpath == prefix or relpath.startswith(prefix + "/")
    if "/" in pattern:
        return fnmatch.fnmatchcase(relpath, pattern)
    return fnmatch.fnmatchcase(relpath.rsplit("/", 1)[-1], pattern)


def rules_for(relpath):
    """The exemption rules that apply to one path, in table order."""
    return tuple(rule for glob, rule, _ in EXEMPT if glob_match(relpath, glob))


def excerpt(text, width=120):
    """The line as the report shows it, each dash named rather than printed."""
    shown = DASH_RE.sub(lambda m: DASH_NAME[m.group(0)], text.strip())
    if len(shown) > width:
        shown = shown[: width - 3] + "..."
    return shown


def scan_line(text, rules, mode):
    """Return (kinds, exempt) for one line under its path's exemption rules."""
    if EMBEDDED_DIFF in rules and mode in ("range", "staged"):
        if text[:1] in (" ", "-"):
            return (), True
    scanned = text
    if HEADING_SEPARATOR in rules:
        match = LEDGER_HEADING_RE.match(text)
        if match:
            start, end = match.span(1)
            scanned = text[:start] + " " * (end - start) + text[end:]
    kinds = []
    if DASH_RE.search(scanned):
        kinds.append(("DASH", excerpt(scanned)))
    if ATTRIB_RE.search(scanned):
        kinds.append(("ATTRIB", excerpt(scanned)))
    return tuple(kinds), False


def git(repo, args):
    """Run one git command in repo, raising GitError on any non zero exit."""
    cmd = ["git", "-C", str(repo)] + list(args)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise GitError(
            "prose_scan: git failed (exit %d): %s\n%s"
            % (
                proc.returncode,
                " ".join(cmd),
                proc.stderr.decode("utf-8", "replace").strip(),
            )
        )
    return proc.stdout.decode("utf-8", "replace")


def diff_path(target):
    """The b side path of a unified diff header, or None for /dev/null."""
    target = target.strip()
    if target == "/dev/null":
        return None
    if target.startswith('"') and target.endswith('"'):
        target = target[1:-1]
    if target[:2] in ("a/", "b/"):
        target = target[2:]
    return target


def added_lines(diff_text, counters=None):
    """Yield (relpath, lineno, text) for each added line of a unified diff.

    Headers are only recognised outside a hunk, so an added line whose own
    text starts with +++ or --- is content, not a header. A rename only
    section carries no hunk and so contributes nothing.

    Added lines are held per file section rather than yielded as they are
    read, because whether the file is binary is a property of the section
    and not of one line. A section carrying a NUL byte is binary: its lines
    are dropped and it is counted, which is the test read_text_file()
    applies to a file on disk. Nothing else drops a section, and in
    particular a `.gitattributes` line cannot, since the caller asks git for
    --text; a section git withheld anyway raises ScanError.
    """
    section = []
    path = None
    lineno = 0
    in_hunk = False
    pending_header = False
    withheld = []

    def flush():
        rows, section[:] = list(section), []
        if not rows:
            return ()
        if any("\0" in text for _, _, text in rows):
            if counters is not None:
                counters.binary_files += 1
            return ()
        return rows

    for raw in diff_text.split("\n"):
        if raw.startswith("diff --git "):
            for row in flush():
                yield row
            path, in_hunk, pending_header = None, False, False
            continue
        if not in_hunk and WITHHELD_RE.match(raw):
            withheld.append(raw)
            continue
        if not in_hunk and raw.startswith("--- "):
            pending_header = True
            continue
        if pending_header and raw.startswith("+++ "):
            path = diff_path(raw[4:])
            pending_header = False
            continue
        pending_header = False
        if not in_hunk or raw.startswith("@@"):
            match = HUNK_RE.match(raw)
            if match:
                lineno = int(match.group(1))
                in_hunk = True
                continue
        if in_hunk and path and is_added(raw):
            section.append((path, lineno, raw[1:]))
            lineno += 1
    for row in flush():
        yield row
    if withheld:
        raise ScanError(
            "git withheld %d file section(s) from a --text diff, so they "
            "were never scanned: %s" % (len(withheld), "; ".join(withheld))
        )


def is_added(raw):
    """True for a diff body line the commit adds, false for everything else."""
    return raw.startswith("+")


def message_lines(repo, rng):
    """Yield (sha7, lineno, text) for every line of every message in a range."""
    out = git(repo, ["log", "--format=%H%x00%B%x00", rng])
    parts = out.split("\0")
    for index in range(0, len(parts) - 1, 2):
        sha = parts[index].strip()
        if not sha:
            continue
        for number, line in enumerate(parts[index + 1].split("\n"), 1):
            yield sha[:7], number, line


def scan_added(items, counters, mode, prefix=""):
    """Scan (path, lineno, text) triples, honouring per path exemptions."""
    findings = []
    seen_exempt = set()
    for relpath, lineno, text in items:
        rules = rules_for(relpath)
        if WHOLE_FILE in rules:
            counters.exempt_lines += 1
            if relpath not in seen_exempt:
                seen_exempt.add(relpath)
                counters.exempt_files += 1
            continue
        counters.lines += 1
        kinds, exempt = scan_line(text, rules, mode)
        if exempt:
            counters.exempt_lines += 1
        for kind, shown in kinds:
            findings.append(("%s%s:%d" % (prefix, relpath, lineno), kind, shown))
    return findings


def read_text_file(path, counters):
    """The text of one file, or None when it is binary (and then counted)."""
    data = path.read_bytes()
    if b"\0" in data[:8192]:
        counters.binary_files += 1
        return None
    return data.decode("utf-8", "replace")


def walk_paths(paths, root, counters):
    """Yield (relpath, text) for every text file under the given paths."""
    for given in paths:
        given = Path(given)
        if not given.exists():
            raise ScanError("no such path to scan: %s" % given)
        if given.is_file():
            candidates = [given]
        else:
            candidates = sorted(p for p in given.rglob("*") if p.is_file())
        for path in candidates:
            if ".git" in path.parts:
                continue
            try:
                relpath = path.resolve().relative_to(root).as_posix()
            except ValueError:
                relpath = path.as_posix()
            text = read_text_file(path, counters)
            if text is not None:
                yield relpath, text


def scan_whole_files(items, counters, mode):
    """Scan whole file contents, skipping a file a whole file rule exempts."""
    findings = []
    for relpath, text in items:
        rules = rules_for(relpath)
        if WHOLE_FILE in rules:
            counters.exempt_files += 1
            continue
        numbered = ((relpath, n, line) for n, line in enumerate(text.split("\n"), 1))
        findings.extend(scan_added(numbered, counters, mode))
    return findings


def print_exemptions(stream):
    """Print the exemption table, one row per line, reason included."""
    for glob, rule, reason in EXEMPT:
        stream.write("%-26s %-24s %s\n" % (glob, rule, reason))


def emit(findings, counters, as_json, out=None, err=None):
    """Write findings to stdout and the summary to stderr."""
    out = sys.stdout if out is None else out
    err = sys.stderr if err is None else err
    if as_json:
        rows = [
            {"location": loc, "kind": kind, "excerpt": shown}
            for loc, kind, shown in findings
        ]
        out.write(json.dumps(rows, indent=2) + "\n")
    else:
        for loc, kind, shown in findings:
            out.write("%s: %s %s\n" % (loc, kind, shown))
    err.write(
        "%d findings, %d lines scanned, %d exempt lines, %d exempt files, "
        "%d binary files skipped\n"
        % (
            len(findings),
            counters.lines,
            counters.exempt_lines,
            counters.exempt_files,
            counters.binary_files,
        )
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="prose_scan.py",
        description="Scan added lines, messages or files for dashes and "
        "attribution words.",
    )
    parser.add_argument("--repo", default=".", help="repo root (default: .)")
    # --exemptions belongs in the mode group because it is a mode: it prints
    # the table and scans nothing. Outside the group it silently won every
    # command line it appeared on, so a caller who asked for a range got the
    # table and exit 0 without a single line scanned.
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--range", dest="rng", metavar="A..B")
    group.add_argument("--staged", action="store_true")
    group.add_argument("--paths", nargs="+", metavar="P")
    group.add_argument("--text", metavar="FILE")
    group.add_argument("--exemptions", action="store_true")
    parser.add_argument("--no-messages", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.exemptions:
        print_exemptions(sys.stdout)
        return 0
    if not (args.rng or args.staged or args.paths or args.text):
        parser.error("one of --range, --staged, --paths or --text is required")
    root = Path(args.repo).resolve()
    counters = Counters()
    findings = []
    try:
        if args.rng:
            diff = git(root, DIFF_ARGS + [args.rng])
            findings += scan_added(added_lines(diff, counters), counters, "range")
            if not args.no_messages:
                for sha, number, text in message_lines(root, args.rng):
                    counters.lines += 1
                    kinds, _ = scan_line(text, (), "message")
                    for kind, shown in kinds:
                        findings.append(
                            ("%s:msg:%d" % (sha, number), kind, shown)
                        )
        elif args.staged:
            diff = git(root, DIFF_ARGS + ["--cached"])
            findings += scan_added(added_lines(diff, counters), counters, "staged")
        elif args.paths:
            findings += scan_whole_files(
                walk_paths(args.paths, root, counters), counters, "paths"
            )
            if not (
                counters.lines or counters.exempt_files or counters.binary_files
            ):
                raise ScanError(
                    "--paths reached no file under: %s" % " ".join(args.paths)
                )
        else:
            target = Path(args.text)
            text = read_text_file(target, counters)
            items = () if text is None else [(target.as_posix(), text)]
            findings += scan_whole_files(items, counters, "text")
    except GitError as exc:
        sys.stderr.write(str(exc) + "\n")
        return 2
    except ScanError as exc:
        sys.stderr.write("prose_scan: %s\n" % exc)
        return 2
    except OSError as exc:
        sys.stderr.write("prose_scan: %s\n" % exc)
        return 2
    emit(findings, counters, args.json)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
