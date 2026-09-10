"""Tests for scripts/prose_scan.py.

Twelve tests, one per behaviour the scanner is relied on for, and one check
of the tree it runs over. Each docstring names the corruption it catches,
and the corruption is one the assertions below it distinguish: a scanner
that stops doing that one thing fails this test and no other.

Every fixture repo is built with GIT_CONFIG_GLOBAL=/dev/null,
GIT_CONFIG_NOSYSTEM=1 and a HOME under tmp_path, with the author and
committer identity passed through the environment, so no git command a test
runs can read or write a real config file.

This file is exempt from the scan by path (EXEMPT row 2): its fixtures have
to contain exactly the strings the scanner is meant to find.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import prose_scan  # noqa: E402

EM = "\u2014"
EN = "\u2013"
TRAILER = "Co-authored-by: A Person <person@example.invalid>"


def _env(home):
    """A git environment that cannot reach any real config file."""
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Prose Scan Fixture",
        "GIT_AUTHOR_EMAIL": "fixture@example.invalid",
        "GIT_COMMITTER_NAME": "Prose Scan Fixture",
        "GIT_COMMITTER_EMAIL": "fixture@example.invalid",
        "GIT_TERMINAL_PROMPT": "0",
    }


def _git(repo, *args):
    proc = subprocess.run(
        ["git", "-C", str(repo)] + list(args),
        env=_env(Path(repo).parent),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


@pytest.fixture
def repo(tmp_path):
    """An empty git repo isolated from every real config file."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    return root


def _write(repo, relpath, text):
    path = repo / relpath
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _commit(repo, message):
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "--no-gpg-sign", "-m", message)
    return _git(repo, "rev-parse", "HEAD").strip()


def _scan(capsys, *argv):
    """Run the scanner in process and return (exit code, stdout lines, err)."""
    code = prose_scan.main(list(argv))
    captured = capsys.readouterr()
    return code, [line for line in captured.out.split("\n") if line], captured.err


def _range(capsys, repo, first, second, *extra):
    return _scan(
        capsys,
        "--repo",
        str(repo),
        "--range",
        "%s..%s" % (first, second),
        *extra
    )


def test_an_added_em_dash_is_found_and_a_context_dash_is_not(repo, capsys):
    """Catches: is_added() widened to take every diff body line, which reports
    a dash on a line the range removed or never touched.

    Under --unified=0 a pre-existing dash line is not in the diff at all, so
    the widened predicate is caught by the removal step at the end.
    """
    _write(repo, "notes.md", "the ledger says %s here\n" % EM)
    first = _commit(repo, "seed a line that already carries a dash")
    _write(repo, "notes.md", "the ledger says %s here\na plain line\n" % EM)
    second = _commit(repo, "add one clean line beside it")
    code, out, _ = _range(capsys, repo, first, second, "--no-messages")
    assert code == 0
    assert out == []

    _write(
        repo,
        "notes.md",
        "the ledger says %s here\na plain line\nand a %s here\n" % (EM, EM),
    )
    third = _commit(repo, "add a line that carries a dash")
    code, out, _ = _range(capsys, repo, second, third, "--no-messages")
    assert code == 1
    assert out == ["notes.md:3: DASH and a U+2014 here"]

    _write(repo, "notes.md", "a plain line\nand a %s here\n" % EM)
    fourth = _commit(repo, "remove the seeded dash line")
    code, out, _ = _range(capsys, repo, third, fourth, "--no-messages")
    assert code == 0
    assert out == []


def test_an_en_dash_is_found(repo, capsys):
    """Catches: DASH holding only the em dash, which lets an en dash through."""
    _write(repo, "notes.md", "base\n")
    first = _commit(repo, "base")
    _write(repo, "notes.md", "base\nrange %s 3 to 5\n" % EN)
    second = _commit(repo, "add an en dash line")
    code, out, _ = _range(capsys, repo, first, second, "--no-messages")
    assert code == 1
    assert out == ["notes.md:2: DASH range U+2013 3 to 5"]


def test_attribution_words_are_whole_words_and_fail_is_not(repo, capsys):
    """Catches: a bare substring alternative added to ATTRIB_RE without word
    boundaries, which reports the ordinary word "fail" as attribution."""
    _write(repo, "notes.md", "base\n")
    first = _commit(repo, "base")
    _write(repo, "notes.md", "base\nthe test may fail on a slow box\n")
    second = _commit(repo, "add an innocent line")
    code, out, _ = _range(capsys, repo, first, second, "--no-messages")
    assert code == 0
    assert out == []

    _write(repo, "notes.md", "base\nthe test may fail on a slow box\n%s\n" % TRAILER)
    third = _commit(repo, "add a trailer line to the file")
    code, out, _ = _range(capsys, repo, second, third, "--no-messages")
    assert code == 1
    assert len(out) == 1
    assert out[0].startswith("notes.md:3: ATTRIB ")


def test_the_instruction_files_own_name_is_a_path_not_an_attribution(repo, capsys):
    """Catches: the CLAUDE.md carve-out dropped, which reports every honest
    reference to the rules file by name, or widened to the bare word, which
    lets a real attribution through.

    Both halves are asserted in one range: the line naming the file is not a
    finding and the line naming the tool as an author is, so a scanner that
    reports both or neither fails."""
    _write(repo, "notes.md", "base\n")
    first = _commit(repo, "base")
    _write(repo, "notes.md", "base\nthe rule lives in CLAUDE.md hard rule 5\n")
    second = _commit(repo, "name the rules file")
    code, out, _ = _range(capsys, repo, first, second, "--no-messages")
    assert code == 0, out
    assert out == []

    _write(repo, "notes.md",
           "base\nthe rule lives in CLAUDE.md hard rule 5\nwritten by Claude\n")
    third = _commit(repo, "name the tool as an author")
    code, out, _ = _range(capsys, repo, second, third, "--no-messages")
    assert code == 1
    assert len(out) == 1
    assert out[0].startswith("notes.md:3: ATTRIB ")


def test_the_commit_message_is_scanned(repo, capsys):
    """Catches: git log never read, so a trailer carried only by the message,
    with a clean diff, reports nothing."""
    _write(repo, "notes.md", "base\n")
    first = _commit(repo, "base")
    _write(repo, "notes.md", "base\na perfectly plain added line\n")
    second = _commit(repo, "subject line\n\n%s\n" % TRAILER)

    code, out, _ = _range(capsys, repo, first, second)
    assert code == 1
    assert len(out) == 1
    assert out[0].startswith("%s:msg:" % second[:7])
    assert " ATTRIB " in out[0]

    code, out, _ = _range(capsys, repo, first, second, "--no-messages")
    assert code == 0
    assert out == []


def test_the_ledger_heading_separator_is_exempt_and_its_body_is_not(repo, capsys):
    """Catches: MISTAKES.md exempted as a whole file, which misses a dash in an
    entry body and a second dash inside a heading's own title."""
    _write(repo, "MISTAKES.md", "# Ledger\n")
    first = _commit(repo, "start the ledger")
    entries = [
        "# Ledger",
        "## 2026-09-09 %s [process] A heading in the ledger form" % EM,
        "- **What happened:** a body line with a %s in it" % EM,
        "## 2026-09-08 %s [process] A heading with a second %s in the title"
        % (EM, EM),
    ]
    _write(repo, "MISTAKES.md", "\n".join(entries) + "\n")
    second = _commit(repo, "add two entries")

    code, out, _ = _range(capsys, repo, first, second, "--no-messages")
    assert code == 1
    assert [line.split(": ")[0] for line in out] == [
        "MISTAKES.md:3",
        "MISTAKES.md:4",
    ]
    assert "second U+2014 in the title" in out[1]


def test_the_scanner_exempts_its_own_source_by_path(capsys):
    """Catches: the two whole-file rows dropped from EXEMPT, which makes the
    scanner report its own pattern literals as findings."""
    code, out, err = _scan(
        capsys,
        "--repo",
        str(ROOT),
        "--paths",
        str(ROOT / "scripts" / "prose_scan.py"),
        str(ROOT / "tests" / "test_prose_scan.py"),
    )
    assert code == 0, out
    assert out == []
    assert "2 exempt files" in err


def test_an_embedded_diff_context_line_is_exempt_in_range_mode(repo, capsys):
    """Catches: the embedded-diff row dropped, which reports the quoted context
    line of a stored diff as prose the commit wrote."""
    _write(repo, "README.md", "seed\n")
    first = _commit(repo, "seed")
    stored = "\n".join(
        [
            "diff --git a/README.md b/README.md",
            "--- a/README.md",
            "+++ b/README.md",
            "@@ -1,2 +1,2 @@",
            " - old text with %s kept as context" % EM,
            "+new text with %s added here" % EM,
        ]
    )
    _write(repo, "docs/receipts/x/change.diff", stored + "\n")
    second = _commit(repo, "store a receipt diff")

    code, out, _ = _range(capsys, repo, first, second, "--no-messages")
    assert code == 1
    assert len(out) == 1
    assert out[0].startswith("docs/receipts/x/change.diff:6: DASH")
    assert "new text with U+2014 added here" in out[0]


def test_exit_codes_and_a_git_failure_is_2(repo, capsys):
    """Catches: the GitError handler returning 0 instead of 2, which makes a
    range naming a ref that does not exist read as a clean scan."""
    _write(repo, "old_name.md", "plain line\n")
    first = _commit(repo, "seed")
    _git(repo, "mv", "old_name.md", "new_name.md")
    (repo / "art.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00binary rest")
    second = _commit(repo, "rename a file and add a binary one")
    code, out, _ = _range(capsys, repo, first, second, "--no-messages")
    assert code == 0
    assert out == []

    _write(repo, "new_name.md", "plain line\nand a %s here\n" % EM)
    third = _commit(repo, "add a dash line")
    code, out, _ = _range(capsys, repo, second, third, "--no-messages")
    assert code == 1
    assert len(out) == 1

    code, out, err = _range(capsys, repo, "no-such-ref", "HEAD")
    assert code == 2
    assert out == []
    assert "git" in err


def test_a_committed_gitattributes_line_cannot_hide_added_prose(repo, capsys):
    """Catches: the range and staged diffs asked for without --text, which
    lets a committed `*.md -diff` line make git answer with a one line binary
    notice and hand the scanner a section with nothing in it.

    The control after it is a real binary file whose bytes spell an em dash:
    it must still be skipped and counted, because the fix decides binary from
    a NUL byte in the content and never from the attributes file. A scanner
    that reaches the content by dropping the binary test fails on that half.
    """
    _write(repo, "notes.md", "base\n")
    first = _commit(repo, "base")
    _write(repo, ".gitattributes", "*.md -diff\n")
    _write(
        repo,
        "notes.md",
        "base\nan em dash %s right here\n%s\n" % (EM, TRAILER),
    )
    second = _commit(repo, "add prose behind a gitattributes wall")

    code, out, err = _range(capsys, repo, first, second, "--no-messages")
    assert code == 1, err
    assert len(out) == 2, out
    assert out[0] == "notes.md:2: DASH an em dash U+2014 right here"
    assert out[1].startswith("notes.md:3: ATTRIB"), out
    assert "0 binary files skipped" in err

    (repo / "art.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00" + EM.encode() + b"\x00")
    third = _commit(repo, "add a real binary file")
    code, out, err = _range(capsys, repo, second, third, "--no-messages")
    assert code == 0, out
    assert out == []
    assert "1 binary files skipped" in err

    with pytest.raises(prose_scan.ScanError):
        list(
            prose_scan.added_lines(
                "diff --git a/x.md b/x.md\n"
                "Binary files a/x.md and b/x.md differ\n"
            )
        )


def test_a_scan_that_read_nothing_is_an_error_not_a_clean_tree(repo, capsys):
    """Catches: --paths swallowing a path that is not there or a tree with no
    file in it, and --exemptions accepted beside a mode, each of which prints
    a clean summary and exits 0 with nothing scanned at all.

    The empty range at the end is the case that must stay clean: there the
    scan read the range and the range was empty, so a blanket "nothing
    scanned is an error" rule fails this test rather than passing it.
    """
    _write(
        repo,
        "docs/receipts/x.md",
        "an em dash %s here\n%s\n" % (EM, TRAILER),
    )
    first = _commit(repo, "seed a dirty receipt")
    receipts = str(repo / "docs" / "receipts")

    code, out, err = _scan(capsys, "--repo", str(repo), "--paths", receipts)
    assert code == 1, err
    assert len(out) == 2, out

    typo = str(repo / "docs" / "reciepts")
    code, out, err = _scan(capsys, "--repo", str(repo), "--paths", typo)
    assert code == 2, out
    assert out == []
    assert "no such path" in err

    empty = repo / "docs" / "empty"
    empty.mkdir(parents=True)
    code, out, err = _scan(capsys, "--repo", str(repo), "--paths", str(empty))
    assert code == 2, out
    assert "reached no file" in err

    with pytest.raises(SystemExit) as caught:
        prose_scan.main(
            [
                "--repo",
                str(repo),
                "--range",
                "%s..%s" % (first, first),
                "--exemptions",
            ]
        )
    assert caught.value.code == 2
    capsys.readouterr()

    code, out, _ = _scan(capsys, "--exemptions")
    assert code == 0
    assert any("prose_scan.py" in line for line in out), out

    code, out, err = _range(capsys, repo, first, first, "--no-messages")
    assert code == 0, err
    assert out == []


def test_dash_lookalikes_past_the_two_named_points_are_found(repo, capsys):
    """Catches: DASH narrowed back to U+2013 and U+2014, which passes every
    other code point that renders as one of those two.

    The hyphens and the minus sign in the second string are the line the
    class stops at, so widening it to all of Unicode's dash punctuation fails
    this test rather than passing it.
    """
    reported = (
        "\u2012\u2013\u2014\u2015\u2e3a\u2e3b"
        "\u301c\u3030\ufe31\ufe32\ufe58"
    )
    passed = "\u2010\u2011\u2e17\u2212\uff0d"
    draft = repo / "draft.md"
    rows = ["a line %s here" % char for char in reported + passed]
    draft.write_text("\n".join(rows) + "\n", encoding="utf-8")

    code, out, err = _scan(capsys, "--repo", str(repo), "--text", str(draft))
    assert code == 1, err
    assert len(out) == len(reported), out
    for line, char in zip(out, reported):
        assert ("U+%04X" % ord(char)) in line, line
    assert prose_scan.DASH_RE.search(passed) is None


def _grep_p_hits(root):
    """Lines in a tree's shell scripts and Makefile that pass -P to grep."""
    targets = [str(path) for path in sorted(Path(root).glob("scripts/*.sh"))]
    makefile = Path(root) / "Makefile"
    if makefile.is_file():
        targets.append(str(makefile))
    if not targets:
        return []
    proc = subprocess.run(
        ["/usr/bin/grep", "-rnE", "grep -[a-zA-Z]*P"] + targets,
        capture_output=True,
        text=True,
    )
    assert proc.returncode in (0, 1), proc.stderr
    return [line for line in proc.stdout.split("\n") if line]


def test_no_shell_in_the_tree_calls_grep_dash_p(tmp_path):
    """Catches: the scan pointed at a copy rather than the live tree, which is
    how a shell line whose -P is silently rejected stays in the tree.

    /usr/bin/grep -E is used because it is the grep every shell on this box
    resolves to; the pattern it looks for is the option that grep does not
    have.
    """
    planted = tmp_path / "planted" / "scripts"
    planted.mkdir(parents=True)
    source = ROOT / "scripts" / "forge_unattended_close.sh"
    copy = planted / source.name
    shutil.copy(str(source), str(copy))
    with copy.open("a", encoding="utf-8") as handle:
        handle.write("grep -cP '[0-9]' \"$logfile\"\n")
    assert _grep_p_hits(planted.parent), "the positive control found nothing"

    hits = _grep_p_hits(ROOT)
    assert hits == [], hits


def test_the_dot_directory_is_a_path_not_an_attribution(repo, capsys):
    """Catches: the .claude/ carve-out dropped, which reports every skill path
    and every transcript path under ~/.claude/projects, or widened past the
    directory, which lets the bare word through."""
    _write(repo, "notes.md", "base\n")
    first = _commit(repo, "base")
    _write(repo, "notes.md",
           "base\nthe skill lives in .claude/skills/local-llm/SKILL.md\n"
           "journals under /Users/x/.claude/projects/y/subagents\n")
    second = _commit(repo, "name two paths")
    code, out, _ = _range(capsys, repo, first, second, "--no-messages")
    assert code == 0, out
    assert out == []

    _write(repo, "notes.md",
           "base\nthe skill lives in .claude/skills/local-llm/SKILL.md\n"
           "journals under /Users/x/.claude/projects/y/subagents\nreviewed by claude\n")
    third = _commit(repo, "name the tool as an author")
    code, out, _ = _range(capsys, repo, second, third, "--no-messages")
    assert code == 1
    assert len(out) == 1
    assert out[0].startswith("notes.md:4: ATTRIB ")


def test_a_packet_input_slice_is_exempt_whole_file(repo, capsys):
    """Catches: the packets inputs exemption dropped, which reports every dash
    a pinned verbatim slice carries and blocks the packet from landing, or
    widened to the packet directory, which lets a dash in task.md through."""
    _write(repo, "notes.md", "base\n")
    first = _commit(repo, "base")
    _write(repo, "automation/pair/packets/2026-09-10-x-0000/inputs/slice.py",
           "# a quoted line with a dash \u2014 inside\n")
    _write(repo, "automation/pair/packets/2026-09-10-x-0000/task.md",
           "# Ask\nno dash here\n")
    second = _commit(repo, "a packet with a verbatim slice")
    code, out, _ = _range(capsys, repo, first, second, "--no-messages")
    assert code == 0, out
    assert out == []

    _write(repo, "automation/pair/packets/2026-09-10-x-0000/task.md",
           "# Ask\na dash \u2014 in the ask\n")
    third = _commit(repo, "a dash in the ask")
    code, out, _ = _range(capsys, repo, second, third, "--no-messages")
    assert code == 1
    assert len(out) == 1
    assert out[0].startswith("automation/pair/packets/2026-09-10-x-0000/task.md:2: DASH ")
