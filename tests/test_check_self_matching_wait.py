"""BL-35: `make test` refuses a wait loop that matches itself.

scripts/check_self_matching_wait.py reads scripts/*.sh and scripts/*.py
for a `while` or `until` loop that polls `pgrep -f <word>` or `ps |
grep <word>` with the word spelled out, the mechanism MISTAKES.md
records on 2026-09-08 (forge_unattended.sh) and again on 2026-09-09 (an
agent's inline wait). Every seeded case here is planted in a copy of
the real scripts/ tree under tmp_path, so the positive control is one
file away from the tree the gate actually runs on, and removing the
seed is the revert half: the copy scans clean without it.

The negative controls are the accepted spellings: a bracketed pattern
(`[p]ytest`), a pipeline with `grep -v grep`, a `pgrep` outside any
loop, and the incident named in a comment or a heredoc, which is how
the real tree spells it today.

The last test is the scan on the real scripts/ tree at this commit. It
holds the tree clean and prints every finding by file and line when it
is not, so a live self-matching wait lands with its address and not as
a red gate someone has to reproduce.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import check_self_matching_wait as csw  # noqa: E402

SEED_SH = "wait_for_suite.sh"
SEED_PY = "wait_for_solver.py"


def _tree(tmp_path: Path) -> Path:
    """A copy of the real scripts/*.sh and scripts/*.py, top level only,
    which is the set the gate scans."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    for p in csw.script_paths(ROOT):
        shutil.copy2(p, repo / "scripts" / p.name)
    return repo


def _run(repo: Path, capsys) -> tuple[int, str, str]:
    rc = csw.main(["--repo", str(repo)])
    out = capsys.readouterr()
    return rc, out.out, out.err


def _seed(repo: Path, name: str, text: str) -> Path:
    p = repo / "scripts" / name
    p.write_text(text, encoding="utf-8")
    return p


PGREP_WAIT = """#!/bin/bash
set -euo pipefail
LOG="$1"
echo "waiting for the suite to leave the box"
until ! pgrep -f "pytest tests/" > /dev/null; do
    sleep 5
done
tail -n 15 "$LOG"
"""

PS_GREP_WAIT = """#!/bin/bash
while ps -axo pid=,command= | grep go_explore_solve > /dev/null; do
    sleep 10
done
"""

PY_PGREP_WAIT = '''import subprocess
import time


def wait_for_solver() -> None:
    while subprocess.run(["pgrep", "-f", "go_explore_solve"]).returncode == 0:
        time.sleep(5)
'''

PY_PS_SUBSTRING_WAIT = '''import subprocess
import time


def wait_for_trainer() -> None:
    while True:
        rows = subprocess.run(["ps", "-axo", "pid=,command="],
                              capture_output=True, text=True).stdout
        if not any("train_game" in row for row in rows.splitlines()):
            return
        time.sleep(5)
'''


# ------------------------------------------------- the positive controls


def test_a_seeded_pgrep_wait_fails_naming_the_file_and_line(tmp_path, capsys):
    repo = _tree(tmp_path)
    _seed(repo, SEED_SH, PGREP_WAIT)
    rc, out, err = _run(repo, capsys)
    assert rc == 1
    # Line 5 is the `until ! pgrep -f "pytest tests/"` line of the seed.
    assert f"scripts/{SEED_SH}:5: {csw.CODE}" in err, err
    assert "pgrep -f 'pytest tests/'" in err
    assert "opened at line 5" in err
    assert "1 self-matching wait(s)" in err
    assert out == ""


def test_removing_the_seed_makes_the_same_copy_scan_clean(tmp_path, capsys):
    """The revert half: the copy of the real tree, without the seed,
    is what the gate passes today."""
    repo = _tree(tmp_path)
    seed = _seed(repo, SEED_SH, PGREP_WAIT)
    assert _run(repo, capsys)[0] == 1
    seed.unlink()
    rc, out, err = _run(repo, capsys)
    assert rc == 0, err
    assert err == ""
    assert out.startswith("OK: ")
    assert "carry no self-matching wait" in out


def test_a_seeded_ps_grep_wait_fails_on_its_own_grep(tmp_path, capsys):
    repo = _tree(tmp_path)
    _seed(repo, SEED_SH, PS_GREP_WAIT)
    rc, _, err = _run(repo, capsys)
    assert rc == 1
    assert f"scripts/{SEED_SH}:2: {csw.CODE}" in err, err
    assert "ps piped to grep 'go_explore_solve'" in err


def test_a_seeded_python_pgrep_wait_fails(tmp_path, capsys):
    repo = _tree(tmp_path)
    _seed(repo, SEED_PY, PY_PGREP_WAIT)
    rc, _, err = _run(repo, capsys)
    assert rc == 1
    assert f"scripts/{SEED_PY}:6: {csw.CODE}" in err, err
    assert "pgrep -f 'go_explore_solve'" in err


def test_a_seeded_python_ps_substring_wait_fails(tmp_path, capsys):
    """The 2026-09-08 read: ps rows tested for a bare word inside a
    loop, so a monitor shell quoting the word counts as a solver."""
    repo = _tree(tmp_path)
    _seed(repo, SEED_PY, PY_PS_SUBSTRING_WAIT)
    rc, _, err = _run(repo, capsys)
    assert rc == 1
    assert f"scripts/{SEED_PY}:9: {csw.CODE}" in err, err
    assert "'train_game' tested as a bare substring of ps rows" in err
    assert "opened at line 6" in err


def test_one_line_loops_and_substitutions_are_seen():
    text = (
        "while pgrep -f go_explore_solve >/dev/null; do sleep 1; done\n"
        "for x in 1 2; do\n"
        "  while :; do\n"
        "    n=$(pgrep -u stits -fl train_game | wc -l)\n"
        "    [ \"$n\" -eq 0 ] && break\n"
        "    sleep 2\n"
        "  done\n"
        "done\n"
        "until ps aux | grep -c forge_grant_driver; do sleep 1; done\n"
    )
    found = csw.shell_findings("scripts/x.sh", text)
    assert [(f.line, f.loop_line) for f in found] == [(1, 1), (4, 3), (9, 9)]
    assert "pgrep -f 'go_explore_solve'" in found[0].message
    assert "pgrep -f 'train_game'" in found[1].message
    assert "grep 'forge_grant_driver'" in found[2].message


# ------------------------------------------------- the negative controls


def test_the_accepted_spellings_are_not_findings():
    text = (
        "# until pgrep -f go_explore_solve; do sleep 1; done\n"
        "until ! pgrep -f '[p]ytest tests/' >/dev/null; do sleep 5; done\n"
        "while ps -axo pid=,command= | grep go_explore_solve | grep -v grep; do\n"
        "    sleep 1\n"
        "done\n"
        "while ps aux | grep '[f]orge_grant_driver' >/dev/null; do sleep 1; done\n"
        "while pgrep -f \"$PATTERN\" >/dev/null; do sleep 1; done\n"
        "pgrep -f go_explore_solve || echo quiet\n"
        "echo 'Closeout pattern: pgrep -fl forge_grant_driver'  # not a loop\n"
        "until [ -s \"$LOCK\" ]; do sleep 1; done\n"
    )
    assert csw.shell_findings("scripts/x.sh", text) == []


def test_a_heredoc_while_is_not_a_loop_opener():
    """forge_unattended_close.sh and friends embed python in heredocs;
    a python `while` there has no `done` and must not swallow the loop
    that follows it."""
    text = (
        "python3 - <<'PY'\n"
        "while True:\n"
        "    pass\n"
        "PY\n"
        "echo \"done\"\n"
        "until ! pgrep -f 'pytest tests/' >/dev/null; do sleep 5; done\n"
    )
    found = csw.shell_findings("scripts/x.sh", text)
    assert [(f.line, f.loop_line) for f in found] == [(6, 6)]


def test_a_python_ps_reader_outside_a_loop_is_not_a_finding():
    """scripts/engine_status.py's shape: a status reader, not a wait."""
    text = (
        "import subprocess\n"
        "def find_long_jobs():\n"
        "    out = subprocess.run(['ps', '-axo', 'pid=,command='],\n"
        "                         capture_output=True, text=True)\n"
        "    return [l for l in out.stdout.splitlines() if 'train_game' in l]\n"
    )
    assert csw.python_findings("scripts/x.py", text) == []


def test_an_empty_scripts_dir_is_a_broken_checkout_not_a_pass(tmp_path, capsys):
    (tmp_path / "scripts").mkdir()
    rc, out, err = _run(tmp_path, capsys)
    assert rc == 2
    assert "nothing under" in err
    assert out == ""


# -------------------------------------------------- the tree at this commit


def test_the_real_scripts_tree_carries_no_self_matching_wait():
    """Fails with every finding's file and line when the shape lands.
    Do not widen the scanner to pass this; fix the script it names, or
    bracket one character of its pattern."""
    scanned, findings = csw.scan(ROOT)
    assert scanned >= 100, scanned
    assert findings == [], "\n" + "\n".join(f.render() for f in findings)
