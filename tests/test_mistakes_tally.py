"""check_enforcement (scripts/mistakes_tally.py, DO-21): a SHIPPED/PROMOTED
watch-table cell names only Makefile targets, paths, and symbols that exist
(rule A), and never quotes a stale value for an integer constant it names
(rule B). Each case builds a synthetic table against a synthetic REPO in
tmp_path -- no dependency on MISTAKES.md's real contents, so this file does
not rot when the ledger changes.

Amended by ruling 9 / review correction 3: a cell citing "(project
instruction file)" is checked against CLAUDE.md only when that file exists
in REPO; on a checkout without it (CLAUDE.md is gitignored here), the rule
is skipped with a printed note rather than failing, so `make test` stays
green on a clean clone.

BL-34 (2026-09-13): `--check` also reads the counts CLAUDE.md quotes under
"Enforced invariants" and fails when one disagrees with the tally. The
rulebook said "(8 process entries.)" against 39 in the tally for two weeks
because the check covered the table and never the prose that copies from
it. The last two tests drive the script itself the way `make mistakes-check`
does, against a throwaway MISTAKES.md and CLAUDE.md under tmp_path.
"""
from __future__ import annotations

import collections
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import mistakes_tally as mt  # noqa: E402


def build_repo(tmp_path: Path) -> Path:
    """A minimal REPO: one real Makefile target, one real module-level int
    constant in a real .py file under scripts/ -- enough for _resolve and
    _defines to have something true to find."""
    (tmp_path / "Makefile").write_text("real-target:\n\techo hi\n")
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "real_thing.py").write_text("THRESHOLD = 5\n")
    for root in ("src", "tests", "nes_core/src"):
        (tmp_path / root).mkdir(parents=True)
    return tmp_path


def test_check_enforcement_fires_on_missing_path_and_stale_numeral(tmp_path, monkeypatch):
    repo = build_repo(tmp_path)
    monkeypatch.setattr(mt, "REPO", repo)
    text = (
        "| `[stale-artifact]` | **6** | **SHIPPED**: `scripts/does_not_exist.py` |\n"
        "| `[inert-treatment]` | **7** | **PROMOTED**: `THRESHOLD` set to 999 |\n"
    )
    problems = mt.check_enforcement(text)
    assert len(problems) == 2
    n1, cat1, msg1 = problems[0]
    assert (n1, cat1) == (1, "stale-artifact")
    assert "scripts/does_not_exist.py" in msg1 and "does not exist" in msg1
    n2, cat2, msg2 = problems[1]
    assert (n2, cat2) == (2, "inert-treatment")
    assert "THRESHOLD" in msg2 and "= 5" in msg2 and "[999]" in msg2


def test_check_enforcement_negative_control_returns_empty(tmp_path, monkeypatch):
    repo = build_repo(tmp_path)
    monkeypatch.setattr(mt, "REPO", repo)
    # Real Makefile target, real path, real symbol quoted with its actual
    # value (5) -- nothing here is false, so this must VOID.
    text = (
        "| `[process]` | **5** | **SHIPPED**: `make real-target` + "
        "`scripts/real_thing.py` + `THRESHOLD` |\n"
    )
    assert mt.check_enforcement(text) == []


def test_check_enforcement_skips_absent_instruction_file(tmp_path, monkeypatch, capsys):
    repo = build_repo(tmp_path)
    assert not (repo / "CLAUDE.md").exists()
    monkeypatch.setattr(mt, "REPO", repo)
    text = "| `[unverified-claim]` | **8** | **PROMOTED 2026-08-28** (project instruction file) |\n"
    problems = mt.check_enforcement(text)
    assert problems == []
    out = capsys.readouterr().out
    assert "CLAUDE.md absent" in out and "MISTAKES.md:1" in out


def test_check_enforcement_fires_when_instruction_file_lacks_heading(tmp_path, monkeypatch):
    repo = build_repo(tmp_path)
    (repo / "CLAUDE.md").write_text("# Some other project file\nNo such heading here.\n")
    monkeypatch.setattr(mt, "REPO", repo)
    text = "| `[unverified-claim]` | **8** | **PROMOTED 2026-08-28** (project instruction file) |\n"
    problems = mt.check_enforcement(text)
    assert len(problems) == 1
    n, cat, msg = problems[0]
    assert (n, cat) == (1, "unverified-claim")
    assert "Enforced invariants" in msg


def test_check_enforcement_rejects_regression_to_a_value_the_cell_records_as_history(
    tmp_path, monkeypatch
):
    """Rule B is directional. The number a cell attributes to a symbol is the
    first integer after the symbol, not any integer in the cell, so a cell
    that keeps the superseded value as history ("kills the run at 5 (raised
    from 3 ...)") still fires when the constant regresses to 3.

    This is the hole the 2026-09-02 audit measured on MISTAKES.md's
    [inert-treatment] cell: with rule B as set membership, the cell quoting
    both 40 and 25 accepted _REDO_ARM_DEADLINE_ITERS = 25, so the guard
    caught ledger drift but not the code regression the cell describes.
    """
    repo = build_repo(tmp_path)  # scripts/real_thing.py: THRESHOLD = 5
    monkeypatch.setattr(mt, "REPO", repo)
    cell = (
        "| `[inert-treatment]` | **7** | **SHIPPED**: `THRESHOLD` kills the "
        "run at 5 (raised from 3 on 2026-08-27) |\n"
    )
    # Current value matches the number the cell attributes to it: VOID.
    assert mt.check_enforcement(cell) == []

    # Regress the constant to the superseded value the cell still records.
    (repo / "scripts" / "real_thing.py").write_text("THRESHOLD = 3\n")
    problems = mt.check_enforcement(cell)
    assert len(problems) == 1
    n, cat, msg = problems[0]
    assert (n, cat) == (1, "inert-treatment")
    assert "`THRESHOLD` = 3" in msg and "[5]" in msg


def test_heading_without_separator_is_an_entry():
    """A heading of the form '## 2026-09-09 [process] title' counts; the dash after the date is optional."""
    m = mt.HDR.match("## 2026-09-09 [process] a heading with no separator")
    assert m and m.group(2) == "process"
    m2 = mt.HDR.match("## 2026-09-08 \u2014 [false-alarm] an older heading")
    assert m2 and m2.group(2) == "false-alarm"


# ---------------------------------------------------------------- BL-34

RULEBOOK_STALE = """# Skills
Some lines about skills.

# Enforced invariants: graduated from MISTAKES.md per its protocol

Each rule below earned its place by recurring.

- **Every gate ships with a revert-verified failure.** (13
  vacuous-gate entries; syntax shape also machine-checked.)
- **A verdict may only be recorded from a receipt.** (8 process entries.)
- **A claim that gates an expensive action is re-derived.** (Promoted
  2026-08-29 on 4 same-day catches. 13 unverified-claim entries.)
"""


def test_check_rulebook_fires_on_every_stale_quoted_count():
    """Catches: the defect as found. The tally shows 39 process, 16
    vacuous-gate and 17 unverified-claim; the rulebook quotes 8, 13 and
    13. Every one is a finding, with the rulebook's own line number, and
    a count split across a line break ("(13\n  vacuous-gate entries") is
    read on the line the category sits on."""
    counts = collections.Counter({"process": 39, "vacuous-gate": 16,
                                  "unverified-claim": 17})
    problems = mt.check_rulebook(counts, RULEBOOK_STALE)
    assert [(cat, said, real) for _, cat, said, real in problems] == [
        ("vacuous-gate", 13, 16),
        ("process", 8, 39),
        ("unverified-claim", 13, 17),
    ]
    lines = RULEBOOK_STALE.splitlines()
    for n, cat, said, real in problems:
        assert "%s entries" % cat in lines[n - 1]


def test_check_rulebook_negative_control_returns_empty():
    counts = collections.Counter({"process": 8, "vacuous-gate": 13,
                                  "unverified-claim": 13})
    assert mt.check_rulebook(counts, RULEBOOK_STALE) == []


def test_check_rulebook_treats_a_category_the_tally_lacks_as_zero():
    """Catches: a rule quoting a family that was retagged or never
    existed, which reads as true to anyone who trusts the rulebook."""
    counts = collections.Counter({"process": 8, "vacuous-gate": 13})
    problems = mt.check_rulebook(counts, RULEBOOK_STALE)
    assert [(cat, said, real) for _, cat, said, real in problems] == [
        ("unverified-claim", 13, 0)]


def test_check_rulebook_reads_only_the_enforced_invariants_section():
    text = "# Notes\n\nThere were 8 process entries once.\n"
    assert mt.check_rulebook(collections.Counter({"process": 39}), text) == []


def _scratch_ledger_repo(tmp_path: Path) -> Path:
    """The script as `make mistakes-check` runs it: copied under
    scripts/ so its REPO resolves to tmp_path, beside a MISTAKES.md with
    two [process] entries and a table that agrees with them."""
    repo = build_repo(tmp_path)
    shutil.copy(Path(mt.__file__), repo / "scripts" / "mistakes_tally.py")
    (repo / "MISTAKES.md").write_text(
        "# MISTAKES\n\n"
        "| root cause | entries | deterministic enforcement |\n"
        "|---|---|---|\n"
        "| `[process]` | 2 | **PROMOTED 2026-08-28** (project instruction file) |\n"
        "\n## 2026-09-09 [process] first\n\n- **What happened:** a.\n"
        "\n## 2026-09-10 [process] second\n\n- **What happened:** b.\n"
    )
    return repo


def _check(repo: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(repo / "scripts" / "mistakes_tally.py"), "--check"],
        capture_output=True, text=True, timeout=60,
    )


def test_the_check_fails_when_the_rulebook_quotes_a_count_the_tally_does_not_show(tmp_path):
    """The BL-34 gate: `make mistakes-check` runs this script with
    --check and fails on a stale count in CLAUDE.md."""
    repo = _scratch_ledger_repo(tmp_path)
    (repo / "CLAUDE.md").write_text(
        "# Enforced invariants\n\n- **A rule.** (8 process entries.)\n")
    out = _check(repo)
    assert out.returncode == 1, out.stdout + out.stderr
    assert "DRIFT: CLAUDE.md quotes a count the entries do not show" in out.stdout
    assert "CLAUDE.md:3 [process] says 8, entries show 2" in out.stdout


def test_the_check_passes_once_the_rulebook_is_corrected_to_the_tally(tmp_path):
    repo = _scratch_ledger_repo(tmp_path)
    (repo / "CLAUDE.md").write_text(
        "# Enforced invariants\n\n- **A rule.** (2 process entries.)\n")
    out = _check(repo)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "watch table and CLAUDE.md match the entries." in out.stdout
    # And a checkout without the rulebook still passes, with the skip on record.
    (repo / "CLAUDE.md").unlink()
    out = _check(repo)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "note: CLAUDE.md absent, its quoted counts not checked" in out.stdout
