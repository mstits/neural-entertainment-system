"""src/forge/attend.py -- the human-facing door onto the attended log.

The gap this module exists for, found by a skeptic replaying the Clause
E adversarial paths on 2026-09-07: ``append_attended`` validates a
declaration's SHAPE and has no way to see who called it.
``author="ci-bot"`` produced a fully valid declaration and a block
reading ``ratio 24.0, ratio_ok True``, with nothing in the code
distinguishing that call from a person's. A grep found no automated call
site in ``src/`` or ``scripts/`` at the time, but that is a fact about
which scripts happened to exist, not a property the code enforced.

What the boundary is, stated as plainly here as in the module: an
automated caller is refused unless it passes
``--i-am-a-human-reviewing``. That flag is a statement, not an
authentication -- a script can pass it. The declaration remains a
human's claim that the code cannot verify, and the guard's job is to
make an automated writer say so on the command line rather than to make
the claim true. These tests pin the refusal, not a security property the
refusal does not have.

Every case runs the CLI as a real subprocess with ``stdin`` on
``/dev/null``, which is what ``isatty()`` reads False on: a
monkeypatched ``sys.stdin`` inside the test process would prove the
branch and not the boundary.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.forge.attend import EXIT_NOT_INTERACTIVE, EXIT_REFUSED  # noqa: E402
from src.forge.block import append_block_index  # noqa: E402

GRANT_ENTRY = "CLAIMS.md#FORGE-GRANT-gate_wall-2026-09-01"
OTHER_GRANT = "CLAIMS.md#FORGE-GRANT-other_wall-2026-09-01"


def _run(args, cwd=ROOT):
    """The CLI as a subprocess, stdin on /dev/null so ``isatty()`` is
    False -- the shape a cron job, a CI step or a driver script has."""
    return subprocess.run(
        [sys.executable, "-m", "src.forge.attend", *[str(a) for a in args]],
        cwd=str(cwd), stdin=subprocess.DEVNULL, capture_output=True,
        text=True, timeout=60)


def _seed(tmp_path, *, blocks=(("c1-pilot_0", 2.0, GRANT_ENTRY),)):
    log = tmp_path / "attended.jsonl"
    index = tmp_path / "blocks.jsonl"
    for block, hours, grant in blocks:
        append_block_index(index, block=block, run_lock_hours=hours,
                           grant_entry=grant)
    return log, index


def _rows(log):
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()
            if line.strip()]


def test_a_non_interactive_caller_is_refused_without_the_human_flag(tmp_path):
    """The refusal itself: stdin is not a terminal, no flag, nothing is
    written and the exit code names the reason.

    Revert-verify (live, this session): delete the ``if not
    _stdin_is_a_terminal() and not args.human`` branch from
    ``main`` and this fails by name -- the return code is 0 and the log
    holds a row. Restored, re-passed. No sibling fails with it.
    """
    log, index = _seed(tmp_path)

    result = _run(["--author", "ci-bot", "--minutes", "5",
                   "--source", "declared", "--covers", "c1-pilot_0",
                   "--attended-log", log, "--block-index", index])

    assert result.returncode == EXIT_NOT_INTERACTIVE
    assert not log.exists(), "a refused declaration must not reach the log"
    assert _rows(log) == []
    # The message says what the guard is about, so a person hitting it
    # in a shell knows it is a claim being asked for and not a bug.
    assert "not a terminal" in result.stderr
    assert "HUMAN'S CLAIM" in result.stderr
    assert "--i-am-a-human-reviewing" in result.stderr


def test_the_human_flag_lets_the_same_declaration_through(tmp_path):
    """The other half, so the refusal is about the flag and not about
    the CLI being broken: the identical command with
    ``--i-am-a-human-reviewing`` writes the declaration and prints the
    reading those minutes bought.

    This is also where the boundary's limit is pinned honestly. The
    author here is still ``ci-bot`` and the write still succeeds,
    because the flag is a statement and not an authentication. Anything
    that claimed otherwise would be a test asserting a property this
    code does not have.
    """
    log, index = _seed(tmp_path)

    result = _run(["--author", "ci-bot", "--minutes", "5",
                   "--source", "declared", "--covers", "c1-pilot_0",
                   "--attended-log", log, "--block-index", index,
                   "--i-am-a-human-reviewing"])

    assert result.returncode == 0, result.stderr
    rows = _rows(log)
    assert len(rows) == 1
    assert rows[0]["author"] == "ci-bot"
    assert rows[0]["minutes"] == 5.0
    assert rows[0]["covers"] == ["c1-pilot_0"]
    assert rows[0]["grant_entry"] == GRANT_ENTRY
    # 2.0 machine-hours over 5 declared minutes is 24.0, which the
    # command prints so the reviewer sees it before walking away.
    assert "ratio 24.0" in result.stdout
    assert "ratio_ok True" in result.stdout


def test_the_cli_carries_the_grant_refusal_out_as_its_own_exit_code(tmp_path):
    """The padding attack through the CLI, with the human flag passed:
    the door does not weaken ``append_attended``'s scope refusal, and
    the two refusals are distinguishable by exit code so a caller can
    tell "you look automated" from "that batch spans two grants".
    """
    log, index = _seed(tmp_path, blocks=(
        ("cv_hall_block1", 1.0, GRANT_ENTRY),
        ("other_wall_block9", 50.0, OTHER_GRANT)))

    result = _run(["--author", "matthew", "--minutes", "10",
                   "--source", "declared",
                   "--covers", "cv_hall_block1", "other_wall_block9",
                   "--attended-log", log, "--block-index", index,
                   "--i-am-a-human-reviewing"])

    assert result.returncode == EXIT_REFUSED
    assert result.returncode != EXIT_NOT_INTERACTIVE
    assert "grant" in result.stderr
    assert not log.exists()


@pytest.mark.parametrize("missing", ["--author", "--minutes", "--covers"])
def test_the_cli_requires_the_three_fields_a_declaration_is(tmp_path, missing):
    """A declaration is a person, a number of minutes and a batch. The
    parser refuses with usage (exit 2) when one is absent, which is a
    different code again from both refusals above -- three failure
    modes, three codes, none of them silently writing a row.
    """
    log, index = _seed(tmp_path)
    args = {"--author": ["--author", "matthew"],
            "--minutes": ["--minutes", "10"],
            "--covers": ["--covers", "c1-pilot_0"]}
    flat = [a for flag, vals in args.items() if flag != missing for a in vals]

    result = _run([*flat, "--attended-log", log, "--block-index", index,
                   "--i-am-a-human-reviewing"])

    assert result.returncode == 2
    assert not log.exists()


def test_writer_machine_writes_without_the_human_flag(tmp_path):
    """BL-5 (Matthew's ruling of 2026-09-08 09:30): the other door. An
    automated caller that marks itself ``--writer machine`` writes
    without ``--i-am-a-human-reviewing`` and without a terminal on
    stdin -- it is not claiming to be a person, so the tripwire that
    exists to stop that false claim does not apply to it. The row lands
    with ``"writer": "machine"``, and the reading the command prints
    for it shows ``ratio None``, not a number: the honest declaration
    does not buy the block a leverage reading.

    Revert-verify (live, this session): delete the ``and args.writer is
    None`` clause from the interactivity check in ``main`` and this
    fails by name -- the run returns ``EXIT_NOT_INTERACTIVE`` instead of
    0, and the log stays empty. Restored, re-passed.
    """
    log, index = _seed(tmp_path)

    result = _run(["--author", "orchestrator", "--minutes", "2.85",
                   "--source", "measured", "--covers", "c1-pilot_0",
                   "--writer", "machine",
                   "--attended-log", log, "--block-index", index])

    assert result.returncode == 0, result.stderr
    rows = _rows(log)
    assert len(rows) == 1
    assert rows[0]["writer"] == "machine"
    assert rows[0]["author"] == "orchestrator"
    assert "ratio None" in result.stdout
    assert "ratio_ok False" in result.stdout

    # An unrecognized --writer value is a usage error, the same as an
    # unrecognized --source: the flag has one meaning and argparse
    # refuses anything else before append_attended is ever called.
    bad = _run(["--author", "orchestrator", "--minutes", "2.85",
               "--source", "measured", "--covers", "c1-pilot_0",
               "--writer", "human",
               "--attended-log", log, "--block-index", index])
    assert bad.returncode == 2
    assert len(_rows(log)) == 1, "the bad-writer call must not have appended"
