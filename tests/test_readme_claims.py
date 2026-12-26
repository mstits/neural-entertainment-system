"""README must carry the number CLAIMS.md marks as live.

CLAIMS.md is the ledger; README is the summary a reader meets first. When a
ledger addendum supersedes a headline figure, README is the surface that keeps
quoting the old one, because nothing mechanical connects the two documents.

The case pinned here is 1-2 on Super Mario Bros. README's learned-results
section described 1-2 only as a pre-registered three-seed negative for the
CGSA-PPO policy class. That sentence is still true about *that campaign*, and
about power-on, but the ledger has since moved: the consolidation-round-2
checkpoint clears 1-2 at 31/100 under the canonical protocol
(`--eval-rng per-episode`, 50 episodes x seeds {7,101}), and CLAIMS.md names
that the live number. Both facts belong in README — the at-entrance positive
and the power-on negative are different measurements, and dropping either one
misleads in a different direction — so this test asserts the positive is
present rather than that the negative is gone.

Read the current figure from C2-1. If the ledger moves again, fail so
the summary and the evidence reference are reviewed together.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
README = REPO / "README.md"
CLAIMS = REPO / "CLAIMS.md"


def canonical_rate():
    ledger = " ".join(CLAIMS.read_text().split())
    section = ledger.split("ADDENDUM C2-1 (2026-08-27", 1)
    assert len(section) == 2, "Recheck the source of the canonical 1-2 result"
    match = re.search(r"the citable 1-2 number is (\d+/\d+)", section[1][:600])
    assert match, (
        "C2-1 changed. Review the canonical result before updating the README."
    )
    return match.group(1)


def test_readme_states_the_live_1_2_number():
    summary = (
        README.read_text().split("## Where it stands today", 1)[1].split("## ", 1)[0]
    )
    assert f"World 1-2 cleared in {canonical_rate()}" in summary


def test_the_live_1_2_number_is_the_one_claims_records():
    assert canonical_rate() == "31/100"
