"""One place the grant ceiling arithmetic lives (FORGE_SPEC_2026-09-01.md
Section 2f, the block bound; CLAIMS.md's cv_hall grant addenda).

Five hand-rolled drivers have each summed ``blocks_under_grant`` over
every ``cycle_receipt.json`` already on disk before launching the next
block, and asserted the running total stays inside the grant's allowed
count (``docs/receipts/forge/cv_hall/block5_ortho_20260907T181926/
driver.py:305`` sums, ``:672`` names ``grant_blocks_allowed`` 5,
``:695-700`` asserts the post-run total). ``CLAIMS.md`` does the same
sum by hand in prose at three addenda (``:999`` fixes the grant at "at
most 5 blocks"; ``:1093``, ``:1104``, ``:1116`` are the running counts
after blocks 3, 4 and 5). This module is that arithmetic promoted to
one place the next driver calls, so a sixth driver does not hand-copy
it a sixth time.

``blocks_spent_under_grant`` only counts a receipt whose own
``grant_entry`` field matches the one passed in -- a wall directory
can hold receipts from more than one grant (a positive-control-only
cycle reads ``blocks_under_grant`` 0 and does not move the total; a
receipt under a different grant entry is not this grant's spend) --
and it raises rather than silently reading 0 when ``wall_dir`` itself
does not exist, because ``runs/forge/<wall>/`` is gitignored and
machine-local: on a clean clone or a fresh checkout, "the directory is
missing" and "the grant is untouched" must not collapse into the same
reading. ``FileNotFoundError`` is the same exception ``Path.glob``'s
own callers already expect from a missing directory in this project's
style (``block.py``, ``loop.py`` both let it propagate rather than
catching it).
"""
from __future__ import annotations

import json
from pathlib import Path


class GrantExhausted(ValueError):
    """Raised by ``assert_grant_has_room`` when spending ``spending``
    more block(s) under ``grant_entry`` would put the running total
    over ``allowed``. Carries the numbers rather than just a message,
    so a caller can log or assert on them without re-parsing text."""

    def __init__(self, grant_entry, spent, spending, allowed):
        self.grant_entry = grant_entry
        self.spent = spent
        self.spending = spending
        self.allowed = allowed
        super().__init__(
            f"REFUSE: grant {grant_entry!r} has {spent} block(s) spent "
            f"of {allowed} allowed; spending {spending} more would "
            f"reach {spent + spending}")


def blocks_spent_under_grant(wall_dir: Path, grant_entry: str) -> int:
    """Sum ``blocks_under_grant`` over every ``<wall_dir>/*/
    cycle_receipt.json`` whose own ``grant_entry`` field equals
    ``grant_entry``, and return the total.

    ``wall_dir`` is one level under ``runs/forge/`` (or its committed
    twin under ``docs/receipts/forge/``), e.g. ``runs/forge/cv_hall``.
    A cycle directory with no ``cycle_receipt.json`` (a positive-control
    probe, say) is skipped rather than erroring: only a written receipt
    can carry a spend. Raises ``FileNotFoundError`` if ``wall_dir``
    itself does not exist, rather than returning 0 -- see the module
    docstring for why that distinction matters here.
    """
    wall_dir = Path(wall_dir)
    if not wall_dir.is_dir():
        raise FileNotFoundError(f"no such wall directory: {wall_dir}")

    total = 0
    for receipt_path in sorted(wall_dir.glob("*/cycle_receipt.json")):
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("grant_entry") != grant_entry:
            continue
        total += int(receipt.get("blocks_under_grant") or 0)
    return total


def assert_grant_has_room(wall_dir: Path, grant_entry: str, allowed: int,
                           spending: int = 1) -> int:
    """Refuse (``GrantExhausted``) unless spending ``spending`` more
    block(s) under ``grant_entry`` stays within ``allowed``. Returns
    the current spend (before this spending) on success, so a caller
    can log it without a second call.

    ``spent + spending > allowed`` is the refusal, matching the five
    drivers' own ``assert prior_under_grant + 1 <= 5`` -- equivalent
    inequality, same effect: reaching exactly ``allowed`` is fine,
    going over it is not.
    """
    spent = blocks_spent_under_grant(wall_dir, grant_entry)
    if spent + spending > allowed:
        raise GrantExhausted(grant_entry, spent, spending, allowed)
    return spent
