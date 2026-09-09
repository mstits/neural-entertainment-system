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

``blocks_spent_from_receipts`` only counts a receipt whose own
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

Two ledgers record a spend, and the cycle receipt is the later of the
two. ``run_block`` appends the block-index row to
``runs/forge/blocks.jsonl`` at the end of the block it just ran
(``block.py:1662-1669``); the cycle receipt is written after that, by
``write_cycle_receipt`` out of ``_finish()`` (``loop.py:775-784``),
which every ``return`` reaches and no ``raise`` does. A crash, a
``FrozenProposalError`` or a ``VocabularyViolation`` between those two
writes leaves a block that ran, took its machine hours and touched the
shared root, carrying an index row and no receipt. A receipt-only
count reads that block as unspent and hands the grant one free extra
block per crash. So ``blocks_spent_under_grant`` takes both readings,
the receipt sum and the count of distinct ``-pilot_<n>`` block ids the
index carries under the same grant entry, and returns the larger.
Where the two agree, which is every block of grant 1, the number it
returns is the number it returned before. ``grant_spend_readings``
returns both readings and the index path beside them, so a report can
say which ledger the ceiling read and a driver can name a gap between
them instead of inferring one.

The index is a single file shared by every wall and it carries no wall
field; the grant entry is what scopes a row, and a grant entry names
exactly one wall by construction
(``CLAIMS.md#FORGE-GRANT-cv_hall-2026-09-01``). A control cycle's row
ends ``-positive_control`` rather than ``-pilot_<n>`` and is not
counted, which is the index-side twin of a control receipt reading
``blocks_under_grant`` 0.

The index reading refuses a row it cannot parse
(``GrantIndexUnreadable``) rather than skipping it, which is the
opposite of ``bundle._arms_tried``'s reading of the same file
(``bundle.py:404-412``, a skip). The two readers want opposite
failures. A designer that skips a corrupt row loses one point of
trial history; a ceiling that skips a corrupt row may be skipping the
very spend it exists to refuse, and a truncated last line is what a
crash mid-append leaves behind, so it is the likeliest row to be the
block the receipt ledger is already missing. The refusal is raised
before the ``grant_entry`` filter runs, because a row that will not
parse cannot be shown to belong to some other grant. An index file
that is absent altogether is not a refusal: the receipt ledger is
present and readable in that case, and the committed twin under
``docs/receipts/forge/<wall>/`` has no index file beside it at all.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import NamedTuple, Optional

#: The file ``run_block`` appends one row to per block, sitting beside
#: the wall directories under ``runs/forge/`` (``block.py:171``
#: ``DEFAULT_BLOCK_INDEX``, ``loop.py:119`` the same path). Read here as
#: ``wall_dir.parent / BLOCK_INDEX_NAME`` unless a caller names its own.
BLOCK_INDEX_NAME = "blocks.jsonl"

#: A block-index row's ``block`` field for a granted pilot cycle ends
#: ``-pilot_<n>``; a control cycle's ends ``-positive_control``. The
#: same shape ``bundle.py:339`` matches, written out here rather than
#: imported so the ceiling does not depend on the designer's module.
_PILOT_BLOCK_RE = re.compile(r"^(?P<block>.+)-pilot_(?P<n>\d+)$")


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


class GrantIndexUnreadable(ValueError):
    """Raised by the index reading when ``blocks.jsonl`` holds a line it
    cannot parse into a row. Carries the path and the 1-based line
    number, so the refusal names the row a person has to open and not
    only the file it is in. Nothing in this module catches it: a
    ceiling that cannot read one of its two ledgers has to stop the
    run, not spend under the half it can still read."""

    def __init__(self, index_path, lineno, why):
        self.index_path = Path(index_path)
        self.lineno = lineno
        self.why = why
        super().__init__(
            f"REFUSE: {self.index_path}:{lineno} {why}; an index row "
            f"that cannot be read may be a block already spent, and the "
            f"ceiling refuses rather than undercounting it")


class GrantSpend(NamedTuple):
    """Both readings of one grant's spend and where the second came
    from. ``spent`` is the number the ceiling uses; ``from_receipts``
    and ``from_index`` are the two ledgers behind it, kept apart so a
    report can print the pair and a driver can name a disagreement
    rather than infer one. ``index_present`` tells an index that read
    0 apart from an index that is not on disk at all."""

    from_receipts: int
    from_index: int
    index_path: Path
    index_present: bool

    @property
    def spent(self) -> int:
        """The larger of the two readings, which is the grant's spend.
        Either ledger can miss a block that ran (the index when its
        append hits ``OSError``, ``block.py:1662-1669``; the receipt
        when the cycle raises on the way out, ``loop.py:775-784``) and
        neither can invent one, so the larger reading is the one that
        cannot be an undercount."""
        return max(self.from_receipts, self.from_index)


def blocks_spent_from_receipts(wall_dir: Path, grant_entry: str) -> int:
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


def _pilot_ids_under_grant(index_path: Path,
                            grant_entry: str) -> Optional[set]:
    """Every distinct ``-pilot_<n>`` block id the block index at
    ``index_path`` names under ``grant_entry``, as a set of the ids
    themselves; ``None`` when that file does not exist.

    Distinct, because an append retried after a partial write leaves
    the same block id on two rows and one block is one spend. Refuses
    (``GrantIndexUnreadable``) on a line that is not JSON, on a line
    that parses to something other than an object, and on a row with no
    ``block`` id string, in each case before the ``grant_entry`` filter
    is applied: a row that will not parse cannot be shown to belong to
    another grant, so it is not this reading's to drop.
    """
    index_path = Path(index_path)
    try:
        text = index_path.read_text()
    except FileNotFoundError:
        return None

    ids: set = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise GrantIndexUnreadable(
                index_path, lineno, f"is not JSON ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise GrantIndexUnreadable(
                index_path, lineno,
                f"parsed as {type(row).__name__}, not a row object")
        block = row.get("block")
        if not isinstance(block, str) or not block:
            raise GrantIndexUnreadable(
                index_path, lineno, "carries no 'block' id string")
        if row.get("grant_entry") != grant_entry:
            continue
        if _PILOT_BLOCK_RE.match(block):
            ids.add(block)
    return ids


def blocks_spent_from_index(index_path: Path, grant_entry: str) -> int:
    """How many distinct granted pilot blocks the block index at
    ``index_path`` records under ``grant_entry``. Reads 0 for an index
    that is not on disk; a caller that has to tell that case apart from
    an index holding no row of this grant's asks
    ``grant_spend_readings`` instead."""
    ids = _pilot_ids_under_grant(index_path, grant_entry)
    return 0 if ids is None else len(ids)


def grant_spend_readings(wall_dir: Path, grant_entry: str, *,
                          index_path: Optional[Path] = None) -> GrantSpend:
    """Both ledgers' readings of this grant's spend, as a ``GrantSpend``.

    The block index defaults to ``wall_dir.parent / "blocks.jsonl"``,
    which is where ``run_block`` writes it for a wall under
    ``runs/forge/``; a caller holding the index somewhere else names
    it. The receipt reading is taken first, so a missing ``wall_dir``
    still raises ``FileNotFoundError`` before any index is opened.
    """
    wall_dir = Path(wall_dir)
    index_path = (wall_dir.parent / BLOCK_INDEX_NAME if index_path is None
                  else Path(index_path))
    from_receipts = blocks_spent_from_receipts(wall_dir, grant_entry)
    ids = _pilot_ids_under_grant(index_path, grant_entry)
    return GrantSpend(from_receipts=from_receipts,
                      from_index=(0 if ids is None else len(ids)),
                      index_path=index_path,
                      index_present=ids is not None)


def blocks_spent_under_grant(wall_dir: Path, grant_entry: str, *,
                              index_path: Optional[Path] = None) -> int:
    """This grant's spend: the larger of the receipt sum and the index
    count. The module docstring says why the two can disagree and why
    the larger is the honest reading. ``grant_spend_readings`` returns
    the same number with both readings still visible beside it.
    """
    return grant_spend_readings(wall_dir, grant_entry,
                                 index_path=index_path).spent


def assert_grant_has_room(wall_dir: Path, grant_entry: str, allowed: int,
                           spending: int = 1, *,
                           index_path: Optional[Path] = None) -> int:
    """Refuse (``GrantExhausted``) unless spending ``spending`` more
    block(s) under ``grant_entry`` stays within ``allowed``. Returns
    the current spend (before this spending) on success, so a caller
    can log it without a second call.

    ``spent + spending > allowed`` is the refusal, matching the five
    drivers' own ``assert prior_under_grant + 1 <= 5`` -- equivalent
    inequality, same effect: reaching exactly ``allowed`` is fine,
    going over it is not.
    """
    spent = blocks_spent_under_grant(wall_dir, grant_entry,
                                      index_path=index_path)
    if spent + spending > allowed:
        raise GrantExhausted(grant_entry, spent, spending, allowed)
    return spent
